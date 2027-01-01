"""AI Scientist — full combined run: tree architecture search + closed-loop tuning.

Phase A (tree search): LLM generates ~N candidates -> LLM-as-judge takes top-k ->
short REAL training ranks them -> prune (optional one refinement round) -> winner.
Phase B (closed loop): the EXISTING ReAct hyperparameter tuner takes the winning
architecture and tunes it (dropout/augmentation/early-stop/...) until the
train/val gap closes.

Every phase is timed; output is sectioned for the demo recording.

    OPENAI_API_KEY=... uv run python scripts/run_ai_scientist.py \
        --data-root ~/GSoC/deeplense_data/model1

Phase B's planner can run on an open-weight model you serve yourself (issue #494,
milestone 2). Phase A, and the default, stay on the hosted model:

    uv run python scripts/run_ai_scientist.py --data-root ~/GSoC/deeplense_data/model1 \
        --planner-provider ollama --planner-model qwen3:8b

The planner keeps the typed PlannerDecision output and the existing retries. If the
local model still cannot produce a valid decision, the run fails rather than
falling back to the hosted model.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
import time
import traceback
from typing import Any

from dlens.agents._architecture_search import (
    ArchitectureGenerator,
    ArchitectureJudge,
    ArchitectureSearch,
    SearchCallError,
)
from dlens.agents._experiment_loop import (
    ExperimentLoop,
    ExperimentLoopError,
    RunFailedError,
    best_run_by_val_accuracy,
)
from dlens.agents._experiment_planner import ExperimentPlanner, ReActPlannerStrategy
from dlens.config import DEFAULT_LLM, OPEN_WEIGHT_PROVIDERS, _llm_model_id, build_llm
from dlens.schemas._model_design import MAX_EPOCHS, TrainingConfig
from dlens.tools._console import escape_unencodable_stdout
from dlens.tools._torch_backends import TorchInferBackend, TorchTrainBackend
from dlens.tools._training import build_dataset_ref as _ref
from dlens.tools._training import require_distinct_dirs

RULE = "=" * 78


def _save_partial(out: str, payload: dict[str, Any], exc: Exception) -> int:
    """Save what finished before the failure and return exit code 1.

    It goes in its own file next to ``out``, so an earlier completed result is kept.
    """
    root, ext = os.path.splitext(out)
    path = (root if ext.lower() == ".json" else out) + ".partial.json"
    # Our own errors wrap the original one. Any other error is the original, even with a cause.
    wrapped = isinstance(exc, (SearchCallError, ExperimentLoopError))
    error_class = type(exc.__cause__ if wrapped else exc).__name__
    payload.update(completed=False, error_class=error_class)
    with open(path, "w") as fh:
        json.dump(payload, fh, indent=2)
    message = exc if wrapped else f"tuning failed ({error_class})"
    print(f"{message}; the run is incomplete", file=sys.stderr)
    print(f"  partial log -> {path}")
    return 1


async def main() -> int:
    escape_unencodable_stdout()
    p = argparse.ArgumentParser(description="AI Scientist: architecture search + tuning loop")
    p.add_argument(
        "--data-root", type=os.path.expanduser, required=True,
        help="Folder that holds the training and the validation folder; the trained "
        "models are saved there too, in search_runs/.",
    )
    p.add_argument(
        "--train-dir", default="train_small",
        help="Folder with the training images, inside --data-root (default: %(default)s).",
    )
    p.add_argument(
        "--val-dir", default="val",
        help="Folder with the validation images, inside --data-root (default: %(default)s).",
    )
    p.add_argument(
        "--classes", default="no_sub,cdm,axion",
        help="Class names separated by commas; the images are called <class>_*.npy "
        "(default: %(default)s).",
    )
    p.add_argument("--llm", default=None, help=f"LLM id (default env DLENS_LLM or {DEFAULT_LLM})")
    p.add_argument(
        "--planner-provider",
        choices=OPEN_WEIGHT_PROVIDERS,
        default=None,
        help="Serve Phase B's planner from an open-weight model on this provider "
        f"({' | '.join(OPEN_WEIGHT_PROVIDERS)}). Phase A and the default stay hosted.",
    )
    p.add_argument(
        "--planner-model",
        default=None,
        help="Planner model id/tag (default: the provider's, e.g. qwen3:8b for ollama).",
    )
    p.add_argument(
        "--planner-port",
        default=None,
        help="Port of the planner's local server (default: the provider's port; "
        "not used with openai_compatible, which takes a base URL).",
    )
    p.add_argument(
        "--num-candidates", type=int, default=10,
        help="How many networks the language model proposes in each round of the "
        "search (default: %(default)s).",
    )
    p.add_argument(
        "--top-k", type=int, default=4,
        help="How many of them are then trained in each round (default: %(default)s).",
    )
    p.add_argument("--rounds", type=int, default=2, help="Search rounds (1 = no refinement).")
    p.add_argument(
        "--refine-variants", type=int, default=3,
        help="Has no effect any more; it is only kept so that old commands still work.",
    )
    p.add_argument(
        "--candidate-epochs", type=int, default=4,
        help="Epochs per network in the search, from 1 to 1000 (default: %(default)s).",
    )
    p.add_argument("--tune-epochs", type=int, default=25, help="Epochs for tuning-loop iterations.")
    p.add_argument(
        "--tune-iterations", type=int, default=4,
        help="At most this many trainings when the winner is tuned (default: %(default)s).",
    )
    p.add_argument(
        "--out-json", type=os.path.expanduser, default=None,
        help="JSON file with the results; an existing file is replaced. Without the "
        "flag it is ai_scientist_run.json in --data-root.",
    )
    args = p.parse_args()
    classes = [c.strip() for c in args.classes.split(",")]
    if not all(classes) or len(set(classes)) != len(classes):
        p.error("--classes must contain unique, nonempty class names")

    for flag, val in (
        ("--top-k", args.top_k),
        ("--num-candidates", args.num_candidates),
        ("--rounds", args.rounds),
        ("--candidate-epochs", args.candidate_epochs),
        ("--tune-epochs", args.tune_epochs),
        ("--tune-iterations", args.tune_iterations),
    ):
        if val < 1:
            p.error(f"{flag} must be >= 1")
    for flag, val in (
        ("--candidate-epochs", args.candidate_epochs),
        ("--tune-epochs", args.tune_epochs),
    ):
        if val > MAX_EPOCHS:
            p.error(f"{flag} must be <= {MAX_EPOCHS} (the TrainingConfig limit), got {val}")
    if args.planner_provider is None and (args.planner_model or args.planner_port):
        p.error("--planner-model and --planner-port require --planner-provider")
    if args.planner_provider == "openai_compatible" and args.planner_port:
        p.error(
            "--planner-port does not apply to --planner-provider openai_compatible; "
            "set the gateway address with DLENS_MODEL_BASE_URL instead"
        )
    if not os.path.isdir(args.data_root):
        p.error(
            f"--data-root does not exist or is not a directory: {args.data_root}"
        )

    out = args.out_json or os.path.join(args.data_root, "ai_scientist_run.json")
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)

    if os.path.isdir(out):
        p.error(
            f"argument --out-json: {out} is a directory; "
            f"pass a file path such as {os.path.join(out, 'results.json')}"
        )

    train_path = os.path.join(args.data_root, args.train_dir)
    val_path = os.path.join(args.data_root, args.val_dir)
    require_distinct_dirs(p, "--train-dir", train_path, "--val-dir", val_path)

    train_ref = _ref(train_path, classes)
    val_ref = _ref(val_path, classes)
    llm = build_llm(args.llm)
    llm_id = _llm_model_id(args.llm)
    # Phase B's planner can run on an open-weight model (opt-in); everything else,
    # including Phase A, stays on the hosted model above. There is no fallback: an
    # unparseable decision from the local model fails the run.
    planner_llm = (
        build_llm(args.planner_model, provider=args.planner_provider, port=args.planner_port)
        if args.planner_provider
        else llm
    )
    planner_label = (
        f"{args.planner_provider}:{getattr(planner_llm, 'model_name', '') or 'default'}"
        if args.planner_provider
        else llm_id
    )

    task = (
        f"Task: {len(classes)}-class image classification of simulated strong "
        f"gravitational-lensing images (classes: {', '.join(classes)}). Images are "
        f"{train_ref.image_shape[0]}x{train_ref.image_shape[1]}, 1 channel. "
        f"{train_ref.num_samples} training / {val_ref.num_samples} validation samples. "
        f"Both underfitting and overfitting have been observed on this data depending "
        f"on configuration — judge capacity on the numbers, not by assumption."
    )

    print(RULE)
    print("  AI SCIENTIST — architecture tree search + closed-loop tuning")
    planner_note = f" | planner={planner_label}" if args.planner_provider else ""
    print(f"  llm={llm_id}{planner_note} | data={train_ref.num_samples} train / "
          f"{val_ref.num_samples} val | {train_ref.image_shape}px")
    print(RULE, flush=True)

    train_backend = TorchTrainBackend(output_root=os.path.join(args.data_root, "search_runs"))
    infer_backend = TorchInferBackend()

    # ---------------- Phase A: tree search ----------------
    print(f"\n{RULE}\n  PHASE A — TREE-BASED ARCHITECTURE SEARCH\n{RULE}", flush=True)
    tA = time.monotonic()
    search = ArchitectureSearch(
        generator=ArchitectureGenerator(model=llm),
        judge=ArchitectureJudge(model=llm),
        train_backend=train_backend,
        infer_backend=infer_backend,
        num_candidates=args.num_candidates,
        top_k=args.top_k,
        rounds=args.rounds,
        refine_variants=args.refine_variants,
        candidate_epochs=args.candidate_epochs,
    )
    partial: dict[str, Any] = {"llm": llm_id}
    if args.planner_provider:
        partial["planner"] = {
            "provider": args.planner_provider,
            "model": getattr(planner_llm, "model_name", None) or "",
        }
    try:
        result = await search.search(task_description=task, train_ref=train_ref, val_ref=val_ref)
    except SearchCallError as exc:
        phase_a = round(time.monotonic() - tA, 1)
        partial["search"] = exc.result.model_dump(mode="json")
        partial["runtime_s"] = {"phase_a": phase_a, "total": phase_a}
        return _save_partial(out, partial, exc)
    phase_a = time.monotonic() - tA
    print(f"\n  PHASE A winner: {result.winner.name} "
          f"(val={result.winner_eval.val_accuracy:.4f}, ~{result.winner_eval.params_m}M params) "
          f"in {phase_a/60:.1f} min", flush=True)

    # ---------------- Phase B: closed-loop tuning ----------------
    print(f"\n{RULE}\n  PHASE B — CLOSED-LOOP HYPERPARAMETER TUNING (ReAct)\n{RULE}", flush=True)
    if args.planner_provider:
        print(f"  planner model: {planner_label} (no fallback to the hosted model)", flush=True)
    tB = time.monotonic()
    loop = ExperimentLoop(
        strategy=ReActPlannerStrategy(ExperimentPlanner(model=planner_llm)),
        train_backend=train_backend,
        infer_backend=infer_backend,
    )
    cfg = TrainingConfig(loss="cross_entropy", optimizer="adamw", learning_rate=3e-4,
                         batch_size=32, epochs=args.tune_epochs, weight_decay=1e-4,
                         lr_scheduler="cosine")
    try:
        state = await loop.run(
            hypothesis=(f"Tune the search winner '{result.winner.name}' to close any "
                        "generalization gap on DeepLense Model_I."),
            train_ref=train_ref, val_ref=val_ref,
            architecture=result.winner, training_config=cfg,
            max_iterations=args.tune_iterations,
        )
    except ExperimentLoopError as exc:
        phase_b = time.monotonic() - tB
        if isinstance(exc, RunFailedError):
            # A local error, so show all of it. A planner error can carry request details.
            traceback.print_exception(exc.__cause__)
        best = best_run_by_val_accuracy(exc.state)
        partial["search"] = result.model_dump(mode="json")
        partial["tuning"] = exc.state.model_dump(mode="json", exclude={
            "runs": {"__all__": {"infer_result": {"predictions", "probabilities", "true_labels"}}}
        })
        partial["best_iteration"] = best.iteration if best is not None else None
        partial["runtime_s"] = {"phase_a": round(phase_a, 1), "phase_b": round(phase_b, 1),
                                "total": round(phase_a + phase_b, 1)}
        return _save_partial(out, partial, exc)
    except Exception as exc:
        # The error carries no tuning runs (the first one failed, or a planner reply stayed
        # invalid), so save the finished search on its own.
        phase_b = time.monotonic() - tB
        traceback.print_exception(exc)
        partial["search"] = result.model_dump(mode="json")
        partial["tuning"] = None
        partial["best_iteration"] = None
        partial["runtime_s"] = {"phase_a": round(phase_a, 1), "phase_b": round(phase_b, 1),
                                "total": round(phase_a + phase_b, 1)}
        return _save_partial(out, partial, exc)
    phase_b = time.monotonic() - tB

    # ---------------- summary ----------------
    # Report the BEST iteration by validation accuracy, not the last one: a failed
    # intervention (e.g. early-stopping into a collapse) must not be presented as
    # the outcome of the tuning loop. The whole trajectory is printed too, so the
    # last iteration stays visible either way.
    best = best_run_by_val_accuracy(state)
    if best is None:
        raise RuntimeError(
            "No run produced a usable validation accuracy; "
            "cannot select a best run."
        )
    best_train = best.train_result.metrics.get("train_accuracy", float("nan"))
    print(f"\n{RULE}\n  SUMMARY\n{RULE}")
    print(f"  winner architecture : {result.winner.name} "
          f"(family={result.winner.family.value}, depths={result.winner.depths}, "
          f"widths={result.winner.widths}, ~{result.winner_eval.params_m}M params)")
    print("  tuning trajectory   :")
    for r in state.runs:
        t = r.train_result.metrics.get("train_accuracy", float("nan"))
        v = r.infer_result.accuracy
        if v is None:
            raise ValueError(f"Missing validation accuracy for iteration {r.iteration}.")
        auc_r = r.analysis_result.macro_auc
        auc_s = f"{auc_r:.4f}" if auc_r is not None else "n/a"
        print(f"      it{r.iteration}: train={t:.4f} val={v:.4f} gap={t - v:+.4f} "
              f"auc={auc_s}{'   <- best' if r is best else ''}")
    best_val = best.infer_result.accuracy
    best_auc = best.analysis_result.macro_auc
    print(f"  best (tuned)        : it{best.iteration} train={best_train:.4f} "
          f"val={best_val:.4f} gap={best_train - best_val:.4f} "
          f"auc={f'{best_auc:.4f}' if best_auc is not None else 'n/a'}")
    print(f"  runtime             : phase A {phase_a/60:.1f} min | phase B {phase_b/60:.1f} min "
          f"| TOTAL {(phase_a + phase_b)/60:.1f} min")
    print(f"  search timings (s)  : { {k: v for k, v in result.timings.items()} }")

    out = args.out_json or os.path.join(args.data_root, "ai_scientist_run.json")
    payload = {
        "llm": llm_id,
        "search": result.model_dump(mode="json"),
        "tuning": state.model_dump(mode="json", exclude={
            "runs": {"__all__": {"infer_result": {"predictions", "probabilities", "true_labels"}}}
        }),
        "best_iteration": best.iteration,
        "runtime_s": {"phase_a": round(phase_a, 1), "phase_b": round(phase_b, 1),
                      "total": round(phase_a + phase_b, 1)},
    }
    # Only an opted-in run records the planner model, so a default run's JSON
    # stays byte-identical to earlier releases.
    if args.planner_provider:
        payload["planner"] = {
            "provider": args.planner_provider,
            "model": getattr(planner_llm, "model_name", None) or "",
        }
    with open(out, "w") as fh:
        json.dump(payload, fh, indent=2)
    print(f"  full log -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
