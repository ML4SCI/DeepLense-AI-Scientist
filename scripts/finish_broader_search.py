"""Complete the broadened search: round 3, ReAct tuning of the winner, held-out test.

The 2026-08-15 run finished rounds 1 and 2 and was stopped partway through round 3,
after 7 of 10 epochs of its first candidate, an equivariant model. This script trains
the other three candidates and records the one it leaves out, rather than quietly
re-running the whole search.

  --stage round3  train round 3's remaining candidates at the search's own budget
  --stage tune    ReAct-tune the global winner, then evaluate ONCE on the held-out
                  test set

In the tune output, `winner` is the architecture tuning started from. The test
numbers come from the best-val iteration (`best_iteration`), and
`best_architecture` / `best_architecture_spec` is the architecture that iteration
trained. `architecture_changed` is true when that is a different model from
`winner`, which happens when the planner switched the architecture while tuning.

Round 3's equivariant candidate is deliberately NOT trained here, so it was never
evaluated. The output lists it under "deferred" to keep that gap visible. No raw file
has a training time for it: see the correction note in docs/BUDGET_FAIRNESS.md.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
import time
import traceback
from pathlib import Path

# Round 3's shortlist, transcribed from docs/broader_search/run_partial.log.
ROUND3 = [
    ("cnn_s4_mid_w224",      "cnn", [3, 3, 3, 2], [32, 64, 128, 224]),
    ("cnn_s4_w256_deeper",   "cnn", [2, 4, 4, 2], [32, 64, 128, 256]),
    ("cnn_s4_wider_early",   "cnn", [3, 3, 3, 2], [48, 96, 160, 256]),
]
# Not trained; see the module docstring.
ROUND3_DEFERRED = [
    ("equivariant_c4_wider", "equivariant", [4, 3, 2], [24, 48, 96],
     "never evaluated: the original run stopped after 7 of 10 epochs, with no recorded time"),
]

# Best of rounds 1-2, from the same log.
INCUMBENT = ("cnn_deeper_s4", "cnn", [3, 3, 3, 2], [32, 64, 128, 256], 0.9033)


def _ref(root: str, classes: list[str]):
    from dlens.tools._training import build_dataset_ref
    return build_dataset_ref(root, classes)


def _spec(name, family, depths, widths, shape, n_classes):
    from dlens.schemas._model_design import ArchitectureSpec
    return ArchitectureSpec.model_validate({
        "name": name, "family": family, "input_shape": list(shape), "channels": 1,
        "num_classes": n_classes, "depths": depths, "widths": widths,
        "physics_informed": family == "equivariant", "rationale": "",
    })


def trajectory_json(state) -> list[dict]:
    """Flatten the tuning trajectory while retaining its existing decision fields."""
    trajectory = []
    for r in state.runs:
        val_acc = r.infer_result.accuracy
        if val_acc is None:
            raise ValueError(f"Missing validation accuracy for iteration {r.iteration}.")
        train_acc = r.train_result.metrics.get("train_accuracy")
        trajectory.append({
            "iteration": r.iteration,
            "train_accuracy": train_acc,
            "val_accuracy": val_acc,
            "gap": round((train_acc or 0) - val_acc, 4),
            "macro_auc": r.analysis_result.macro_auc,
            "planner_action": (
                r.planner_decision.action.value if r.planner_decision else None
            ),
            "planner_rationale": (
                r.planner_decision.rationale if r.planner_decision else None
            ),
            "planner_updated_params": (
                r.planner_decision.updated_params if r.planner_decision else None
            ),
            "planner_source": (
                r.planner_decision.source if r.planner_decision else None
            ),
            "planner_decision": (
                r.planner_decision.planner_decision.model_dump(mode="json")
                if r.planner_decision and r.planner_decision.planner_decision
                else None
            ),
        })
    return trajectory


def _save_partial(out: str, payload: dict, exc: Exception) -> int:
    """Save the finished tuning runs next to ``out`` and return exit code 1.

    Its own file, so an earlier completed result in ``out`` is kept. Kept local
    to this script (not imported from run_ai_scientist.py) so the two stay
    independent.
    """
    root, ext = os.path.splitext(out)
    path = (root if ext.lower() == ".json" else out) + ".partial.json"
    # ExperimentLoopError wraps the original error; anything else is the original.
    from dlens.agents._experiment_loop import ExperimentLoopError

    wrapped = isinstance(exc, ExperimentLoopError)
    error_class = type(exc.__cause__ if wrapped else exc).__name__
    payload.update(completed=False, error_class=error_class)
    with open(path, "w") as fh:
        json.dump(payload, fh, indent=2)
    message = exc if wrapped else f"run failed after tuning ({error_class})"
    print(f"{message}; the run is incomplete", file=sys.stderr)
    print(f"  partial log -> {path}")
    return 1


def _partial_payload(state, seed, winner, winner_val) -> dict:
    """The tune fields finished so far, without predictions or true labels.

    Dumps the state directly rather than trajectory_json(), which raises when a
    run has no validation accuracy — the save path must not fail on that.
    """
    from dlens.agents._experiment_loop import best_run_by_val_accuracy

    best = best_run_by_val_accuracy(state)
    return {
        "stage": "tune", "seed": seed, "winner": winner.model_dump(mode="json"),
        "search_val_accuracy": winner_val,
        "tuning": state.model_dump(mode="json", exclude={
            "runs": {"__all__": {"infer_result": {"predictions", "probabilities",
                                                  "true_labels"}}}
        }),
        "best_iteration": best.iteration if best is not None else None,
    }


async def main() -> int:
    from dlens.tools._console import escape_unencodable_stdout

    escape_unencodable_stdout()
    p = argparse.ArgumentParser()
    p.add_argument("--stage", choices=["round3", "tune"], required=True)
    p.add_argument("--data-root", required=True)
    p.add_argument("--test-root", default=None, help="required for --stage tune")
    p.add_argument("--train-dir", default="train")
    p.add_argument("--val-dir", default="val")
    p.add_argument("--classes", default="no_sub,cdm,axion")
    p.add_argument("--candidate-epochs", type=int, default=10)
    p.add_argument("--tune-epochs", type=int, default=25)
    p.add_argument("--tune-iterations", type=int, default=4)
    p.add_argument("--round3-json", type=os.path.expanduser, default=None,
                   help="Round-3 results, so the tune stage picks the true global "
                        "winner. Deriving this from --out by string substitution was "
                        "brittle and silently tuned the wrong architecture.")
    p.add_argument("--seed", type=int, default=0,
                   help="Training seed; the pilot protocol uses 0 and 1.")
    p.add_argument("--out", type=os.path.expanduser, required=True)
    args = p.parse_args()

    if os.path.isdir(args.out):
        p.error(
            f"argument --out: {args.out} is a directory; "
            f"pass a file path such as {os.path.join(args.out, 'results.json')}"
        )

    if args.round3_json is not None:
        out_path = Path(args.out).expanduser().resolve()
        round3_path = Path(args.round3_json).expanduser().resolve()
        if out_path == round3_path or (
            out_path.exists() and round3_path.exists() and out_path.samefile(round3_path)
        ):
            p.error("--out and --round3-json must be different files")
    if args.stage == "tune" and not args.test_root:
        p.error("--test-root is required for --stage tune")
    if args.seed < 0:
        p.error("--seed must be >= 0")
    if args.seed >= 2**64:
        p.error("--seed requires an unsigned 64-bit integer")
    classes = [c.strip() for c in args.classes.split(",")]
    if not all(classes) or len(set(classes)) != len(classes):
        p.error("--classes must contain unique, nonempty class names")

    for flag, value in (
        ("--candidate-epochs", args.candidate_epochs),
        ("--tune-epochs", args.tune_epochs),
    ):
        if not 1 <= value <= 1000:
            p.error(f"argument {flag}: must be between 1 and 1000 (got {value})")
    if args.tune_iterations < 1:
        p.error(
            f"argument --tune-iterations: must be at least 1 "
            f"(got {args.tune_iterations})"
        )
    if args.stage == "tune" and not os.path.isdir(os.path.expanduser(args.test_root)):
        p.error(f"--test-root {args.test_root} is not an existing directory")

    from dlens.agents._architecture_search import _params_m, _structure_key
    from dlens.schemas._model_design import TrainingConfig
    from dlens.tools._analysis import compute_analysis
    from dlens.tools._torch_backends import TorchInferBackend, TorchTrainBackend
    from dlens.tools._training import require_distinct_dirs

    root = os.path.expanduser(args.data_root)
    train_path = os.path.join(root, args.train_dir)
    val_path = os.path.join(root, args.val_dir)
    require_distinct_dirs(p, "--train-dir", train_path, "--val-dir", val_path)
    if args.stage == "tune":
        test_path = os.path.expanduser(args.test_root)
        require_distinct_dirs(p, "--test-root", test_path, "--train-dir", train_path)
        require_distinct_dirs(p, "--test-root", test_path, "--val-dir", val_path)
    train_ref = _ref(train_path, classes)
    val_ref = _ref(val_path, classes)
    train_backend = TorchTrainBackend(
        output_root=os.path.join(root, f"finish_runs_s{args.seed}"), seed=args.seed)
    infer_backend = TorchInferBackend()
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)

    if args.stage == "round3":
        cfg = TrainingConfig(loss="cross_entropy", epochs=args.candidate_epochs, batch_size=32)
        out = {"stage": "round3", "epochs": args.candidate_epochs,
               "n_train": train_ref.num_samples, "n_val": val_ref.num_samples,
               "results": [],
               "deferred": [{"name": n, "family": f, "depths": d, "widths": w,
                             "reason": reason}
                            for n, f, d, w, reason in ROUND3_DEFERRED]}
        print(f"=== ROUND 3 (remaining candidates, {args.candidate_epochs} epochs) ===", flush=True)
        for name, fam, depths, widths in ROUND3:
            spec = _spec(name, fam, depths, widths, train_ref.image_shape, len(classes))
            t0 = time.monotonic()
            tr = train_backend.train(train_ref, spec, cfg)
            ir = infer_backend.infer(tr.weights_path, val_ref)
            va = ir.accuracy
            if va is None:
                raise ValueError(f"Missing validation accuracy for {name}.")
            ar = compute_analysis(ir, val_ref.class_names)
            dt = round(time.monotonic() - t0, 1)
            ta = float(tr.metrics.get("train_accuracy", float("nan")))
            out["results"].append({
                "name": name, "family": fam, "params_m": _params_m(spec),
                "train_accuracy": ta, "val_accuracy": va, "gap": round(ta - va, 4),
                "macro_auc": ar.macro_auc, "train_seconds": dt,
                "weights_path": tr.weights_path,
            })
            auc_str = f"{ar.macro_auc:.4f}" if ar.macro_auc is not None else "n/a"
            print(f"  {name:<22}{fam:<8}{_params_m(spec):>7}M  val={va:.4f} "
                  f"gap={ta-va:+.4f} auc={auc_str}  {dt}s", flush=True)
            with open(args.out, "w") as fh:
                json.dump(out, fh, indent=2)
        best = max(out["results"], key=lambda r: r["val_accuracy"])
        out["round3_winner"] = best["name"]
        out["beats_incumbent"] = best["val_accuracy"] > INCUMBENT[4]
        print(f"\n  round-3 winner : {best['name']} ({best['val_accuracy']:.4f})")
        print(f"  incumbent      : {INCUMBENT[0]} ({INCUMBENT[4]:.4f})")
        print(f"  new global best: {'round 3' if out['beats_incumbent'] else INCUMBENT[0]}")
        with open(args.out, "w") as fh:
            json.dump(out, fh, indent=2)
        return 0

    # ---------------------------------------------------------------- tune --
    from dlens.agents._experiment_loop import (
        ExperimentLoop,
        ExperimentLoopError,
        RunFailedError,
    )
    from dlens.agents._experiment_planner import ExperimentPlanner, ReActPlannerStrategy
    from dlens.config import build_llm

    # Which architecture won overall: read round 3's result if present.
    winner = _spec(*INCUMBENT[:4], train_ref.image_shape, len(classes))
    winner_val = INCUMBENT[4]
    r3_path = args.round3_json
    if r3_path:
        if not os.path.exists(r3_path):
            raise SystemExit(f"--round3-json {r3_path} does not exist; refusing to "
                             "guess the winner")
        with open(r3_path) as fh:
            r3 = json.load(fh)
        if not isinstance(r3, dict) or r3.get("stage", "round3") != "round3":
            raise SystemExit(f"--round3-json {r3_path}: expected round3 output")
        if "round3_winner" not in r3:
            raise SystemExit(f"--round3-json {r3_path}: incomplete search (missing round3_winner)")
        results = r3.get("results")
        if not isinstance(results, list) or not results:
            raise SystemExit(f"--round3-json {r3_path}: missing or empty results")
        candidates = {candidate[0]: candidate for candidate in ROUND3}
        for row in results:
            name = row.get("name") if isinstance(row, dict) else None
            if not isinstance(name, str) or name not in candidates:
                raise SystemExit(f"--round3-json {r3_path}: unknown architecture {name!r}")
        best = max(results, key=lambda r: r["val_accuracy"])
        if best["val_accuracy"] > winner_val:
            _, _, depths, widths = candidates[best["name"]]
            winner = _spec(best["name"], best["family"], depths, widths,
                           train_ref.image_shape, len(classes))
            winner_val = best["val_accuracy"]
    print(f"=== TUNING {winner.name} (search val {winner_val:.4f}) seed={args.seed} ===",
          flush=True)

    llm = build_llm(None)
    loop = ExperimentLoop(
        strategy=ReActPlannerStrategy(ExperimentPlanner(model=llm)),
        train_backend=train_backend, infer_backend=infer_backend,
    )
    cfg = TrainingConfig(loss="cross_entropy", optimizer="adamw", learning_rate=3e-4,
                         batch_size=32, epochs=args.tune_epochs, weight_decay=1e-4,
                         lr_scheduler="cosine")
    try:
        state = await loop.run(
            hypothesis=(f"Tune the search winner '{winner.name}' to close any "
                        "generalization gap on DeepLense Model_I."),
            train_ref=train_ref, val_ref=val_ref, architecture=winner,
            training_config=cfg, max_iterations=args.tune_iterations,
        )
    except ExperimentLoopError as exc:
        # Finished runs exist, so save them; the test set was never read. A local
        # error shows its traceback; a planner call error can carry request details.
        if isinstance(exc, RunFailedError):
            traceback.print_exception(exc.__cause__)
        return _save_partial(
            args.out, _partial_payload(exc.state, args.seed, winner, winner_val), exc)

    # Select on validation only, then touch the test set exactly once. A failure
    # here (test folder, test evaluation) must not lose the finished tuning runs.
    try:
        trajectory = trajectory_json(state)
        best_run = max(state.runs, key=lambda r: r.infer_result.accuracy)
        # The planner may switch the architecture while tuning (design_model), so
        # the run whose test numbers are reported is not always the winner it
        # started from. Compare the built model, not the name: a family-only
        # switch keeps the name.
        best_arch = best_run.architecture
        architecture_changed = _structure_key(best_arch) != _structure_key(winner)
        if architecture_changed:
            print(f"  note: the best-val run trained '{best_arch.name}' "
                  f"({best_arch.family.value}), a different model from the starting "
                  f"'{winner.name}' ({winner.family.value})", flush=True)
        test_ref = _ref(test_path, classes)
        ir = infer_backend.infer(best_run.train_result.weights_path, test_ref)
        ar = compute_analysis(ir, classes)
    except Exception as exc:
        traceback.print_exception(exc)
        return _save_partial(
            args.out, _partial_payload(state, args.seed, winner, winner_val), exc)

    out = {
        "stage": "tune", "seed": args.seed, "winner": winner.model_dump(mode="json"),
        "search_val_accuracy": winner_val,
        "trajectory": trajectory,
        "best_iteration": best_run.iteration,
        "best_architecture": best_arch.name,
        "best_architecture_spec": best_arch.model_dump(mode="json"),
        "architecture_changed": architecture_changed,
        "best_val_accuracy": best_run.infer_result.accuracy,
        "test": {"n_test": test_ref.num_samples, "test_accuracy": ir.accuracy,
                 "test_macro_auc": ar.macro_auc, "per_class": ar.per_class,
                 "confusion_matrix": ar.confusion_matrix},
    }
    with open(args.out, "w") as fh:
        json.dump(out, fh, indent=2)

    print("\n  trajectory:")
    for r in out["trajectory"]:
        print(f"    it{r['iteration']}: train={r['train_accuracy']:.4f} "
              f"val={r['val_accuracy']:.4f} gap={r['gap']:+.4f} -> {r['planner_action']}")
    print(f"\n  best iteration : it{out['best_iteration']} "
          f"val={out['best_val_accuracy']:.4f}")
    test_auc_str = f"{ar.macro_auc:.4f}" if ar.macro_auc is not None else "n/a"
    print(f"  HELD-OUT TEST  : acc={ir.accuracy:.4f} auc={test_auc_str} "
          f"(n={test_ref.num_samples}, evaluated once)")
    print(f"\nartifacts -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
