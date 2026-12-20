"""Controlled baseline vs #475 recovery ArchitectureSearch comparison (M5).

Compares default ``ArchitectureSearch`` (fixed short budget, judge-only
shortlist, no time cap or final recheck) against the opt-in #475 recovery
configuration (``explore_k``, ``time_cap_s``/``probe_cost``,
``strategy="halving"``, and ``recheck_top_n``/``recheck_epochs``) on the
same dataset splits, candidate budget, and seed.

Supports two modes:
- ``--source <search.json>``: replays the recorded candidates and judge ranking
  from a saved run (such as ``docs/paper_run.json``) through real
  ``ArchitectureSearch`` + ``TorchTrainBackend`` + ``TorchInferBackend`` without
  needing an LLM API key.
- ``--live-llm``: runs live LLM candidate generation and judging alongside real
  ``TorchTrainBackend`` + ``TorchInferBackend``.

Usage:
    .venv/bin/python scripts/run_recovery_search_comparison.py \\
        --source docs/paper_run.json --data-root ~/GSoC/deeplense_data/model1 \\
        --train-dir train_small --val-dir val --out /tmp/m5_comparison.json
"""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import os
import time
import types
from pathlib import Path
from typing import Any, Optional

_REPO_ROOT = Path(__file__).resolve().parent.parent
PUBLISHED_ARTIFACTS = (
    _REPO_ROOT / "docs" / "paper_run.json",
    _REPO_ROOT / "docs" / "ai_scientist_run.json",
    _REPO_ROOT / "docs" / "model_comparison_results.json",
    _REPO_ROOT / "docs" / "ARCHITECTURE_SEARCH_RESULTS.md",
    _REPO_ROOT / "docs" / "AGENT_RELIABILITY.md",
    _REPO_ROOT / "docs" / "BROADER_SEARCH_RESULTS.md",
    _REPO_ROOT / "docs" / "BUDGET_FAIRNESS.md",
    _REPO_ROOT / "docs" / "CLASSIFICATION_RESULTS.md",
    _REPO_ROOT / "docs" / "MODEL_COMPARISON.md",
    _REPO_ROOT / "docs" / "PAPER_RUN_RESULTS.md",
    _REPO_ROOT / "docs" / "agent_reliability" / "e3b_paper_run.json",
    _REPO_ROOT / "docs" / "agent_reliability" / "e4_paper_run.json",
    _REPO_ROOT / "docs" / "agent_reliability" / "e4_expB_pilot.json",
    _REPO_ROOT / "docs" / "broader_search" / "e4_budget_validity.json",
    _REPO_ROOT / "docs" / "broader_search" / "e4_shortlist_50ep.json",
    _REPO_ROOT / "docs" / "broader_search" / "e4_rejected_10ep.json",
    _REPO_ROOT / "docs" / "broader_search" / "e4_rejected_25ep.json",
    _REPO_ROOT / "docs" / "broader_search" / "e4_rejected_50ep.json",
)


def _load_search_section(path: str) -> dict[str, Any]:
    """Load the ``search`` section from a saved run or standalone search JSON."""
    with open(os.path.expanduser(path), encoding="utf-8") as fh:
        data = json.load(fh)
    return data["search"] if "search" in data else data


def _specs_from_source(
    section: dict[str, Any],
    *,
    input_shape: tuple[int, int] = (150, 150),
    channels: int = 1,
    num_classes: int = 3,
):
    """Extract round-1 ArchitectureSpecs and their judge ranking order."""
    from dlens.schemas._model_design import ArchitectureSpec
    from dlens.tools._rank_validity import judge_ranks

    records = section.get("round_records")
    raw_candidates = (
        records[0]["proposed"]
        if records
        else (section.get("proposed") or section.get("candidates") or [])
    )
    specs: list[ArchitectureSpec] = []
    for raw in raw_candidates:
        specs.append(
            ArchitectureSpec.model_validate(
                {
                    "name": raw["name"],
                    "family": raw["family"],
                    "input_shape": raw.get("input_shape", list(input_shape)),
                    "channels": raw.get("channels", channels),
                    "num_classes": raw.get("num_classes", num_classes),
                    "depths": raw["depths"],
                    "widths": raw["widths"],
                    "physics_informed": raw.get("physics_informed", False),
                    "rationale": raw.get("rationale", ""),
                }
            )
        )
    ranks = judge_ranks(section)
    ranked_indices = [
        idx
        for idx, _ in sorted(
            ((i, ranks[s.name]) for i, s in enumerate(specs) if s.name in ranks),
            key=lambda item: item[1],
        )
    ]
    if not ranked_indices:
        ranked_indices = list(range(len(specs)))
    return specs, ranked_indices


class _ReplayGenerator:
    """Deterministic generator stub returning recorded candidates from --source."""

    def __init__(self, specs):
        self._specs = list(specs)

    async def arun(self, prompt: str, **kwargs):
        from dlens.agents._architecture_search import CandidateProposals

        return types.SimpleNamespace(
            output=CandidateProposals(
                candidates=list(self._specs),
                reasoning="Replayed recorded candidates from --source.",
            )
        )


class _ReplayJudge:
    """Deterministic judge stub returning recorded ranking indices from --source."""

    def __init__(self, ranking: list[int]):
        self._ranking = list(ranking)

    async def arun(self, prompt: str, **kwargs):
        from dlens.agents._architecture_search import JudgeVerdict

        return types.SimpleNamespace(
            output=JudgeVerdict(
                ranking=list(self._ranking),
                reasoning="Replayed recorded judge ranking from --source.",
            )
        )


class _RecordingTrainBackend:
    """Thin proxy recording saved checkpoint paths per (name, epochs) for --test-dir."""

    def __init__(self, inner):
        self._inner = inner
        self.weights_by_key: dict[tuple[str, int], str] = {}
        self.last_weights_by_name: dict[str, str] = {}

    def train(self, dataset, architecture, config):
        tr = self._inner.train(dataset, architecture, config)
        self.weights_by_key[(architecture.name, config.epochs)] = tr.weights_path
        self.last_weights_by_name[architecture.name] = tr.weights_path
        return tr


def summarize_comparison(
    baseline: dict[str, Any],
    recovery: dict[str, Any],
    *,
    baseline_wall_s: float,
    recovery_wall_s: float,
    baseline_test_accuracy: Optional[float] = None,
    recovery_test_accuracy: Optional[float] = None,
) -> dict[str, Any]:
    """Compute a side-by-side summary between baseline and recovery search dumps."""
    base_winner = baseline["winner"]["name"]
    rec_winner = recovery["winner"]["name"]
    base_val = float(baseline["winner_eval"]["val_accuracy"])
    rec_val = float(recovery["winner_eval"]["val_accuracy"])

    test_delta = (
        round(float(recovery_test_accuracy) - float(baseline_test_accuracy), 6)
        if baseline_test_accuracy is not None and recovery_test_accuracy is not None
        else None
    )

    base_evals = [ev for rnd in baseline.get("rounds", []) for ev in rnd]
    rec_evals = [ev for rnd in recovery.get("rounds", []) for ev in rnd]
    explored_names = {
        ev["name"]
        for ev in rec_evals
        if ev.get("source") == "explore"
    }
    recheck_evals = recovery.get("recheck_evals") or []
    pre_recheck_best = None
    finished_history = [
        ev
        for ev in rec_evals
        if not ev.get("timed_out") and math.isfinite(float(ev["val_accuracy"]))
    ]
    if finished_history:
        pre_recheck_best = max(
            finished_history, key=lambda ev: float(ev["val_accuracy"])
        )["name"]

    return {
        "baseline_winner": base_winner,
        "recovery_winner": rec_winner,
        "winner_changed": base_winner != rec_winner,
        "baseline_val_accuracy": round(base_val, 6),
        "recovery_val_accuracy": round(rec_val, 6),
        "val_accuracy_delta": round(rec_val - base_val, 6),
        "baseline_test_accuracy": round(float(baseline_test_accuracy), 6)
        if baseline_test_accuracy is not None
        else None,
        "recovery_test_accuracy": round(float(recovery_test_accuracy), 6)
        if recovery_test_accuracy is not None
        else None,
        "test_accuracy_delta": test_delta,
        "recovery_explored_won": rec_winner in explored_names,
        "recovery_recheck_flipped_winner": (
            bool(recheck_evals)
            and pre_recheck_best is not None
            and rec_winner != pre_recheck_best
        ),
        "baseline_evals": len(base_evals),
        "recovery_evals": len(rec_evals),
        "recovery_recheck_evals": len(recheck_evals),
        "recovery_timed_out_evals": sum(
            1 for ev in rec_evals if ev.get("timed_out")
        ),
        "baseline_wall_s": round(float(baseline_wall_s), 3),
        "recovery_wall_s": round(float(recovery_wall_s), 3),
    }


def format_markdown_report(payload: dict[str, Any]) -> str:
    """Format a concise Markdown summary from the comparison output JSON."""
    comp = payload["comparison"]
    cfg = payload["config"]
    lines = [
        "# Recovery Architecture Search Comparison (#475 M5)",
        "",
        f"- **Mode:** `{payload['mode']}`",
        f"- **Data:** train=`{cfg['train_dir']}` ({cfg['n_train']}), val=`{cfg['val_dir']}` ({cfg['n_val']})",
        f"- **Epochs:** baseline `{cfg['candidate_epochs']}`, halving rungs `{cfg['halving_rungs']}`, recheck `{cfg['recheck_epochs']}`",
        f"- **Recovery knobs:** `explore_k={cfg['explore_k']}`, `time_cap_s={cfg['time_cap_s']}`, `probe_cost={cfg['probe_cost']}`, `recheck_top_n={cfg['recheck_top_n']}`",
        "",
        "| Arm | Winner | Val Accuracy | Test Accuracy | History Evals | Recheck Evals | Wall (s) |",
        "|---|---|---:|---:|---:|---:|---:|",
        (
            f"| Baseline (default) | `{comp['baseline_winner']}` | "
            f"{comp['baseline_val_accuracy']:.4f} | "
            f"{comp['baseline_test_accuracy']:.4f}" if comp["baseline_test_accuracy"] is not None else
            f"| Baseline (default) | `{comp['baseline_winner']}` | "
            f"{comp['baseline_val_accuracy']:.4f} | -"
        )
        + f" | {comp['baseline_evals']} | 0 | {comp['baseline_wall_s']:.2f} |",
        (
            f"| Recovery (#475) | `{comp['recovery_winner']}` | "
            f"{comp['recovery_val_accuracy']:.4f} | "
            f"{comp['recovery_test_accuracy']:.4f}" if comp["recovery_test_accuracy"] is not None else
            f"| Recovery (#475) | `{comp['recovery_winner']}` | "
            f"{comp['recovery_val_accuracy']:.4f} | -"
        )
        + f" | {comp['recovery_evals']} | {comp['recovery_recheck_evals']} | {comp['recovery_wall_s']:.2f} |",
        "",
        f"- **Validation delta:** `{comp['val_accuracy_delta']:+.4f}`",
        f"- **Explored candidate won:** `{comp['recovery_explored_won']}`",
        f"- **Recheck flipped winner:** `{comp['recovery_recheck_flipped_winner']}`",
        f"- **Timed-out candidate evals:** `{comp['recovery_timed_out_evals']}`",
    ]
    return "\n".join(lines) + "\n"


def _parse_rungs(raw: Optional[str], candidate_epochs: int) -> list[int]:
    if not raw:
        first = max(1, candidate_epochs // 2)
        return [first, candidate_epochs] if first < candidate_epochs else [candidate_epochs]
    rungs = [int(part.strip()) for part in raw.split(",") if part.strip()]
    if not rungs or any(r < 1 for r in rungs):
        raise ValueError("--halving-rungs must contain positive integers")
    return rungs


def main(argv: Optional[list[str]] = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    mode_group = p.add_mutually_exclusive_group(required=True)
    mode_group.add_argument("--source", help="Saved search JSON to replay candidates/judge")
    mode_group.add_argument("--live-llm", action="store_true", help="Run live LLM generator and judge")
    p.add_argument("--data-root", required=True)
    p.add_argument("--train-dir", default="train_small")
    p.add_argument("--val-dir", default="val")
    p.add_argument("--test-dir", default=None)
    p.add_argument("--classes", default="no_sub,cdm,axion")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--n-candidates", type=int, default=4)
    p.add_argument("--top-k", type=int, default=2)
    p.add_argument("--max-rounds", type=int, default=1)
    p.add_argument("--candidate-epochs", type=int, default=6)
    p.add_argument("--explore-k", type=int, default=1)
    p.add_argument("--explore-seed", type=int, default=0)
    p.add_argument("--time-cap-s", type=float, default=None)
    p.add_argument("--probe-cost", action="store_true")
    p.add_argument("--halving-eta", type=int, default=2)
    p.add_argument("--halving-rungs", default=None, help="Comma-separated positive epoch rungs")
    p.add_argument("--recheck-top-n", type=int, default=2)
    p.add_argument("--recheck-epochs", type=int, default=None)
    p.add_argument("--out", required=True)
    p.add_argument("--md-out", default=None)
    args = p.parse_args(argv)

    def _guard_published(flag: str, raw_path: Optional[str]) -> None:
        if not raw_path:
            return
        resolved = Path(raw_path).expanduser().resolve()
        for published in PUBLISHED_ARTIFACTS:
            if resolved == published.resolve():
                p.error(
                    f"argument {flag}: refusing to overwrite the published artifact "
                    f"{published}; pass a separate output path"
                )

    _guard_published("--out", args.out)
    _guard_published("--md-out", args.md_out)
    if args.seed < 0:
        p.error("--seed must be nonnegative")
    if args.candidate_epochs < 1:
        p.error("--candidate-epochs must be >= 1")
    if args.source and args.max_rounds > 1:
        p.error("--source replay only supports --max-rounds 1 (use --live-llm for multi-round)")
    if args.recheck_top_n > 0 and args.recheck_epochs is None:
        args.recheck_epochs = max(args.candidate_epochs * 2, 1)
    if args.recheck_top_n == 0 and args.recheck_epochs is not None:
        p.error("--recheck-epochs requires --recheck-top-n > 0")
    try:
        halving_rungs = _parse_rungs(args.halving_rungs, args.candidate_epochs)
    except ValueError as exc:
        p.error(str(exc))

    classes = [c.strip() for c in args.classes.split(",")]
    if not all(classes) or len(set(classes)) != len(classes):
        p.error("--classes must contain unique, nonempty class names")

    from dlens.agents._architecture_search import ArchitectureSearch
    from dlens.tools._torch_backends import TorchInferBackend, TorchTrainBackend
    from dlens.tools._training import build_dataset_ref, require_distinct_dirs

    root = os.path.expanduser(args.data_root)
    train_path = os.path.join(root, args.train_dir)
    val_path = os.path.join(root, args.val_dir)
    require_distinct_dirs(p, "--train-dir", train_path, "--val-dir", val_path)
    train_ref = build_dataset_ref(train_path, classes)
    val_ref = build_dataset_ref(val_path, classes)
    test_ref = None
    if args.test_dir:
        test_path = os.path.join(root, args.test_dir)
        require_distinct_dirs(p, "--train-dir", train_path, "--test-dir", test_path)
        require_distinct_dirs(p, "--val-dir", val_path, "--test-dir", test_path)
        test_ref = build_dataset_ref(test_path, classes)

    generator = None
    judge = None
    mode = "live-llm"
    if args.source:
        mode = "replay-source"
        section = _load_search_section(args.source)
        specs, ranked = _specs_from_source(section, num_classes=len(classes))
        generator = _ReplayGenerator(specs)
        judge = _ReplayJudge(ranked)

    def _run_arm(tag: str, **extra_kwargs) -> tuple[dict[str, Any], float, Optional[float]]:
        raw_train_backend = TorchTrainBackend(
            output_root=os.path.join(root, f"m5_{tag}_runs"),
            seed=args.seed,
        )
        train_backend = _RecordingTrainBackend(raw_train_backend)
        infer_backend = TorchInferBackend()
        search = ArchitectureSearch(
            train_backend=train_backend,
            infer_backend=infer_backend,
            generator=generator,
            judge=judge,
            num_candidates=args.n_candidates,
            top_k=args.top_k,
            rounds=args.max_rounds,
            candidate_epochs=args.candidate_epochs,
            **extra_kwargs,
        )
        t0 = time.monotonic()
        result = asyncio.run(
            search.search(
                task_description=(
                    f"Classify {len(classes)}-class gravitational lensing images "
                    f"({', '.join(classes)})."
                ),
                train_ref=train_ref,
                val_ref=val_ref,
            )
        )
        wall_s = time.monotonic() - t0
        test_acc = None
        if test_ref is not None:
            winner_epochs = result.winner_eval.epochs_completed or args.candidate_epochs
            weights_path = train_backend.weights_by_key.get(
                (result.winner.name, winner_epochs)
            ) or train_backend.last_weights_by_name.get(result.winner.name)
            if weights_path:
                test_acc = float(infer_backend.infer(weights_path, test_ref).accuracy)
        return result.model_dump(exclude_none=True), wall_s, test_acc

    baseline_dump, baseline_wall_s, baseline_test_acc = _run_arm("baseline")
    recovery_dump, recovery_wall_s, recovery_test_acc = _run_arm(
        "recovery",
        explore_k=args.explore_k,
        explore_seed=args.explore_seed,
        time_cap_s=args.time_cap_s,
        probe_cost=args.probe_cost,
        strategy="halving",
        halving_eta=args.halving_eta,
        halving_rungs=halving_rungs,
        recheck_top_n=args.recheck_top_n,
        recheck_epochs=args.recheck_epochs,
    )

    source_label = args.source
    if args.source:
        try:
            source_label = (
                Path(args.source).expanduser().resolve().relative_to(_REPO_ROOT).as_posix()
            )
        except ValueError:
            source_label = args.source

    payload: dict[str, Any] = {
        "mode": mode,
        "source": source_label,
        "config": {
            "train_dir": args.train_dir,
            "val_dir": args.val_dir,
            "test_dir": args.test_dir,
            "n_train": train_ref.num_samples,
            "n_val": val_ref.num_samples,
            "n_test": test_ref.num_samples if test_ref else None,
            "seed": args.seed,
            "n_candidates": args.n_candidates,
            "top_k": args.top_k,
            "max_rounds": args.max_rounds,
            "candidate_epochs": args.candidate_epochs,
            "explore_k": args.explore_k,
            "explore_seed": args.explore_seed,
            "time_cap_s": args.time_cap_s,
            "probe_cost": args.probe_cost,
            "halving_eta": args.halving_eta,
            "halving_rungs": halving_rungs,
            "recheck_top_n": args.recheck_top_n,
            "recheck_epochs": args.recheck_epochs,
        },
        "baseline": baseline_dump,
        "recovery": recovery_dump,
        "comparison": summarize_comparison(
            baseline_dump,
            recovery_dump,
            baseline_wall_s=baseline_wall_s,
            recovery_wall_s=recovery_wall_s,
            baseline_test_accuracy=baseline_test_acc,
            recovery_test_accuracy=recovery_test_acc,
        ),
    }

    out_path = Path(args.out).expanduser()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    if args.md_out:
        md_path = Path(args.md_out).expanduser()
        md_path.parent.mkdir(parents=True, exist_ok=True)
        md_path.write_text(format_markdown_report(payload), encoding="utf-8")

    print(json.dumps(payload["comparison"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
