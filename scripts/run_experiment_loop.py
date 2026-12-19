"""REAL closed-loop experiment-planner run on DeepLense Model_I data — no mocks.

Starts from the configuration that overfit in the baseline classification run
(resnet34, no regularization) and lets the ReAct planner (gpt-5.2) iterate:
observe train-vs-val metrics -> decide ONE change -> retrain -> re-score.

Usage:
    OPENAI_API_KEY=... uv run python scripts/run_experiment_loop.py \
        --data-root ~/data/model1 --train-dir train_small --model gpt-5.2

For the offline planner, use --strategy random --planner-seed 42. The seed
controls proposals only. Training still uses the real Torch backend. Random
runs write experiment_loop_random.json and loop_runs_random/ by default.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import time

from dlens.agents._experiment_loop import ExperimentLoop
from dlens.agents._experiment_planner import ExperimentPlanner, ReActPlannerStrategy
from dlens.agents._models import OpenAIModel
from dlens.agents._random_planner import RandomSearchPlannerStrategy
from dlens.schemas._model_design import ArchFamily, ArchitectureSpec, TrainingConfig
from dlens.tools._torch_backends import TorchInferBackend, TorchTrainBackend
from dlens.tools._training import build_dataset_ref as _ref
from dlens.tools._training import require_distinct_dirs


async def main() -> int:
    p = argparse.ArgumentParser(description="Closed-loop experiment planner (real run)")
    p.add_argument("--data-root", required=True)
    p.add_argument("--train-dir", default="train_small", help="Subdir with the training subset.")
    p.add_argument("--val-dir", default="val")
    p.add_argument("--classes", default="no_sub,cdm,axion")
    p.add_argument("--strategy", choices=("react", "random"), default="react")
    p.add_argument("--planner-seed", type=int, help="Nonnegative random search seed (default 0).")
    p.add_argument("--model", default="gpt-5.2", help="Ignored with --strategy random.")
    p.add_argument("--max-iterations", type=int, default=4)
    p.add_argument("--epochs", type=int, default=12, help="Baseline epochs (iteration 0).")
    p.add_argument("--out-json", default=None)
    p.add_argument(
        "--planner-diagnostics",
        action="store_true",
        help="Enable opt-in diagnostic_summary context in ExperimentPlanner.",
    )
    args = p.parse_args()
    random_search = args.strategy == "random"
    if random_search and args.planner_diagnostics:
        p.error("--planner-diagnostics requires the ReAct planner")
    if not random_search and args.planner_seed is not None:
        p.error("--planner-seed requires --strategy random")
    if args.planner_seed is not None and args.planner_seed < 0:
        p.error("--planner-seed must be nonnegative")
    classes = [c.strip() for c in args.classes.split(",")]
    if not all(classes) or len(set(classes)) != len(classes):
        p.error("--classes must contain unique, nonempty class names")

    filename = "experiment_loop_random.json" if random_search else "experiment_loop_trajectory.json"
    out = args.out_json or os.path.join(args.data_root, filename)
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)

    train_path = os.path.join(args.data_root, args.train_dir)
    val_path = os.path.join(args.data_root, args.val_dir)
    require_distinct_dirs(p, "--train-dir", train_path, "--val-dir", val_path)
    train_ref = _ref(train_path, classes)
    val_ref = _ref(val_path, classes)

    # Iteration-0 config: what overfit in the baseline run (no regularization).
    arch = ArchitectureSpec(
        name="resnet34", family=ArchFamily.RESNET,
        input_shape=train_ref.image_shape, channels=1, num_classes=len(classes),
    )
    cfg = TrainingConfig(
        loss="cross_entropy", optimizer="adamw", learning_rate=3e-4,
        batch_size=32, epochs=args.epochs, weight_decay=1e-4, lr_scheduler="cosine",
    )

    if random_search:
        seed = args.planner_seed or 0
        strategy = RandomSearchPlannerStrategy(seed=seed)
        label = f"random search (seed={seed})"
    else:
        planner = ExperimentPlanner(
            model=OpenAIModel(model_name=args.model),
            include_diagnostics=args.planner_diagnostics,
        )
        strategy = ReActPlannerStrategy(planner)
        label = args.model

    print(f"data: {train_ref.num_samples} train / {val_ref.num_samples} val "
          f"({len(classes)} classes, {train_ref.image_shape}px) | planner: {label}")

    run_dir = "loop_runs_random" if random_search else "loop_runs"
    loop = ExperimentLoop(
        strategy=strategy,
        train_backend=TorchTrainBackend(output_root=os.path.join(args.data_root, run_dir)),
        infer_backend=TorchInferBackend(),
    )
    t0 = time.monotonic()
    state = await loop.run(
        hypothesis=(
            "Starting from a resnet34 that overfits DeepLense Model_I (train>>val), "
            "can iterative planner-driven changes close the generalization gap?"
        ),
        train_ref=train_ref, val_ref=val_ref,
        architecture=arch, training_config=cfg,
        max_iterations=args.max_iterations,
    )
    wall = time.monotonic() - t0

    # ---- trajectory table ----
    print("\n" + "=" * 78)
    print(f"TRAJECTORY ({len(state.runs)} iterations, {wall/60:.1f} min total)")
    print(f"{'it':>2} | {'change chosen':<38} | {'train':>6} | {'val':>6} | {'gap':>6} | {'auc':>6}")
    for run in state.runs:
        tr_acc = run.train_result.metrics.get("train_accuracy", float("nan"))
        val_acc = run.infer_result.accuracy
        if val_acc is None:
            raise ValueError(f"Missing validation accuracy for iteration {run.iteration}.")
        auc = run.analysis_result.macro_auc
        auc_str = f"{auc:.4f}" if auc is not None else "nan"
        d = run.planner_decision
        change = "(baseline)" if run.iteration == 0 else "?"
        # the change shown on row i is what the PREVIOUS decision set up
        prev = state.runs[run.iteration - 1].planner_decision if run.iteration > 0 else None
        if prev is not None:
            change = json.dumps(prev.updated_params)[:38]
        print(f"{run.iteration:>2} | {change:<38} | {tr_acc:.4f} | {val_acc:.4f} | "
              f"{tr_acc - val_acc:.4f} | {auc_str}")
        if d is not None:
            print(f"     decision: {d.action.value} {json.dumps(d.updated_params)}")
            print(f"     reasoning: {d.rationale[:220]}")
    print("=" * 78)

    compact = {
        "include_diagnostics": args.planner_diagnostics,
        **state.model_dump(
            mode="json",
            exclude={"runs": {"__all__": {"infer_result": {"predictions", "probabilities", "true_labels"}}}},
        ),
    }
    if random_search:
        compact.update(
            strategy=strategy.name,
            planner_seed=seed,
            epochs_run=sum(run.train_result.epochs_run for run in state.runs),
            wall_seconds=wall,
        )
    with open(out, "w") as fh:
        json.dump(compact, fh, indent=2)
    print(f"trajectory -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
