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
from dlens.agents._tree_planner import TreeSearchPlannerStrategy
from dlens.schemas._model_design import ArchFamily, ArchitectureSpec, TrainingConfig
from dlens.tools._torch_backends import TorchInferBackend, TorchTrainBackend
from dlens.tools._training import build_dataset_ref as _ref
from dlens.tools._training import require_distinct_dirs
from dlens.tools._dataset_plan import load_manifest
from dlens.tools._run_manifest import build_run_manifest, write_run_manifest


async def main() -> int:
    p = argparse.ArgumentParser(description="Closed-loop experiment planner (real run)")
    p.add_argument("--data-root", required=True)
    p.add_argument("--train-dir", default="train_small", help="Subdir with the training subset.")
    p.add_argument("--val-dir", default="val")
    p.add_argument("--classes", default="no_sub,cdm,axion")
    p.add_argument("--strategy", choices=("react", "random", "tree"), default="react")
    p.add_argument(
        "--planner-seed", type=int,
        help="Nonnegative seed for --strategy random or tree (default 0).",
    )
    p.add_argument(
        "--tree-branching", type=int,
        help="Children added per expanded node with --strategy tree (default 3).",
    )
    p.add_argument(
        "--tree-max-depth", type=int,
        help="Deepest level a node is expanded with --strategy tree (default 3).",
    )
    p.add_argument("--model", default="gpt-5.2", help="Ignored with --strategy random or tree.")
    p.add_argument("--max-iterations", type=int, default=4)
    p.add_argument("--epochs", type=int, default=12, help="Baseline epochs (iteration 0).")
    p.add_argument("--out-json", default=None)
    p.add_argument(
        "--train-manifest",
        default=None,
        help="Optional dataset manifest path or directory for training data.",
    )
    p.add_argument(
        "--val-manifest",
        default=None,
        help="Optional dataset manifest path or directory for validation data.",
    )
    p.add_argument(
        "--write-run-manifest",
        action="store_true",
        help="Write a reproducibility run manifest next to the trajectory JSON.",
    )
    p.add_argument(
        "--planner-diagnostics",
        action="store_true",
        help="Enable opt-in diagnostic_summary context in ExperimentPlanner.",
    )
    p.add_argument(
        "--shadow-planner",
        action="store_true",
        help=(
            "Record an unapplied LLM recommendation at a pre-planner "
            "guard stop. Makes at most one extra planner invocation "
            "per run and may incur additional API costs."
        ),
    )
    args = p.parse_args()
    if (args.train_manifest or args.val_manifest) and not args.write_run_manifest:
        p.error("--train-manifest and --val-manifest require --write-run-manifest")
    random_search = args.strategy == "random"
    tree_search = args.strategy == "tree"
    if (random_search or tree_search) and args.planner_diagnostics:
        p.error("--planner-diagnostics requires the ReAct planner")
    if not (random_search or tree_search) and args.planner_seed is not None:
        p.error("--planner-seed requires --strategy random or tree")
    if not tree_search and (args.tree_branching is not None or args.tree_max_depth is not None):
        p.error("--tree-branching and --tree-max-depth require --strategy tree")
    if args.tree_branching is not None and args.tree_branching < 1:
        p.error("--tree-branching must be at least 1")
    if args.tree_max_depth is not None and args.tree_max_depth < 1:
        p.error("--tree-max-depth must be at least 1")
    if args.planner_seed is not None and args.planner_seed < 0:
        p.error("--planner-seed must be nonnegative")
    classes = [c.strip() for c in args.classes.split(",")]
    if not all(classes) or len(set(classes)) != len(classes):
        p.error("--classes must contain unique, nonempty class names")

    filename = {
        "random": "experiment_loop_random.json",
        "tree": "experiment_loop_tree.json",
    }.get(args.strategy, "experiment_loop_trajectory.json")
    out = args.out_json or os.path.join(args.data_root, filename)
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)

    train_path = os.path.join(args.data_root, args.train_dir)
    val_path = os.path.join(args.data_root, args.val_dir)
    require_distinct_dirs(p, "--train-dir", train_path, "--val-dir", val_path)
    train_ref = _ref(train_path, classes)
    val_ref = _ref(val_path, classes)

    train_manifest = None
    val_manifest = None

    if args.write_run_manifest:
        if args.train_manifest:
            train_manifest = load_manifest(args.train_manifest)

        if args.val_manifest:
            val_manifest = load_manifest(args.val_manifest)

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
    elif tree_search:
        seed = args.planner_seed or 0
        branching = args.tree_branching or 3
        max_depth = args.tree_max_depth or 3
        strategy = TreeSearchPlannerStrategy(seed=seed, branching=branching, max_depth=max_depth)
        label = f"tree search (seed={seed}, branching={branching}, max depth={max_depth})"
    else:
        planner = ExperimentPlanner(
            model=OpenAIModel(model_name=args.model),
            include_diagnostics=args.planner_diagnostics,
        )
        strategy = ReActPlannerStrategy(planner)
        label = args.model

    print(f"data: {train_ref.num_samples} train / {val_ref.num_samples} val "
          f"({len(classes)} classes, {train_ref.image_shape}px) | planner: {label}")

    run_dir = {"random": "loop_runs_random", "tree": "loop_runs_tree"}.get(
        args.strategy, "loop_runs"
    )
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
        shadow_planner=args.shadow_planner,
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
    if tree_search:
        strategy.finalize(state)
        compact.update(
            strategy=strategy.name,
            planner_seed=seed,
            tree_branching=branching,
            tree_max_depth=max_depth,
            epochs_run=sum(run.train_result.epochs_run for run in state.runs),
            wall_seconds=wall,
            tree=strategy.trace(),
        )
    with open(out, "w") as fh:
        json.dump(compact, fh, indent=2)
    print(f"trajectory -> {out}")
    if args.write_run_manifest:
        manifest_path = os.path.splitext(out)[0] + ".run_manifest.json"

        manifest = build_run_manifest(
            manifest_path=manifest_path,
            state=state,
            datasets={
                "training": train_ref,
                "validation": val_ref,
            },
            dataset_manifests={
                name: dataset_manifest
                for name, dataset_manifest in {
                    "training": train_manifest,
                    "validation": val_manifest,
                }.items()
                if dataset_manifest is not None
            },
            stage_records={
                "trajectory": out,
                **{
                    name: (
                        os.path.join(dataset_manifest_path, "manifest.json")
                        if os.path.isdir(dataset_manifest_path)
                        else dataset_manifest_path
                    )
                    for name, dataset_manifest_path in {
                        "training_dataset": args.train_manifest,
                        "validation_dataset": args.val_manifest,
                    }.items()
                    if dataset_manifest_path is not None
                },
            },
            planner_model=args.model if args.strategy == "react" else None,
            planner_seed=seed if random_search or tree_search else None,
        )

        manifest_path = write_run_manifest(manifest, manifest_path)
        print(f"run manifest -> {manifest_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
