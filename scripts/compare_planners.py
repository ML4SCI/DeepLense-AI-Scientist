r"""Compare planners on paired training seeds with the same training-run budget.

Offline smoke test (scripted ReAct and synthetic metrics, no API or dataset):
    uv run python scripts/compare_planners.py --mock --out-dir results/smoke

Opt in to the tree-search baseline from #629:
    uv run python scripts/compare_planners.py --mock --include-tree \
        --out-dir results/tree_smoke

Measured run (Torch and hosted ReAct, requires OPENAI_API_KEY):
    uv run python scripts/compare_planners.py --data-root data/model1 \
        --train-dir train_small --val-dir val --test-root data/test \
        --seeds 0,1,2 --max-runs 4 --epochs 12 --out-dir results/comparison

Add an open-weight ReAct arm to the measured command with
``--planner-provider ollama --planner-model qwen3:8b``, or exercise it offline:
    uv run python scripts/compare_planners.py --mock --planner-provider ollama \
        --out-dir results/open_weight_smoke

For a comparison without hosted ReAct, add ``--skip-hosted``. For example:
    uv run python scripts/compare_planners.py --mock --skip-hosted --include-tree \
        --planner-provider ollama --out-dir results/local_smoke

Tree search and random search share a seeded proposer, so they can train the
same configurations initially; differences arise when their searches diverge.

Use a new output directory for each invocation. The baseline counts as run one.
Each completed arm is saved to <arm>/seed_<seed>.json immediately. These files
survive an interrupted run. Only a complete comparison produces comparison.json.
If a planner gives no valid decision, that arm stops and retains its completed
runs. The row records planner_failed and stop_reason so these outcomes count in
the comparison and the reason is preserved.
Epochs can change during tuning. Wall time covers the loop, including planning
and validation, but excludes the single held-out evaluation per arm and seed.
training_seconds covers every training call, including one that diverged and
completed no run. diverged_training_seconds reports that part on its own.
Intervals in comparison.json are 95% Student-t intervals across seeds (at least
three required). Paired differences subtract random search at the same seed.
When both ReAct arms run, paired_open_weight_minus_react also subtracts the
hosted arm from the open-weight arm.
When an arm stops early, matched_best_val_accuracy compares the two prefixes
at the shorter run count without another test evaluation.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import time
from itertools import combinations
from pathlib import Path

from pydantic_ai.exceptions import UnexpectedModelBehavior
from pydantic_ai.models import Model

from dlens import config as dlens_config
from dlens.agents._experiment_loop import (
    ExperimentLoop,
    PlannerStrategy,
    _split_params,
    best_run_by_val_accuracy,
)
from dlens.agents._experiment_planner import ExperimentPlanner, ReActPlannerStrategy
from dlens.agents._random_planner import RandomSearchPlannerStrategy
from dlens.agents._scripted_planner import make_scripted_planner_model
from dlens.agents._tree_planner import TreeSearchPlannerStrategy
from dlens.config import _llm_model_id, build_llm
from dlens.schemas._downstream import DatasetRef, TrainResult
from dlens.schemas._experiment import ExperimentState, PlannerAction, PlannerDecision
from dlens.schemas._model_design import ArchFamily, ArchitectureSpec, TrainingConfig
from dlens.tools._console import escape_unencodable_stdout
from dlens.tools._analysis import compute_analysis
from dlens.tools._inference import MockInferBackend
from dlens.tools._seed_intervals import seed_interval
from dlens.tools._torch_backends import TorchInferBackend, TorchTrainBackend
from dlens.tools._training import (
    MockTrainBackend,
    TrainBackend,
    TrainingDivergedError,
    build_dataset_ref,
    require_distinct_dirs,
)

HYPOTHESIS = (
    "Improve validation accuracy by tuning training parameters only. "
    "Keep the architecture, loss, optimizer and dataset fixed."
)


class TrainingOnly:
    """Keep all arms within the random baseline's training-only search space."""

    def __init__(self, strategy: PlannerStrategy):
        self.strategy = strategy
        self.name = strategy.name
        self.decision_source = getattr(strategy, "decision_source", "planner")
        self.planner_seconds = 0.0
        self.stopped_out_of_scope = False
        self.planner_failed = False

    async def decide(self, state: ExperimentState) -> PlannerDecision:
        start = time.perf_counter()
        try:
            decision = await self.strategy.decide(state)
        except UnexpectedModelBehavior as exc:
            self.planner_failed = True
            return PlannerDecision(
                action=PlannerAction.STOP,
                rationale=f"Planner gave no valid decision: {exc}",
            )
        finally:
            self.planner_seconds += time.perf_counter() - start
        if decision.action in (PlannerAction.REPORT, PlannerAction.STOP):
            return decision
        arch, cfg, _ = _split_params(decision.updated_params)
        if decision.action != PlannerAction.TRAIN or arch or {"loss", "optimizer"} & cfg.keys():
            self.stopped_out_of_scope = True
            return PlannerDecision(
                action=PlannerAction.STOP,
                rationale="Proposal outside the training-only comparison space.",
                planner_decision=decision,
            )
        return decision


class TimedTraining:
    """Measure each backend call separately from validation and planning."""

    def __init__(self, backend: TrainBackend):
        self.backend = backend
        self.name = backend.name
        self.seconds: list[float] = []  # one entry per completed run
        self.diverged_seconds: list[float] = []

    def train(
        self, dataset: DatasetRef, architecture: ArchitectureSpec, config: TrainingConfig
    ) -> TrainResult:
        start = time.perf_counter()
        try:
            result = self.backend.train(dataset, architecture, config)
        except TrainingDivergedError:
            self.diverged_seconds.append(time.perf_counter() - start)
            raise
        self.seconds.append(time.perf_counter() - start)
        return result


def _strategies(
    seed: int,
    mock: bool,
    model: str | None,
    *,
    skip_hosted: bool = False,
    include_tree: bool = False,
    tree_branching: int = 3,
    tree_max_depth: int = 3,
) -> dict[str, PlannerStrategy]:
    strategies: dict[str, PlannerStrategy] = {}
    if not skip_hosted:
        if mock:
            llm = make_scripted_planner_model(
                [
                    {
                        "action": "train",
                        "updated_params": {"dropout": 0.3},
                        "rationale": "Try dropout.",
                    },
                    {
                        "action": "train",
                        "updated_params": {"augment": True},
                        "rationale": "Try flips.",
                    },
                ]
            )
        else:
            llm = build_llm(model)
        strategies["react"] = ReActPlannerStrategy(ExperimentPlanner(model=llm))
    strategies["random"] = RandomSearchPlannerStrategy(seed=seed)
    if include_tree:
        strategies["tree"] = TreeSearchPlannerStrategy(
            seed=seed, branching=tree_branching, max_depth=tree_max_depth
        )
    return strategies


async def _run_arm(
    *,
    arm: str,
    strategy: PlannerStrategy,
    seed: int,
    train: DatasetRef,
    val: DatasetRef,
    test: DatasetRef,
    args: argparse.Namespace,
) -> dict:
    backend = (
        MockTrainBackend()
        if args.mock
        else TorchTrainBackend(output_root=str(args.out_dir / arm / f"seed_{seed}"), seed=seed)
    )
    timed = TimedTraining(backend)
    infer = MockInferBackend() if args.mock else TorchInferBackend()
    planner = TrainingOnly(strategy)
    loop = ExperimentLoop(strategy=planner, train_backend=timed, infer_backend=infer)
    start = time.perf_counter()
    state = await loop.run(
        hypothesis=HYPOTHESIS,
        train_ref=train,
        val_ref=val,
        architecture=ArchitectureSpec(
            name="resnet34",
            family=ArchFamily.RESNET,
            input_shape=train.image_shape,
            num_classes=train.num_classes,
        ),
        training_config=TrainingConfig(loss="cross_entropy", batch_size=32, epochs=args.epochs),
        max_iterations=args.max_runs,
    )
    wall = time.perf_counter() - start
    best = best_run_by_val_accuracy(state)
    if best is None:
        raise RuntimeError(f"No usable validation accuracy for {arm} at seed {seed}")

    # Only the selected checkpoint sees the held-out split.
    prediction = infer.infer(best.train_result.weights_path, test)
    score = compute_analysis(prediction, test.class_names)
    trajectory = []
    peak = float("-inf")
    for run, seconds in zip(state.runs, timed.seconds, strict=True):
        accuracy = run.analysis_result.accuracy
        peak = max(peak, accuracy)
        trajectory.append(
            {
                "iteration": run.iteration,
                "training_config": run.training_config.model_dump(mode="json"),
                "epochs_run": run.train_result.epochs_run,
                "training_seconds": seconds,
                "train_accuracy": run.train_result.metrics.get("train_accuracy"),
                "val_accuracy": accuracy,
                "best_val_accuracy": peak,
                "decision": run.planner_decision.model_dump(mode="json"),
            }
        )
    provenance = best.train_result.provenance
    row = {
        "arm": arm,
        "seed": seed,
        "provenance": provenance.model_dump(mode="json") if provenance else None,
        "training_runs": len(state.runs),
        "epochs_run": sum(run.train_result.epochs_run for run in state.runs),
        "training_seconds": sum(timed.seconds) + sum(timed.diverged_seconds),
        "diverged_training_seconds": sum(timed.diverged_seconds, 0.0),
        "planner_seconds": planner.planner_seconds,
        "wall_seconds": wall,
        "stopped_out_of_scope": planner.stopped_out_of_scope,
        "planner_failed": planner.planner_failed,
        "stop_reason": state.runs[-1].planner_decision.rationale,
        "best_iteration": best.iteration,
        "weights_path": best.train_result.weights_path,
        "best_val_accuracy": best.analysis_result.accuracy,
        "test_accuracy": score.accuracy,
        "trajectory": trajectory,
    }
    if isinstance(strategy, TreeSearchPlannerStrategy):
        strategy.finalize(state)
        row.update(
            tree_branching=strategy.branching,
            tree_max_depth=strategy.max_depth,
            tree=strategy.trace(),
        )
    return row


def _paired_difference(by_seed: list[dict], arm: str, reference: str) -> dict:
    """Compare each arm with its reference at the same seed."""
    pairs = [(group[arm], group[reference]) for group in by_seed]
    matched = [min(a["training_runs"], b["training_runs"]) for a, b in pairs]
    return {
        "best_val_accuracy": seed_interval(
            [a["best_val_accuracy"] - b["best_val_accuracy"] for a, b in pairs]
        ),
        "test_accuracy": seed_interval([a["test_accuracy"] - b["test_accuracy"] for a, b in pairs]),
        "matched_runs": matched,
        "matched_best_val_accuracy": seed_interval(
            [
                a["trajectory"][n - 1]["best_val_accuracy"]
                - b["trajectory"][n - 1]["best_val_accuracy"]
                for (a, b), n in zip(pairs, matched, strict=True)
            ]
        ),
    }


def _summary(by_seed: list[dict]) -> dict:
    """Pair within each seed, including a comparison at equal completed run counts."""
    metrics = (
        "best_val_accuracy",
        "test_accuracy",
        "training_runs",
        "epochs_run",
        "training_seconds",
        "diverged_training_seconds",
        "planner_seconds",
        "wall_seconds",
    )
    arms = {}
    paired = {}
    for arm in by_seed[0]:
        rows = [group[arm] for group in by_seed]
        arms[arm] = {key: seed_interval([row[key] for row in rows]) for key in metrics}
        if arm == "random":
            continue
        paired[arm] = _paired_difference(by_seed, arm, "random")
    summary = {"arms": arms, "paired_minus_random": paired}
    if "open_weight" in arms and "react" in arms:
        summary["paired_open_weight_minus_react"] = _paired_difference(
            by_seed, "open_weight", "react"
        )
    return summary


def _datasets(
    parser: argparse.ArgumentParser, args: argparse.Namespace
) -> tuple[DatasetRef, DatasetRef, DatasetRef]:
    classes = [s.strip() for s in args.classes.split(",")]
    if len(classes) < 2 or not all(classes) or len(classes) != len(set(classes)):
        parser.error("--classes requires at least two unique, nonempty names")
    if args.mock:
        if args.test_root or args.model:
            parser.error("--mock does not use --test-root or --model")
        return tuple(
            DatasetRef(root=name, class_names=classes, image_shape=(16, 16), num_samples=12)
            for name in ("train", "val", "test")
        )
    if not args.test_root:
        parser.error("--test-root is required with --data-root")
    paths = {
        "--train-dir": args.data_root.expanduser() / args.train_dir,
        "--val-dir": args.data_root.expanduser() / args.val_dir,
        "--test-root": args.test_root.expanduser(),
    }
    for (flag_a, a), (flag_b, b) in combinations(paths.items(), 2):
        require_distinct_dirs(parser, flag_a, str(a), flag_b, str(b))
    return tuple(build_dataset_ref(str(path), classes) for path in paths.values())


def _open_weight_model(args: argparse.Namespace) -> Model:
    if args.mock:
        return make_scripted_planner_model(
            [
                {
                    "action": "train",
                    "updated_params": {"dropout": 0.15},
                    "rationale": "Try dropout.",
                },
                {
                    "action": "train",
                    "updated_params": {"weight_decay": 0.001},
                    "rationale": "Try weight decay.",
                },
            ]
        )
    return build_llm(args.planner_model, provider=args.planner_provider, port=args.planner_port)


def _write_json(path: Path, payload: dict) -> None:
    """Publish only complete, strictly serializable results."""
    text = json.dumps(payload, indent=2, allow_nan=False) + "\n"
    temporary = path.with_suffix(".json.tmp")
    try:
        temporary.write_text(text, encoding="utf-8")
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


async def main(argv: list[str] | None = None) -> int:
    escape_unencodable_stdout()
    parser = argparse.ArgumentParser(description="Paired comparison of experiment planners")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--mock", action="store_true", help="Offline scripted smoke test")
    mode.add_argument("--data-root", type=Path, help="Real Torch training")
    parser.add_argument(
        "--train-dir", default="train_small",
        help="Folder with the training images, inside --data-root (default: %(default)s).",
    )
    parser.add_argument(
        "--val-dir", default="val",
        help="Folder with the validation images, inside --data-root (default: %(default)s).",
    )
    parser.add_argument(
        "--test-root", type=Path,
        help="Folder with the test images; required with --data-root, refused with --mock.",
    )
    parser.add_argument(
        "--classes", default="no_sub,cdm,axion",
        help="At least two class names separated by commas; the images are called "
        "<class>_*.npy (default: %(default)s).",
    )
    parser.add_argument("--model", help="Hosted ReAct model (defaults to DLENS_LLM)")
    parser.add_argument(
        "--skip-hosted",
        action="store_true",
        help="Omit hosted ReAct (requires --planner-provider or --include-tree)",
    )
    parser.add_argument(
        "--planner-provider",
        choices=dlens_config.OPEN_WEIGHT_PROVIDERS,
        help="Add a ReAct comparison arm served by this open-weight provider",
    )
    parser.add_argument(
        "--planner-model", help="Open-weight model id/tag (provider default if unset)"
    )
    parser.add_argument(
        "--planner-port", help="Local planner server port (provider default if unset)"
    )
    parser.add_argument(
        "--seeds", default="0,1,2",
        help="Seeds separated by commas; every planner runs once per seed "
        "(default: %(default)s).",
    )
    parser.add_argument(
        "--max-runs", type=int, default=4, help="Per arm and seed, including baseline"
    )
    parser.add_argument("--epochs", type=int, default=12, help="Baseline epochs")
    parser.add_argument("--include-tree", action="store_true", help="Compare tree search too")
    parser.add_argument("--tree-branching", type=int, help="Tree children per node (default 3)")
    parser.add_argument("--tree-max-depth", type=int, help="Maximum tree depth (default 3)")
    parser.add_argument(
        "--out-dir", required=True, type=Path, help="New directory for this comparison"
    )
    args = parser.parse_args(argv)
    if args.skip_hosted:
        if args.model is not None:
            parser.error("--model cannot be used with --skip-hosted")
        if args.planner_provider is None and not args.include_tree:
            parser.error("--skip-hosted requires --planner-provider or --include-tree")
    if args.planner_provider is None and (
        args.planner_model is not None or args.planner_port is not None
    ):
        parser.error("--planner-model and --planner-port require --planner-provider")
    if args.planner_provider == "openai_compatible" and args.planner_port is not None:
        parser.error(
            "--planner-port does not apply to --planner-provider openai_compatible; "
            "set the gateway address with DLENS_MODEL_BASE_URL instead"
        )
    try:
        seeds = [int(s) for s in args.seeds.split(",")]
    except ValueError:
        parser.error("--seeds requires comma-separated integers")
    if len(seeds) != len(set(seeds)) or any(not 0 <= s < 2**64 for s in seeds):
        parser.error("--seeds requires distinct unsigned 64-bit integers")
    if args.max_runs < 1 or not 1 <= args.epochs <= 1000:
        parser.error("--max-runs must be positive and --epochs must be between 1 and 1000")
    if not args.include_tree and (
        args.tree_branching is not None or args.tree_max_depth is not None
    ):
        parser.error("--tree-branching and --tree-max-depth require --include-tree")
    for name, value in (
        ("--tree-branching", args.tree_branching),
        ("--tree-max-depth", args.tree_max_depth),
    ):
        if value is not None and value < 1:
            parser.error(f"{name} must be at least 1")
    args.out_dir = args.out_dir.expanduser()
    if args.out_dir.exists():
        parser.error("--out-dir must be a new directory")
    train, val, test = _datasets(parser, args)
    model = None
    if not args.skip_hosted:
        model = "scripted" if args.mock else _llm_model_id(args.model)
    local_llm = _open_weight_model(args) if args.planner_provider else None
    result_paths = []
    for seed in seeds:
        strategies = _strategies(
            seed,
            args.mock,
            model,
            skip_hosted=args.skip_hosted,
            include_tree=args.include_tree,
            tree_branching=args.tree_branching or 3,
            tree_max_depth=args.tree_max_depth or 3,
        )
        if not result_paths:
            # Reserve a fresh directory only after planner credentials are checked.
            args.out_dir.mkdir(parents=True)
        paths = {}
        if local_llm is not None:
            # The model client is shared, while each seed gets a fresh planner.
            strategies["open_weight"] = ReActPlannerStrategy(ExperimentPlanner(model=local_llm))
        for arm, strategy in strategies.items():
            print(f"Comparing {arm} on seed {seed}", flush=True)
            row = await _run_arm(
                strategy=strategy, seed=seed, train=train, val=val, test=test, args=args, arm=arm
            )
            if arm == "open_weight":
                row["planner"] = {
                    "provider": args.planner_provider,
                    "model": "scripted" if args.mock else local_llm.model_name,
                }
            path = args.out_dir / arm / f"seed_{seed}.json"
            path.parent.mkdir(exist_ok=True)
            _write_json(path, row)
            paths[arm] = path
        result_paths.append(paths)

    groups = [
        {arm: json.loads(path.read_text(encoding="utf-8")) for arm, path in paths.items()}
        for paths in result_paths
    ]
    report = {
        "mode": "mock" if args.mock else "torch",
        "seeds": seeds,
        "max_runs": args.max_runs,
        "baseline_epochs": args.epochs,
        "architecture": "resnet34",
        "hypothesis": HYPOTHESIS,
        "react_model": model,
        "datasets": {
            name: ref.model_dump(mode="json")
            for name, ref in {"train": train, "val": val, "test": test}.items()
        },
        "runs": groups,
        "summary": _summary(groups),
    }
    path = args.out_dir / "comparison.json"
    _write_json(path, report)
    print(f"Planner comparison ({report['mode']}) -> {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
