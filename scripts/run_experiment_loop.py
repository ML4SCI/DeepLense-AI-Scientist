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
import sys
import time
import traceback
from pathlib import Path

from dlens.agents._experiment_loop import ExperimentLoop, ExperimentLoopError, RunFailedError
from dlens.agents._experiment_planner import ExperimentPlanner, ReActPlannerStrategy
from dlens.agents._models import OpenAIModel
from dlens.config import needs_responses_api
from dlens.agents._random_planner import RandomSearchPlannerStrategy
from dlens.agents._tree_planner import TreeSearchPlannerStrategy
from dlens.schemas._dataset_plan import DatasetManifest
from dlens.schemas._downstream import DatasetRef
from dlens.schemas._model_design import ArchFamily, ArchitectureSpec, TrainingConfig
from dlens.tools._console import escape_unencodable_stdout
from dlens.tools._torch_backends import TorchInferBackend, TorchTrainBackend
from dlens.tools._training import build_dataset_ref as _ref
from dlens.tools._training import require_distinct_dirs
from dlens.tools._dataset_integrity import dataset_sha256_from_hashes, loader_file_sha256s
from dlens.tools._dataset_plan import load_manifest
from dlens.tools._run_manifest import build_run_manifest, write_run_manifest


def _build_openai_model(model_id: str):
    """Build the OpenAI model for an id (gpt-5.6* needs the Responses API)."""
    if needs_responses_api(model_id):
        from pydantic_ai.models.openai import OpenAIResponsesModel

        return OpenAIResponsesModel(model_id)
    return OpenAIModel(model_name=model_id)

def _load_matching_manifest(
    p: argparse.ArgumentParser, flag: str, manifest_arg: str, data_ref: DatasetRef
) -> DatasetManifest:
    """Load a dataset manifest and refuse it unless it describes ``data_ref`` (#782).

    The run manifest copies the seed from this file, so it must be a completed
    dataset for the same folder, class names and image size that is trained on.
    """
    try:
        manifest = load_manifest(manifest_arg)
        manifest_ref = manifest.to_dataset_ref()
    except (OSError, ValueError) as exc:
        p.error(f"{flag} {manifest_arg} can't be used: {exc}")

    target = Path(manifest_arg)
    manifest_dir = (target if target.is_dir() else target.parent).resolve()
    data_dir = Path(data_ref.root).resolve()
    if manifest_dir != data_dir:
        p.error(f"{flag} describes folder {manifest_dir}, not {data_dir}")
    if set(manifest_ref.class_names) != set(data_ref.class_names):
        p.error(
            f"{flag} class names {sorted(manifest_ref.class_names)} don't match "
            f"{sorted(data_ref.class_names)}"
        )
    if tuple(manifest_ref.image_shape) != tuple(data_ref.image_shape):
        p.error(
            f"{flag} image_shape {tuple(manifest_ref.image_shape)} doesn't match "
            f"{tuple(data_ref.image_shape)} in {data_dir}"
        )
    return manifest


def _dataset_file_hashes(
    p: argparse.ArgumentParser, flag: str, data_ref: DatasetRef
) -> dict[str, str]:
    """Hash each loader-visible file the run will use, for the run manifest (#867)."""
    try:
        return loader_file_sha256s(data_ref.root, data_ref.class_names)
    except (OSError, ValueError) as exc:
        p.error(f"{flag} {data_ref.root} can't be hashed for the run manifest: {exc}")


def _reject_copied_validation_images(
    p: argparse.ArgumentParser,
    train_ref: DatasetRef,
    train_hashes: dict[str, str],
    val_ref: DatasetRef,
    val_hashes: dict[str, str],
) -> None:
    """Stop when a validation image is a byte-for-byte copy of a training image (#1013)."""
    train_by_hash: dict[str, str] = {}
    for name, digest in sorted(train_hashes.items()):
        train_by_hash.setdefault(digest, name)
    copies = sorted(
        (name, train_by_hash[digest])
        for name, digest in val_hashes.items()
        if digest in train_by_hash
    )
    if copies:
        val_name, train_name = copies[0]
        p.error(
            f"--val-dir {val_ref.root} has {len(copies)} of {len(val_hashes)} images "
            f"that are byte-for-byte copies of --train-dir {train_ref.root} images, "
            f"for example {val_name} and {train_name}. Give each split its own images; "
            "dataset plans with the same seed can render the same images."
        )


async def main() -> int:
    escape_unencodable_stdout()
    p = argparse.ArgumentParser(description="Closed-loop experiment planner (real run)")
    p.add_argument(
        "--data-root", type=os.path.expanduser, required=True,
        help="Folder that holds the training and the validation folder; the trained "
        "models are saved there, and the results too if --out-json is not given.",
    )
    p.add_argument("--train-dir", default="train_small", help="Subdir with the training subset.")
    p.add_argument(
        "--val-dir", default="val",
        help="Folder with the validation images, inside --data-root (default: %(default)s).",
    )
    p.add_argument(
        "--classes", default="no_sub,cdm,axion",
        help="Class names separated by commas; the images are called <class>_*.npy "
        "(default: %(default)s).",
    )
    p.add_argument(
        "--strategy", choices=("react", "random", "tree"), default="react",
        help="Who decides what to change after each training: react asks a language "
        "model, random and tree search without one (default: %(default)s).",
    )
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
    p.add_argument(
        "--max-iterations", type=int, default=4,
        help="At most this many trainings, the first one included (default: %(default)s).",
    )
    p.add_argument("--epochs", type=int, default=12, help="Baseline epochs (iteration 0).")
    p.add_argument(
        "--out-json", type=os.path.expanduser, default=None,
        help=(
            "New trajectory JSON path. Neither this file nor its .run_manifest.json "
            "sibling may already exist. Use a fresh --out-json for subsequent runs "
            "when the default output is taken."
        ),
    )
    p.add_argument(
        "--train-manifest",
        type=os.path.expanduser,
        default=None,
        help=(
            "Optional dataset manifest path or directory for training data. "
            "Must be a completed manifest for the --train-dir folder."
        ),
    )
    p.add_argument(
        "--val-manifest",
        type=os.path.expanduser,
        default=None,
        help=(
            "Optional dataset manifest path or directory for validation data. "
            "Must be a completed manifest for the --val-dir folder."
        ),
    )
    p.add_argument(
        "--write-run-manifest",
        action="store_true",
        help=(
            "Write a reproducibility run manifest next to the trajectory JSON. "
            "It records a SHA-256 digest of the --train-dir and --val-dir "
            "folders, which reads every file once before training, and stops "
            "if a --val-dir image is a byte-for-byte copy of a --train-dir image."
        ),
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
    if not os.path.isdir(args.data_root):
        p.error(f"--data-root does not exist or is not a directory: {args.data_root}")
    if not 1 <= args.epochs <= 1000:
        p.error(f"argument --epochs: must be between 1 and 1000 (got {args.epochs})")
    if args.max_iterations < 1:
        p.error("--max-iterations must be >= 1")
    if (args.train_manifest or args.val_manifest) and not args.write_run_manifest:
        p.error("--train-manifest and --val-manifest require --write-run-manifest")
    random_search = args.strategy == "random"
    tree_search = args.strategy == "tree"
    if (random_search or tree_search) and args.planner_diagnostics:
        p.error("--planner-diagnostics requires the ReAct planner")
    if (random_search or tree_search) and args.shadow_planner:
        p.error("--shadow-planner requires the ReAct planner")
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
    if os.path.isdir(out):
        p.error(
            f"argument --out-json: {out} is a directory; "
            f"pass a file path such as {os.path.join(out, filename)}"
        )
    manifest_path = os.path.splitext(out)[0] + ".run_manifest.json"
    for path in (out, manifest_path):
        if os.path.exists(path):
            p.error(f"Output file {path} already exists; choose a new output path with --out-json.")
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)

    train_path = os.path.join(args.data_root, args.train_dir)
    val_path = os.path.join(args.data_root, args.val_dir)
    require_distinct_dirs(p, "--train-dir", train_path, "--val-dir", val_path)
    train_ref = _ref(train_path, classes)
    val_ref = _ref(val_path, classes)

    train_manifest = None
    val_manifest = None
    dataset_digests = None

    if args.write_run_manifest:
        if args.train_manifest:
            train_manifest = _load_matching_manifest(
                p, "--train-manifest", args.train_manifest, train_ref
            )

        if args.val_manifest:
            val_manifest = _load_matching_manifest(
                p, "--val-manifest", args.val_manifest, val_ref
            )

        # Hash the folders themselves, never a dataset manifest's value, and do
        # it before training so a folder problem stops the run early (#867).
        # The same per-file hashes show validation images copied from training
        # (#1013), so each file is read only once.
        train_hashes = _dataset_file_hashes(p, "--train-dir", train_ref)
        val_hashes = _dataset_file_hashes(p, "--val-dir", val_ref)
        _reject_copied_validation_images(p, train_ref, train_hashes, val_ref, val_hashes)
        dataset_digests = {
            "training": dataset_sha256_from_hashes(train_hashes),
            "validation": dataset_sha256_from_hashes(val_hashes),
        }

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
            model=_build_openai_model(args.model),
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
    error_class = failure = None
    try:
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
    except ExperimentLoopError as exc:
        # Keep the completed runs, but still exit 1 below.
        state = exc.state
        error_class = type(exc.__cause__).__name__
        failure = str(exc)
        if isinstance(exc, RunFailedError):
            # A local error, so show all of it. A planner error can carry request details.
            traceback.print_exception(exc.__cause__)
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
    if error_class is not None:
        compact.update(completed=False, error_class=error_class)
    with open(out, "w") as fh:
        json.dump(compact, fh, indent=2)
    print(f"trajectory -> {out}")
    if error_class is not None:
        # No run manifest: it describes a completed experiment-loop run.
        print(f"{failure}; the run is incomplete", file=sys.stderr)
        return 1
    if args.write_run_manifest:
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
            dataset_digests=dataset_digests,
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
