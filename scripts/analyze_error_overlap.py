"""Measure sample-level error overlap between Model I checkpoints.

Compare the five checkpoints from #360 (set A) with the five from
#426 (set B) using saved schema-v2 validation predictions. Supply
each set in seed order 0 through 4.

All ten artifacts must contain the same 3,600 validation images in
the same order, with matching labels and class definitions. Checkpoint
identities are checked against the published run summaries.

For each true class, the expected number of shared errors under
independence is errors_a * errors_b / n, where n is the class size.
The pair score is the unweighted mean of 100 * (observed - expected) / n
across the three classes, expressed in percentage points.

The JSON report contains all 45 unique checkpoint pairs. The primary
contrast (contrast_pp) is the mean score of the five matching-seed
pairs minus that of the twenty different-seed pairs across sets.
The twenty within-set pairs provide additional context.

Pairs share checkpoints, so the comparison is descriptive.

The analysis runs offline without training or inference. Supply a new
output path. If writing fails, cleanup of the incomplete report is
attempted before propagating the error.
"""

import argparse
import json
import sys
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path
from statistics import mean

import numpy as np

from dlens.tools._calibration import validate_probabilities_payload


@dataclass(frozen=True, eq=False)
class Checkpoint:
    filenames: tuple[str, ...]
    labels: np.ndarray
    errors: np.ndarray


def load_checkpoint(
    path: Path,
    *,
    expected_seed: int | None = None,
    expected_hash: str | None = None,
) -> Checkpoint:
    """Load saved Model I validation decisions, preserving ties."""
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))

        if isinstance(raw, dict) and not isinstance(raw.get("true_labels"), list):
            raise ValueError("Expected a list of true labels.")

        data = validate_probabilities_payload(raw)

        if data["schema_version"] != 2 or data["split"] not in ("val", "validation"):
            raise ValueError("Expected a schema-v2 validation artifact.")

        if data["class_names"] != ["no_sub", "cdm", "axion"]:
            raise ValueError("Unexpected Model I class order.")

        if raw.get("predictions") is None:
            raise ValueError("Missing saved predictions.")

        if expected_seed is not None:
            seed = data["run_metadata"].get("seed")
            if type(seed) is not int or seed != expected_seed:
                raise ValueError(f"Expected seed {expected_seed}, got {seed!r}.")

        actual_hash = data["run_metadata"].get("checkpoint_sha256")

        if expected_hash is not None and actual_hash != expected_hash:
            raise ValueError(f"Unexpected checkpoint for seed {expected_seed}.")

        labels = data["true_labels"]
        if not np.all(np.bincount(labels, minlength=3) == 1200):
            raise ValueError("Expected 1,200 validation images per class.")

        return Checkpoint(
            filenames=tuple(data["sample_filenames"]),
            labels=labels,
            errors=np.asarray(raw["predictions"]) != labels,
        )
    except ValueError as exc:
        raise ValueError(f"{path}: {exc}") from exc


def check_alignment(reference: Checkpoint, other: Checkpoint) -> None:
    """Require identical sample identities, ordering and ground truth."""
    if reference.filenames != other.filenames:
        raise ValueError("Validation filenames or order differ.")

    if not np.array_equal(reference.labels, other.labels):
        raise ValueError("Validation labels differ.")


def compute_overlap(
    errors_a: np.ndarray,
    errors_b: np.ndarray,
) -> dict[str, int | float]:
    """Compute observed and chance-expected overlap for one true class."""
    if errors_a.ndim != 1 or errors_b.ndim != 1:
        raise ValueError("Error masks must be one-dimensional.")

    if errors_a.shape != errors_b.shape:
        raise ValueError("Error masks must have the same shape.")

    if errors_a.dtype != np.bool_ or errors_b.dtype != np.bool_:
        raise ValueError("Error masks must be boolean.")

    n = errors_a.size
    if n == 0:
        raise ValueError("Error masks must not be empty.")

    n_a = int(np.count_nonzero(errors_a))
    n_b = int(np.count_nonzero(errors_b))

    observed = int(np.count_nonzero(errors_a & errors_b))
    expected = n_a * n_b / n

    return {
        "n_samples": n,
        "errors_a": n_a,
        "errors_b": n_b,
        "observed": observed,
        "expected": expected,
        "excess_pp": 100 * (observed - expected) / n,
    }


def compare_checkpoints(
    checkpoints: dict[tuple[str, int], Checkpoint],
) -> list[dict]:
    """Compare all 45 ORIG pairs, weighting the three true classes equally."""
    keys = [(run, seed) for run in ("A", "B") for seed in range(5)]
    if set(checkpoints) != set(keys):
        raise ValueError("Expected sets A and B with seeds 0 through 4.")

    reference = checkpoints[keys[0]]
    for key in keys[1:]:
        check_alignment(reference, checkpoints[key])

    rows = []
    for a, b in combinations(keys, 2):
        if a[0] == b[0]:
            group = "within_set"
        elif a[1] == b[1]:
            group = "matching_seed"
        else:
            group = "different_seed"

        per_class = {}
        for i, name in enumerate(("no_sub", "cdm", "axion")):
            mask = reference.labels == i
            per_class[name] = compute_overlap(
                checkpoints[a].errors[mask], checkpoints[b].errors[mask]
            )

        rows.append(
            {
                "a": a,
                "b": b,
                "group": group,
                "per_class": per_class,
                "score_pp": mean(item["excess_pp"] for item in per_class.values()),
            }
        )

    return rows


def summarize_overlap(rows: list[dict]) -> dict:
    """Contrast matching and different seeds across runs, in percentage points."""
    matching = {}
    different = []

    for row in rows:
        if row["group"] == "matching_seed":
            matching[row["a"][1]] = row["score_pp"]
        elif row["group"] == "different_seed":
            different.append(row["score_pp"])

    if set(matching) != set(range(5)) or len(different) != 20:
        raise ValueError(
            "Expected all five matching seeds and 20 different-seed pairs."
        )

    matching_mean = mean(matching.values())
    different_mean = mean(different)

    return {
        "matching_by_seed_pp": matching,
        "matching_mean_pp": matching_mean,
        "different_mean_pp": different_mean,
        "contrast_pp": matching_mean - different_mean,
    }


def published_hashes(run: str) -> dict[int, str]:
    """Read checkpoint identities from the published Model I summaries."""
    root = Path(__file__).resolve().parents[1] / "docs" / "model1_measured_run"

    if run == "A":
        root = root / "checkpoint_comparison"

    summary = json.loads((root / "summary.json").read_text(encoding="utf-8"))

    hashes = {m["seed"]: m["checkpoint_sha256"] for m in summary["seed_metadata"]}

    if set(hashes) != set(range(5)) or not all(hashes.values()):
        raise ValueError(f"Incomplete checkpoint metadata for set {run}.")

    return hashes


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )

    parser.add_argument(
        "--set-a",
        type=Path,
        nargs=5,
        required=True,
        help="#360 prediction files in seed order 0 to 4",
    )
    parser.add_argument(
        "--set-b",
        type=Path,
        nargs=5,
        required=True,
        help="#426 prediction files in seed order 0 to 4",
    )
    parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help="New JSON report",
    )
    args = parser.parse_args(argv)

    try:
        paths = args.set_a + args.set_b
        if len({p.resolve() for p in paths}) != 10:
            raise ValueError("Expected ten distinct prediction paths.")

        checkpoints = {}

        for run, files in (("A", args.set_a), ("B", args.set_b)):
            hashes = published_hashes(run)

            for seed, path in enumerate(files):
                checkpoints[run, seed] = load_checkpoint(
                    path,
                    expected_seed=seed,
                    expected_hash=hashes[seed],
                )

        rows = compare_checkpoints(checkpoints)
        report = {
            "summary": summarize_overlap(rows),
            "pairs": rows,
        }

        text = json.dumps(report, indent=2, allow_nan=False)

        # Open exclusively before cleanup so existing reports are preserved.
        out = args.output.open("x", encoding="utf-8")
        try:
            with out:
                out.write(text + "\n")
        except (OSError, KeyboardInterrupt):
            try:
                args.output.unlink(missing_ok=True)
            except OSError as cleanup_error:
                print(
                    f"Could not remove incomplete report {args.output}: {cleanup_error}",
                    file=sys.stderr,
                )
            raise

    except (OSError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
