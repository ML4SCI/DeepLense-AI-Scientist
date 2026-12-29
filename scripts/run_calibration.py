"""Offline classification calibration report from saved probability artifacts.

Reads a ``*_probabilities.json`` file produced by ``scripts/run_classification.py``
(schema v1 or v2), computes top-label 10-bin ECE, multiclass Brier score, NLL,
10-bin reliability diagram data, paired sample bootstrap 95% confidence intervals,
and optional post-hoc scalar temperature scaling (validation split only).

The ECE intervals, raw and post-scaling, are percentile bootstraps of an upward-biased
estimate and do not correct for that bias, so they can sit above the true ECE for small
samples or well-calibrated models. The report says so in ``bootstrap.ece_note``.

No LLMs, PyTorch checkpoints, GPUs, or new training/inference runs are needed.

Usage:
    uv run python scripts/run_calibration.py \\
        --probabilities-json ~/data/model1/pipeline_results_probabilities.json

    uv run python scripts/run_calibration.py \\
        --probabilities-json ~/data/model1/pipeline_results_probabilities.json \\
        --fit-temperature --bootstrap-replicates 1000 --seed 0
"""

from __future__ import annotations

import argparse
import json
import os
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from dlens.tools._calibration import (
    DEFAULT_BOOTSTRAP_REPLICATES,
    DEFAULT_SEED,
    build_calibration_report,
    load_probabilities_artifact,
)

RULE = "-" * 68


def default_calibration_output_path(probabilities_path: str | Path) -> Path:
    """Derive the sibling calibration JSON path from ``probabilities_path``."""
    path = Path(probabilities_path)
    suffix = path.suffix or ".json"
    stem = path.stem
    if stem.endswith("_probabilities") and len(stem) > len("_probabilities"):
        base = stem[: -len("_probabilities")]
    else:
        base = stem
    return path.with_name(f"{base}_calibration{suffix}")


def _format_ci(entry: dict[str, Any], ci_key: str = "ci95") -> str:
    est = f"{entry['estimate']:.4f}"
    ci = entry.get(ci_key)
    if ci is None:
        return f"{est} (95% CI: n/a)"
    return f"{est} (95% CI: [{ci[0]:.4f}, {ci[1]:.4f}])"


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Compute offline calibration metrics and report from saved probabilities JSON."
    )
    p.add_argument(
        "--probabilities-json",
        type=os.path.expanduser,
        required=True,
        help="Path to the *_probabilities.json artifact produced by run_classification.py.",
    )
    p.add_argument(
        "--out",
        type=os.path.expanduser,
        default=None,
        help="Output path for the calibration report JSON (defaults to sibling *_calibration.json).",
    )
    p.add_argument(
        "--fit-temperature",
        action="store_true",
        help="Fit post-hoc scalar temperature scaling on validation splits only.",
    )
    p.add_argument(
        "--bootstrap-replicates",
        type=int,
        default=DEFAULT_BOOTSTRAP_REPLICATES,
        help=f"Number of paired sample bootstrap replicates (default: {DEFAULT_BOOTSTRAP_REPLICATES}).",
    )
    p.add_argument(
        "--seed",
        type=int,
        default=DEFAULT_SEED,
        help=f"Random seed for paired sample bootstrap (default: {DEFAULT_SEED}).",
    )
    return p


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.bootstrap_replicates < 0:
        parser.error("--bootstrap-replicates must be >= 0")
    if args.seed < 0:
        parser.error("--seed must be >= 0")

    prob_path = Path(args.probabilities_json)
    out_path = Path(args.out) if args.out else default_calibration_output_path(prob_path)
    if out_path.resolve() == prob_path.resolve() or (
        out_path.exists() and os.path.samefile(out_path, prob_path)
    ):
        raise ValueError(
            "Output calibration report path must differ from --probabilities-json."
        )

    artifact = load_probabilities_artifact(prob_path)
    report = build_calibration_report(
        artifact,
        source_path=prob_path,
        fit_temperature=bool(args.fit_temperature),
        bootstrap_replicates=int(args.bootstrap_replicates),
        seed=int(args.seed),
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    # Publish only a complete report: serialize first, write a hidden sibling and
    # move it over the report, so a failure leaves the previous report intact.
    text = json.dumps(report, indent=2, allow_nan=False) + "\n"
    temporary = out_path.with_name(f".{out_path.name}.{os.getpid()}.tmp")
    try:
        temporary.write_text(text, encoding="utf-8")
        temporary.replace(out_path)
    finally:
        temporary.unlink(missing_ok=True)

    summary = report["summary"]
    boot = report["bootstrap"]
    ci_key = boot.get("ci_key", "ci95")
    print(RULE)
    print(f"  calibration report: {summary['num_samples']} samples, {summary['num_classes']} classes")
    print(f"  accuracy : {_format_ci(boot['accuracy'], ci_key)}")
    print(f"  ECE (10b): {_format_ci(boot['ece'], ci_key)}")
    print(f"  Brier    : {_format_ci(boot['brier'], ci_key)}")
    print(f"  NLL      : {_format_ci(boot['nll'], ci_key)}")
    if not boot["available"] and "reason" in boot:
        print(f"  bootstrap note: {boot['reason']}")
    elif "warning" in boot:
        print(f"  bootstrap warning: {boot['warning']}")
    if "ece_note" in boot:
        print(f"  ECE note: {boot['ece_note']}")

    ts = report["temperature_scaling"]
    if ts.get("enabled"):
        if not ts.get("available", True):
            print(f"  temperature scaling: unavailable ({ts['reason']})")
        else:
            pre = ts["pre_scaling"]
            post = ts["post_scaling"]
            print(
                f"  temperature scaling: T={ts['temperature']:.4f} | "
                f"NLL {pre['nll']:.4f} -> {post['nll']:.4f} | "
                f"ECE {pre['ece']:.4f} -> {post['ece']:.4f} | "
                f"Brier {pre['brier']:.4f} -> {post['brier']:.4f}"
            )
            for warn in ts.get("warnings", []):
                print(f"  temperature warning [{warn['code']}]: {warn['message']}")
            print(f"  caveat: {ts['caveat']}")

    print(f"calibration -> {out_path}")
    print(RULE)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
