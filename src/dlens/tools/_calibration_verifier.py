"""Opt-in check of reported calibration metrics against probabilities and labels.

Covers top-label ECE and the multiclass Brier score, recomputed with
``dlens.tools._calibration``. Nothing here runs unless a caller asks for it.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from numbers import Real
from pathlib import Path
from typing import Any, Literal, Optional

import numpy as np

from dlens.agents._experiment_loop import best_run_by_val_accuracy
from dlens.schemas._experiment import ExperimentState
from dlens.tools._calibration import (
    compute_multiclass_brier,
    compute_reliability_diagram,
    load_probabilities_artifact,
    validate_probabilities_and_labels,
)

ECE = "top_label_ece"
BRIER = "multiclass_brier"
_BRIER_FORMULA = "mean_i sum_c (p_ic - y_ic)^2"  # as build_calibration_report writes it
_ECE_BINNING = "fixed_uniform_0_to_1_inclusive_upper"

# The validators raise ValueError, but malformed values can also escape as the other two.
_INVALID_EVIDENCE = (ValueError, TypeError, OverflowError)

# The run_metadata fields that identify the run behind a set of probabilities.
_PROVENANCE_KEYS = ("training_run_id", "checkpoint_sha256", "seed", "inference_run_id")


def _is_int(value: Any) -> bool:
    return isinstance(value, (int, np.integer)) and not isinstance(value, bool)


def _is_finite_real(value: Any) -> bool:
    if not isinstance(value, Real) or isinstance(value, bool):
        return False
    try:
        return math.isfinite(value)
    except OverflowError:
        return False


@dataclass(frozen=True)
class CalibrationClaim:
    """A reported metric and its definition; an ECE claim must state all of it.

    ``num_samples``, ``num_classes``, ``run_metadata``, ``split`` and
    ``sample_filenames`` describe the evidence the report was built from, where it
    says so.
    """

    metric_type: Optional[str]
    reported: Optional[float]
    num_bins: Optional[int] = None
    binning: Optional[str] = None
    num_samples: Optional[int] = None
    num_classes: Optional[int] = None
    run_metadata: Optional[Mapping[str, Any]] = None
    split: Optional[str] = None
    sample_filenames: Optional[list[str]] = None


@dataclass(frozen=True)
class CalibrationEvidence:
    """Validated probabilities and labels, or the ``reason`` there are none."""

    probabilities: Optional[np.ndarray] = None
    true_labels: Optional[np.ndarray] = None
    reason: Optional[str] = None
    backend: Optional[str] = None
    run_metadata: Optional[Mapping[str, Any]] = None
    split: Optional[str] = None
    sample_filenames: Optional[list[str]] = None


@dataclass(frozen=True)
class CalibrationVerification:
    """Outcome for one claim.

    An unverifiable result has a ``reason``, no ``recomputed`` value, and the
    definition the claim stated rather than one that was computed.
    ``num_samples`` counts the evidence's samples, or is None without usable evidence.
    """

    status: Literal["verified", "mismatch", "unverifiable"]
    metric_type: Optional[str]
    reported: Optional[float]
    recomputed: Optional[float]
    tolerance: float
    num_bins: Optional[int] = None
    binning: Optional[str] = None
    reason: Optional[str] = None
    backend: Optional[str] = None
    num_samples: Optional[int] = None


def build_calibration_evidence(state: ExperimentState) -> CalibrationEvidence:
    """Evidence from the run ``best_run_by_val_accuracy`` selects."""
    best = best_run_by_val_accuracy(state)
    if best is None:
        return CalibrationEvidence(reason="no run has a usable validation accuracy")
    infer = best.infer_result
    backend = None if infer.backend == "unknown" else infer.backend
    if infer.probabilities is None:
        reason = "the best run records no probabilities"
    elif infer.true_labels is None:
        reason = "the best run records no true labels"
    else:
        try:
            probs, labels = validate_probabilities_and_labels(
                infer.probabilities, infer.true_labels, num_classes=infer.num_classes
            )
        except _INVALID_EVIDENCE as exc:
            reason = f"the best run's probabilities or labels are invalid: {exc}"
        else:
            if len(probs) == infer.num_samples:
                train = best.train_result
                provenance = train.provenance if train else None
                metadata = {
                    "training_run_id": train.run_id if train else None,
                    "checkpoint_sha256": train.weights_sha256 if train else None,
                    "seed": provenance.seed if provenance else None,
                    "inference_run_id": infer.run_id,
                }
                return CalibrationEvidence(
                    probs, labels, backend=backend, run_metadata=metadata
                )
            reason = (
                f"the best run records {len(probs)} probability rows "
                f"for {infer.num_samples} samples"
            )
    return CalibrationEvidence(reason=reason, backend=backend)


def load_calibration_evidence(path: str | Path) -> CalibrationEvidence:
    """Evidence from a saved ``*_probabilities.json`` artifact."""
    try:
        artifact = load_probabilities_artifact(path)
    except (OSError, *_INVALID_EVIDENCE) as exc:
        return CalibrationEvidence(
            reason=f"the probability artifact is not usable: {exc}"
        )
    return CalibrationEvidence(
        artifact["probabilities"],
        artifact["true_labels"],
        run_metadata=artifact["run_metadata"],
        split=artifact["split"],
        sample_filenames=artifact["sample_filenames"],
    )


def claims_from_calibration_report(
    report: Mapping[str, Any],
) -> tuple[CalibrationClaim, CalibrationClaim]:
    """The ECE and Brier claims in a ``build_calibration_report`` summary.

    Temperature-scaled metrics are left out: the artifact holds unscaled probabilities.
    """
    summary = report.get("summary") or {}
    formula = summary.get("brier_formula")
    provenance = report.get("provenance") or {}
    source = {
        "num_samples": summary.get("num_samples"),
        "num_classes": summary.get("num_classes"),
        "run_metadata": provenance.get("run_metadata"),
        "split": (provenance.get("dataset") or {}).get("split"),
        "sample_filenames": provenance.get("sample_filenames"),
    }
    return (
        CalibrationClaim(
            summary.get("ece_definition"),
            summary.get("ece"),
            summary.get("num_bins"),
            summary.get("binning"),
            **source,
        ),
        CalibrationClaim(
            BRIER if formula == _BRIER_FORMULA else formula,
            summary.get("brier_score"),
            **source,
        ),
    )


def _normalize_split(split: str) -> str:
    normalized = split.strip().lower()
    return "validation" if normalized == "val" else normalized


def _incompatibility(
    claim: CalibrationClaim, evidence: CalibrationEvidence
) -> Optional[str]:
    """Why ``evidence`` is not what the claim was computed from, if they conflict.

    A field that either side leaves out is no conflict: not every writer records all.
    """
    for field, claimed in (
        ("num_samples", claim.num_samples),
        ("num_classes", claim.num_classes),
    ):
        if claimed is not None and not _is_int(claimed):
            return f"the report records a non-integer {field}: {claimed!r}"
    # zip stops early on a malformed shape, which the metric functions then report.
    for name, claimed, actual in zip(
        ("samples", "classes"),
        (claim.num_samples, claim.num_classes),
        np.shape(evidence.probabilities),
    ):
        if claimed is not None and claimed != actual:
            return f"the report covers {claimed} {name}, but the evidence contains {actual}"
    claimed_run, actual_run = claim.run_metadata or {}, evidence.run_metadata or {}
    for key in _PROVENANCE_KEYS:
        claimed, actual = claimed_run.get(key), actual_run.get(key)
        if key == "seed" and (
            (claimed is not None and not _is_int(claimed))
            or (actual is not None and not _is_int(actual))
        ):
            return (
                "the report and the evidence must use integer seed values: "
                f"got {claimed!r} and {actual!r}"
            )
        if claimed is not None and actual is not None and claimed != actual:
            return (
                f"the report and the evidence have different {key} values: "
                f"{claimed!r} and {actual!r}"
            )
    if claim.split is not None and evidence.split is not None:
        if (
            not isinstance(claim.split, str)
            or not isinstance(evidence.split, str)
            or _normalize_split(claim.split) != _normalize_split(evidence.split)
        ):
            return (
                "the report and the evidence have different split values: "
                f"{claim.split!r} and {evidence.split!r}"
            )
    claimed_names, actual_names = claim.sample_filenames, evidence.sample_filenames
    for source, names in (("report", claimed_names), ("evidence", actual_names)):
        if names is not None and (
            not isinstance(names, list) or not all(isinstance(name, str) for name in names)
        ):
            return f"the {source}'s sample_filenames must be a list of strings"
    # Older reports and live-run evidence may not record filenames at all.
    if claimed_names is not None and actual_names is not None:
        claimed_set, actual_set = set(claimed_names), set(actual_names)
        if claimed_set != actual_set:
            only_claimed = claimed_set - actual_set
            only_actual = actual_set - claimed_set
            example = min(only_claimed or only_actual)
            return (
                "the report and the evidence have different sample_filenames: "
                f"{len(only_claimed)} only in the report, "
                f"{len(only_actual)} only in the evidence (e.g. {example!r})"
            )
    return None


def _recompute(
    claim: CalibrationClaim, evidence: CalibrationEvidence
) -> tuple[float, dict[str, Any]]:
    """The metric as the claim defines it; ``ValueError`` if that is not possible."""
    probs, labels = evidence.probabilities, evidence.true_labels
    if claim.metric_type == BRIER:
        return compute_multiclass_brier(probs, labels), {"metric_type": BRIER}
    if claim.metric_type != ECE:
        raise ValueError(
            f"unsupported metric definition {claim.metric_type!r}; "
            f"only {ECE!r} and {BRIER!r} can be recomputed"
        )
    if claim.binning != _ECE_BINNING:
        raise ValueError(
            f"incompatible ECE binning {claim.binning!r}; "
            f"only {_ECE_BINNING!r} can be recomputed"
        )
    diagram = compute_reliability_diagram(probs, labels, num_bins=claim.num_bins)
    return float(diagram["ece"]), {
        key: diagram[key] for key in ("metric_type", "num_bins", "binning")
    }


def _verify_claim(
    claim: CalibrationClaim, evidence: CalibrationEvidence, tolerance: float
) -> CalibrationVerification:
    reported, recomputed = claim.reported, None
    definition = {
        "metric_type": claim.metric_type,
        "num_bins": claim.num_bins,
        "binning": claim.binning,
    }
    num_samples = None if evidence.probabilities is None else len(evidence.probabilities)
    # Evidence from another run says nothing about the claim, so this comes first.
    reason = evidence.reason or _incompatibility(claim, evidence)
    if reason is None:
        if reported is None:
            reason = "the report left this field empty"
        elif not _is_finite_real(reported):
            reason = "the reported value is not a finite number"
        else:
            try:
                recomputed, definition = _recompute(claim, evidence)
            except _INVALID_EVIDENCE as exc:
                reason = str(exc)

    if recomputed is None:
        status = "unverifiable"
    # Same float-noise allowance as verify_report_document.
    elif abs(reported - recomputed) <= tolerance + 1e-12:
        status = "verified"
    else:
        status = "mismatch"
    return CalibrationVerification(
        status=status,
        reported=reported,
        recomputed=recomputed,
        tolerance=tolerance,
        reason=reason,
        backend=evidence.backend,
        num_samples=num_samples,
        **definition,
    )


def verify_calibration_claims(
    claims: Sequence[CalibrationClaim],
    evidence: CalibrationEvidence,
    tolerance: float = 5e-5,
) -> tuple[CalibrationVerification, ...]:
    """Recompute each claim from ``evidence``; one result per claim, in order.

    A claim matches when the absolute difference is at most ``tolerance`` (the
    default accepts rounding to four decimals). A claim whose sample count, class
    count, dataset split, sample filenames or run provenance (including the inference
    run ID) conflicts with ``evidence`` is unverifiable. Every scoring gets a new
    inference run ID, so rescoring the same checkpoint cannot verify an older report
    that records a different inference run ID. Missing fields are not conflicts.
    """
    if not _is_finite_real(tolerance) or tolerance < 0:
        raise ValueError(f"tolerance must be finite and >= 0, got {tolerance}")
    return tuple(_verify_claim(claim, evidence, tolerance) for claim in claims)
