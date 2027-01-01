"""Deterministic check of a ReportDocument's structured claims against the best run.

Covers ``best_accuracy`` and ``final_architecture`` only; the report's free text
(``summary``, ``findings``, ``conclusion``) is not checked.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

from dlens.agents._experiment_loop import best_run_by_val_accuracy
from dlens.schemas._experiment import ExperimentState
from dlens.schemas._report import ReportDocument
from dlens.tools._calibration_verifier import _is_finite_real


@dataclass(frozen=True)
class ReportEvidence:
    """What the state establishes about the best run; ``None`` means it does not."""

    best_accuracy: Optional[float]
    final_architecture: Optional[str]


@dataclass(frozen=True)
class Mismatch:
    expected: float | str
    reported: float | str


@dataclass(frozen=True)
class ReportVerification:
    """Each checked field is in exactly one of the first three collections."""

    verified: tuple[str, ...]
    mismatches: dict[str, Mismatch]
    unverifiable: dict[str, str]  # field name -> reason
    accuracy_tolerance: float


def build_report_evidence(state: ExperimentState) -> ReportEvidence:
    """Expected report values, from the run ``best_run_by_val_accuracy`` selects."""
    best = best_run_by_val_accuracy(state)
    if best is None:
        return ReportEvidence(best_accuracy=None, final_architecture=None)
    name = best.architecture.name.strip() if best.architecture else ""
    return ReportEvidence(
        best_accuracy=best.analysis_result.accuracy, final_architecture=name or None
    )


def verify_report_document(
    report: ReportDocument,
    evidence: ReportEvidence,
    accuracy_tolerance: float = 5e-5,
) -> ReportVerification:
    """Compare the report's structured fields with ``evidence``; never alters either.

    Accuracy matches when the absolute difference is at most ``accuracy_tolerance``
    (the default accepts rounding to four decimals). Architecture names must be
    equal after ``strip()``.
    """
    if not _is_finite_real(accuracy_tolerance) or accuracy_tolerance < 0:
        raise ValueError(
            f"accuracy_tolerance must be finite and >= 0, got {accuracy_tolerance}"
        )

    verified: list[str] = []
    mismatches: dict[str, Mismatch] = {}
    unverifiable: dict[str, str] = {}
    no_run = "no run has a usable validation accuracy"
    empty = "the report left this field empty"

    expected, reported = evidence.best_accuracy, report.best_accuracy
    expected_usable = _is_finite_real(expected)
    if not expected_usable:
        unverifiable["best_accuracy"] = no_run
    elif reported is None:
        unverifiable["best_accuracy"] = empty
    elif not _is_finite_real(reported):
        unverifiable["best_accuracy"] = "the reported accuracy is not finite"
    # 1e-12 absorbs float noise, e.g. 1/32 rounded to 4 places is 5e-5 + 1e-18 off.
    elif abs(reported - expected) <= accuracy_tolerance + 1e-12:
        verified.append("best_accuracy")
    else:
        mismatches["best_accuracy"] = Mismatch(expected, reported)

    name, claimed = evidence.final_architecture, report.final_architecture
    if name is None or not name.strip():
        no_accuracy = not expected_usable
        unverifiable["final_architecture"] = (
            no_run if no_accuracy else "the best run records no architecture name"
        )
    elif claimed is None or not claimed.strip():
        unverifiable["final_architecture"] = empty
    elif claimed.strip() == name.strip():
        verified.append("final_architecture")
    else:
        mismatches["final_architecture"] = Mismatch(name, claimed)

    return ReportVerification(
        tuple(verified), mismatches, unverifiable, accuracy_tolerance
    )
