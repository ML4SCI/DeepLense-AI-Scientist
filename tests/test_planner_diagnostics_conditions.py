"""Regression tests for untested conditions in build_diagnostic_summary()."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import pytest

from dlens.agents._experiment_planner import build_diagnostic_summary
from dlens.schemas._downstream import AnalysisResult, InferResult, TrainResult
from dlens.schemas._experiment import ExperimentRun, ExperimentState


def _make_run(
    iteration: int,
    *,
    train: float | None = 0.80,
    loss: float | None = 0.40,
    val: float | None = 0.70,
    holdout: float | None = None,
) -> ExperimentRun:
    """Build one ExperimentRun; any metric set to None is omitted."""
    raw_metrics = {
        "train_accuracy": train,
        "final_loss": loss,
        "holdout_accuracy": holdout,
    }
    train_result = TrainResult(
        run_id=f"t{iteration}",
        weights_path="model.pt",
        backend="mock",
        num_classes=2,
        metrics={k: v for k, v in raw_metrics.items() if v is not None},
    )
    infer_result = InferResult(
        run_id=f"i{iteration}",
        num_samples=2,
        num_classes=2,
        predictions=[0, 1],
        accuracy=val,
    )
    analysis = None
    if val is not None:
        analysis = AnalysisResult(
            accuracy=val,
            macro_auc=0.9,
            confusion_matrix=[[1, 0], [0, 1]],
            per_class={"no_sub": {"f1": 0.7}},
            summary="s",
        )
    return ExperimentRun(
        iteration=iteration,
        train_result=train_result,
        infer_result=infer_result,
        analysis_result=analysis,
    )


def _summary(runs: list[ExperimentRun]) -> dict[str, Any]:
    return build_diagnostic_summary(ExperimentState(hypothesis="h", runs=runs))


def _current(summary: dict[str, Any]) -> dict[str, Any]:
    return summary["current_state"]


def _val_trend(summary: dict[str, Any]) -> dict[str, Any]:
    return summary["metric_trends"]["val_accuracy"]


def _signed_gap(summary: dict[str, Any]) -> dict[str, Any]:
    return summary["metric_trends"]["signed_gap"]


def _change(summary: dict[str, Any]) -> dict[str, Any]:
    return summary["previous_interventions"]["transitions"][0]["observed_outcomes"]


CONDITION_CASES: list[
    tuple[
        str,
        list[ExperimentRun],
        Callable[[dict[str, Any]], dict[str, Any]],
        dict[str, Any],
    ]
] = [
    # Complete runs
    (
        "L106_holdout_accuracy",
        [_make_run(0, holdout=0.72)],
        _current,
        {"holdout_accuracy": 0.72},
    ),
    (
        "L147_current_macro_auc",
        [_make_run(0)],
        _current,
        {"macro_auc": 0.9},
    ),
    (
        "L186_val_accuracy_stagnating",
        [_make_run(0), _make_run(1)],
        _val_trend,
        {"latest_delta": 0.0, "direction": "stagnating"},
    ),
    (
        "L198_signed_gap_decreasing",
        [_make_run(0), _make_run(1, val=0.75)],
        _signed_gap,
        {"latest_delta": -0.05, "direction": "decreasing"},
    ),
    (
        "L200_signed_gap_increasing",
        [_make_run(0), _make_run(1, val=0.60)],
        _signed_gap,
        {"latest_delta": 0.1, "direction": "increasing"},
    ),
    (
        "L200_signed_gap_stable",
        [_make_run(0), _make_run(1)],
        _signed_gap,
        {"latest_delta": 0.0, "direction": "stable"},
    ),
    (
        "L357_train_accuracy_delta",
        [_make_run(0), _make_run(1, train=0.85)],
        _change,
        {"train_accuracy_delta": 0.05},
    ),
    (
        "L362_final_loss_delta",
        [_make_run(0), _make_run(1, loss=0.30)],
        _change,
        {"final_loss_delta": -0.1},
    ),
    (
        "L403_transition_macro_auc",
        [_make_run(0), _make_run(1)],
        _change,
        {"macro_auc": 0.9},
    ),
    # Runs with a missing metric
    (
        "L141_missing_train_accuracy_gap",
        [_make_run(0, train=None)],
        _current,
        {"signed_gap": None, "abs_gap": None},
    ),
    (
        "L155_missing_train_accuracy_status",
        [_make_run(0, train=None)],
        _current,
        {"status": "incomplete_metrics"},
    ),
    (
        "L155_missing_val_accuracy_status",
        [_make_run(0, val=None)],
        _current,
        {"status": "incomplete_metrics"},
    ),
    (
        "L282_missing_first_train_accuracy_gap_trend",
        [_make_run(0, train=None), _make_run(1)],
        _signed_gap,
        {"status": "insufficient_finite_values", "finite_points": 1},
    ),
    (
        "L353_missing_first_val_accuracy_delta",
        [_make_run(0, val=None), _make_run(1)],
        _change,
        {"val_accuracy": 0.7, "val_accuracy_delta": None},
    ),
    (
        "L353_missing_second_val_accuracy_delta",
        [_make_run(0), _make_run(1, val=None)],
        _change,
        {"val_accuracy": None, "val_accuracy_delta": None},
    ),
]


@pytest.mark.parametrize(
    ("case_id", "runs", "section", "expected"),
    CONDITION_CASES,
    ids=[case[0] for case in CONDITION_CASES],
)
def test_diagnostic_summary_condition(
    case_id: str,
    runs: list[ExperimentRun],
    section: Callable[[dict[str, Any]], dict[str, Any]],
    expected: dict[str, Any],
) -> None:
    summary = _summary(runs)
    actual_section = section(summary)
    for field, expected_value in expected.items():
        assert actual_section[field] == expected_value, f"{case_id}: {field}"


def test_stable_gap_also_reports_abs_gap_stable() -> None:
    summary = _summary([_make_run(0), _make_run(1)])
    assert summary["metric_trends"]["abs_gap"]["direction"] == "stable"


def test_missing_first_train_accuracy_abs_gap_has_no_direction() -> None:
    summary = _summary([_make_run(0, train=None), _make_run(1)])
    assert summary["metric_trends"]["abs_gap"].get("direction") is None