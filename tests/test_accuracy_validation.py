"""Test accuracy range validation in InferResult and AnalysisResult."""

import pytest
from pydantic import ValidationError

from dlens.schemas._downstream import AnalysisResult, InferResult


def test_infer_result_accuracy_validates_range():
    """InferResult.accuracy must be in [0, 1] when provided."""
    # Valid accuracy values
    valid_cases = [0.0, 0.5, 1.0, 0.9999, None]
    for acc in valid_cases:
        result = InferResult(
            run_id="test",
            num_samples=10,
            num_classes=2,
            predictions=[0, 1] * 5,
            true_labels=[0, 1] * 5,
            accuracy=acc,
            backend="test",
        )
        assert result.accuracy == acc

    # Negative accuracy should fail
    with pytest.raises(ValidationError, match="greater than or equal to 0"):
        InferResult(
            run_id="test",
            num_samples=10,
            num_classes=2,
            predictions=[0] * 10,
            accuracy=-0.1,
            backend="test",
        )

    # Accuracy > 1.0 should fail
    with pytest.raises(ValidationError, match="less than or equal to 1"):
        InferResult(
            run_id="test",
            num_samples=10,
            num_classes=2,
            predictions=[0] * 10,
            accuracy=1.5,
            backend="test",
        )

    # Edge case: Significantly negative
    with pytest.raises(ValidationError):
        InferResult(
            run_id="test",
            num_samples=10,
            num_classes=2,
            predictions=[0] * 10,
            accuracy=-5.0,
            backend="test",
        )


def test_analysis_result_accuracy_validates_range():
    """AnalysisResult.accuracy must be in [0, 1]."""
    # Valid accuracy values
    valid_cases = [0.0, 0.5, 0.95, 1.0]
    for acc in valid_cases:
        result = AnalysisResult(
            accuracy=acc,
            confusion_matrix=[[10, 0], [0, 10]],
            per_class={"a": {"precision": 1.0, "recall": 1.0, "f1": 1.0, "support": 10.0}},
            summary="test",
        )
        assert result.accuracy == acc

    # Negative accuracy should fail
    with pytest.raises(ValidationError, match="greater than or equal to 0"):
        AnalysisResult(
            accuracy=-0.2,
            confusion_matrix=[[10, 0], [0, 10]],
            per_class={},
            summary="test",
        )

    # Accuracy > 1.0 should fail
    with pytest.raises(ValidationError, match="less than or equal to 1"):
        AnalysisResult(
            accuracy=1.1,
            confusion_matrix=[[10, 0], [0, 10]],
            per_class={},
            summary="test",
        )

    # Edge case: Way out of range
    with pytest.raises(ValidationError):
        AnalysisResult(
            accuracy=100.0,  # Percentage instead of fraction
            confusion_matrix=[[10, 0], [0, 10]],
            per_class={},
            summary="test",
        )


@pytest.mark.parametrize("bad_value", [float("nan"), float("inf"), float("-inf"), True, False])
def test_infer_result_accuracy_rejects_non_finite_and_bool(bad_value):
    """InferResult.accuracy must reject NaN, inf, -inf, and bool values."""
    with pytest.raises(ValidationError):
        InferResult(
            run_id="test",
            num_samples=10,
            num_classes=2,
            predictions=[0] * 10,
            accuracy=bad_value,
            backend="test",
        )


@pytest.mark.parametrize("bad_value", [float("nan"), float("inf"), float("-inf"), True, False])
def test_analysis_result_accuracy_rejects_non_finite_and_bool(bad_value):
    """AnalysisResult.accuracy must reject NaN, inf, -inf, and bool values."""
    with pytest.raises(ValidationError):
        AnalysisResult(
            accuracy=bad_value,
            confusion_matrix=[[10, 0], [0, 10]],
            per_class={},
            summary="test",
        )


def test_accuracy_validation_preserves_existing_behavior():
    """Ensure valid values that worked before still work."""
    # InferResult with typical values
    ir = InferResult(
        run_id="test123",
        num_samples=100,
        num_classes=3,
        predictions=[0, 1, 2] * 33 + [0],
        probabilities=[[0.9, 0.05, 0.05]] * 100,
        true_labels=[0, 1, 2] * 33 + [0],
        accuracy=0.87,
        backend="torch",
    )
    assert ir.accuracy == 0.87

    # AnalysisResult with typical values
    ar = AnalysisResult(
        accuracy=0.92,
        macro_auc=0.95,
        confusion_matrix=[[45, 5], [3, 47]],
        per_class={
            "class_a": {"precision": 0.9, "recall": 0.9, "f1": 0.9, "support": 50.0},
            "class_b": {"precision": 0.94, "recall": 0.94, "f1": 0.94, "support": 50.0},
        },
        summary="High accuracy model",
    )
    assert ar.accuracy == 0.92

    # None is still valid for InferResult
    ir_none = InferResult(
        run_id="test",
        num_samples=10,
        num_classes=2,
        predictions=[0] * 10,
        accuracy=None,  # Optional field
        backend="test",
    )
    assert ir_none.accuracy is None
