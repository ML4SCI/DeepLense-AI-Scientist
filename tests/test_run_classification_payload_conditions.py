# tests/test_run_classification_payload_conditions.py
"""Boundary and negative tests for scripts/run_classification.py::_build_probabilities_payload."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import pytest

from dlens.schemas._downstream import DatasetRef, InferResult, TrainResult
from dlens.schemas._model_design import ArchFamily, ArchitectureSpec, TrainingConfig
from scripts import run_classification


def _base_kwargs(tmp_path: Path) -> dict[str, Any]:
    """Return valid 2-class, 2-sample arguments for _build_probabilities_payload."""
    classes = ["a", "b"]
    return {
        "infer_result": InferResult(
            run_id="infer-1",
            num_samples=2,
            num_classes=2,
            predictions=[0, 1],
            probabilities=[[0.8, 0.2], [0.2, 0.8]],
            true_labels=[0, 1],
            accuracy=1.0,
            backend="torch",
        ),
        "train_result": TrainResult(
            run_id="train-1",
            weights_path=str(tmp_path / "model.pt"),
            backend="mock",
            num_classes=2,
            metrics={"train_accuracy": 1.0, "final_loss": 0.1},
            epochs_run=1,
        ),
        "architecture": ArchitectureSpec(
            name="resnet18",
            family=ArchFamily.RESNET,
            input_shape=(32, 32),
            channels=1,
            num_classes=2,
        ),
        "training_config": TrainingConfig(
            loss="cross_entropy",
            optimizer="adamw",
            learning_rate=3e-4,
            batch_size=8,
            epochs=1,
            weight_decay=1e-4,
        ),
        "dataset": DatasetRef(
            root=str(tmp_path / "val"),
            class_names=classes,
            image_shape=(32, 32),
            num_samples=2,
        ),
        "classes": classes,
        "model_name": "stub-gpt",
        "sample_filenames": ["a_0.npy", "b_0.npy"],
    }


@pytest.mark.parametrize(
    ("override_fn", "expected_message"),
    [
        pytest.param(
            lambda kw: kw.update({"infer_result": None}),
            "Cannot save probabilities: inference did not populate InferAgent.last_result.",
            id="missing_infer_result",
        ),
        pytest.param(
            lambda kw: kw.update(
                {
                    "infer_result": kw["infer_result"].model_copy(
                        update={
                            "num_samples": 0,
                            "probabilities": [],
                            "predictions": [],
                            "true_labels": [],
                        }
                    ),
                    "dataset": kw["dataset"].model_copy(update={"num_samples": 0}),
                    "sample_filenames": [],
                }
            ),
            "Cannot save probabilities: num_samples must be positive, got 0.",
            id="zero_samples",
        ),
        pytest.param(
            lambda kw: kw.update(
                {
                    "infer_result": kw["infer_result"].model_copy(
                        update={"num_classes": 0, "probabilities": [[], []]}
                    ),
                    "dataset": kw["dataset"].model_copy(update={"class_names": []}),
                    "classes": [],
                }
            ),
            "Cannot save probabilities: num_classes must be positive, got 0.",
            id="zero_classes",
        ),
        pytest.param(
            lambda kw: kw.update(
                {
                    "infer_result": kw["infer_result"].model_copy(
                        update={"true_labels": [0, 1.5]}
                    )
                }
            ),
            "Cannot save probabilities: true_labels[1] must be an integer, got 1.5.",
            id="float_label",
        ),
        pytest.param(
            lambda kw: kw.update(
                {
                    "infer_result": kw["infer_result"].model_copy(
                        update={"probabilities": [[True, 0.0], [0.2, 0.8]]}
                    )
                }
            ),
            "Cannot save probabilities: non-numeric probability at (0, 0).",
            id="bool_probability_true",
        ),
        pytest.param(
            lambda kw: kw.update(
                {
                    "infer_result": kw["infer_result"].model_copy(
                        update={"probabilities": [[1.0, False], [0.2, 0.8]]}
                    )
                }
            ),
            "Cannot save probabilities: non-numeric probability at (0, 1).",
            id="bool_probability_false",
        ),
        pytest.param(
            lambda kw: kw.update(
                {
                    "infer_result": kw["infer_result"].model_copy(
                        update={"probabilities": [[1.5, -0.5], [0.2, 0.8]]}
                    )
                }
            ),
            "Cannot save probabilities: invalid probability 1.5 at (0, 0); "
            "expected finite value in [0, 1].",
            id="probability_above_one",
        ),
        pytest.param(
            lambda kw: kw.update(
                {
                    "infer_result": kw["infer_result"].model_copy(
                        update={"probabilities": [[-0.1, 1.1], [0.2, 0.8]]}
                    )
                }
            ),
            "Cannot save probabilities: invalid probability -0.1 at (0, 0); "
            "expected finite value in [0, 1].",
            id="negative_probability",
        ),
        pytest.param(
            lambda kw: kw.update({"sample_filenames": [5, "b_0.npy"]}),
            "Cannot save probabilities: invalid sample filename 5 at index 0.",
            id="non_string_filename",
        ),
        pytest.param(
            lambda kw: kw.update({"sample_filenames": [" ", "b_0.npy"]}),
            "Cannot save probabilities: invalid sample filename ' ' at index 0.",
            id="blank_filename",
        ),
        pytest.param(
            lambda kw: kw.update({"sample_filenames": ["a_x\\a_0.npy", "b_0.npy"]}),
            "Cannot save probabilities: invalid sample filename 'a_x\\\\a_0.npy' at index 0.",
            id="backslash_filename",
        ),
        pytest.param(
            lambda kw: kw.update(
                {
                    "infer_result": kw["infer_result"].model_copy(
                        update={"true_labels": [0, 0]}
                    ),
                    "sample_filenames": ["a_0.npy", "a_0.npy"],
                }
            ),
            "sample_filenames must be distinct: duplicate 'a_0.npy' at indices 0 and 1.",
            id="duplicate_filename",
        ),
        pytest.param(
            lambda kw: kw.update(
                {
                    "infer_result": kw["infer_result"].model_copy(
                        update={"predictions": [1, 0]}
                    )
                }
            ),
            "predictions[0]=1 ('b') has probability 0.2, below the row maximum 0.8; "
            "predictions must match the probability rows.",
            id="prediction_below_row_max",
        ),
        pytest.param(
            lambda kw: kw.update(
                {
                    "infer_result": kw["infer_result"].model_copy(
                        update={"predictions": [-1, 1]}
                    )
                }
            ),
            "predictions[0]=-1 is outside [0, 2).",
            id="negative_prediction",
        ),
        pytest.param(
            lambda kw: kw.update(
                {
                    "infer_result": kw["infer_result"].model_copy(
                        update={"predictions": [2, 1]}
                    )
                }
            ),
            "predictions[0]=2 is outside [0, 2).",
            id="out_of_range_prediction",
        ),
    ],
)
def test_build_probabilities_payload_rejects_condition(
    tmp_path: Path,
    override_fn: Any,
    expected_message: str,
) -> None:
    kwargs = _base_kwargs(tmp_path)
    override_fn(kwargs)
    with pytest.raises(ValueError, match=re.escape(expected_message)):
        run_classification._build_probabilities_payload(**kwargs)


def test_build_probabilities_payload_accepts_single_sample(tmp_path: Path) -> None:
    kwargs = _base_kwargs(tmp_path)
    kwargs["infer_result"] = kwargs["infer_result"].model_copy(
        update={
            "num_samples": 1,
            "probabilities": [[0.8, 0.2]],
            "predictions": [0],
            "true_labels": [0],
        }
    )
    kwargs["dataset"] = kwargs["dataset"].model_copy(update={"num_samples": 1})
    kwargs["sample_filenames"] = ["a_0.npy"]

    payload = run_classification._build_probabilities_payload(**kwargs)

    assert payload["dataset"]["num_samples"] == 1
    assert payload["sample_indices"] == [0]
    assert payload["sample_filenames"] == ["a_0.npy"]
    assert payload["probabilities"] == [[0.8, 0.2]]
    assert payload["predictions"] == [0]
    assert payload["true_labels"] == [0]


def test_build_probabilities_payload_accepts_single_class(tmp_path: Path) -> None:
    kwargs = _base_kwargs(tmp_path)
    kwargs["classes"] = ["a"]
    kwargs["dataset"] = kwargs["dataset"].model_copy(update={"class_names": ["a"]})
    kwargs["train_result"] = kwargs["train_result"].model_copy(update={"num_classes": 1})
    kwargs["architecture"] = kwargs["architecture"].model_copy(update={"num_classes": 1})
    kwargs["infer_result"] = kwargs["infer_result"].model_copy(
        update={
            "num_classes": 1,
            "probabilities": [[1.0], [1.0]],
            "predictions": [0, 0],
            "true_labels": [0, 0],
        }
    )
    kwargs["sample_filenames"] = ["a_0.npy", "a_1.npy"]

    payload = run_classification._build_probabilities_payload(**kwargs)

    assert payload["dataset"]["num_classes"] == 1
    assert payload["dataset"]["class_names"] == ["a"]
    assert payload["dataset"]["class_to_index"] == {"a": 0}
    assert payload["probabilities"] == [[1.0], [1.0]]
    assert payload["predictions"] == [0, 0]
    assert payload["true_labels"] == [0, 0]


def test_build_probabilities_payload_accepts_zero_probability(tmp_path: Path) -> None:
    kwargs = _base_kwargs(tmp_path)
    classes = ["a", "b", "c"]
    kwargs["classes"] = classes
    kwargs["dataset"] = kwargs["dataset"].model_copy(update={"class_names": classes})
    kwargs["train_result"] = kwargs["train_result"].model_copy(update={"num_classes": 3})
    kwargs["architecture"] = kwargs["architecture"].model_copy(update={"num_classes": 3})
    kwargs["infer_result"] = kwargs["infer_result"].model_copy(
        update={
            "num_classes": 3,
            "probabilities": [[0.0, 0.6, 0.4], [0.2, 0.5, 0.3]],
            "predictions": [1, 1],
            "true_labels": [0, 1],
        }
    )

    payload = run_classification._build_probabilities_payload(**kwargs)

    assert payload["probabilities"] == [[0.0, 0.6, 0.4], [0.2, 0.5, 0.3]]
    assert payload["probabilities"][0][0] == 0.0
    assert payload["dataset"]["num_classes"] == 3


def test_build_probabilities_payload_accepts_one_probability(tmp_path: Path) -> None:
    kwargs = _base_kwargs(tmp_path)
    kwargs["infer_result"] = kwargs["infer_result"].model_copy(
        update={"probabilities": [[1.0, 0.0], [0.2, 0.8]]}
    )

    payload = run_classification._build_probabilities_payload(**kwargs)

    assert payload["probabilities"] == [[1.0, 0.0], [0.2, 0.8]]
    assert payload["probabilities"][0][0] == 1.0


def test_build_probabilities_payload_accepts_tied_top_probabilities(tmp_path: Path) -> None:
    kwargs = _base_kwargs(tmp_path)
    kwargs["infer_result"] = kwargs["infer_result"].model_copy(
        update={
            "probabilities": [[0.5, 0.5], [0.5, 0.5]],
            "predictions": [1, 0],
        }
    )

    payload = run_classification._build_probabilities_payload(**kwargs)

    assert payload["probabilities"] == [[0.5, 0.5], [0.5, 0.5]]
    assert payload["predictions"] == [1, 0]
