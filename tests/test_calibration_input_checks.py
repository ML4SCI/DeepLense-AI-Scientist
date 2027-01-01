"""One test per input check in dlens.tools._calibration that had no test (#791).

Each case calls a public function with an input that reaches one check and matches
that check's own message, so a later check raising a different ValueError can't make
the test pass. The predictions checks (#736) and the bootstrap checks (#767) are left out.
"""

from __future__ import annotations

import copy
import re

import numpy as np
import pytest

from dlens.tools._calibration import (
    compute_nll,
    compute_reliability_diagram,
    validate_probabilities_and_labels,
    validate_probabilities_payload,
)

PROBS = [[0.9, 0.1], [0.2, 0.8]]
LABELS = [0, 1]
VALID_PAYLOAD = {
    "schema_version": 2,
    "dataset": {"class_names": ["a", "b"], "split": "val"},
    "sample_filenames": ["a_0.npy", "b_0.npy"],
    "true_labels": LABELS,
    "probabilities": PROBS,
}

def _payload(drop=(), dataset=None, **top):
    """A copy of VALID_PAYLOAD with some fields changed or removed."""
    payload = copy.deepcopy(VALID_PAYLOAD)
    payload["dataset"].update(dataset or {})
    payload.update(top)
    for key in drop:
        del payload[key]
    return payload

CASES = [
    (
        "class_names_duplicate",
        lambda: validate_probabilities_payload(
            _payload(
                dataset={"class_names": ["a", "a"]},
                sample_filenames=["a_0.npy", "a_1.npy"],
            )
        ),
        "dataset.class_names must be distinct: ['a', 'a'].",
    ),
    (
        "class_names_empty",
        lambda: validate_probabilities_payload(_payload(dataset={"class_names": []})),
        "dataset.class_names must not be empty.",
    ),
    (
        "num_bins_zero",
        lambda: compute_reliability_diagram(PROBS, LABELS, num_bins=0),
        "num_bins must be a positive integer, got 0.",
    ),
    (
        "probabilities_bool",
        lambda: validate_probabilities_and_labels(np.array([[True, False]]), [0]),
        "probabilities must contain numeric values, not booleans.",
    ),
    (
        "probabilities_1d",
        lambda: validate_probabilities_and_labels(np.array([0.5, 0.5]), [0]),
        "probabilities must be 2-D, got shape (2,).",
    ),
    (
        "probabilities_empty_list",
        lambda: validate_probabilities_and_labels([], []),
        "probabilities must contain at least one sample.",
    ),
    (
        "probabilities_zero_rows",
        lambda: validate_probabilities_and_labels(np.zeros((0, 2)), []),
        "probabilities must have at least 1 sample, got 0.",
    ),
    (
        "probabilities_zero_columns",
        lambda: validate_probabilities_and_labels(np.zeros((2, 0)), [0, 0]),
        "probabilities must have at least 1 class column, got 0.",
    ),
    (
        "probabilities_wrong_num_classes",
        lambda: validate_probabilities_and_labels(np.array(PROBS), LABELS, num_classes=3),
        "probabilities has 2 classes, expected 3.",
    ),
    (
        "labels_bool",
        lambda: validate_probabilities_and_labels(PROBS, np.array([True, False])),
        "true_labels must contain integer indices, not booleans.",
    ),
    (
        "labels_2d",
        lambda: validate_probabilities_and_labels(PROBS, np.array([[0, 1]])),
        "true_labels must be 1-D, got shape (1, 2).",
    ),
    (
        "labels_float_dtype",
        lambda: validate_probabilities_and_labels(PROBS, np.array([0.0, 1.0])),
        "true_labels must have integer dtype, got float64.",
    ),
    (
        "labels_non_integer_value",
        lambda: validate_probabilities_and_labels(PROBS, [0, 0.5]),
        "true_labels[1] must be an integer, got 0.5.",
    ),
    (
        "root_not_object",
        lambda: validate_probabilities_payload([1, 2]),
        "Probability artifact root must be a JSON object.",
    ),
    (
        "class_names_string",
        lambda: validate_probabilities_payload(_payload(dataset={"class_names": "ab"})),
        "dataset.class_names must be a non-empty list of strings.",
    ),
    (
        "class_name_blank",
        lambda: validate_probabilities_payload(_payload(dataset={"class_names": ["a", " "]})),
        "dataset.class_names[1] must be a non-empty string.",
    ),
    (
        "num_classes_mismatch",
        lambda: validate_probabilities_payload(_payload(dataset={"num_classes": 3})),
        "dataset.num_classes (3) does not match len(dataset.class_names) (2).",
    ),
    (
        "class_to_index_inconsistent",
        lambda: validate_probabilities_payload(
            _payload(dataset={"class_to_index": {"a": 1, "b": 0}})
        ),
        "dataset.class_to_index is inconsistent with dataset.class_names.",
    ),
    (
        "split_blank",
        lambda: validate_probabilities_payload(_payload(dataset={"split": "  "})),
        "dataset.split must be a non-empty string when provided.",
    ),
    (
        "missing_probabilities",
        lambda: validate_probabilities_payload(_payload(drop=["probabilities"])),
        "Probability artifact missing 'probabilities'.",
    ),
    (
        "missing_true_labels",
        lambda: validate_probabilities_payload(_payload(drop=["true_labels"])),
        "Probability artifact missing 'true_labels'.",
    ),
    (
        "num_samples_mismatch",
        lambda: validate_probabilities_payload(_payload(dataset={"num_samples": 5})),
        "dataset.num_samples (5) does not match probability row count (2).",
    ),
    (
        "sample_indices_not_list",
        lambda: validate_probabilities_payload(_payload(sample_indices="01")),
        "sample_indices must be a list of integers when provided.",
    ),
    (
        "sample_indices_wrong_length",
        lambda: validate_probabilities_payload(_payload(sample_indices=[0])),
        "sample_indices length (1) does not match num_samples (2).",
    ),
    (
        "sample_indices_non_integer",
        lambda: validate_probabilities_payload(_payload(sample_indices=[0, 1.5])),
        "sample_indices[1] must be an integer, got 1.5.",
    ),
    (
        "sample_filenames_not_list",
        lambda: validate_probabilities_payload(_payload(sample_filenames="a_0.npy")),
        "sample_filenames must be a list of non-empty strings.",
    ),
    (
        "run_metadata_not_object",
        lambda: validate_probabilities_payload(_payload(run_metadata=[1])),
        "run_metadata must be a JSON object when provided.",
    ),
    (
        "log_eps_zero",
        lambda: compute_nll(PROBS, LABELS, log_eps=0.0),
        "log_eps must lie strictly in (0, 1), got 0.0.",
    ),
]

def test_cases_cover_all_28_checks():
    assert len(CASES) == 28
    assert len({name for name, _, _ in CASES}) == 28


def test_valid_inputs_pass():
    validate_probabilities_and_labels(PROBS, LABELS)
    validate_probabilities_payload(_payload())
    compute_reliability_diagram(PROBS, LABELS)
    compute_nll(PROBS, LABELS)

@pytest.mark.parametrize(
    ("call", "message"),
    [pytest.param(call, message, id=name) for name, call, message in CASES],
)
def test_input_check_raises_its_own_message(call, message):
    with pytest.raises(ValueError, match=rf"^{re.escape(message)}$"):
        call()