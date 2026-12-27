"""One test per condition of validate_probabilities_payload that had no test of its own (#905).

#791 gave each check one test, but many checks have two or more conditions, and the
predictions checks were left out while #736 was changing them. Each case below breaks
exactly one condition of a valid schema-v2 payload, and the rejected cases match that
check's own full message, so a later check or an unrelated error can't make them pass.
Line numbers refer to src/dlens/tools/_calibration.py on main (e080ca8).
"""

from __future__ import annotations

import copy
import re

import pytest

from dlens.tools._calibration import validate_probabilities_payload

VALID_PAYLOAD = {
    "schema_version": 2,
    "dataset": {"class_names": ["a", "b"], "split": "val"},
    "sample_filenames": ["a_0.npy", "b_0.npy"],
    "true_labels": [0, 1],
    # Row 1's maximum is in the last column, so predictions[1] = -1 passes the
    # "below the row maximum" check and only the range check (L245) can reject it.
    "probabilities": [[0.9, 0.1], [0.2, 0.8]],
}


def _payload(dataset=None, **top):
    """A deep copy of VALID_PAYLOAD with some dataset or top-level fields changed."""
    payload = copy.deepcopy(VALID_PAYLOAD)
    payload["dataset"].update(dataset or {})
    payload.update(top)
    return payload


# (id, payload with one condition broken, that check's own message)
REJECTED = [
    # L181: class_names must be a list (#791 tested a string).
    (
        "L181_class_names_dict",
        _payload(dataset={"class_names": {"a": 0, "b": 1}}),
        "dataset.class_names must be a non-empty list of strings.",
    ),
    # L185: each class name must be a string (#791 tested " ").
    (
        "L185_class_name_not_str",
        _payload(dataset={"class_names": [1, "b"]}),
        "dataset.class_names[0] must be a non-empty string.",
    ),
    # L195: num_classes must be an integer (#791 tested a wrong number).
    (
        "L195_num_classes_str",
        _payload(dataset={"num_classes": "2"}),
        "dataset.num_classes ('2') does not match len(dataset.class_names) (2).",
    ),
    # L204: class_to_index must be a mapping (#791 tested a wrong mapping).
    (
        "L204_class_to_index_pairs",
        _payload(dataset={"class_to_index": [["a", 0], ["b", 1]]}),
        "dataset.class_to_index is inconsistent with dataset.class_names.",
    ),
    # L210: split must be a string (#791 tested "  ").
    (
        "L210_split_int",
        _payload(dataset={"split": 5}),
        "dataset.split must be a non-empty string when provided.",
    ),
    # L230: num_samples must be an integer (#791 tested a wrong number).
    (
        "L230_num_samples_str",
        _payload(dataset={"num_samples": "2"}),
        "dataset.num_samples ('2') does not match probability row count (2).",
    ),
    # L238: predictions must be a list...
    (
        "L238_predictions_dict",
        _payload(predictions={0: "a", 1: "b"}),
        "predictions must be a list of class indices when provided.",
    ),
    # ...and not a string (without that, "01" is rejected later with another message).
    (
        "L238_predictions_str",
        _payload(predictions="01"),
        "predictions must be a list of class indices when provided.",
    ),
    # L240: one prediction per row.
    (
        "L240_predictions_too_short",
        _payload(predictions=[0]),
        "predictions length (1) does not match num_samples (2).",
    ),
    # L245: each prediction is an integer...
    (
        "L245_prediction_float",
        _payload(predictions=[0.0, 1]),
        "predictions[0]=0.0 is outside [0, 2).",
    ),
    # ...is >= 0 (-1 would index the last column)...
    (
        "L245_prediction_negative",
        _payload(predictions=[0, -1]),
        "predictions[1]=-1 is outside [0, 2).",
    ),
    # ...and is < num_classes.
    (
        "L245_prediction_too_large",
        _payload(predictions=[0, 2]),
        "predictions[1]=2 is outside [0, 2).",
    ),
    # L263: sample_indices must be a list (#791 tested a string).
    (
        "L263_sample_indices_dict",
        _payload(sample_indices={0: "x", 1: "y"}),
        "sample_indices must be a list of integers when provided.",
    ),
    # L281: sample_filenames must be a list (#791 tested a string).
    (
        "L281_sample_filenames_dict",
        _payload(sample_filenames={"a_0.npy": 0, "b_0.npy": 1}),
        "sample_filenames must be a list of non-empty strings.",
    ),
    # L300: each file name must be a string.
    (
        "L300_sample_filename_not_str",
        _payload(sample_filenames=[5, "b_0.npy"]),
        "sample_filenames[0] must be a non-empty basename, got 5.",
    ),
    # L304: no backslash in a file name (os.path.basename doesn't catch it on Linux or macOS).
    (
        "L304_sample_filename_backslash",
        _payload(sample_filenames=["a_x\\a_0.npy", "b_0.npy"]),
        "sample_filenames[0] must be a non-empty basename, got 'a_x\\\\a_0.npy'.",
    ),
]


def test_cases_cover_all_16_rejecting_conditions():
    assert len(REJECTED) == 16
    assert len({name for name, _, _ in REJECTED}) == 16


def test_valid_payload_passes():
    validate_probabilities_payload(_payload())


@pytest.mark.parametrize(
    ("payload", "message"),
    [pytest.param(payload, message, id=name) for name, payload, message in REJECTED],
)
def test_condition_rejects_with_its_own_message(payload, message):
    with pytest.raises(ValueError, match=rf"^{re.escape(message)}$"):
        validate_probabilities_payload(payload)


def test_null_predictions_means_not_given():
    """L236: `predictions: null` is accepted, like a payload without the key."""
    out = validate_probabilities_payload(_payload(predictions=None))
    assert out["true_labels"].tolist() == [0, 1]


def test_null_sample_indices_means_not_given():
    """L261: `sample_indices: null` is accepted, like a payload without the key."""
    out = validate_probabilities_payload(_payload(sample_indices=None))
    assert out["true_labels"].tolist() == [0, 1]
