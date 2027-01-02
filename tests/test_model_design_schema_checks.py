"""Regression tests for architecture and training config schema checks (#904).

Each test targets one validation check in ``_model_design.py`` or
``_experiment.py`` so that switching that check off makes a test fail.
Offline, in-memory only.
"""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from dlens.schemas._experiment import ExperimentState
from dlens.schemas._model_design import (
    ArchitectureSpec,
    DatasetCharacteristics,
    TrainingConfig,
    characteristics_from_sim_outputs,
)

# Valid baseline: each test case overrides only the one thing it wants to break.
BASE_ARCH = {
    "name": "cnn_custom",
    "family": "cnn",
    "input_shape": (64, 64),
    "depths": [2, 2],
    "widths": [16, 32],
}


@pytest.mark.parametrize(
    "changes, message",
    [
        # L123: depths and widths must either both be given or both be omitted.
        ({"widths": None}, "depths and widths must be given together"),
        ({"depths": None}, "depths and widths must be given together"),
        # L126 (first half): lengths match here, so only the 2-4 stage check catches it.
        ({"depths": [2], "widths": [16]}, "need 2-4 stages"),
        ({"depths": [1] * 5, "widths": [16] * 5}, "need 2-4 stages"),
        # L126 (second half): 3 depths is valid (2-4), so only length mismatch catches it.
        ({"depths": [2, 2, 2]}, "need 2-4 stages"),
        # L130: width must stay inside 8-1024.
        ({"widths": [7, 32]}, "each stage width must be 8-1024"),
        ({"widths": [16, 2048]}, "each stage width must be 8-1024"),
    ],
    ids=[
        "depths_without_widths",
        "widths_without_depths",
        "one_stage_matching_lengths",
        "five_stages_matching_lengths",
        "mismatched_lengths_valid_stage_count",
        "width_below_min",
        "width_above_max",
    ],
)
def test_architecture_spec_rejects_invalid_structure(changes, message):
    with pytest.raises(ValidationError, match=message):
        ArchitectureSpec(**{**BASE_ARCH, **changes})


@pytest.mark.parametrize(
    "build, loc, error_type",
    [
        # _model_design.py L158, L166, L169: TrainingConfig knobs must be >= 0.
        (lambda: TrainingConfig(loss="cross_entropy", weight_decay=-1e-4), ("weight_decay",), "greater_than_equal"),
        (lambda: TrainingConfig(loss="cross_entropy", dropout=-0.1), ("dropout",), "greater_than_equal"),
        (lambda: TrainingConfig(loss="cross_entropy", early_stop_patience=-1), ("early_stop_patience",), "greater_than_equal"),
        # _experiment.py L99: ExperimentState iteration budget must be >= 1.
        (lambda: ExperimentState(hypothesis="h", max_iterations=0), ("max_iterations",), "greater_than_equal"),
    ],
    ids=[
        "negative_weight_decay",
        "negative_dropout",
        "negative_early_stop_patience",
        "zero_max_iterations",
    ],
)
def test_field_constraints_reject_out_of_range_values(build, loc, error_type):
    # Check loc and type instead of message text so this stays stable across pydantic versions.
    with pytest.raises(ValidationError) as exc:
        build()
    error = exc.value.errors()[0]
    assert error["loc"] == loc
    assert error["type"] == error_type


def test_characteristics_from_sim_outputs_rejects_empty_list():
    # _model_design.py L185: must raise ValueError rather than IndexError on [].
    with pytest.raises(ValueError, match="at least one SimOutput"):
        characteristics_from_sim_outputs([])


def test_upper_and_zero_boundaries_are_accepted():
    # Pin inclusive limits (4 stages, depth 6, width 1024; zero for >=0 knobs)
    # so changing <= to < or >= to > fails a test.
    spec = ArchitectureSpec(
        **{
            **BASE_ARCH,
            "depths": [1, 2, 4, 6],
            "widths": [8, 16, 64, 1024],
        }
    )
    assert spec.depths == [1, 2, 4, 6]
    assert spec.widths == [8, 16, 64, 1024]

    config = TrainingConfig(
        loss="cross_entropy",
        weight_decay=0.0,
        dropout=0.0,
        early_stop_patience=0,
    )
    assert config.weight_decay == 0.0
    assert config.dropout == 0.0
    assert config.early_stop_patience == 0

    state = ExperimentState(hypothesis="h", max_iterations=1)
    assert state.max_iterations == 1


@pytest.mark.parametrize(
    "build, loc",
    [
        # learning_rate and weight_decay are capped at 1.0 (#1089).
        (lambda: TrainingConfig(loss="cross_entropy", learning_rate=1.0001), ("learning_rate",)),
        (lambda: TrainingConfig(loss="cross_entropy", weight_decay=1.0001), ("weight_decay",)),
    ],
    ids=[
        "learning_rate_above_one",
        "weight_decay_above_one",
    ],
)
def test_training_config_rejects_values_above_one(build, loc):
    with pytest.raises(ValidationError) as exc:
        build()
    error = exc.value.errors()[0]
    assert error["loc"] == loc
    assert error["type"] == "less_than_equal"


def test_training_config_accepts_one_and_patience_above_epochs():
    # 1.0 is the inclusive cap for both fields (#1089), and a patience
    # above epochs stays valid: it means train to the end, keep best epoch.
    config = TrainingConfig(
        loss="cross_entropy",
        learning_rate=1.0,
        weight_decay=1.0,
        epochs=30,
        early_stop_patience=5000,
    )
    assert config.learning_rate == 1.0
    assert config.weight_decay == 1.0
    assert config.early_stop_patience == 5000   
# --------------------------------------------------------------------------- #
# Unknown fields (#1009): a misspelled field must be refused and named, not
# silently dropped so that the default is used instead.
# --------------------------------------------------------------------------- #

BASE_TRAINING = {"loss": "cross_entropy", "learning_rate": 1e-3}
BASE_CHARACTERISTICS = {"image_shape": (64, 64), "channels": 3}


@pytest.mark.parametrize(
    "model, data, unknown",
    [
        (ArchitectureSpec, {**BASE_ARCH, "depth": [2, 2], "width": [16, 32]}, "depth"),
        (TrainingConfig, {**BASE_TRAINING, "epochs_": 5}, "epochs_"),
        (TrainingConfig, {**BASE_TRAINING, "early_stopping_patience": 4}, "early_stopping_patience"),
        (DatasetCharacteristics, {"image_shape": (64, 64), "chanels": 3}, "chanels"),
    ],
    ids=["architecture_depth_width", "training_epochs_", "training_early_stopping_patience",
         "characteristics_chanels"],
)
def test_design_models_reject_unknown_field(model, data, unknown):
    with pytest.raises(ValidationError, match=unknown):
        model(**data)


@pytest.mark.parametrize(
    "model, data",
    [
        (ArchitectureSpec, BASE_ARCH),
        (TrainingConfig, {**BASE_TRAINING, "epochs": 5, "early_stop_patience": 4}),
        (DatasetCharacteristics, BASE_CHARACTERISTICS),
    ],
    ids=["architecture", "training_config", "characteristics"],
)
def test_design_models_round_trip_as_json(model, data):
    original = model(**data)
    assert model.model_validate(original.model_dump(mode="json")) == original


NUMERIC_FIELDS = [
    (DatasetCharacteristics, BASE_CHARACTERISTICS, "image_shape"),
    (DatasetCharacteristics, BASE_CHARACTERISTICS, "channels"),
    (DatasetCharacteristics, BASE_CHARACTERISTICS, "num_classes"),
    (DatasetCharacteristics, BASE_CHARACTERISTICS, "num_samples"),
    (ArchitectureSpec, BASE_ARCH, "input_shape"),
    (ArchitectureSpec, BASE_ARCH, "channels"),
    (ArchitectureSpec, BASE_ARCH, "num_classes"),
    (ArchitectureSpec, BASE_ARCH, "depths"),
    (ArchitectureSpec, BASE_ARCH, "widths"),
    (TrainingConfig, BASE_TRAINING, "learning_rate"),
    (TrainingConfig, BASE_TRAINING, "batch_size"),
    (TrainingConfig, BASE_TRAINING, "epochs"),
    (TrainingConfig, BASE_TRAINING, "weight_decay"),
    (TrainingConfig, BASE_TRAINING, "dropout"),
    (TrainingConfig, BASE_TRAINING, "early_stop_patience"),
]


@pytest.mark.parametrize("model,base,field", NUMERIC_FIELDS)
@pytest.mark.parametrize("value", [True, False])
def test_numeric_fields_reject_booleans(model, base, field, value):
    with pytest.raises(ValidationError) as exc_info:
        model(**{**base, field: value})
    errors = exc_info.value.errors()
    assert any(error["loc"] == (field,) for error in errors)
    assert any("must be a number not bool" in error["msg"] for error in errors)


@pytest.mark.parametrize(
    "model,base,field,value",
    [
        (DatasetCharacteristics, BASE_CHARACTERISTICS, "image_shape", (True, 64)),
        (DatasetCharacteristics, BASE_CHARACTERISTICS, "image_shape", [64, False]),
        (ArchitectureSpec, BASE_ARCH, "input_shape", (64, True)),
        (ArchitectureSpec, BASE_ARCH, "input_shape", [False, 64]),
        (ArchitectureSpec, BASE_ARCH, "depths", [True, 2]),
        (ArchitectureSpec, BASE_ARCH, "widths", [16, False]),
    ],
)
def test_numeric_sequence_fields_reject_boolean_items(model, base, field, value):
    with pytest.raises(ValidationError) as exc_info:
        model(**{**base, field: value})
    errors = exc_info.value.errors()
    assert any(error["loc"] == (field,) for error in errors)
    assert any("must be a number not bool" in error["msg"] for error in errors)


@pytest.mark.parametrize(
    "model,base,field,value",
    [
        (DatasetCharacteristics, BASE_CHARACTERISTICS, "image_shape", (64, 64)),
        (DatasetCharacteristics, BASE_CHARACTERISTICS, "channels", 1),
        (DatasetCharacteristics, BASE_CHARACTERISTICS, "num_classes", 2),
        (DatasetCharacteristics, BASE_CHARACTERISTICS, "num_classes", None),
        (DatasetCharacteristics, BASE_CHARACTERISTICS, "num_samples", 1),
        (DatasetCharacteristics, BASE_CHARACTERISTICS, "num_samples", None),
        (ArchitectureSpec, BASE_ARCH, "input_shape", (64, 64)),
        (ArchitectureSpec, BASE_ARCH, "channels", 1),
        (ArchitectureSpec, BASE_ARCH, "num_classes", 2),
        (ArchitectureSpec, BASE_ARCH, "depths", [2, 2]),
        (ArchitectureSpec, BASE_ARCH, "widths", [8, 32]),
        (TrainingConfig, BASE_TRAINING, "learning_rate", 0.01),
        (TrainingConfig, BASE_TRAINING, "batch_size", 1),
        (TrainingConfig, BASE_TRAINING, "epochs", 1),
        (TrainingConfig, BASE_TRAINING, "weight_decay", 0.01),
        (TrainingConfig, BASE_TRAINING, "dropout", 0.5),
        (TrainingConfig, BASE_TRAINING, "early_stop_patience", 1),
    ],
)
def test_numeric_fields_accept_valid_numbers(model, base, field, value):
    assert getattr(model(**{**base, field: value}), field) is not None or value is None


@pytest.mark.parametrize(
    "model,base,field",
    [
        (TrainingConfig, BASE_TRAINING, "augment"),
        (ArchitectureSpec, BASE_ARCH, "physics_informed"),
    ],
)
@pytest.mark.parametrize("value", [True, False])
def test_boolean_fields_still_accept_booleans(model, base, field, value):
    assert getattr(model(**{**base, field: value}), field) is value

