
from copy import deepcopy

import pytest
from pydantic import ValidationError

from dlens.schemas import DatasetClassSpec, DatasetPlan, SimConfig


GOOD_SIM = {
    "substructure_type": "cdm",
    "cosmology": {
        "H0": 70.0,
        "Om0": 0.3,
        "Ob0": 0.05,
    },
}

GOOD_PLAN = {
    "classes": [
        {"substructure_type": "no_sub", "num_images": 2},
        {"substructure_type": "cdm", "num_images": 2},
    ],
    "seed": 0,
}


def set_value(data, path, value):
    *parents, last = path
    for key in parents:
        data = data[key]
    data[last] = value


def set_halo_upper_bound(data):
    data["z_halo"] = 5
    data["z_source"] = 6


CASES = [
    (SimConfig, GOOD_SIM, lambda d: set_value(d, ["cosmology", "Om0"], 0), ("cosmology", "Om0"), "greater_than"),
    (SimConfig, GOOD_SIM, lambda d: set_value(d, ["cosmology", "Ob0"], float("inf")), ("cosmology", "Ob0"), "finite_number"),
    (SimConfig, GOOD_SIM, lambda d: set_value(d, ["z_halo"], 0), ("z_halo",), "greater_than"),
    (SimConfig, GOOD_SIM, set_halo_upper_bound, ("z_halo",), "less_than"),
    (SimConfig, GOOD_SIM, lambda d: set_value(d, ["z_source"], 0), ("z_source",), "greater_than"),
    (SimConfig, GOOD_SIM, lambda d: set_value(d, ["z_source"], 10), ("z_source",), "less_than"),
    (DatasetPlan, GOOD_PLAN, lambda d: set_value(d, ["classes", 0, "halo_mas"], 1e13), ("classes", 0, "halo_mas"), "extra_forbidden"),
    (DatasetPlan, GOOD_PLAN, lambda d: set_value(d, ["classes", 0, "num_images"], -3), ("classes", 0, "num_images"), "greater_than"),
    (DatasetPlan, GOOD_PLAN, lambda d: set_value(d, ["classes", 0, "halo_mass"], 0), ("classes", 0, "halo_mass"), "greater_than"),
    (DatasetPlan, GOOD_PLAN, lambda d: set_value(d, ["classes", 0, "halo_mass"], float("inf")), ("classes", 0, "halo_mass"), "finite_number"),
    (DatasetPlan, GOOD_PLAN, lambda d: set_value(d, ["classes", 0, "z_halo"], 0), ("classes", 0, "z_halo"), "greater_than"),
    (DatasetPlan, GOOD_PLAN, lambda d: set_value(d, ["classes", 0, "z_halo"], 5), ("classes", 0, "z_halo"), "less_than"),
    (DatasetPlan, GOOD_PLAN, lambda d: set_value(d, ["classes", 0, "z_source"], 0), ("classes", 0, "z_source"), "greater_than"),
    (DatasetPlan, GOOD_PLAN, lambda d: set_value(d, ["classes", 0, "z_source"], 10), ("classes", 0, "z_source"), "less_than"),
    (DatasetPlan, GOOD_PLAN, lambda d: set_value(d, ["classes", 0, "axion_mass"], 0), ("classes", 0, "axion_mass"), "greater_than"),
    (DatasetPlan, GOOD_PLAN, lambda d: set_value(d, ["classes", 0, "axion_mass"], float("inf")), ("classes", 0, "axion_mass"), "finite_number"),
    (DatasetPlan, GOOD_PLAN, lambda d: set_value(d, ["classes", 0, "vortex_mass"], -1), ("classes", 0, "vortex_mass"), "greater_than"),
    (DatasetPlan, GOOD_PLAN, lambda d: set_value(d, ["classes", 0, "vortex_mass"], float("inf")), ("classes", 0, "vortex_mass"), "finite_number"),
    (DatasetPlan, GOOD_PLAN, lambda d: set_value(d, ["classes"], []), ("classes",), "too_short"),
    (DatasetPlan, GOOD_PLAN, lambda d: set_value(d, ["max_chunk_size"], 0), ("max_chunk_size",), "greater_than_equal"),
]


@pytest.mark.parametrize(
    ("schema", "base", "mutate", "expected_loc", "expected_type"),
    CASES,
    ids=[
        "cosmology-om0-positive",
        "cosmology-ob0-finite",
        "z-halo-positive",
        "z-halo-upper-bound",
        "z-source-positive",
        "z-source-upper-bound",
        "class-extra-forbidden",
        "class-num-images-positive",
        "class-halo-mass-positive",
        "class-halo-mass-finite",
        "class-z-halo-positive",
        "class-z-halo-upper-bound",
        "class-z-source-positive",
        "class-z-source-upper-bound",
        "class-axion-mass-positive",
        "class-axion-mass-finite",
        "class-vortex-mass-positive",
        "class-vortex-mass-finite",
        "plan-requires-classes",
        "plan-max-chunk-size-positive",
    ],
)
def test_schema_rejects_invalid_values(schema, base, mutate, expected_loc, expected_type):
    data = deepcopy(base)
    mutate(data)

    with pytest.raises(ValidationError) as exc_info:
        schema.model_validate(data)

    error = exc_info.value.errors()[0]

    assert error["loc"] == expected_loc
    assert error["type"] == expected_type


@pytest.mark.parametrize(
    "overrides",
    [
        {"z_halo": 1e-6},
        {"z_halo": 4.99, "z_source": 5.0},
        {"z_source": 9.99},
    ],
    ids=[
        "z-halo-lower-bound",
        "z-halo-near-upper-bound",
        "z-source-near-upper-bound",
    ],
)
def test_sim_config_accepts_valid_redshift_boundaries(overrides):
    config = {
        "substructure_type": "cdm",
        **overrides,
    }

    SimConfig.model_validate(config)


@pytest.mark.parametrize("max_chunk_size", [1, 100])
def test_dataset_plan_accepts_valid_boundaries(max_chunk_size):
    plan = {
        "classes": [
            {
                "substructure_type": "cdm",
                "num_images": 1,
                "class_name": None,
                "halo_mass": None,
                "z_halo": 4.99,
                "z_source": 9.99,
                "axion_mass": None,
                "vortex_mass": None,
                "cosmology": None,
            }
        ],
        "max_chunk_size": max_chunk_size,
    }

    DatasetPlan.model_validate(plan)


BOOLEAN_FIELDS = [
    (DatasetClassSpec, "num_images"),
    (DatasetClassSpec, "halo_mass"),
    (DatasetClassSpec, "z_halo"),
    (DatasetClassSpec, "z_source"),
    (DatasetClassSpec, "axion_mass"),
    (DatasetClassSpec, "vortex_mass"),
    (DatasetPlan, "halo_mass"),
    (DatasetPlan, "z_halo"),
    (DatasetPlan, "z_source"),
    (DatasetPlan, "axion_mass"),
    (DatasetPlan, "vortex_mass"),
    (DatasetPlan, "max_chunk_size"),
]


def _schema_data(schema, field, value):
    if schema is DatasetClassSpec:
        return {"substructure_type": "cdm", "num_images": 1, field: value}
    return {
        "classes": [{"substructure_type": "cdm", "num_images": 1}],
        "z_source": 2.0,
        field: value,
    }


@pytest.mark.parametrize(("schema", "field"), BOOLEAN_FIELDS)
@pytest.mark.parametrize("value", [True, False], ids=["true", "false"])
def test_dataset_plan_schemas_reject_boolean_numeric_fields(schema, field, value):
    with pytest.raises(ValidationError) as exc_info:
        schema.model_validate(_schema_data(schema, field, value))

    assert any(
        field in error["loc"] and field in error["msg"]
        for error in exc_info.value.errors()
    )


@pytest.mark.parametrize(
    ("schema", "field", "value"),
    [
        (DatasetClassSpec, "num_images", 1),
        (DatasetClassSpec, "halo_mass", 1),
        (DatasetClassSpec, "halo_mass", None),
        (DatasetClassSpec, "z_halo", 1.0),
        (DatasetClassSpec, "z_halo", None),
        (DatasetClassSpec, "z_source", 2),
        (DatasetClassSpec, "z_source", None),
        (DatasetClassSpec, "axion_mass", None),
        (DatasetClassSpec, "vortex_mass", 1.0),
        (DatasetClassSpec, "vortex_mass", None),
        (DatasetPlan, "halo_mass", 1),
        (DatasetPlan, "z_halo", 1.0),
        (DatasetPlan, "z_source", 2),
        (DatasetPlan, "axion_mass", None),
        (DatasetPlan, "vortex_mass", 1.0),
        (DatasetPlan, "max_chunk_size", 3),
    ],
)
def test_dataset_plan_schemas_keep_valid_numeric_fields(schema, field, value):
    model = schema.model_validate(_schema_data(schema, field, value))

    assert getattr(model, field) == value
