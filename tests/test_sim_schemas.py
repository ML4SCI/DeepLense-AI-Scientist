"""Simulation domain-schema validation and serialization."""

from __future__ import annotations

import json

import pytest
from pydantic import ValidationError

from dlens.schemas import (
    CosmologyParams,
    SimConfig,
    SimModelConfig,
    SimOutput,
    SubstructureType,
)


def test_defaults_are_sensible():
    cfg = SimConfig(substructure_type=SubstructureType.NO_SUBSTRUCTURE)
    assert cfg.model_config_name == SimModelConfig.MODEL_I
    assert cfg.num_images == 5
    assert cfg.z_halo == 0.5 and cfg.z_source == 1.0
    assert cfg.cosmology.H0 == 70.0


def test_vortex_requires_axion_mass_even_when_omitted():
    with pytest.raises(ValidationError, match="axion_mass is required"):
        SimConfig(substructure_type=SubstructureType.VORTEX, num_images=2)
    SimConfig(substructure_type=SubstructureType.VORTEX, axion_mass=1e-23, z_source=1.5)


def test_source_must_be_behind_lens_even_with_defaulted_zsource():
    with pytest.raises(ValidationError, match="greater than"):
        SimConfig(substructure_type=SubstructureType.CDM, z_halo=2.0)


def test_num_images_bounds():
    with pytest.raises(ValidationError):
        SimConfig(substructure_type=SubstructureType.CDM, num_images=0)
    with pytest.raises(ValidationError):
        SimConfig(substructure_type=SubstructureType.CDM, num_images=101)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("halo_mass", 0),
        ("halo_mass", -1),
        ("vortex_mass", 0),
        ("vortex_mass", -1),
        ("axion_mass", 0),
        ("axion_mass", -1),
        ("halo_mass", float("inf")),
        ("halo_mass", float("-inf")),
        ("halo_mass", float("nan")),
        ("vortex_mass", float("inf")),
        ("vortex_mass", float("-inf")),
        ("vortex_mass", float("nan")),
        ("axion_mass", float("inf")),
        ("axion_mass", float("-inf")),
        ("axion_mass", float("nan")),
    ],
)
def test_mass_fields_must_be_positive_and_finite(field, value):
    with pytest.raises(ValidationError):
        SimConfig(substructure_type=SubstructureType.CDM, **{field: value})


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("H0", 0),
        ("H0", -1),
        ("Om0", 0),
        ("Om0", -1),
        ("Ob0", 0),
        ("Ob0", -1),
        ("H0", float("inf")),
        ("H0", float("-inf")),
        ("H0", float("nan")),
        ("Om0", float("inf")),
        ("Om0", float("-inf")),
        ("Om0", float("nan")),
        ("Ob0", float("inf")),
        ("Ob0", float("-inf")),
        ("Ob0", float("nan")),
    ],
)
def test_cosmology_fields_must_be_positive_and_finite(field, value):
    with pytest.raises(ValidationError):
        SimConfig(
            substructure_type=SubstructureType.CDM,
            cosmology={"H0": 70.0, "Om0": 0.3, "Ob0": 0.05, field: value},
        )


def test_baryon_density_cannot_exceed_matter_density():
    with pytest.raises(ValidationError, match="cannot exceed"):
        SimConfig(
            substructure_type=SubstructureType.CDM,
            cosmology={"H0": 70.0, "Om0": 0.2, "Ob0": 0.3},
        )
    # Equal is allowed (edge case)
    SimConfig(
        substructure_type=SubstructureType.CDM,
        cosmology={"H0": 70.0, "Om0": 0.3, "Ob0": 0.3},
    )


def test_cosmology_params_reject_baryon_density_above_matter_density():
    # CosmologyParams is exported, so the constraint must hold without SimConfig.
    with pytest.raises(ValidationError, match="cannot exceed"):
        CosmologyParams(Om0=0.2, Ob0=0.3)
    CosmologyParams(Om0=0.3, Ob0=0.3)


def test_unknown_top_level_field_is_rejected():
    # A typo must not silently fall back to the default (num_images=5).
    with pytest.raises(ValidationError, match="num_image"):
        SimConfig(substructure_type=SubstructureType.CDM, num_image=50)


def test_unknown_nested_cosmology_field_is_rejected():
    # ``h0`` is not ``H0``; it must not be ignored in favour of H0=70.
    with pytest.raises(ValidationError, match="h0"):
        SimConfig(substructure_type=SubstructureType.CDM, cosmology={"h0": 67.0})
    with pytest.raises(ValidationError, match="h0"):
        CosmologyParams(h0=67.0)


def test_json_schema_forbids_additional_properties():
    # The agent's tool schema is built from SimConfig, so the LLM sees this too.
    schema = SimConfig.model_json_schema()
    assert schema["additionalProperties"] is False
    assert schema["$defs"]["CosmologyParams"]["additionalProperties"] is False


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("halo_mass", 0),
        ("halo_mass", -1),
        ("vortex_mass", 0),
        ("vortex_mass", -1),
        ("axion_mass", 0),
        ("axion_mass", -1),
        ("halo_mass", float("inf")),
        ("halo_mass", float("-inf")),
        ("halo_mass", float("nan")),
        ("vortex_mass", float("inf")),
        ("vortex_mass", float("-inf")),
        ("vortex_mass", float("nan")),
        ("axion_mass", float("inf")),
        ("axion_mass", float("-inf")),
        ("axion_mass", float("nan")),
    ],
)
def test_json_validation_rejects_invalid_mass_values(field, value):
    data = {"substructure_type": "cdm", field: value}

    with pytest.raises(ValidationError):
        SimConfig.model_validate_json(json.dumps(data))


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("H0", 0),
        ("H0", -1),
        ("Om0", 0),
        ("Om0", -1),
        ("Ob0", 0),
        ("Ob0", -1),
        ("H0", float("inf")),
        ("H0", float("-inf")),
        ("H0", float("nan")),
        ("Om0", float("inf")),
        ("Om0", float("-inf")),
        ("Om0", float("nan")),
        ("Ob0", float("inf")),
        ("Ob0", float("-inf")),
        ("Ob0", float("nan")),
    ],
)
def test_json_validation_rejects_invalid_cosmology_values(field, value):
    data = {
        "substructure_type": "cdm",
        "cosmology": {"H0": 70.0, "Om0": 0.3, "Ob0": 0.05, field: value},
    }

    with pytest.raises(ValidationError):
        SimConfig.model_validate_json(json.dumps(data))


def test_output_serialization_and_image_paths():
    cfg = SimConfig(substructure_type=SubstructureType.CDM)
    out = SimOutput(
        run_id="abcd1234",
        config=cfg,
        num_generated=2,
        image_shape=(64, 64),
        pixel_value_range=(0.0, 3.5),
        timestamp="2026-06-06T00:00:00+00:00",
        output_dir="simulations/abcd1234",
        filenames=["cdm_0000.npy", "cdm_0001.npy"],
        backend="mock",
    )
    dumped = out.model_dump(mode="json")
    assert dumped["config"]["model_config_name"] == "Model_I"
    assert dumped["image_shape"] == [64, 64]
    assert out.image_paths == [
        "simulations/abcd1234/cdm_0000.npy",
        "simulations/abcd1234/cdm_0001.npy",
    ]


@pytest.mark.parametrize("field", ["H0", "Om0", "Ob0"])
@pytest.mark.parametrize("value", [True, False], ids=["true", "false"])
def test_cosmology_params_rejects_bool_values(field, value):
    with pytest.raises(ValidationError, match=rf"{field} must be a number, not bool\."):
        CosmologyParams(**{field: value})


@pytest.mark.parametrize(
    "field",
    [
        "num_images",
        "halo_mass",
        "z_halo",
        "z_source",
        "axion_mass",
        "vortex_mass",
    ],
)
@pytest.mark.parametrize("value", [True, False], ids=["true", "false"])
def test_sim_config_rejects_bool_values(field, value):
    with pytest.raises(ValidationError, match=rf"{field} must be a number, not bool\."):
        SimConfig(substructure_type=SubstructureType.CDM, **{field: value})


@pytest.mark.parametrize("value", [1, 1.0], ids=["int", "float"])
def test_cosmology_params_accepts_numeric_one(value):
    params = CosmologyParams(H0=value, Om0=value, Ob0=value)
    assert params.H0 == 1.0
    assert params.Om0 == 1.0
    assert params.Ob0 == 1.0


@pytest.mark.parametrize("value", [1, 1.0], ids=["int", "float"])
def test_sim_config_accepts_numeric_values(value):
    cfg = SimConfig(
        substructure_type=SubstructureType.CDM,
        num_images=value,
        halo_mass=value,
        z_halo=value,
        z_source=value + 1,
        axion_mass=value,
        vortex_mass=value,
    )
    assert cfg.num_images == 1
    assert cfg.halo_mass == 1.0
    assert cfg.z_halo == 1.0
    assert cfg.z_source == 2.0
    assert cfg.axion_mass == 1.0
    assert cfg.vortex_mass == 1.0


def test_sim_config_accepts_none_for_optional_axion_mass():
    cfg = SimConfig(substructure_type=SubstructureType.CDM, axion_mass=None)
    assert cfg.axion_mass is None
