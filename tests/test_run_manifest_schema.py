
from __future__ import annotations

from typing import Any

import pytest
from pydantic import ValidationError

from dlens.schemas import RunManifest


def _valid_manifest_payload() -> dict[str, Any]:
    #Return a valid manifest payload containing one entry of each nested model.
    return {
        "schema_version": 1,
        "created_at": "2026-12-23T00:00:00+00:00",
        "hardware": {"cpu_count": 8},
        "planner_seed": 0,
        "datasets": {
            "train": {
                "dataset": {
                    "root": "data/train",
                    "class_names": ["no_sub", "cdm"],
                    "image_shape": [64, 64],
                },
                "sha256": "a" * 64,
            }
        },
        "training_runs": [{"iteration": 0}],
        "artifacts": [
            {
                "iteration": 0,
                "kind": "checkpoint",
                "path": "run/model.pt",
                "weights_sha256": "b" * 64,
            }
        ],
        "stage_records": [
            {
                "stage": "train",
                "path": "run/train.json",
                "sha256": "c" * 64,
            }
        ],
    }


def _set_at(
    payload: dict[str, Any],
    path: tuple[str | int, ...],
    value: Any,
) -> None:
    target: Any = payload
    for key in path[:-1]:
        target = target[key]
    target[path[-1]] = value


INVALID_FIELD_CASES = [
    pytest.param(
        ("hardware", "cpu_count"),
        0,
        "greater_than_equal",
        id="hardware.cpu_count_ge_1",
    ),
    pytest.param(
        ("datasets", "train", "sha256"),
        "not-a-digest",
        "string_pattern_mismatch",
        id="dataset_identity.sha256_pattern",
    ),
    pytest.param(
        ("training_runs", 0, "iteration"),
        -1,
        "greater_than_equal",
        id="training_run.iteration_ge_0",
    ),
    pytest.param(
        ("artifacts", 0, "iteration"),
        -1,
        "greater_than_equal",
        id="artifact.iteration_ge_0",
    ),
    pytest.param(
        ("artifacts", 0, "kind"),
        "",
        "string_too_short",
        id="artifact.kind_min_length_1",
    ),
    pytest.param(
        ("artifacts", 0, "path"),
        "",
        "string_too_short",
        id="artifact.path_min_length_1",
    ),
    pytest.param(
        ("artifacts", 0, "weights_sha256"),
        "B" * 64,
        "string_pattern_mismatch",
        id="artifact.weights_sha256_lowercase_hex",
    ),
    pytest.param(
        ("stage_records", 0, "stage"),
        "",
        "string_too_short",
        id="stage_record.stage_min_length_1",
    ),
    pytest.param(
        ("stage_records", 0, "path"),
        "",
        "string_too_short",
        id="stage_record.path_min_length_1",
    ),
    pytest.param(
        ("stage_records", 0, "sha256"),
        "c" * 63,
        "string_pattern_mismatch",
        id="stage_record.sha256_length_64",
    ),
    pytest.param(
        ("schema_version",),
        0,
        "greater_than_equal",
        id="run_manifest.schema_version_ge_1",
    ),
    pytest.param(
        ("created_at",),
        "",
        "string_too_short",
        id="run_manifest.created_at_min_length_1",
    ),
    pytest.param(
        ("planner_seed",),
        -1,
        "greater_than_equal",
        id="run_manifest.planner_seed_ge_0",
    ),
    pytest.param(
        ("planer_seed",),
        3,
        "extra_forbidden",
        id="run_manifest.extra_forbid",
    ),
]


@pytest.mark.parametrize(("path", "bad_value", "expected_type"), INVALID_FIELD_CASES)
def test_run_manifest_rejects_invalid_field_values(
    path: tuple[str | int, ...],
    bad_value: Any,
    expected_type: str,
) -> None:
    payload = _valid_manifest_payload()
    _set_at(payload, path, bad_value)

    with pytest.raises(ValidationError) as exc_info:
        RunManifest.model_validate(payload)

    errors = exc_info.value.errors()
    assert len(errors) == 1
    assert errors[0]["loc"] == path
    assert errors[0]["type"] == expected_type


@pytest.mark.parametrize(
    "path",
    [
        pytest.param(("hardware", "unknown_field"), id="hardware"),
        pytest.param(("datasets", "train", "unknown_field"), id="dataset_identity"),
        pytest.param(("training_runs", 0, "unknown_field"), id="training_run"),
        pytest.param(("artifacts", 0, "unknown_field"), id="artifact"),
        pytest.param(("stage_records", 0, "unknown_field"), id="stage_record"),
    ],
)
def test_nested_models_forbid_extra_fields(path: tuple[str | int, ...]) -> None:
    payload = _valid_manifest_payload()
    _set_at(payload, path, "unexpected")

    with pytest.raises(ValidationError) as exc_info:
        RunManifest.model_validate(payload)

    errors = exc_info.value.errors()
    assert len(errors) == 1
    assert errors[0]["loc"] == path
    assert errors[0]["type"] == "extra_forbidden"


def test_run_manifest_accepts_edge_values_and_optional_nones() -> None:
    hex_digest = "0123456789abcdef" * 4

    edge_payload = _valid_manifest_payload()
    edge_payload["schema_version"] = 1
    edge_payload["created_at"] = "t"
    edge_payload["planner_seed"] = 0
    edge_payload["hardware"]["cpu_count"] = 1
    edge_payload["datasets"]["train"]["sha256"] = hex_digest
    edge_payload["training_runs"][0]["iteration"] = 0
    edge_payload["artifacts"][0]["iteration"] = 0
    edge_payload["artifacts"][0]["kind"] = "k"
    edge_payload["artifacts"][0]["path"] = "p"
    edge_payload["artifacts"][0]["weights_sha256"] = hex_digest
    edge_payload["stage_records"][0]["stage"] = "s"
    edge_payload["stage_records"][0]["path"] = "p"
    edge_payload["stage_records"][0]["sha256"] = hex_digest

    edge_manifest = RunManifest.model_validate(edge_payload)
    assert edge_manifest.schema_version == 1
    assert edge_manifest.created_at == "t"
    assert edge_manifest.planner_seed == 0
    assert edge_manifest.hardware.cpu_count == 1
    assert edge_manifest.datasets["train"].sha256 == hex_digest
    assert edge_manifest.training_runs[0].iteration == 0
    assert edge_manifest.artifacts[0].iteration == 0
    assert edge_manifest.artifacts[0].kind == "k"
    assert edge_manifest.artifacts[0].path == "p"
    assert edge_manifest.artifacts[0].weights_sha256 == hex_digest
    assert edge_manifest.stage_records[0].stage == "s"
    assert edge_manifest.stage_records[0].path == "p"
    assert edge_manifest.stage_records[0].sha256 == hex_digest

    optional_none_payload = _valid_manifest_payload()
    optional_none_payload["hardware"]["cpu_count"] = None
    optional_none_payload["datasets"]["train"]["sha256"] = None
    optional_none_payload["artifacts"][0]["weights_sha256"] = None
    optional_none_payload["planner_seed"] = None

    optional_manifest = RunManifest.model_validate(optional_none_payload)
    assert optional_manifest.hardware.cpu_count is None
    assert optional_manifest.datasets["train"].sha256 is None
    assert optional_manifest.artifacts[0].weights_sha256 is None
    assert optional_manifest.planner_seed is None


def test_run_manifest_json_round_trip() -> None:
    manifest = RunManifest.model_validate(_valid_manifest_payload())
    restored = RunManifest.model_validate_json(manifest.model_dump_json())
    assert restored == manifest
