"""Offline unit tests for reproducible experiment run manifests (#606)."""

from __future__ import annotations

import hashlib
import json
import os
import sys
from pathlib import Path

import pytest

from dlens.schemas._downstream import DatasetRef, TrainResult
from dlens.schemas._experiment import ExperimentRun, ExperimentState
from dlens.schemas._dataset_plan import (
    DatasetClassSpec,
    DatasetManifest,
    DatasetPlan,
    DatasetPlanStatus,
    SubstructureType,
)
from dlens.schemas._run_manifest import RunManifest
from dlens.tools._dataset_integrity import DATASET_SHA256_RULE
from dlens.tools._run_manifest import (
    _relative_path,
    build_run_manifest,
    write_run_manifest,
)


def _experiment_state(weights_path: Path) -> ExperimentState:
    """Create a minimal experiment state with one completed training run."""
    train_result = TrainResult(
        run_id="test-run",
        weights_path=str(weights_path),
        backend="torch",
        num_classes=3,
        metrics={"accuracy": 0.95},
    )

    return ExperimentState(
        hypothesis="Test experiment",
        runs=[
            ExperimentRun(
                iteration=1,
                train_result=train_result,
            )
        ],
    )


def test_build_manifest_records_checkpoint_hash_and_relative_path(tmp_path):
    weights = tmp_path / "models" / "model.pt"
    weights.parent.mkdir(parents=True)
    weights.write_bytes(b"test checkpoint")

    manifest_path = tmp_path / "manifest.json"

    manifest = build_run_manifest(
        manifest_path=manifest_path,
        state=_experiment_state(weights),
        planner_model="test-model",
    )

    assert manifest.schema_version == 1
    assert manifest.planner_model == "test-model"
    assert len(manifest.artifacts) == 1

    artifact = manifest.artifacts[0]
    assert artifact.kind == "checkpoint"
    assert Path(artifact.path) == Path("models") / "model.pt"
    assert artifact.weights_sha256 == hashlib.sha256(b"test checkpoint").hexdigest()


def test_build_manifest_handles_missing_checkpoint(tmp_path):
    missing_weights = tmp_path / "missing" / "model.pt"

    manifest = build_run_manifest(
        manifest_path=tmp_path / "manifest.json",
        state=_experiment_state(missing_weights),
    )

    assert len(manifest.artifacts) == 1
    assert manifest.artifacts[0].weights_sha256 is None


def test_build_manifest_training_run_has_only_iteration_key(tmp_path):
    manifest = build_run_manifest(
        manifest_path=tmp_path / "manifest.json",
        state=_experiment_state(tmp_path / "model.pt"),
    )

    data = manifest.model_dump()

    assert data["training_runs"] == [{"iteration": 1}]


def test_build_manifest_lists_a_reused_result_once(tmp_path):
    state = _experiment_state(tmp_path / "model.pt")
    state.runs.append(
        ExperimentRun(
            iteration=3, train_result=state.runs[0].train_result, reused_from_iteration=1
        )
    )

    manifest = build_run_manifest(manifest_path=tmp_path / "manifest.json", state=state)

    assert [run.iteration for run in manifest.training_runs] == [1]
    assert [artifact.iteration for artifact in manifest.artifacts] == [1]


def test_build_manifest_skips_run_without_train_result(tmp_path):
    manifest = build_run_manifest(
        manifest_path=tmp_path / "manifest.json",
        state=ExperimentState(
            hypothesis="Test experiment",
            runs=[ExperimentRun(iteration=1)],
        ),
    )

    assert manifest.training_runs == []
    assert manifest.artifacts == []


def test_build_manifest_prefers_recorded_checkpoint_hash(tmp_path):
    missing_weights = tmp_path / "missing" / "model.pt"
    recorded_hash = "ab" * 32

    train_result = TrainResult(
        run_id="test-run",
        weights_path=str(missing_weights),
        backend="torch",
        num_classes=3,
        metrics={"accuracy": 0.95},
        weights_sha256=recorded_hash,
    )

    state = ExperimentState(
        hypothesis="Test recorded checkpoint hash",
        runs=[
            ExperimentRun(
                iteration=1,
                train_result=train_result,
            )
        ],
    )

    manifest = build_run_manifest(
        manifest_path=tmp_path / "manifest.json",
        state=state,
    )

    assert not missing_weights.exists()
    assert manifest.artifacts[0].weights_sha256 == recorded_hash


def test_build_manifest_records_existing_stage_records(tmp_path):
    record = tmp_path / "datasets" / "manifest.json"
    record.parent.mkdir(parents=True)
    record.write_text('{"status": "complete"}', encoding="utf-8")

    dataset = DatasetRef(
        root=str(tmp_path / "dataset"),
        class_names=["no_sub", "cdm", "axion"],
        image_shape=(64, 64),
        num_samples=30,
    )

    manifest = build_run_manifest(
        manifest_path=tmp_path / "manifest.json",
        state=ExperimentState(hypothesis="Test experiment"),
        datasets={"training": dataset},
        stage_records={"dataset_plan": record},
    )

    assert manifest.datasets["training"].dataset == dataset
    assert manifest.datasets["training"].sha256 is None

    assert len(manifest.stage_records) == 1
    stage = manifest.stage_records[0]
    assert stage.stage == "dataset_plan"
    assert Path(stage.path) == Path("datasets") / "manifest.json"
    assert stage.sha256 == hashlib.sha256(record.read_bytes()).hexdigest()


def test_build_manifest_preserves_dataset_seed_metadata(tmp_path):
    dataset = DatasetRef(
        root=str(tmp_path / "dataset"),
        class_names=["no_sub", "cdm", "axion"],
        image_shape=(64, 64),
        num_samples=30,
    )

    dataset_manifest = DatasetManifest(
        plan_id="test-plan",
        status=DatasetPlanStatus.COMPLETED,
        created_at="2026-12-21T10:00:00+00:00",
        updated_at="2026-12-21T10:00:00+00:00",
        output_dir=dataset.root,
        plan=DatasetPlan(
            classes=[
                DatasetClassSpec(
                    substructure_type=SubstructureType.CDM,
                    num_images=30,
                )
            ],
        ),
        class_names=dataset.class_names,
        class_mapping={},
        image_shape=dataset.image_shape,
        total_requested=30,
        total_generated=30,
        per_class_requested={},
        per_class_generated={},
        backend="test",
        seed=42,
        seed_rule="test-seed-rule",
    )

    manifest = build_run_manifest(
        manifest_path=tmp_path / "run_manifest.json",
        state=ExperimentState(hypothesis="Test experiment"),
        datasets={"training": dataset},
        dataset_manifests={"training": dataset_manifest},
        planner_seed=42,
    )

    identity = manifest.datasets["training"]
    assert identity.seed == 42
    assert identity.seed_rule == "test-seed-rule"
    assert manifest.planner_seed == 42
    assert identity.sha256 is None


def test_build_manifest_skips_missing_stage_records(tmp_path):
    missing_record = tmp_path / "missing" / "manifest.json"

    manifest = build_run_manifest(
        manifest_path=tmp_path / "manifest.json",
        state=ExperimentState(hypothesis="Test experiment"),
        stage_records={"dataset_plan": missing_record},
    )

    assert manifest.stage_records == []


def test_write_run_manifest_creates_utf8_json(tmp_path):
    output = tmp_path / "nested" / "run_manifest.json"

    manifest = build_run_manifest(
        manifest_path=output,
        state=ExperimentState(hypothesis="UTF-8 test"),
        planner_model="test-model-\u03b1\u2192\u03b2",
    )

    assert manifest.planner_model == "test-model-\u03b1\u2192\u03b2"

    result = write_run_manifest(manifest, output)

    assert result == output
    assert output.exists()

    content = output.read_text(encoding="utf-8")
    assert "test-model-\u03b1\u2192\u03b2" in content
    assert '"schema_version": 1' in content

    data = json.loads(content)
    assert data["schema_version"] == 1
    assert data["planner_model"] == "test-model-\u03b1\u2192\u03b2"
    assert data["created_at"] == manifest.created_at


def test_relative_path_falls_back_when_drives_differ(tmp_path, monkeypatch):
    artifact = tmp_path / "models" / "model.pt"
    artifact.parent.mkdir()
    artifact.write_bytes(b"checkpoint")

    manifest = tmp_path / "manifest.json"

    def raise_cross_drive_error(*args, **kwargs):
        raise ValueError("path is on a different drive")

    monkeypatch.setattr(
        "dlens.tools._run_manifest.os.path.relpath",
        raise_cross_drive_error,
    )

    assert _relative_path(artifact, manifest) == str(artifact.resolve())


def test_old_manifest_json_loads_without_new_optional_fields():
    old_manifest = {
        "schema_version": 1,
        "created_at": "2026-12-20T10:00:00+00:00",
        "datasets": {},
    }

    manifest = RunManifest.model_validate(old_manifest)

    assert manifest.planner_seed is None
    assert manifest.datasets == {}



def test_build_manifest_records_empty_processor_as_none(tmp_path, monkeypatch):
    monkeypatch.setattr("dlens.tools._run_manifest.platform.processor", lambda: "")

    manifest = build_run_manifest(
        manifest_path=tmp_path / "manifest.json",
        state=ExperimentState(hypothesis="Test experiment"),
    )

    assert manifest.hardware.processor is None


def _two_datasets(tmp_path: Path) -> dict[str, DatasetRef]:
    return {
        name: DatasetRef(
            root=str(tmp_path / name),
            class_names=["no_sub", "cdm", "axion"],
            image_shape=(64, 64),
            num_samples=30,
        )
        for name in ("training", "validation")
    }


def test_build_manifest_records_dataset_digests_with_rule(tmp_path):
    manifest = build_run_manifest(
        manifest_path=tmp_path / "run_manifest.json",
        state=ExperimentState(hypothesis="Test experiment"),
        datasets=_two_datasets(tmp_path),
        dataset_digests={"training": "a" * 64},
    )

    training = manifest.datasets["training"]
    assert training.sha256 == "a" * 64
    assert training.sha256_rule == DATASET_SHA256_RULE
    validation = manifest.datasets["validation"]
    assert validation.sha256 is None
    assert validation.sha256_rule is None

    path = write_run_manifest(manifest, tmp_path / "run_manifest.json")
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    assert raw["datasets"]["training"]["sha256_rule"] == DATASET_SHA256_RULE
    assert "sha256_rule" not in raw["datasets"]["validation"]
    assert RunManifest.model_validate(raw) == manifest


def test_build_manifest_without_dataset_digests_keeps_old_output(tmp_path):
    manifest = build_run_manifest(
        manifest_path=tmp_path / "run_manifest.json",
        state=ExperimentState(hypothesis="Test experiment"),
        datasets=_two_datasets(tmp_path),
    )

    for identity in manifest.datasets.values():
        assert identity.sha256 is None
        assert identity.sha256_rule is None
        assert "sha256_rule" not in identity.model_dump(mode="json")


def test_build_manifest_rejects_digest_for_unknown_dataset(tmp_path):
    with pytest.raises(ValueError, match="no matching dataset"):
        build_run_manifest(
            manifest_path=tmp_path / "run_manifest.json",
            state=ExperimentState(hypothesis="Test experiment"),
            datasets=_two_datasets(tmp_path),
            dataset_digests={"test": "a" * 64},
        )


def test_write_run_manifest_preserves_existing_file_on_encoding_error(tmp_path):
    output = tmp_path / "run_manifest.json"
    original = build_run_manifest(
        manifest_path=output,
        state=ExperimentState(hypothesis="original manifest"),
        planner_model="original-model",
    )
    write_run_manifest(original, output)
    before = output.read_bytes()

    broken = build_run_manifest(
        manifest_path=output,
        state=ExperimentState(hypothesis="broken manifest"),
        planner_model="model\udcff",
    )

    with pytest.raises(UnicodeEncodeError):
        write_run_manifest(broken, output)

    assert output.read_bytes() == before
    assert list(tmp_path.glob(".*run_manifest*.tmp")) == []


def test_write_run_manifest_leaves_no_file_on_encoding_error_for_new_path(tmp_path):
    output = tmp_path / "run_manifest.json"
    broken = build_run_manifest(
        manifest_path=output,
        state=ExperimentState(hypothesis="broken manifest"),
        planner_model="model\udcff",
    )

    with pytest.raises(UnicodeEncodeError):
        write_run_manifest(broken, output)

    assert not output.exists()
    assert list(tmp_path.glob(".*run_manifest*.tmp")) == []


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX permission bits")
def test_write_run_manifest_follows_umask(tmp_path):
    output = tmp_path / "run_manifest.json"
    manifest = build_run_manifest(
        manifest_path=output,
        state=ExperimentState(hypothesis="permission test"),
        planner_model="test-model",
    )

    previous = os.umask(0o022)
    try:
        write_run_manifest(manifest, output)
    finally:
        os.umask(previous)

    assert (output.stat().st_mode & 0o777) == 0o644
