"""Offline unit tests for DatasetPlan schemas and runner (Milestone 1 of #423)."""

from __future__ import annotations

import importlib.metadata
import hashlib
import json
import os
import shutil
import stat
import sys
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
from pydantic import ValidationError

from dlens.agents._data_simulation import format_dataset_plan
from dlens.schemas import (
    DEFAULT_CLASS_NAME_MAP,
    ChunkStatus,
    DatasetClassSpec,
    DatasetManifest,
    DatasetPlan,
    DatasetPlanStatus,
    SimModelConfig,
    SubstructureType,
)
from dlens.schemas._model_design import ArchFamily, ArchitectureSpec, TrainingConfig
from dlens.tools._dataset_plan import (
    CHUNK_SEED_RULE,
    _collect_software_versions,
    chunk_seed,
    execute_dataset_plan,
    load_manifest,
    resume_dataset_plan,
)
from dlens.tools._dataset_integrity import DATASET_SHA256_RULE, canonical_dataset_sha256
from dlens.tools._inference import CentroidInferBackend
from dlens.tools._sim_backends import MockBackend, image_seed
from dlens.tools._sim_runner import validate_images
from dlens.tools._torch_backends import TorchInferBackend, TorchTrainBackend, _load_images
from dlens.tools._training import CentroidTrainBackend, build_dataset_ref, load_dataset


def _three_class_plan(*, count: int = 5, max_chunk_size: int = 100, **kw) -> DatasetPlan:
    return DatasetPlan(
        classes=[
            DatasetClassSpec(substructure_type=SubstructureType.NO_SUBSTRUCTURE, num_images=count),
            DatasetClassSpec(substructure_type=SubstructureType.CDM, num_images=count),
            DatasetClassSpec(substructure_type=SubstructureType.VORTEX, num_images=count),
        ],
        axion_mass=1e-23,
        z_source=1.5,
        max_chunk_size=max_chunk_size,
        **kw,
    )


def test_default_class_mapping_uses_published_axion_layout():
    plan = _three_class_plan(count=3)
    assert DEFAULT_CLASS_NAME_MAP[SubstructureType.VORTEX] == "axion"
    assert plan.resolved_class_names() == ["no_sub", "cdm", "axion"]
    assert plan.resolved_class_mapping() == {
        "no_sub": "no_sub",
        "cdm": "cdm",
        "axion": "vortex",
    }


def test_custom_class_name_and_mapping_overrides():
    plan = DatasetPlan(
        classes=[
            DatasetClassSpec(substructure_type=SubstructureType.NO_SUBSTRUCTURE, num_images=2),
            DatasetClassSpec(
                substructure_type=SubstructureType.VORTEX,
                num_images=2,
                class_name="vortex_custom",
            ),
            DatasetClassSpec(
                substructure_type=SubstructureType.VORTEX,
                num_images=2,
                class_name="vortex_heavy",
                axion_mass=5e-23,
            ),
        ],
        axion_mass=1e-23,
        class_name_map={
            SubstructureType.NO_SUBSTRUCTURE: "smooth",
            SubstructureType.CDM: "cdm",
            SubstructureType.VORTEX: "vortex",
        },
    )
    assert plan.resolved_class_names() == ["smooth", "vortex_custom", "vortex_heavy"]
    assert plan.resolved_class_mapping() == {
        "smooth": "no_sub",
        "vortex_custom": "vortex",
        "vortex_heavy": "vortex",
    }


def test_schema_validation_rejects_bad_physics_names_and_extra_fields():
    # Missing axion_mass for vortex
    with pytest.raises(ValidationError, match="axion_mass is required"):
        DatasetPlan(
            classes=[
                DatasetClassSpec(substructure_type=SubstructureType.VORTEX, num_images=2)
            ]
        )

    # Source redshift not behind lens
    with pytest.raises(ValidationError, match="greater than"):
        DatasetPlan(
            classes=[
                DatasetClassSpec(
                    substructure_type=SubstructureType.CDM,
                    num_images=2,
                    z_halo=2.0,
                )
            ]
        )

    # Unknown fields rejected
    with pytest.raises(ValidationError):
        DatasetPlan(
            classes=[DatasetClassSpec(substructure_type=SubstructureType.CDM, num_images=2)],
            unknown_field=123,  # type: ignore[call-arg]
        )

    # Empty / path-unsafe / duplicate class names rejected
    for bad_name in ("", "../escape", "bad/name", "bad*glob", "has space"):
        with pytest.raises(ValidationError):
            DatasetClassSpec(
                substructure_type=SubstructureType.CDM,
                num_images=2,
                class_name=bad_name,
            )

    with pytest.raises(ValidationError, match="unique"):
        DatasetPlan(
            classes=[
                DatasetClassSpec(
                    substructure_type=SubstructureType.NO_SUBSTRUCTURE,
                    num_images=2,
                    class_name="axion",
                ),
                DatasetClassSpec(
                    substructure_type=SubstructureType.VORTEX,
                    num_images=2,
                    class_name="AXION",
                ),
            ],
            axion_mass=1e-23,
        )

    with pytest.raises(ValidationError):
        DatasetPlan(
            classes=[DatasetClassSpec(substructure_type=SubstructureType.CDM, num_images=2)],
            max_chunk_size=101,
        )


def test_execute_dataset_plan_chunks_exceeding_100_and_writes_manifest(tmp_path: Path):
    plan = DatasetPlan(
        classes=[
            DatasetClassSpec(substructure_type=SubstructureType.NO_SUBSTRUCTURE, num_images=105),
            DatasetClassSpec(substructure_type=SubstructureType.VORTEX, num_images=5),
        ],
        model_config_name=SimModelConfig.MODEL_II,
        axion_mass=1e-23,
        z_source=1.5,
        seed=10,
    )
    manifest = execute_dataset_plan(
        plan,
        backend=MockBackend(),
        output_root=tmp_path,
        plan_id="plan_gt100",
    )

    out_dir = Path(manifest.output_dir)
    assert out_dir == tmp_path / "plan_gt100"
    assert manifest.status == DatasetPlanStatus.COMPLETED
    assert manifest.image_shape == (64, 64)
    assert manifest.class_names == ["no_sub", "axion"]
    assert manifest.class_mapping == {"no_sub": "no_sub", "axion": "vortex"}
    assert manifest.total_requested == 110
    assert manifest.total_generated == 110
    assert manifest.per_class_requested == {"no_sub": 105, "axion": 5}
    assert manifest.per_class_generated == {"no_sub": 105, "axion": 5}
    assert manifest.backend == "mock"
    assert manifest.seed == 10
    assert manifest.seed_rule == CHUNK_SEED_RULE
    assert "(w[0] << 32) | w[1]" in manifest.seed_rule
    assert "k = file index - start_index" in manifest.seed_rule
    assert manifest.software_versions["python"] is not None
    assert manifest.software_versions["numpy"] is not None

    # 105 -> [100, 5], plus 5 -> [5] = 3 chunks
    assert len(manifest.chunks) == 3
    assert [(c.class_name, c.start_index, c.requested_count, c.generated_count, c.status) for c in manifest.chunks] == [
        ("no_sub", 0, 100, 100, ChunkStatus.COMPLETED),
        ("no_sub", 100, 5, 5, ChunkStatus.COMPLETED),
        ("axion", 0, 5, 5, ChunkStatus.COMPLETED),
    ]
    assert [c.seed for c in manifest.chunks] == [chunk_seed(10, i) for i in range(3)]
    assert len({c.seed for c in manifest.chunks}) == 3

    # Unique 5-digit filenames in one directory, and chunk 1 differs from chunk 0.
    assert (out_dir / "no_sub_00000.npy").is_file()
    assert (out_dir / "no_sub_00104.npy").is_file()
    assert (out_dir / "axion_00000.npy").is_file()
    assert (out_dir / "axion_00004.npy").is_file()
    assert not any(p.suffix == ".tmp" for p in out_dir.iterdir())

    img_0 = np.load(out_dir / "no_sub_00000.npy", allow_pickle=False)
    img_100 = np.load(out_dir / "no_sub_00100.npy", allow_pickle=False)
    assert img_0.shape == (64, 64)
    assert not np.array_equal(img_0, img_100)

    loaded = load_manifest(out_dir)
    assert isinstance(loaded, DatasetManifest)
    assert loaded == manifest
    ref = loaded.to_dataset_ref()
    assert ref.root == str(out_dir)
    assert ref.class_names == ["no_sub", "axion"]
    assert ref.image_shape == (64, 64)
    assert ref.num_samples == 110


@pytest.mark.parametrize(
    "status",
    [DatasetPlanStatus.FAILED, DatasetPlanStatus.RUNNING],
    ids=["failed", "running"],
)
def test_to_dataset_ref_rejects_non_completed_manifest_status(
    tmp_path: Path, status: DatasetPlanStatus
):
    manifest = execute_dataset_plan(
        _three_class_plan(count=2, model_config_name=SimModelConfig.MODEL_II),
        backend=MockBackend(seed=0),
        output_root=tmp_path,
    )

    non_completed_manifest = manifest.model_copy(update={"status": status})

    with pytest.raises(ValueError, match=rf"current status: {status.value}"):
        non_completed_manifest.to_dataset_ref()


def test_hashless_manifest_ignores_extra_file_by_default_but_verifies_on_request(
    tmp_path: Path,
):
    manifest = execute_dataset_plan(
        _three_class_plan(count=2, model_config_name=SimModelConfig.MODEL_II),
        backend=MockBackend(seed=0),
        output_root=tmp_path,
    )
    (Path(manifest.output_dir) / "cdm_unlisted.npy").write_bytes(b"extra")

    assert manifest.to_dataset_ref().num_samples == manifest.total_generated
    with pytest.raises(ValueError, match="unexpected loader-visible files"):
        manifest.to_dataset_ref(verify=True)


def test_manifest_verification_rejects_a_listed_file_replaced_by_directory(
    tmp_path: Path,
):
    manifest = execute_dataset_plan(
        _three_class_plan(count=2, model_config_name=SimModelConfig.MODEL_II),
        backend=MockBackend(seed=0),
        output_root=tmp_path,
    )
    listed_path = Path(manifest.output_dir) / manifest.chunks[0].filenames[0]
    listed_path.unlink()
    listed_path.mkdir()

    with pytest.raises(ValueError, match="missing manifest-listed files"):
        manifest.to_dataset_ref(verify=True)


def test_manifest_verification_rejects_an_unlisted_matching_directory(
    tmp_path: Path,
):
    manifest = execute_dataset_plan(
        _three_class_plan(count=2, model_config_name=SimModelConfig.MODEL_II),
        backend=MockBackend(seed=0),
        output_root=tmp_path,
    )
    (Path(manifest.output_dir) / "cdm_unlisted.npy").mkdir()

    with pytest.raises(ValueError, match="unexpected loader-visible files"):
        manifest.to_dataset_ref(verify=True)


def test_manifest_verification_detects_a_missing_listed_file(tmp_path: Path):
    manifest = execute_dataset_plan(
        _three_class_plan(count=2, model_config_name=SimModelConfig.MODEL_II),
        backend=MockBackend(seed=0),
        output_root=tmp_path,
    )
    (Path(manifest.output_dir) / manifest.chunks[0].filenames[0]).unlink()

    with pytest.raises(ValueError, match="missing manifest-listed files"):
        manifest.to_dataset_ref(verify=True)


def test_manifest_verification_rejects_changed_class_order(tmp_path: Path):
    manifest = execute_dataset_plan(
        _three_class_plan(count=2, model_config_name=SimModelConfig.MODEL_II),
        backend=MockBackend(seed=0),
        output_root=tmp_path,
    )
    changed = manifest.model_copy(update={"class_names": list(reversed(manifest.class_names))})

    with pytest.raises(ValueError, match="class order"):
        changed.to_dataset_ref(verify=True)


def test_manifest_relative_directory_is_used_instead_of_output_dir(
    tmp_path: Path, monkeypatch
):
    monkeypatch.chdir(tmp_path)
    manifest = execute_dataset_plan(
        _three_class_plan(count=2, model_config_name=SimModelConfig.MODEL_II),
        backend=MockBackend(seed=0),
        output_root="relative-data",
        plan_id="run",
    )
    manifest_path = Path(manifest.output_dir) / "manifest.json"
    payload = json.loads(manifest_path.read_text())
    payload["output_dir"] = "/untrusted/directory"
    manifest_path.write_text(json.dumps(payload))

    ref = load_manifest(manifest_path).to_dataset_ref(verify=True)

    assert ref.root == str((tmp_path / "relative-data" / "run").resolve())


def test_to_dataset_ref_falls_back_to_output_dir_when_manifest_dir_is_unset(
    tmp_path: Path,
):
    generated = execute_dataset_plan(
        _three_class_plan(count=2, model_config_name=SimModelConfig.MODEL_II),
        backend=MockBackend(seed=0),
        output_root=tmp_path,
    )
    manifest = DatasetManifest.model_validate(generated.model_dump())
    assert manifest._manifest_dir is None

    ref = manifest.to_dataset_ref()

    assert ref.root == str(Path(generated.output_dir).resolve())


def test_hashless_manifest_preserves_relative_dataset_root_by_default(
    tmp_path: Path, monkeypatch
):
    monkeypatch.chdir(tmp_path)
    manifest = execute_dataset_plan(
        _three_class_plan(count=1, model_config_name=SimModelConfig.MODEL_II),
        backend=MockBackend(seed=0),
        output_root="relative-data",
        plan_id="run",
    )

    assert Path(manifest.to_dataset_ref().root) == Path("relative-data", "run")


def test_to_dataset_ref_explicit_manifest_dir_takes_precedence(tmp_path: Path):
    generated = execute_dataset_plan(
        _three_class_plan(count=2, model_config_name=SimModelConfig.MODEL_II),
        backend=MockBackend(seed=0),
        output_root=tmp_path / "generated",
    )
    explicit_dir = tmp_path / "explicit"
    shutil.copytree(generated.output_dir, explicit_dir)

    ref = generated.to_dataset_ref(verify=True, manifest_dir=explicit_dir)

    assert ref.root == str(explicit_dir.resolve())


def test_sha256_hashes_are_normalized_to_lowercase(tmp_path: Path):
    manifest = execute_dataset_plan(
        _three_class_plan(count=2, model_config_name=SimModelConfig.MODEL_II),
        backend=MockBackend(seed=0),
        output_root=tmp_path,
        hash_files=True,
    )

    raw = json.loads((Path(manifest.output_dir) / "manifest.json").read_text())

    raw["dataset_sha256"] = raw["dataset_sha256"].upper()
    for chunk in raw["chunks"]:
        chunk["file_sha256s"] = {
            filename: digest.upper()
            for filename, digest in chunk["file_sha256s"].items()
        }

    loaded = DatasetManifest.model_validate(raw)

    assert loaded.dataset_sha256 == manifest.dataset_sha256
    for chunk in loaded.chunks:
        assert all(
            digest == digest.lower()
            for digest in chunk.file_sha256s.values()
        )

    # Also confirms uppercase hashes pass actual dataset verification.
    loaded.to_dataset_ref()


@pytest.mark.parametrize(
    ("field", "invalid_digest"),
    [
        ("dataset_sha256", "a" * 63),
        ("dataset_sha256", "g" * 64),
        ("file_sha256s", "a" * 63),
        ("file_sha256s", "g" * 64),
    ],
)
def test_manifest_rejects_invalid_sha256_values(
    tmp_path: Path, field: str, invalid_digest: str
):
    manifest = execute_dataset_plan(
        _three_class_plan(count=2, model_config_name=SimModelConfig.MODEL_II),
        backend=MockBackend(seed=0),
        output_root=tmp_path,
        hash_files=True,
    )

    raw = json.loads((Path(manifest.output_dir) / "manifest.json").read_text())

    if field == "dataset_sha256":
        raw["dataset_sha256"] = invalid_digest
    else:
        filename = raw["chunks"][0]["filenames"][0]
        raw["chunks"][0]["file_sha256s"][filename] = invalid_digest

    with pytest.raises(ValidationError):
        DatasetManifest.model_validate(raw)

def test_hashless_manifest_remains_usable_and_omits_hash_metadata(tmp_path: Path):
    manifest = execute_dataset_plan(
        _three_class_plan(count=2, model_config_name=SimModelConfig.MODEL_II),
        backend=MockBackend(seed=0),
        output_root=tmp_path,
    )
    raw = json.loads((Path(manifest.output_dir) / "manifest.json").read_text())

    assert manifest.dataset_sha256 is None
    assert all(chunk.file_sha256s is None for chunk in manifest.chunks)
    assert "dataset_sha256" not in raw
    assert all("file_sha256s" not in chunk for chunk in raw["chunks"])
    assert "hash_files" not in raw
    assert manifest.hash_files is False
    legacy = DatasetManifest.model_validate(raw)
    assert legacy.hash_files is False
    assert "hash_files" not in json.loads(legacy.model_dump_json())
    assert manifest.to_dataset_ref().num_samples == manifest.total_generated


def test_canonical_dataset_digest_uses_sorted_exact_format(tmp_path: Path):
    (tmp_path / "b_1.npy").write_bytes(b"second file")
    (tmp_path / "a_1.npy").write_bytes(b"first file")
    (tmp_path / "unrelated.npy").write_bytes(b"not loader-visible")
    ordered = ["a_1.npy", "b_1.npy"]
    expected_lines = "".join(
        f"{hashlib.sha256((tmp_path / name).read_bytes()).hexdigest()}  {name}\n"
        for name in ordered
    )
    expected = hashlib.sha256(expected_lines.encode("utf-8")).hexdigest()

    assert canonical_dataset_sha256(tmp_path, ["a", "b"]) == expected


def test_opt_in_dataset_hashes_cover_serialized_npy_and_digest(
    tmp_path: Path,
):
    manifest = execute_dataset_plan(
        _three_class_plan(count=2, model_config_name=SimModelConfig.MODEL_II),
        backend=MockBackend(seed=0),
        output_root=tmp_path,
        hash_files=True,
    )

    expected_hashes = {
        filename: hashlib.sha256((Path(manifest.output_dir) / filename).read_bytes()).hexdigest()
        for chunk in manifest.chunks
        for filename in chunk.filenames
    }
    recorded_hashes = {
        filename: digest
        for chunk in manifest.chunks
        for filename, digest in (chunk.file_sha256s or {}).items()
    }
    expected_lines = "".join(
        f"{expected_hashes[name]}  {name}\n" for name in sorted(expected_hashes)
    )

    assert recorded_hashes == expected_hashes
    assert manifest.dataset_sha256 == hashlib.sha256(
        expected_lines.encode("utf-8")
    ).hexdigest()
    assert manifest.dataset_sha256_rule == DATASET_SHA256_RULE
    raw = json.loads((Path(manifest.output_dir) / "manifest.json").read_text())
    assert raw["hash_files"] is True
    assert raw["dataset_sha256"] == manifest.dataset_sha256
    assert raw["dataset_sha256_rule"] == DATASET_SHA256_RULE
    assert all(
        raw_chunk["file_sha256s"] == chunk.file_sha256s
        for raw_chunk, chunk in zip(raw["chunks"], manifest.chunks, strict=True)
    )
    assert manifest.to_dataset_ref().num_samples == manifest.total_generated


def test_resume_regenerates_chunk_when_hashed_files_are_swapped(tmp_path: Path):
    plan = _three_class_plan(
        count=5,
        model_config_name=SimModelConfig.MODEL_II,
        seed=42,
    )
    manifest = execute_dataset_plan(
        plan,
        backend=MockBackend(),
        output_root=tmp_path,
        plan_id="swapped",
        hash_files=True,
    )
    output_dir = Path(manifest.output_dir)
    first = output_dir / "no_sub_00000.npy"
    second = output_dir / "no_sub_00004.npy"
    original_first = first.read_bytes()
    original_second = second.read_bytes()

    first.write_bytes(original_second)
    second.write_bytes(original_first)

    from dlens.tools import _dataset_plan as dp_mod

    assert dp_mod._is_valid_chunk_file(first, manifest.image_shape)
    assert dp_mod._is_valid_chunk_file(second, manifest.image_shape)

    calls: list[tuple[str, int, int | None]] = []

    class RecordingMock:
        name = "mock"

        def generate(self, config, *, seed=None):
            calls.append((config.substructure_type.value, config.num_images, seed))
            return MockBackend().generate(config, seed=seed)

    resumed = resume_dataset_plan(output_dir, backend=RecordingMock())

    assert calls == [("no_sub", 5, chunk_seed(42, 0))]
    assert first.read_bytes() == original_first
    assert second.read_bytes() == original_second
    assert resumed.dataset_sha256 == manifest.dataset_sha256
    assert canonical_dataset_sha256(output_dir, resumed.class_names) == manifest.dataset_sha256


@pytest.mark.parametrize(
    "fail_on_call",
    [1, 4],
    ids=["interrupted-in-first-chunk", "interrupted-after-middle-chunk"],
)
def test_hashing_survives_interrupted_execution_and_resume(
    tmp_path: Path, fail_on_call: int
):
    plan = _three_class_plan(
        count=2,
        max_chunk_size=1,
        model_config_name=SimModelConfig.MODEL_II,
        seed=42,
    )
    expected = execute_dataset_plan(
        plan,
        backend=MockBackend(),
        output_root=tmp_path / "expected",
        hash_files=True,
    )
    calls = 0

    class InterruptAfterMiddleChunk:
        name = "mock"

        def generate(self, config, *, seed=None):
            nonlocal calls
            calls += 1
            if calls == fail_on_call:
                raise RuntimeError("simulated interruption")
            return MockBackend().generate(config, seed=seed)

    with pytest.raises(RuntimeError, match="simulated interruption"):
        execute_dataset_plan(
            plan,
            backend=InterruptAfterMiddleChunk(),
            output_root=tmp_path / "interrupted",
            plan_id="run",
            hash_files=True,
        )

    output_dir = tmp_path / "interrupted" / "run"
    interrupted = load_manifest(output_dir)
    persisted = json.loads((output_dir / "manifest.json").read_text())
    assert interrupted.hash_files is True
    assert interrupted.dataset_sha256 is None
    assert interrupted.chunks[fail_on_call - 1].file_sha256s is None
    assert "file_sha256s" not in persisted["chunks"][fail_on_call - 1]
    assert [chunk.status for chunk in interrupted.chunks[: fail_on_call - 1]] == [
        ChunkStatus.COMPLETED
    ] * (fail_on_call - 1)

    resumed = resume_dataset_plan(output_dir, backend=MockBackend())

    assert resumed.hash_files is True
    assert resumed.status == DatasetPlanStatus.COMPLETED
    assert resumed.dataset_sha256 == expected.dataset_sha256
    for chunk in resumed.chunks:
        assert chunk.file_sha256s == {
            filename: hashlib.sha256((output_dir / filename).read_bytes()).hexdigest()
            for filename in chunk.filenames
        }


def test_resume_clears_stale_hashes_when_regenerating_a_chunk(tmp_path: Path):
    plan = _three_class_plan(
        count=2,
        max_chunk_size=1,
        model_config_name=SimModelConfig.MODEL_II,
        seed=24,
    )
    manifest = execute_dataset_plan(
        plan,
        backend=MockBackend(),
        output_root=tmp_path,
        plan_id="hashed",
        hash_files=True,
    )
    output_dir = Path(manifest.output_dir)
    raw = json.loads((output_dir / "manifest.json").read_text())
    stale_filename = raw["chunks"][0]["filenames"][0]
    raw["chunks"][0]["file_sha256s"][stale_filename] = "0" * 64
    (output_dir / "manifest.json").write_text(json.dumps(raw))
    (output_dir / stale_filename).unlink()

    repaired = resume_dataset_plan(output_dir, backend=MockBackend())

    actual_hash = hashlib.sha256((output_dir / stale_filename).read_bytes()).hexdigest()
    assert repaired.hash_files is True
    assert repaired.chunks[0].file_sha256s == {stale_filename: actual_hash}
    assert repaired.chunks[0].file_sha256s[stale_filename] != "0" * 64


@pytest.mark.parametrize(
    ("field", "incorrect_value"),
    [
        ("dataset_sha256", "0" * 64),
        ("dataset_sha256_rule", "stale-digest-rule"),
    ],
)
def test_resume_repairs_inconsistent_dataset_digest(
    tmp_path: Path, field: str, incorrect_value: str
):
    manifest = execute_dataset_plan(
        _three_class_plan(count=2, model_config_name=SimModelConfig.MODEL_II),
        backend=MockBackend(seed=0),
        output_root=tmp_path,
        hash_files=True,
    )
    output_dir = Path(manifest.output_dir)
    expected_digest = manifest.dataset_sha256
    raw = json.loads((output_dir / "manifest.json").read_text())
    for chunk in raw["chunks"]:
        chunk["file_sha256s"] = {
            filename: digest.upper()
            for filename, digest in chunk["file_sha256s"].items()
        }
    raw[field] = incorrect_value
    (output_dir / "manifest.json").write_text(json.dumps(raw))

    class FailIfCalledBackend:
        name = "mock"

        def generate(self, config, **kwargs):
            raise AssertionError("intact chunks must not be regenerated")

    repaired = resume_dataset_plan(output_dir, backend=FailIfCalledBackend())

    assert repaired.status == DatasetPlanStatus.COMPLETED
    assert repaired.dataset_sha256 == expected_digest
    assert repaired.dataset_sha256_rule == DATASET_SHA256_RULE
    persisted = load_manifest(output_dir)
    assert persisted.dataset_sha256 == expected_digest
    assert persisted.dataset_sha256_rule == DATASET_SHA256_RULE


@pytest.mark.parametrize("hash_files", [False, True])
@pytest.mark.parametrize(
    "stale_counts",
    [
        pytest.param({"total_generated": 5}, id="total"),
        pytest.param({"per_class_generated": {"no_sub": 1, "cdm": 3, "axion": 2}}, id="classes"),
        pytest.param(
            {"total_generated": 5, "per_class_generated": {"no_sub": 1, "cdm": 2, "axion": 2}},
            id="both",
        ),
        pytest.param({}, id="healthy"),
    ],
)
def test_resume_completed_dataset_counts(tmp_path: Path, hash_files: bool, stale_counts: dict):
    from dlens.tools import _dataset_plan as dp_mod

    backend = MockBackend()
    manifest = execute_dataset_plan(
        _three_class_plan(count=2, model_config_name=SimModelConfig.MODEL_II),
        backend=backend,
        output_root=tmp_path,
        hash_files=hash_files,
    )
    path = Path(manifest.output_dir) / "manifest.json"
    if stale_counts:
        raw = json.loads(path.read_text())
        raw.update(stale_counts, updated_at="2000-01-01T00:00:00+00:00")
        path.write_text(json.dumps(raw))
    before = path.read_bytes()

    with (
        patch.object(backend, "generate", side_effect=AssertionError("unexpected regeneration")),
        patch.object(dp_mod, "_write_manifest", wraps=dp_mod._write_manifest) as write,
    ):
        resumed = resume_dataset_plan(path, backend=backend)
        reloaded = load_manifest(path)
        assert reloaded.to_dataset_ref(verify=True).num_samples == 6
        assert reloaded.total_generated == resumed.total_generated == 6
        assert reloaded.per_class_generated == resumed.per_class_generated
        assert reloaded.per_class_generated == manifest.per_class_generated
        if stale_counts:
            write.assert_called_once()
            assert reloaded.updated_at == resumed.updated_at != raw["updated_at"]
        else:
            write.assert_not_called()
            assert path.read_bytes() == before

        # Moving a healthy dataset changes output_dir alone and must not cause a write.
        moved = path.parent.rename(tmp_path / "moved")
        write.reset_mock()
        resume_dataset_plan(moved, backend=backend)
        write.assert_not_called()


@pytest.mark.parametrize("chunk_status", [ChunkStatus.PENDING, ChunkStatus.FAILED])
def test_resume_skips_file_validation_for_unfinished_chunks(
    tmp_path: Path, monkeypatch, chunk_status: ChunkStatus
):
    from dlens.tools import _dataset_plan as dp_mod

    plan = DatasetPlan(
        classes=[DatasetClassSpec(substructure_type=SubstructureType.CDM, num_images=1)],
        model_config_name=SimModelConfig.MODEL_II,
    )
    manifest = execute_dataset_plan(
        plan,
        backend=MockBackend(seed=0),
        output_root=tmp_path,
        plan_id="unfinished",
    )
    output_dir = Path(manifest.output_dir)
    raw = json.loads((output_dir / "manifest.json").read_text())
    raw["status"] = DatasetPlanStatus.FAILED.value
    raw["chunks"][0]["status"] = chunk_status.value
    raw["chunks"][0]["generated_count"] = 0
    raw["chunks"][0]["filenames"] = []
    (output_dir / "manifest.json").write_text(json.dumps(raw))

    validated_paths: list[Path] = []
    original_validator = dp_mod._is_valid_chunk_file

    def record_validation(path: Path, expected_shape: tuple[int, int] | None) -> bool:
        validated_paths.append(path)
        return original_validator(path, expected_shape)

    monkeypatch.setattr(dp_mod, "_is_valid_chunk_file", record_validation)

    resumed = resume_dataset_plan(output_dir, backend=MockBackend(seed=0))

    assert resumed.status == DatasetPlanStatus.COMPLETED
    assert validated_paths == []


def test_dataset_digest_verification_hashes_each_file_once(
    tmp_path: Path, monkeypatch
):
    from dlens.tools import _hashing
    from dlens.tools import _dataset_integrity

    hashed_files: list[str] = []
    verified_files: list[str] = []
    original_sha256_file = _hashing.sha256_file
    original_verify_sha256 = _hashing.verify_sha256

    def counted_sha256_file(path):
        hashed_files.append(Path(path).name)
        return original_sha256_file(path)

    def counted_verify_sha256(path, expected):
        verified_files.append(Path(path).name)
        return original_verify_sha256(path, expected)

    monkeypatch.setattr(_hashing, "sha256_file", counted_sha256_file)
    monkeypatch.setattr(_hashing, "verify_sha256", counted_verify_sha256)
    monkeypatch.setattr(_dataset_integrity, "sha256_file", counted_sha256_file)
    manifest = execute_dataset_plan(
        _three_class_plan(count=2, model_config_name=SimModelConfig.MODEL_II),
        backend=MockBackend(seed=0),
        output_root=tmp_path,
        hash_files=True,
    )
    hashed_files.clear()

    manifest.to_dataset_ref()

    expected_files = sorted(
        filename for chunk in manifest.chunks for filename in chunk.filenames
    )
    assert sorted(hashed_files) == expected_files
    assert len(hashed_files) == len(set(hashed_files))
    assert verified_files == []


def test_per_file_only_verification_uses_shared_verify_without_pre_hashing(
    tmp_path: Path, monkeypatch
):
    from dlens.tools import _hashing
    from dlens.tools import _dataset_integrity

    original_sha256_file = _hashing.sha256_file
    original_verify_sha256 = _hashing.verify_sha256
    manifest = execute_dataset_plan(
        _three_class_plan(count=2, model_config_name=SimModelConfig.MODEL_II),
        backend=MockBackend(seed=0),
        output_root=tmp_path,
    )
    expected_files = sorted(
        filename for chunk in manifest.chunks for filename in chunk.filenames
    )
    for chunk in manifest.chunks:
        chunk.file_sha256s = {
            filename: original_sha256_file(Path(manifest.output_dir) / filename)
            for filename in chunk.filenames
        }

    hashed_files: list[str] = []
    verified_files: list[str] = []

    def counted_sha256_file(path):
        hashed_files.append(Path(path).name)
        return original_sha256_file(path)

    def counted_verify_sha256(path, expected):
        verified_files.append(Path(path).name)
        return original_verify_sha256(path, expected)

    monkeypatch.setattr(_hashing, "sha256_file", counted_sha256_file)
    monkeypatch.setattr(_dataset_integrity, "verify_sha256", counted_verify_sha256)

    manifest.to_dataset_ref(verify=True)

    assert sorted(verified_files) == expected_files
    assert sorted(hashed_files) == expected_files
    assert len(hashed_files) == len(set(hashed_files))

    changed_file = Path(manifest.output_dir) / expected_files[0]
    changed_file.write_bytes(changed_file.read_bytes() + b"changed")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        manifest.to_dataset_ref(verify=True)


def test_hashless_manifest_verification_skips_hashing(tmp_path: Path, monkeypatch):
    from dlens.tools import _dataset_integrity

    manifest = execute_dataset_plan(
        _three_class_plan(count=2, model_config_name=SimModelConfig.MODEL_II),
        backend=MockBackend(seed=0),
        output_root=tmp_path,
    )

    def fail_if_called(*args, **kwargs):
        raise AssertionError("hash helper called without recorded hashes")

    monkeypatch.setattr(_dataset_integrity, "sha256_file", fail_if_called)
    monkeypatch.setattr(_dataset_integrity, "verify_sha256", fail_if_called)

    manifest.to_dataset_ref(verify=True)


def test_manifest_hash_mismatch_is_detected(tmp_path: Path):
    manifest = execute_dataset_plan(
        _three_class_plan(count=2, model_config_name=SimModelConfig.MODEL_II),
        backend=MockBackend(seed=0),
        output_root=tmp_path,
        hash_files=True,
    )
    changed_file = Path(manifest.output_dir) / manifest.chunks[0].filenames[0]
    changed_file.write_bytes(changed_file.read_bytes() + b"changed")

    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        manifest.to_dataset_ref()


def test_dataset_digest_mismatch_is_detected(tmp_path: Path):
    manifest = execute_dataset_plan(
        _three_class_plan(count=2, model_config_name=SimModelConfig.MODEL_II),
        backend=MockBackend(seed=0),
        output_root=tmp_path,
        hash_files=True,
    )
    manifest.dataset_sha256 = "0" * 64

    with pytest.raises(ValueError, match="Dataset SHA-256 mismatch"):
        manifest.to_dataset_ref()


def test_hashing_option_uses_the_shared_helper(tmp_path: Path):
    from dlens.tools._hashing import sha256_file

    manifest = execute_dataset_plan(
        _three_class_plan(count=2, model_config_name=SimModelConfig.MODEL_II),
        backend=MockBackend(seed=0),
        output_root=tmp_path,
        hash_files=True,
    )

    assert manifest.dataset_sha256 is not None
    assert all(
        digest == sha256_file(Path(manifest.output_dir) / filename)
        for chunk in manifest.chunks
        for filename, digest in chunk.file_sha256s.items()
    )
    manifest.to_dataset_ref()


def _install_stand_in_deeplensesim(site: Path, monkeypatch, version: str = "0.1") -> None:
    """Put the metadata pip writes for DeepLenseSim on ``sys.path``.

    Upstream's ``setup.py`` names the distribution ``DeepLenseSim`` and ships the
    ``deeplense`` package, so the name to import and the name to look up differ.
    """
    info = site / f"DeepLenseSim-{version}.dist-info"
    info.mkdir(parents=True)
    (info / "METADATA").write_text(
        f"Metadata-Version: 2.1\nName: DeepLenseSim\nVersion: {version}\n"
    )
    (info / "top_level.txt").write_text("deeplense\n")
    monkeypatch.syspath_prepend(str(site))


def test_software_versions_reads_the_installed_deeplensesim_version(tmp_path: Path, monkeypatch):
    _install_stand_in_deeplensesim(tmp_path / "site", monkeypatch, version="0.1")

    assert _collect_software_versions()["deeplense"] == "0.1"


def test_manifest_on_disk_records_the_deeplensesim_version(tmp_path: Path, monkeypatch):
    _install_stand_in_deeplensesim(tmp_path / "site", monkeypatch, version="0.1")

    manifest = execute_dataset_plan(
        _three_class_plan(count=1),
        backend=MockBackend(seed=0),
        output_root=tmp_path / "out",
    )

    on_disk = json.loads((Path(manifest.output_dir) / "manifest.json").read_text())
    assert on_disk["software_versions"]["deeplense"] == "0.1"


def test_software_versions_records_none_for_packages_that_are_not_installed(monkeypatch):
    real_version = importlib.metadata.version
    missing = {"DeepLenseSim", "lenstronomy"}

    def version(name: str) -> str:
        if name in missing:
            raise importlib.metadata.PackageNotFoundError(name)
        return real_version(name)

    monkeypatch.setattr(importlib.metadata, "version", version)

    versions = _collect_software_versions()
    assert versions["deeplense"] is None
    assert versions["lenstronomy"] is None
    assert versions["numpy"] == real_version("numpy")


_OLD_VERSIONS = {"python": "3.12.0", "numpy": "1.26.4"}
_NEW_VERSIONS = {"python": "3.12.0", "numpy": "2.4.6"}


def _patch_software_versions(monkeypatch, versions: dict) -> None:
    from dlens.tools import _dataset_plan as dp_mod

    monkeypatch.setattr(dp_mod, "_collect_software_versions", lambda: dict(versions))


def _interrupted_six_chunk_run(tmp_path: Path, monkeypatch) -> Path:
    """Run a six-chunk plan under ``_OLD_VERSIONS`` and stop it after two chunks."""
    _patch_software_versions(monkeypatch, _OLD_VERSIONS)
    calls = 0

    class InterruptAtThirdChunk:
        name = "mock"

        def generate(self, config, *, seed=None):
            nonlocal calls
            calls += 1
            if calls == 3:
                raise RuntimeError("simulated interruption")
            return MockBackend().generate(config, seed=seed)

    with pytest.raises(RuntimeError, match="simulated interruption"):
        execute_dataset_plan(
            _three_class_plan(count=2, max_chunk_size=1, seed=42),
            backend=InterruptAtThirdChunk(),
            output_root=tmp_path,
            plan_id="run",
        )
    return tmp_path / "run"


def test_resume_after_an_upgrade_records_the_new_versions_on_chunks_rendered_now(
    tmp_path: Path, monkeypatch
):
    output_dir = _interrupted_six_chunk_run(tmp_path, monkeypatch)
    _patch_software_versions(monkeypatch, _NEW_VERSIONS)

    resumed = resume_dataset_plan(output_dir, backend=MockBackend())

    assert resumed.status == DatasetPlanStatus.COMPLETED
    assert resumed.software_versions == _OLD_VERSIONS
    assert [chunk.software_versions for chunk in resumed.chunks] == (
        [None] * 2 + [_NEW_VERSIONS] * 4
    )
    on_disk = json.loads((output_dir / "manifest.json").read_text())
    assert on_disk["software_versions"] == _OLD_VERSIONS
    assert ["software_versions" in chunk for chunk in on_disk["chunks"]] == (
        [False] * 2 + [True] * 4
    )
    assert on_disk["chunks"][2]["software_versions"] == _NEW_VERSIONS


def test_runs_and_resumes_with_unchanged_versions_do_not_write_chunk_versions(
    tmp_path: Path, monkeypatch
):
    _patch_software_versions(monkeypatch, _OLD_VERSIONS)
    normal = execute_dataset_plan(
        _three_class_plan(count=2, max_chunk_size=1, seed=42),
        backend=MockBackend(),
        output_root=tmp_path / "normal",
    )
    output_dir = _interrupted_six_chunk_run(tmp_path / "resumed", monkeypatch)
    resumed = resume_dataset_plan(output_dir, backend=MockBackend())

    for manifest in (normal, resumed):
        assert manifest.status == DatasetPlanStatus.COMPLETED
        on_disk = json.loads((Path(manifest.output_dir) / "manifest.json").read_text())
        assert not any("software_versions" in chunk for chunk in on_disk["chunks"])


def test_chunk_rendered_again_after_damage_records_the_new_versions(
    tmp_path: Path, monkeypatch
):
    _patch_software_versions(monkeypatch, _OLD_VERSIONS)
    manifest = execute_dataset_plan(
        _three_class_plan(count=2, max_chunk_size=1, seed=42),
        backend=MockBackend(),
        output_root=tmp_path,
        plan_id="run",
    )
    output_dir = Path(manifest.output_dir)
    (output_dir / manifest.chunks[0].filenames[0]).write_bytes(b"damaged")
    _patch_software_versions(monkeypatch, _NEW_VERSIONS)

    repaired = resume_dataset_plan(output_dir, backend=MockBackend())

    assert repaired.status == DatasetPlanStatus.COMPLETED
    assert repaired.software_versions == _OLD_VERSIONS
    assert [chunk.software_versions for chunk in repaired.chunks] == (
        [_NEW_VERSIONS] + [None] * 5
    )


def test_seeded_plan_is_deterministic_regenerates_single_image_and_avoids_neighbor_overlap(
    tmp_path: Path,
):
    plan = _three_class_plan(count=7, max_chunk_size=3, model_config_name=SimModelConfig.MODEL_III)
    # Per-call seed controls output regardless of MockBackend constructor seed, including seed=0.
    m1 = execute_dataset_plan(plan, backend=MockBackend(seed=0), output_root=tmp_path / "r1", seed=42)
    m2 = execute_dataset_plan(plan, backend=MockBackend(seed=99), output_root=tmp_path / "r2", seed=42)

    for chunk in m1.chunks:
        for fname in chunk.filenames:
            a = np.load(Path(m1.output_dir) / fname, allow_pickle=False)
            b = np.load(Path(m2.output_dir) / fname, allow_pickle=False)
            assert np.array_equal(a, b)

    # Regenerate a single image from a later chunk using the manifest's chunk seed and offset.
    chunk_1 = m1.chunks[1]
    single_cfg = plan.to_sim_config(plan.classes[0], num_images=2)
    regenerated = MockBackend().generate(single_cfg, seed=chunk_1.seed)[1]
    saved = np.load(Path(m1.output_dir) / chunk_1.filenames[1], allow_pickle=False)
    assert np.array_equal(regenerated, saved)

    # Direct per-image seed matches image_seed(chunk.seed, local_idx).
    one_cfg = plan.to_sim_config(plan.classes[0], num_images=1)
    direct = MockBackend()._one(one_cfg, 64, np.random.default_rng(image_seed(chunk_1.seed, 1)))
    assert np.array_equal(direct, saved)

    # seed=0 is honored as a real seed (not treated as falsy/None), and adjacent seeds do not collide.
    m0 = execute_dataset_plan(plan, backend=MockBackend(), output_root=tmp_path / "s0", seed=0)
    m_adj = execute_dataset_plan(plan, backend=MockBackend(), output_root=tmp_path / "s1", seed=1)
    assert m0.seed == 0
    assert m0.seed_rule == CHUNK_SEED_RULE
    assert m0.chunks[1].seed != m_adj.chunks[0].seed


def test_numpy_seed_gives_the_same_dataset_as_the_int(tmp_path: Path):
    # DatasetPlan(seed=np.int64(42)) was accepted, but the same seed passed to
    # execute_dataset_plan() was rejected.
    plan = _three_class_plan(count=3, max_chunk_size=2)
    by_int = execute_dataset_plan(plan, backend=MockBackend(), output_root=tmp_path / "i", seed=42)
    by_np = execute_dataset_plan(
        plan, backend=MockBackend(), output_root=tmp_path / "n", seed=np.int64(42)
    )
    assert by_np.seed == 42 and type(by_np.seed) is int
    assert [c.seed for c in by_np.chunks] == [c.seed for c in by_int.chunks]
    assert chunk_seed(np.uint32(42), 1) == chunk_seed(42, 1)
    for a, b in zip(by_int.chunks, by_np.chunks):
        for fa, fb in zip(a.filenames, b.filenames):
            assert np.array_equal(np.load(Path(by_int.output_dir) / fa, allow_pickle=False),
                                  np.load(Path(by_np.output_dir) / fb, allow_pickle=False))


def test_seed_validation_and_unseeded_call_semantics(tmp_path: Path):
    seen_kwargs: list[dict] = []

    class RecordingBackend:
        name = "recording"

        def generate(self, config, **kwargs):
            seen_kwargs.append(kwargs)
            return [np.zeros((8, 8)) for _ in range(config.num_images)]

    plan = _three_class_plan(count=3, max_chunk_size=2)
    unseeded = execute_dataset_plan(plan, backend=RecordingBackend(), output_root=tmp_path / "u")
    assert unseeded.seed is None
    assert unseeded.seed_rule is None
    assert all(chunk.seed is None for chunk in unseeded.chunks)
    assert all(kw == {} for kw in seen_kwargs)

    for bad_seed in (-1, True, False):
        with pytest.raises(ValidationError):
            _three_class_plan(count=2, seed=bad_seed)
        with pytest.raises(ValueError, match="seed"):
            execute_dataset_plan(plan, backend=MockBackend(), output_root=tmp_path, seed=bad_seed)

    seeded_plan = _three_class_plan(count=2, seed=5)
    with pytest.raises(ValueError, match="Conflicting seeds"):
        execute_dataset_plan(seeded_plan, backend=MockBackend(), output_root=tmp_path, seed=6)


def test_unseeded_mock_backend_chunks_of_same_class_differ(tmp_path: Path):
    plan = _three_class_plan(count=4, max_chunk_size=2, model_config_name=SimModelConfig.MODEL_II)
    manifest = execute_dataset_plan(plan, backend=MockBackend(), output_root=tmp_path)

    assert manifest.seed is None
    assert manifest.seed_rule is None
    assert all(chunk.seed is None for chunk in manifest.chunks)

    out_dir = Path(manifest.output_dir)
    for cls_name in manifest.class_names:
        chunk0_img0 = np.load(out_dir / f"{cls_name}_00000.npy", allow_pickle=False)
        chunk1_img0 = np.load(out_dir / f"{cls_name}_00002.npy", allow_pickle=False)
        assert not np.array_equal(chunk0_img0, chunk1_img0)


def test_execute_dataset_plan_uses_custom_backend_and_respects_max_chunk_size(tmp_path: Path):
    seen_calls: list[tuple[str, int]] = []

    class CountingBackend:
        name = "counting"

        def generate(self, config):
            seen_calls.append((config.substructure_type.value, config.num_images))
            return [np.full((16, 16), len(seen_calls), dtype=np.float32) for _ in range(config.num_images)]

    plan = _three_class_plan(count=10, max_chunk_size=4)
    manifest = execute_dataset_plan(plan, backend=CountingBackend(), output_root=tmp_path)

    assert seen_calls == [
        ("no_sub", 4),
        ("no_sub", 4),
        ("no_sub", 2),
        ("cdm", 4),
        ("cdm", 4),
        ("cdm", 2),
        ("vortex", 4),
        ("vortex", 4),
        ("vortex", 2),
    ]
    assert manifest.image_shape == (16, 16)
    assert manifest.total_generated == 30


@pytest.mark.parametrize(
    ("bad_images", "match"),
    [
        ([np.ones((64, 64)), np.full((64, 64), np.nan)], "non-finite"),
        ([np.ones((64, 64)), np.full((64, 64), np.inf)], "non-finite"),
        ([np.ones((64, 64)), np.ones((150, 150))], "expected \\(64, 64\\)"),
        ([np.ones((64, 64, 3)), np.ones((64, 64, 3))], "3 dimensions"),
        ([np.ones((64, 64))], "expected 2"),
        ([np.full((64, 64), True), np.full((64, 64), False)], "unsupported dtype bool"),
    ],
)
def test_dataset_plan_and_runner_share_image_validation(tmp_path: Path, bad_images, match):
    class BadBackend:
        name = "bad"

        def generate(self, config):
            return bad_images

    plan = DatasetPlan(
        classes=[DatasetClassSpec(substructure_type=SubstructureType.CDM, num_images=2)],
        model_config_name=SimModelConfig.MODEL_II,
    )
    with pytest.raises(ValueError, match=match):
        execute_dataset_plan(plan, backend=BadBackend(), output_root=tmp_path, plan_id="bad_run")

    plan_dir = tmp_path / "bad_run"
    manifest = load_manifest(plan_dir)
    assert manifest.status == DatasetPlanStatus.FAILED
    assert manifest.chunks[0].status == ChunkStatus.FAILED
    assert manifest.total_generated == 0
    assert list(plan_dir.glob("*.npy")) == []
    assert list(plan_dir.glob("*.tmp")) == []


def test_validate_images_rejects_empty():
    with pytest.raises(RuntimeError, match="no images"):
        validate_images([])


def test_existing_or_invalid_plan_id_is_rejected(tmp_path: Path):
    plan = DatasetPlan(
        classes=[DatasetClassSpec(substructure_type=SubstructureType.CDM, num_images=2)],
    )
    execute_dataset_plan(plan, backend=MockBackend(seed=0), output_root=tmp_path, plan_id="same_id")
    with pytest.raises(FileExistsError):
        execute_dataset_plan(plan, backend=MockBackend(seed=0), output_root=tmp_path, plan_id="same_id")
    with pytest.raises(ValueError, match="plan_id"):
        execute_dataset_plan(plan, backend=MockBackend(seed=0), output_root=tmp_path, plan_id="../bad")


@pytest.mark.parametrize(
    ("model_cfg", "expected_shape"),
    [
        (SimModelConfig.MODEL_I, (150, 150)),
        (SimModelConfig.MODEL_II, (64, 64)),
        (SimModelConfig.MODEL_III, (64, 64)),
    ],
)
def test_dataset_ref_and_both_classification_loaders_read_plan_output(
    tmp_path: Path, model_cfg: SimModelConfig, expected_shape: tuple[int, int]
):
    plan = _three_class_plan(count=7, max_chunk_size=4, model_config_name=model_cfg, seed=123)
    manifest = execute_dataset_plan(plan, backend=MockBackend(), output_root=tmp_path)

    ref_from_manifest = manifest.to_dataset_ref()
    ref_from_discovery = build_dataset_ref(manifest.output_dir, manifest.class_names)
    assert ref_from_manifest == ref_from_discovery
    assert ref_from_manifest.class_names == ["no_sub", "cdm", "axion"]
    assert ref_from_manifest.image_shape == expected_shape
    assert ref_from_manifest.num_samples == 21

    # Classification loader 1: dlens.tools._training.load_dataset -> (N, H * W) float64
    x_flat, y_flat = load_dataset(ref_from_manifest)
    h, w = expected_shape
    assert x_flat.shape == (21, h * w)
    assert x_flat.dtype == np.float64
    assert np.isfinite(x_flat).all()
    assert y_flat.tolist() == [0] * 7 + [1] * 7 + [2] * 7

    # Classification loader 2: dlens.tools._torch_backends._load_images -> (N, 1, H, W) float32
    x_img, y_img = _load_images(ref_from_manifest)
    assert x_img.shape == (21, 1, h, w)
    assert x_img.dtype == np.float32
    assert np.isfinite(x_img).all()
    assert y_img.dtype == np.int64
    assert y_img.tolist() == [0] * 7 + [1] * 7 + [2] * 7

    # Exact sample parity across chunks with files on disk (manifest.json ignored).
    out_dir = Path(manifest.output_dir)
    for idx, fname in ((0, "no_sub_00000.npy"), (4, "no_sub_00004.npy"), (18, "axion_00004.npy")):
        sample = np.load(out_dir / fname, allow_pickle=False)
        assert np.array_equal(x_flat[idx], sample.astype(np.float64).ravel())
        assert np.array_equal(x_img[idx, 0], sample.astype(np.float32))


def test_loaders_read_custom_class_name_override_and_train_backends_roundtrip(tmp_path: Path):
    plan = DatasetPlan(
        classes=[
            DatasetClassSpec(substructure_type=SubstructureType.NO_SUBSTRUCTURE, num_images=6),
            DatasetClassSpec(substructure_type=SubstructureType.CDM, num_images=6),
            DatasetClassSpec(
                substructure_type=SubstructureType.VORTEX,
                num_images=6,
                class_name="vortex",
            ),
        ],
        model_config_name=SimModelConfig.MODEL_II,
        axion_mass=1e-23,
        z_source=1.5,
        max_chunk_size=4,
        seed=9,
    )
    manifest = execute_dataset_plan(plan, backend=MockBackend(), output_root=tmp_path / "data")
    ref = manifest.to_dataset_ref()
    assert ref == build_dataset_ref(manifest.output_dir, ["no_sub", "cdm", "vortex"])
    assert manifest.class_mapping == {"no_sub": "no_sub", "cdm": "cdm", "vortex": "vortex"}

    arch = ArchitectureSpec(
        name="tiny_resnet",
        family=ArchFamily.RESNET,
        input_shape=(64, 64),
        channels=1,
        num_classes=3,
        depths=[1, 1],
        widths=[8, 16],
    )
    cfg = TrainingConfig(loss="cross_entropy", epochs=1, batch_size=6, learning_rate=1e-3)

    centroid_train = CentroidTrainBackend(
        output_root=str(tmp_path / "centroid_m")
    ).train(ref, arch, cfg)
    centroid_infer = CentroidInferBackend().infer(centroid_train.weights_path, ref)
    assert centroid_train.num_classes == 3
    assert centroid_infer.num_samples == 18 and centroid_infer.num_classes == 3

    torch_train = TorchTrainBackend(
        output_root=str(tmp_path / "torch_m"), device="cpu", seed=0
    ).train(ref, arch, cfg)
    torch_infer = TorchInferBackend(device="cpu").infer(torch_train.weights_path, ref)
    assert torch_train.num_classes == 3
    assert torch_infer.num_samples == 18 and torch_infer.num_classes == 3


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX permission bits")
@pytest.mark.parametrize(
    ("umask", "expected"), [(0o022, 0o644), (0o002, 0o664), (0o077, 0o600)]
)
def test_dataset_plan_files_follow_the_umask(tmp_path: Path, umask: int, expected: int):
    class FailsOnCdm:
        name = "mock"

        def generate(self, config, *, seed=None):
            if config.substructure_type == SubstructureType.CDM:
                raise OSError("simulated failure")
            return MockBackend().generate(config, seed=seed)

    def modes() -> dict[str, int]:
        return {p.name: stat.S_IMODE(p.stat().st_mode) for p in (tmp_path / "run").iterdir()}

    plan = DatasetPlan(
        classes=[
            DatasetClassSpec(substructure_type=SubstructureType.NO_SUBSTRUCTURE, num_images=1),
            DatasetClassSpec(substructure_type=SubstructureType.CDM, num_images=1),
        ],
        model_config_name=SimModelConfig.MODEL_II,
        seed=1,
    )
    previous = os.umask(umask)
    try:
        with pytest.raises(OSError, match="simulated failure"):
            execute_dataset_plan(plan, backend=FailsOnCdm(), output_root=tmp_path, plan_id="run")
        assert modes() == {"manifest.json": expected, "no_sub_00000.npy": expected}

        resume_dataset_plan(tmp_path / "run", backend=MockBackend())
        assert modes() == {
            "manifest.json": expected,
            "no_sub_00000.npy": expected,
            "cdm_00000.npy": expected,
        }
    finally:
        os.umask(previous)


def test_atomic_writes_keep_an_existing_file_with_the_temp_name(tmp_path: Path, monkeypatch):
    from dlens.tools import _dataset_plan as dp_mod

    taken = tmp_path / ".taken.tmp"
    taken.write_text("not ours")
    monkeypatch.setattr(dp_mod, "_temp_path", lambda path: taken)

    with pytest.raises(FileExistsError):
        dp_mod._save_npy_atomic(tmp_path / "a.npy", np.zeros(1))
    with pytest.raises(FileExistsError):
        dp_mod._write_text_atomic(tmp_path / "manifest.json", "{}")
    assert taken.read_text() == "not ours"
    assert list(tmp_path.iterdir()) == [taken]


def test_resume_seeded_plan_handles_partial_chunk_writes_and_matches_full_run(
    tmp_path: Path, monkeypatch
):
    from dlens.tools import _dataset_plan as dp_mod

    plan = _three_class_plan(
        count=5, max_chunk_size=3, model_config_name=SimModelConfig.MODEL_II, seed=77
    )
    expected = execute_dataset_plan(
        plan, backend=MockBackend(), output_root=tmp_path / "expected", plan_id="full"
    )

    real_save = dp_mod._save_npy_atomic

    def fail_mid_chunk_3(path: Path, array: np.ndarray) -> None:
        # Chunks 0..2 finish (no_sub: 3+2, cdm chunk 2: 3); inside chunk 3 (cdm_00003,
        # cdm_00004), write cdm_00003 cleanly and abort before cdm_00004 finishes.
        if path.name == "cdm_00004.npy":
            raise OSError("simulated mid-chunk disk failure")
        real_save(path, array)

    monkeypatch.setattr(dp_mod, "_save_npy_atomic", fail_mid_chunk_3)
    with pytest.raises(OSError, match="simulated mid-chunk disk failure"):
        execute_dataset_plan(
            plan, backend=MockBackend(), output_root=tmp_path / "work", plan_id="partial"
        )
    monkeypatch.undo()

    partial_dir = tmp_path / "work" / "partial"
    # Simulate a leftover .tmp file next to the orphaned partial chunk file cdm_00003.npy.
    stale_tmp = partial_dir / ".cdm_00004.deadbeef.tmp"
    stale_tmp.write_bytes(b"half-written")
    assert (partial_dir / "cdm_00003.npy").is_file()
    assert not (partial_dir / "cdm_00004.npy").exists()

    failed = load_manifest(partial_dir)
    assert failed.status == DatasetPlanStatus.FAILED
    assert failed.total_generated == 8
    assert failed.chunks[3].status == ChunkStatus.FAILED
    with pytest.raises(ValueError, match="not completed"):
        failed.to_dataset_ref()

    resumed_calls: list[tuple[str, int, int | None]] = []

    class CountingMock:
        name = "mock"

        def __init__(self) -> None:
            self._inner = MockBackend()

        def generate(self, config, *, seed=None):
            resumed_calls.append((config.substructure_type.value, config.num_images, seed))
            return self._inner.generate(config, seed=seed)

    resumed = resume_dataset_plan(partial_dir, backend=CountingMock())
    assert resumed.status == DatasetPlanStatus.COMPLETED
    assert resumed.total_generated == 15
    assert resumed.per_class_generated == {"no_sub": 5, "cdm": 5, "axion": 5}
    assert all(c.status == ChunkStatus.COMPLETED for c in resumed.chunks)
    assert not stale_tmp.exists()
    assert not list(partial_dir.glob("*.tmp"))

    # Only chunks 3..5 ran on resume (chunks 0..2 were already intact and skipped).
    assert resumed_calls == [
        ("cdm", 2, chunk_seed(77, 3)),
        ("vortex", 3, chunk_seed(77, 4)),
        ("vortex", 2, chunk_seed(77, 5)),
    ]

    # Resumed dataset matches the uninterrupted run pixel-for-pixel and passes both loaders.
    for cls_name in expected.class_names:
        for i in range(5):
            fname = f"{cls_name}_{i:05d}.npy"
            assert np.array_equal(
                np.load(Path(expected.output_dir) / fname, allow_pickle=False),
                np.load(partial_dir / fname, allow_pickle=False),
            )
    ref = resumed.to_dataset_ref()
    assert load_dataset(ref)[0].shape == (15, 64 * 64)
    assert _load_images(ref)[0].shape == (15, 1, 64, 64)


def test_resume_unseeded_mock_backend_preserves_distinct_chunks(tmp_path: Path):
    plan = _three_class_plan(count=4, max_chunk_size=2, model_config_name=SimModelConfig.MODEL_II)
    calls = {"n": 0}

    class FlakyMock:
        name = "mock"

        def generate(self, config):
            calls["n"] += 1
            if calls["n"] == 4:  # fail on chunk 3 (cdm chunk 1)
                raise RuntimeError("transient interruption")
            return MockBackend(seed=calls["n"] - 1).generate(config)

    with pytest.raises(RuntimeError, match="transient interruption"):
        execute_dataset_plan(
            plan, backend=FlakyMock(), output_root=tmp_path, plan_id="unseeded_partial"
        )

    out_dir = tmp_path / "unseeded_partial"
    # Resume with backend=None so resume resolves MockBackend from manifest.backend ("mock").
    resumed = resume_dataset_plan(out_dir)
    assert resumed.status == DatasetPlanStatus.COMPLETED
    assert resumed.seed is None
    assert resumed.total_generated == 12
    for cls_name in resumed.class_names:
        a = np.load(out_dir / f"{cls_name}_00000.npy", allow_pickle=False)
        b = np.load(out_dir / f"{cls_name}_00002.npy", allow_pickle=False)
        assert not np.array_equal(a, b)


def test_resume_is_idempotent_and_repairs_missing_chunk_file(tmp_path: Path):
    plan = _three_class_plan(
        count=4, max_chunk_size=2, model_config_name=SimModelConfig.MODEL_II, seed=55
    )
    manifest = execute_dataset_plan(
        plan, backend=MockBackend(), output_root=tmp_path, plan_id="repair"
    )
    out_dir = Path(manifest.output_dir)

    class FailIfCalledBackend:
        name = "mock"

        def generate(self, config, **kwargs):
            raise AssertionError("already-completed chunks must not be regenerated")

    # Idempotent fast-path: completed directory makes zero backend calls.
    same = resume_dataset_plan(out_dir, backend=FailIfCalledBackend())
    assert same.status == DatasetPlanStatus.COMPLETED

    # Delete one file from chunk 0 -> only chunk 0 regenerates cleanly.
    target_file = out_dir / "no_sub_00001.npy"
    expected_bytes = target_file.read_bytes()
    target_file.unlink()

    calls: list[tuple[str, int, int | None]] = []

    class RecordingMock:
        name = "mock"

        def generate(self, config, *, seed=None):
            calls.append((config.substructure_type.value, config.num_images, seed))
            return MockBackend().generate(config, seed=seed)

    repaired = resume_dataset_plan(out_dir / "manifest.json", backend=RecordingMock())
    assert repaired.status == DatasetPlanStatus.COMPLETED
    assert repaired.total_generated == 12
    assert calls == [("no_sub", 2, chunk_seed(55, 0))]
    assert target_file.read_bytes() == expected_bytes


def test_resume_rejects_backend_mismatch_shape_drift_and_missing_manifest(tmp_path: Path):
    with pytest.raises(FileNotFoundError):
        resume_dataset_plan(tmp_path / "does_not_exist")

    plan = DatasetPlan(
        classes=[DatasetClassSpec(substructure_type=SubstructureType.CDM, num_images=4)],
        model_config_name=SimModelConfig.MODEL_II,
        max_chunk_size=2,
        seed=5,
    )
    calls = {"n": 0}

    class FailsChunk1:
        name = "mock"

        def generate(self, config, *, seed=None):
            calls["n"] += 1
            if calls["n"] == 2:
                raise RuntimeError("chunk 1 failed")
            return MockBackend().generate(config, seed=seed)

    with pytest.raises(RuntimeError, match="chunk 1 failed"):
        execute_dataset_plan(
            plan, backend=FailsChunk1(), output_root=tmp_path, plan_id="mismatch"
        )

    class OtherBackend:
        name = "deeplense"

        def generate(self, config, **kwargs):
            return []

    out_dir = tmp_path / "mismatch"
    with pytest.raises(ValueError, match="Cannot resume dataset plan"):
        resume_dataset_plan(out_dir, backend=OtherBackend())

    class WrongShapeMock:
        name = "mock"

        def generate(self, config, *, seed=None):
            return [np.ones((150, 150)) for _ in range(config.num_images)]

    with pytest.raises(ValueError, match="expected \\(64, 64\\)"):
        resume_dataset_plan(out_dir, backend=WrongShapeMock())


def test_resume_validates_whole_manifest_before_deleting_any_files(tmp_path: Path):
    plan = _three_class_plan(
        count=4, max_chunk_size=2, model_config_name=SimModelConfig.MODEL_II, seed=33
    )
    manifest = execute_dataset_plan(
        plan, backend=MockBackend(), output_root=tmp_path, plan_id="atomic_check"
    )
    out_dir = Path(manifest.output_dir)
    manifest_path = out_dir / "manifest.json"
    original_files = sorted(p.name for p in out_dir.iterdir())

    # Reproduce: chunk 0 marked failed while later chunk 4 has a bad start_index.
    bad_layout = json.loads(manifest_path.read_text(encoding="utf-8"))
    bad_layout["chunks"][0]["status"] = "failed"
    bad_layout["chunks"][4]["start_index"] = 99
    manifest_path.write_text(json.dumps(bad_layout, indent=2), encoding="utf-8")
    snapshot_bytes = manifest_path.read_bytes()

    with pytest.raises(ValueError, match="does not match expected plan layout"):
        resume_dataset_plan(out_dir)

    assert sorted(p.name for p in out_dir.iterdir()) == original_files
    assert manifest_path.read_bytes() == snapshot_bytes

    # Chunk-count mismatch also leaves every file untouched.
    bad_count = json.loads(snapshot_bytes.decode("utf-8"))
    bad_count["chunks"].pop()
    manifest_path.write_text(json.dumps(bad_count, indent=2), encoding="utf-8")
    count_snapshot = manifest_path.read_bytes()

    with pytest.raises(ValueError, match="Manifest chunk count"):
        resume_dataset_plan(out_dir)

    assert sorted(p.name for p in out_dir.iterdir()) == original_files
    assert manifest_path.read_bytes() == count_snapshot


def test_resume_repairs_corrupted_truncated_and_wrong_shape_chunk_files(tmp_path: Path):
    plan = _three_class_plan(
        count=4, max_chunk_size=2, model_config_name=SimModelConfig.MODEL_II, seed=88
    )
    manifest = execute_dataset_plan(
        plan, backend=MockBackend(), output_root=tmp_path, plan_id="corrupt_repair"
    )
    out_dir = Path(manifest.output_dir)

    orig_no_sub = (out_dir / "no_sub_00001.npy").read_bytes()
    orig_cdm = (out_dir / "cdm_00000.npy").read_bytes()
    orig_axion = (out_dir / "axion_00003.npy").read_bytes()

    # 1. Junk bytes in chunk 0, 2. wrong-shape array in chunk 2, 3. truncated bytes in chunk 5.
    (out_dir / "no_sub_00001.npy").write_bytes(b"not an npy file")
    np.save(out_dir / "cdm_00000.npy", np.ones((10, 10), dtype=np.float32), allow_pickle=False)
    (out_dir / "axion_00003.npy").write_bytes(orig_axion[:160])

    calls: list[tuple[str, int, int | None]] = []

    class RecordingMock:
        name = "mock"

        def generate(self, config, *, seed=None):
            calls.append((config.substructure_type.value, config.num_images, seed))
            return MockBackend().generate(config, seed=seed)

    repaired = resume_dataset_plan(out_dir, backend=RecordingMock())
    assert repaired.status == DatasetPlanStatus.COMPLETED
    assert repaired.total_generated == 12
    assert calls == [
        ("no_sub", 2, chunk_seed(88, 0)),
        ("cdm", 2, chunk_seed(88, 2)),
        ("vortex", 2, chunk_seed(88, 5)),
    ]
    assert (out_dir / "no_sub_00001.npy").read_bytes() == orig_no_sub
    assert (out_dir / "cdm_00000.npy").read_bytes() == orig_cdm
    assert (out_dir / "axion_00003.npy").read_bytes() == orig_axion


def test_resume_regenerates_non_real_numeric_chunk_files(tmp_path: Path):
    plan = _three_class_plan(
        count=4, max_chunk_size=2, model_config_name=SimModelConfig.MODEL_II, seed=91
    )
    manifest = execute_dataset_plan(
        plan, backend=MockBackend(), output_root=tmp_path, plan_id="non_real_dtype_repair"
    )
    out_dir = Path(manifest.output_dir)
    shape = manifest.image_shape
    assert shape is not None

    orig_no_sub = (out_dir / "no_sub_00001.npy").read_bytes()
    orig_cdm = (out_dir / "cdm_00000.npy").read_bytes()
    orig_axion = (out_dir / "axion_00003.npy").read_bytes()

    # Chunk 0: complex64, chunk 2: complex128, chunk 5: timedelta64.
    np.save(out_dir / "no_sub_00001.npy", np.zeros(shape, dtype=np.complex64), allow_pickle=False)
    np.save(out_dir / "cdm_00000.npy", np.zeros(shape, dtype=np.complex128), allow_pickle=False)
    np.save(
        out_dir / "axion_00003.npy",
        np.zeros(shape, dtype="timedelta64[s]"),
        allow_pickle=False,
    )

    calls: list[tuple[str, int, int | None]] = []

    class RecordingMock:
        name = "mock"

        def generate(self, config, *, seed=None):
            calls.append((config.substructure_type.value, config.num_images, seed))
            return MockBackend().generate(config, seed=seed)

    repaired = resume_dataset_plan(out_dir, backend=RecordingMock())
    assert repaired.status == DatasetPlanStatus.COMPLETED
    assert repaired.total_generated == 12
    assert calls == [
        ("no_sub", 2, chunk_seed(91, 0)),
        ("cdm", 2, chunk_seed(91, 2)),
        ("vortex", 2, chunk_seed(91, 5)),
    ]
    assert (out_dir / "no_sub_00001.npy").read_bytes() == orig_no_sub
    assert (out_dir / "cdm_00000.npy").read_bytes() == orig_cdm
    assert (out_dir / "axion_00003.npy").read_bytes() == orig_axion


def test_resume_rejects_missing_image_shape_with_completed_chunk(tmp_path: Path):
    plan = _three_class_plan(
        count=4, max_chunk_size=2, model_config_name=SimModelConfig.MODEL_II, seed=44
    )
    manifest = execute_dataset_plan(
        plan, backend=MockBackend(), output_root=tmp_path, plan_id="missing_shape"
    )
    out_dir = Path(manifest.output_dir)
    manifest_path = out_dir / "manifest.json"
    cdm_path = out_dir / "cdm_00000.npy"
    shape = manifest.image_shape
    assert shape is not None

    np.save(
        cdm_path,
        np.zeros((shape[0] + 3, shape[1] + 3), dtype=np.float32),
        allow_pickle=False,
    )
    original_files = sorted(p.name for p in out_dir.iterdir())
    cdm_snapshot = cdm_path.read_bytes()

    for status, mark_first_failed in (("running", True), ("completed", False)):
        edited = json.loads(manifest_path.read_text(encoding="utf-8"))
        edited["image_shape"] = None
        edited["status"] = status
        if mark_first_failed:
            edited["chunks"][0]["status"] = "failed"
        manifest_path.write_text(json.dumps(edited, indent=2), encoding="utf-8")
        snapshot_bytes = manifest_path.read_bytes()

        with pytest.raises(ValueError, match="image_shape is missing"):
            resume_dataset_plan(out_dir, backend=MockBackend())

        assert sorted(p.name for p in out_dir.iterdir()) == original_files
        assert manifest_path.read_bytes() == snapshot_bytes
        assert cdm_path.read_bytes() == cdm_snapshot


def test_resume_allows_missing_image_shape_after_failed_first_chunk(tmp_path: Path):
    plan = _three_class_plan(
        count=4, max_chunk_size=2, model_config_name=SimModelConfig.MODEL_II, seed=92
    )
    expected = execute_dataset_plan(
        plan, backend=MockBackend(), output_root=tmp_path / "full", plan_id="expected_run"
    )
    expected_dir = Path(expected.output_dir)

    class FailFirstMock:
        name = "mock"

        def generate(self, config, *, seed=None):
            raise RuntimeError("boom on chunk 0")

    interrupted_root = tmp_path / "interrupted"
    with pytest.raises(RuntimeError, match="boom on chunk 0"):
        execute_dataset_plan(
            plan, backend=FailFirstMock(), output_root=interrupted_root, plan_id="failed_first"
        )

    out_dir = next(interrupted_root.glob("*/manifest.json")).parent
    raw = json.loads((out_dir / "manifest.json").read_text(encoding="utf-8"))
    assert raw["image_shape"] is None
    assert raw["status"] == "failed"
    assert all(chunk["status"] != "completed" for chunk in raw["chunks"])

    resumed = resume_dataset_plan(out_dir, backend=MockBackend())
    assert resumed.status == DatasetPlanStatus.COMPLETED
    assert resumed.image_shape == expected.image_shape
    assert resumed.total_generated == expected.total_generated
    for name in sorted(p.name for p in expected_dir.glob("*.npy")):
        assert (out_dir / name).read_bytes() == (expected_dir / name).read_bytes()


@pytest.mark.parametrize(
    ("images", "expected"),
    [
        (596, "~1.0 min to ~6.0 min"),
        (996, "~1.7 min to ~10 min"),
        (5960, "~9.9 min to ~1.0 hr"),
    ],
)
def test_plan_box_rounds_the_time_before_picking_the_unit(images: int, expected: str):
    plan = DatasetPlan(classes=[{"substructure_type": "cdm", "num_images": images}])
    text = format_dataset_plan(plan, backend_name="deeplense")
    lines = [line.strip() for line in text.splitlines()]
    assert f"Estimated time: {expected} (deeplense backend approx.)" in lines


def test_plan_box_rounds_the_size_before_picking_the_unit():
    plan = DatasetPlan(
        model_config_name=SimModelConfig.MODEL_II,
        classes=[{"substructure_type": "cdm", "num_images": 32608}],
    )
    text = format_dataset_plan(plan, backend_name="deeplense")
    lines = [line.strip() for line in text.splitlines()]
    assert "Estimated disk: ~1.0 GB" in lines
