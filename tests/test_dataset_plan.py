"""Offline unit tests for DatasetPlan schemas and runner (Milestone 1 of #423)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from pydantic import ValidationError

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
from dlens.tools._dataset_plan import execute_dataset_plan, load_manifest
from dlens.tools._sim_backends import MockBackend
from dlens.tools._sim_runner import execute_simulation, validate_images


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
        "vortex": "axion",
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
        ],
        axion_mass=1e-23,
        class_name_map={
            SubstructureType.NO_SUBSTRUCTURE: "smooth",
            SubstructureType.CDM: "cdm",
            SubstructureType.VORTEX: "vortex",
        },
    )
    assert plan.resolved_class_names() == ["smooth", "vortex_custom"]
    assert plan.resolved_class_mapping() == {
        "no_sub": "smooth",
        "vortex": "vortex_custom",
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
    )
    manifest = execute_dataset_plan(
        plan,
        backend=MockBackend(seed=10),
        output_root=tmp_path,
        plan_id="plan_gt100",
    )

    out_dir = Path(manifest.output_dir)
    assert out_dir == tmp_path / "plan_gt100"
    assert manifest.status == DatasetPlanStatus.COMPLETED
    assert manifest.image_shape == (64, 64)
    assert manifest.class_names == ["no_sub", "axion"]
    assert manifest.class_mapping == {"no_sub": "no_sub", "vortex": "axion"}
    assert manifest.total_requested == 110
    assert manifest.total_generated == 110
    assert manifest.per_class_requested == {"no_sub": 105, "axion": 5}
    assert manifest.per_class_generated == {"no_sub": 105, "axion": 5}
    assert manifest.backend == "mock"
    assert manifest.software_versions["python"] is not None
    assert manifest.software_versions["numpy"] is not None

    # 105 -> [100, 5], plus 5 -> [5] = 3 chunks
    assert len(manifest.chunks) == 3
    assert [(c.class_name, c.start_index, c.requested_count, c.generated_count, c.status) for c in manifest.chunks] == [
        ("no_sub", 0, 100, 100, ChunkStatus.COMPLETED),
        ("no_sub", 100, 5, 5, ChunkStatus.COMPLETED),
        ("axion", 0, 5, 5, ChunkStatus.COMPLETED),
    ]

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


def test_execute_dataset_plan_mock_backend_is_deterministic(tmp_path: Path):
    plan = _three_class_plan(count=7, max_chunk_size=3, model_config_name=SimModelConfig.MODEL_III)
    m1 = execute_dataset_plan(plan, backend=MockBackend(seed=42), output_root=tmp_path / "r1")
    m2 = execute_dataset_plan(plan, backend=MockBackend(seed=42), output_root=tmp_path / "r2")

    for chunk in m1.chunks:
        for fname in chunk.filenames:
            a = np.load(Path(m1.output_dir) / fname, allow_pickle=False)
            b = np.load(Path(m2.output_dir) / fname, allow_pickle=False)
            assert np.array_equal(a, b)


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
        ([np.full((64, 64), True), np.full((64, 64), False)], "non-numeric"),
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


def test_execute_simulation_also_rejects_nan_via_shared_validate_images(tmp_path: Path):
    from dlens.schemas import SimConfig

    class NanBackend:
        name = "nan"

        def generate(self, config):
            arr = np.ones((64, 64))
            arr[1, 1] = np.nan
            return [arr]

    cfg = SimConfig(substructure_type=SubstructureType.CDM, num_images=1)
    with pytest.raises(ValueError, match="non-finite"):
        execute_simulation(cfg, backend=NanBackend(), output_root=tmp_path, make_preview=False)
    assert list(tmp_path.iterdir()) == []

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
