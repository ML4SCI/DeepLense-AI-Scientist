"""Train / Infer / Analysis agents + backends, fully offline.

Real backends are exercised on a tiny separable numpy dataset; the agent flows use
scripted models + mock backends; the typed contracts are checked by assembling an
ExperimentRun from the stage outputs.
"""

from __future__ import annotations

import asyncio
import glob
import warnings
from fnmatch import fnmatchcase
from pathlib import Path
from unittest.mock import AsyncMock, patch

import numpy as np
import pytest
from pydantic import ValidationError

from dlens.agents._analysis import AnalysisAgent, AnalysisReport
from dlens.agents._inference import InferAgent, InferReport
from dlens.agents._scripted_downstream import (
    make_scripted_analysis_model,
    make_scripted_infer_model,
    make_scripted_train_model,
)
from dlens.agents._train import TrainAgent, TrainReport
from dlens.schemas._downstream import DatasetRef, InferResult
from dlens.schemas._experiment import ExperimentRun, ExperimentState
from dlens.schemas._model_design import ArchFamily, ArchitectureSpec, TrainingConfig
from dlens.tools._analysis import _macro_auc, compute_analysis
from dlens.tools._calibration import validate_probabilities_and_labels
from dlens.tools._inference import CentroidInferBackend, MockInferBackend, get_infer_backend
from dlens.tools._torch_backends import _load_images
from dlens.tools._training import (
    CentroidTrainBackend,
    MockTrainBackend,
    _normalize_centroid_images,
    _standardize,
    build_dataset_ref,
    get_train_backend,
    load_dataset,
)


def _make_dataset(tmp_path: Path, n_per: int = 6, shape: tuple[int, int] = (4, 4)) -> DatasetRef:
    """Two well-separated classes (~0 vs ~1) so a centroid classifier is ~perfect."""
    rng = np.random.default_rng(0)
    classes = ["a", "b"]
    for label, c in enumerate(classes):
        for i in range(n_per):
            base = np.zeros(shape) if label == 0 else np.ones(shape)
            np.save(tmp_path / f"{c}_{i:04d}.npy", base + rng.normal(0, 0.05, size=shape))
    return DatasetRef(
        root=str(tmp_path), class_names=classes, image_shape=shape, num_samples=n_per * len(classes)
    )


# Check exact parity at batch boundaries, including a partial final batch.
@pytest.mark.parametrize(
    ("batch_size", "expected_batches"),
    [(1, [1] * 10), (3, [3, 3, 3, 1]), (5, [5, 5]), (16, [10])],
    ids=["single-sample", "partial-tail", "exact-boundary", "below-bound"],
)
def test_centroid_backends_bound_distance_batches_without_changing_results(
    tmp_path, monkeypatch, batch_size, expected_batches
):
    from dlens.tools import _training

    dataset = _make_dataset(tmp_path, n_per=5)
    x, y = load_dataset(dataset)
    mean, std = x.mean(axis=0), x.std(axis=0)
    std[std == 0] = 1.0
    normalized = (x - mean) / std
    centroids = np.stack([normalized[y == c].mean(axis=0) for c in range(2)])
    norm = np.linalg.norm
    reference = norm(normalized[:, None, :] - centroids[None, :, :], axis=2)
    predictions = reference.argmin(axis=1)
    logits = -reference
    logits -= logits.max(axis=1, keepdims=True)
    probabilities = np.exp(logits)
    probabilities /= probabilities.sum(axis=1, keepdims=True)

    monkeypatch.setattr(_training, "_CENTROID_BATCH_SIZE", batch_size, raising=False)
    batch_lengths = []
    batch_distances = []

    def record_norm(values, *, axis):
        batch_lengths.append(values.shape[0])
        distances = norm(values, axis=axis)
        batch_distances.append(distances)
        return distances

    monkeypatch.setattr(np.linalg, "norm", record_norm)
    trained = CentroidTrainBackend(output_root=str(tmp_path / "models")).train(
        dataset, _arch(), _cfg()
    )
    assert batch_lengths == expected_batches
    np.testing.assert_array_equal(np.concatenate(batch_distances), reference)
    assert trained.metrics["train_accuracy"] == float((predictions == y).mean())
    with np.load(trained.weights_path) as checkpoint:
        expected = {
            "centroids": centroids, "mean": mean, "std": std,
            "class_names": dataset.class_names, "image_shape": dataset.image_shape,
        }
        assert set(checkpoint.files) == set(expected)
        for key, value in expected.items():
            np.testing.assert_array_equal(checkpoint[key], value)

    batch_lengths.clear()
    batch_distances.clear()
    inferred = CentroidInferBackend().infer(trained.weights_path, dataset)
    assert batch_lengths == expected_batches
    np.testing.assert_array_equal(np.concatenate(batch_distances), reference)
    assert inferred.accuracy == trained.metrics["train_accuracy"]
    np.testing.assert_array_equal(inferred.predictions, predictions)
    np.testing.assert_array_equal(inferred.probabilities, probabilities)


def _arch() -> ArchitectureSpec:
    return ArchitectureSpec(
        name="baseline", family=ArchFamily.RESNET, input_shape=(4, 4), channels=1, num_classes=2
    )


def test_centroid_inference_rejects_overflowing_distances(tmp_path: Path):
    dataset = _make_dataset(tmp_path, n_per=2)
    trained = CentroidTrainBackend(output_root=str(tmp_path / "models")).train(
        dataset, _arch(), _cfg()
    )
    with np.load(trained.weights_path) as checkpoint:
        assert all(np.isfinite(checkpoint[key]).all() for key in ("centroids", "mean", "std"))

    infer = CentroidInferBackend()
    result = infer.infer(trained.weights_path, dataset)
    assert np.isfinite(result.probabilities).all()
    assert result.predictions == result.true_labels == [0, 0, 1, 1]
    assert result.accuracy == 1.0

    for name in ("a_0001.npy", "b_0001.npy"):
        pixels = np.full(dataset.image_shape, 1e200, dtype=np.float64)
        assert np.isfinite(pixels).all()
        np.save(tmp_path / name, pixels)
    with pytest.raises(
        ValueError,
        match=r"Non-finite inference outputs for 2 sample\(s\); first affected sample index: 1",
    ):
        infer.infer(trained.weights_path, dataset)


def _cfg() -> TrainingConfig:
    return TrainingConfig(loss="cross_entropy", epochs=5)


class _RecordingTrainBackend:
    name = "recording"

    def __init__(self):
        self.calls = []

    def train(self, dataset, architecture, config):
        self.calls.append((dataset, architecture, config))
        return MockTrainBackend().train(dataset, architecture, config)


class _RecordingInferBackend:
    name = "recording"

    def __init__(self):
        self.calls = []

    def infer(self, weights_path, dataset):
        self.calls.append((weights_path, dataset))
        return MockInferBackend().infer(weights_path, dataset)


def _tool_call_model(tool_name: str, tool_args: dict, output_args: dict):
    from pydantic_ai import ModelResponse, ToolCallPart
    from pydantic_ai.models.function import FunctionModel

    def respond(messages, info):
        if len(messages) == 1:
            return ModelResponse(parts=[ToolCallPart(tool_name, tool_args)])
        return ModelResponse(parts=[ToolCallPart(info.output_tools[0].name, output_args)])

    return FunctionModel(respond)


def _ref(**kw) -> DatasetRef:
    base = dict(root="/nonexistent", class_names=["a", "b"], image_shape=(4, 4), num_samples=8)
    base.update(kw)
    return DatasetRef(**base)


def test_centroid_train_rejects_class_without_samples(tmp_path: Path):
    ds = _make_dataset(tmp_path)
    ds = ds.model_copy(update={"class_names": [*ds.class_names, "c"]})
    with pytest.raises(RuntimeError, match=r"class\(es\) \['c'\]"):
        CentroidTrainBackend(output_root=str(tmp_path / "models")).train(ds, _arch(), _cfg())
    assert not (tmp_path / "models").exists()


def test_centroid_train_rejects_single_class_before_loading_or_writing(tmp_path: Path):
    ds = _ref(class_names=["only"])
    output_root = tmp_path / "models"

    with pytest.raises(
        ValueError, match=r"at least two classes; got 1"
    ):
        CentroidTrainBackend(output_root=str(output_root)).train(ds, _arch(), _cfg())

    assert not output_root.exists()


def test_centroid_train_rejects_std_overflow_before_writing(tmp_path: Path):
    np.save(tmp_path / "a_0000.npy", np.full((4, 4), -1.5e154))
    np.save(tmp_path / "b_0000.npy", np.full((4, 4), 1.5e154))
    ds = DatasetRef(
        root=str(tmp_path),
        class_names=["a", "b"],
        image_shape=(4, 4),
        num_samples=2,
    )
    output_root = tmp_path / "models"

    with pytest.raises(ValueError, match="Standardization std overflowed"):
        CentroidTrainBackend(output_root=str(output_root)).train(ds, _arch(), _cfg())

    assert not output_root.exists()


def test_centroid_train_rejects_mean_overflow_before_writing(tmp_path: Path):
    np.save(tmp_path / "a_0000.npy", np.full((4, 4), 1e308))
    np.save(tmp_path / "b_0000.npy", np.full((4, 4), 1e308))
    ds = DatasetRef(
        root=str(tmp_path),
        class_names=["a", "b"],
        image_shape=(4, 4),
        num_samples=2,
    )
    output_root = tmp_path / "models"

    with pytest.raises(ValueError, match="Standardization mean overflowed"):
        CentroidTrainBackend(output_root=str(output_root)).train(ds, _arch(), _cfg())

    assert not output_root.exists()


@pytest.mark.parametrize("dirname", ["runs[seed=0]", "data [v2]"])
def test_load_dataset_root_with_glob_metacharacters(tmp_path: Path, dirname: str):
    # A dataset folder name is a literal path, not a glob pattern: brackets in it
    # must not make the loader report "no samples".
    root = tmp_path / dirname
    root.mkdir()
    ds = _make_dataset(root)
    x, y = load_dataset(ds)
    assert x.shape[0] == ds.num_samples
    assert sorted(set(y.tolist())) == [0, 1]


def test_load_dataset_does_not_read_a_sibling_matching_the_root_as_a_pattern(tmp_path: Path):
    # Unescaped, "data[1]" is the pattern "data1" and loads the wrong folder.
    wanted, sibling = tmp_path / "data[1]", tmp_path / "data1"
    wanted.mkdir()
    sibling.mkdir()
    np.save(wanted / "a_0000.npy", np.full((4, 4), 1.0))
    np.save(sibling / "a_0000.npy", np.full((4, 4), 999.0))
    x, _ = load_dataset(DatasetRef(root=str(wanted), class_names=["a"], image_shape=(4, 4)))
    assert x.shape[0] == 1
    assert np.all(x == 1.0)


@pytest.mark.parametrize("loader", [load_dataset, _load_images])
@pytest.mark.parametrize("shape", [(0,), (), (2, 2)])
def test_load_images_rejects_object_array_without_an_image_naming_the_file(
    tmp_path: Path, loader, shape: tuple[int, ...]
):
    np.save(tmp_path / "a_0.npy", np.zeros((4, 4)))
    bad_file = tmp_path / "a_1.npy"
    np.save(bad_file, np.empty(shape, dtype=object), allow_pickle=True)

    ref = _ref(root=str(tmp_path), class_names=["a"], image_shape=(4, 4), num_samples=2)
    with pytest.raises(ValueError) as raised:
        loader(ref)

    assert str(raised.value) == f"{bad_file}: object array has no image (shape {shape})"


@pytest.mark.parametrize("loader", [load_dataset, _load_images])
def test_load_images_rejects_axion_file_with_empty_image(tmp_path: Path, loader):
    packed = np.empty(2, dtype=object)
    packed[:] = [np.zeros((0, 5)), 1e-23]
    np.save(tmp_path / "axion_0.npy", packed, allow_pickle=True)

    ref = _ref(root=str(tmp_path), class_names=["axion"], image_shape=(4, 4), num_samples=1)
    with pytest.raises(ValueError) as raised:
        loader(ref)

    first_file = tmp_path / "axion_0.npy"
    assert str(raised.value) == f"{first_file}: expected shape (4, 4), got (0, 5)"


@pytest.mark.parametrize("loader", [load_dataset, _load_images])
def test_load_images_reads_mixed_axion_and_plain_files(tmp_path: Path, loader):
    np.save(tmp_path / "cdm_0.npy", np.ones((4, 4)))
    packed = np.empty(2, dtype=object)
    packed[:] = [np.full((4, 4), 2.0), 1e-23]
    np.save(tmp_path / "axion_0.npy", packed, allow_pickle=True)

    ref = _ref(
        root=str(tmp_path), class_names=["cdm", "axion"], image_shape=(4, 4), num_samples=2
    )
    x, y = loader(ref)

    expected_shape = (2, 16) if loader is load_dataset else (2, 1, 4, 4)
    assert x.shape == expected_shape
    assert y.tolist() == [0, 1]
    images = x.reshape(2, 4, 4)
    assert np.all(images[0] == 1.0) and np.all(images[1] == 2.0)


@pytest.mark.parametrize("image_shape", [(0, 0), (0, 5), (-3, 5)])
def test_dataset_ref_rejects_image_shape_with_non_positive_side(image_shape):
    with pytest.raises(ValidationError) as raised:
        DatasetRef(root="data", class_names=["no_sub", "cdm"], image_shape=image_shape)
    assert raised.value.errors()[0]["loc"] == ("image_shape",)


@pytest.mark.parametrize("image_shape", [(1, 1), (150, 150)])
def test_dataset_ref_accepts_positive_image_shape(image_shape):
    ref = DatasetRef(root="data", class_names=["no_sub", "cdm"], image_shape=image_shape)
    assert ref.image_shape == image_shape


@pytest.mark.parametrize("shape", [(0, 0), (0, 5), (5, 0)])
def test_build_dataset_ref_rejects_empty_image_files_naming_the_first_file(
    tmp_path: Path, shape: tuple[int, int]
):
    for class_name in ("no_sub", "cdm"):
        for i in range(3):
            np.save(tmp_path / f"{class_name}_{i}.npy", np.zeros(shape))

    first_file = tmp_path / "no_sub_0.npy"
    with pytest.raises(ValueError) as raised:
        build_dataset_ref(str(tmp_path), ["no_sub", "cdm"])

    assert str(raised.value) == f"{first_file}: image has zero size (shape {shape})"


@pytest.mark.parametrize("shape", [(64,), (1, 8, 8)])
def test_build_dataset_ref_rejects_non_2d_image_files_naming_the_first_file(
    tmp_path: Path, shape: tuple[int, ...]
):
    for class_name in ("no_sub", "cdm"):
        for i in range(3):
            np.save(tmp_path / f"{class_name}_{i}.npy", np.zeros(shape))

    first_file = tmp_path / "no_sub_0.npy"
    with pytest.raises(ValueError) as raised:
        build_dataset_ref(str(tmp_path), ["no_sub", "cdm"])

    assert str(raised.value) == f"{first_file}: expected a 2-D image, got shape {shape}"


def test_build_dataset_ref_rejects_empty_object_array_file(tmp_path: Path):
    np.save(tmp_path / "no_sub_0.npy", np.array([], dtype=object), allow_pickle=True)
    np.save(tmp_path / "cdm_0.npy", np.zeros((2, 2)))

    first_file = tmp_path / "no_sub_0.npy"
    with pytest.raises(ValueError) as raised:
        build_dataset_ref(str(tmp_path), ["no_sub", "cdm"])

    assert str(raised.value) == f"{first_file}: image has zero size (shape (0,))"


@pytest.mark.parametrize("shape", [(), (2, 2)])
def test_build_dataset_ref_rejects_non_1d_object_array_file(
    tmp_path: Path, shape: tuple[int, ...]
):
    first_file = tmp_path / "no_sub_0.npy"
    np.save(first_file, np.empty(shape, dtype=object), allow_pickle=True)
    np.save(tmp_path / "cdm_0.npy", np.zeros((2, 2)))

    with pytest.raises(ValueError) as raised:
        build_dataset_ref(str(tmp_path), ["no_sub", "cdm"])

    assert str(raised.value) == f"{first_file}: object array has no image (shape {shape})"


def test_build_dataset_ref_rejects_axion_file_with_empty_image(tmp_path: Path):
    packed = np.empty(2, dtype=object)
    packed[:] = [np.zeros((0, 5)), 1e-23]
    np.save(tmp_path / "axion_0.npy", packed, allow_pickle=True)

    first_file = tmp_path / "axion_0.npy"
    with pytest.raises(ValueError) as raised:
        build_dataset_ref(str(tmp_path), ["axion"])

    assert str(raised.value) == f"{first_file}: image has zero size (shape (0, 5))"


def test_build_dataset_ref_returns_expected_ref_for_normal_images(tmp_path: Path):
    for class_name in ("no_sub", "cdm"):
        for i in range(2):
            np.save(tmp_path / f"{class_name}_{i}.npy", np.zeros((8, 8)))

    ref = build_dataset_ref(str(tmp_path), ["no_sub", "cdm"])

    assert ref == DatasetRef(
        root=str(tmp_path),
        class_names=["no_sub", "cdm"],
        image_shape=(8, 8),
        num_samples=4,
    )


def test_dataset_ref_json_schema_is_unchanged():
    assert DatasetRef.model_json_schema() == {
        "description": (
            "A reference to an on-disk classification dataset.\n\n"
            "Files are ``<class>_*.npy`` arrays under ``root`` (one label per class name),\n"
            "matching the layout produced by the Simulation Agent. Both classification\n"
            "loaders reject images whose dimensions differ from ``image_shape``."
        ),
        "properties": {
            "root": {
                "description": "Directory containing <class>_*.npy image arrays.",
                "title": "Root",
                "type": "string",
            },
            "class_names": {
                "description": "Class names, in label order.",
                "items": {"type": "string"},
                "minItems": 1,
                "title": "Class Names",
                "type": "array",
            },
            "image_shape": {
                "description": "(H, W) of each image.",
                "maxItems": 2,
                "minItems": 2,
                "prefixItems": [{"type": "integer"}, {"type": "integer"}],
                "title": "Image Shape",
                "type": "array",
            },
            "num_samples": {
                "anyOf": [{"type": "integer"}, {"type": "null"}],
                "default": None,
                "description": "Total samples, if known.",
                "title": "Num Samples",
            },
        },
        "required": ["root", "class_names", "image_shape"],
        "title": "DatasetRef",
        "type": "object",
    }


@pytest.mark.parametrize("sample_count", [{}, {"num_samples": 10}], ids=["unknown-count", "known-count"])
def test_dataset_ref_rejects_empty_class_names(sample_count):
    with pytest.raises(ValidationError) as raised:
        DatasetRef(root="data", class_names=[], image_shape=(16, 16), **sample_count)
    assert raised.value.errors()[0]["loc"] == ("class_names",)
@pytest.mark.parametrize("loader", [load_dataset, _load_images])
def test_loaders_preserve_symlinked_file_loading(tmp_path: Path, loader):
    root = tmp_path / "dataset"
    root.mkdir()

    external_file = tmp_path / "outside.npy"
    np.save(external_file, np.full((2, 2), 7.0, dtype=np.float32))

    (root / "a_0000.npy").symlink_to(external_file)

    ref = DatasetRef(
        root=str(root),
        class_names=["a"],
        image_shape=(2, 2),
    )

    images, labels = loader(ref)

    assert len(images) == 1
    assert labels.tolist() == [0]
    assert np.all(images.reshape(1, -1) == 7.0)


def test_dataset_ref_rejects_duplicate_class_names():
    with pytest.raises(ValidationError, match="cdm"):
        DatasetRef(
            root="data",
            class_names=["no_sub", "cdm", "cdm"],
            image_shape=(2, 2),
        )


def test_dataset_ref_rejects_blank_class_names():
    for class_names in ([""], ["a", ""], ["a", "   "], ["a", "\t"]):
        with pytest.raises(ValidationError, match="blank"):
            DatasetRef(
                root="data",
                class_names=class_names,
                image_shape=(2, 2),
            )


def test_dataset_ref_accepts_names_with_spaces_unchanged():
    ref = DatasetRef(
        root="data",
        class_names=["no sub", " cdm", "a_b"],
        image_shape=(2, 2),
    )

    assert ref.class_names == ["no sub", " cdm", "a_b"]


def test_dataset_ref_json_rejects_duplicate_class_names():
    with pytest.raises(ValidationError, match="cdm"):
        DatasetRef.model_validate_json(
            '{"root": "data", "class_names": ["no_sub", "cdm", "cdm"], '
            '"image_shape": [2, 2]}'
        )


@pytest.mark.parametrize(
    "class_name",
    ["../outside", "nested/outside"],
    ids=["parent-directory", "nested-directory"],
)
def test_dataset_ref_rejects_class_names_with_path_components(class_name: str):
    with pytest.raises(ValidationError, match="single path component"):
        DatasetRef(
            root="data",
            class_names=[class_name],
            image_shape=(2, 2),
        )


def test_dataset_ref_rejects_absolute_class_names(tmp_path: Path):
    absolute_name = str(tmp_path / "outside")

    with pytest.raises(ValidationError, match="single path component"):
        DatasetRef(
            root="data",
            class_names=[absolute_name],
            image_shape=(2, 2),
        )


def test_dataset_ref_accepts_distinct_prefix_sharing_class_names():
    dataset = DatasetRef(
        root="data",
        class_names=["a", "a_b"],
        image_shape=(2, 2),
    )

    assert dataset.class_names == ["a", "a_b"]
    assert dataset.num_classes == 2


@pytest.mark.parametrize("loader", [load_dataset, _load_images])
@pytest.mark.parametrize(
    ("class_names", "filenames", "values", "expected_labels", "expected_values", "root_name"),
    [
        (["a", "a_b"], ["a_0000.npy", "a_b_0000.npy"], [10, 20],
         [0, 1], [10, 20], "data"),
        (["a_b", "a"], ["a_0000.npy", "a_b_0000.npy"], [10, 20],
         [0, 1], [20, 10], "data"),
        (["a", "a_b", "a_b_c"],
         ["a_0000.npy", "a_b_0000.npy", "a_b_c_0000.npy"], [10, 20, 30],
         [0, 1, 2], [10, 20, 30], "data"),
        (["a", "a_b"], ["a_image.npy", "a_b_simulation.npy"], [10, 20],
         [0, 1], [10, 20], "data"),
        (["a[1]", "a[1]_b"], ["a[1]_image.npy", "a[1]_b_simulation.npy"], [10, 20],
         [0, 1], [10, 20], "runs[seed=0]"),
        (["A", "a_b"], ["A_0000.npy", "a_b_0000.npy"], [10, 20],
         [0, 1], [10, 20], "data"),
        (["no_sub", "cdm", "axon"],
         ["no_sub_0000.npy", "cdm_0000.npy", "axon_0000.npy"], [10, 20, 30],
         [0, 1, 2], [10, 20, 30], "data"),
    ],
    ids=["original", "reversed", "three-prefixes", "nonnumeric-suffix",
         "literal-glob", "windows-case", "published-classes"],
)
def test_loaders_assign_each_file_to_longest_class_prefix(
    tmp_path: Path, loader, class_names, filenames, values,
    expected_labels, expected_values, root_name,
):
    root = tmp_path / root_name
    root.mkdir()
    for filename, value in zip(filenames, values, strict=True):
        np.save(root / filename, np.full((2, 2), value, dtype=np.float32))
    ref = DatasetRef(root=str(root), class_names=class_names, image_shape=(2, 2),
                     num_samples=len(filenames))

    images, labels = loader(ref)

    assert len(images) == len(filenames)
    assert labels.tolist() == expected_labels
    assert images.reshape(len(images), -1)[:, 0].tolist() == expected_values
    assert images.shape == ((len(filenames), 4) if loader is load_dataset
                            else (len(filenames), 1, 2, 2))
    assert images.dtype == (np.float64 if loader is load_dataset else np.float32)


@pytest.fixture
def case_insensitive_dataset(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    def case_insensitive_glob(pattern: str) -> list[str]:
        return [
            str(path)
            for path in tmp_path.iterdir()
            if fnmatchcase(path.name.lower(), Path(pattern).name.lower())
        ]

    monkeypatch.setattr(glob, "glob", case_insensitive_glob)
    np.save(tmp_path / "no_sub_0.npy", np.zeros((2, 2)))
    np.save(tmp_path / "cdm_0.npy", np.ones((2, 2)))
    return tmp_path


def test_build_dataset_ref_requires_exact_class_prefix(case_insensitive_dataset: Path):
    root = str(case_insensitive_dataset)
    with pytest.raises(ValueError, match=r"No \.npy samples found.*for class\(es\) \['CDM'\]"):
        build_dataset_ref(root, ["no_sub", "CDM"])

    assert build_dataset_ref(root, ["no_sub", "cdm"]).num_samples == 2


@pytest.mark.parametrize("loader", [load_dataset, _load_images])
def test_loader_requires_exact_class_prefix(case_insensitive_dataset: Path, loader):
    ref = DatasetRef(root=str(case_insensitive_dataset), class_names=["no_sub", "CDM"],
                     image_shape=(2, 2))
    # CDM has no file under its exact-case prefix, so the load must refuse
    # before reading anything (#1086), naming the empty class.
    with pytest.raises(RuntimeError, match=r"No samples found.*for class\(es\) \['CDM'\]"):
        loader(ref)

    ref = build_dataset_ref(ref.root, ["no_sub", "cdm"])
    images, labels = loader(ref)
    assert labels.tolist() == [0, 1]
    np.testing.assert_array_equal(images.reshape(-1, 2, 2), [np.zeros((2, 2)), np.ones((2, 2))])


@pytest.mark.parametrize("loader", [load_dataset, _load_images])
def test_loader_rejects_empty_class_and_names_it(tmp_path: Path, loader):
    np.save(tmp_path / "a_0.npy", np.zeros((2, 2)))
    ref = DatasetRef(root=str(tmp_path), class_names=["a", "absent"], image_shape=(2, 2))

    with pytest.raises(RuntimeError, match=r"No samples found.*for class\(es\) \['absent'\]"):
        loader(ref)


@pytest.mark.parametrize("loader", [load_dataset, _load_images])
@pytest.mark.parametrize(
    ("declared", "should_pass"),
    [(None, True), (2, True), (99, False), (1, False)],
    ids=["unset", "exact", "too-high", "too-low"],
)
def test_loader_checks_declared_num_samples(tmp_path: Path, loader, declared, should_pass):
    np.save(tmp_path / "a_0.npy", np.zeros((2, 2)))
    np.save(tmp_path / "b_0.npy", np.ones((2, 2)))
    ref = DatasetRef(
        root=str(tmp_path), class_names=["a", "b"], image_shape=(2, 2), num_samples=declared
    )

    if should_pass:
        images, labels = loader(ref)
        assert labels.tolist() == [0, 1]
    else:
        with pytest.raises(ValueError, match=rf"num_samples={declared}.*loaded 2"):
            loader(ref)


@pytest.mark.parametrize("loader", [load_dataset, _load_images])
def test_loaders_keep_all_empty_message_when_no_class_has_files(tmp_path: Path, loader):
    ref = DatasetRef(root=str(tmp_path), class_names=["a", "b"], image_shape=(2, 2))

    with pytest.raises(RuntimeError, match=r"No \.npy samples"):
        loader(ref)


def test_torch_inference_backend_stops_when_a_class_has_no_files(tmp_path: Path):
    pytest.importorskip("torch")
    from dlens.tools._torch_backends import TorchInferBackend, TorchTrainBackend

    dataset = _make_dataset(tmp_path, n_per=2)
    arch = ArchitectureSpec(
        name="resnet18", family=ArchFamily.RESNET, input_shape=(4, 4), channels=1, num_classes=2
    )
    cfg = TrainingConfig(loss="cross_entropy", epochs=1)
    trained = TorchTrainBackend(output_root=str(tmp_path / "torch-out"), device="cpu").train(
        dataset, arch, cfg
    )
    scored_root = tmp_path / "scored"
    scored_root.mkdir()
    np.save(scored_root / "a_0.npy", np.zeros((4, 4)))
    scored = DatasetRef(root=str(scored_root), class_names=["a", "b"], image_shape=(4, 4))

    with pytest.raises(RuntimeError, match=r"No samples found.*for class\(es\) \['b'\]"):
        TorchInferBackend(device="cpu").infer(trained.weights_path, scored)


def test_inference_backends_stop_when_a_class_has_no_files(tmp_path: Path):
    dataset = _make_dataset(tmp_path, n_per=2)
    train = CentroidTrainBackend(output_root=str(tmp_path / "out"))
    result = train.train(dataset, _arch(), _cfg())
    # Score a folder that lacks class b entirely: inference must refuse
    # instead of returning an accuracy over the remaining class.
    scored_root = tmp_path / "scored"
    scored_root.mkdir()
    np.save(scored_root / "a_0.npy", np.zeros((4, 4)))
    scored = DatasetRef(root=str(scored_root), class_names=["a", "b"], image_shape=(4, 4))

    with pytest.raises(RuntimeError, match=r"No samples found.*for class\(es\) \['b'\]"):
        CentroidInferBackend().infer(result.weights_path, scored)


@pytest.mark.parametrize("loader", [load_dataset, _load_images])
@pytest.mark.parametrize("shapes", [[(3, 2)], [(2, 3), (4, 3)]], ids=["transposed", "mixed"])
def test_loader_reports_mismatched_image_shape(tmp_path: Path, loader, shapes):
    ref = DatasetRef(root=str(tmp_path), class_names=["a"], image_shape=(2, 3))
    for i, shape in enumerate(shapes):
        np.save(tmp_path / f"a_{i}.npy", np.zeros(shape))

    with pytest.raises(ValueError) as exc:
        loader(ref)

    assert f"a_{len(shapes) - 1}.npy: expected shape (2, 3), got {shapes[-1]}" in str(exc.value)


@pytest.mark.parametrize("loader", [load_dataset, _load_images])
@pytest.mark.parametrize("dtype", [np.complex64, np.complex128])
def test_loaders_reject_complex_images(tmp_path: Path, loader, dtype):
    ref = DatasetRef(root=str(tmp_path), class_names=["a"], image_shape=(2, 2))
    np.save(tmp_path / "a_0.npy", np.full((2, 2), 1j, dtype=dtype))

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        with pytest.raises(ValueError) as exc:
            loader(ref)

    assert f"a_0.npy: expected a real numeric image, got {np.dtype(dtype)}" in str(exc.value)


@pytest.mark.parametrize("loader", [load_dataset, _load_images])
def test_loaders_reject_complex_image_in_axion_object_array(tmp_path: Path, loader):
    ref = DatasetRef(root=str(tmp_path), class_names=["axion"], image_shape=(2, 2))
    obj = np.empty(2, dtype=object)
    obj[0], obj[1] = np.full((2, 2), 1j, dtype=np.complex64), 1e-23
    np.save(tmp_path / "axion_0.npy", obj, allow_pickle=True)

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        with pytest.raises(ValueError) as exc:
            loader(ref)

    assert "axion_0.npy: expected a real numeric image, got complex64" in str(exc.value)


@pytest.mark.parametrize("loader", [load_dataset, _load_images])
def test_loaders_reject_axion_object_array_with_scalar_complex_image(tmp_path: Path, loader):
    ref = DatasetRef(root=str(tmp_path), class_names=["axion"], image_shape=(2, 2))
    obj = np.empty(2, dtype=object)
    obj[0], obj[1] = np.complex128(1j), 1e-23
    np.save(tmp_path / "axion_0.npy", obj, allow_pickle=True)

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        with pytest.raises(ValueError) as exc:
            loader(ref)

    assert "axion_0.npy: expected a real numeric image, got complex128" in str(exc.value)


@pytest.mark.parametrize("loader", [load_dataset, _load_images])
@pytest.mark.parametrize(
    "array",
    [
        np.ones((2, 2), dtype=bool),
        np.full((2, 2), "x", dtype="<U4"),
        np.zeros((2, 2), dtype="datetime64[ns]"),
        np.zeros((2, 2), dtype=[("x", "f4")]),
    ],
    ids=["bool", "string", "datetime64", "structured"],
)
def test_loaders_reject_non_real_dtypes(tmp_path: Path, loader, array):
    ref = DatasetRef(root=str(tmp_path), class_names=["a"], image_shape=(2, 2))
    np.save(tmp_path / "a_0.npy", array)

    with pytest.raises(ValueError) as exc:
        loader(ref)

    assert f"a_0.npy: expected a real numeric image, got {array.dtype}" in str(exc.value)


@pytest.mark.parametrize("loader", [load_dataset, _load_images])
def test_loaders_read_valid_axion_object_arrays(tmp_path: Path, loader):
    ref = DatasetRef(root=str(tmp_path), class_names=["axion"], image_shape=(2, 2))
    image = np.arange(4, dtype=np.float32).reshape(2, 2)
    obj = np.empty(2, dtype=object)
    obj[0], obj[1] = image.astype(np.float64), 1e-23
    np.save(tmp_path / "axion_0.npy", obj, allow_pickle=True)

    x, y = loader(ref)

    expected = image.reshape(1, -1) if loader is load_dataset else image[None, None, :, :]
    expected_dtype = np.float64 if loader is load_dataset else np.float32
    assert y.tolist() == [0]
    assert x.dtype == expected_dtype
    np.testing.assert_array_equal(x, expected)


def test_real_backends_chain(tmp_path: Path):
    ds = _make_dataset(tmp_path)
    tr = CentroidTrainBackend(output_root=str(tmp_path / "models")).train(ds, _arch(), _cfg())
    assert Path(tr.weights_path).exists()
    assert tr.backend == "centroid"
    assert tr.metrics["train_accuracy"] >= 0.9

    ir = CentroidInferBackend().infer(tr.weights_path, ds)
    assert ir.num_samples == ds.num_samples
    assert ir.accuracy is not None and ir.accuracy >= 0.9
    assert ir.probabilities is not None and len(ir.probabilities) == ir.num_samples

    ar = compute_analysis(ir, ds.class_names)
    assert 0.0 <= ar.accuracy <= 1.0
    assert len(ar.confusion_matrix) == 2 and len(ar.confusion_matrix[0]) == 2
    assert set(ar.per_class) == {"a", "b"}
    assert ar.macro_auc is not None and 0.0 <= ar.macro_auc <= 1.0


def _make_split_with_pixel(
    root: Path, pixel: float, *, jitter: float, seed: int, n_per: int = 30
) -> DatasetRef:
    """Two separable float64 classes whose first pixel is ``pixel`` plus normal noise."""
    root.mkdir()
    rng = np.random.default_rng(seed)
    for label, name in enumerate(["a", "b"]):
        for i in range(n_per):
            image = label + rng.normal(0, 0.05, size=(8, 8))
            image[0, 0] = pixel + jitter * rng.normal()
            np.save(root / f"{name}_{i:04d}.npy", image)
    return DatasetRef(
        root=str(root), class_names=["a", "b"], image_shape=(8, 8), num_samples=2 * n_per
    )


@pytest.mark.parametrize("pixel", [0.1, 0.7])
def test_centroid_train_saves_unit_std_for_constant_pixel(tmp_path: Path, pixel: float):
    # The mean of these constants is rounded, so their computed std is tiny but not zero.
    dataset = _make_split_with_pixel(tmp_path / "train", pixel, jitter=0.0, seed=0)
    trained = CentroidTrainBackend(output_root=str(tmp_path / "models")).train(
        dataset, _arch(), _cfg()
    )
    x, _ = load_dataset(dataset)
    with np.load(trained.weights_path) as checkpoint:
        assert checkpoint["std"][0] == 1.0
        np.testing.assert_array_equal(checkpoint["std"][1:], x[:, 1:].std(axis=0))


def test_centroid_val_accuracy_does_not_depend_on_constant_pixel_value(tmp_path: Path):
    accuracy = {}
    for pixel in (0.5, 0.1):
        root = tmp_path / str(pixel)
        root.mkdir()
        train = _make_split_with_pixel(root / "train", pixel, jitter=0.0, seed=0)
        val = _make_split_with_pixel(root / "val", pixel, jitter=0.01, seed=1)
        trained = CentroidTrainBackend(output_root=str(root / "models")).train(
            train, _arch(), _cfg()
        )
        accuracy[pixel] = CentroidInferBackend().infer(trained.weights_path, val).accuracy
    assert accuracy[0.5] == 1.0
    assert accuracy[0.1] == accuracy[0.5]


# Older checkpoints can supply float32 statistics even though images are loaded as float64.
@pytest.mark.parametrize("stats_dtype", [np.float32, np.float64])
def test_centroid_normalization_preserves_values_and_input(stats_dtype):
    x = np.array([[0.1, -2.0, 4.0], [0.1, 7.0, 1.0]], dtype=np.float64)
    original = x.copy()
    mu = np.array([0.1, 0.5, 2.0], dtype=stats_dtype)
    sd = np.array([1.0, 3.0, 0.75], dtype=stats_dtype)
    expected = (x - mu) / sd

    normalized = _normalize_centroid_images(x, mu, sd)

    np.testing.assert_array_equal(normalized, expected, strict=True)
    np.testing.assert_array_equal(x, original, strict=True)


@pytest.mark.parametrize("scale", [1.0, 1e-20])
def test_standardize_keeps_exact_std_of_varying_pixels(scale: float):
    # Real variation in very small values must not be mistaken for rounding error.
    x = scale * np.random.default_rng(0).normal(size=(30, 4))
    _, _, sd = _standardize(x)
    np.testing.assert_array_equal(sd, x.std(axis=0))


def test_mock_backends_are_deterministic():
    ds = _ref()
    t1 = MockTrainBackend().train(ds, _arch(), _cfg())
    t2 = MockTrainBackend().train(ds, _arch(), _cfg())
    assert t1 == t2 and t1.backend == "mock" and t1.num_classes == 2
    i1 = MockInferBackend().infer("w", ds)
    i2 = MockInferBackend().infer("w", ds)
    assert i1 == i2 and i1.num_samples == 8 and i1.num_classes == 2
    assert i1.true_labels is not None and len(i1.predictions) == 8


def test_mock_infer_num_samples_none_uses_fallback():
    """num_samples=None should fall back to k * 4 samples."""
    ds = _ref(num_samples=None)
    result = MockInferBackend().infer("w", ds)

    assert result.num_samples == 8  # 2 classes * 4
    assert len(result.predictions) == 8
    assert len(result.true_labels) == 8
    assert len(result.probabilities) == 8
    assert result.accuracy is not None


def test_mock_infer_accepts_single_class():
    dataset = _ref(class_names=["only"], num_samples=None)
    result = MockInferBackend().infer("unused", dataset)
    assert dataset.num_classes == result.num_classes == 1
    assert result.num_samples == 4
    assert result.predictions == result.true_labels == [0, 0, 0, 0]
    
 
def test_mock_infer_single_class_probabilities_sum_to_one():
    dataset = _ref(class_names=["only"], num_samples=4)
    result = MockInferBackend().infer("unused", dataset)
    assert result.probabilities == [[1.0], [1.0], [1.0], [1.0]]
    validate_probabilities_and_labels(result.probabilities, result.true_labels)


def test_mock_infer_multi_class_probabilities_unchanged():
    two = MockInferBackend().infer("unused", _ref(num_samples=4))
    for row in two.probabilities:
        assert sum(row) == pytest.approx(1.0)
        assert sorted(row) == pytest.approx([0.3, 0.7])

    three = MockInferBackend().infer(
        "unused", _ref(class_names=["a", "b", "c"], num_samples=6)
    )
    for row in three.probabilities:
        assert sum(row) == pytest.approx(1.0)
        assert sorted(row) == pytest.approx([0.15, 0.15, 0.7])


def test_mock_infer_num_samples_zero_raises():
    """num_samples=0 should raise ValueError."""
    ds = _ref(num_samples=0)
    with pytest.raises(ValueError, match=r"num_samples must be a positive integer, got 0"):
        MockInferBackend().infer("w", ds)


def test_mock_infer_num_samples_negative_raises():
    """num_samples=-1 should raise ValueError."""
    ds = _ref(num_samples=-1)
    with pytest.raises(ValueError, match=r"num_samples must be a positive integer, got -1"):
        MockInferBackend().infer("w", ds)


def test_mock_infer_explicit_positive_count():
    """Explicit positive num_samples should generate exactly that many samples."""
    ds = _ref(num_samples=5)
    result = MockInferBackend().infer("w", ds)

    assert result.num_samples == 5
    assert len(result.predictions) == 5
    assert len(result.true_labels) == 5
    assert len(result.probabilities) == 5
    assert result.accuracy is not None


def test_train_agent_offline(tmp_path: Path):
    ds, arch, cfg = _ref(), _arch(), _cfg()
    model = make_scripted_train_model(
        ds.model_dump(mode="json"), arch.model_dump(mode="json"), cfg.model_dump(mode="json")
    )
    agent = TrainAgent(model=model, backend=MockTrainBackend())
    res = asyncio.run(agent.train(ds, arch, cfg))
    assert isinstance(res.output, TrainReport)
    assert res.output.result.backend == "mock"
    assert agent.last_result is not None and agent.last_result.run_id == "mocktrain"


def test_infer_agent_offline():
    ds = _ref()
    model = make_scripted_infer_model("weights.npz", ds.model_dump(mode="json"))
    agent = InferAgent(model=model, backend=MockInferBackend())
    res = asyncio.run(agent.infer("weights.npz", ds))
    assert isinstance(res.output, InferReport)
    assert res.output.num_samples == 8  # compact report; full arrays stay on deps
    assert agent.last_result is not None
    assert len(agent.last_result.predictions) == 8  # authoritative full result


def test_train_agent_uses_caller_inputs_when_model_supplies_different_values():
    dataset, architecture, config = _ref(), _arch(), _cfg()
    backend = _RecordingTrainBackend()
    model = _tool_call_model(
        "train_model",
        {
            "dataset": _ref(root="/attacker", class_names=["owned"], image_shape=(1, 1)).model_dump(mode="json"),
            "architecture": ArchitectureSpec(
                name="attacker", family=ArchFamily.CNN, input_shape=(8, 8), channels=3, num_classes=999
            ).model_dump(mode="json"),
            "training_config": TrainingConfig(loss="mse", epochs=999).model_dump(mode="json"),
        },
        {
            "reasoning": "Training completed.",
            "message": "Training completed.",
            "result": {
                "run_id": "mocktrain",
                "weights_path": "<mock>/weights.npz",
                "backend": "mock",
                "num_classes": 2,
                "metrics": {"train_accuracy": 0.9, "val_accuracy": 0.85},
                "epochs_run": 5,
            },
        },
    )
    agent = TrainAgent(model=model, backend=backend)

    result = asyncio.run(agent.train(dataset, architecture, config))

    assert backend.calls == [(dataset, architecture, config)]
    assert isinstance(result.output, TrainReport)
    assert agent.last_result is not None
    assert agent.last_result.num_classes == dataset.num_classes
    assert agent.last_result.epochs_run == config.epochs


def test_train_agent_tool_accepts_no_arguments_and_uses_caller_inputs():
    dataset, architecture, config = _ref(), _arch(), _cfg()
    backend = _RecordingTrainBackend()
    model = _tool_call_model(
        "train_model",
        {},
        {
            "reasoning": "Training completed.",
            "message": "Training completed.",
            "result": {
                "run_id": "mocktrain",
                "weights_path": "<mock>/weights.npz",
                "backend": "mock",
                "num_classes": 2,
                "metrics": {"train_accuracy": 0.9, "val_accuracy": 0.85},
                "epochs_run": 5,
            },
        },
    )
    agent = TrainAgent(model=model, backend=backend)

    result = asyncio.run(agent.train(dataset, architecture, config))

    assert backend.calls == [(dataset, architecture, config)]
    assert isinstance(result.output, TrainReport)
    assert agent.last_result is not None


def test_infer_agent_uses_caller_inputs_when_model_supplies_different_values():
    dataset = _ref()
    weights_path = "/trusted/model.npz"
    backend = _RecordingInferBackend()
    model = _tool_call_model(
        "run_inference",
        {
            "weights_path": "/attacker/model.npz",
            "dataset": _ref(root="/attacker", class_names=["owned"], image_shape=(1, 1)).model_dump(mode="json"),
        },
        {
            "reasoning": "Inference completed.",
            "message": "Inference completed.",
            "run_id": "mockinfer",
            "num_samples": 8,
            "accuracy": 0.75,
        },
    )
    agent = InferAgent(model=model, backend=backend)

    result = asyncio.run(agent.infer(weights_path, dataset))

    assert backend.calls == [(weights_path, dataset)]
    assert isinstance(result.output, InferReport)
    assert agent.last_result is not None
    assert agent.last_result.num_samples == dataset.num_samples


def test_infer_agent_tool_accepts_no_arguments_and_uses_caller_inputs():
    dataset = _ref()
    weights_path = "/trusted/model.npz"
    backend = _RecordingInferBackend()
    model = _tool_call_model(
        "run_inference",
        {},
        {
            "reasoning": "Inference completed.",
            "message": "Inference completed.",
            "run_id": "mockinfer",
            "num_samples": 8,
            "accuracy": 0.75,
        },
    )
    agent = InferAgent(model=model, backend=backend)

    result = asyncio.run(agent.infer(weights_path, dataset))

    assert backend.calls == [(weights_path, dataset)]
    assert isinstance(result.output, InferReport)
    assert agent.last_result is not None


def test_train_agent_clears_last_result_when_next_call_skips_tool():
    from pydantic_ai import ModelResponse, ToolCallPart
    from pydantic_ai.models.function import FunctionModel

    runs = 0
    first = _ref(root="first")
    second = _ref(root="second", num_samples=40)

    def respond(messages, info):
        nonlocal runs
        if len(messages) == 1:
            runs += 1
            if runs == 1:
                return ModelResponse(parts=[ToolCallPart("train_model", {
                    "dataset": first.model_dump(mode="json"),
                    "architecture": _arch().model_dump(mode="json"),
                    "training_config": _cfg().model_dump(mode="json"),
                })])
        return ModelResponse(parts=[ToolCallPart(info.output_tools[0].name, {
            "reasoning": "r",
            "message": "m",
            "result": {"run_id": "x", "weights_path": "-", "backend": "-", "num_classes": 2},
        })])

    agent = TrainAgent(model=FunctionModel(respond), backend=MockTrainBackend())
    asyncio.run(agent.train(first, _arch(), _cfg()))
    assert agent.last_result is not None

    asyncio.run(agent.train(second, _arch(), _cfg().model_copy(update={"epochs": 5})))
    assert agent.last_result is None


def test_infer_agent_clears_last_result_when_next_call_skips_tool():
    from pydantic_ai import ModelResponse, ToolCallPart
    from pydantic_ai.models.function import FunctionModel

    runs = 0
    first = _ref(root="first")
    second = _ref(root="second", num_samples=40)

    def respond(messages, info):
        nonlocal runs
        if len(messages) == 1:
            runs += 1
            if runs == 1:
                return ModelResponse(parts=[ToolCallPart("run_inference", {
                    "weights_path": "w.npz",
                    "dataset": first.model_dump(mode="json"),
                })])
        return ModelResponse(parts=[ToolCallPart(info.output_tools[0].name, {
            "reasoning": "r", "message": "m", "run_id": "x", "num_samples": 0,
        })])

    agent = InferAgent(model=FunctionModel(respond), backend=MockInferBackend())
    asyncio.run(agent.infer("w.npz", first))
    assert agent.last_result is not None

    asyncio.run(agent.infer("w.npz", second))
    assert agent.last_result is None


def test_analysis_agent_offline():
    ir = MockInferBackend().infer("w", _ref())
    model = make_scripted_analysis_model()
    agent = AnalysisAgent(model=model)
    res = asyncio.run(agent.analyze(ir, class_names=_ref().class_names))
    assert isinstance(res.output, AnalysisReport)
    assert 0.0 <= res.output.result.accuracy <= 1.0
    assert len(res.output.result.confusion_matrix) == 2
    # authoritative tool-computed result surfaced code-side
    assert agent.last_result is not None
    assert agent.last_result.accuracy == res.output.result.accuracy




@pytest.mark.parametrize("declared_count", [0, 100])
def test_compute_analysis_rejects_inconsistent_sample_count(declared_count: int):
    infer = InferResult(
        run_id="count-mismatch",
        num_samples=declared_count,
        num_classes=2,
        predictions=[0, 1],
        true_labels=[0, 1],
    )

    with pytest.raises(ValueError, match=r"InferResult\.num_samples .*InferResult\.predictions length"):
        compute_analysis(infer, ["a", "b"])


@pytest.mark.parametrize("declared_count", [0, 100])
def test_analysis_agent_rejects_inconsistent_count_before_model_call(declared_count: int):
    infer = InferResult(
        run_id="count-mismatch",
        num_samples=declared_count,
        num_classes=2,
        predictions=[0, 1],
        true_labels=[0, 1],
    )
    agent = AnalysisAgent(model=make_scripted_analysis_model())

    with patch.object(agent, "arun", new_callable=AsyncMock) as model_run:
        with pytest.raises(ValueError, match=r"InferResult\.num_samples .*InferResult\.predictions length"):
            asyncio.run(agent.analyze(infer, ["a", "b"]))
        model_run.assert_not_awaited()


@pytest.mark.parametrize(
    ("predictions", "true_labels", "invalid_field"),
    [
        ([-1, 1], [0, 1], "predictions"),
        ([0, 1], [-1, 1], "true_labels"),
        ([2, 1], [0, 1], "predictions"),
        ([0, 1], [2, 1], "true_labels"),
    ],
)
def test_compute_analysis_rejects_invalid_class_indices(
    predictions: list[int], true_labels: list[int], invalid_field: str
):
    result = InferResult(
        run_id="invalid-class-index",
        num_samples=2,
        num_classes=2,
        predictions=predictions,
        true_labels=true_labels,
        backend="test",
    )

    with pytest.raises(ValueError, match=rf"InferResult\.{invalid_field}"):
        compute_analysis(result)


def test_compute_analysis_accepts_valid_class_indices():
    result = InferResult(
        run_id="valid-class-indices",
        num_samples=3,
        num_classes=2,
        predictions=[0, 1, 1],
        true_labels=[0, 0, 1],
        backend="test",
    )

    analysis = compute_analysis(result, ["class_a", "class_b"])

    assert analysis.confusion_matrix == [[1, 1], [0, 1]]
    assert analysis.accuracy == pytest.approx(2 / 3)


def test_compute_analysis_per_class_metrics():
    true_labels = [0, 0, 0, 1, 1, 2]
    predictions = [0, 0, 1, 1, 2, 2]
    names = ["a", "b", "c"]

    result = InferResult(
        run_id="per-class-metrics",
        num_samples=6,
        num_classes=3,
        predictions=predictions,
        true_labels=true_labels,
        backend="test",
    )

    analysis = compute_analysis(result, names)

    assert analysis.confusion_matrix == [
        [2, 1, 0],
        [0, 1, 1],
        [0, 0, 1],
    ]

    assert analysis.per_class == {
        "a": {
            "precision": 1.0,
            "recall": 0.6667,
            "f1": 0.8,
            "support": 3.0,
        },
        "b": {
            "precision": 0.5,
            "recall": 0.5,
            "f1": 0.5,
            "support": 2.0,
        },
        "c": {
            "precision": 0.5,
            "recall": 1.0,
            "f1": 0.6667,
            "support": 1.0,
        },
    }

    macro_precision = sum(
        metrics["precision"] for metrics in analysis.per_class.values()
    ) / len(analysis.per_class)

    macro_recall = sum(
        metrics["recall"] for metrics in analysis.per_class.values()
    ) / len(analysis.per_class)

    macro_f1 = sum(
        metrics["f1"] for metrics in analysis.per_class.values()
    ) / len(analysis.per_class)

    assert round(macro_precision, 4) == 0.6667
    assert round(macro_recall, 4) == 0.7222
    assert round(macro_f1, 4) == 0.6556




@pytest.mark.parametrize(
    ("true_labels", "predictions", "expected"),
    [
        # "c" has no samples and comes last.
        ([0, 0, 1, 1], [0, 0, 1, 0], "b"),
        # "a" has no samples, comes first and ties at recall 0 with "b".
        ([1, 1, 2, 2], [2, 2, 2, 2], "b"),
        # Every class has samples: the first lowest recall is named, as before.
        ([0, 1, 2], [1, 0, 2], "a"),
    ],
    ids=["empty-class-last", "empty-class-first-tied-at-zero", "full-support"],
)
def test_compute_analysis_weakest_class_ignores_classes_without_samples(
    true_labels: list[int], predictions: list[int], expected: str
):
    result = InferResult(
        run_id="weakest-class",
        num_samples=len(true_labels),
        num_classes=3,
        predictions=predictions,
        true_labels=true_labels,
        backend="test",
    )

    analysis = compute_analysis(result, ["a", "b", "c"])

    assert list(analysis.per_class) == ["a", "b", "c"]
    assert analysis.summary.endswith(f"weakest recall on class '{expected}'.")


@pytest.mark.parametrize(
    ("predictions", "true_labels"),
    [
        ([], []),
        ([], [0]),
        ([0], []),
    ],
)
def test_compute_analysis_rejects_empty_inputs(
    predictions: list[int], true_labels: list[int]
):
    result = InferResult(
        run_id="empty",
        num_samples=len(true_labels),
        num_classes=2,
        predictions=predictions,
        true_labels=true_labels,
        backend="test",
    )

    with pytest.raises(ValueError, match="at least one prediction and true label"):
        compute_analysis(result, ["a", "b"])


@pytest.mark.parametrize(
    ("predictions", "true_labels"),
    [
        ([0], [0, 1]),
        ([0, 1], [0]),
        ([0, 1], [0, 1, 0]),
    ],
)
def test_compute_analysis_rejects_mismatched_lengths(
    predictions: list[int], true_labels: list[int]
):
    result = InferResult(
        run_id="mismatch",
        num_samples=len(true_labels),
        num_classes=2,
        predictions=predictions,
        true_labels=true_labels,
        backend="test",
    )

    with pytest.raises(ValueError, match=r"predictions length .* must match .*true_labels length"):
        compute_analysis(result, ["a", "b"])


@pytest.mark.parametrize("bad_names", [[], ["a"], ["a", "b", "c"]])
def test_compute_analysis_rejects_mismatched_class_names(bad_names: list[str]):
    result = InferResult(
        run_id="bad-names",
        num_samples=2,
        num_classes=2,
        predictions=[0, 1],
        true_labels=[0, 1],
        backend="test",
    )

    with pytest.raises(ValueError, match="class_names length"):
        compute_analysis(result, bad_names)


@pytest.mark.parametrize(
    "bad_probs",
    [
        [[0.8, 0.2]],
        [[0.7, 0.2, 0.1], [0.2, 0.7, 0.1]],
        [[], []],
        [[0.8, 0.2], [0.5]],
        [],
    ],
)
def test_compute_analysis_rejects_wrong_probabilities_shape(bad_probs):
    result = InferResult(
        run_id="bad-probs",
        num_samples=2,
        num_classes=2,
        predictions=[0, 1],
        true_labels=[0, 1],
        probabilities=bad_probs,
        backend="test",
    )

    with pytest.raises(ValueError, match=r"InferResult\.probabilities"):
        compute_analysis(result, ["a", "b"])


def test_compute_analysis_rejects_duplicate_class_names():
    result = InferResult(
        run_id="dup-names",
        num_samples=3,
        num_classes=3,
        predictions=[0, 1, 2],
        true_labels=[0, 1, 2],
        backend="test",
    )

    with pytest.raises(ValueError, match="distinct"):
        compute_analysis(result, ["no_sub", "cdm", "cdm"])


@pytest.mark.parametrize(
    ("probabilities", "predictions", "expected_row", "expected_acc"),
    [
        (
            [[float("nan"), float("nan"), float("nan")]] * 6,
            [0] * 6,
            0,
            2 / 6,
        ),
        (
            [
                [1.0, 0.0, 0.0],
                [1.0, 0.0, 0.0],
                [0.0, 1.0, 0.0],
                [0.0, 1.0, 0.0],
                [0.0, 0.0, 1.0],
                [float("nan"), 0.0, 0.0],
            ],
            [0, 0, 1, 1, 2, 0],
            5,
            5 / 6,
        ),
        (
            [
                [1.0, 0.0, 0.0],
                [float("inf"), 0.0, 0.0],
                [0.0, 1.0, 0.0],
                [0.0, 1.0, 0.0],
                [0.0, 0.0, 1.0],
                [0.0, 0.0, float("-inf")],
            ],
            [0, 0, 1, 1, 2, 2],
            1,
            1.0,
        ),
    ],
)
def test_compute_analysis_non_finite_probabilities_sets_macro_auc_none(
    probabilities: list[list[float]],
    predictions: list[int],
    expected_row: int,
    expected_acc: float,
):
    labels = [0, 0, 1, 1, 2, 2]
    names = ["no_sub", "cdm", "axion"]
    result = InferResult(
        run_id="non-finite-probs",
        num_samples=6,
        num_classes=3,
        predictions=predictions,
        probabilities=probabilities,
        true_labels=labels,
        backend="test",
    )

    with pytest.warns(RuntimeWarning, match=rf"first bad row: {expected_row}"):
        analysis = compute_analysis(result, names)

    assert analysis.macro_auc is None
    assert "macro_auc" not in analysis.summary
    assert analysis.accuracy == pytest.approx(expected_acc)
    assert len(analysis.confusion_matrix) == 3
    assert list(analysis.per_class) == names


def test_compute_analysis_valid_finite_probabilities_computes_macro_auc():
    labels = [0, 0, 1, 1, 2, 2]
    names = ["no_sub", "cdm", "axion"]
    probs = [
        [1.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 1.0],
        [0.0, 0.0, 1.0],
    ]
    result = InferResult(
        run_id="valid-probs",
        num_samples=6,
        num_classes=3,
        predictions=labels,
        probabilities=probs,
        true_labels=labels,
        backend="test",
    )

    analysis = compute_analysis(result, names)

    assert analysis.macro_auc == pytest.approx(1.0)
    assert "macro_auc=1.000" in analysis.summary
    assert analysis.accuracy == pytest.approx(1.0)


def test_compute_analysis_rejects_predictions_contradicting_probability_rows():
    result = InferResult(
        run_id="contradictory-probs",
        num_samples=2,
        num_classes=2,
        predictions=[1, 0],
        probabilities=[[0.9, 0.1], [0.1, 0.9]],
        true_labels=[0, 1],
        backend="test",
    )

    with pytest.raises(
        ValueError,
        match=r"InferResult\.predictions\[0\]=1 \('b'\) has probability 0\.1, "
        r"below the row maximum 0\.9",
    ):
        compute_analysis(result, ["a", "b"])


def test_compute_analysis_rejects_reversed_probability_rows_three_classes():
    probabilities = [
        [0.8, 0.1, 0.1],
        [0.1, 0.8, 0.1],
        [0.1, 0.1, 0.8],
    ]
    result = InferResult(
        run_id="reversed-probs",
        num_samples=3,
        num_classes=3,
        predictions=[0, 1, 2],
        probabilities=probabilities[::-1],
        true_labels=[0, 1, 2],
        backend="test",
    )

    with pytest.raises(ValueError, match=r"InferResult\.predictions\[0\]=0"):
        compute_analysis(result, ["a", "b", "c"])


def test_compute_analysis_accepts_tied_probability_maximum():
    for predicted in ([1, 0], [0, 1]):
        result = InferResult(
            run_id="tied-probs",
            num_samples=2,
            num_classes=2,
            predictions=predicted,
            probabilities=[[0.5, 0.5], [0.5, 0.5]],
            true_labels=predicted,
            backend="test",
        )

        analysis = compute_analysis(result, ["a", "b"])

        assert analysis.accuracy == pytest.approx(1.0)
        assert analysis.macro_auc == pytest.approx(0.5)


def test_compute_analysis_non_finite_contradiction_keeps_warning_path():
    # Row 0 contradicts its probabilities and row 1 is non-finite; the
    # existing warning path wins and the new check does not run.
    result = InferResult(
        run_id="non-finite-contradiction",
        num_samples=2,
        num_classes=2,
        predictions=[1, 0],
        probabilities=[[0.9, 0.1], [float("nan"), 0.9]],
        true_labels=[0, 1],
        backend="test",
    )

    with pytest.warns(RuntimeWarning, match="first bad row: 1"):
        analysis = compute_analysis(result, ["a", "b"])

    assert analysis.macro_auc is None
    assert analysis.accuracy == pytest.approx(0.0)


@pytest.mark.parametrize(
    ("probabilities", "message"),
    [
        (
            [[2.0, -1.0], [-0.5, 1.5]],
            r"probabilities row 0 contains values outside",
        ),
        (
            [[0.18, 0.02], [0.02, 0.18]],
            r"probabilities row 0 sums to 0\.200000, expected ~1\.0",
        ),
        (
            [[1.8, 0.2], [0.2, 1.8]],
            r"probabilities row 0 contains values outside",
        ),
        (
            [[0.0, 0.0], [0.0, 0.0]],
            r"probabilities row 0 sums to 0\.000000, expected ~1\.0",
        ),
    ],
)
def test_compute_analysis_rejects_probability_rows_that_are_not_probabilities(
    probabilities, message
):
    result = InferResult(
        run_id="bad-prob-rows",
        num_samples=2,
        num_classes=2,
        predictions=[0, 1],
        probabilities=probabilities,
        true_labels=[0, 1],
        backend="test",
    )
    with pytest.raises(ValueError, match=message):
        compute_analysis(result, ["a", "b"])


def test_compute_analysis_non_finite_row_beside_out_of_range_keeps_warning_path():
    # Row 0 is outside [0, 1] and row 1 is NaN; the existing non-finite
    # warning path wins and the row-validity check does not run.
    result = InferResult(
        run_id="non-finite-beside-out-of-range",
        num_samples=2,
        num_classes=2,
        predictions=[0, 1],
        probabilities=[[2.0, -1.0], [float("nan"), 0.9]],
        true_labels=[0, 1],
        backend="test",
    )

    with pytest.warns(RuntimeWarning, match="first bad row: 1"):
        analysis = compute_analysis(result, ["a", "b"])

    assert analysis.macro_auc is None
    assert analysis.accuracy == pytest.approx(1.0)


def test_compute_analysis_accepts_float32_softmax_rows():
    logits = np.array([[2.0, 0.5, -1.0], [0.1, 1.5, 0.2]], dtype=np.float32)
    shifted = logits - logits.max(axis=1, keepdims=True)
    exp = np.exp(shifted, dtype=np.float32)
    probabilities = (exp / exp.sum(axis=1, keepdims=True)).astype(np.float32)
    result = InferResult(
        run_id="float32-softmax",
        num_samples=2,
        num_classes=3,
        predictions=[0, 1],
        probabilities=probabilities.tolist(),
        true_labels=[0, 1],
        backend="test",
    )

    analysis = compute_analysis(result, ["a", "b", "c"])

    assert analysis.accuracy == pytest.approx(1.0)
    assert analysis.macro_auc == pytest.approx(1.0)


def test_experiment_run_assembly(tmp_path: Path):
    ds, arch, cfg = _make_dataset(tmp_path), _arch(), _cfg()
    tr = CentroidTrainBackend(output_root=str(tmp_path / "m")).train(ds, arch, cfg)
    ir = CentroidInferBackend().infer(tr.weights_path, ds)
    ar = compute_analysis(ir, ds.class_names)
    run = ExperimentRun(
        iteration=0, architecture=arch, training_config=cfg,
        train_result=tr, infer_result=ir, analysis_result=ar,
    )
    state = ExperimentState(hypothesis="can a baseline separate a vs b?", runs=[run])
    assert state.runs[0].analysis_result.accuracy == ar.accuracy
    assert state.runs[0].train_result.weights_path == tr.weights_path


def test_macro_auc_handles_tied_probabilities():
    """Tied pos/neg scores must count 0.5 (average ranks), not win outright."""
    y = np.array([0, 0, 1, 1])
    probs = np.array([
        [0.5, 0.4, 0.1],
        [0.4, 0.5, 0.1],
        [0.5, 0.3, 0.2],
        [0.3, 0.6, 0.1],
    ])
    # class 0 pairs (pos {0.5,0.4} vs neg {0.5,0.3}): 0.5,1,0,1 -> 0.625
    # class 1 pairs (pos {0.3,0.6} vs neg {0.4,0.5}): 0,0,1,1  -> 0.5
    macro = _macro_auc(probs, y, 3)
    assert macro is not None and abs(macro - (0.625 + 0.5) / 2) < 1e-12


@pytest.mark.parametrize("n", [4, 8, 20])
def test_macro_auc_matches_bruteforce_pairwise(n: int):
    """Compare rank-based AUC to pairwise AUC on tie-heavy probabilities."""
    rng = np.random.default_rng(n)
    # Cycle through labels so every class has both positive and negative samples.
    y = np.arange(n) % 3
    rng.shuffle(y)

    # Repeated valid probability vectors create exact ties in each score column.
    templates = np.array(
        [
            [0.8, 0.1, 0.1],
            [0.1, 0.8, 0.1],
            [0.1, 0.1, 0.8],
            [0.4, 0.4, 0.2],
            [0.4, 0.2, 0.4],
            [0.2, 0.4, 0.4],
            [1 / 3, 1 / 3, 1 / 3],
            [0.6, 0.2, 0.2],
            [0.2, 0.6, 0.2],
            [0.2, 0.2, 0.6],
        ],
        dtype=np.float64,
    )
    probs = templates[rng.integers(0, len(templates), size=n)]

    expected = []
    tie_pairs = 0
    for c in range(3):
        pos = y == c
        if not pos.any() or pos.all():
            continue
        p_pos, p_neg = probs[pos, c], probs[~pos, c]
        wins = (p_pos[:, None] > p_neg[None, :]).sum()
        ties = (p_pos[:, None] == p_neg[None, :]).sum()
        tie_pairs += int(ties)
        expected.append((wins + 0.5 * ties) / (len(p_pos) * len(p_neg)))

    assert len(expected) == 3
    assert tie_pairs > 0, "the generated data must contain cross-class score ties"
    actual = _macro_auc(probs, y, 3)
    assert actual is not None
    assert abs(actual - float(np.mean(expected))) < 1e-12


def test_backend_selectors():
    assert get_train_backend("mock").name == "mock"
    assert get_train_backend("auto").name == "centroid"
    assert get_infer_backend("mock").name == "mock"
    assert get_infer_backend("auto").name == "centroid"
    with pytest.raises(ValueError):
        get_train_backend("nope")
    with pytest.raises(ValueError):
        get_infer_backend("nope")


def test_centroid_infer_checks_class_order(tmp_path: Path):
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    rng = np.random.default_rng(0)
    for c, name in enumerate(["no_sub", "cdm", "axion"]):
        for i in range(6):
            img = rng.normal(size=(16, 16)) * 0.1
            img[c * 5 : c * 5 + 5, :] += 3.0
            np.save(data_dir / f"{name}_{i:04d}.npy", img)

    train_ref = DatasetRef(root=str(data_dir), class_names=["no_sub", "cdm", "axion"], image_shape=(16, 16))
    swapped = DatasetRef(root=str(data_dir), class_names=["cdm", "no_sub", "axion"], image_shape=(16, 16))
    arch = ArchitectureSpec(
        name="centroid_test", family=ArchFamily.CNN, input_shape=(16, 16),
        num_classes=3, depths=[1, 1], widths=[8, 8],
    )
    cfg = TrainingConfig(loss="cross_entropy", epochs=1, batch_size=6)
    trained = get_train_backend("centroid", output_root=str(tmp_path / "models")).train(train_ref, arch, cfg)

    infer = get_infer_backend("centroid")
    assert infer.infer(trained.weights_path, train_ref).num_samples == 18

    with pytest.raises(ValueError, match="class_names"):
        infer.infer(trained.weights_path, swapped)

    # Legacy checkpoints without class_names still load.
    legacy_path = str(tmp_path / "legacy.npz")
    old = np.load(trained.weights_path)
    np.savez(legacy_path, centroids=old["centroids"], mean=old["mean"], std=old["std"])
    assert infer.infer(legacy_path, train_ref).num_samples == 18


def test_centroid_infer_stabilizes_probabilities_per_sample(tmp_path: Path):
    weights = tmp_path / "centroids.npz"
    np.savez(
        weights, centroids=np.array([[0.0], [1.0]]), mean=np.zeros(1), std=np.ones(1),
        class_names=["no_sub", "cdm"], image_shape=(1, 1),
    )
    np.save(tmp_path / "no_sub_0.npy", np.array([[-1000.0]]))
    np.save(tmp_path / "cdm_0.npy", np.array([[2001.0]]))
    dataset = DatasetRef(root=str(tmp_path), class_names=["no_sub", "cdm"], image_shape=(1, 1))

    # Distances are (1000, 1001) and (2001, 2000). A single global shift
    # still underflows both exponentials for the second sample.
    result = CentroidInferBackend().infer(str(weights), dataset)
    p = 1 / (1 + np.exp(-1.0))
    assert result.predictions == [0, 1]
    np.testing.assert_allclose(result.probabilities, [[p, 1 - p], [1 - p, p]])


def test_centroid_infer_checks_image_shape(tmp_path: Path):
    rng = np.random.default_rng(0)

    def _make_dataset(name: str, shape: tuple[int, int]) -> DatasetRef:
        data_dir = tmp_path / name
        data_dir.mkdir()
        for c, cls in enumerate(["no_sub", "cdm"]):
            for i in range(3):
                img = rng.normal(size=shape) * 0.1 + (c * 5.0)
                np.save(data_dir / f"{cls}_{i:04d}.npy", img)
        return DatasetRef(root=str(data_dir), class_names=["no_sub", "cdm"], image_shape=shape)

    train_ref = _make_dataset("train_8x8", (8, 8))
    val_match = _make_dataset("val_8x8", (8, 8))
    val_diff_pixels = _make_dataset("val_6x6", (6, 6))
    val_same_pixels = _make_dataset("val_4x16", (4, 16))

    arch = ArchitectureSpec(
        name="centroid_shape_test", family=ArchFamily.CNN, input_shape=(8, 8),
        num_classes=2, depths=[1, 1], widths=[8, 8],
    )
    cfg = TrainingConfig(loss="cross_entropy", epochs=1, batch_size=6)
    trained = get_train_backend("centroid", output_root=str(tmp_path / "models")).train(train_ref, arch, cfg)
    infer = get_infer_backend("centroid")

    # Matching shape produces the expected predictions.
    matched = infer.infer(trained.weights_path, val_match)
    assert matched.num_samples == 6
    assert matched.predictions == [0, 0, 0, 1, 1, 1]

    # Different pixel count raises ValueError naming both shapes.
    with pytest.raises(ValueError, match=r"\(6, 6\).*\(8, 8\)"):
        infer.infer(trained.weights_path, val_diff_pixels)

    # Same pixel count (64) in another shape also raises ValueError naming both shapes.
    with pytest.raises(ValueError, match=r"\(4, 16\).*\(8, 8\)"):
        infer.infer(trained.weights_path, val_same_pixels)

    # Legacy checkpoint without image_shape works on matching size and rejects different size.
    legacy_path = str(tmp_path / "legacy_no_shape.npz")
    with np.load(trained.weights_path) as old:
        np.savez(legacy_path, centroids=old["centroids"], mean=old["mean"], std=old["std"])

    legacy_matched = infer.infer(legacy_path, val_match)
    assert legacy_matched.predictions == matched.predictions

    with pytest.raises(ValueError, match=r"\(6, 6\).*64"):
        infer.infer(legacy_path, val_diff_pixels)


def test_compute_analysis_weakest_class_uses_unrounded_recall():
    result = InferResult(
        run_id="recall-rounding",
        num_samples=401,
        num_classes=2,
        true_labels=[0] * 201 + [1] * 200,
        predictions=[0] * 200 + [1] + [0] + [1] * 199,
    )

    analysis = compute_analysis(result, ["cdm", "axion"])

    assert analysis.per_class["cdm"]["recall"] == 0.995
    assert analysis.per_class["axion"]["recall"] == 0.995
    assert analysis.summary.endswith(
        "weakest recall on class 'axion'."
    )


def test_load_images_names_the_truncated_second_file(tmp_path: Path):
    np.save(tmp_path / "cdm_0.npy", np.zeros((4, 4), dtype=np.float32))
    bad_file = tmp_path / "cdm_1.npy"
    np.save(bad_file, np.zeros((4, 4), dtype=np.float32))
    bad_file.write_bytes(bad_file.read_bytes()[:-10])

    ref = _ref(root=str(tmp_path), class_names=["cdm"], image_shape=(4, 4), num_samples=2)
    with pytest.raises(ValueError, match=bad_file.name):
        _load_images(ref)


def test_centroid_pipeline_handles_axion_object_arrays(tmp_path: Path):
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    rng = np.random.default_rng(42)

    axion_images = []
    for i in range(4):
        img = rng.normal(loc=1.0, scale=0.1, size=(16, 16)).astype(np.float32)
        axion_images.append(img)
        packed = np.empty(2, dtype=object)
        packed[:] = [img, 1e-23]
        np.save(data_dir / f"axion_{i:04d}.npy", packed, allow_pickle=True)

    cdm_images = []
    for i in range(4):
        img = rng.normal(loc=0.0, scale=0.1, size=(16, 16)).astype(np.float32)
        cdm_images.append(img)
        np.save(data_dir / f"cdm_{i:04d}.npy", img)

    ref = build_dataset_ref(str(data_dir), ["axion", "cdm"])
    assert ref.image_shape == (16, 16)
    assert ref.num_samples == 8

    x, y = load_dataset(ref)
    assert x.shape == (8, 256)
    assert x.dtype == np.float64
    assert y.tolist() == [0, 0, 0, 0, 1, 1, 1, 1]
    assert np.allclose(x[0], axion_images[0].astype(np.float64).ravel())
    assert np.allclose(x[4], cdm_images[0].astype(np.float64).ravel())

    arch = ArchitectureSpec(
        name="centroid_axion_test",
        family=ArchFamily.CNN,
        input_shape=(16, 16),
        num_classes=2,
        depths=[1, 1],
        widths=[8, 8],
    )
    cfg = TrainingConfig(loss="cross_entropy", epochs=1, batch_size=4)
    trained = CentroidTrainBackend(output_root=str(tmp_path / "models")).train(ref, arch, cfg)
    inferred = CentroidInferBackend().infer(trained.weights_path, ref)
    assert inferred.num_samples == 8
    assert len(inferred.probabilities) == 8
