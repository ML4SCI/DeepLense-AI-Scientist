"""``load_npy`` must read the official axion files and refuse a file that runs code."""

from __future__ import annotations

import pickle
import shutil
from pathlib import Path

import numpy as np
import pytest

from dlens.schemas._downstream import DatasetRef
from dlens.tools._npy import load_npy
from dlens.tools._training import build_dataset_ref

_IMAGE = np.arange(256, dtype=np.float64).reshape(16, 16)
_DATA = Path(__file__).parent / "data"
_WRITTEN_BY_NUMPY_1_26 = ["axion_python_float_numpy126.npy", "axion_np_float64_numpy126.npy"]


def _axion(path: Path, mass: object) -> Path:
    packed = np.empty(2, dtype=object)
    packed[:] = [_IMAGE, mass]
    np.save(path, packed)
    return path


class _Payload:
    """Unpickling this calls ``Path(marker).write_text("ran")``."""

    def __init__(self, marker: Path) -> None:
        self.marker = marker

    def __reduce__(self):
        return (Path(self.marker).write_text, ("ran",))


def _crafted(path: Path, marker: Path) -> Path:
    packed = np.empty(2, dtype=object)
    packed[:] = [_IMAGE, _Payload(marker)]
    np.save(path, packed, allow_pickle=True)
    return path


@pytest.mark.parametrize("mass", [1e-23, np.float64(1e-23)])
def test_an_axion_file_still_loads(tmp_path, mass):
    loaded = load_npy(str(_axion(tmp_path / "axion_0.npy", mass)))
    assert loaded.dtype == object
    assert np.array_equal(loaded[0], _IMAGE)
    assert float(loaded[1]) == pytest.approx(1e-23)


def test_a_plain_numeric_file_loads_unchanged(tmp_path):
    np.save(tmp_path / "cdm_0.npy", _IMAGE)
    assert np.array_equal(load_npy(str(tmp_path / "cdm_0.npy")), _IMAGE)


def test_a_crafted_file_raises_without_running_its_payload(tmp_path):
    marker = tmp_path / "ran.txt"
    path = _crafted(tmp_path / "axion_0.npy", marker)
    with pytest.raises(ValueError, match="refusing to load") as exc_info:
        load_npy(str(path))
    assert str(exc_info.value).count(path.name) == 1
    assert not marker.exists()


def test_a_pickle_that_is_not_an_array_is_refused(tmp_path):
    # An object-array header followed by a pickle of something else.
    path = tmp_path / "axion_0.npy"
    np.save(path, np.empty(1, dtype=object), allow_pickle=True)
    header_end = path.read_bytes().index(b"\n") + 1
    path.write_bytes(path.read_bytes()[:header_end] + pickle.dumps({"a": 1}))
    with pytest.raises(TypeError, match="not a NumPy array"):
        load_npy(str(path))


def test_the_torch_loader_refuses_a_crafted_file_in_a_dataset_folder(tmp_path):
    pytest.importorskip("torch")
    from dlens.tools._torch_backends import _load_images

    marker = tmp_path / "ran.txt"
    np.save(tmp_path / "cdm_0.npy", _IMAGE)
    _crafted(tmp_path / "axion_0.npy", marker)
    ref = DatasetRef(root=str(tmp_path), class_names=["cdm", "axion"], image_shape=(16, 16))
    with pytest.raises(ValueError, match="refusing to load"):
        _load_images(ref)
    assert not marker.exists()


def test_the_torch_loader_reads_axion_and_plain_files_together(tmp_path):
    pytest.importorskip("torch")
    from dlens.tools._torch_backends import _load_images

    np.save(tmp_path / "cdm_0.npy", _IMAGE)
    _axion(tmp_path / "axion_0.npy", 1e-23)
    ref = DatasetRef(root=str(tmp_path), class_names=["cdm", "axion"], image_shape=(16, 16))
    x, y = _load_images(ref)
    assert x.shape == (2, 1, 16, 16) and y.tolist() == [0, 1]


@pytest.mark.parametrize("name", _WRITTEN_BY_NUMPY_1_26)
def test_an_axion_file_written_by_numpy_1_26_loads(name):
    path = _DATA / name
    assert b"numpy.core.multiarray" in path.read_bytes()  # the NumPy 1.x module name, not numpy._core
    loaded = load_npy(str(path))
    assert loaded.dtype == object
    assert np.array_equal(loaded[0], _IMAGE)
    assert float(loaded[1]) == pytest.approx(1e-23)


@pytest.mark.parametrize("name", _WRITTEN_BY_NUMPY_1_26)
def test_the_torch_loader_reads_an_axion_file_written_by_numpy_1_26(tmp_path, name):
    pytest.importorskip("torch")
    from dlens.tools._torch_backends import _load_images

    np.save(tmp_path / "cdm_0.npy", _IMAGE)
    shutil.copy(_DATA / name, tmp_path / "axion_0.npy")
    ref = DatasetRef(root=str(tmp_path), class_names=["cdm", "axion"], image_shape=(16, 16))
    x, y = _load_images(ref)
    assert x.shape == (2, 1, 16, 16) and y.tolist() == [0, 1]


@pytest.mark.parametrize("name", _WRITTEN_BY_NUMPY_1_26)
@pytest.mark.parametrize("classes", [["axion", "cdm"], ["cdm", "axion"]])
def test_build_dataset_ref_takes_the_image_shape_from_an_axion_file(tmp_path, name, classes):
    # #395: with axion first, the shape was read with a plain np.load, which refuses object arrays.
    np.save(tmp_path / "cdm_0.npy", _IMAGE)
    shutil.copy(_DATA / name, tmp_path / "axion_0.npy")
    ref = build_dataset_ref(str(tmp_path), classes)
    assert ref.image_shape == (16, 16) and ref.num_samples == 2


def test_build_dataset_ref_refuses_a_crafted_first_file_without_running_its_payload(tmp_path):
    marker = tmp_path / "ran.txt"
    np.save(tmp_path / "cdm_0.npy", _IMAGE)
    _crafted(tmp_path / "axion_0.npy", marker)
    with pytest.raises(ValueError, match="refusing to load"):
        build_dataset_ref(str(tmp_path), ["axion", "cdm"])
    assert not marker.exists()


def test_a_truncated_numeric_file_names_the_file(tmp_path):
    path = tmp_path / "cdm_truncated.npy"
    np.save(path, _IMAGE)
    path.write_bytes(path.read_bytes()[:-10])
    with pytest.raises(ValueError, match=path.name):
        load_npy(str(path))


def test_an_empty_file_names_the_file(tmp_path):
    path = tmp_path / "empty.npy"
    path.write_bytes(b"")
    with pytest.raises(ValueError, match=path.name):
        load_npy(str(path))


def test_a_non_npy_file_names_the_file(tmp_path):
    path = tmp_path / "not_an_array.npy"
    path.write_bytes(b"not an npy file")
    with pytest.raises(ValueError, match=path.name):
        load_npy(str(path))


def test_an_axion_file_cut_after_its_header_names_the_file(tmp_path):
    path = _axion(tmp_path / "axion_truncated.npy", 1e-23)
    header_end = path.read_bytes().index(b"\n") + 1
    path.write_bytes(path.read_bytes()[:header_end])
    with pytest.raises(ValueError, match=path.name):
        load_npy(str(path))
