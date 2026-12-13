"""Offline parametrized DatasetRef discovery checks across all runner scripts."""

import importlib.util
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]

SCRIPTS = [
    ("scripts/run_ai_scientist.py", "_ref"),
    ("scripts/run_experiment_loop.py", "_ref"),
    ("scripts/run_multi_seed.py", "dataset_ref"),
    ("scripts/run_budget_validity.py", "_ref"),
    ("scripts/run_paper_experiment.py", "_ref"),
    ("scripts/finish_broader_search.py", "_ref"),
    ("scripts/run_search_validity.py", "_ref"),
    ("scripts/run_classification.py", "_ref"),
]


def _load_ref_fn(rel_path: str, fn_name: str):
    path = REPO_ROOT / rel_path
    spec = importlib.util.spec_from_file_location(path.stem, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return getattr(module, fn_name)


def _write_image(path: Path, value: float, shape: tuple[int, int]) -> None:
    np.save(path, np.full(shape, value, dtype=np.float32))


@pytest.mark.parametrize("rel_path,fn_name", SCRIPTS, ids=[p for p, _ in SCRIPTS])
def test_script_ref_handles_prefixes_and_own_shape(tmp_path, rel_path, fn_name):
    build_ref = _load_ref_fn(rel_path, fn_name)
    _write_image(tmp_path / "a_z.npy", 10, (2, 3))
    _write_image(tmp_path / "a_b_0.npy", 20, (4, 5))

    ref = build_ref(str(tmp_path), ["a", "a_b"])
    assert ref.num_samples == 2
    assert ref.image_shape == (2, 3)
    assert ref.class_names == ["a", "a_b"]
    assert ref.root == str(tmp_path)


@pytest.mark.parametrize("rel_path,fn_name", SCRIPTS, ids=[p for p, _ in SCRIPTS])
def test_script_ref_literal_brackets_ignore_sibling(tmp_path, rel_path, fn_name):
    build_ref = _load_ref_fn(rel_path, fn_name)
    root = tmp_path / "raw[1]"
    root.mkdir()
    _write_image(root / "a[1]_image.npy", 10, (2, 3))
    _write_image(root / "b_image.npy", 20, (4, 5))

    sibling = tmp_path / "raw1"
    sibling.mkdir()
    _write_image(sibling / "a1_image.npy", 99, (9, 9))

    ref = build_ref(str(root), ["a[1]", "b"])
    assert ref.num_samples == 2
    assert ref.image_shape == (2, 3)
    assert ref.class_names == ["a[1]", "b"]


@pytest.mark.parametrize("rel_path,fn_name", SCRIPTS, ids=[p for p, _ in SCRIPTS])
def test_script_ref_raises_value_error_on_missing_class_files(tmp_path, rel_path, fn_name):
    build_ref = _load_ref_fn(rel_path, fn_name)
    _write_image(tmp_path / "a_b_0.npy", 20, (4, 5))

    with pytest.raises(ValueError) as exc_info:
        build_ref(str(tmp_path), ["a", "a_b"])
    msg = str(exc_info.value)
    assert tmp_path.name in msg
    assert "a" in msg
    assert "a_b" in msg
