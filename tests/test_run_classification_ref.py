"""Offline discovery checks for the classification runner's DatasetRef builder."""

import importlib.util
from pathlib import Path

import numpy as np

SCRIPT = Path(__file__).resolve().parents[1] / "scripts/run_classification.py"
SPEC = importlib.util.spec_from_file_location("run_classification", SCRIPT)
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


def image(path, value, shape):
    np.save(path, np.full(shape, value, dtype=np.float32))


def test_ref_counts_each_overlapping_class_once_and_uses_own_shape(tmp_path):
    image(tmp_path / "a_z.npy", 10, (2, 3))
    image(tmp_path / "a_b_0.npy", 20, (4, 5))
    ref = MODULE._ref(str(tmp_path), ["a", "a_b"])
    assert ref.num_samples == 2
    assert ref.image_shape == (2, 3)
    assert ref.class_names == ["a", "a_b"]
    assert ref.root == str(tmp_path)


def test_ref_literal_bracketed_root_and_class_ignores_sibling(tmp_path):
    root = tmp_path / "raw[1]"
    root.mkdir()
    image(root / "a[1]_image.npy", 10, (2, 3))
    image(root / "b_image.npy", 20, (4, 5))
    sibling = tmp_path / "raw1"
    sibling.mkdir()
    image(sibling / "a1_image.npy", 99, (9, 9))
    ref = MODULE._ref(str(root), ["a[1]", "b"])
    assert ref.num_samples == 2
    assert ref.image_shape == (2, 3)
    assert ref.class_names == ["a[1]", "b"]


def test_ref_skips_prefix_only_match_for_first_class_shape(tmp_path):
    image(tmp_path / "a_b_0.npy", 20, (4, 5))
    ref = MODULE._ref(str(tmp_path), ["a", "a_b"])
    assert ref.num_samples == 1
    assert ref.image_shape == (4, 5)
