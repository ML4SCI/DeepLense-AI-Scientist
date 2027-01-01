"""Offline tests for the checks that stop a bad Model I evaluation before it starts (#1206)."""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pytest

from scripts import eval_model1_distribution_shift as ev

PER_CLASS = 2


@pytest.fixture
def train_dir(tmp_path: Path) -> Path:
    """A tiny training folder that passes every check."""
    root = tmp_path / "train"
    root.mkdir()
    rng = np.random.default_rng(0)
    for label in ev.CLASSES:
        for i in range(PER_CLASS):
            np.save(root / f"{label}_{i}.npy", rng.random(ev.IMAGE_SHAPE, dtype=np.float32))
    return root


def _keep(root: Path) -> None:
    pass


def _remove_image(root: Path) -> None:
    (root / "cdm_1.npy").unlink()


def _save_as_float64(root: Path) -> None:
    path = root / "cdm_1.npy"
    np.save(path, np.load(path).astype(np.float64))


def _add_nan_pixel(root: Path) -> None:
    path = root / "cdm_1.npy"
    image = np.load(path)
    image[0, 0] = np.nan
    np.save(path, image)


def _reuse_axion_image(root: Path) -> None:
    np.save(root / "cdm_1.npy", np.load(root / "axion_0.npy"))


def test_good_train_dir_is_accepted(train_dir):
    info = ev.load_and_verify_train_dir(train_dir, set(), expected_per_class=PER_CLASS)
    assert info["counts"] == dict.fromkeys(ev.CLASSES, PER_CLASS)
    assert info["num_samples"] == PER_CLASS * len(ev.CLASSES)


@pytest.mark.parametrize(
    ("break_folder", "expected_per_class", "message"),
    [
        # None, or the images-per-class check would refuse this folder too.
        pytest.param(_remove_image, None, "Unbalanced training classes", id="unbalanced"),
        pytest.param(_keep, 600, "Expected 600 training images per class", id="per-class-count"),
        pytest.param(
            _save_as_float64,
            PER_CLASS,
            f"cdm_1.npy: expected float32 {ev.IMAGE_SHAPE}, got float64",
            id="dtype",
        ),
        pytest.param(
            _add_nan_pixel, PER_CLASS, "cdm_1.npy: contains non-finite pixels", id="nan-pixel"
        ),
        pytest.param(
            _reuse_axion_image, PER_CLASS, "Duplicate training image content hash", id="duplicate"
        ),
    ],
)
def test_bad_train_dir_is_refused(train_dir, break_folder, expected_per_class, message):
    break_folder(train_dir)
    with pytest.raises(ValueError, match=re.escape(message)):
        ev.load_and_verify_train_dir(train_dir, set(), expected_per_class=expected_per_class)


class _Started(Exception):
    """All checks passed: the script would start its work now."""


@pytest.fixture
def start(tmp_path, monkeypatch):
    """Run ``main()`` with extra flags, but stop it before it does any work."""

    def stop(*args, **kwargs):
        raise _Started

    monkeypatch.setattr(ev, "run_evaluation", stop)
    monkeypatch.setattr(ev, "recalculate_metrics", stop)

    def run(*flags: str) -> int:
        return ev.main([
            str(tmp_path / "out"),
            "--train-dir", str(tmp_path / "train"),
            "--benchmark-dir", str(tmp_path / "bench"),
            "--device", "cpu",
            *flags,
        ])

    return run


def test_good_flags_pass_all_checks(start):
    # The smallest values that each check still allows.
    with pytest.raises(_Started):
        start(
            "--epochs", "1",
            "--expected-groups", "1",
            "--expected-train-per-class", "1",
            "--n-boot", "1",
            "--bootstrap-seed", "0",
        )


@pytest.mark.parametrize(
    ("flags", "message"),
    [
        (["--recalculate-only"], "Refusing incomplete run"),
        (["--epochs", "0"], "--epochs must be >= 1, got 0"),
        (["--expected-groups", "0"], "--expected-groups must be >= 1, got 0"),
        (["--expected-train-per-class", "0"], "--expected-train-per-class must be >= 1, got 0"),
        (["--n-boot", "0"], "--n-boot must be >= 1, got 0"),
        (["--bootstrap-seed", "-1"], "--bootstrap-seed must be >= 0, got -1"),
    ],
    ids=[
        "incomplete-run",
        "epochs",
        "expected-groups",
        "expected-train-per-class",
        "n-boot",
        "bootstrap-seed",
    ],
)
def test_bad_flags_are_refused(start, tmp_path, flags, message):
    # A run that was stopped halfway leaves this marker; only --recalculate-only reads it.
    (tmp_path / "out").mkdir()
    (tmp_path / "out" / "INCOMPLETE").touch()
    with pytest.raises(ValueError, match=re.escape(message)):
        start(*flags)
