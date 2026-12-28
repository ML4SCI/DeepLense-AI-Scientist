
"""Home-directory expansion regressions for nine CLI path flags (#1020)."""

from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from dlens.tools import _torch_backends
from scripts import (
    finish_broader_search,
    run_ai_scientist,
    run_classification,
    run_paper_experiment,
)


class _ReachedRef(Exception):
    """Stop execution after startup validation reaches dataset loading."""


class _ReachedBackend(Exception):
    """Stop execution after the paper runner validates --test-root."""


class _ReachedOutput(Exception):
    """Stop execution after finish_broader_search creates its output parent."""


@pytest.fixture
def home_and_cwd(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    home = tmp_path / "home"
    cwd = tmp_path / "work"
    home.mkdir()
    cwd.mkdir()

    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("USERPROFILE", str(home))
    monkeypatch.chdir(cwd)
    return home, cwd


def _make_dataset(root: Path, *splits: str) -> None:
    for split in splits:
        directory = root / split
        directory.mkdir(parents=True)
        for name in ("no_sub", "cdm", "axion"):
            np.save(directory / f"{name}_0.npy", np.zeros((150, 150), dtype="float32"))


def _stop_at_ref(*args, **kwargs):
    raise _ReachedRef


def _dataset_ref(root: Path):
    from dlens.schemas._downstream import DatasetRef

    return DatasetRef(
        root=str(root),
        class_names=["no_sub", "cdm", "axion"],
        image_shape=(150, 150),
        num_samples=3,
    )


@pytest.mark.parametrize(
    "module, flag, needs_test_root",
    [
        (run_classification, "--data-root", False),
        (run_ai_scientist, "--data-root", False),
        (run_paper_experiment, "--data-root", True),
    ],
    ids=["classification-data-root", "ai-scientist-data-root", "paper-data-root"],
)
def test_runner_expands_data_root(
    home_and_cwd, monkeypatch, module, flag, needs_test_root
):
    home, _ = home_and_cwd
    data_root = home / "data"
    _make_dataset(data_root, "train", "val")
    test_root = home / "test"
    if needs_test_root:
        _make_dataset(test_root, "test")

    monkeypatch.setattr(module, "_ref", _stop_at_ref)
    argv = [Path(module.__file__).name, flag, "~/data"]
    if needs_test_root:
        argv.extend(["--test-root", str(test_root)])
    monkeypatch.setattr(sys, "argv", argv)

    with pytest.raises(_ReachedRef):
        asyncio.run(module.main())


@pytest.mark.parametrize(
    "module, extra_args",
    [
        (run_classification, []),
        (run_ai_scientist, []),
        (run_paper_experiment, ["--test-root", "~/test"]),
    ],
    ids=["classification-out-json", "ai-scientist-out-json", "paper-out-json"],
)
def test_runner_expands_out_json(home_and_cwd, monkeypatch, module, extra_args):
    home, cwd = home_and_cwd
    data_root = home / "data"
    _make_dataset(data_root, "train", "val", "test")

    monkeypatch.setattr(module, "_ref", _stop_at_ref)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            Path(module.__file__).name,
            "--data-root", str(data_root),
            *extra_args,
            "--out-json", "~/results/run.json",
        ],
    )

    with pytest.raises(_ReachedRef):
        asyncio.run(module.main())

    assert (home / "results").is_dir()
    assert list(cwd.iterdir()) == []


def test_paper_experiment_expands_test_root(home_and_cwd, monkeypatch):
    home, cwd = home_and_cwd
    data_root = home / "data"
    _make_dataset(data_root, "train", "val")
    _make_dataset(home / "test", "test")

    dataset = _dataset_ref(data_root)
    monkeypatch.setattr(run_paper_experiment, "_ref", lambda *args: dataset)
    monkeypatch.setattr(
        run_paper_experiment, "build_llm",
        lambda: SimpleNamespace(model_name="gpt-5.2"),
    )
    monkeypatch.setattr(
        run_paper_experiment, "_llm_model_id", lambda: "gpt-5.2"
    )
    monkeypatch.setattr(
        run_paper_experiment,
        "ArchitectureGenerator",
        lambda **kwargs: (_ for _ in ()).throw(_ReachedBackend()),
    )

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "run_paper_experiment.py",
            "--data-root", str(data_root),
            "--test-root", "~/test",
        ],
    )

    with pytest.raises(_ReachedBackend):
        asyncio.run(run_paper_experiment.main())

    assert list(cwd.iterdir()) == []


def test_finish_broader_search_expands_round3_json(home_and_cwd, monkeypatch):
    home, cwd = home_and_cwd
    data_root = home / "data"
    _make_dataset(data_root, "train", "val")
    (home / "round3.json").write_text("{", encoding="utf-8")

    dataset = _dataset_ref(data_root)
    monkeypatch.setattr(finish_broader_search, "_ref", lambda *args: dataset)
    monkeypatch.setattr(
        _torch_backends, "TorchTrainBackend", lambda **kwargs: object()
    )
    monkeypatch.setattr(_torch_backends, "TorchInferBackend", lambda: object())
    monkeypatch.setattr(
        finish_broader_search, "_spec",
        lambda *args: SimpleNamespace(name="stub"),
    )
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "finish_broader_search.py",
            "--stage", "tune",
            "--data-root", str(data_root),
            "--test-root", str(home / "test"),
            "--round3-json", "~/round3.json",
            "--out", str(home / "output.json"),
        ],
    )
    (home / "test").mkdir()

    with pytest.raises(json.JSONDecodeError):
        asyncio.run(finish_broader_search.main())

    assert list(cwd.iterdir()) == []


def test_finish_broader_search_expands_out(home_and_cwd, monkeypatch):
    home, cwd = home_and_cwd
    data_root = home / "data"
    _make_dataset(data_root, "train", "val")

    dataset = _dataset_ref(data_root)
    monkeypatch.setattr(finish_broader_search, "_ref", lambda *args: dataset)
    monkeypatch.setattr(
        _torch_backends, "TorchTrainBackend",
        lambda **kwargs: object(),
    )
    monkeypatch.setattr(
        _torch_backends, "TorchInferBackend",
        lambda: object(),
    )
    monkeypatch.setattr(
        finish_broader_search,
        "_spec",
        lambda *args, **kwargs: (_ for _ in ()).throw(_ReachedOutput()),
    )

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "finish_broader_search.py",
            "--stage", "round3",
            "--data-root", str(data_root),
            "--out", "~/results/round3.json",
        ],
    )

    with pytest.raises(_ReachedOutput):
        asyncio.run(finish_broader_search.main())

    assert (home / "results").is_dir()
    assert list(cwd.iterdir()) == []
