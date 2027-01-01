"""Regression tests for ``~`` expansion on standalone script path flags (#1062)."""

from __future__ import annotations

import asyncio
import importlib
import json
import sys
from pathlib import Path

import numpy as np
import pytest


class _StopEarly(RuntimeError):
    """Sentinel raised by stubbed expensive steps."""


def _raise_stop(*_args, **_kwargs):
    raise _StopEarly("stopped before expensive work")


@pytest.fixture
def home_and_cwd(monkeypatch, tmp_path):
    """Temporary home and working directories, so nothing touches the real ones."""
    home, cwd = tmp_path / "home", tmp_path / "work"
    home.mkdir()
    cwd.mkdir()
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("USERPROFILE", str(home))
    monkeypatch.chdir(cwd)
    return home, cwd


def _write_probabilities(path: Path) -> None:
    path.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "dataset": {"class_names": ["a", "b"], "num_classes": 2, "split": "val"},
                "probabilities": [[0.9, 0.1], [0.2, 0.8]],
                "true_labels": [0, 1],
            }
        ),
        encoding="utf-8",
    )


def _import_script(module_name: str):
    scripts_dir = str(Path(__file__).resolve().parents[1] / "scripts")
    if scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)
    return importlib.import_module(module_name)


def test_run_calibration_probabilities_json_expands_home(home_and_cwd, tmp_path):
    home, cwd = home_and_cwd
    mod = _import_script("run_calibration")
    _write_probabilities(home / "probs.json")
    out_file = tmp_path / "report.json"

    rc = mod.main(["--probabilities-json", "~/probs.json", "--out", str(out_file)])

    assert rc == 0
    assert out_file.is_file()
    assert list(cwd.iterdir()) == []


def test_run_calibration_out_expands_home(home_and_cwd, tmp_path):
    home, cwd = home_and_cwd
    mod = _import_script("run_calibration")
    probs = tmp_path / "probs.json"
    _write_probabilities(probs)

    rc = mod.main(["--probabilities-json", str(probs), "--out", "~/cal_out/report.json"])

    assert rc == 0
    assert (home / "cal_out" / "report.json").is_file()
    assert list(cwd.iterdir()) == []


def test_run_saliency_checkpoint_expands_home(home_and_cwd):
    home, cwd = home_and_cwd
    mod = _import_script("run_saliency")

    args = mod.parse_args(
        ["--checkpoint", "~/ckpt.pt", "--manifest", "manifest.json", "--output", "out"]
    )

    assert args.checkpoint == home / "ckpt.pt"
    assert list(cwd.iterdir()) == []


def test_run_saliency_manifest_expands_home(home_and_cwd):
    home, cwd = home_and_cwd
    mod = _import_script("run_saliency")

    args = mod.parse_args(
        ["--checkpoint", "ckpt.pt", "--manifest", "~/manifest.json", "--output", "out"]
    )

    assert args.manifest == home / "manifest.json"
    assert list(cwd.iterdir()) == []


def test_run_saliency_image_dir_expands_home(home_and_cwd):
    home, cwd = home_and_cwd
    mod = _import_script("run_saliency")

    args = mod.parse_args(
        [
            "--checkpoint",
            "ckpt.pt",
            "--image-dir",
            "~/images",
            "--ring-radius-arcsec",
            "1.0",
            "--output",
            "out",
        ]
    )

    assert args.image_dir == home / "images"
    assert list(cwd.iterdir()) == []


def test_run_saliency_output_expands_home(home_and_cwd):
    home, cwd = home_and_cwd
    mod = _import_script("run_saliency")

    args = mod.parse_args(
        ["--checkpoint", "ckpt.pt", "--manifest", "manifest.json", "--output", "~/saliency_out"]
    )

    assert args.output == home / "saliency_out"
    assert list(cwd.iterdir()) == []


def test_model_comparison_eval_out_expands_home(home_and_cwd, monkeypatch):
    home, cwd = home_and_cwd
    mod = _import_script("model_comparison_eval")
    monkeypatch.setattr(mod, "get_sandbox", _raise_stop)
    monkeypatch.setattr(
        sys, "argv", ["model_comparison_eval.py", "--models", "gpt-5.2", "--out", "~/mc_out/res.json"]
    )

    with pytest.raises(_StopEarly):
        asyncio.run(mod.main())

    assert (home / "mc_out").is_dir()
    assert list(cwd.iterdir()) == []


def test_paper2_eval_out_expands_home(home_and_cwd, monkeypatch):
    home, cwd = home_and_cwd
    mod = _import_script("paper2_eval")
    monkeypatch.setattr(mod, "get_sandbox", _raise_stop)
    monkeypatch.setattr(
        sys, "argv", ["paper2_eval.py", "--prompts", "canonical", "--out", "~/p2_out/res.json"]
    )

    with pytest.raises(_StopEarly):
        asyncio.run(mod.main())

    assert (home / "p2_out").is_dir()
    assert list(cwd.iterdir()) == []


def test_run_budget_validity_out_expands_home(home_and_cwd, monkeypatch, tmp_path):
    home, cwd = home_and_cwd
    data_root = tmp_path / "data"
    for split in ("train", "val"):
        d = data_root / split
        d.mkdir(parents=True)
        for cls in ("a", "b"):
            np.save(d / f"{cls}_0.npy", np.zeros((8, 8), dtype=np.float32))

    from dlens.tools._torch_backends import TorchTrainBackend

    mod = _import_script("run_budget_validity")
    monkeypatch.setattr(TorchTrainBackend, "train", _raise_stop)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "run_budget_validity.py",
            "--data-root",
            str(data_root),
            "--classes",
            "a,b",
            "--out",
            "~/bv_out/res.json",
        ],
    )

    with pytest.raises(_StopEarly):
        mod.main()

    assert (home / "bv_out").is_dir()
    assert list(cwd.iterdir()) == []


def test_run_planner_reliability_out_expands_home(home_and_cwd, monkeypatch):
    home, cwd = home_and_cwd
    import dlens.agents._models as models_mod

    mod = _import_script("run_planner_reliability")
    monkeypatch.setattr(models_mod, "OpenAIModel", _raise_stop)
    monkeypatch.setattr(
        sys, "argv", ["run_planner_reliability.py", "--out", "~/pr_out/res.json"]
    )

    with pytest.raises(_StopEarly):
        asyncio.run(mod.main())

    assert (home / "pr_out").is_dir()
    assert list(cwd.iterdir()) == []
