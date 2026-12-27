"""Regression tests for "~" expansion in the path flags of four runner scripts.

The cases come from the repro in issue #1020. Every script stops right after
its startup checks, so no model is called and nothing is trained.
"""

from __future__ import annotations

import asyncio
import contextlib
import io
import json
import sys
from types import SimpleNamespace

import numpy as np
import pytest

import dlens.config
from scripts import (
    finish_broader_search,
    run_ai_scientist,
    run_classification,
    run_paper_experiment,
)


class Started(Exception):
    """The startup checks are done: stop before any model call or training."""


def _started(*args, **kwargs):
    raise Started


@pytest.fixture
def home_and_cwd(monkeypatch, tmp_path):
    """Temporary home and working folders, so nothing touches the real ones."""
    home, cwd = tmp_path / "home", tmp_path / "work"
    home.mkdir()
    cwd.mkdir()
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("USERPROFILE", str(home))  # for Windows
    monkeypatch.chdir(cwd)
    return home, cwd


@pytest.fixture
def tiny_home(home_and_cwd):
    """A tiny dataset and a round-3 file in the temporary home folder."""
    home, _ = home_and_cwd
    for split in ("train", "train_small", "val", "test"):
        (home / "data" / split).mkdir(parents=True)
        for name in ("no_sub", "cdm", "axion"):
            np.save(home / "data" / split / f"{name}_0.npy", np.eye(8))
    winner = {"name": "cnn_s4_mid_w224", "family": "cnn", "val_accuracy": 0.5}
    (home / "round3.json").write_text(
        json.dumps({"round3_winner": winner["name"], "results": [winner]}),
        encoding="utf-8",
    )
    return home


@pytest.fixture
def stop_before_model(monkeypatch):
    """Replace the first step after the startup checks with a function that raises."""
    monkeypatch.setattr(run_classification, "_build_openai_model", _started)
    monkeypatch.setattr(run_ai_scientist, "build_llm", _started)
    monkeypatch.setattr(
        run_paper_experiment, "build_llm", lambda: SimpleNamespace(model_name="gpt-5.2")
    )
    monkeypatch.setattr(run_paper_experiment, "TorchTrainBackend", _started)
    # finish_broader_search imports it inside main().
    monkeypatch.setattr(dlens.config, "build_llm", _started)


def _run(monkeypatch, script, flags, cwd):
    """Run a script in ``cwd``: how it ended, and what it created there."""
    monkeypatch.setattr(sys, "argv", [script.__name__, *flags])
    err = io.StringIO()
    try:
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(err):
            asyncio.run(script.main())
    except Started:
        end = "started"
    except SystemExit as exc:  # exit code 2: argparse has printed the message
        end = err.getvalue().strip().split("error: ")[-1] if exc.code == 2 else exc.code
    else:
        end = "returned without stopping"
    created = sorted(str(path.relative_to(cwd)) for path in cwd.rglob("*"))
    return end, created


def test_run_classification_data_root_expands_home(
    monkeypatch, tiny_home, home_and_cwd, stop_before_model
):
    _, cwd = home_and_cwd
    end, created = _run(monkeypatch, run_classification, ["--data-root=~/data"], cwd)
    assert end == "started"
    assert created == []


def test_run_classification_out_json_expands_home(
    monkeypatch, tiny_home, home_and_cwd, stop_before_model
):
    home, cwd = home_and_cwd
    flags = [f"--data-root={home}/data", "--out-json=~/results/run.json"]
    end, created = _run(monkeypatch, run_classification, flags, cwd)
    assert end == "started"
    assert created == []
    assert (home / "results").is_dir()


def test_run_ai_scientist_data_root_expands_home(
    monkeypatch, tiny_home, home_and_cwd, stop_before_model
):
    _, cwd = home_and_cwd
    end, created = _run(monkeypatch, run_ai_scientist, ["--data-root=~/data"], cwd)
    assert end == "started"
    assert created == []


def test_run_ai_scientist_out_json_expands_home(
    monkeypatch, tiny_home, home_and_cwd, stop_before_model
):
    home, cwd = home_and_cwd
    flags = [f"--data-root={home}/data", "--out-json=~/results/run.json"]
    end, created = _run(monkeypatch, run_ai_scientist, flags, cwd)
    assert end == "started"
    assert created == []
    assert (home / "results").is_dir()


def test_run_paper_experiment_data_root_expands_home(
    monkeypatch, tiny_home, home_and_cwd, stop_before_model
):
    home, cwd = home_and_cwd
    flags = [f"--test-root={home}/data/test", "--data-root=~/data"]
    end, created = _run(monkeypatch, run_paper_experiment, flags, cwd)
    assert end == "started"
    assert created == []


def test_run_paper_experiment_test_root_expands_home(
    monkeypatch, tiny_home, home_and_cwd, stop_before_model
):
    home, cwd = home_and_cwd
    flags = [f"--data-root={home}/data", "--test-root=~/data/test"]
    end, created = _run(monkeypatch, run_paper_experiment, flags, cwd)
    assert end == "started"
    assert created == []


def test_run_paper_experiment_out_json_expands_home(
    monkeypatch, tiny_home, home_and_cwd, stop_before_model
):
    home, cwd = home_and_cwd
    flags = [
        f"--data-root={home}/data",
        f"--test-root={home}/data/test",
        "--out-json=~/results/run.json",
    ]
    end, created = _run(monkeypatch, run_paper_experiment, flags, cwd)
    assert end == "started"
    assert created == []
    assert (home / "results").is_dir()


def test_finish_broader_search_round3_json_expands_home(
    monkeypatch, tiny_home, home_and_cwd, stop_before_model
):
    home, cwd = home_and_cwd
    flags = [
        "--stage=tune",
        f"--data-root={home}/data",
        f"--test-root={home}/data/test",
        f"--out={home}/tune.json",
        "--round3-json=~/round3.json",
    ]
    end, created = _run(monkeypatch, finish_broader_search, flags, cwd)
    assert end == "started"
    assert created == []


def test_finish_broader_search_out_expands_home(
    monkeypatch, tiny_home, home_and_cwd, stop_before_model
):
    home, cwd = home_and_cwd
    flags = [
        "--stage=tune",
        f"--data-root={home}/data",
        f"--test-root={home}/data/test",
        f"--round3-json={home}/round3.json",
        "--out=~/results/tune.json",
    ]
    end, created = _run(monkeypatch, finish_broader_search, flags, cwd)
    assert end == "started"
    assert created == []
    assert (home / "results").is_dir()
