"""Regression tests for blank/whitespace/padded DLENS_LLM handling across scripts."""

from __future__ import annotations

import argparse
import asyncio
import importlib
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from dlens.config import _env, _llm_model_id
from dlens.schemas._model_design import ArchFamily, ArchitectureSpec, TrainingConfig

CLASSES = ("no_sub", "cdm", "axion")


def _make_dataset_dirs(root: Path, *splits: str) -> None:
    for split in splits:
        d = root / split
        d.mkdir(parents=True, exist_ok=True)
        for cls in CLASSES:
            np.save(d / f"{cls}_0.npy", np.zeros((150, 150), dtype="float32"))


class _StopAfterBanner(RuntimeError):
    """Sentinel used to stop script execution right after the startup banner."""


class _CapturedArgs(BaseException):
    """Sentinel carrying the parsed argparse Namespace from a script's parser."""

    def __init__(self, parsed: argparse.Namespace):
        super().__init__(parsed)
        self.parsed = parsed


@pytest.mark.parametrize("env_val", ["", "   ", "gpt-5.2", " gpt-5.2 "])
def test_run_ai_scientist_records_resolved_llm_id(tmp_path, monkeypatch, capsys, env_val):
    from scripts import run_ai_scientist as script

    _make_dataset_dirs(tmp_path, "train_small", "val")
    monkeypatch.setenv("DLENS_LLM", env_val)
    monkeypatch.setattr(script, "build_llm", lambda model_id=None: SimpleNamespace(model_name="stub"))
    monkeypatch.setattr(
        script,
        "TorchTrainBackend",
        lambda **kwargs: (_ for _ in ()).throw(_StopAfterBanner()),
    )
    monkeypatch.setattr("sys.argv", [
        "run_ai_scientist.py",
        "--data-root", str(tmp_path),
    ])

    with pytest.raises(_StopAfterBanner):
        asyncio.run(script.main())

    stdout = capsys.readouterr().out
    assert f"  llm={_llm_model_id()} |" in stdout


@pytest.mark.parametrize("cli_llm", ["   ", " gpt-5.2 "])
def test_run_ai_scientist_cli_llm_resolves_through_helper(tmp_path, monkeypatch, capsys, cli_llm):
    from scripts import run_ai_scientist as script

    _make_dataset_dirs(tmp_path, "train_small", "val")
    monkeypatch.delenv("DLENS_LLM", raising=False)
    monkeypatch.setattr(script, "build_llm", lambda model_id=None: SimpleNamespace(model_name="stub"))
    monkeypatch.setattr(
        script,
        "TorchTrainBackend",
        lambda **kwargs: (_ for _ in ()).throw(_StopAfterBanner()),
    )
    monkeypatch.setattr("sys.argv", [
        "run_ai_scientist.py",
        "--data-root", str(tmp_path),
        "--llm", cli_llm,
    ])

    with pytest.raises(_StopAfterBanner):
        asyncio.run(script.main())

    stdout = capsys.readouterr().out
    assert f"  llm={_llm_model_id(cli_llm)} |" in stdout


@pytest.mark.parametrize("env_val", ["", "   ", "gpt-5.2", " gpt-5.2 "])
def test_run_multi_seed_records_resolved_llm_id(tmp_path, monkeypatch, env_val):
    from scripts import run_multi_seed as script

    _make_dataset_dirs(tmp_path, "train", "val")
    (tmp_path / "test").mkdir()
    art_root = tmp_path / "artifacts"
    monkeypatch.setenv("DLENS_LLM", env_val)
    monkeypatch.setattr(script, "build_llm", lambda model_id=None: SimpleNamespace(model_name="gpt-5.2"))
    monkeypatch.setattr("sys.argv", [
        "run_multi_seed.py",
        "--data-root", str(tmp_path),
        "--test-root", str(tmp_path / "test"),
        "--artifact-root", str(art_root),
        "--skip-a",
        "--skip-b",
    ])

    assert asyncio.run(script.main()) == 0
    manifest = json.loads((art_root / "manifest.json").read_text())
    assert manifest["environment"]["llm"] == _llm_model_id()


@pytest.mark.parametrize("env_val", ["", "   ", "gpt-5.2", " gpt-5.2 "])
def test_run_paper_experiment_records_resolved_llm_id(tmp_path, monkeypatch, env_val):
    from scripts import run_paper_experiment as script

    _make_dataset_dirs(tmp_path, "train_small", "val", "test")
    out_json = tmp_path / "paper_run.json"
    winner = ArchitectureSpec(
        name="cnn_stub",
        family=ArchFamily.CNN,
        input_shape=(150, 150),
        channels=1,
        num_classes=3,
        depths=[1, 1],
        widths=[8, 16],
        rationale="stub",
    )

    class _StubSearch:
        def __init__(self, **kwargs):
            pass

        async def search(self, **kwargs):
            return SimpleNamespace(winner=winner, model_dump=lambda mode="json": {"winner": "cnn_stub"})

    class _StubLoop:
        def __init__(self, **kwargs):
            pass

        async def run(self, **kwargs):
            run = SimpleNamespace(
                iteration=0,
                train_result=SimpleNamespace(weights_path="w.pt", metrics={"train_accuracy": 0.9}),
                infer_result=SimpleNamespace(accuracy=0.8),
                analysis_result=SimpleNamespace(
                    macro_auc=0.85, per_class={}, confusion_matrix=[]
                ),
                architecture=winner,
                training_config=TrainingConfig(loss="cross_entropy", epochs=1, batch_size=8),
                planner_decision=None,
            )
            return SimpleNamespace(runs=[run], model_dump=lambda mode="json", exclude=None: {"runs": []})

    monkeypatch.setenv("DLENS_LLM", env_val)
    monkeypatch.setitem(script._ARMS_COMPLETE, "done", False)
    monkeypatch.setattr(script, "build_llm", lambda model_id=None: SimpleNamespace(model_name="gpt-5.2"))
    monkeypatch.setattr(script, "ArchitectureGenerator", lambda **kwargs: None)
    monkeypatch.setattr(script, "ArchitectureJudge", lambda **kwargs: None)
    monkeypatch.setattr(script, "ExperimentPlanner", lambda **kwargs: None)
    monkeypatch.setattr(script, "ReActPlannerStrategy", lambda planner: planner)
    monkeypatch.setattr(script, "TorchTrainBackend", lambda **kwargs: None)
    monkeypatch.setattr(script, "TorchInferBackend", lambda **kwargs: None)
    monkeypatch.setattr(script, "ArchitectureSearch", _StubSearch)
    monkeypatch.setattr(script, "ExperimentLoop", _StubLoop)
    monkeypatch.setattr(
        script,
        "final_test_evaluation",
        lambda test_root, classes, arms: {
            arm: {"test_accuracy": 0.8, "test_macro_auc": 0.85, "per_class": {}, "confusion": []}
            for arm in arms
        },
    )
    monkeypatch.setattr("sys.argv", [
        "run_paper_experiment.py",
        "--data-root", str(tmp_path),
        "--test-root", str(tmp_path / "test"),
        "--out-json", str(out_json),
    ])

    assert asyncio.run(script.main()) == 0
    payload = json.loads(out_json.read_text())
    assert payload["llm"] == _llm_model_id()


@pytest.mark.parametrize(
    "module_name, cli_args",
    [
        ("scripts.run_two_stage_eval", ["--out-dir", "out", "--prompts", "Model_I_no_sub"]),
        ("scripts.run_planner_reliability", ["--out", "out.json"]),
        ("scripts.run_judge_reliability", ["--out", "out.json"]),
        ("scripts.run_planner_reliability_v2", ["--out", "out.json"]),
    ],
)
@pytest.mark.parametrize(
    "env_val, expected",
    [
        (None, "gpt-5.2"),
        ("", "gpt-5.2"),
        ("   ", "gpt-5.2"),
        ("gpt-5.2", "gpt-5.2"),
        (" gpt-5.2 ", "gpt-5.2"),
        (" custom-model ", "custom-model"),
    ],
)
def test_reliability_scripts_default_model_preserves_gpt52_fallback(
    monkeypatch, module_name, cli_args, env_val, expected
):
    module = importlib.import_module(module_name)
    if env_val is None:
        monkeypatch.delenv("DLENS_LLM", raising=False)
    else:
        monkeypatch.setenv("DLENS_LLM", env_val)

    orig_parse_args = argparse.ArgumentParser.parse_args

    def _spy_parse_args(self, args=None, namespace=None):
        parsed = orig_parse_args(self, args=args, namespace=namespace)
        raise _CapturedArgs(parsed)

    monkeypatch.setattr(argparse.ArgumentParser, "parse_args", _spy_parse_args)
    monkeypatch.setattr("sys.argv", [module_name, *cli_args])

    with pytest.raises(_CapturedArgs) as exc_info:
        asyncio.run(module.main())

    assert exc_info.value.parsed.model == (_env("DLENS_LLM") or "gpt-5.2") == expected
