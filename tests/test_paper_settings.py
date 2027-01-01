"""Pin the Model I paper settings when only the two data folders are supplied."""

import asyncio
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from dlens.schemas._model_design import ArchFamily, ArchitectureSpec
from scripts import run_paper_experiment as paper


@pytest.fixture
def paper_settings(tmp_path, monkeypatch):
    for folder in ("train_small", "val", "test"):
        (tmp_path / folder).mkdir()
        for label in ("no_sub", "cdm", "axion"):
            np.save(tmp_path / folder / f"{label}_0.npy", np.zeros((150, 150), dtype=np.float32))

    winner = ArchitectureSpec(
        name="winner", family=ArchFamily.CNN, input_shape=(150, 150), channels=1,
        num_classes=3, depths=[1, 1], widths=[8, 16], rationale="",
    )
    search = {}
    tuning = []

    class FakeSearch:
        def __init__(self, **settings):
            search.update(settings)

        async def search(self, **inputs):
            return SimpleNamespace(winner=winner, model_dump=lambda **kwargs: {})

    class FakeLoop:
        def __init__(self, **parts):
            pass

        async def run(self, **settings):
            tuning.append(settings)
            run = SimpleNamespace(
                iteration=0,
                train_result=SimpleNamespace(weights_path="w.pt", metrics={"train_accuracy": 0.9}),
                infer_result=SimpleNamespace(accuracy=0.8),
                analysis_result=SimpleNamespace(macro_auc=0.9, per_class={}, confusion_matrix=[]),
                architecture=settings["architecture"],
                training_config=settings["training_config"],
                planner_decision=None,
            )
            return SimpleNamespace(runs=[run], model_dump=lambda **kwargs: {})

    monkeypatch.setattr(sys, "argv", [
        "run_paper_experiment.py", "--data-root", str(tmp_path), "--test-root", str(tmp_path / "test"),
    ])
    monkeypatch.setitem(paper._ARMS_COMPLETE, "done", False)
    monkeypatch.setattr(paper, "build_llm", lambda: SimpleNamespace(model_name="gpt-5.2"))
    monkeypatch.setattr(paper, "ArchitectureGenerator", lambda **kwargs: None)
    monkeypatch.setattr(paper, "ArchitectureJudge", lambda **kwargs: None)
    monkeypatch.setattr(paper, "ExperimentPlanner", lambda **kwargs: None)
    monkeypatch.setattr(paper, "ReActPlannerStrategy", lambda planner: None)
    monkeypatch.setattr(paper, "TorchTrainBackend", lambda **kwargs: None)
    monkeypatch.setattr(paper, "TorchInferBackend", lambda **kwargs: None)
    monkeypatch.setattr(paper, "ArchitectureSearch", FakeSearch)
    monkeypatch.setattr(paper, "ExperimentLoop", FakeLoop)
    monkeypatch.setattr(
        paper, "final_test_evaluation",
        lambda test_root, classes, arms: {
            arm: {"test_accuracy": 0.8, "test_macro_auc": 0.9} for arm in arms
        },
    )

    assert asyncio.run(paper.main()) == 0
    assert len(tuning) == 2
    assert tuning[0]["architecture"] == winner
    return search, tuning


@pytest.mark.parametrize(
    ("scope", "setting", "expected"),
    [
        ("search", "num_candidates", 10),
        ("search", "top_k", 4),
        ("search", "rounds", 2),
        ("search", "candidate_epochs", 10),
        ("tuning", "max_iterations", 4),
        ("config", "epochs", 25),
        ("config", "learning_rate", 3e-4),
        ("config", "batch_size", 32),
        ("config", "weight_decay", 1e-4),
        ("config", "lr_scheduler", "cosine"),
        ("reference", "name", "resnet34"),
    ],
)
def test_paper_setting(paper_settings, scope, setting, expected):
    search, tuning = paper_settings
    if scope == "search":
        assert search[setting] == expected
    elif scope == "reference":
        assert tuning[1]["architecture"].name == expected
    else:
        for arm in tuning:
            actual = arm[setting] if scope == "tuning" else getattr(arm["training_config"], setting)
            assert actual == expected, arm["architecture"].name