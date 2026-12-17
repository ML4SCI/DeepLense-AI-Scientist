"""Offline coverage for the random-search planner and experiment runner."""

import asyncio
import json
import random
import re
import sys

import pytest

from dlens.agents._experiment_loop import ExperimentLoop, _apply
from dlens.agents._random_planner import RandomSearchPlannerStrategy
from dlens.prompts._planner import PLANNER_SYSTEM_PROMPT
from dlens.schemas._downstream import DatasetRef
from dlens.schemas._experiment import ExperimentRun, ExperimentState, PlannerAction
from dlens.schemas._model_design import ArchFamily, ArchitectureSpec, TrainingConfig
from dlens.tools._inference import MockInferBackend
from dlens.tools._training import MockTrainBackend
from scripts import run_experiment_loop as cli


def dataset():
    return DatasetRef(
        root="/mock", class_names=["a", "b"], image_shape=(8, 8), num_samples=8
    )


def architecture():
    return ArchitectureSpec(
        name="resnet18",
        family=ArchFamily.RESNET,
        input_shape=(8, 8),
        channels=1,
        num_classes=2,
    )


def test_sampling_is_seeded_and_uses_only_planner_training_fields():
    cfg = TrainingConfig(loss="cross_entropy", epochs=1, batch_size=1, weight_decay=0)
    state = ExperimentState(
        hypothesis="sample", runs=[ExperimentRun(iteration=0, training_config=cfg)]
    )
    arch = architecture()

    async def sample(seed):
        strategy = RandomSearchPlannerStrategy(seed=seed)
        return [await strategy.decide(state) for _ in range(128)]

    before = random.getstate()
    decisions = asyncio.run(sample(42))
    assert decisions == asyncio.run(sample(42))
    assert decisions != asyncio.run(sample(43))
    assert random.getstate() == before
    seen = set()
    for decision in decisions:
        assert decision.source == "random_search"
        assert decision.action == PlannerAction.TRAIN
        assert len(decision.updated_params) == 1
        seen.update(decision.updated_params)
        new_arch, new_cfg = _apply(decision.updated_params, arch, cfg)
        assert new_arch == arch
        assert new_cfg != cfg
    assert seen == {
        "learning_rate",
        "batch_size",
        "weight_decay",
        "lr_scheduler",
        "dropout",
        "augment",
        "epochs",
        "early_stop_patience",
    }
    # Catch newly advertised knobs as well as removals.
    training = PLANNER_SYSTEM_PROMPT.split("  training: ", 1)[1].split("\n\n", 1)[0]
    assert seen == {
        key for key in TrainingConfig.model_fields if re.search(rf"\b{key}\b", training)
    }


@pytest.mark.parametrize("budget, expected", [(1, 1), (2, 2), (8, 3)])
def test_random_loop_respects_budget_and_patience(budget, expected):
    loop = ExperimentLoop(
        strategy=RandomSearchPlannerStrategy(seed=7),
        train_backend=MockTrainBackend(),
        infer_backend=MockInferBackend(),
    )
    state = asyncio.run(
        loop.run(
            hypothesis="test",
            train_ref=dataset(),
            val_ref=dataset(),
            architecture=architecture(),
            training_config=TrainingConfig(loss="cross_entropy"),
            max_iterations=budget,
            patience=2,
        )
    )
    runs = ExperimentState.model_validate_json(state.model_dump_json()).runs
    assert len(runs) == expected
    assert runs[-1].planner_decision.source == "loop_guard"
    for current, following in zip(runs, runs[1:]):
        decision = current.planner_decision
        assert decision.source == "random_search"
        assert _apply(
            decision.updated_params, current.architecture, current.training_config
        ) == (following.architecture, following.training_config)


def test_random_cli_never_builds_llm(monkeypatch, tmp_path):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.setattr(cli, "OpenAIModel", lambda **kw: pytest.fail("unexpected LLM"))
    monkeypatch.setattr(cli, "_ref", lambda *args: dataset())
    monkeypatch.setattr(cli, "TorchTrainBackend", lambda **kw: MockTrainBackend())
    monkeypatch.setattr(cli, "TorchInferBackend", MockInferBackend)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "run_experiment_loop.py",
            "--data-root",
            str(tmp_path),
            "--strategy",
            "random",
            "--planner-seed",
            "42",
            "--max-iterations",
            "2",
        ],
    )
    assert asyncio.run(cli.main()) == 0
    data = json.loads((tmp_path / "experiment_loop_random.json").read_text())
    assert data["planner_seed"] == 42
    assert data["wall_seconds"] >= 0
    assert len(data["runs"]) == 2
    assert data["epochs_run"] == sum(
        r["train_result"]["epochs_run"] for r in data["runs"]
    )
    assert data["runs"][0]["planner_decision"]["source"] == "random_search"
    assert not (tmp_path / "experiment_loop_trajectory.json").exists()


@pytest.mark.parametrize(
    "flags",
    [
        ["--strategy", "random", "--planner-diagnostics"],
        ["--planner-seed", "7"],
    ],
)
def test_reject_incompatible_planner_options(monkeypatch, flags):
    monkeypatch.setattr(
        sys, "argv", ["run_experiment_loop.py", "--data-root", "unused", *flags]
    )
    with pytest.raises(SystemExit) as error:
        asyncio.run(cli.main())
    assert error.value.code == 2


def test_random_search_rejects_missing_baseline():
    with pytest.raises(ValueError, match="training config"):
        asyncio.run(
            RandomSearchPlannerStrategy().decide(ExperimentState(hypothesis="empty"))
        )
