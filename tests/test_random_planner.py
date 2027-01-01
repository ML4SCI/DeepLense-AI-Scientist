"""Offline coverage for the random-search planner and experiment runner."""

import asyncio
import json
import random
import re
import sys
from pathlib import Path

import pytest

from dlens.agents._experiment_loop import ExperimentLoop, _apply
from dlens.agents._random_planner import RandomSearchPlannerStrategy
from dlens.agents._scripted_planner import make_scripted_planner_model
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


@pytest.mark.parametrize("flags, seed", [([], 0), (["--planner-seed", "42"], 42)])
def test_random_cli_never_builds_llm(monkeypatch, tmp_path, flags, seed):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.setattr(cli, "OpenAIModel", lambda **kw: pytest.fail("unexpected LLM"))
    monkeypatch.setattr(cli, "_ref", lambda *args: dataset())

    def train_backend(*, output_root):
        assert Path(output_root) == tmp_path / "loop_runs_random"
        return MockTrainBackend()

    monkeypatch.setattr(cli, "TorchTrainBackend", train_backend)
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
            *flags,
            "--max-iterations",
            "3",
        ],
    )
    assert asyncio.run(cli.main()) == 0
    data = json.loads((tmp_path / "experiment_loop_random.json").read_text())
    assert data["planner_seed"] == seed
    assert data["wall_seconds"] >= 0
    assert len(data["runs"]) == 3
    replay = RandomSearchPlannerStrategy(seed)
    state = ExperimentState(hypothesis="replay")
    for run in data["runs"][:-1]:
        state.runs.append(
            ExperimentRun(
                iteration=run["iteration"],
                training_config=TrainingConfig.model_validate(run["training_config"]),
            )
        )
        expected = asyncio.run(replay.decide(state))
        assert run["planner_decision"]["updated_params"] == expected.updated_params
    assert data["epochs_run"] == sum(
        r["train_result"]["epochs_run"] for r in data["runs"]
    )
    assert data["runs"][0]["planner_decision"]["source"] == "random_search"
    assert not (tmp_path / "experiment_loop_trajectory.json").exists()


def test_random_cli_counts_no_epochs_for_a_reused_run(monkeypatch, tmp_path):
    monkeypatch.setattr(cli, "_ref", lambda *args: dataset())
    monkeypatch.setattr(cli, "TorchTrainBackend", lambda **kw: MockTrainBackend())
    monkeypatch.setattr(cli, "TorchInferBackend", MockInferBackend)
    # At seed 9 the second move takes the first one (12 -> 6 epochs) back.
    argv = ["run_experiment_loop.py", "--data-root", str(tmp_path), "--strategy", "random"]
    monkeypatch.setattr(sys, "argv", [*argv, "--planner-seed", "9", "--max-iterations", "3"])
    assert asyncio.run(cli.main()) == 0
    data = json.loads((tmp_path / "experiment_loop_random.json").read_text())
    assert [r.get("reused_from_iteration") for r in data["runs"]] == [None, None, 0]
    assert [r["train_result"]["epochs_run"] for r in data["runs"]] == [12, 6, 12]
    assert data["epochs_run"] == 18


@pytest.mark.parametrize(
    "flags",
    [
        ["--strategy", "random", "--planner-diagnostics"],
        ["--planner-seed", "7"],
        ["--strategy", "random", "--planner-seed", "-42"],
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


@pytest.mark.parametrize(
    "key, expected",
    [
        ("batch_size", {16, 64}),
        ("epochs", {6, 24}),
        ("early_stop_patience", {0}),
        ("augment", {True}),
        ("lr_scheduler", {"none"}),
        ("learning_rate", None),
        ("weight_decay", None),
        ("dropout", None),
    ],
)
def test_training_moves(key, expected):
    cfg = TrainingConfig(
        loss="cross_entropy",
        batch_size=32,
        epochs=12,
        weight_decay=1e-4,
        early_stop_patience=5,
        lr_scheduler="cosine",
    )
    strategy = RandomSearchPlannerStrategy(42)
    values = {strategy._sample(key, cfg) for _ in range(64)}
    if expected is not None:
        assert values == expected
    elif key == "dropout":
        assert all(0 <= v < 1 for v in values)
    else:
        if key == "weight_decay":
            assert 0 in values
            values.remove(0)
        base = getattr(cfg, key)
        assert min(values) < base < max(values)
        if key == "learning_rate":
            assert min(values) < 0.5 * base and max(values) > 2 * base
        assert all(0.1 * base <= v <= 10 * base for v in values)


def test_disabled_patience_restarts_within_epoch_budget():
    cfg = TrainingConfig(loss="cross_entropy", epochs=12, early_stop_patience=0)
    strategy = RandomSearchPlannerStrategy(42)
    values = [strategy._sample("early_stop_patience", cfg) for _ in range(64)]
    assert all(1 <= value <= cfg.epochs for value in values)


def test_skip_move_below_schema_bound(monkeypatch):
    # Scaling down the smallest positive float rounds it to zero, an invalid rate.
    cfg = TrainingConfig(loss="cross_entropy", learning_rate=5e-324)
    state = ExperimentState(
        hypothesis="bounds", runs=[ExperimentRun(iteration=0, training_config=cfg)]
    )
    strategy = RandomSearchPlannerStrategy()

    def ordered(keys):
        keys[:] = ["learning_rate", "augment"]

    monkeypatch.setattr(strategy._rng, "shuffle", ordered)
    monkeypatch.setattr(strategy._rng, "uniform", lambda a, b: -1.0)
    assert asyncio.run(strategy.decide(state)).updated_params == {"augment": True}


def test_react_cannot_claim_random_search_source():
    model = make_scripted_planner_model(
        [
            {
                "action": "train",
                "rationale": "Try dropout.",
                "updated_params": {"dropout": 0.5},
                "source": "random_search",
            }
        ]
    )
    loop = ExperimentLoop(
        strategy=cli.ReActPlannerStrategy(cli.ExperimentPlanner(model=model)),
        train_backend=MockTrainBackend(),
        infer_backend=MockInferBackend(),
    )
    state = asyncio.run(
        loop.run(
            hypothesis="source",
            train_ref=dataset(),
            val_ref=dataset(),
            architecture=architecture(),
            training_config=TrainingConfig(loss="cross_entropy"),
            max_iterations=2,
        )
    )
    decision = state.runs[0].planner_decision
    assert decision.updated_params == {"dropout": 0.5}
    assert decision.source == "planner"


def test_negative_seed_rejected():
    with pytest.raises(ValueError, match="nonnegative"):
        RandomSearchPlannerStrategy(-42)
