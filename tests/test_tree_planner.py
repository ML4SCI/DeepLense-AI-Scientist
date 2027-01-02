"""Offline coverage for the tree-search planner strategy."""

import asyncio
import json
import sys
from itertools import pairwise
from pathlib import Path

import pytest

from dlens.agents._experiment_loop import ExperimentLoop, _apply
from dlens.agents._scripted_planner import make_scripted_planner_model
from dlens.agents._tree_planner import TreeSearchPlannerStrategy
from dlens.schemas._downstream import AnalysisResult, DatasetRef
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


def base_config():
    return TrainingConfig(loss="cross_entropy", epochs=8, batch_size=16)


def run(iteration, config, accuracy):
    return ExperimentRun(
        iteration=iteration,
        training_config=config,
        analysis_result=AnalysisResult(
            accuracy=accuracy, confusion_matrix=[[1]], per_class={}, summary="s"
        ),
    )


class Walk:
    """Feed a strategy scripted validation accuracies, as the loop would."""

    def __init__(self, strategy, accuracies):
        self.strategy = strategy
        self.accuracies = iter(accuracies)
        self.state = ExperimentState(hypothesis="walk", max_iterations=99)
        self.config = base_config()
        self.decisions = []

    def step(self):
        self.state.runs.append(
            run(len(self.state.runs), self.config, next(self.accuracies))
        )
        decision = asyncio.run(self.strategy.decide(self.state))
        self.decisions.append(decision)
        if decision.action == PlannerAction.TRAIN:
            self.config = TrainingConfig(
                **{**self.config.model_dump(), **decision.updated_params}
            )
        return decision


def config_of(strategy, node_id, root=None):
    """Rebuild a node's config from the changes along its path."""
    nodes = {n["id"]: n for n in strategy.trace()}
    path = []
    while node_id is not None:
        path.append(nodes[node_id])
        node_id = nodes[node_id]["parent"]
    config = root or base_config()
    for node in reversed(path):
        config = TrainingConfig(**{**config.model_dump(), **node["change"]})
    return config


def test_first_call_expands_the_root_and_returns_one_training_diff():
    strategy = TreeSearchPlannerStrategy(seed=1, branching=3)
    walk = Walk(strategy, [0.5])
    decision = walk.step()
    assert decision.action == PlannerAction.TRAIN
    assert decision.source == "tree_search"
    assert len(decision.updated_params) == 1
    trace = strategy.trace()
    assert [n["parent"] for n in trace] == [None, 0, 0, 0]
    assert trace[0]["val_accuracy"] == 0.5
    assert all(not n["evaluated"] for n in trace[1:])
    assert all(n["parent_val_accuracy"] == 0.5 for n in trace[1:])


def test_a_better_node_is_expanded_before_its_siblings():
    strategy = TreeSearchPlannerStrategy(seed=3, branching=3, max_depth=3)
    walk = Walk(strategy, [0.5, 0.9])
    walk.step()
    walk.step()
    trace = strategy.trace()
    picked_first = next(n for n in trace if n["evaluated"] and n["id"] != 0)
    assert picked_first["val_accuracy"] == 0.9
    # The second proposal is a child of the better node, not another root child.
    second = strategy._nodes[strategy._pending]
    assert second.parent == picked_first["id"]
    assert second.depth == 2
    assert second.priority == 0.9


def test_a_worse_node_sends_the_search_back_to_a_sibling():
    strategy = TreeSearchPlannerStrategy(seed=3, branching=3, max_depth=3)
    walk = Walk(strategy, [0.5, 0.1])
    walk.step()
    first = walk.config
    walk.step()
    target = strategy._nodes[strategy._pending]
    # The next node is a root child (priority 0.5 beats the worse node's 0.1) ...
    assert target.parent == 0
    assert target.priority == 0.5
    # ... and the diff takes the config just trained to that node, not from the root.
    decision = walk.decisions[-1]
    applied = _apply(decision.updated_params, architecture(), first)[1]
    assert applied == config_of(strategy, target.id)
    assert applied == walk.config


def test_ties_go_to_the_node_created_first():
    strategy = TreeSearchPlannerStrategy(seed=5, branching=3, max_depth=3)
    walk = Walk(strategy, [0.5, 0.5, 0.5])
    for _ in range(3):
        walk.step()
    evaluated = [n["id"] for n in strategy.trace() if n["evaluated"]]
    assert evaluated == [0, 1, 2]


def test_no_config_is_proposed_twice():
    strategy = TreeSearchPlannerStrategy(seed=9, branching=3, max_depth=4)
    scores = [0.3 + 0.01 * (i % 7) for i in range(40)]
    walk = Walk(strategy, scores)
    seen = [walk.config]
    for _ in range(25):
        decision = walk.step()
        assert decision.action == PlannerAction.TRAIN
        seen.append(walk.config)
    dumps = [c.model_dump_json() for c in seen]
    assert len(dumps) == len(set(dumps))


def test_depth_limit_and_exhaustion_report_instead_of_training():
    strategy = TreeSearchPlannerStrategy(seed=2, branching=2, max_depth=1)
    walk = Walk(strategy, [0.5, 0.4, 0.6])
    assert walk.step().action == PlannerAction.TRAIN
    assert walk.step().action == PlannerAction.TRAIN
    final = walk.step()
    assert final.action == PlannerAction.REPORT
    assert final.updated_params == {}
    assert final.source == "tree_search"
    assert max(n["depth"] for n in strategy.trace()) == 1
    assert all(n["evaluated"] for n in strategy.trace())


def test_same_seed_gives_the_same_tree_and_a_different_seed_does_not():
    def walk_with(seed):
        strategy = TreeSearchPlannerStrategy(seed=seed)
        walk = Walk(strategy, [0.5, 0.6, 0.4, 0.7, 0.5, 0.6])
        return [walk.step().updated_params for _ in range(6)]

    assert walk_with(11) == walk_with(11)
    assert walk_with(11) != walk_with(12)


@pytest.mark.parametrize("budget, expected", [(1, 1), (2, 2), (6, 6)])
def test_loop_budget_is_training_runs_and_every_decision_is_the_strategys(budget, expected):
    loop = ExperimentLoop(
        strategy=TreeSearchPlannerStrategy(seed=7),
        train_backend=MockTrainBackend(),
        infer_backend=MockInferBackend(),
    )
    state = asyncio.run(
        loop.run(
            hypothesis="test",
            train_ref=dataset(),
            val_ref=dataset(),
            architecture=architecture(),
            training_config=base_config(),
            max_iterations=budget,
            patience=100,
            gap_threshold=0.0,
        )
    )
    runs = ExperimentState.model_validate_json(state.model_dump_json()).runs
    assert len(runs) == expected
    assert runs[-1].planner_decision.source == "loop_guard"
    configs = [r.training_config.model_dump_json() for r in runs]
    assert len(configs) == len(set(configs))
    for current, following in pairwise(runs):
        decision = current.planner_decision
        assert decision.source == "tree_search"
        assert _apply(
            decision.updated_params, current.architecture, current.training_config
        ) == (following.architecture, following.training_config)


def test_the_loops_stop_guards_still_apply_to_tree_search():
    loop = ExperimentLoop(
        strategy=TreeSearchPlannerStrategy(seed=7),
        train_backend=MockTrainBackend(),
        infer_backend=MockInferBackend(),
    )
    state = asyncio.run(
        loop.run(
            hypothesis="test",
            train_ref=dataset(),
            val_ref=dataset(),
            architecture=architecture(),
            training_config=base_config(),
            max_iterations=8,
            patience=2,
        )
    )
    # The mock scores never improve, so patience ends the run early, as for random search.
    assert len(state.runs) == 3
    assert state.runs[-1].planner_decision.source == "loop_guard"


def test_react_cannot_claim_tree_search_source():
    model = make_scripted_planner_model(
        [
            {
                "action": "train",
                "rationale": "Try dropout.",
                "updated_params": {"dropout": 0.5},
                "source": "tree_search",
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
    assert state.runs[0].planner_decision.source == "planner"


@pytest.mark.parametrize(
    "kwargs, message",
    [
        ({"seed": -1}, "nonnegative"),
        ({"branching": 0}, "branching"),
        ({"max_depth": 0}, "max_depth"),
        ({"branching": True}, "branching"),
        ({"max_depth": 2.5}, "max_depth"),
    ],
)
def test_invalid_options_are_rejected(kwargs, message):
    with pytest.raises(ValueError, match=message):
        TreeSearchPlannerStrategy(**kwargs)


def test_needs_a_completed_run_with_a_config_and_an_analysis():
    strategy = TreeSearchPlannerStrategy()
    with pytest.raises(ValueError, match="completed run"):
        asyncio.run(strategy.decide(ExperimentState(hypothesis="empty")))
    no_analysis = ExperimentState(
        hypothesis="x",
        runs=[ExperimentRun(iteration=0, training_config=base_config())],
    )
    with pytest.raises(ValueError, match="analysis"):
        asyncio.run(strategy.decide(no_analysis))


def test_finalize_scores_the_last_trained_node_when_the_loop_stops_first():
    strategy = TreeSearchPlannerStrategy(seed=4)
    walk = Walk(strategy, [0.5])
    walk.step()
    pending = strategy._pending
    assert not strategy.trace()[pending]["evaluated"]
    walk.state.runs.append(run(1, walk.config, 0.65))
    strategy.finalize(walk.state)
    assert strategy.trace()[pending]["val_accuracy"] == 0.65
    strategy.finalize(walk.state)  # nothing pending now: a second call changes nothing
    assert strategy.trace()[pending]["val_accuracy"] == 0.65


def test_finalize_records_baseline_when_no_decision_was_needed():
    strategy = TreeSearchPlannerStrategy(seed=4)
    state = ExperimentState(hypothesis="baseline", runs=[run(0, base_config(), 0.65)])
    strategy.finalize(state)
    assert strategy.trace() == [{
        "id": 0, "parent": None, "depth": 0, "change": {}, "val_accuracy": 0.65,
        "parent_val_accuracy": None, "evaluated": True,
    }]
    strategy.finalize(state)
    assert len(strategy.trace()) == 1


@pytest.mark.parametrize(
    "last_run",
    [
        run(0, None, 0.5),
        ExperimentRun(iteration=0, training_config=base_config()),
    ],
    ids=["no_training_config", "no_analysis_result"],
)
def test_finalize_records_nothing_when_the_last_run_is_incomplete(last_run):
    strategy = TreeSearchPlannerStrategy(seed=1)
    strategy.finalize(ExperimentState(hypothesis="incomplete", runs=[last_run]))
    assert strategy.trace() == []


def test_finalize_leaves_the_node_unevaluated_if_the_proposed_config_was_never_trained():
    strategy = TreeSearchPlannerStrategy(seed=4)
    walk = Walk(strategy, [0.5])
    walk.step()  # the strategy proposes a node, but the loop never trains it
    pending = strategy._pending
    before = strategy.trace()
    strategy.finalize(walk.state)  # the last run is still the root: no error, no change
    assert strategy.trace() == before
    assert strategy._pending == pending
    assert not strategy.trace()[pending]["evaluated"]


def test_deciding_twice_for_one_run_is_an_error():
    strategy = TreeSearchPlannerStrategy(seed=4)
    state = ExperimentState(hypothesis="x", runs=[run(0, base_config(), 0.5)])
    asyncio.run(strategy.decide(state))
    with pytest.raises(RuntimeError, match="does not match"):
        asyncio.run(strategy.decide(state))


def _run_tree_cli(monkeypatch, tmp_path, *flags):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.setattr(cli, "OpenAIModel", lambda **kw: pytest.fail("unexpected LLM"))
    monkeypatch.setattr(cli, "_ref", lambda *args: dataset())

    def train_backend(*, output_root):
        assert Path(output_root) == tmp_path / "loop_runs_tree"
        return MockTrainBackend()

    monkeypatch.setattr(cli, "TorchTrainBackend", train_backend)
    monkeypatch.setattr(cli, "TorchInferBackend", MockInferBackend)
    monkeypatch.setattr(
        sys, "argv",
        ["run_experiment_loop.py", "--data-root", str(tmp_path), "--strategy", "tree", *flags],
    )
    assert asyncio.run(cli.main()) == 0
    return json.loads((tmp_path / "experiment_loop_tree.json").read_text())


def _replay(data, *, seed, branching, max_depth):
    """Feed the CLI's recorded runs to a fresh strategy and compare what it decides."""
    strategy = TreeSearchPlannerStrategy(seed=seed, branching=branching, max_depth=max_depth)
    state = ExperimentState(hypothesis="replay", max_iterations=99)
    for recorded in data["runs"]:
        state.runs.append(
            run(
                recorded["iteration"],
                TrainingConfig(**recorded["training_config"]),
                recorded["analysis_result"]["accuracy"],
            )
        )
        decision = recorded["planner_decision"]
        if decision["source"] != "tree_search":
            continue  # a loop guard ended the run: the strategy was not asked
        replayed = asyncio.run(strategy.decide(state))
        assert replayed.action.value == decision["action"]
        assert replayed.updated_params == decision["updated_params"]
    strategy.finalize(state)
    assert json.loads(json.dumps(strategy.trace())) == data["tree"]


def test_tree_cli_never_builds_llm_and_records_budget_epochs_and_time(monkeypatch, tmp_path):
    data = _run_tree_cli(
        monkeypatch, tmp_path,
        "--planner-seed", "5", "--tree-branching", "2", "--tree-max-depth", "2",
        "--max-iterations", "3",
    )
    assert data["strategy"] == "tree_search"
    assert data["planner_seed"] == 5
    assert (data["tree_branching"], data["tree_max_depth"]) == (2, 2)
    assert data["wall_seconds"] >= 0
    assert len(data["runs"]) == 3
    assert data["epochs_run"] == sum(r["train_result"]["epochs_run"] for r in data["runs"])
    assert data["runs"][0]["planner_decision"]["source"] == "tree_search"
    assert sum(1 for n in data["tree"] if n["evaluated"]) == 3
    assert not (tmp_path / "experiment_loop_trajectory.json").exists()
    assert not (tmp_path / "experiment_loop_random.json").exists()


def test_tree_cli_uses_the_seed_branching_and_depth_it_was_given(monkeypatch, tmp_path):
    data = _run_tree_cli(
        monkeypatch, tmp_path,
        "--planner-seed", "5", "--tree-branching", "2", "--tree-max-depth", "2",
        "--max-iterations", "3",
    )
    _replay(data, seed=5, branching=2, max_depth=2)
    # The replay is sensitive to each option, so a hard-coded value would be caught.
    with pytest.raises(AssertionError):
        _replay(data, seed=0, branching=2, max_depth=2)
    with pytest.raises(AssertionError):
        _replay(data, seed=5, branching=3, max_depth=2)


def test_tree_cli_reports_when_branching_and_depth_are_one(monkeypatch, tmp_path):
    data = _run_tree_cli(
        monkeypatch, tmp_path,
        "--planner-seed", "5", "--tree-branching", "1", "--tree-max-depth", "1",
        "--max-iterations", "6",
    )
    # Root plus one child: the tree is exhausted after two runs and reports.
    assert len(data["runs"]) == 2
    last = data["runs"][-1]["planner_decision"]
    assert (last["action"], last["source"]) == ("report", "tree_search")
    assert [n["depth"] for n in data["tree"]] == [0, 1]
    _replay(data, seed=5, branching=1, max_depth=1)


@pytest.mark.parametrize(
    ("flags", "message"),
    [
        (
            ["--strategy", "tree", "--planner-diagnostics"],
            "--planner-diagnostics requires the ReAct planner",
        ),
        (
            ["--tree-branching", "2"],
            "--tree-branching and --tree-max-depth require --strategy tree",
        ),
        (
            ["--strategy", "random", "--tree-max-depth", "2"],
            "--tree-branching and --tree-max-depth require --strategy tree",
        ),
        (
            ["--strategy", "tree", "--tree-branching", "0"],
            "--tree-branching must be at least 1",
        ),
        (
            ["--strategy", "tree", "--tree-max-depth", "0"],
            "--tree-max-depth must be at least 1",
        ),
        (
            ["--strategy", "tree", "--planner-seed", "-1"],
            "--planner-seed must be nonnegative",
        ),
    ],
)
def test_reject_incompatible_tree_options(monkeypatch, tmp_path, capsys, flags, message):
    monkeypatch.setattr(
        sys, "argv", ["run_experiment_loop.py", "--data-root", str(tmp_path), *flags]
    )
    with pytest.raises(SystemExit) as error:
        asyncio.run(cli.main())
    assert error.value.code == 2
    assert message in capsys.readouterr().err
    