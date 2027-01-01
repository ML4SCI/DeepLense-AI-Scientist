"""Offline checks for the paired planner comparison."""

import asyncio
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from dlens.agents._random_planner import RandomSearchPlannerStrategy
from dlens.agents._scripted_planner import make_scripted_planner_model
from dlens.agents._tree_planner import TreeSearchPlannerStrategy
from dlens.schemas._downstream import AnalysisResult, InferResult
from dlens.schemas._experiment import ExperimentRun, ExperimentState
from dlens.schemas._model_design import TrainingConfig
from dlens.tools._training import MockTrainBackend, TrainingDivergedError
from scripts import compare_planners as cli


def _run(out, *args):
    assert asyncio.run(cli.main(["--out-dir", str(out), *args])) == 0
    return json.loads((out / "comparison.json").read_text(encoding="utf-8"))


@pytest.mark.parametrize("budget,completed", [(1, 1), (2, 2), (6, 3)])
@pytest.mark.parametrize("include_tree", [False, True])
def test_mock_uses_same_budget_and_stop_guards(
    tmp_path, monkeypatch, budget, completed, include_tree
):
    def unexpected(*args, **kwargs):
        pytest.fail("Mock comparison attempted to use real resources")

    for name in ("build_llm", "build_dataset_ref", "TorchTrainBackend", "TorchInferBackend"):
        monkeypatch.setattr(cli, name, unexpected)
    flags = ["--include-tree"] if include_tree else []
    # At this seed no arm goes back to an earlier setup, so every iteration trains.
    report = _run(tmp_path / "out", "--mock", "--seeds", "8", "--max-runs", str(budget), *flags)
    assert report["mode"] == "mock" and report["react_model"] == "scripted"
    assert report["max_runs"] == budget
    (group,) = report["runs"]
    assert set(group) == ({"random", "react", "tree"} if include_tree else {"random", "react"})
    assert set(report["summary"]) == {"arms", "paired_minus_random"}
    assert group["random"]["stop_reason"] == group["react"]["stop_reason"]
    for row in group.values():
        assert row["training_runs"] == len(row["trajectory"]) == completed
        assert row["best_iteration"] == 0  # earliest tie
        assert row["provenance"]["backend"] == "mock"
        assert row["epochs_run"] == sum(t["epochs_run"] for t in row["trajectory"])
        assert 0 <= row["training_seconds"] <= row["wall_seconds"]
        assert 0 <= row["planner_seconds"] <= row["wall_seconds"] - row["training_seconds"]
        if budget == 1:
            assert row["planner_seconds"] == 0
        assert not row["stopped_out_of_scope"]
        assert row["trajectory"][-1]["decision"]["source"] == "loop_guard"
        assert report["summary"]["arms"][row["arm"]]["test_accuracy"]["ci95"] is None
    if budget > 1:
        assert group["random"]["trajectory"][0]["decision"]["source"] == "random_search"
    if include_tree:
        tree = group["tree"]
        assert tree["stop_reason"] == group["random"]["stop_reason"]
        assert sum(node["evaluated"] for node in tree["tree"]) == completed
        assert tree["tree"][0]["depth"] == 0
        assert (tree["tree_branching"], tree["tree_max_depth"]) == (3, 3)
        if budget > 1:
            assert tree["trajectory"][0]["decision"]["source"] == "tree_search"
    else:
        assert not (tmp_path / "out" / "tree").exists()
        assert set(report["summary"]["paired_minus_random"]) == {"react"}


def _use_timed_backend(monkeypatch, durations, *, diverge_on=None):
    """Replace the clock and the mock backend so training call i takes durations[i] seconds."""
    clock = SimpleNamespace(now=0.0)

    class Backend(MockTrainBackend):
        def __init__(self):
            super().__init__()
            self.calls = 0

        def train(self, dataset, architecture, config):
            clock.now += durations[self.calls]
            self.calls += 1
            if self.calls == diverge_on:
                raise TrainingDivergedError("loss is nan")
            return super().train(dataset, architecture, config)

    monkeypatch.setattr(cli, "time", SimpleNamespace(perf_counter=lambda: clock.now))
    monkeypatch.setattr(cli, "MockTrainBackend", Backend)


def test_diverged_call_counts_toward_training_seconds(tmp_path, monkeypatch):
    _use_timed_backend(monkeypatch, [1.0, 2.0, 4.0], diverge_on=3)
    report = _run(tmp_path / "out", "--mock", "--seeds", "0", "--max-runs", "4")
    for arm, row in report["runs"][0].items():
        assert "training diverged" in row["stop_reason"]
        assert row["training_seconds"] == row["wall_seconds"] == 7.0
        assert row["diverged_training_seconds"] == 4.0
        # The diverged call isn't a completed run, so it stays out of the trajectory.
        assert row["training_runs"] == len(row["trajectory"]) == 2
        assert [step["training_seconds"] for step in row["trajectory"]] == [1.0, 2.0]
        summary = report["summary"]["arms"][arm]
        assert summary["training_seconds"]["values"] == [7.0]
        assert summary["diverged_training_seconds"]["values"] == [4.0]


def test_training_seconds_unchanged_without_divergence(tmp_path, monkeypatch):
    _use_timed_backend(monkeypatch, [1.0, 2.0, 4.0])
    report = _run(tmp_path / "out", "--mock", "--seeds", "0", "--max-runs", "3")
    for arm, row in report["runs"][0].items():
        assert row["training_seconds"] == 7.0
        assert row["diverged_training_seconds"] == 0.0
        assert row["training_runs"] == len(row["trajectory"]) == 3
        assert [step["training_seconds"] for step in row["trajectory"]] == [1.0, 2.0, 4.0]
        summary = report["summary"]["arms"][arm]
        assert summary["diverged_training_seconds"]["values"] == [0.0]


def test_returning_to_a_measured_config_costs_no_training(tmp_path, monkeypatch):
    # At seed 9 the random planner's second move takes its first one back.
    _use_timed_backend(monkeypatch, [1.0, 2.0, 4.0])
    report = _run(tmp_path / "out", "--mock", "--seeds", "9", "--max-runs", "3")
    row = report["runs"][0]["random"]
    first, _, repeat = row["trajectory"]
    assert repeat["training_config"] == first["training_config"]
    assert repeat["reused_from_iteration"] == 0 and "reused_from_iteration" not in first
    assert repeat["val_accuracy"] == first["val_accuracy"]
    assert [step["training_seconds"] for step in row["trajectory"]] == [1.0, 2.0, 0.0]
    assert row["training_seconds"] == 3.0
    assert row["training_runs"] == 2
    assert repeat["epochs_run"] == 0
    assert row["epochs_run"] == first["epochs_run"] + row["trajectory"][1]["epochs_run"]


def test_matched_comparison_counts_training_runs_not_reused_ones():
    def arm(*steps):
        rows = [
            {"best_val_accuracy": best, **({"reused_from_iteration": 0} if reused else {})}
            for best, reused in steps
        ]
        return {
            "best_val_accuracy": rows[-1]["best_val_accuracy"],
            "test_accuracy": 0.5,
            "training_runs": sum(not reused for _, reused in steps),
            "trajectory": rows,
        }

    # Both arms trained three setups; "a" also went back to its first one in between.
    a = arm((0.5, False), (0.5, False), (0.5, True), (0.75, False))
    b = arm((0.25, False), (0.5, False), (0.5, False))
    diff = cli._paired_difference([{"a": a, "b": b}], "a", "b")
    assert diff["matched_runs"] == [3]
    assert diff["matched_best_val_accuracy"]["values"] == [0.25]


@pytest.fixture
def data_root(tmp_path):
    for split in ("train_small", "val", "test"):
        (tmp_path / split).mkdir()
        for name in ("a", "b"):
            np.save(tmp_path / split / f"{name}_0.npy", np.zeros((8, 8)))
    return tmp_path


def test_model_setup_failure_leaves_output_path_available(data_root, monkeypatch):
    def missing_credentials(model):
        raise RuntimeError("Missing credentials")

    monkeypatch.setattr(cli, "build_llm", missing_credentials)
    out = data_root / "out"
    with pytest.raises(RuntimeError, match="Missing credentials"):
        _run(
            out,
            "--data-root",
            str(data_root),
            "--test-root",
            str(data_root / "test"),
            "--classes",
            "a,b",
        )
    assert not out.exists()


@pytest.mark.parametrize("include_tree", [False, True])
def test_failure_preserves_previous_seeds_and_completed_arm(tmp_path, monkeypatch, include_tree):
    original = cli._run_arm

    async def fail_late(**kwargs):
        if kwargs["seed"] == 1 and kwargs["arm"] == "random":
            raise RuntimeError("Interrupted comparison")
        return await original(**kwargs)

    monkeypatch.setattr(cli, "_run_arm", fail_late)
    out = tmp_path / "out"
    flags = ["--include-tree"] if include_tree else []
    with pytest.raises(RuntimeError, match="Interrupted comparison"):
        _run(out, "--mock", "--seeds", "7,1", "--max-runs", "1", *flags)
    finished = [("react", 7), ("random", 7), ("react", 1)]
    if include_tree:
        finished.append(("tree", 7))
    for arm, seed in finished:
        row = json.loads((out / arm / f"seed_{seed}.json").read_text(encoding="utf-8"))
        assert (row["arm"], row["seed"]) == (arm, seed)
    assert not (out / "random" / "seed_1.json").exists()
    assert not (out / "comparison.json").exists()
    assert not list(out.rglob("*.tmp"))


def test_invalid_summary_leaves_no_partial_report(tmp_path, monkeypatch):
    monkeypatch.setattr(cli, "_summary", lambda groups: {"bad": float("nan")})
    out = tmp_path / "out"
    with pytest.raises(ValueError, match="Out of range float"):
        _run(out, "--mock", "--seeds", "1", "--max-runs", "1")
    assert not (out / "comparison.json").exists()
    assert not list(out.rglob("*.tmp"))


@pytest.mark.parametrize("include_tree", [False, True])
def test_real_path_pairs_seeds_and_tests_only_selected_checkpoint(
    data_root, monkeypatch, include_tree
):
    trained = []
    tested = []

    class Train(MockTrainBackend):
        def __init__(self, output_root, seed):
            self.seed = seed
            self.root = Path(output_root)
            self.iteration = 0

        def train(self, dataset, architecture, config):
            assert Path(dataset.root).name == "train_small"
            trained.append((self.seed, self.root, architecture, config))
            result = super().train(dataset, architecture, config)
            result.weights_path = str(self.root / str(self.iteration))
            result.epochs_run = 1  # Actual epochs can differ from configured epochs.
            self.iteration += 1
            return result

    class Infer:
        def infer(self, weights_path, dataset):
            path = Path(weights_path)
            if Path(dataset.root).name == "test":
                tested.append(path)
                correct = (
                    2
                    if path.parts[-3] == "react"
                    else {
                        "seed_7": 3,
                        "seed_1": 1,
                        "seed_4": 2,
                    }[path.parent.name]
                )
                if path.parts[-3] == "tree":
                    correct += 1
            else:
                assert Path(dataset.root).name == "val"
                trajectory = [0, 3] if path.parts[-3] == "tree" else [0, 2, 1]
                correct = trajectory[int(path.name)]
            return InferResult(
                run_id="stub",
                num_samples=4,
                num_classes=2,
                true_labels=[0, 1, 0, 1],
                predictions=[i % 2 if i < correct else 1 - i % 2 for i in range(4)],
            )

    def scripted(model):
        assert model == "offline"
        return make_scripted_planner_model([{"action": "stop", "rationale": "Stop early"}])

    monkeypatch.setattr(cli, "build_llm", scripted)
    monkeypatch.setattr(cli, "TorchTrainBackend", Train)
    monkeypatch.setattr(cli, "TorchInferBackend", Infer)
    out = data_root / "results"
    flags = (
        ["--include-tree", "--tree-branching", "1", "--tree-max-depth", "1"] if include_tree else []
    )
    report = _run(
        out,
        "--data-root",
        str(data_root),
        "--test-root",
        str(data_root / "test"),
        "--classes",
        "a,b",
        "--model",
        "offline",
        "--epochs",
        "5",
        "--max-runs",
        "3",
        "--seeds",
        "7,1,4",
        *flags,
    )
    assert report["seeds"] == [7, 1, 4]
    assert len(report["runs"]) == 3
    assert len(trained) == (18 if include_tree else 12)
    assert len(tested) == (9 if include_tree else 6)
    for i, group in enumerate(report["runs"]):
        seed = report["seeds"][i]
        react, random = group["react"], group["random"]
        assert react["seed"] == random["seed"] == seed
        for arm, row in group.items():
            saved = out / arm / f"seed_{seed}.json"
            assert json.loads(saved.read_text(encoding="utf-8")) == row
        assert react["training_runs"] == 1 and random["training_runs"] == 3
        assert random["epochs_run"] == 3
        assert [t["best_val_accuracy"] for t in random["trajectory"]] == [0, 0.5, 0.5]
        assert react["best_val_accuracy"] == 0.0
        assert react["stop_reason"] == "Stop early"
        assert out / "react" / f"seed_{seed}" / "0" in tested
        assert out / "random" / f"seed_{seed}" / "1" in tested
        calls = [r for r in trained if r[0] == seed]
        assert len(calls) == (6 if include_tree else 4)
        assert calls[0][2:] == calls[1][2:]
        if include_tree:
            tree = group["tree"]
            assert tree["seed"] == seed
            assert tree["training_runs"] == 2
            assert tree["epochs_run"] == 2
            assert tree["best_iteration"] == 1
            assert tree["best_val_accuracy"] == 0.75
            assert "Tree search exhausted" in tree["stop_reason"]
            assert out / "tree" / f"seed_{seed}" / "1" in tested
            assert calls[0][2:] == calls[4][2:]
    summary = report["summary"]
    assert summary["arms"]["random"]["best_val_accuracy"]["n"] == 3
    diff = summary["paired_minus_random"]["react"]
    assert diff["matched_runs"] == [1, 1, 1]
    assert diff["matched_best_val_accuracy"]["values"] == [0.0] * 3
    assert diff["best_val_accuracy"]["values"] == [-0.5] * 3
    assert diff["test_accuracy"]["values"] == [-0.25, 0.25, 0.0]
    lo, hi = diff["test_accuracy"]["ci95"]
    assert lo < 0 < hi
    if include_tree:
        assert summary["arms"]["tree"]["training_runs"]["values"] == [2.0] * 3
        diff = summary["paired_minus_random"]["tree"]
        assert diff["matched_runs"] == [2, 2, 2]
        assert diff["matched_best_val_accuracy"]["values"] == [0.25] * 3
        assert diff["best_val_accuracy"]["values"] == [0.25] * 3
        assert diff["test_accuracy"]["ci95"] == [0.25, 0.25]


def test_random_proposals_replay_from_each_training_seed(tmp_path):
    report = _run(tmp_path / "out", "--mock", "--seeds", "7,1", "--max-runs", "3")
    for seed, group in zip((7, 1), report["runs"], strict=True):
        strategy = RandomSearchPlannerStrategy(seed=seed)
        state = ExperimentState(hypothesis="Replay")
        trajectory = group["random"]["trajectory"]
        assert len(trajectory) == 3
        for step in trajectory[:-1]:
            state.runs.append(
                ExperimentRun(
                    iteration=step["iteration"],
                    training_config=TrainingConfig(**step["training_config"]),
                )
            )
            expected = asyncio.run(strategy.decide(state))
            assert step["decision"]["updated_params"] == expected.updated_params


@pytest.mark.parametrize("branching,depth", [(2, 2), (1, 1), (3, 1)])
def test_tree_trace_replays_each_seed_and_setting(tmp_path, branching, depth):
    report = _run(
        tmp_path / "out",
        "--mock",
        "--include-tree",
        "--seeds",
        "7,1",
        "--max-runs",
        "3",
        "--tree-branching",
        str(branching),
        "--tree-max-depth",
        str(depth),
    )
    for seed, group in zip((7, 1), report["runs"], strict=True):
        tree = group["tree"]
        assert (tree["tree_branching"], tree["tree_max_depth"]) == (branching, depth)
        strategy = TreeSearchPlannerStrategy(seed=seed, branching=branching, max_depth=depth)
        state = ExperimentState(hypothesis="Replay")
        for step in tree["trajectory"]:
            state.runs.append(
                ExperimentRun(
                    iteration=step["iteration"],
                    training_config=TrainingConfig(**step["training_config"]),
                    analysis_result=AnalysisResult(
                        accuracy=step["val_accuracy"],
                        confusion_matrix=[[1]],
                        per_class={},
                        summary="replay",
                    ),
                )
            )
            if step["decision"]["source"] == "tree_search":
                expected = asyncio.run(strategy.decide(state))
                assert step["decision"] == expected.model_dump(mode="json")
        strategy.finalize(state)
        assert tree["tree"] == strategy.trace()
        assert sum(n["evaluated"] for n in tree["tree"]) == tree["training_runs"]


@pytest.mark.parametrize("params", [{"name": "resnet18"}, {"training": {"optimizer": "sgd"}}])
def test_out_of_scope_decision_is_recorded_without_retraining(tmp_path, monkeypatch, params):
    proposal = {"action": "train", "updated_params": params, "rationale": "Try this"}
    monkeypatch.setattr(
        cli, "make_scripted_planner_model", lambda _: make_scripted_planner_model([proposal])
    )
    report = _run(tmp_path / "out", "--mock", "--seeds", "0")
    row = report["runs"][0]["react"]
    assert row["training_runs"] == 1
    assert row["stopped_out_of_scope"]
    assert row["trajectory"][0]["decision"]["planner_decision"]["updated_params"] == params


@pytest.mark.parametrize(
    "flag,value",
    [
        ("--seeds", "1,1"),
        ("--seeds", "-1"),
        ("--seeds", "2,"),
        ("--seeds", ""),
        ("--max-runs", "0"),
        ("--epochs", "0"),
        ("--classes", "a,a"),
    ],
)
def test_reject_invalid_protocol_before_running(tmp_path, flag, value):
    with pytest.raises(SystemExit, match="2"):
        _run(tmp_path / "out", "--mock", flag, value)
    assert not (tmp_path / "out").exists()


@pytest.mark.parametrize(
    "flags",
    [
        ["--tree-branching", "2"],
        ["--tree-max-depth", "2"],
        ["--include-tree", "--tree-branching", "0"],
        ["--include-tree", "--tree-max-depth", "-1"],
    ],
)
def test_reject_invalid_tree_options_before_running(tmp_path, flags):
    with pytest.raises(SystemExit, match="2"):
        _run(tmp_path / "out", "--mock", *flags)
    assert not (tmp_path / "out").exists()


@pytest.mark.parametrize(
    "val,test", [("train_small", "test"), ("val", "val"), ("val", "train_small")]
)
def test_reject_reused_directories_before_reading_data(tmp_path, val, test):
    for split in ("train_small", "val", "test"):
        (tmp_path / split).mkdir()
    with pytest.raises(SystemExit, match="2"):
        _run(
            tmp_path / "out",
            "--data-root",
            str(tmp_path),
            "--val-dir",
            val,
            "--test-root",
            str(tmp_path / test),
        )
    assert not (tmp_path / "out").exists()


def test_never_overwrite_existing_results(tmp_path):
    previous = tmp_path / "comparison.json"
    previous.write_text("original", encoding="utf-8")
    with pytest.raises(SystemExit, match="2"):
        _run(tmp_path, "--mock")
    assert previous.read_text(encoding="utf-8") == "original"
