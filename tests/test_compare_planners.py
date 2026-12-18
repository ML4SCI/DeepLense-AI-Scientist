"""Offline checks for the paired planner comparison."""

import asyncio
import json
from pathlib import Path

import numpy as np
import pytest

from dlens.agents._scripted_planner import make_scripted_planner_model
from dlens.schemas._downstream import InferResult
from dlens.tools._training import MockTrainBackend
from scripts import compare_planners as cli


def _run(out, *args):
    assert asyncio.run(cli.main(["--out-dir", str(out), *args])) == 0
    return json.loads((out / "comparison.json").read_text(encoding="utf-8"))


@pytest.mark.parametrize("budget,completed", [(1, 1), (2, 2), (6, 3)])
def test_mock_uses_same_budget_and_stop_guards(tmp_path, monkeypatch, budget, completed):
    def unexpected(*args, **kwargs):
        pytest.fail("Mock comparison attempted to use real resources")

    for name in ("build_llm", "build_dataset_ref", "TorchTrainBackend", "TorchInferBackend"):
        monkeypatch.setattr(cli, name, unexpected)
    report = _run(tmp_path / "out", "--mock", "--seeds", "9", "--max-runs", str(budget))
    assert report["mode"] == "mock" and report["react_model"] == "scripted"
    assert report["max_runs"] == budget
    (group,) = report["runs"]
    assert set(group) == {"random", "react"}
    assert group["random"]["stop_reason"] == group["react"]["stop_reason"]
    for row in group.values():
        assert row["training_runs"] == len(row["trajectory"]) == completed
        assert row["best_iteration"] == 0  # earliest tie
        assert row["provenance"]["backend"] == "mock"
        assert row["epochs_run"] == sum(t["epochs_run"] for t in row["trajectory"])
        assert 0 <= row["training_seconds"] <= row["wall_seconds"]
        assert row["trajectory"][-1]["decision"]["source"] == "loop_guard"
        assert report["summary"]["arms"][row["arm"]]["test_accuracy"]["ci95"] is None
    if budget > 1:
        assert group["random"]["trajectory"][0]["decision"]["source"] == "random_search"


def test_real_path_pairs_seeds_and_tests_only_selected_checkpoint(tmp_path, monkeypatch):
    for split in ("train_small", "val", "test"):
        (tmp_path / split).mkdir()
        for name in ("a", "b"):
            np.save(tmp_path / split / f"{name}_0.npy", np.zeros((8, 8)))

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
            else:
                assert Path(dataset.root).name == "val"
                correct = [0, 2, 1][int(path.name)]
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
    out = tmp_path / "results"
    report = _run(
        out,
        "--data-root",
        str(tmp_path),
        "--test-root",
        str(tmp_path / "test"),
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
    )
    assert report["seeds"] == [7, 1, 4]
    assert len(report["runs"]) == 3
    assert len(trained) == 12
    assert len(tested) == 6
    for i, group in enumerate(report["runs"]):
        seed = report["seeds"][i]
        react, random = group["react"], group["random"]
        assert react["seed"] == random["seed"] == seed
        assert react["training_runs"] == 1 and random["training_runs"] == 3
        assert random["epochs_run"] == 3
        assert [t["best_val_accuracy"] for t in random["trajectory"]] == [0, 0.5, 0.5]
        assert react["best_val_accuracy"] == 0.0
        assert react["stop_reason"] == "Stop early"
        assert out / "react" / f"seed_{seed}" / "0" in tested
        assert out / "random" / f"seed_{seed}" / "1" in tested
        calls = [r for r in trained if r[0] == seed]
        assert len(calls) == 4
        assert calls[0][2:] == calls[1][2:]
    summary = report["summary"]
    assert summary["arms"]["random"]["best_val_accuracy"]["n"] == 3
    diff = summary["paired_minus_random"]["react"]
    assert diff["matched_runs"] == [1, 1, 1]
    assert diff["matched_best_val_accuracy"]["values"] == [0.0] * 3
    assert diff["best_val_accuracy"]["values"] == [-0.5] * 3
    assert diff["test_accuracy"]["values"] == [-0.25, 0.25, 0.0]
    lo, hi = diff["test_accuracy"]["ci95"]
    assert lo < 0 < hi


@pytest.mark.parametrize("params", [{"name": "resnet18"}, {"training": {"optimizer": "sgd"}}])
def test_out_of_scope_decision_is_recorded_without_retraining(tmp_path, monkeypatch, params):
    proposal = {"action": "train", "updated_params": params, "rationale": "Try this"}
    monkeypatch.setattr(
        cli, "make_scripted_planner_model", lambda _: make_scripted_planner_model([proposal])
    )
    report = _run(tmp_path / "out", "--mock", "--seeds", "0")
    row = report["runs"][0]["react"]
    assert row["training_runs"] == 1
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
