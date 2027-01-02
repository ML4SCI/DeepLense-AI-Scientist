"""A failed scripts/run_multi_seed.py campaign keeps the results of its finished runs (#1243)."""

import asyncio
import builtins
import json
import sys
from types import SimpleNamespace

import pytest
from pydantic_ai.exceptions import ModelHTTPError
from pydantic_ai.messages import ModelResponse, ToolCallPart
from pydantic_ai.models.function import FunctionModel

from dlens.agents._architecture_search import SearchCallError
from dlens.agents._experiment_loop import PlannerCallError
from dlens.schemas._downstream import DatasetRef
from dlens.tools._inference import MockInferBackend
from dlens.tools._training import MockTrainBackend
from scripts import run_multi_seed as script

COMPLETE_FILES = ("manifest.json", "seed_summary.json", "README.md",
                  "experiment_a_full.json", "experiment_b_full.json")


@pytest.fixture
def campaign(monkeypatch, tmp_path):
    """Runs main() offline. ``fail_after[part]`` breaks that part after N finished runs."""
    fail_after = {}
    opened = []

    def failing(part):
        return script.GUARD.evaluations == fail_after.get(part)

    def planner(messages, info):
        if failing("planner"):
            raise ModelHTTPError(status_code=429, model_name="fake", body="rate limit")
        decision = {"action": "report", "rationale": "done", "updated_params": {}}
        return ModelResponse(parts=[ToolCallPart(info.output_tools[0].name, decision)])

    class FakeTrain(MockTrainBackend):
        def __init__(self, output_root, seed):
            pass

        def train(self, dataset, architecture, config):
            if failing("training"):
                raise RuntimeError("out of memory")
            return super().train(dataset, architecture, config)

    class FakeSearch:
        def __init__(self, **kwargs):
            pass

        async def search(self, *, train_ref, **kwargs):
            if failing("search"):
                error = ModelHTTPError(status_code=429, model_name="fake", body="rate limit")
                raise SearchCallError("judge call failed in round 2", result=None) from error
            winner = script.spec_of(script.CNN_MEDIUM_S4, train_ref.image_shape, 3)
            return SimpleNamespace(
                winner=winner, proposed=[winner], model_dump=lambda mode: {},
                winner_eval=SimpleNamespace(params_m=0.1, val_accuracy=0.8),
            )

    def dataset_ref(root, classes):
        opened.append(root)
        return DatasetRef(root=root, class_names=classes, image_shape=(16, 16), num_samples=12)

    for split in ("train", "val", "test"):
        (tmp_path / split).mkdir()
    monkeypatch.setattr(script, "GUARD", script.TestSetGuard())
    monkeypatch.setattr(script, "build_llm", lambda: FunctionModel(planner))
    monkeypatch.setattr(script, "_llm_model_id", lambda: "fake")
    monkeypatch.setattr(script, "dataset_ref", dataset_ref)
    monkeypatch.setattr(script, "TorchTrainBackend", FakeTrain)
    monkeypatch.setattr(script, "TorchInferBackend", MockInferBackend)
    monkeypatch.setattr(script, "ArchitectureSearch", FakeSearch)

    def run(*flags, **failures):
        fail_after.update(failures)
        monkeypatch.setattr(sys, "argv", [
            "run_multi_seed.py", "--data-root", str(tmp_path),
            "--test-root", str(tmp_path / "test"),
            "--artifact-root", str(tmp_path / "out"), *flags,
        ])
        return asyncio.run(script.main())

    return SimpleNamespace(
        run=run, out=tmp_path / "out",
        test_openings=lambda: opened.count(str(tmp_path / "test")),
    )


def _load_partial(out):
    assert not [name for name in COMPLETE_FILES if (out / name).exists()]
    manifest = json.loads((out / "manifest.partial.json").read_text())
    summary = json.loads((out / "seed_summary.partial.json").read_text())
    assert manifest["completed"] is False
    assert summary["completed"] is False
    return manifest, summary


def _run_ids(rows):
    return [row["run_id"] for row in rows]


def test_failed_planner_call_keeps_the_finished_runs(campaign):
    with pytest.raises(PlannerCallError):
        campaign.run("--seeds", "2,10", "--skip-b", planner=3)

    manifest, summary = _load_partial(campaign.out)
    assert manifest["error_class"] == "ModelHTTPError"
    assert manifest["failed_run_id"] == "expA_resnet34_seed10"
    assert _run_ids(manifest["experiment_a"]) == [
        "expA_cnn_medium_s4_seed2", "expA_cnn_medium_s4_seed10", "expA_resnet34_seed2",
    ]
    assert manifest["experiment_b"] == []
    assert summary["experiment_a"]["cnn_medium_s4"]["test_accuracy"]["seeds"] == [2, 10]
    assert summary["experiment_a_paired"]["missing_arm_seeds"] == [{
        "seed": 10, "missing_architecture": "resnet34",
        "reason": "resnet34 missing or unsuccessful",
    }]

    failed_run = campaign.out / "experiment_a" / "expA_resnet34_seed10"
    trajectory = json.loads((failed_run / "trajectory.partial.json").read_text())
    assert [step["iteration"] for step in trajectory] == [0]
    assert trajectory[0]["val_accuracy"] is not None
    assert not (failed_run / "metrics.json").exists()
    assert manifest["test_evaluations"] == campaign.test_openings() == 3


def test_failed_first_training_run_keeps_the_finished_runs(campaign):
    with pytest.raises(RuntimeError, match="^out of memory$"):
        campaign.run("--seeds", "0,1", "--skip-b", training=2)

    manifest, _ = _load_partial(campaign.out)
    assert manifest["error_class"] == "RuntimeError"
    assert manifest["failed_run_id"] == "expA_resnet34_seed0"
    assert _run_ids(manifest["experiment_a"]) == [
        "expA_cnn_medium_s4_seed0", "expA_cnn_medium_s4_seed1",
    ]
    failed_run = campaign.out / "experiment_a" / "expA_resnet34_seed0"
    assert not (failed_run / "trajectory.partial.json").exists()
    assert manifest["test_evaluations"] == campaign.test_openings() == 2


def test_failure_in_experiment_b_keeps_experiment_a(campaign):
    with pytest.raises(SearchCallError):
        campaign.run("--seeds", "0", "--pipeline-runs", "3", search=3)

    manifest, summary = _load_partial(campaign.out)
    assert manifest["error_class"] == "ModelHTTPError"
    assert manifest["failed_run_id"] == "expB_run1_seed0"
    assert _run_ids(manifest["experiment_a"]) == [
        "expA_cnn_medium_s4_seed0", "expA_resnet34_seed0",
    ]
    assert _run_ids(manifest["experiment_b"]) == ["expB_run0_seed0"]
    assert summary["experiment_a_paired"]["missing_arm_seeds"] == []
    assert summary["experiment_b"]["test_accuracy"]["n_runs"] == 1
    assert manifest["test_evaluations"] == campaign.test_openings() == 3


def test_completed_campaign_writes_no_partial_files(campaign):
    assert campaign.run("--seeds", "0", "--pipeline-runs", "1") == 0

    assert not list(campaign.out.rglob("*.partial.json"))
    assert all((campaign.out / name).is_file() for name in COMPLETE_FILES)
    for name in ("manifest.json", "seed_summary.json"):
        assert "completed" not in json.loads((campaign.out / name).read_text())


def test_failed_test_evaluation_keeps_trajectory_partial(campaign, monkeypatch, tmp_path):
    """An empty test folder fails in evaluate_on_test() after tuning finishes (#1344)."""
    test_root = str(tmp_path / "test")
    base_dataset_ref = script.dataset_ref

    def empty_test_ref(root, classes):
        if root == test_root:
            raise ValueError(f"No .npy samples found under {root!r} for class(es) {classes}")
        return base_dataset_ref(root, classes)

    monkeypatch.setattr(script, "dataset_ref", empty_test_ref)

    with pytest.raises(ValueError, match="No .npy samples found"):
        campaign.run("--seeds", "0", "--skip-b")

    manifest, _ = _load_partial(campaign.out)
    assert manifest["error_class"] == "ValueError"
    assert manifest["failed_run_id"] == "expA_cnn_medium_s4_seed0"
    assert manifest["experiment_a"] == []
    assert manifest["test_evaluations"] == 1

    failed_run = campaign.out / "experiment_a" / "expA_cnn_medium_s4_seed0"
    trajectory = json.loads((failed_run / "trajectory.partial.json").read_text())
    assert [step["iteration"] for step in trajectory] == [0]
    assert trajectory[0]["val_accuracy"] is not None
    assert not (failed_run / "predictions_test.json").exists()
    assert not (failed_run / "metrics.json").exists()


def test_failed_post_test_validation_keeps_trajectory_partial(campaign, monkeypatch):
    """If validation after test evaluation fails, trajectory.partial.json is still saved."""
    failed_run = campaign.out / "experiment_a" / "expA_cnn_medium_s4_seed0"

    class FailingPostTestInfer(MockInferBackend):
        def infer(self, weights_path, dataset):
            if (failed_run / "predictions_test.json").is_file():
                raise OSError("disk full")
            return super().infer(weights_path, dataset)

    monkeypatch.setattr(script, "TorchInferBackend", FailingPostTestInfer)

    with pytest.raises(OSError, match="^disk full$"):
        campaign.run("--seeds", "0", "--skip-b")

    manifest, _ = _load_partial(campaign.out)
    assert manifest["error_class"] == "OSError"
    assert manifest["failed_run_id"] == "expA_cnn_medium_s4_seed0"
    assert manifest["experiment_a"] == []

    trajectory = json.loads((failed_run / "trajectory.partial.json").read_text())
    assert [step["iteration"] for step in trajectory] == [0]
    assert trajectory[0]["val_accuracy"] is not None
    assert (failed_run / "predictions_test.json").is_file()
    assert not (failed_run / "metrics.json").exists()


def test_keyboard_interrupt_during_test_eval_writes_no_trajectory(campaign, monkeypatch):
    """Ctrl+C during test evaluation propagates without writing trajectory.partial.json."""
    def interrupt(*args, **kwargs):
        raise KeyboardInterrupt()

    monkeypatch.setattr(script, "evaluate_on_test", interrupt)

    with pytest.raises(KeyboardInterrupt):
        campaign.run("--seeds", "0", "--skip-b")

    failed_run = campaign.out / "experiment_a" / "expA_cnn_medium_s4_seed0"
    assert not (failed_run / "trajectory.partial.json").exists()
    assert not (failed_run / "predictions_test.json").exists()
    assert not (failed_run / "metrics.json").exists()


def test_completed_campaign_writes_utf8_readme_under_cp932_locale(campaign, monkeypatch):
    """README.md is UTF-8 even where the locale encoding can't encode its em dash (#1335)."""

    def cp932_open(file, mode="r", *args, encoding=None, **kwargs):
        if "b" not in mode and encoding is None:
            encoding = "cp932"
        return builtins.open(file, mode, *args, encoding=encoding, **kwargs)

    monkeypatch.setattr(script, "open", cp932_open, raising=False)

    assert campaign.run("--seeds", "0", "--pipeline-runs", "1") == 0

    assert (campaign.out / "README.md").read_text(encoding="utf-8") == script.MANIFEST_README
    for name in ("experiment_a_full.json", "experiment_b_full.json", "seed_summary.json"):
        assert (campaign.out / name).is_file()
