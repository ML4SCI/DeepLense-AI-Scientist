"""scripts/run_multi_seed.py records the architecture of the run it reports.

The planner may switch the architecture during tuning (``design_model``, e.g.
resnet34 -> resnet18). The reported val/test numbers come from the best-val
run, so the result must also say which architecture that run trained, and
whether it is a different model from the starting one.
"""

import asyncio
import importlib.util
import os
import types
from pathlib import Path

import pytest

from dlens.agents._scripted_planner import make_scripted_planner_model
from dlens.schemas._downstream import DatasetRef, InferResult, TrainResult
from dlens.schemas._model_design import ArchFamily, ArchitectureSpec

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPT_PATH = REPO_ROOT / "scripts" / "run_multi_seed.py"

CLASSES = ["no_sub", "cdm", "vortex"]
N = 30
# Validation accuracy of each trained model, by the (name, family) it was built from.
ACCURACY = {
    ("resnet34", "resnet"): 0.8,
    ("resnet34", "cnn"): 0.9,
    ("resnet18", "resnet"): 0.9,
    ("cnn_medium_s4", "cnn"): 0.7,
    # A searched spec (explicit depths/widths), as Experiment B's search returns.
    ("searched", "resnet"): 0.6,
    ("relabelled", "resnet"): 0.9,
}


class FakeTrain:
    """Records the accuracy of the built model in a file instead of training."""

    def __init__(self, output_root, seed):
        self.root = output_root
        os.makedirs(output_root, exist_ok=True)
        self.count = 0

    def train(self, dataset, arch, cfg):
        self.count += 1
        path = os.path.join(self.root, f"run{self.count}.txt")
        Path(path).write_text(str(ACCURACY[(arch.name, arch.family.value)]))
        return TrainResult(
            run_id=f"r{self.count}", weights_path=path, backend="fake", num_classes=3,
            metrics={"train_accuracy": 1.0, "final_loss": 0.1},
        )


class FakeInfer:
    def infer(self, weights_path, dataset):
        correct = round(float(Path(weights_path).read_text()) * N)
        labels = [i % 3 for i in range(N)]
        preds = [y if i < correct else (y + 1) % 3 for i, y in enumerate(labels)]
        return InferResult(
            run_id="i", num_samples=N, num_classes=3, predictions=preds,
            true_labels=labels, accuracy=correct / N, backend="fake",
        )


@pytest.fixture
def module(monkeypatch):
    spec = importlib.util.spec_from_file_location(SCRIPT_PATH.stem, SCRIPT_PATH)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    monkeypatch.setattr(mod, "TorchTrainBackend", FakeTrain)
    monkeypatch.setattr(mod, "TorchInferBackend", FakeInfer)
    monkeypatch.setattr(
        mod, "evaluate_on_test",
        lambda run_id, weights, root, classes: {
            "test_accuracy": float(Path(weights).read_text()), "test_macro_auc": None,
        },
    )
    monkeypatch.setattr(mod, "collect_checkpoints", lambda run_dir, root: [])
    monkeypatch.setattr(mod, "save_predictions", lambda *a, **k: None)
    monkeypatch.setattr(mod, "environment_info", lambda llm_id: {})
    return mod


def _ref():
    return DatasetRef(root="/nonexistent", class_names=CLASSES, image_shape=(64, 64),
                      num_samples=N)


def _experiment_a(mod, tmp_path, decisions):
    ref = _ref()
    args = types.SimpleNamespace(
        seeds=[0], tune_epochs=1, tune_iterations=3, train_dir="train",
        val_dir="val", test_root="test",
    )
    rows = asyncio.run(mod.experiment_a(
        args, CLASSES, ref, ref, make_scripted_planner_model(decisions), "scripted",
        str(tmp_path),
    ))
    return {row["run_id"]: row for row in rows}


def test_row_names_the_architecture_the_reported_run_trained(module, tmp_path):
    # The planner takes the prompt's design_model option on the resnet34 arm.
    switch = [{"action": "design_model", "rationale": "try the smaller preset",
               "updated_params": {"architecture": {"name": "resnet18"}}}]
    row = _experiment_a(module, tmp_path, switch)["expA_resnet34_seed0"]

    # The reported numbers are the resnet18 run's ...
    assert row["best_iteration"] == 1
    assert row["val_accuracy"] == pytest.approx(0.9)
    assert row["test"]["test_accuracy"] == pytest.approx(0.9)
    # ... so the row must say so, while still naming the arm it belongs to.
    assert row["architecture"] == "resnet34"
    assert row["best_architecture"] == "resnet18"
    assert row["architecture_changed"] is True
    assert row["best_architecture_spec"]["name"] == "resnet18"
    assert row["best_architecture_spec"] == (
        row["trajectory"][row["best_iteration"]]["architecture"]
    )


def test_row_keeps_the_starting_architecture_when_the_planner_does_not_switch(
    module, tmp_path,
):
    rows = _experiment_a(module, tmp_path, decisions=[])

    for run_id, name in (("expA_cnn_medium_s4_seed0", "cnn_medium_s4"),
                         ("expA_resnet34_seed0", "resnet34")):
        assert rows[run_id]["architecture"] == name
        assert rows[run_id]["best_architecture"] == name
        assert rows[run_id]["architecture_changed"] is False


def _tune_searched_spec(mod, tmp_path, run_id, decisions):
    """Tune a searched spec the way Experiment B tunes the search winner."""
    ref = _ref()
    winner = ArchitectureSpec(
        name="searched", family=ArchFamily.RESNET, input_shape=(64, 64), channels=1,
        num_classes=3, depths=[1, 1], widths=[16, 32],
    )
    return asyncio.run(mod.tune_and_test(
        run_id=run_id, run_dir=str(tmp_path), arch=winner, train_ref=ref, val_ref=ref,
        test_root="test", classes=CLASSES, llm=make_scripted_planner_model(decisions),
        seed=0, tune_epochs=1, tune_iterations=3,
    ))


def test_family_only_switch_is_reported_as_a_changed_architecture(module, tmp_path):
    # Same preset name, same no-depths state, but a plain convnet instead of a ResNet.
    ref = _ref()
    start = ArchitectureSpec(
        name="resnet34", family=ArchFamily.RESNET, input_shape=(64, 64), channels=1,
        num_classes=3,
    )
    switch = [{"action": "design_model", "rationale": "try a plain convnet",
               "updated_params": {"architecture": {"family": "cnn"}}}]
    res = asyncio.run(module.tune_and_test(
        run_id="family_only_switch", run_dir=str(tmp_path), arch=start, train_ref=ref,
        val_ref=ref, test_root="test", classes=CLASSES,
        llm=make_scripted_planner_model(switch), seed=0, tune_epochs=1, tune_iterations=3,
    ))

    assert res["best_iteration"] == 1
    assert res["val_accuracy"] == pytest.approx(0.9)
    # The name alone cannot show the switch ...
    assert res["best_architecture"] == "resnet34"
    # ... the built model can.
    assert res["architecture_changed"] is True
    assert res["best_architecture_spec"]["family"] == "cnn"
    assert res["best_architecture_spec"]["depths"] is None


def test_new_name_on_the_same_model_is_not_a_changed_architecture(module, tmp_path):
    # Explicit depths/widths win over the name, so only the label and the dropout
    # change here. The dropout change is what makes the loop retrain.
    relabel = [{"action": "design_model", "rationale": "rename and regularize",
                "updated_params": {"architecture": {"name": "relabelled"},
                                   "dropout": 0.3}}]
    res = _tune_searched_spec(module, tmp_path, "relabel_same_model", relabel)

    assert res["best_iteration"] == 1
    assert res["best_architecture"] == "relabelled"
    assert res["architecture_changed"] is False
