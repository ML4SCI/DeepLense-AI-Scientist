"""Exercise baseline validation through the training CLI with predictable errors."""

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from torch import nn


BASELINE = Path(__file__).resolve().parents[1] / "baselines" / "atal_gupta"


def _load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def trainer(monkeypatch):
    # The CLI imports its sibling by name; resolve it without changing sys.path
    # or leaving a module behind that can affect other tests.
    model_module = _load_module("iterative_model", BASELINE / "iterative_model.py")
    monkeypatch.setitem(sys.modules, "iterative_model", model_module)
    return _load_module("iterative_train", BASELINE / "iterative_train.py")


class ZeroModel(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.anchor = nn.Parameter(torch.zeros(()))

    def forward(self, inputs, timestep):
        # Keep a differentiable path for the real training step while predicting
        # zero regardless of diffusion noise or optimizer updates.
        return torch.zeros_like(inputs[:, :1]) + self.anchor * 0


class ResumeModel(ZeroModel):
    def __init__(self, width):
        super().__init__(width)
        self.register_buffer("prediction", torch.zeros(()))
        self.training_starts = []

    def forward(self, inputs, timestep):
        if self.training:
            self.training_starts.append(float(self.prediction))
            self.prediction.fill_(0.2)
        return super().forward(inputs, timestep) + self.prediction


def _write_pairs(root, samples):
    (root / "LR").mkdir(parents=True)
    (root / "HR").mkdir()
    for index, (size, error) in enumerate(samples):
        name = f"{index:03d}.npy"
        np.save(root / "LR" / name, np.zeros((size // 2, size // 2), dtype=np.float32))
        np.save(root / "HR" / name, np.full((size, size), error, dtype=np.float32))


@pytest.mark.parametrize(
    "samples,batch_size,pair_limit,expected",
    [
        ([(16, 1), (32, 1)], 1, 128, 1.0),
        ([(32, 1), (16, 1)], 1, 128, 1.0),
        ([(16, 1), (32, 2)], 1, 128, 1.8),
        ([(16, 1), (16, 3)], 1, 128, 2.0),
        ([(16, 1), (16, 2), (16, 3)], 2, 128, 2.0),
        ([(16, 1), (16, 2), (16, 3), (16, 100)], 2, 3, 2.0),
        ([(16, 1), (32, 100)], 1, 1, 1.0),
    ],
    ids=["small-large", "large-small", "pixel-weighted", "uniform-sizes",
         "partial-final-batch", "limit-within-batch", "limit-before-large-image"],
)
def test_validation_l1_uses_scored_pixel_count(
    trainer, tmp_path, monkeypatch, samples, batch_size, pair_limit, expected
):
    splits = tmp_path / "splits"
    output = tmp_path / "baseline"
    _write_pairs(splits / "train", [(16, 1)])
    _write_pairs(splits / "val", samples)
    monkeypatch.setattr(trainer, "SimpleUnet", ZeroModel)
    monkeypatch.setattr(sys, "argv", [
        "iterative_train.py", "--splits-root", str(splits), "--out-dir", str(output),
        "--epochs", "1", "--max-train-batches", "1", "--base-width", "8",
        "--batch-size", str(batch_size), "--checkpoint-val-pairs", str(pair_limit),
        "--device", "cpu",
    ])

    trainer.main()

    history = [json.loads(line) for line in (output / "history.jsonl").read_text().splitlines()]
    assert len(history) == 1
    assert history[0]["val_l1"] == pytest.approx(expected)
    for filename in ("last.pt", "best_model.pt"):
        checkpoint = torch.load(output / filename, map_location="cpu", weights_only=True)
        assert checkpoint["epoch"] == 1
        assert checkpoint["val_l1"] == pytest.approx(expected)
        if filename == "last.pt":
            assert checkpoint["best_val_l1"] == pytest.approx(expected)
            assert checkpoint["history"] == history


def _resume_fixture(trainer, tmp_path, monkeypatch, *, earlier_best=False, uniform=False):
    splits, output = tmp_path / "splits", tmp_path / "baseline"
    _write_pairs(splits / "train", [(16, 1)])
    _write_pairs(splits / "val", [(16, 1), (16 if uniform else 32, 1)])
    output.mkdir()
    last_epoch = 2 if earlier_best else 1
    config = {"model": "Iterative Auto Encoder", "epochs": last_epoch + 1,
              "train_pairs": 1, "validation_pairs": 2, "batch_size": 1,
              "base_width": 8, "timesteps": 1000, "max_train_batches": 1,
              "checkpoint_val_pairs": 128, "learning_rate": 1e-4, "seed": 42,
              "normalization": "none"}
    old_best = 1.0 if uniform else 0.625
    model = ResumeModel(8)
    best = {"model": {k: v.clone() for k, v in model.state_dict().items()},
            "config": config, "epoch": 1, "val_l1": old_best}
    torch.save(best, output / "best_model.pt")
    history = [{"epoch": i, "val_l1": old_best if i == 1 else 0.7,
                "train_l1": 1.0, "train_batches": 1} for i in range(1, last_epoch + 1)]
    if earlier_best:
        model.prediction.fill_(0.4)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config["learning_rate"])
    # Seed a real optimizer state so resume must continue, not reinitialize it.
    (model.anchor * 0).backward()
    optimizer.step()
    saved = {"model": model.state_dict(), "optimizer": optimizer.state_dict(),
             "config": config, "epoch": last_epoch, "val_l1": history[-1]["val_l1"],
             "best_val_l1": old_best, "history": history, "rng_state": torch.get_rng_state()}
    torch.save(saved, output / "last.pt")
    (output / "history.jsonl").write_text("".join(json.dumps(row) + "\n" for row in history))
    instances = []

    def build(width):
        instance = ResumeModel(width)
        instances.append(instance)
        return instance

    monkeypatch.setattr(trainer, "SimpleUnet", build)
    command = ["iterative_train.py", "--splits-root", str(splits), "--out-dir", str(output),
               "--epochs", str(config["epochs"]), "--max-train-batches", "1",
               "--base-width", "8", "--batch-size", "1", "--device", "cpu",
               "--resume", str(output / "last.pt")]
    monkeypatch.setattr(sys, "argv", command)
    return output, saved, instances


@pytest.mark.parametrize("earlier_best", [False, True], ids=["latest-best", "earlier-best"])
def test_resume_rescores_legacy_best_and_preserves_last_training_weights(
    trainer, tmp_path, monkeypatch, earlier_best
):
    output, saved, instances = _resume_fixture(
        trainer, tmp_path, monkeypatch, earlier_best=earlier_best)
    trainer.main()
    best = torch.load(output / "best_model.pt", weights_only=True)
    last = torch.load(output / "last.pt", weights_only=True)
    assert best["epoch"] == saved["epoch"] + 1
    assert best["val_l1"] == pytest.approx(0.8)
    assert last["best_val_l1"] == pytest.approx(0.8)
    assert last["best_epoch"] == best["epoch"]
    assert instances[0].training_starts == pytest.approx([0.4 if earlier_best else 0.0])
    assert last["optimizer"]["state"][0]["step"].item() == 2
    assert last["history"][0]["val_l1"] == 0.625  # Historical scores stay as recorded.

    # A second resume must not choose the stale 0.625 entry as the best epoch.
    trainer.main()
    repaired = torch.load(output / "last.pt", weights_only=True)
    assert repaired["best_epoch"] == best["epoch"]
    assert repaired["best_val_l1"] == pytest.approx(0.8)


def test_uniform_legacy_resume_still_works(trainer, tmp_path, monkeypatch):
    output, _, _ = _resume_fixture(trainer, tmp_path, monkeypatch, uniform=True)
    trainer.main()
    best = torch.load(output / "best_model.pt", weights_only=True)
    assert best["epoch"] == 2
    assert best["val_l1"] == pytest.approx(0.8)


def test_resume_repairs_missing_latest_best_export(trainer, tmp_path, monkeypatch):
    output, _, _ = _resume_fixture(trainer, tmp_path, monkeypatch)
    (output / "best_model.pt").unlink()
    trainer.main()
    best = torch.load(output / "best_model.pt", weights_only=True)
    assert best["epoch"] == 2
    assert best["val_l1"] == pytest.approx(0.8)


def test_resume_rescores_best_even_without_another_epoch(trainer, tmp_path, monkeypatch):
    output, saved, _ = _resume_fixture(trainer, tmp_path, monkeypatch, earlier_best=True)
    saved["config"]["epochs"] = saved["epoch"]
    torch.save(saved, output / "last.pt")
    best = torch.load(output / "best_model.pt", weights_only=True)
    best["config"] = saved["config"]
    torch.save(best, output / "best_model.pt")
    sys.argv[sys.argv.index("--epochs") + 1] = str(saved["epoch"])
    trainer.main()
    best = torch.load(output / "best_model.pt", weights_only=True)
    last = torch.load(output / "last.pt", weights_only=True)
    assert best["epoch"] == 1
    assert best["val_l1"] == pytest.approx(1.0)
    assert last["best_val_l1"] == pytest.approx(1.0)
    assert last["best_epoch"] == 1
    assert last["model"]["prediction"].item() == pytest.approx(0.4)


@pytest.mark.parametrize("saved_rng", [True, False], ids=["saved-rng", "legacy-no-rng"])
def test_rescoring_preserves_training_rng(trainer, tmp_path, monkeypatch, saved_rng):
    output, saved, _ = _resume_fixture(trainer, tmp_path, monkeypatch)
    if not saved_rng:
        saved.pop("rng_state")
        torch.save(saved, output / "last.pt")
    initial_files = {path: path.read_bytes() for path in output.iterdir()}
    validate = trainer._validation_l1
    calls = 0

    def skip_rescore(*args, **kwargs):
        nonlocal calls
        calls += 1
        return 1.0 if calls == 1 else validate(*args, **kwargs)

    # Control: initialize the same threshold without the extra validation pass.
    with monkeypatch.context() as context:
        context.setattr(trainer, "_validation_l1", skip_rescore)
        trainer.main()
    control = torch.load(output / "last.pt", weights_only=True)
    for path, contents in initial_files.items():
        path.write_bytes(contents)
    trainer.main()
    rescored = torch.load(output / "last.pt", weights_only=True)
    assert torch.equal(rescored["rng_state"], control["rng_state"])
    assert rescored["history"] == control["history"]
    for name, tensor in control["model"].items():
        torch.testing.assert_close(rescored["model"][name], tensor, rtol=0, atol=0)


def test_legacy_resume_can_read_history_from_disk(trainer, tmp_path, monkeypatch):
    output, saved, _ = _resume_fixture(trainer, tmp_path, monkeypatch)
    saved.pop("history")
    torch.save(saved, output / "last.pt")
    trainer.main()
    last = torch.load(output / "last.pt", weights_only=True)
    assert last["best_epoch"] == 2
    assert last["best_val_l1"] == pytest.approx(0.8)
