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
