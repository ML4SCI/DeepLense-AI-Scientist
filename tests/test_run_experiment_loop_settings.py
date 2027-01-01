"""The initial training settings of run_experiment_loop.py stay pinned."""

import asyncio
import sys
from unittest.mock import patch

import pytest

from dlens.schemas._downstream import DatasetRef
from scripts import run_experiment_loop as cli


@pytest.fixture
def seen(tmp_path):
    """Run main() with only --data-root, with the loop replaced by a fake.

    Returns what the script asked the loop to run, plus the planner model.
    Nothing is trained and no model is called.
    """
    data = DatasetRef(
        root=str(tmp_path),
        class_names=["no_sub", "cdm", "axion"],
        image_shape=(150, 150),
        num_samples=6,
    )
    recorded = {}

    class FakeLoop:
        def __init__(self, **parts):
            pass

        async def run(self, **request):
            recorded.update(request)
            raise RuntimeError("the loop starts")

    def fake_model(model_id):
        recorded["model"] = model_id
        return "test"

    argv = ["run_experiment_loop.py", "--data-root", str(tmp_path)]
    with (
        patch.object(sys, "argv", argv),
        patch.object(cli, "_ref", lambda *args: data),
        patch.object(cli, "_build_openai_model", fake_model),
        patch.object(cli, "ExperimentLoop", FakeLoop),
        pytest.raises(RuntimeError, match="the loop starts"),
    ):
        asyncio.run(cli.main())
    return recorded


def test_initial_planner_model(seen):
    assert seen["model"] == "gpt-5.2"


def test_initial_epochs(seen):
    assert seen["training_config"].epochs == 12


def test_initial_network(seen):
    assert seen["architecture"].name == "resnet34"


def test_initial_learning_rate(seen):
    assert seen["training_config"].learning_rate == 3e-4


def test_initial_batch_size(seen):
    assert seen["training_config"].batch_size == 32


def test_initial_weight_decay(seen):
    assert seen["training_config"].weight_decay == 1e-4


def test_initial_lr_scheduler(seen):
    assert seen["training_config"].lr_scheduler == "cosine"