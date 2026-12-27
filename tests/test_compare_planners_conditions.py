import asyncio
from types import SimpleNamespace

import pytest

from dlens.schemas._downstream import DatasetRef
from dlens.schemas._experiment import ExperimentState, PlannerAction, PlannerDecision
from scripts import compare_planners as cli


def _assert_cli_error(tmp_path, capsys, message, *flags):
    out = tmp_path / "out"
    argv = ["--out-dir", str(out), *flags]

    with pytest.raises(SystemExit) as exc_info:
        asyncio.run(cli.main(argv))

    assert exc_info.value.code == 2
    assert f"error: {message}" in capsys.readouterr().err
    assert not out.exists()


def test_rejects_fewer_than_two_classes(tmp_path, capsys):
    _assert_cli_error(
        tmp_path,
        capsys,
        "--classes requires at least two unique, nonempty names",
        "--mock",
        "--classes",
        "no_sub",
    )


def test_rejects_empty_class_name(tmp_path, capsys):
    _assert_cli_error(
        tmp_path,
        capsys,
        "--classes requires at least two unique, nonempty names",
        "--mock",
        "--classes",
        "no_sub,,cdm",
    )


def test_rejects_test_root_with_mock_mode(tmp_path, capsys):
    _assert_cli_error(
        tmp_path,
        capsys,
        "--mock does not use --test-root or --model",
        "--mock",
        "--test-root",
        str(tmp_path / "test"),
    )


def test_rejects_model_with_mock_mode(tmp_path, capsys):
    _assert_cli_error(
        tmp_path,
        capsys,
        "--mock does not use --test-root or --model",
        "--mock",
        "--model",
        "example-model",
    )


def test_requires_test_root_with_data_root(tmp_path, capsys):
    _assert_cli_error(
        tmp_path,
        capsys,
        "--test-root is required with --data-root",
        "--data-root",
        str(tmp_path / "data"),
    )


def test_rejects_seed_outside_unsigned_64_bit_range(tmp_path, capsys):
    _assert_cli_error(
        tmp_path,
        capsys,
        "--seeds requires distinct unsigned 64-bit integers",
        "--mock",
        "--seeds",
        str(2**64),
    )


def test_rejects_epochs_above_maximum(tmp_path, capsys):
    _assert_cli_error(
        tmp_path,
        capsys,
        "--max-runs must be positive and --epochs must be between 1 and 1000",
        "--mock",
        "--epochs",
        "1001",
    )


def _assert_epoch_boundary_reaches_strategies(tmp_path, monkeypatch, epochs):
    class ReachedStrategies(Exception):
        pass

    def stop_before_running(*args, **kwargs):
        raise ReachedStrategies

    monkeypatch.setattr(cli, "_strategies", stop_before_running)
    out = tmp_path / "out"

    with pytest.raises(ReachedStrategies):
        asyncio.run(
            cli.main(
                [
                    "--out-dir",
                    str(out),
                    "--mock",
                    "--epochs",
                    str(epochs),
                ]
            )
        )

    assert not out.exists()


def test_accepts_minimum_epoch_boundary(tmp_path, monkeypatch):
    _assert_epoch_boundary_reaches_strategies(tmp_path, monkeypatch, 1)


def test_accepts_maximum_epoch_boundary(tmp_path, monkeypatch):
    _assert_epoch_boundary_reaches_strategies(tmp_path, monkeypatch, 1000)


def test_training_only_stops_design_model_decision():
    class DesignModelStrategy:
        name = "design-model-stub"

        async def decide(self, state):
            return PlannerDecision(
                action=PlannerAction.DESIGN_MODEL,
                rationale="Attempt to change the model design.",
            )

    wrapper = cli.TrainingOnly(DesignModelStrategy())
    original_state = ExperimentState(hypothesis="test hypothesis")

    decision = asyncio.run(wrapper.decide(original_state))

    assert decision.action == PlannerAction.STOP
    assert decision.rationale == (
        "Proposal outside the training-only comparison space."
    )
    assert decision.planner_decision.action == PlannerAction.DESIGN_MODEL
    assert wrapper.stopped_out_of_scope is True


def test_run_arm_raises_when_no_usable_validation_accuracy(
    tmp_path, monkeypatch
):
    state = ExperimentState(hypothesis="test hypothesis")

    class StubExperimentLoop:
        def __init__(self, **kwargs):
            pass

        async def run(self, **kwargs):
            return state

    monkeypatch.setattr(cli, "ExperimentLoop", StubExperimentLoop)
    monkeypatch.setattr(cli, "best_run_by_val_accuracy", lambda _: None)

    dataset = DatasetRef(
        root="mock",
        class_names=["no_sub", "cdm"],
        image_shape=(16, 16),
        num_samples=12,
    )

    with pytest.raises(
        RuntimeError,
        match=r"^No usable validation accuracy for react at seed 7$",
    ):
        asyncio.run(
            cli._run_arm(
                arm="react",
                strategy=SimpleNamespace(name="stub"),
                seed=7,
                train=dataset,
                val=dataset,
                test=dataset,
                args=SimpleNamespace(
                    mock=True,
                    out_dir=tmp_path,
                    epochs=1,
                    max_runs=1,
                ),
            )
        )
