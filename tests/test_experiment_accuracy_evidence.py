"""Reproduce inconsistent validation evidence in the experiment loop."""

import asyncio

import pytest

from dlens.agents._experiment_loop import ExperimentLoop, best_run_by_val_accuracy
from dlens.schemas._downstream import DatasetRef, InferResult, TrainResult
from dlens.schemas._experiment import (
    ExperimentRun,
    ExperimentState,
    PlannerAction,
    PlannerDecision,
)
from dlens.schemas._model_design import ArchFamily, ArchitectureSpec, TrainingConfig
from dlens.tools._analysis import compute_analysis


class FixedTrain:
    name = "fixed"

    def train(self, dataset, architecture, config):
        return TrainResult(
            run_id="train",
            weights_path="unused",
            backend=self.name,
            num_classes=2,
            metrics={"train_accuracy": 0.8},
            epochs_run=1,
        )


class FixedInfer:
    name = "fixed"

    def __init__(self, reported_accuracy, correct_predictions):
        self.reported_accuracy = reported_accuracy
        self.correct_predictions = correct_predictions

    def infer(self, weights_path, dataset):
        labels = [0, 1] * 4
        predictions = [
            label if i < self.correct_predictions else 1 - label
            for i, label in enumerate(labels)
        ]
        return InferResult(
            run_id="infer",
            num_samples=len(labels),
            num_classes=2,
            predictions=predictions,
            true_labels=labels,
            accuracy=self.reported_accuracy,
            backend=self.name,
        )


class StopStrategy:
    name = "stop"

    def __init__(self):
        self.calls = 0

    async def decide(self, state):
        self.calls += 1
        return PlannerDecision(
            action=PlannerAction.REPORT, rationale="planner consulted"
        )


@pytest.mark.parametrize(
    ("reported_accuracy", "correct_predictions", "expect_gap_closed"),
    [
        (0.75, 6, True),
        (None, 6, True),
        (0.8, 2, False),
    ],
    ids=["consistent-control", "missing-summary", "inflated-summary"],
)
def test_loop_guard_uses_measured_accuracy(
    reported_accuracy, correct_predictions, expect_gap_closed
):
    dataset = DatasetRef(
        root="unused",
        class_names=["a", "b"],
        image_shape=(8, 8),
        num_samples=8,
    )
    architecture = ArchitectureSpec(
        name="resnet18",
        family=ArchFamily.RESNET,
        input_shape=(8, 8),
        channels=1,
        num_classes=2,
    )
    strategy = StopStrategy()
    loop = ExperimentLoop(
        strategy=strategy,
        train_backend=FixedTrain(),
        infer_backend=FixedInfer(reported_accuracy, correct_predictions),
    )
    state = asyncio.run(
        loop.run(
            hypothesis="check validation evidence",
            train_ref=dataset,
            val_ref=dataset,
            architecture=architecture,
            training_config=TrainingConfig(
                loss="cross_entropy", epochs=1, batch_size=8
            ),
            max_iterations=2,
            gap_threshold=0.06,
        )
    )
    assert len(state.runs) == 1
    run = state.runs[0]
    assert run.analysis_result.accuracy == correct_predictions / 8
    assert ("gap closed" in run.planner_decision.rationale) is expect_gap_closed
    assert strategy.calls == (0 if expect_gap_closed else 1)


def test_best_run_uses_measured_accuracy_without_changing_backend_summaries():
    dataset = DatasetRef(
        root="unused",
        class_names=["a", "b"],
        image_shape=(8, 8),
        num_samples=8,
    )
    state = ExperimentState(hypothesis="rank validation evidence", max_iterations=2)
    for iteration, (reported_accuracy, correct_predictions) in enumerate(
        [(0.8, 2), (None, 6)]
    ):
        infer_result = FixedInfer(reported_accuracy, correct_predictions).infer(
            "unused", dataset
        )
        state.runs.append(
            ExperimentRun(
                iteration=iteration,
                infer_result=infer_result,
                analysis_result=compute_analysis(infer_result, dataset.class_names),
            )
        )

    best = best_run_by_val_accuracy(state)

    assert [run.analysis_result.accuracy for run in state.runs] == [0.25, 0.75]
    assert best is state.runs[1]
    assert [run.infer_result.accuracy for run in state.runs] == [0.8, None]
