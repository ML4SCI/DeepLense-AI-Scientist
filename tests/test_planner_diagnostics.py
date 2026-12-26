# tests/test_planner_diagnostics.py
"""Unit and regression tests for Phase B planner diagnostic summaries."""

from __future__ import annotations

import asyncio
import json
import math
from pathlib import Path

import pytest
from pydantic_ai.messages import ModelMessage, ModelResponse, TextPart, ToolCallPart
from pydantic_ai.models.function import AgentInfo, FunctionModel

from dlens.agents._base import BaseAgentConfig
from dlens.agents._experiment_loop import ExperimentLoop, compact_state
from dlens.agents._experiment_planner import (
    ExperimentPlanner,
    ReActPlannerStrategy,
    build_diagnostic_summary,
)
from dlens.prompts._planner import (
    DIAGNOSTIC_PLANNER_INSTRUCTIONS,
    PLANNER_DIAGNOSTIC_SYSTEM_PROMPT,
    PLANNER_SYSTEM_PROMPT,
)
from dlens.schemas._downstream import AnalysisResult, DatasetRef, InferResult, TrainResult
from dlens.schemas._experiment import (
    ExperimentRun,
    ExperimentState,
    PlannerAction,
    PlannerDecision,
)
from dlens.schemas._model_design import ArchitectureSpec, TrainingConfig


def _make_run(
    iteration: int,
    *,
    train_acc: float | None = 0.80,
    val_acc: float | None = 0.78,
    final_loss: float | None = 0.40,
    holdout_acc: float | None = None,
    macro_auc: float | None = 0.88,
    per_class: dict[str, dict[str, float]] | None = None,
    infer_acc: float | None = None,
    include_analysis: bool = True,
    arch_name: str = "resnet18",
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    dropout: float = 0.0,
) -> ExperimentRun:
    metrics: dict[str, float] = {}
    if train_acc is not None:
        metrics["train_accuracy"] = train_acc
    if final_loss is not None:
        metrics["final_loss"] = final_loss
    if holdout_acc is not None:
        metrics["holdout_accuracy"] = holdout_acc

    train_result = TrainResult(
        run_id=f"run-{iteration}",
        weights_path=f"/tmp/weights-{iteration}.pt",
        backend="mock",
        num_classes=3,
        metrics=metrics,
        epochs_run=5,
    )
    infer_result = InferResult(
        run_id=f"run-{iteration}",
        num_samples=30,
        num_classes=3,
        predictions=[0] * 30,
        true_labels=[0] * 30,
        accuracy=infer_acc if infer_acc is not None else val_acc,
        backend="mock",
    )
    analysis_result = None
    if include_analysis and val_acc is not None:
        analysis_result = AnalysisResult(
            accuracy=val_acc,
            macro_auc=macro_auc,
            confusion_matrix=[[10, 0, 0], [0, 10, 0], [0, 0, 10]],
            per_class=per_class
            or {
                "no_sub": {"precision": 0.8, "recall": 0.8, "f1": 0.8, "support": 10},
                "cdm": {"precision": 0.8, "recall": 0.8, "f1": 0.8, "support": 10},
                "vortex": {"precision": 0.8, "recall": 0.8, "f1": 0.8, "support": 10},
            },
            summary="Synthetic analysis",
        )

    return ExperimentRun(
        iteration=iteration,
        architecture=ArchitectureSpec(
            name=arch_name,
            family="cnn",
            input_shape=(64, 64),
        ),
        training_config=TrainingConfig(
            loss="cross_entropy",
            learning_rate=lr,
            weight_decay=weight_decay,
            dropout=dropout,
            epochs=5,
        ),
        train_result=train_result,
        infer_result=infer_result,
        analysis_result=analysis_result,
    )


def _extract_system_and_raw_user(messages: list[ModelMessage]) -> tuple[str, str]:
    system_parts: list[str] = []
    user_raw: str | None = None
    for msg in messages:
        for part in msg.parts:
            content = getattr(part, "content", None)
            if not isinstance(content, str):
                continue
            part_kind = getattr(part, "part_kind", "")
            if part_kind == "system-prompt":
                system_parts.append(content)
            elif part_kind == "user-prompt":
                user_raw = content
    assert user_raw is not None
    return "\n".join(system_parts), user_raw


def _extract_user_json(messages: list[ModelMessage]) -> dict:
    _, raw = _extract_system_and_raw_user(messages)
    return json.loads(raw)


def test_single_run_diagnostics_no_artificial_trend():
    state = ExperimentState(
        hypothesis="Test single run",
        current_iteration=0,
        max_iterations=4,
        runs=[
            _make_run(
                0,
                train_acc=0.85,
                val_acc=0.72,
                final_loss=0.35,
                holdout_acc=None,
                macro_auc=None,
                per_class=None,
            )
        ],
    )
    summary = build_diagnostic_summary(state)

    curr = summary["current_state"]
    assert curr["status"] == "ok"
    assert curr["latest_iteration"] == 0
    assert curr["train_accuracy"] == pytest.approx(0.85)
    assert curr["val_accuracy"] == pytest.approx(0.72)
    assert curr["val_accuracy_source"] == "analysis_result"
    assert curr["signed_gap"] == pytest.approx(0.13)
    assert curr["abs_gap"] == pytest.approx(0.13)
    assert curr["final_loss"] == pytest.approx(0.35)
    assert curr["holdout_accuracy"] is None
    assert curr["macro_auc"] is None

    trends = summary["metric_trends"]
    assert trends["status"] == "insufficient_history"
    assert trends["num_runs"] == 1
    assert "train_accuracy" not in trends

    assert summary["previous_interventions"]["total_transitions"] == 0
    assert summary["previous_interventions"]["transitions"] == []
    assert summary["loop_context"]["available"] is False


def test_canonical_val_accuracy_prefers_analysis_over_infer():
    run = _make_run(0, train_acc=0.80, val_acc=0.71, infer_acc=0.95, include_analysis=True)
    summary = build_diagnostic_summary(ExperimentState(hypothesis="canonical", runs=[run]))
    assert summary["current_state"]["val_accuracy"] == pytest.approx(0.71)
    assert summary["current_state"]["val_accuracy_source"] == "analysis_result"

    # When analysis_result is non-finite, do not silently fall back to infer_result.
    run_nan = _make_run(0, train_acc=0.80, val_acc=0.71, infer_acc=0.95, include_analysis=True)
    assert run_nan.analysis_result is not None
    run_nan.analysis_result.accuracy = float("nan")
    summary_nan = build_diagnostic_summary(ExperimentState(hypothesis="nan", runs=[run_nan]))
    assert summary_nan["current_state"]["val_accuracy"] is None
    assert summary_nan["current_state"]["val_accuracy_source"] == "analysis_result"

    # When analysis_result is absent, fall back to infer_result.
    run_infer = _make_run(0, train_acc=0.80, val_acc=None, infer_acc=0.69, include_analysis=False)
    summary_infer = build_diagnostic_summary(ExperimentState(hypothesis="infer", runs=[run_infer]))
    assert summary_infer["current_state"]["val_accuracy"] == pytest.approx(0.69)
    assert summary_infer["current_state"]["val_accuracy_source"] == "infer_result"


def test_per_class_metric_trends_improve_and_regress():
    runs = [
        _make_run(
            0,
            per_class={
                "ClassA": {"precision": 0.60, "recall": 0.65, "f1": 0.62},
                "ClassB": {"precision": 0.90, "recall": 0.85, "f1": 0.87},
            },
        ),
        _make_run(
            1,
            per_class={
                "ClassA": {"precision": 0.70, "recall": 0.75, "f1": 0.72},
                "ClassB": {"precision": 0.80, "recall": 0.75, "f1": 0.77},
            },
        ),
    ]

    trends = build_diagnostic_summary(
        ExperimentState(hypothesis="per-class trends", runs=runs)
    )["metric_trends"]["per_class"]

    assert trends["ClassA"]["precision"]["direction"] == "improving"
    assert trends["ClassA"]["precision"]["latest_delta"] == pytest.approx(0.10)
    assert trends["ClassA"]["recall"]["direction"] == "improving"
    assert trends["ClassA"]["f1"]["direction"] == "improving"

    assert trends["ClassB"]["precision"]["direction"] == "regressing"
    assert trends["ClassB"]["precision"]["latest_delta"] == pytest.approx(-0.10)
    assert trends["ClassB"]["recall"]["direction"] == "regressing"
    assert trends["ClassB"]["f1"]["direction"] == "regressing"


def test_per_class_metric_trends_skip_missing_class_and_metrics():
    runs = [
        _make_run(
            0,
            per_class={
                "ClassA": {"precision": 0.60, "recall": 0.65, "f1": 0.62},
                "ClassB": {"precision": 0.90, "recall": 0.85, "f1": 0.87},
            },
        ),
        _make_run(
            1,
            per_class={
                "ClassA": {"precision": 0.70, "recall": 0.75, "f1": 0.72},
            },
        ),
        _make_run(
            2,
            per_class={
                "ClassA": {"precision": 0.80, "recall": 0.85, "f1": 0.82},
                "ClassB": {"precision": 0.80, "recall": 0.75, "f1": 0.77},
            },
        ),
        _make_run(
            3,
            per_class={
                "ClassA": {"precision": 0.85, "recall": 0.90, "f1": 0.87},
                "ClassB": {"precision": 0.78, "recall": 0.73, "f1": 0.75},
            },
        ),
    ]

    trends = build_diagnostic_summary(
        ExperimentState(hypothesis="missing class", runs=runs)
    )["metric_trends"]["per_class"]

    assert trends["ClassA"]["precision"]["direction"] == "improving"

    class_b_precision = trends["ClassB"]["precision"]
    assert class_b_precision["direction"] == "regressing"
    assert class_b_precision["latest_delta"] == pytest.approx(-0.02)

    class_b_f1 = trends["ClassB"]["f1"]
    assert class_b_f1["direction"] == "regressing"
    assert class_b_f1["latest_delta"] == pytest.approx(-0.02)

    # Trend metadata should identify the latest finite observations at iterations 2 and 3.
    assert class_b_f1["from_iteration"] == 2
    assert class_b_f1["to_iteration"] == 3
    assert class_b_f1["previous_value"] == pytest.approx(0.77)
    assert class_b_f1["latest_value"] == pytest.approx(0.75)

    # Net trend metadata should span the first and latest finite observations.
    assert class_b_f1["net_from_iteration"] == 0
    assert class_b_f1["net_delta"] == pytest.approx(-0.12)


def test_per_class_metric_trends_skip_missing_intermediate_observations():
    runs = [
        _make_run(
            0,
            per_class={
                "ClassA": {"precision": 0.60, "recall": 0.65, "f1": 0.62},
                "ClassB": {"precision": 0.90, "recall": 0.85, "f1": 0.87},
            },
        ),
        _make_run(
            1,
            per_class={
                "ClassA": {"precision": 0.70, "f1": 0.72},
            },
        ),
        _make_run(
            2,
            per_class={
                "ClassA": {"precision": 0.80, "recall": 0.85, "f1": 0.82},
                "ClassB": {"precision": 0.80, "recall": 0.75, "f1": 0.77},
            },
        ),
    ]

    trends = build_diagnostic_summary(
        ExperimentState(hypothesis="missing intermediate observations", runs=runs)
    )["metric_trends"]["per_class"]

    class_b_f1 = trends["ClassB"]["f1"]
    assert class_b_f1["from_iteration"] == 0
    assert class_b_f1["to_iteration"] == 2
    assert class_b_f1["previous_value"] == pytest.approx(0.87)
    assert class_b_f1["latest_value"] == pytest.approx(0.77)
    assert class_b_f1["latest_delta"] == pytest.approx(-0.10)

    class_a_recall = trends["ClassA"]["recall"]
    assert class_a_recall["from_iteration"] == 0
    assert class_a_recall["to_iteration"] == 2
    assert class_a_recall["previous_value"] == pytest.approx(0.65)
    assert class_a_recall["latest_value"] == pytest.approx(0.85)
    assert class_a_recall["latest_delta"] == pytest.approx(0.20)


def test_per_class_metric_trends_insufficient_values_for_missing_class():
    runs = [
        _make_run(
            0,
            per_class={
                "ClassA": {"precision": 0.60, "recall": 0.65, "f1": 0.62},
                "ClassB": {"precision": 0.90, "recall": 0.85, "f1": 0.87},
            },
        ),
        _make_run(
            1,
            per_class={
                "ClassA": {"precision": 0.70, "recall": 0.75, "f1": 0.72},
            },
        ),
    ]

    trends = build_diagnostic_summary(
        ExperimentState(hypothesis="insufficient class observations", runs=runs)
    )["metric_trends"]["per_class"]

    assert trends["ClassB"]["precision"]["status"] == "insufficient_finite_values"
    assert trends["ClassB"]["precision"]["finite_points"] == 1
    assert trends["ClassB"]["recall"]["status"] == "insufficient_finite_values"
    assert trends["ClassB"]["recall"]["finite_points"] == 1
    assert trends["ClassB"]["f1"]["status"] == "insufficient_finite_values"
    assert trends["ClassB"]["f1"]["finite_points"] == 1


def test_per_class_metric_trends_skip_non_finite_values():
    runs = [
        _make_run(
            0,
            per_class={
                "ClassA": {"precision": 0.60, "recall": 0.65, "f1": 0.62},
            },
        ),
        _make_run(
            1,
            per_class={
                "ClassA": {
                    "precision": float("nan"),
                    "recall": float("inf"),
                    "f1": 0.72,
                },
            },
        ),
    ]

    trends = build_diagnostic_summary(
        ExperimentState(hypothesis="non-finite metrics", runs=runs)
    )["metric_trends"]["per_class"]

    assert trends["ClassA"]["precision"]["status"] == "insufficient_finite_values"
    assert trends["ClassA"]["precision"]["finite_points"] == 1
    assert trends["ClassA"]["recall"]["status"] == "insufficient_finite_values"
    assert trends["ClassA"]["recall"]["finite_points"] == 1
    assert trends["ClassA"]["f1"]["direction"] == "improving"


def test_per_class_metric_trends_match_classes_by_name_when_order_changes():
    runs = [
        _make_run(
            0,
            per_class={
                "ClassA": {"precision": 0.60, "recall": 0.65, "f1": 0.62},
                "ClassB": {"precision": 0.90, "recall": 0.85, "f1": 0.87},
            },
        ),
        _make_run(
            1,
            per_class={
                "ClassB": {"precision": 0.80, "recall": 0.75, "f1": 0.77},
                "ClassA": {"precision": 0.70, "recall": 0.75, "f1": 0.72},
            },
        ),
    ]

    trends = build_diagnostic_summary(
        ExperimentState(hypothesis="class order changes", runs=runs)
    )["metric_trends"]["per_class"]

    assert trends["ClassA"]["precision"]["latest_delta"] == pytest.approx(0.10)
    assert trends["ClassA"]["precision"]["direction"] == "improving"
    assert trends["ClassB"]["precision"]["latest_delta"] == pytest.approx(-0.10)
    assert trends["ClassB"]["precision"]["direction"] == "regressing"



def test_per_class_metric_trends_single_run_has_no_trend():
    runs = [
        _make_run(
            0,
            per_class={
                "ClassA": {
                    "precision": 0.80,
                    "recall": 0.75,
                    "f1": 0.77,
                }
            },
        )
    ]

    trends = build_diagnostic_summary(
        ExperimentState(hypothesis="single per-class run", runs=runs)
    )["metric_trends"]

    assert trends["status"] == "insufficient_history"
    assert trends["num_runs"] == 1
    assert "per_class" not in trends


def test_multi_run_trends_and_non_causal_interventions():
    runs = [
        _make_run(0, train_acc=0.70, val_acc=0.60, final_loss=0.80, weight_decay=1e-4, dropout=0.0),
        _make_run(1, train_acc=0.82, val_acc=0.75, final_loss=0.50, weight_decay=1e-2, dropout=0.2),
        _make_run(2, train_acc=0.84, val_acc=0.70, final_loss=0.50, arch_name="resnet34", weight_decay=1e-2, dropout=0.2),
    ]
    state = ExperimentState(hypothesis="multi", current_iteration=2, max_iterations=4, runs=runs)
    summary = build_diagnostic_summary(state)

    trends = summary["metric_trends"]
    assert trends["status"] == "ok"
    assert trends["train_accuracy"]["direction"] == "improving"
    assert trends["train_accuracy"]["latest_delta"] == pytest.approx(0.02)
    assert trends["train_accuracy"]["net_delta"] == pytest.approx(0.14)
    assert trends["val_accuracy"]["direction"] == "regressing"
    assert trends["val_accuracy"]["latest_delta"] == pytest.approx(-0.05)
    assert trends["val_accuracy"]["net_delta"] == pytest.approx(0.10)
    assert trends["final_loss"]["direction"] == "stagnating"
    assert trends["abs_gap"]["direction"] == "widening"

    interventions = summary["previous_interventions"]
    assert interventions["total_transitions"] == 2
    assert "not causal proof" in interventions["caveat"]
    assert "supported by every training backend" in interventions["caveat"]

    t0 = interventions["transitions"][0]
    assert t0["from_iteration"] == 0
    assert t0["to_iteration"] == 1
    assert t0["changed_params"]["training.weight_decay"] == {"from": 1e-4, "to": 1e-2}
    assert t0["changed_params"]["training.dropout"] == {"from": 0.0, "to": 0.2}
    assert t0["observed_outcomes"]["val_accuracy"] == pytest.approx(0.75)
    assert t0["observed_outcomes"]["val_accuracy_delta"] == pytest.approx(0.15)
    assert "caused" not in t0["observation"].lower()
    assert t0["observation"].startswith("From iteration 0 to 1:")
    assert (
        "training.dropout changed from 0.0 to 0.2"
        in t0["observation"]
    )
    assert (
        "training.weight_decay changed from 0.0001 to 0.01"
        in t0["observation"]
    )
    assert (
        "Subsequent observed val_accuracy was 0.7500 (delta +0.1500)"
        in t0["observation"]
    )

    t1 = interventions["transitions"][1]
    assert t1["changed_params"] == {"architecture.name": {"from": "resnet18", "to": "resnet34"}}
    assert t1["observed_outcomes"]["val_accuracy_delta"] == pytest.approx(-0.05)


def test_intervention_observation_reports_unavailable_val_accuracy():
    runs = [
        _make_run(0, val_acc=None, dropout=0.0),
        _make_run(1, val_acc=None, dropout=0.2),
    ]
    state = ExperimentState(
        hypothesis="missing validation accuracy",
        current_iteration=1,
        max_iterations=2,
        runs=runs,
    )

    summary = build_diagnostic_summary(state)
    transition = summary["previous_interventions"]["transitions"][0]

    assert transition["observation"].startswith("From iteration 0 to 1:")
    assert "Subsequent observed val_accuracy was unavailable." in transition["observation"]


def test_incomplete_and_non_finite_metrics_produce_strict_json():
    run0 = _make_run(
        0,
        train_acc=None,
        val_acc=None,
        final_loss=None,
        include_analysis=False,
    )
    run1 = _make_run(
        1,
        train_acc=float("nan"),
        val_acc=float("inf"),
        final_loss=float("-inf"),
        macro_auc=float("nan"),
        per_class={
            "cdm": {"precision": float("nan"), "recall": 0.5, "f1": float("inf"), "support": 10},
            "vortex": {"precision": 0.7, "recall": 0.75, "f1": 0.72, "support": 10},
        },
        include_analysis=True,
    )
    empty_summary = build_diagnostic_summary(ExperimentState(hypothesis="empty", runs=[]))
    assert empty_summary["current_state"]["status"] == "no_runs"
    assert empty_summary["metric_trends"]["status"] == "insufficient_history"
    assert empty_summary["previous_interventions"]["total_transitions"] == 0

    state_bad = ExperimentState(hypothesis="bad metrics", current_iteration=1, max_iterations=4, runs=[run0, run1])
    direct_bad = build_diagnostic_summary(state_bad)
    direct_json = json.dumps(direct_bad, allow_nan=False)
    assert "NaN" not in direct_json
    assert "Infinity" not in direct_json
    assert direct_bad["current_state"]["status"] == "incomplete_metrics"
    assert direct_bad["current_state"]["train_accuracy"] is None
    assert direct_bad["current_state"]["val_accuracy"] is None

    captured_raw: list[str] = []

    def fake_llm(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        for msg in reversed(messages):
            for part in msg.parts:
                if hasattr(part, "content") and isinstance(part.content, str) and part.content.startswith("{"):
                    captured_raw.append(part.content)
        return ModelResponse(
            parts=[
                ToolCallPart(
                    info.output_tools[0].name,
                    {"action": "report", "rationale": "Incomplete metrics", "updated_params": {}},
                )
            ]
        )

    planner = ExperimentPlanner(model=FunctionModel(fake_llm), include_diagnostics=True)
    strategy = ReActPlannerStrategy(planner)
    decision = asyncio.run(strategy.decide(state_bad))
    assert decision.action == PlannerAction.REPORT
    assert len(captured_raw) == 1

    # Must not contain NaN/Infinity tokens and must round-trip cleanly under strict json.loads.
    assert "NaN" not in captured_raw[0]
    assert "Infinity" not in captured_raw[0]
    parsed = json.loads(captured_raw[0])
    diag = parsed["diagnostic_summary"]
    assert diag["current_state"]["status"] == "incomplete_metrics"
    assert diag["current_state"]["train_accuracy"] is None
    assert diag["current_state"]["val_accuracy"] is None
    assert diag["current_state"]["final_loss"] is None
    assert diag["current_state"]["macro_auc"] is None
    assert diag["current_state"]["per_class_f1"]["cdm"] is None
    assert diag["current_state"]["per_class_f1"]["vortex"] == pytest.approx(0.72)
    assert parsed["runs"][1]["analysis_result"]["per_class"]["cdm"]["precision"] is None


class _SequenceTrainBackend:
    name = "seq-train"

    def __init__(self, metrics_seq: list[tuple[float, float]]) -> None:
        self._metrics_seq = metrics_seq
        self._idx = 0

    def train(self, dataset: DatasetRef, architecture: ArchitectureSpec, config: TrainingConfig) -> TrainResult:
        train_acc, _ = self._metrics_seq[min(self._idx, len(self._metrics_seq) - 1)]
        self._idx += 1
        return TrainResult(
            run_id=f"seq-{self._idx}",
            weights_path=f"/tmp/seq-{self._idx}.pt",
            backend=self.name,
            num_classes=dataset.num_classes,
            metrics={"train_accuracy": train_acc, "final_loss": 0.4},
            epochs_run=config.epochs,
        )


class _SequenceInferBackend:
    name = "seq-infer"

    def __init__(self, metrics_seq: list[tuple[float, float]]) -> None:
        self._metrics_seq = metrics_seq
        self._idx = 0

    def infer(self, weights_path: str, dataset: DatasetRef) -> InferResult:
        _, val_acc = self._metrics_seq[min(self._idx, len(self._metrics_seq) - 1)]
        self._idx += 1
        n = 100
        correct = int(round(val_acc * n))
        preds = [0] * correct + [1] * (n - correct)
        labels = [0] * n
        return InferResult(
            run_id=f"seq-inf-{self._idx}",
            num_samples=n,
            num_classes=dataset.num_classes,
            predictions=preds,
            true_labels=labels,
            accuracy=val_acc,
            backend=self.name,
        )


def test_loop_passes_live_runtime_context_and_reuses_iteration_fields(tmp_path: Path):
    captured_payloads: list[dict] = []

    def fake_llm(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        payload = _extract_user_json(messages)
        captured_payloads.append(payload)
        return ModelResponse(
            parts=[
                ToolCallPart(
                    info.output_tools[0].name,
                    {
                        "action": "train",
                        "rationale": "Adjust weight decay",
                        "updated_params": {"weight_decay": 1e-2 + 1e-3 * len(captured_payloads)},
                    },
                )
            ]
        )

    dataset = DatasetRef(root=str(tmp_path), class_names=["a", "b", "c"], image_shape=(64, 64))
    # Two iterations that overfit (gap > 0.06) without improving val_acc by min_val_delta=0.02
    # Iteration 0: no_improve=0 -> calls planner.
    # Iteration 1: no_improve=1 -> calls planner (patience=2).
    # Iteration 2: no_improve=2 -> patience guard stops loop before planner.
    seq = [(0.90, 0.70), (0.91, 0.71), (0.91, 0.71)]
    loop = ExperimentLoop(
        strategy=ReActPlannerStrategy(
            ExperimentPlanner(model=FunctionModel(fake_llm), include_diagnostics=True)
        ),
        train_backend=_SequenceTrainBackend(seq),
        infer_backend=_SequenceInferBackend(seq),
    )
    state = asyncio.run(
        loop.run(
            hypothesis="Runtime context test",
            train_ref=dataset,
            val_ref=dataset,
            architecture=ArchitectureSpec(name="resnet18", family="cnn", input_shape=(64, 64)),
            training_config=TrainingConfig(loss="cross_entropy", epochs=2),
            max_iterations=4,
            gap_threshold=0.06,
            min_val_delta=0.02,
            patience=2,
            min_val_accuracy=0.80,
            max_val_regression=0.10,
        )
    )

    assert len(state.runs) == 3
    assert len(captured_payloads) == 2

    first_lc = captured_payloads[0]["diagnostic_summary"]["loop_context"]
    second_lc = captured_payloads[1]["diagnostic_summary"]["loop_context"]
    assert first_lc["available"] is True
    assert first_lc["gap_threshold"] == pytest.approx(0.06)
    assert first_lc["val_floor"] == pytest.approx(0.80)
    assert first_lc["patience"] == 2
    assert first_lc["no_improve"] == 0
    assert first_lc["min_val_delta"] == pytest.approx(0.02)
    assert first_lc["max_val_regression"] == pytest.approx(0.10)
    assert second_lc["no_improve"] == 1

    # Iteration fields stay top-level and are not duplicated in diagnostic_summary.
    for payload in captured_payloads:
        assert "current_iteration" in payload
        assert "max_iterations" in payload
        assert "current_iteration" not in payload["diagnostic_summary"]["loop_context"]
        assert "max_iterations" not in payload["diagnostic_summary"]["loop_context"]


def test_custom_decide_only_strategy_and_stopping_guards_remain_compatible(tmp_path: Path):
    seen_iterations: list[int] = []

    class CustomLegacyStrategy:
        name = "custom-legacy"

        async def decide(self, state: ExperimentState) -> PlannerDecision:
            seen_iterations.append(state.current_iteration)
            return PlannerDecision(
                action=PlannerAction.TRAIN,
                rationale="Try higher weight decay",
                updated_params={"weight_decay": 1e-2},
            )

    dataset = DatasetRef(root=str(tmp_path), class_names=["a", "b", "c"], image_shape=(64, 64))
    # Healthy on first iteration (train=0.82, val=0.81, gap=0.01 <= 0.06) -> loop guard stops before planner
    healthy_seq = [(0.82, 0.81)]

    legacy_loop = ExperimentLoop(
        strategy=CustomLegacyStrategy(),
        train_backend=_SequenceTrainBackend(healthy_seq),
        infer_backend=_SequenceInferBackend(healthy_seq),
    )
    legacy_state = asyncio.run(
        legacy_loop.run(
            hypothesis="Compatibility",
            train_ref=dataset,
            val_ref=dataset,
            architecture=ArchitectureSpec(name="resnet18", family="cnn", input_shape=(64, 64)),
            training_config=TrainingConfig(loss="cross_entropy", epochs=2),
            max_iterations=3,
        )
    )
    assert seen_iterations == []
    assert legacy_state.runs[0].planner_decision is not None
    assert "[loop guard]" in legacy_state.runs[0].planner_decision.rationale

    # Same healthy outcome with ReActPlannerStrategy (loop guard fires before strategy).
    react_calls = 0

    def never_called(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        nonlocal react_calls
        react_calls += 1
        return ModelResponse(parts=[TextPart("unused")])

    react_loop = ExperimentLoop(
        strategy=ReActPlannerStrategy(ExperimentPlanner(model=FunctionModel(never_called))),
        train_backend=_SequenceTrainBackend(healthy_seq),
        infer_backend=_SequenceInferBackend(healthy_seq),
    )
    react_state = asyncio.run(
        react_loop.run(
            hypothesis="Compatibility",
            train_ref=dataset,
            val_ref=dataset,
            architecture=ArchitectureSpec(name="resnet18", family="cnn", input_shape=(64, 64)),
            training_config=TrainingConfig(loss="cross_entropy", epochs=2),
            max_iterations=3,
        )
    )
    assert react_calls == 0
    assert react_state.runs[0].planner_decision == legacy_state.runs[0].planner_decision

    # Non-healthy first iteration still invokes decide-only custom strategy without decide_with_context.
    overfit_seq = [(0.92, 0.70), (0.90, 0.88)]
    legacy_loop_2 = ExperimentLoop(
        strategy=CustomLegacyStrategy(),
        train_backend=_SequenceTrainBackend(overfit_seq),
        infer_backend=_SequenceInferBackend(overfit_seq),
    )
    state_2 = asyncio.run(
        legacy_loop_2.run(
            hypothesis="Custom strategy called",
            train_ref=dataset,
            val_ref=dataset,
            architecture=ArchitectureSpec(name="resnet18", family="cnn", input_shape=(64, 64)),
            training_config=TrainingConfig(loss="cross_entropy", epochs=2),
            max_iterations=3,
        )
    )
    assert seen_iterations == [0]
    assert len(state_2.runs) == 2


def test_default_disabled_parity_matches_upstream_exact_prompt_and_payload(tmp_path: Path):
    """Test 1: Diagnostics disabled (default) sends exact upstream system & user prompt."""
    captured: list[tuple[str, str]] = []

    def capture_llm(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        captured.append(_extract_system_and_raw_user(messages))
        return ModelResponse(
            parts=[
                ToolCallPart(
                    info.output_tools[0].name,
                    {"action": "report", "rationale": "done", "updated_params": {}},
                )
            ]
        )

    runs = [
        _make_run(0, train_acc=0.92, val_acc=0.72, final_loss=0.18, weight_decay=1e-4),
        _make_run(1, train_acc=0.89, val_acc=0.76, final_loss=0.25, weight_decay=1e-2),
    ]
    state = ExperimentState(
        hypothesis="Substructure classification",
        current_iteration=1,
        max_iterations=4,
        runs=runs,
    )
    expected_user_raw = json.dumps(compact_state(state))

    # 1. Direct ExperimentPlanner() call (default include_diagnostics=False)
    planner_default = ExperimentPlanner(model=FunctionModel(capture_llm))
    asyncio.run(planner_default.decide(state))

    # 2. Direct ReActPlannerStrategy() call (default include_diagnostics=False)
    strategy_default = ReActPlannerStrategy(ExperimentPlanner(model=FunctionModel(capture_llm)))
    asyncio.run(strategy_default.decide(state))

    # 3. ExperimentLoop.run() with default ReActPlannerStrategy() vs upstream call-time payload
    dataset = DatasetRef(root=str(tmp_path), class_names=["a", "b", "c"], image_shape=(64, 64))
    seq = [(0.92, 0.72)]
    loop_default = ExperimentLoop(
        strategy=ReActPlannerStrategy(ExperimentPlanner(model=FunctionModel(capture_llm))),
        train_backend=_SequenceTrainBackend(seq),
        infer_backend=_SequenceInferBackend(seq),
    )
    asyncio.run(
        loop_default.run(
            hypothesis="Parity loop",
            train_ref=dataset,
            val_ref=dataset,
            architecture=ArchitectureSpec(name="resnet18", family="cnn", input_shape=(64, 64)),
            training_config=TrainingConfig(loss="cross_entropy", epochs=2),
            max_iterations=3,
        )
    )

    upstream_loop_raw: list[str] = []

    class _UpstreamCallTimeStrategy:
        name = "upstream-baseline"

        async def decide(self, s: ExperimentState) -> PlannerDecision:
            upstream_loop_raw.append(json.dumps(compact_state(s)))
            return PlannerDecision(action=PlannerAction.REPORT, rationale="done", updated_params={})

    asyncio.run(
        ExperimentLoop(
            strategy=_UpstreamCallTimeStrategy(),
            train_backend=_SequenceTrainBackend(seq),
            infer_backend=_SequenceInferBackend(seq),
        ).run(
            hypothesis="Parity loop",
            train_ref=dataset,
            val_ref=dataset,
            architecture=ArchitectureSpec(name="resnet18", family="cnn", input_shape=(64, 64)),
            training_config=TrainingConfig(loss="cross_entropy", epochs=2),
            max_iterations=3,
        )
    )

    expected_sys = planner_default._build_system_prompt(PLANNER_SYSTEM_PROMPT)
    assert len(captured) == 3
    for sys_prompt, _ in captured:
        assert sys_prompt == expected_sys
        assert PLANNER_SYSTEM_PROMPT in sys_prompt
        assert DIAGNOSTIC_PLANNER_INSTRUCTIONS not in sys_prompt
        assert "diagnostic_summary" not in sys_prompt

    assert captured[0][1] == expected_user_raw
    assert captured[1][1] == expected_user_raw
    assert captured[2][1] == upstream_loop_raw[0]
    assert "diagnostic_summary" not in captured[2][1]
    assert "loop_context" not in captured[2][1]


def test_opt_in_enables_diagnostic_guidance_and_preserves_history():
    """Test 2: Opting in adds diagnostic prompt guidance and diagnostic_summary alongside history."""
    captured: list[tuple[str, str]] = []

    def capture_llm(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        captured.append(_extract_system_and_raw_user(messages))
        return ModelResponse(
            parts=[
                ToolCallPart(
                    info.output_tools[0].name,
                    {"action": "report", "rationale": "done", "updated_params": {}},
                )
            ]
        )

    state = ExperimentState(
        hypothesis="Opt-in test",
        current_iteration=0,
        max_iterations=2,
        runs=[_make_run(0, train_acc=0.80, val_acc=0.75)],
    )
    planner = ExperimentPlanner(model=FunctionModel(capture_llm), include_diagnostics=True)
    strategy = ReActPlannerStrategy(planner)
    assert strategy.include_diagnostics is True
    asyncio.run(strategy.decide(state))

    sys_prompt, user_raw = captured[0]
    assert PLANNER_SYSTEM_PROMPT in sys_prompt
    assert DIAGNOSTIC_PLANNER_INSTRUCTIONS in sys_prompt
    parsed = json.loads(user_raw)
    base = compact_state(state)
    for key, val in base.items():
        assert parsed[key] == val
    assert "diagnostic_summary" in parsed
    assert parsed["diagnostic_summary"]["loop_context"]["available"] is False


def _prompt_capturing_model(captured: list[tuple[str, str]]) -> FunctionModel:
    def capture_llm(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        captured.append(_extract_system_and_raw_user(messages))
        return ModelResponse(
            parts=[
                ToolCallPart(
                    info.output_tools[0].name,
                    {"action": "report", "rationale": "done", "updated_params": {}},
                )
            ]
        )

    return FunctionModel(capture_llm)


@pytest.mark.parametrize("planner_diagnostics", [False, True])
@pytest.mark.parametrize("switch", ["strategy", "call"])
def test_diagnostics_switch_also_switches_prompt_guidance(planner_diagnostics, switch):
    """Turning diagnostics on or off through the strategy or decide() matches the planner switch (#331)."""
    captured: list[tuple[str, str]] = []
    planner = ExperimentPlanner(
        model=_prompt_capturing_model(captured), include_diagnostics=planner_diagnostics
    )
    state = ExperimentState(
        hypothesis="Switch test",
        current_iteration=0,
        max_iterations=2,
        runs=[_make_run(0, train_acc=0.80, val_acc=0.75)],
    )
    wanted = not planner_diagnostics
    if switch == "strategy":
        decide = lambda: ReActPlannerStrategy(planner, include_diagnostics=wanted).decide(state)  # noqa: E731
    else:
        decide = lambda: planner.decide(state, include_diagnostics=wanted)  # noqa: E731

    asyncio.run(decide())
    asyncio.run(decide())

    for sys_prompt, user_raw in captured:
        assert PLANNER_SYSTEM_PROMPT in sys_prompt
        assert (DIAGNOSTIC_PLANNER_INSTRUCTIONS in sys_prompt) is wanted
        assert ("diagnostic_summary" in json.loads(user_raw)) is wanted
    assert planner._counterpart is not None
    assert planner._counterpart.include_diagnostics is wanted


def test_diagnostics_switch_keeps_a_custom_system_prompt():
    """A planner built from a custom config keeps its own prompt when diagnostics are switched on."""
    captured: list[tuple[str, str]] = []
    config = BaseAgentConfig(
        name="CustomPlanner",
        description="Custom planner",
        custom_system_prompt="CUSTOM_PROMPT_ONLY",
        model=_prompt_capturing_model(captured),
    )
    state = ExperimentState(
        hypothesis="Custom prompt",
        current_iteration=0,
        max_iterations=2,
        runs=[_make_run(0, train_acc=0.80, val_acc=0.75)],
    )

    asyncio.run(ExperimentPlanner(config=config).decide(state, include_diagnostics=True))

    sys_prompt, user_raw = captured[0]
    assert "CUSTOM_PROMPT_ONLY" in sys_prompt
    assert DIAGNOSTIC_PLANNER_INSTRUCTIONS not in sys_prompt
    assert "diagnostic_summary" in json.loads(user_raw)


def test_decide_with_context_strategy_without_opt_in_receives_no_context(tmp_path: Path):
    """A strategy defining decide_with_context without opt-in must not receive loop context."""

    class _ContextCapableWithoutOptIn:
        name = "no-opt-in"

        def __init__(self, include_diagnostics: bool | None = None) -> None:
            self.decide_calls = 0
            self.context_calls = 0
            if include_diagnostics is not None:
                self.include_diagnostics = include_diagnostics

        async def decide(self, state: ExperimentState) -> PlannerDecision:
            self.decide_calls += 1
            return PlannerDecision(action=PlannerAction.REPORT, rationale="done", updated_params={})

        async def decide_with_context(self, state: ExperimentState, loop_context: dict) -> PlannerDecision:
            self.context_calls += 1
            return PlannerDecision(action=PlannerAction.REPORT, rationale="unexpected", updated_params={})

    dataset = DatasetRef(root=str(tmp_path), class_names=["a", "b", "c"], image_shape=(64, 64))
    seq = [(0.92, 0.72)]
    for strat in (_ContextCapableWithoutOptIn(), _ContextCapableWithoutOptIn(include_diagnostics=False)):
        asyncio.run(
            ExperimentLoop(
                strategy=strat,
                train_backend=_SequenceTrainBackend(seq),
                infer_backend=_SequenceInferBackend(seq),
            ).run(
                hypothesis="Opt-in guard",
                train_ref=dataset,
                val_ref=dataset,
                architecture=ArchitectureSpec(name="resnet18", family="cnn", input_shape=(64, 64)),
                training_config=TrainingConfig(loss="cross_entropy", epochs=2),
                max_iterations=3,
            )
        )
        assert strat.decide_calls == 1
        assert strat.context_calls == 0


def test_diagnostic_summary_on_recorded_paper_runs():
    """Verify diagnostic summary directly on verbatim recorded runs without an LLM call."""
    from scripts.run_planner_reliability_v2 import build_states

    probes = build_states()
    healthy_state = ExperimentState.model_validate(probes["healthy"]["state"])
    overfit_state = ExperimentState.model_validate(probes["overfit"]["state"])

    overfit_summary = build_diagnostic_summary(overfit_state)
    assert overfit_summary["current_state"]["status"] == "ok"
    assert overfit_summary["metric_trends"]["status"] == "insufficient_history"
    assert overfit_summary["previous_interventions"]["total_transitions"] == 0

    healthy_summary = build_diagnostic_summary(healthy_state)
    serialized = json.dumps(healthy_summary, allow_nan=False)
    assert serialized

    assert healthy_summary["current_state"]["status"] == "ok"
    assert healthy_summary["current_state"]["val_accuracy_source"] == "analysis_result"
    assert healthy_summary["metric_trends"]["status"] == "ok"
    assert healthy_summary["metric_trends"]["num_runs"] == len(healthy_state.runs)
    assert healthy_summary["metric_trends"]["val_accuracy"]["direction"] == "improving"
    assert healthy_summary["metric_trends"]["abs_gap"]["direction"] == "closing"
    assert healthy_summary["previous_interventions"]["total_transitions"] == len(healthy_state.runs) - 1
    assert healthy_summary["previous_interventions"]["transitions"][0]["changed_params"] == {
        "training.augment": {"from": False, "to": True}
    }
    assert healthy_summary["loop_context"]["available"] is False


def test_stop_guard_regression_parity_between_diagnostics_off_and_on(tmp_path: Path):
    """Test 9: Deterministic stop guards behave identically with diagnostics off vs on."""
    dataset = DatasetRef(root=str(tmp_path), class_names=["a", "b", "c"], image_shape=(64, 64))
    scenarios = [
        ("healthy", [(0.82, 0.80)], None),
        ("collapse_then_patience", [(0.35, 0.33), (0.36, 0.34)], None),
        ("regression_then_patience", [(0.92, 0.80), (0.60, 0.58)], 0.70),
    ]

    for name, seq, min_val in scenarios:
        decisions_by_mode: dict[bool, list[str | None]] = {}
        for diag_enabled in (False, True):
            def fake_llm(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
                return ModelResponse(
                    parts=[
                        ToolCallPart(
                            info.output_tools[0].name,
                            {
                                "action": "train",
                                "rationale": "adjust wd",
                                "updated_params": {"weight_decay": 1e-2},
                            },
                        )
                    ]
                )

            loop = ExperimentLoop(
                strategy=ReActPlannerStrategy(
                    ExperimentPlanner(model=FunctionModel(fake_llm), include_diagnostics=diag_enabled)
                ),
                train_backend=_SequenceTrainBackend(seq),
                infer_backend=_SequenceInferBackend(seq),
            )
            st = asyncio.run(
                loop.run(
                    hypothesis=f"guard-{name}",
                    train_ref=dataset,
                    val_ref=dataset,
                    architecture=ArchitectureSpec(name="resnet18", family="cnn", input_shape=(64, 64)),
                    training_config=TrainingConfig(loss="cross_entropy", epochs=2),
                    max_iterations=4,
                    patience=2,
                    min_val_accuracy=min_val,
                )
            )
            decisions_by_mode[diag_enabled] = [
                r.planner_decision.rationale if r.planner_decision else None for r in st.runs
            ]
        assert decisions_by_mode[False] == decisions_by_mode[True]


def test_diagnostic_summary_stays_bounded_on_long_histories():
    runs = [
        _make_run(
            i,
            train_acc=0.60 + 0.01 * min(i, 20),
            val_acc=0.55 + 0.008 * min(i, 20),
            final_loss=max(0.1, 1.0 - 0.03 * i),
            weight_decay=1e-4 * (1 + i),
            dropout=round(0.01 * min(i, 40), 2),
        )
        for i in range(25)
    ]
    short_summary = build_diagnostic_summary(
        ExperimentState(hypothesis="short", current_iteration=3, max_iterations=30, runs=runs[:4]),
        loop_context={
            "gap_threshold": 0.06,
            "val_floor": 0.3833,
            "patience": 2,
            "no_improve": 0,
            "min_val_delta": 0.005,
            "max_val_regression": 0.1,
        },
    )
    long_summary = build_diagnostic_summary(
        ExperimentState(hypothesis="long", current_iteration=24, max_iterations=30, runs=runs),
        loop_context={
            "gap_threshold": 0.06,
            "val_floor": 0.3833,
            "patience": 2,
            "no_improve": 0,
            "min_val_delta": 0.005,
            "max_val_regression": 0.1,
        },
    )
    assert long_summary["metric_trends"]["num_runs"] == 25
    assert long_summary["metric_trends"]["window_runs"] == 5
    assert long_summary["previous_interventions"]["total_transitions"] == 24
    assert long_summary["previous_interventions"]["shown_transitions"] == 3
    assert len(long_summary["previous_interventions"]["transitions"]) == 3

    short_bytes = len(json.dumps(short_summary, allow_nan=False))
    long_bytes = len(json.dumps(long_summary, allow_nan=False))
    assert long_bytes < 5300
    assert abs(long_bytes - short_bytes) < 200


def test_planner_system_prompt_unchanged_and_diagnostic_guidance_covers_regimes():
    assert "diagnostic_summary" not in PLANNER_SYSTEM_PROMPT
    assert "val_floor" not in PLANNER_SYSTEM_PROMPT
    for token in (
        "diagnostic_summary",
        "current_state",
        "metric_trends",
        "previous_interventions",
        "loop_context",
        "Overfitting",
        "Underfitting",
        "Optimization problem",
        "Collapse",
        "Healthy/converged training",
    ):
        assert token in PLANNER_DIAGNOSTIC_SYSTEM_PROMPT
    assert not math.isnan(build_diagnostic_summary(ExperimentState(hypothesis="x"))["current_state"]["train_accuracy"] or 0.0)


def test_val_floor_and_small_gap_guidance_prevents_false_healthy_framing():
    """Confirm val_floor is documented strictly as a collapse floor, not a target."""
    from scripts.run_planner_reliability_v2 import build_states

    lower = " ".join(DIAGNOSTIC_PLANNER_INSTRUCTIONS.lower().split())
    assert "near-chance collapse threshold" in lower
    assert "not a target validation accuracy" in lower
    assert "does not establish that performance is good, healthy, sufficient, or converged" in lower
    assert "small train/validation gap alone does not establish healthy training or convergence" in lower
    assert "both `train_accuracy` and `val_accuracy` are relatively low" in lower
    assert "avoid adding regularization alone to an underfitting model" in lower
    assert "val_floor" not in PLANNER_SYSTEM_PROMPT

    underfit_state = ExperimentState.model_validate(build_states()["underfit"]["state"])
    summary = build_diagnostic_summary(
        underfit_state,
        loop_context={
            "gap_threshold": 0.06,
            "val_floor": 0.383333,
            "patience": 2,
            "no_improve": 0,
            "min_val_delta": 0.005,
            "max_val_regression": 0.10,
        },
    )
    rendered = json.dumps(summary, allow_nan=False).lower()
    assert summary["current_state"]["val_accuracy"] == pytest.approx(0.629444, abs=1e-4)
    assert summary["current_state"]["signed_gap"] == pytest.approx(0.020556, abs=1e-4)
    assert summary["loop_context"]["val_floor"] == pytest.approx(0.383333, abs=1e-5)
    assert "healthy" not in rendered
    assert "converged" not in rendered


@pytest.mark.parametrize(
    ("before", "after"),
    [
        (1e-6, 4e-7),  # rounds to 0.0 at 6 decimals
        (3.75e-5, 3.7e-5),  # equal at 6 decimals
    ],
)
def test_interventions_keep_small_learning_rates_exact(before, after):
    """A learning rate below 1e-6 isn't shown as 0.0, and a change past the 6th decimal is still listed."""
    state = ExperimentState(
        hypothesis="Small learning rates",
        current_iteration=1,
        max_iterations=3,
        runs=[_make_run(0, lr=before), _make_run(1, lr=after)],
    )

    transition = build_diagnostic_summary(state)["previous_interventions"]["transitions"][0]

    assert transition["changed_params"] == {
        "training.learning_rate": {"from": before, "to": after}
    }
    assert f"changed from {before} to {after}" in transition["observation"]


def test_current_state_reports_holdout_accuracy_and_macro_auc():
    state = ExperimentState(
        hypothesis="Complete current-state metrics",
        current_iteration=0,
        max_iterations=2,
        runs=[
            _make_run(
                0,
                train_acc=0.80,
                val_acc=0.70,
                final_loss=0.40,
                holdout_acc=0.72,
                macro_auc=0.90,
            )
        ],
    )

    curr = build_diagnostic_summary(state)["current_state"]

    assert curr["status"] == "ok"
    assert curr["holdout_accuracy"] == pytest.approx(0.72)
    assert curr["macro_auc"] == pytest.approx(0.90)


@pytest.mark.parametrize(
    ("train_acc", "val_acc"),
    [
        (None, 0.70),
        (0.80, None),
    ],
)
def test_current_state_marks_single_missing_accuracy_incomplete_with_null_gap(
    train_acc: float | None,
    val_acc: float | None,
):
    state = ExperimentState(
        hypothesis="Single missing accuracy",
        current_iteration=0,
        max_iterations=2,
        runs=[_make_run(0, train_acc=train_acc, val_acc=val_acc)],
    )

    curr = build_diagnostic_summary(state)["current_state"]

    assert curr["status"] == "incomplete_metrics"
    assert curr["train_accuracy"] == (
        pytest.approx(train_acc) if train_acc is not None else None
    )
    assert curr["val_accuracy"] == (
        pytest.approx(val_acc) if val_acc is not None else None
    )
    assert curr["signed_gap"] is None
    assert curr["abs_gap"] is None


@pytest.mark.parametrize(
    ("first_train", "first_val", "second_train", "second_val", "expected_val_dir", "expected_gap_dir", "expected_gap_delta"),
    [
        (0.80, 0.70, 0.80, 0.70, "stagnating", "stable", 0.0),
        (0.80, 0.70, 0.80, 0.75, "improving", "decreasing", -0.05),
        (0.80, 0.70, 0.90, 0.70, "stagnating", "increasing", 0.10),
    ],
)
def test_metric_trends_cover_stagnating_accuracy_and_signed_gap_directions(
    first_train: float,
    first_val: float,
    second_train: float,
    second_val: float,
    expected_val_dir: str,
    expected_gap_dir: str,
    expected_gap_delta: float,
):
    state = ExperimentState(
        hypothesis="Accuracy stagnation and signed gap directions",
        current_iteration=1,
        max_iterations=3,
        runs=[
            _make_run(0, train_acc=first_train, val_acc=first_val),
            _make_run(1, train_acc=second_train, val_acc=second_val),
        ],
    )

    trends = build_diagnostic_summary(state)["metric_trends"]

    assert trends["val_accuracy"]["direction"] == expected_val_dir
    assert trends["signed_gap"]["direction"] == expected_gap_dir
    assert trends["signed_gap"]["latest_delta"] == pytest.approx(expected_gap_delta)


@pytest.mark.parametrize(
    ("first_train", "first_val"),
    [
        (None, 0.70),
        (0.80, None),
    ],
)
def test_gap_trend_skips_runs_missing_train_or_val_accuracy(
    first_train: float | None,
    first_val: float | None,
):
    state = ExperimentState(
        hypothesis="Missing accuracy in gap trend",
        current_iteration=1,
        max_iterations=3,
        runs=[
            _make_run(0, train_acc=first_train, val_acc=first_val),
            _make_run(1, train_acc=0.80, val_acc=0.70),
        ],
    )

    trends = build_diagnostic_summary(state)["metric_trends"]

    assert trends["signed_gap"] == {
        "status": "insufficient_finite_values",
        "finite_points": 1,
    }
    assert trends["abs_gap"] == {
        "status": "insufficient_finite_values",
        "finite_points": 1,
    }


def test_intervention_outcomes_report_train_delta_loss_delta_and_macro_auc():
    state = ExperimentState(
        hypothesis="Complete intervention outcomes",
        current_iteration=1,
        max_iterations=3,
        runs=[
            _make_run(0, train_acc=0.80, val_acc=0.70, final_loss=0.40, macro_auc=0.85, dropout=0.0),
            _make_run(1, train_acc=0.85, val_acc=0.74, final_loss=0.30, macro_auc=0.90, dropout=0.2),
        ],
    )

    outcomes = build_diagnostic_summary(state)["previous_interventions"]["transitions"][0][
        "observed_outcomes"
    ]

    assert outcomes["val_accuracy"] == pytest.approx(0.74)
    assert outcomes["val_accuracy_delta"] == pytest.approx(0.04)
    assert outcomes["train_accuracy"] == pytest.approx(0.85)
    assert outcomes["train_accuracy_delta"] == pytest.approx(0.05)
    assert outcomes["final_loss"] == pytest.approx(0.30)
    assert outcomes["final_loss_delta"] == pytest.approx(-0.10)
    assert outcomes["macro_auc"] == pytest.approx(0.90)


@pytest.mark.parametrize(
    ("first_val", "second_val", "expected_val", "expected_snippet"),
    [
        (None, 0.70, 0.70, "Subsequent observed val_accuracy was 0.7000."),
        (0.70, None, None, "Subsequent observed val_accuracy was unavailable."),
    ],
)
def test_intervention_val_accuracy_delta_requires_both_runs(
    first_val: float | None,
    second_val: float | None,
    expected_val: float | None,
    expected_snippet: str,
):
    state = ExperimentState(
        hypothesis="Partial val accuracy across intervention",
        current_iteration=1,
        max_iterations=3,
        runs=[
            _make_run(0, train_acc=0.80, val_acc=first_val, dropout=0.0),
            _make_run(1, train_acc=0.80, val_acc=second_val, dropout=0.2),
        ],
    )

    transition = build_diagnostic_summary(state)["previous_interventions"]["transitions"][0]
    outcomes = transition["observed_outcomes"]

    assert outcomes["val_accuracy"] == (
        pytest.approx(expected_val) if expected_val is not None else None
    )
    assert outcomes["val_accuracy_delta"] is None
    assert expected_snippet in transition["observation"]
    assert "delta" not in transition["observation"]

