"""ReAct experiment loop — fully offline (scripted planner LLM + mock/tiny backends)."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

import numpy as np
import pytest
from pydantic import ValidationError
from pydantic_ai import ModelResponse, ToolCallPart
from pydantic_ai import exceptions as pydantic_ai_exceptions
from pydantic_ai.exceptions import ModelAPIError, ModelHTTPError
from pydantic_ai.models.function import FunctionModel

from dlens.agents._experiment_loop import (
    ExperimentLoop,
    ExperimentLoopError,
    PlannerCallError,
    RunFailedError,
    _apply,
    best_run_by_val_accuracy,
    compact_state,
)
from dlens.agents._experiment_planner import ExperimentPlanner, ReActPlannerStrategy
from dlens.agents._report import ReportAgent
from dlens.agents._scripted_planner import (
    make_scripted_planner_model,
    make_scripted_report_model,
)
from dlens.schemas._downstream import AnalysisResult, DatasetRef, InferResult, TrainResult
from dlens.schemas._experiment import (
    ExperimentRun,
    ExperimentState,
    PlannerAction,
    PlannerDecision,
)
from dlens.schemas._model_design import ArchFamily, ArchitectureSpec, TrainingConfig
from dlens.schemas._simulation import SimConfig, SimOutput, SubstructureType
from dlens.tools._hashing import ChecksumMismatchError
from dlens.tools._inference import MockInferBackend
from dlens.tools._training import MockTrainBackend, TrainingDivergedError


def _ref() -> DatasetRef:
    return DatasetRef(root="/nonexistent", class_names=["a", "b"], image_shape=(8, 8), num_samples=8)


def _arch(name: str = "resnet18") -> ArchitectureSpec:
    return ArchitectureSpec(
        name=name, family=ArchFamily.RESNET, input_shape=(8, 8), channels=1, num_classes=2
    )


def _cfg(**kw) -> TrainingConfig:
    base = dict(loss="cross_entropy", epochs=2, batch_size=8)
    base.update(kw)
    return TrainingConfig(**base)


def _scripted_strategy(decisions):
    return ReActPlannerStrategy(ExperimentPlanner(model=make_scripted_planner_model(decisions)))


def test_loop_applies_decisions_then_guard_stops():
    # Mock metrics are constant (train .9 / val .75, gap .15): the planner acts on
    # iterations 0 and 1; the no-improvement guard must stop the loop at iteration 2.
    decisions = [
        {"action": "train", "rationale": "Large train/val gap -> add dropout.",
         "updated_params": {"dropout": 0.5}},
        {"action": "train", "rationale": "Gap persists -> add augmentation.",
         "updated_params": {"augment": True, "weight_decay": 0.001}},
    ]
    loop = ExperimentLoop(
        strategy=_scripted_strategy(decisions),
        train_backend=MockTrainBackend(),
        infer_backend=MockInferBackend(),
    )
    state = asyncio.run(loop.run(
        hypothesis="does regularization close the gap?",
        train_ref=_ref(), val_ref=_ref(),
        architecture=_arch(), training_config=_cfg(),
        max_iterations=4, gap_threshold=0.06, patience=2,
    ))
    assert len(state.runs) == 3
    # decisions were applied to the carried-forward config
    assert state.runs[0].training_config.dropout == 0.0
    assert state.runs[1].training_config.dropout == 0.5
    assert state.runs[2].training_config.augment is True
    assert state.runs[2].training_config.weight_decay == 0.001
    # the last run was stopped by the code-side guard
    assert state.runs[-1].planner_decision.action == PlannerAction.REPORT
    assert state.runs[-1].planner_decision.source == "loop_guard"
    assert state.runs[-1].planner_decision.planner_decision is None
    assert "[loop guard]" in state.runs[-1].planner_decision.rationale
    # planner reasoning captured on the LLM-decided runs
    assert "dropout" in state.runs[0].planner_decision.rationale
    assert state.runs[0].planner_decision.source == "planner"
    assert state.runs[0].planner_decision.planner_decision is None
    assert state.runs[0].planner_decision.updated_params == {"dropout": 0.5}


def test_loop_gap_closed_guard_skips_planner():
    class SmallGapTrain:
        name = "fake"

        def train(self, dataset, architecture, config):
            return TrainResult(run_id="r", weights_path="w", backend="fake",
                               num_classes=2, metrics={"train_accuracy": 0.80}, epochs_run=1)

    class RaisingStrategy:
        name = "should-not-run"

        async def decide(self, state):  # pragma: no cover - must never be called
            raise AssertionError("planner must not be consulted once the gap is closed")

    loop = ExperimentLoop(
        strategy=RaisingStrategy(), train_backend=SmallGapTrain(), infer_backend=MockInferBackend()
    )
    state = asyncio.run(loop.run(
        hypothesis="h", train_ref=_ref(), val_ref=_ref(),
        architecture=_arch(), training_config=_cfg(),
        max_iterations=3, gap_threshold=0.06,
    ))
    # mock infer accuracy is 0.75 -> gap 0.05 <= 0.06 -> stop immediately
    assert len(state.runs) == 1
    assert state.runs[0].planner_decision.source == "loop_guard"
    assert state.runs[0].planner_decision.action == PlannerAction.REPORT
    assert state.runs[0].planner_decision.planner_decision is None
    assert "gap closed" in state.runs[0].planner_decision.rationale


def test_loop_stops_cleanly_on_invalid_planner_params():
    # dropout=1.0 passes the planner's schema (updated_params is a free dict) but
    # fails TrainingConfig validation (lt=1). The loop must end like a guard stop
    # and hand back the completed runs instead of raising.
    decisions = [
        {"action": "train", "rationale": "Large train/val gap -> maximum dropout.",
         "updated_params": {"dropout": 1.0}},
        {"action": "train", "rationale": "never reached", "updated_params": {"augment": True}},
    ]
    loop = ExperimentLoop(
        strategy=_scripted_strategy(decisions),
        train_backend=MockTrainBackend(),
        infer_backend=MockInferBackend(),
    )
    state = asyncio.run(loop.run(
        hypothesis="h", train_ref=_ref(), val_ref=_ref(),
        architecture=_arch(), training_config=_cfg(),
        max_iterations=4, gap_threshold=0.06, patience=3,
    ))
    assert len(state.runs) == 1  # the completed run is kept
    last = state.runs[-1].planner_decision
    assert last.action == PlannerAction.REPORT
    assert last.source == "loop_guard"
    assert last.planner_decision is not None
    assert last.planner_decision.source == "planner"
    assert last.planner_decision.action == PlannerAction.TRAIN
    assert last.planner_decision.rationale == "Large train/val gap -> maximum dropout."
    assert last.planner_decision.updated_params == {"dropout": 1.0}
    assert "[loop guard]" in last.rationale
    assert "dropout" in last.rationale


def test_loop_normalization_preserves_nested_planner_decision():
    original = PlannerDecision(
        action=PlannerAction.DESIGN_MODEL,
        rationale="Propose a smaller architecture.",
        updated_params={"dropout": 0.2},
        source="planner",
    )
    strategy_decision = PlannerDecision(
        action=PlannerAction.TRAIN,
        rationale="Apply augmentation.",
        updated_params={"augment": True},
        source="loop_guard",
        planner_decision=original,
    )

    class NestedDecisionStrategy:
        name = "nested-decision"

        async def decide(self, state):
            return strategy_decision

    loop = ExperimentLoop(
        strategy=NestedDecisionStrategy(),
        train_backend=MockTrainBackend(),
        infer_backend=MockInferBackend(),
    )
    state = asyncio.run(
        loop.run(
            hypothesis="preserve nested planner metadata",
            train_ref=_ref(),
            val_ref=_ref(),
            architecture=_arch(),
            training_config=_cfg(),
            max_iterations=2,
            gap_threshold=0.06,
            patience=3,
        )
    )

    effective = state.runs[0].planner_decision
    assert effective.source == "planner"
    assert effective.action == PlannerAction.TRAIN
    assert effective.rationale == "Apply augmentation."
    assert effective.updated_params == {"augment": True}
    assert effective.planner_decision == original
    assert effective.planner_decision.action == PlannerAction.DESIGN_MODEL
    assert effective.planner_decision.rationale == "Propose a smaller architecture."
    assert effective.planner_decision.updated_params == {"dropout": 0.2}
    assert state.runs[1].training_config.augment is True


def test_apply_validates_and_ignores_unknown_keys():
    arch, cfg = _apply(
        {"name": "resnet34", "dropout": 0.3, "bogus_key": 1}, _arch(), _cfg()
    )
    assert arch.name == "resnet34"
    assert cfg.dropout == 0.3
    with pytest.raises(Exception):
        _apply({"dropout": 1.5}, _arch(), _cfg())  # re-validation enforces bounds


@pytest.mark.parametrize("field", ["learning_rate", "weight_decay"])
def test_training_config_rejects_infinite_values(field):
    with pytest.raises(ValidationError):
        TrainingConfig(loss="cross_entropy", **{field: float("inf")})



@pytest.mark.parametrize("field", ["learning_rate", "weight_decay"])
@pytest.mark.parametrize("value", [float("inf"), "Infinity", "inf"])
def test_training_config_json_rejects_infinite_values(field, value):
    data = {"loss": "cross_entropy", field: value}

    with pytest.raises(ValidationError):
        TrainingConfig.model_validate_json(json.dumps(data))



def test_apply_rejects_infinite_learning_rate():
    with pytest.raises(ValidationError):
        _apply({"learning_rate": float("inf")}, _arch(), _cfg())


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("input_shape", (1, 1)),
        ("input_shape", (4096, 4096)),
        ("channels", 1),
        ("channels", 64),
        ("num_classes", 1),
        ("num_classes", 1000),
        ("num_classes", None),
    ],
)
def test_architecture_spec_accepts_bound_edges(field, value):
    kwargs = {
        "name": "resnet18",
        "family": ArchFamily.RESNET,
        "input_shape": (8, 8),
        "channels": 1,
        "num_classes": 2,
    }
    kwargs[field] = value
    arch = ArchitectureSpec(**kwargs)
    assert getattr(arch, field) == value


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("input_shape", (0, 8)),
        ("input_shape", (8, 0)),
        ("input_shape", (0, -5)),
        ("input_shape", (4097, 8)),
        ("input_shape", (8, 4097)),
        ("channels", 0),
        ("channels", -3),
        ("channels", 65),
        ("channels", 10**9),
        ("num_classes", 0),
        ("num_classes", -1),
        ("num_classes", 1001),
        ("num_classes", 10**9),
    ],
)
def test_architecture_spec_rejects_out_of_range_bounds(field, value):
    kwargs = {
        "name": "resnet18",
        "family": ArchFamily.RESNET,
        "input_shape": (8, 8),
        "channels": 1,
        "num_classes": 2,
    }
    kwargs[field] = value
    with pytest.raises(ValidationError) as exc_info:
        ArchitectureSpec(**kwargs)
    assert field in {err["loc"][0] for err in exc_info.value.errors()}


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("batch_size", 1),
        ("batch_size", 4096),
        ("epochs", 1),
        ("epochs", 1000),
    ],
)
def test_training_config_accepts_bound_edges(field, value):
    cfg = TrainingConfig(loss="cross_entropy", **{field: value})
    assert getattr(cfg, field) == value


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("batch_size", 0),
        ("batch_size", 4097),
        ("batch_size", 10**9),
        ("epochs", 0),
        ("epochs", 1001),
        ("epochs", 10**9),
    ],
)
def test_training_config_rejects_out_of_range_bounds(field, value):
    with pytest.raises(ValidationError) as exc_info:
        TrainingConfig(loss="cross_entropy", **{field: value})
    assert field in {err["loc"][0] for err in exc_info.value.errors()}


def test_apply_accepts_grouped_params():
    # LLMs reasonably emit the grouped form ({"training": {...}}) — regression for
    # the run where nested params were silently ignored.
    arch, cfg = _apply(
        {"training": {"augment": True, "early_stop_patience": 3},
         "architecture": {"name": "resnet18"}},
        _arch("resnet34"), _cfg(),
    )
    assert arch.name == "resnet18"
    assert cfg.augment is True
    assert cfg.early_stop_patience == 3


def test_loop_with_real_torch_backend(tmp_path: Path):
    pytest.importorskip("torch")
    from dlens.tools._torch_backends import TorchInferBackend, TorchTrainBackend

    rng = np.random.default_rng(0)
    for split in ("train", "val"):
        d = tmp_path / split
        d.mkdir()
        for label, c in enumerate(["a", "b"]):
            for i in range(6):
                base = np.zeros((16, 16)) if label == 0 else np.ones((16, 16)) * 3
                np.save(d / f"{c}_{i:04d}.npy", (base + rng.normal(0, 0.1, (16, 16))).astype(np.float32))
    refs = {
        s: DatasetRef(root=str(tmp_path / s), class_names=["a", "b"], image_shape=(16, 16), num_samples=12)
        for s in ("train", "val")
    }
    decisions = [{"action": "train", "rationale": "add dropout + augment + early stop",
                  "updated_params": {"dropout": 0.2, "augment": True, "early_stop_patience": 2}}]
    loop = ExperimentLoop(
        strategy=_scripted_strategy(decisions),
        train_backend=TorchTrainBackend(output_root=str(tmp_path / "m"), device="cpu"),
        infer_backend=TorchInferBackend(device="cpu"),
    )
    state = asyncio.run(loop.run(
        hypothesis="tiny", train_ref=refs["train"], val_ref=refs["val"],
        architecture=_arch(), training_config=_cfg(epochs=2),
        max_iterations=2, gap_threshold=-1.0,  # force full iterations
    ))
    assert 1 <= len(state.runs) <= 2
    for run in state.runs:
        assert run.train_result is not None and run.analysis_result is not None
        assert run.planner_decision is not None
    # second run (if reached) used the scripted regularization knobs
    if len(state.runs) == 2:
        assert state.runs[1].training_config.dropout == 0.2
        assert state.runs[1].training_config.augment is True

# --------------------------------------------------------------------------- #
# Collapse guard: a closed gap is only convergence if the model still works.
# Regression for the verification run where early stopping fired on the initial
# plateau, leaving train 0.374 / val 0.332 (chance) with a 0.042 gap that the
# old guard accepted as "gap closed".
# --------------------------------------------------------------------------- #


def _ref3(n: int = 12) -> DatasetRef:
    return DatasetRef(root="/nonexistent", class_names=["a", "b", "c"],
                      image_shape=(8, 8), num_samples=n)


class _ScriptedTrain:
    """Returns a scripted train accuracy per iteration."""

    name = "scripted"

    def __init__(self, accs): self.accs, self.n = list(accs), 0

    def train(self, dataset, architecture, config):
        acc = self.accs[min(self.n, len(self.accs) - 1)]
        self.n += 1
        return TrainResult(run_id=f"r{self.n}", weights_path="w", backend=self.name,
                           num_classes=dataset.num_classes,
                           metrics={"train_accuracy": acc}, epochs_run=1)


class _ScriptedInfer:
    """Returns a scripted validation accuracy per iteration."""

    name = "scripted"

    def __init__(self, accs): self.accs, self.n = list(accs), 0

    def infer(self, weights_path, dataset):
        acc = self.accs[min(self.n, len(self.accs) - 1)]
        self.n += 1
        k, n = dataset.num_classes, dataset.num_samples or dataset.num_classes * 4
        n_correct = round(acc * n)
        true = [i % k for i in range(n)]
        preds = [t if i < n_correct else (t + 1) % k for i, t in enumerate(true)]
        probs = [[(0.7 if c == p else 0.3 / max(k - 1, 1)) for c in range(k)] for p in preds]
        return InferResult(run_id=f"i{self.n}", num_samples=n, num_classes=k,
                           predictions=preds, probabilities=probs, true_labels=true,
                           accuracy=n_correct / n, backend=self.name)


def _run_scripted(train_accs, val_accs, decisions, **kw):
    loop = ExperimentLoop(
        strategy=_scripted_strategy(decisions),
        train_backend=_ScriptedTrain(train_accs),
        infer_backend=_ScriptedInfer(val_accs),
    )
    params = dict(hypothesis="h", train_ref=_ref3(), val_ref=_ref3(),
                  architecture=_arch(), training_config=_cfg(),
                  max_iterations=3, gap_threshold=0.06)
    params.update(kw)
    return asyncio.run(loop.run(**params))


# Each move leads to a setup no earlier iteration trained, so every run is scored anew.
_DECISIONS = [
    {"action": "train", "rationale": "gap -> augment", "updated_params": {"augment": True}},
    {"action": "train", "rationale": "recover -> dropout", "updated_params": {"dropout": 0.2}},
    {"action": "train", "rationale": "more dropout", "updated_params": {"dropout": 0.4}},
    {"action": "train", "rationale": "decay", "updated_params": {"weight_decay": 1e-3}},
]


def test_loop_rejects_collapse_as_convergence():
    # it0 gap 0.0833 (> threshold) -> planner acts; it1 collapses to chance with a
    # SMALL gap (0.0417) -> must NOT be reported as convergence; it2 recovers.
    state = _run_scripted(train_accs=[0.8333, 0.375, 0.8333],
                          val_accs=[0.75, 0.3333, 0.8333],
                          decisions=_DECISIONS)
    assert len(state.runs) == 3, "loop must keep iterating after a collapse"
    collapsed = state.runs[1]
    # the collapsed iteration's gap really is inside the threshold (0.0417 <= 0.06),
    # so only the val-accuracy floor can reject it
    assert 0.375 - 0.3333 <= 0.06
    assert collapsed.infer_result.accuracy < 1 / 3 + 0.05  # at chance -> collapsed
    assert collapsed.planner_decision.action == PlannerAction.TRAIN
    assert "gap closed" not in collapsed.planner_decision.rationale
    # once the model recovers, a genuine closure terminates normally
    assert "gap closed" in state.runs[2].planner_decision.rationale


def test_loop_rejects_large_val_regression():
    # No collapse (val 0.5 is above the 3-class floor of 0.383) but a 0.417 drop
    # from the best-so-far: still a failed intervention, not convergence.
    state = _run_scripted(train_accs=[0.9167, 0.55, 0.9167],
                          val_accs=[0.75, 0.5, 0.9167],
                          decisions=_DECISIONS)
    regressed = state.runs[1]
    assert 0.55 - 0.5 <= 0.06                       # gap is inside the threshold
    assert regressed.infer_result.accuracy > 1 / 3 + 0.05   # and NOT a collapse
    assert regressed.planner_decision.action == PlannerAction.TRAIN
    assert "gap closed" not in regressed.planner_decision.rationale


@pytest.mark.parametrize("patience", [3, 2])
def test_loop_regression_uses_peak_without_resetting_patience(patience, capsys):
    # The 0.004 gain raises the peak but falls short of min_val_delta.
    state = _run_scripted(
        train_accs=[0.95, 0.95, 0.74, 0.85],
        val_accs=[0.800, 0.804, 0.702, 0.840],
        decisions=_DECISIONS,
        val_ref=_ref3(n=1000), patience=patience, max_iterations=4,
    )
    decision = state.runs[2].planner_decision
    if patience == 3:
        assert decision.action == PlannerAction.TRAIN
        assert len(state.runs) == 4
        assert "gap closed" in state.runs[3].planner_decision.rationale
    else:
        assert len(state.runs) == 3
        assert "not improved for 2 iterations" in decision.rationale
    assert "regressed 0.1020 from best 0.8040" in capsys.readouterr().out


def test_loop_gain_above_min_delta_resets_patience():
    state = _run_scripted(
        train_accs=[0.95, 0.95, 0.85],
        val_accs=[0.800, 0.810, 0.840],
        decisions=_DECISIONS, val_ref=_ref3(n=1000), patience=1,
    )
    assert len(state.runs) == 3
    assert state.runs[1].planner_decision.action == PlannerAction.TRAIN


@pytest.mark.parametrize(
    "val_acc, expected_runs",
    [(0.705, 3), (0.704, 3), (0.703, 4)],
)
def test_loop_decimal_regression_limit(val_acc, expected_runs):
    # 804 -> 704 correct out of 1000 is exactly the default 0.10 drop.
    state = _run_scripted(
        train_accs=[0.95, 0.95, 0.74, 0.85],
        val_accs=[0.800, 0.804, val_acc, 0.840],
        decisions=_DECISIONS,
        val_ref=_ref3(n=1000), patience=3, max_iterations=4,
    )
    assert len(state.runs) == expected_runs
    decision = state.runs[2].planner_decision
    if expected_runs == 3:
        assert "gap closed" in decision.rationale
    else:
        assert decision.action == PlannerAction.TRAIN


def test_loop_drop_exactly_at_regression_limit_allows_convergence():
    # Binary-exact values isolate the strict comparison at the boundary.
    state = _run_scripted(
        train_accs=[0.96, 0.78], val_accs=[0.875, 0.750],
        decisions=_DECISIONS, val_ref=_ref3(n=1000), max_val_regression=0.125,
    )
    assert len(state.runs) == 2
    assert "gap closed" in state.runs[1].planner_decision.rationale


@pytest.mark.parametrize(
    "train_acc, val_acc",
    [(0.81, 0.75), (0.70, 0.76), (0.6667, 1092 / 1800)],
)
def test_loop_gap_at_threshold_allows_convergence(train_acc, val_acc):
    state = _run_scripted(
        train_accs=[train_acc],
        val_accs=[val_acc],
        decisions=_DECISIONS,
        val_ref=_ref3(n=1800),
    )

    assert len(state.runs) == 1
    assert state.runs[0].planner_decision.source == "loop_guard"
    assert "gap closed" in state.runs[0].planner_decision.rationale


def test_loop_gap_one_image_above_threshold_calls_planner():
    state = _run_scripted(
        train_accs=[0.6672, 0.8],
        val_accs=[1092 / 1800, 0.8],
        decisions=_DECISIONS,
        val_ref=_ref3(n=1800),
    )

    assert len(state.runs) == 2
    assert state.runs[0].planner_decision.action == PlannerAction.TRAIN
    assert state.runs[0].planner_decision.source == "planner"


def test_loop_gap_at_chance_still_calls_planner():
    binary_ref = _ref().model_copy(update={"num_samples": 1800})

    state = _run_scripted(
        train_accs=[0.56, 0.8],
        val_accs=[0.5, 0.8],
        decisions=_DECISIONS,
        train_ref=binary_ref,
        val_ref=binary_ref,
    )

    assert len(state.runs) == 2
    assert state.runs[0].planner_decision.action == PlannerAction.TRAIN
    assert state.runs[0].planner_decision.source == "planner"


@pytest.mark.parametrize("train_acc, expected_runs", [(0.8, 1), (0.8002, 2)])
def test_loop_zero_gap_threshold(train_acc, expected_runs):
    state = _run_scripted(
        train_accs=[train_acc, 0.8],
        val_accs=[0.8, 0.8],
        decisions=_DECISIONS,
        val_ref=_ref3(n=1800),
        gap_threshold=0,
    )

    assert len(state.runs) == expected_runs
    decision = state.runs[0].planner_decision

    if expected_runs == 1:
        assert "gap closed" in decision.rationale
    else:
        assert decision.action == PlannerAction.TRAIN


def test_loop_genuine_gap_closure_still_terminates_immediately():
    class _Raising:
        name = "should-not-run"

        async def decide(self, state):  # pragma: no cover - must not be called
            raise AssertionError("planner must not run once the gap genuinely closes")

    loop = ExperimentLoop(strategy=_Raising(), train_backend=_ScriptedTrain([0.8333]),
                          infer_backend=_ScriptedInfer([0.8333]))
    state = asyncio.run(loop.run(hypothesis="h", train_ref=_ref3(), val_ref=_ref3(),
                                 architecture=_arch(), training_config=_cfg(),
                                 max_iterations=3, gap_threshold=0.06))
    assert len(state.runs) == 1
    assert "gap closed" in state.runs[0].planner_decision.rationale


def test_loop_large_negative_gap_consults_planner(capsys):
    state = _run_scripted(train_accs=[0.20, 0.20], val_accs=[0.75, 0.75],
                          decisions=_DECISIONS, max_iterations=2)

    assert state.runs[0].planner_decision.action == PlannerAction.TRAIN
    assert "gap closed" not in state.runs[0].planner_decision.rationale
    assert "absolute gap" not in capsys.readouterr().out


def test_loop_small_negative_gap_still_counts_as_closed():
    class _Raising:
        name = "should-not-run"

        async def decide(self, state):  # pragma: no cover - must not be called
            raise AssertionError("planner must not run once the absolute gap closes")

    loop = ExperimentLoop(strategy=_Raising(), train_backend=_ScriptedTrain([0.70]),
                          infer_backend=_ScriptedInfer([0.75]))
    state = asyncio.run(loop.run(hypothesis="h", train_ref=_ref3(), val_ref=_ref3(),
                                 architecture=_arch(), training_config=_cfg(),
                                 max_iterations=3, gap_threshold=0.06))
    assert len(state.runs) == 1
    assert "gap closed" in state.runs[0].planner_decision.rationale


def test_loop_min_val_accuracy_override_is_honored():
    # An explicit floor above the observed val accuracy rejects the closure even
    # though the model is far from chance.
    state = _run_scripted(train_accs=[0.8333, 0.8333], val_accs=[0.8333, 0.8333],
                          decisions=_DECISIONS, min_val_accuracy=0.95, max_iterations=2)
    assert "gap closed" not in (state.runs[0].planner_decision.rationale or "")
    assert state.runs[0].planner_decision.action == PlannerAction.TRAIN


def test_best_run_by_val_accuracy_picks_best_not_last():
    state = _run_scripted(train_accs=[0.8333, 0.4167, 0.4167],
                          val_accs=[0.75, 0.3333, 0.3333],
                          decisions=_DECISIONS)
    best = best_run_by_val_accuracy(state)
    assert best is state.runs[0]                       # best, not the collapsed last
    assert best.infer_result.accuracy == 0.75
    assert best is not state.runs[-1]


def test_best_run_by_val_accuracy_empty_state():
    assert best_run_by_val_accuracy(ExperimentState(hypothesis="h", max_iterations=1)) is None


def test_report_agent_uses_compact_state():
    # Regression test: ReportAgent must strip per-sample inference arrays and
    # sim_output (matching ExperimentPlanner) while keeping metrics and metadata.
    n, k = 200, 3
    rng = np.random.default_rng(0)
    runs = []
    for i, (arch_name, val_acc) in enumerate([("resnet18", 0.75), ("resnet34", 0.85)]):
        probs = rng.dirichlet(np.ones(k), n)
        sim_cfg = SimConfig(substructure_type=SubstructureType.CDM)
        runs.append(
            ExperimentRun(
                iteration=i,
                sim_config=sim_cfg,
                sim_output=SimOutput(
                    run_id=f"s{i}",
                    config=sim_cfg,
                    num_generated=500,
                    image_shape=(8, 8),
                    pixel_value_range=(0.0, 1.0),
                    timestamp="2026-01-01T00:00:00Z",
                    output_dir="/tmp/sim",
                    filenames=[f"cdm_{j:04d}.npy" for j in range(500)],
                ),
                architecture=_arch(arch_name),
                training_config=_cfg(dropout=0.0 if i == 0 else 0.3),
                train_result=TrainResult(
                    run_id=f"t{i}",
                    weights_path="w",
                    backend="mock",
                    num_classes=k,
                    metrics={"train_accuracy": 0.9},
                    epochs_run=2,
                ),
                infer_result=InferResult(
                    run_id=f"i{i}",
                    num_samples=n,
                    num_classes=k,
                    predictions=probs.argmax(1).tolist(),
                    probabilities=probs.tolist(),
                    true_labels=rng.integers(0, k, n).tolist(),
                    accuracy=val_acc,
                    backend="mock",
                ),
                analysis_result=AnalysisResult(
                    accuracy=val_acc,
                    macro_auc=0.9,
                    confusion_matrix=[[60, 5, 5], [5, 60, 5], [5, 5, 50]],
                    per_class={"a": {"precision": 0.85, "recall": 0.85, "f1": 0.85, "support": 70}},
                    summary="solid validation accuracy",
                ),
            )
        )
    state = ExperimentState(
        hypothesis="Does dropout improve lensing classification?",
        current_iteration=1,
        max_iterations=2,
        runs=runs,
    )

    def _recording(inner: FunctionModel, prompts: list[str]) -> FunctionModel:
        def respond(messages, info):
            for msg in messages:
                for part in msg.parts:
                    if getattr(part, "part_kind", "") == "user-prompt":
                        prompts.append(part.content)
            return inner.function(messages, info)

        return FunctionModel(respond)

    report_prompts: list[str] = []
    planner_prompts: list[str] = []
    report_result = asyncio.run(
        ReportAgent(model=_recording(make_scripted_report_model(), report_prompts)).write(state)
    )
    asyncio.run(
        ExperimentPlanner(
            model=_recording(make_scripted_planner_model([]), planner_prompts)
        ).decide(state)
    )

    assert len(report_prompts) == 1
    assert len(planner_prompts) == 1
    assert report_prompts[0] == planner_prompts[0]

    payload = json.loads(report_prompts[0])
    assert payload["hypothesis"] == state.hypothesis
    assert len(payload["runs"]) == 2
    for i, run_payload in enumerate(payload["runs"]):
        assert "sim_output" not in run_payload
        assert run_payload["train_result"]["metrics"]["train_accuracy"] == 0.9
        assert run_payload["analysis_result"]["accuracy"] == runs[i].analysis_result.accuracy
        infer_payload = run_payload["infer_result"]
        assert infer_payload["accuracy"] == runs[i].infer_result.accuracy
        assert "predictions" not in infer_payload
        assert "probabilities" not in infer_payload
        assert "true_labels" not in infer_payload

    assert report_result.output.hypothesis == state.hypothesis
    assert report_result.output.best_accuracy == 0.85
    assert report_result.output.final_architecture == "resnet34"


def test_compact_state_excludes_shadow_metadata_for_planner_and_report():
    sim_cfg = SimConfig(substructure_type=SubstructureType.CDM)
    base_run = ExperimentRun(
        iteration=0,
        sim_config=sim_cfg,
        sim_output=SimOutput(
            run_id="s0",
            config=sim_cfg,
            num_generated=4,
            image_shape=(8, 8),
            pixel_value_range=(0.0, 1.0),
            timestamp="2026-01-01T00:00:00Z",
            output_dir="/tmp/sim",
            filenames=["cdm_0000.npy"],
        ),
        architecture=_arch("resnet18"),
        training_config=_cfg(),
        train_result=TrainResult(
            run_id="t0",
            weights_path="w",
            backend="mock",
            num_classes=2,
            metrics={"train_accuracy": 0.8},
            epochs_run=2,
        ),
        infer_result=InferResult(
            run_id="i0",
            num_samples=2,
            num_classes=2,
            predictions=[0, 1],
            probabilities=[[0.9, 0.1], [0.2, 0.8]],
            true_labels=[0, 1],
            accuracy=0.78,
            backend="mock",
        ),
        analysis_result=AnalysisResult(
            accuracy=0.78,
            confusion_matrix=[[1, 0], [0, 1]],
            per_class={},
            summary="gap closed",
        ),
        planner_decision=PlannerDecision(
            action=PlannerAction.REPORT,
            rationale="[loop guard] gap closed",
            source="loop_guard",
        ),
    )
    shadow_decision_run = base_run.model_copy(
        update={
            "shadow_planner_decision": PlannerDecision(
                action=PlannerAction.TRAIN,
                rationale="Try dropout.",
                updated_params={"dropout": 0.3},
                source="planner",
            ),
            "shadow_guard_kind": "gap_closed",
        }
    )
    shadow_error_run = base_run.model_copy(
        update={
            "iteration": 1,
            "shadow_guard_kind": "patience",
            "shadow_planner_error": "RuntimeError",
        }
    )
    base_state = ExperimentState(
        hypothesis="h",
        current_iteration=1,
        max_iterations=2,
        runs=[base_run, base_run.model_copy(update={"iteration": 1})],
    )
    shadow_state = ExperimentState(
        hypothesis="h",
        current_iteration=1,
        max_iterations=2,
        runs=[shadow_decision_run, shadow_error_run],
    )

    expected = compact_state(base_state)
    actual = compact_state(shadow_state)
    assert actual == expected
    for run_payload in actual["runs"]:
        for key in (
            "sim_output",
            "shadow_planner_decision",
            "shadow_guard_kind",
            "shadow_planner_error",
        ):
            assert key not in run_payload
        infer_payload = run_payload["infer_result"]
        assert "predictions" not in infer_payload
        assert "probabilities" not in infer_payload
        assert "true_labels" not in infer_payload

    def _recording(inner: FunctionModel, prompts: list[str]) -> FunctionModel:
        def respond(messages, info):
            for msg in messages:
                for part in msg.parts:
                    if getattr(part, "part_kind", "") == "user-prompt":
                        prompts.append(part.content)
            return inner.function(messages, info)

        return FunctionModel(respond)

    planner_prompts: list[str] = []
    report_prompts: list[str] = []
    asyncio.run(
        ExperimentPlanner(
            model=_recording(make_scripted_planner_model([]), planner_prompts)
        ).decide(shadow_state)
    )
    asyncio.run(
        ReportAgent(
            model=_recording(make_scripted_report_model(), report_prompts)
        ).write(shadow_state)
    )

    expected_json = json.dumps(expected)
    assert planner_prompts == [expected_json]
    assert report_prompts == [expected_json]


_MISSING_INFER_RESULT = object()


def _state_with_runs(values):
    """Build measured accuracies; None means no analysis, the sentinel means no inference."""
    state = ExperimentState(hypothesis="h", max_iterations=len(values) or 1)
    for i, value in enumerate(values):
        if value is _MISSING_INFER_RESULT:
            infer_result = None
            value = 1.0
        else:
            infer_result = InferResult(
                run_id=f"i{i}",
                num_samples=4,
                num_classes=2,
                predictions=[0, 0, 0, 0],
                true_labels=[0, 0, 0, 0],
                accuracy=0.99,  # Backend summaries must not determine eligibility or rank.
            )
        analysis_result = None if value is None else AnalysisResult(
            accuracy=value,
            confusion_matrix=[],
            per_class={},
            summary="measured accuracy",
        )
        state.runs.append(ExperimentRun(
            iteration=i, infer_result=infer_result, analysis_result=analysis_result
        ))
    return state


def test_best_run_by_val_accuracy_skips_missing_infer_result():
    state = _state_with_runs([_MISSING_INFER_RESULT, 0.8])
    best = best_run_by_val_accuracy(state)
    assert best is state.runs[1]
    assert best.analysis_result.accuracy == 0.8


def test_best_run_by_val_accuracy_skips_missing_and_nonfinite_analysis():
    state = _state_with_runs([None, float("nan"), float("inf"), 0.5])
    best = best_run_by_val_accuracy(state)
    assert best is state.runs[3]
    assert best.analysis_result.accuracy == 0.5


def test_best_run_by_val_accuracy_returns_none_when_no_run_qualifies():
    state = _state_with_runs([_MISSING_INFER_RESULT, None, float("nan"), float("inf")])
    assert best_run_by_val_accuracy(state) is None


def test_best_run_by_val_accuracy_treats_zero_as_valid_and_keeps_earliest_tie():
    state = _state_with_runs([0.0, 0.0, None])
    best = best_run_by_val_accuracy(state)
    assert best is state.runs[0]
    assert best.analysis_result.accuracy == 0.0

    tied = _state_with_runs([0.5, 0.5])
    assert best_run_by_val_accuracy(tied) is tied.runs[0]


# --------------------------------------------------------------------------- #
# design_model decisions that leave the built model unchanged (issue #72).
# A searched spec carries explicit depths/widths, which build_model prefers over
# the name; a name-only change then retrains a bit-identical model while the
# history records the new name. The loop must stop with a guard instead.
# --------------------------------------------------------------------------- #


class _CountingTrain(MockTrainBackend):
    def __init__(self) -> None:
        super().__init__()
        self.calls: list[ArchitectureSpec] = []

    def train(self, dataset, architecture, config):
        self.calls.append(architecture)
        return super().train(dataset, architecture, config)


def _searched(family: ArchFamily, name: str = "search_winner") -> ArchitectureSpec:
    return ArchitectureSpec(
        name=name, family=family, input_shape=(8, 8), channels=1, num_classes=2,
        depths=[1, 2], widths=[8, 16],
    )


def _run_design_change(arch: ArchitectureSpec, params: dict):
    train = _CountingTrain()
    decisions = [{"action": "design_model", "rationale": "try another model",
                  "updated_params": params}]
    loop = ExperimentLoop(
        strategy=_scripted_strategy(decisions),
        train_backend=train,
        infer_backend=MockInferBackend(),
    )
    state = asyncio.run(loop.run(
        hypothesis="h", train_ref=_ref(), val_ref=_ref(),
        architecture=arch, training_config=_cfg(),
        max_iterations=4, gap_threshold=0.06, patience=3,
    ))
    return state, train


@pytest.mark.parametrize("family", [ArchFamily.RESNET, ArchFamily.CNN])
def test_loop_stops_on_name_only_change_of_searched_architecture(family):
    state, train = _run_design_change(_searched(family), {"name": "resnet34"})
    assert len(train.calls) == 1  # no second, identical training run
    assert len(state.runs) == 1
    last = state.runs[-1].planner_decision
    assert last.action == PlannerAction.REPORT
    assert last.source == "loop_guard"
    assert last.planner_decision is not None
    assert last.planner_decision.source == "planner"
    assert last.planner_decision.action == PlannerAction.DESIGN_MODEL
    assert last.planner_decision.updated_params == {"name": "resnet34"}
    assert "[loop guard]" in last.rationale
    assert "resnet34" in last.rationale
    assert "unchanged" in last.rationale


def test_loop_still_trains_when_design_change_alters_the_model():
    # Preset resnet18 -> resnet34 builds a different network.
    state, train = _run_design_change(_arch("resnet18"), {"name": "resnet34"})
    assert [a.name for a in train.calls[:2]] == ["resnet18", "resnet34"]
    assert len(state.runs) >= 2


def test_loop_still_trains_when_training_config_changes_with_name():
    # The model is unchanged, but the dropout change makes the run a new one.
    state, train = _run_design_change(
        _searched(ArchFamily.RESNET), {"name": "resnet34", "dropout": 0.3}
    )
    assert len(train.calls) >= 2
    assert state.runs[1].training_config.dropout == 0.3


def test_structure_key_ignores_labels_and_follows_structure():
    # The key the guard and the search dedup share: labels (name, physics_informed)
    # do not matter, structure and presets do.
    from dlens.agents._architecture_search import _structure_key as key

    base = _searched(ArchFamily.RESNET)
    assert key(base) == key(base.model_copy(update={"name": "other", "physics_informed": True}))
    assert key(base) != key(base.model_copy(update={"depths": [2, 2]}))
    assert key(base) != key(base.model_copy(update={"widths": [8, 32]}))
    assert key(base) != key(base.model_copy(update={"family": ArchFamily.CNN}))
    # presets: the name decides only while depths/widths are absent
    assert key(_arch("resnet18")) != key(_arch("resnet34"))
    assert key(_arch("resnet18")) == key(_arch("not_a_preset"))  # build_model's fallback


def test_architecture_identity_agrees_with_build_model_for_every_family():
    pytest.importorskip("torch")
    from dlens.agents._architecture_search import _structure_key as key
    from dlens.tools._torch_backends import build_model

    def shapes(spec):
        return tuple(tuple(v.shape) for v in build_model(spec).state_dict().values())

    specs = [
        _arch("resnet18"), _arch("resnet34"), _arch("custom"),
        _searched(ArchFamily.RESNET).model_copy(update={"name": "resnet34"}),
    ]
    for family in ArchFamily:
        specs.append(_searched(family))
        specs.append(_searched(family).model_copy(update={"name": "renamed", "physics_informed": True}))
        specs.append(_searched(family).model_copy(update={"depths": [2, 2], "widths": [8, 16]}))
        if family in (ArchFamily.VIT, ArchFamily.MLPMIXER, ArchFamily.HYBRID):
            specs.append(_searched(family).model_copy(update={"depths": [1, 1, 2], "widths": [8, 8, 16]}))
    for a in specs:
        for b in specs:
            same_model = shapes(a) == shapes(b)
            if key(a) == key(b):
                # never merge two specs that build different models
                assert same_model, (a.name, a.family, b.name, b.family)
            elif len(a.depths or ()) <= 2 and len(b.depths or ()) <= 2:
                # for presets and two-stage specs a split means a real difference
                assert not same_model, (a.name, a.family, b.name, b.family)


def test_loop_guard_stops_on_a_label_only_change_in_every_family():
    # The same decision through the loop: a rename that builds the identical model
    # is a no-op in each family, so the loop reports instead of retraining.
    for family in ArchFamily:
        state, train = _run_design_change(_searched(family), {"name": "just_a_label"})
        assert len(train.calls) == 1, family
        assert "[loop guard]" in state.runs[-1].planner_decision.rationale, family


# --------------------------------------------------------------------------- #
# Decisions that change nothing at all (issue #120): an unknown key (flat or
# grouped), a value that is already set, or no params. The #72 guard only ran
# when the architecture spec changed, so these retrained an identical run.
# --------------------------------------------------------------------------- #


def _run_decision(params: dict, action: str = "train"):
    train = _CountingTrain()
    decisions = [{"action": action, "rationale": "lower the learning rate",
                  "updated_params": params}]
    loop = ExperimentLoop(
        strategy=_scripted_strategy(decisions),
        train_backend=train,
        infer_backend=MockInferBackend(),
    )
    state = asyncio.run(loop.run(
        hypothesis="h", train_ref=_ref(), val_ref=_ref(),
        architecture=_arch(), training_config=_cfg(learning_rate=1e-3),
        max_iterations=4, gap_threshold=0.06, patience=3,
    ))
    return state, train


@pytest.mark.parametrize(
    ("params", "reason"),
    [
        ({"lr": 1e-4}, "ignored unknown params: lr"),
        ({"training": {"lr": 1e-4}}, "ignored unknown params: training.lr"),
        ({"learning_rate": 1e-3}, "already set: learning_rate=0.001"),
        ({}, "no params given"),
    ],
)
def test_loop_stops_when_decision_changes_nothing(params, reason):
    state, train = _run_decision(params)
    assert len(train.calls) == 1  # no second, identical training run
    assert len(state.runs) == 1
    last = state.runs[-1].planner_decision
    assert last.action == PlannerAction.REPORT
    assert last.source == "loop_guard"
    assert last.planner_decision is not None
    assert last.planner_decision.source == "planner"
    assert last.planner_decision.action == PlannerAction.TRAIN
    assert last.planner_decision.rationale == "lower the learning rate"
    assert last.planner_decision.updated_params == params
    assert "[loop guard]" in last.rationale
    assert "unchanged" in last.rationale
    assert reason in last.rationale


@pytest.mark.parametrize("action", ["design_model", "simulate"])
def test_no_change_guard_applies_whatever_the_action(action):
    state, train = _run_decision({"lr": 1e-4}, action=action)
    assert len(train.calls) == 1
    last = state.runs[-1].planner_decision
    assert last.source == "loop_guard"
    assert last.planner_decision.source == "planner"
    assert last.planner_decision.action == PlannerAction(action)
    assert "[loop guard]" in last.rationale


def test_loop_still_trains_when_config_really_changes():
    state, train = _run_decision({"learning_rate": 1e-4})
    assert len(train.calls) >= 2
    assert state.runs[1].training_config.learning_rate == 1e-4


def test_loop_still_trains_when_an_unknown_key_comes_with_a_real_change():
    state, train = _run_decision({"lr": 1e-4, "dropout": 0.3})
    assert len(train.calls) >= 2
    assert state.runs[1].training_config.dropout == 0.3


@pytest.mark.parametrize("patience", [0, -1, False, True, 2.5, "2"])
def test_loop_rejects_invalid_patience_before_calling_backends(patience):
    train = _CountingTrain()

    class _CountingInfer(MockInferBackend):
        def __init__(self):
            self.calls = 0

        def infer(self, weights_path, dataset):
            self.calls += 1
            return super().infer(weights_path, dataset)

    infer = _CountingInfer()

    class _RaisingStrategy:
        name = "should-not-run"

        async def decide(self, state):
            raise AssertionError("strategy.decide should not be called")

    loop = ExperimentLoop(
        strategy=_RaisingStrategy(),
        train_backend=train,
        infer_backend=infer,
    )
    with pytest.raises(ValueError, match="patience"):
        asyncio.run(loop.run(
            hypothesis="h", train_ref=_ref(), val_ref=_ref(),
            architecture=_arch(), training_config=_cfg(),
            max_iterations=4, gap_threshold=0.06, patience=patience,
        ))
    assert train.calls == []
    assert infer.calls == 0


@pytest.mark.parametrize("max_iterations", [True, False, 0, -1, 2.0, "2"])
def test_loop_rejects_invalid_max_iterations_before_calling_backends(max_iterations):
    train = _CountingTrain()

    class _RaisingStrategy:
        name = "should-not-run"

        async def decide(self, state):
            raise AssertionError("strategy.decide should not be called")

    loop = ExperimentLoop(
        strategy=_RaisingStrategy(),
        train_backend=train,
        infer_backend=MockInferBackend(),
    )
    with pytest.raises(ValueError, match="max_iterations must be an integer >= 1"):
        asyncio.run(loop.run(
            hypothesis="h", train_ref=_ref(), val_ref=_ref(),
            architecture=_arch(), training_config=_cfg(),
            max_iterations=max_iterations, gap_threshold=0.06, patience=2,
        ))
    assert train.calls == []


def test_loop_allows_max_iterations_two():
    state = _run_scripted(
        train_accs=[0.8333, 0.9167], val_accs=[0.75, 0.75],
        decisions=_DECISIONS, max_iterations=2, gap_threshold=0.06, patience=5,
    )
    assert len(state.runs) == 2


def test_loop_allows_patience_one():
    decisions = [{"action": "train", "rationale": "r", "updated_params": {"dropout": 0.2}}]
    train_one = _CountingTrain()
    loop = ExperimentLoop(
        strategy=_scripted_strategy(decisions),
        train_backend=train_one,
        infer_backend=MockInferBackend(),
    )
    state_one = asyncio.run(loop.run(
        hypothesis="h", train_ref=_ref(), val_ref=_ref(),
        architecture=_arch(), training_config=_cfg(),
        max_iterations=4, gap_threshold=0.06, patience=1,
    ))
    assert len(train_one.calls) == 2
    assert len(state_one.runs) == 2
    assert "[loop guard]" in state_one.runs[-1].planner_decision.rationale


@pytest.mark.parametrize(
    ("param", "value"),
    [
        *[
            (name, value)
            for name in (
                "gap_threshold",
                "min_val_delta",
                "min_val_accuracy",
                "min_val_above_chance",
                "max_val_regression",
            )
            for value in (True, False, float("nan"), float("inf"), float("-inf"))
        ],
        ("min_val_accuracy", -0.01),
        ("min_val_accuracy", 1.01),
        ("min_val_delta", -0.01),
        ("min_val_above_chance", -0.01),
        ("max_val_regression", -0.01),
    ],
)
def test_loop_rejects_invalid_thresholds_before_calling_backends(param, value):
    train = _CountingTrain()

    class _RaisingStrategy:
        name = "should-not-run"

        async def decide(self, state):
            raise AssertionError("strategy.decide should not be called")

    loop = ExperimentLoop(
        strategy=_RaisingStrategy(),
        train_backend=train,
        infer_backend=MockInferBackend(),
    )
    with pytest.raises(ValueError, match=param):
        asyncio.run(loop.run(
            hypothesis="h", train_ref=_ref(), val_ref=_ref(),
            architecture=_arch(), training_config=_cfg(), **{param: value},
        ))
    assert train.calls == []


@pytest.mark.parametrize("min_val_accuracy", [None, 0.0, 1.0])
def test_loop_accepts_valid_threshold_boundaries(min_val_accuracy):
    state = _run_scripted(
        train_accs=[0.8333], val_accs=[0.8333], decisions=[],
        max_iterations=1, gap_threshold=-1.0, min_val_delta=0.0,
        min_val_above_chance=0.0, max_val_regression=0.0,
        min_val_accuracy=min_val_accuracy,
    )
    assert len(state.runs) == 1



# --------------------------------------------------------------------------- #
# Names that are not a preset (issue #398): without explicit depths,
# build_model falls back to resnet18's blocks, so the run was trained as a
# resnet18 and recorded as, say, resnet50.
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize(
    ("start", "params", "name"),
    [
        ("resnet34", {"name": "resnet50"}, "resnet50"),
        ("resnet34", {"name": "resnet-34"}, "resnet-34"),
        ("resnet34", {"architecture": {"name": "resnet50"}}, "resnet50"),
        ("resnet34", {"name": "resnet50", "dropout": 0.3}, "resnet50"),
        # The built model stays a resnet18, but the dropout change gets this
        # past the no-change guard.
        ("resnet18", {"name": "resnet50", "dropout": 0.3}, "resnet50"),
        ("resnet34", {"name": "cnn_small", "family": "cnn"}, "cnn_small"),
    ],
)
def test_loop_stops_when_the_new_name_is_not_a_preset(start, params, name):
    state, train = _run_design_change(_arch(start), params)
    assert [a.name for a in train.calls] == [start]
    assert len(state.runs) == 1
    last = state.runs[-1].planner_decision
    assert last.action == PlannerAction.REPORT
    assert "[loop guard]" in last.rationale
    assert f"unknown preset {name!r}" in last.rationale
    assert "resnet18, resnet34" in last.rationale


@pytest.mark.parametrize("target_family", ["resnet", "cnn"])
def test_loop_stops_when_family_switch_leaves_unknown_preset(target_family):
    # Switching from a non-preset family (e.g. vit) to resnet/cnn without
    # changing name would silently fall back to resnet18's blocks.
    start = ArchitectureSpec(
        name="vit_small",
        family=ArchFamily.VIT,
        input_shape=(8, 8),
        channels=1,
        num_classes=2,
    )
    state, train = _run_design_change(start, {"family": target_family})
    assert [(a.family, a.name) for a in train.calls] == [(ArchFamily.VIT, "vit_small")]
    assert len(state.runs) == 1
    last = state.runs[-1].planner_decision
    assert last.action == PlannerAction.REPORT
    assert last.source == "loop_guard"
    assert "[loop guard]" in last.rationale
    assert "unknown preset 'vit_small'" in last.rationale
    assert "resnet18, resnet34" in last.rationale


@pytest.mark.parametrize(
    ("params", "family", "name"),
    [
        ({"name": "vit_large", "family": "vit"}, "vit", "vit_large"),
        ({"name": "mlpmixer_huge", "family": "mlpmixer"}, "mlpmixer", "mlpmixer_huge"),
        ({"name": "hybrid_big", "family": "hybrid"}, "hybrid", "hybrid_big"),
        ({"name": "equivariant_big", "family": "equivariant"}, "equivariant", "equivariant_big"),
        # Keeping the preset's name: the vit would still be recorded as resnet34.
        ({"family": "vit"}, "vit", "resnet34"),
        ({"family": "mlpmixer"}, "mlpmixer", "resnet34"),
    ],
)
def test_loop_stops_when_switch_to_a_family_without_presets_has_no_depths(
    params, family, name
):
    # Families other than cnn/resnet have no presets: without depths,
    # build_model builds the same default size whatever the name says.
    state, train = _run_design_change(_arch("resnet34"), params)
    assert [a.name for a in train.calls] == ["resnet34"]
    assert len(state.runs) == 1
    last = state.runs[-1].planner_decision
    assert last.action == PlannerAction.REPORT
    assert last.source == "loop_guard"
    assert "[loop guard]" in last.rationale
    assert f"{family} architecture {name!r} without depths and widths" in last.rationale
    assert last.planner_decision is not None
    assert last.planner_decision.updated_params == params


@pytest.mark.parametrize("family", ["mlpmixer", "hybrid"])
def test_loop_stops_when_a_default_size_start_switches_to_another_family_without_presets(
    family,
):
    # vit_small already has the default size, but a family-only switch would
    # train a default model of the new family and record it as vit_small.
    start = ArchitectureSpec(
        name="vit_small", family=ArchFamily.VIT,
        input_shape=(8, 8), channels=1, num_classes=2,
    )
    state, train = _run_design_change(start, {"family": family})
    assert [(a.family, a.name) for a in train.calls] == [(ArchFamily.VIT, "vit_small")]
    assert len(state.runs) == 1
    last = state.runs[-1].planner_decision
    assert last.action == PlannerAction.REPORT
    assert last.source == "loop_guard"
    assert f"{family} architecture 'vit_small' without depths and widths" in last.rationale
    assert last.planner_decision.updated_params == {"family": family}


def test_loop_keeps_tuning_a_default_size_start_of_a_family_without_presets():
    # The caller chose this start, so only a name or family the planner changes is checked.
    start = ArchitectureSpec(
        name="vit_small", family=ArchFamily.VIT,
        input_shape=(8, 8), channels=1, num_classes=2,
    )
    state, train = _run_design_change(start, {"learning_rate": 5e-4})
    assert [a.name for a in train.calls[:2]] == ["vit_small", "vit_small"]
    assert state.runs[1].training_config.learning_rate == 5e-4


@pytest.mark.parametrize("family", [ArchFamily.VIT, ArchFamily.MLPMIXER])
def test_new_name_is_only_a_label_on_a_sized_spec_of_a_family_without_presets(family):
    # Explicit depths decide what is built, so the new name cannot mislabel it.
    start = ArchitectureSpec(
        name="searched", family=family, input_shape=(8, 8), channels=1,
        num_classes=2, depths=[1, 1], widths=[16, 32],
    )
    state, train = _run_design_change(start, {"name": "renamed", "dropout": 0.3})
    assert [a.name for a in train.calls[:2]] == ["searched", "renamed"]
    assert state.runs[1].architecture.depths == [1, 1]


def test_loop_still_trains_when_family_switch_keeps_valid_preset():
    state, train = _run_design_change(_arch("resnet34"), {"family": "cnn"})
    assert [(a.family, a.name) for a in train.calls[:2]] == [
        (ArchFamily.RESNET, "resnet34"),
        (ArchFamily.CNN, "resnet34"),
    ]
    assert len(state.runs) >= 2


def test_loop_keeps_training_a_custom_named_start_that_switches_family():
    # my_baseline already used build_model's fallback, so this is not a new fallback.
    state, train = _run_design_change(_arch("my_baseline"), {"family": "cnn"})
    assert [(a.family, a.name) for a in train.calls[:2]] == [
        (ArchFamily.RESNET, "my_baseline"),
        (ArchFamily.CNN, "my_baseline"),
    ]
    assert len(state.runs) >= 2


@pytest.mark.parametrize("name", ["resnet18", "ResNet18"])
def test_loop_still_trains_when_the_new_name_is_a_preset(name):
    # build_model lowercases the name, so the guard has to as well.
    state, train = _run_design_change(_arch("resnet34"), {"name": name})
    assert [a.name for a in train.calls[:2]] == ["resnet34", name]
    assert len(state.runs) >= 2


@pytest.mark.parametrize("params", [{"dropout": 0.3}, {"name": "my_baseline", "dropout": 0.3}])
def test_loop_keeps_tuning_a_custom_named_start(params):
    # The caller chose this name; only a name the planner changes is checked.
    state, train = _run_design_change(_arch("my_baseline"), params)
    assert len(train.calls) >= 2
    assert state.runs[1].training_config.dropout == 0.3


@pytest.mark.parametrize("family", [ArchFamily.RESNET, ArchFamily.CNN])
def test_unknown_name_is_only_a_label_on_a_searched_spec(family):
    # Explicit depths decide what is built, so the name cannot pick the wrong preset.
    state, train = _run_design_change(_searched(family), {"name": "resnet50", "dropout": 0.3})
    assert len(train.calls) >= 2
    assert state.runs[1].architecture.depths == [1, 2]


def _sized_cnn() -> ArchitectureSpec:
    return ArchitectureSpec(
        name="cnn_medium_s4",
        family=ArchFamily.CNN,
        input_shape=(8, 8),
        channels=1,
        num_classes=2,
        depths=[2, 3, 3, 4],
        widths=[32, 64, 128, 256],
    )


def test_family_switch_to_preset_clears_sizes_and_matches_preset_structure():
    from dlens.agents._architecture_search import _structure_key

    # A family switch drops the old CNN's depths/widths so resnet34 builds its real preset.
    state, train = _run_design_change(_sized_cnn(), {"family": "resnet", "name": "resnet34"})
    assert len(train.calls) >= 2
    switched = train.calls[1]
    assert switched.family == ArchFamily.RESNET
    assert switched.name == "resnet34"
    assert switched.depths is None
    assert switched.widths is None
    assert _structure_key(switched) == _structure_key(_arch("resnet34"))
    assert len(state.runs) >= 2


@pytest.mark.parametrize(
    ("params", "expected_fragment"),
    [
        ({"family": "resnet", "name": "resnet50"}, "unknown preset 'resnet50'"),
        (
            {"family": "vit", "name": "vit_large"},
            "vit architecture 'vit_large' without depths and widths",
        ),
        ({"family": "resnet"}, "unknown preset 'cnn_medium_s4'"),
        (
            {"family": "vit"},
            "vit architecture 'cnn_medium_s4' without depths and widths",
        ),
    ],
)
def test_family_switch_from_sized_cnn_stops_on_unresolvable_targets(params, expected_fragment):
    state, train = _run_design_change(_sized_cnn(), params)
    assert len(train.calls) == 1
    assert len(state.runs) == 1
    last = state.runs[-1].planner_decision
    assert last.action == PlannerAction.REPORT
    assert last.source == "loop_guard"
    assert "[loop guard]" in last.rationale
    assert expected_fragment in last.rationale
    assert last.planner_decision is not None
    assert last.planner_decision.updated_params == params


@pytest.mark.parametrize(
    "params",
    [
        {"name": "cnn_renamed", "learning_rate": 5e-4},
        {"family": "cnn", "name": "cnn_renamed", "learning_rate": 5e-4},
    ],
)
def test_same_family_rename_with_learning_rate_keeps_explicit_sizes(params):
    state, train = _run_design_change(_sized_cnn(), params)
    assert len(train.calls) >= 2
    assert train.calls[1].name == "cnn_renamed"
    assert train.calls[1].depths == [2, 3, 3, 4]
    assert train.calls[1].widths == [32, 64, 128, 256]
    assert state.runs[1].training_config.learning_rate == 5e-4


@pytest.mark.parametrize(
    "bad_params",
    [
        {"optimizer": "rmsprop"},
        {"lr_scheduler": "step"},
        {"loss": "focal"},
    ],
)
def test_loop_stops_cleanly_on_invalid_training_choices(bad_params):
    state, train = _run_decision(bad_params)
    assert len(train.calls) == 1
    assert len(state.runs) == 1
    last = state.runs[-1].planner_decision
    assert last.action == PlannerAction.REPORT
    assert "[loop guard]" in last.rationale


@pytest.mark.parametrize(
    "params",
    [
        {"loss": "mse"},
        {"training": {"loss": "mse"}},
    ],
)
def test_loop_stops_cleanly_on_a_non_classification_loss(params):
    # The schema accepts "mse", but the loop only trains classifiers, so the
    # change must stop the loop instead of raising from the backend.
    state, train = _run_decision(params)
    assert len(train.calls) == 1
    assert len(state.runs) == 1
    last = state.runs[-1].planner_decision
    assert last.action == PlannerAction.REPORT
    assert last.source == "loop_guard"
    assert "[loop guard]" in last.rationale
    assert "invalid params" in last.rationale
    assert "loss" in last.rationale
    assert last.planner_decision.updated_params == params


@pytest.mark.parametrize(
    ("params", "field"),
    [
        ({"epochs": 10**9}, "epochs"),
        ({"epochs": 0}, "epochs"),
        ({"batch_size": 4097}, "batch_size"),
        ({"batch_size": 0}, "batch_size"),
    ],
)
def test_loop_stops_cleanly_on_out_of_range_planner_params(params, field):
    state, train = _run_decision(params)
    assert len(train.calls) == 1
    assert len(state.runs) == 1
    last = state.runs[-1].planner_decision
    assert last.action == PlannerAction.REPORT
    assert last.source == "loop_guard"
    assert last.planner_decision is not None
    assert last.planner_decision.action == PlannerAction.TRAIN
    assert last.planner_decision.updated_params == params
    assert "[loop guard]" in last.rationale
    assert "invalid params" in last.rationale
    assert field in last.rationale


def test_unknown_preset_guard_keeps_the_planner_decision():
    # Like the invalid-params and no-change guards, the unknown-preset guard
    # overrides the planner's decision, so it must keep that decision.
    state, _ = _run_design_change(_arch("resnet34"), {"name": "resnet50"})
    last = state.runs[-1].planner_decision
    assert last.source == "loop_guard"
    assert last.planner_decision is not None
    assert last.planner_decision.action == PlannerAction.DESIGN_MODEL
    assert last.planner_decision.updated_params == {"name": "resnet50"}
    assert last.planner_decision.rationale == "try another model"


class _DivergingAfterTrain:
    """Mock backend that trains once, then raises as a diverged run would."""

    name = "fake"

    def __init__(self, diverge_from: int = 1) -> None:
        self._diverge_from = diverge_from
        self.calls = 0

    def train(self, dataset, architecture, config):
        self.calls += 1
        if self.calls > self._diverge_from:
            raise TrainingDivergedError(
                f"Training diverged at epoch 1/{config.epochs}: loss is nan. "
                "No checkpoint was written."
            )
        return MockTrainBackend().train(dataset, architecture, config)


def test_loop_keeps_earlier_runs_when_training_diverges():
    decisions = [
        {"action": "train", "rationale": "Gap is wide -> push the learning rate up.",
         "updated_params": {"learning_rate": 1.0}},
    ]
    loop = ExperimentLoop(
        strategy=_scripted_strategy(decisions),
        train_backend=_DivergingAfterTrain(diverge_from=1),
        infer_backend=MockInferBackend(),
    )
    state = asyncio.run(loop.run(
        hypothesis="does a larger learning rate help?",
        train_ref=_ref(), val_ref=_ref(),
        architecture=_arch(), training_config=_cfg(),
        max_iterations=4, gap_threshold=0.06, patience=2,
    ))

    assert len(state.runs) == 1
    assert state.runs[0].train_result is not None
    guard = state.runs[0].planner_decision
    assert guard.action == PlannerAction.REPORT
    assert guard.source == "loop_guard"
    assert "training diverged" in guard.rationale
    assert guard.planner_decision is not None
    assert guard.planner_decision.updated_params == {"learning_rate": 1.0}


def test_loop_propagates_divergence_on_the_first_iteration():
    loop = ExperimentLoop(
        strategy=_scripted_strategy([]),
        train_backend=_DivergingAfterTrain(diverge_from=0),
        infer_backend=MockInferBackend(),
    )
    with pytest.raises(TrainingDivergedError):
        asyncio.run(loop.run(
            hypothesis="h", train_ref=_ref(), val_ref=_ref(),
            architecture=_arch(), training_config=_cfg(),
            max_iterations=3,
        ))


def test_shadow_planner_disabled_by_default_makes_no_extra_call_or_keys():
    class _CountingStrategy:
        name = "counting"

        def __init__(self) -> None:
            self.calls = 0

        async def decide(self, state):
            self.calls += 1
            return PlannerDecision(
                action=PlannerAction.TRAIN,
                rationale="should not run",
                updated_params={"dropout": 0.4},
            )

    strategy = _CountingStrategy()
    train = _CountingTrain()
    loop = ExperimentLoop(
        strategy=strategy,
        train_backend=train,
        infer_backend=_ScriptedInfer([0.90]),
    )
    state = asyncio.run(loop.run(
        hypothesis="h", train_ref=_ref(), val_ref=_ref(),
        architecture=_arch(), training_config=_cfg(),
        max_iterations=3, gap_threshold=0.06,
    ))

    assert strategy.calls == 0
    assert len(train.calls) == 1
    run = state.runs[0]
    assert run.planner_decision.action == PlannerAction.REPORT
    assert run.planner_decision.source == "loop_guard"
    assert run.planner_decision.planner_decision is None
    assert "gap closed" in run.planner_decision.rationale
    dumped = state.model_dump(mode="json")["runs"][0]
    for key in ("shadow_planner_decision", "shadow_guard_kind", "shadow_planner_error"):
        assert key not in dumped


def test_shadow_planner_gap_closed_records_unapplied_recommendation_and_isolates_state():
    class _MutatingShadowStrategy:
        name = "mutating-shadow"

        def __init__(self) -> None:
            self.calls = 0
            self.saw_guard_decision = None
            self.saw_shadow_kind = None

        async def decide(self, state):
            self.calls += 1
            self.saw_guard_decision = state.runs[-1].planner_decision
            self.saw_shadow_kind = state.runs[-1].shadow_guard_kind
            state.hypothesis = "mutated by shadow"
            state.runs[-1].training_config.dropout = 0.9
            return PlannerDecision(
                action=PlannerAction.TRAIN,
                rationale="Would increase dropout.",
                updated_params={"dropout": 0.4},
                source="loop_guard",
            )

    strategy = _MutatingShadowStrategy()
    train = _CountingTrain()
    loop = ExperimentLoop(
        strategy=strategy,
        train_backend=train,
        infer_backend=_ScriptedInfer([0.90]),
    )
    state = asyncio.run(loop.run(
        hypothesis="original", train_ref=_ref(), val_ref=_ref(),
        architecture=_arch(), training_config=_cfg(),
        max_iterations=3, gap_threshold=0.06, shadow_planner=True,
    ))

    assert strategy.calls == 1
    assert len(train.calls) == 1
    assert strategy.saw_guard_decision is None
    assert strategy.saw_shadow_kind is None
    assert state.hypothesis == "original"
    run = state.runs[0]
    assert run.training_config.dropout == 0.0
    assert run.planner_decision.action == PlannerAction.REPORT
    assert run.planner_decision.source == "loop_guard"
    assert run.planner_decision.planner_decision is None
    assert "gap closed" in run.planner_decision.rationale
    assert run.shadow_guard_kind == "gap_closed"
    assert run.shadow_planner_error is None
    assert run.shadow_planner_decision.action == PlannerAction.TRAIN
    assert run.shadow_planner_decision.updated_params == {"dropout": 0.4}
    assert run.shadow_planner_decision.rationale == "Would increase dropout."
    assert run.shadow_planner_decision.source == "planner"


def test_shadow_planner_failure_preserves_guard_stop_and_hides_raw_message():
    class _FailingShadowStrategy:
        name = "failing-shadow"

        def __init__(self) -> None:
            self.calls = 0

        async def decide(self, state):
            self.calls += 1
            raise RuntimeError("api_key=sk-secret-value raw provider failure")

    strategy = _FailingShadowStrategy()
    train = _CountingTrain()
    loop = ExperimentLoop(
        strategy=strategy,
        train_backend=train,
        infer_backend=_ScriptedInfer([0.90]),
    )
    state = asyncio.run(loop.run(
        hypothesis="h", train_ref=_ref(), val_ref=_ref(),
        architecture=_arch(), training_config=_cfg(),
        max_iterations=3, gap_threshold=0.06, shadow_planner=True,
    ))

    assert strategy.calls == 1
    assert len(train.calls) == 1
    run = state.runs[0]
    assert run.planner_decision.action == PlannerAction.REPORT
    assert run.planner_decision.source == "loop_guard"
    assert run.planner_decision.planner_decision is None
    assert run.shadow_guard_kind == "gap_closed"
    assert run.shadow_planner_decision is None
    assert run.shadow_planner_error == "RuntimeError"
    assert "sk-secret-value" not in json.dumps(state.model_dump(mode="json"))


def test_shadow_planner_deep_copy_failure_preserves_guard_stop(monkeypatch):
    class _CountingStrategy:
        name = "counting"

        def __init__(self) -> None:
            self.calls = 0

        async def decide(self, state):
            self.calls += 1
            return PlannerDecision(
                action=PlannerAction.TRAIN,
                rationale="should not be called",
                updated_params={"dropout": 0.4},
            )

    def _fail_copy(self, *args, **kwargs):
        raise RuntimeError("copy failed secret=sk-copy-fail")

    monkeypatch.setattr(ExperimentState, "model_copy", _fail_copy)
    strategy = _CountingStrategy()
    train = _CountingTrain()
    loop = ExperimentLoop(
        strategy=strategy,
        train_backend=train,
        infer_backend=_ScriptedInfer([0.90]),
    )
    state = asyncio.run(loop.run(
        hypothesis="h", train_ref=_ref(), val_ref=_ref(),
        architecture=_arch(), training_config=_cfg(),
        max_iterations=3, gap_threshold=0.06, shadow_planner=True,
    ))

    assert strategy.calls == 0
    assert len(train.calls) == 1
    run = state.runs[0]
    assert run.planner_decision.action == PlannerAction.REPORT
    assert run.planner_decision.source == "loop_guard"
    assert run.planner_decision.planner_decision is None
    assert "gap closed" in run.planner_decision.rationale
    assert run.shadow_guard_kind == "gap_closed"
    assert run.shadow_planner_decision is None
    assert run.shadow_planner_error == "RuntimeError"
    dumped = state.model_dump(mode="json")
    assert "shadow_planner_decision" not in dumped["runs"][0]
    assert "sk-copy-fail" not in json.dumps(dumped)


def test_shadow_planner_none_return_preserves_guard_stop():
    class _NoneShadowStrategy:
        name = "none-shadow"

        def __init__(self) -> None:
            self.calls = 0

        async def decide(self, state):
            self.calls += 1
            return None

    strategy = _NoneShadowStrategy()
    train = _CountingTrain()
    loop = ExperimentLoop(
        strategy=strategy,
        train_backend=train,
        infer_backend=_ScriptedInfer([0.90]),
    )
    state = asyncio.run(loop.run(
        hypothesis="h", train_ref=_ref(), val_ref=_ref(),
        architecture=_arch(), training_config=_cfg(),
        max_iterations=3, gap_threshold=0.06, shadow_planner=True,
    ))

    assert strategy.calls == 1
    assert len(train.calls) == 1
    run = state.runs[0]
    assert run.planner_decision.action == PlannerAction.REPORT
    assert run.planner_decision.source == "loop_guard"
    assert run.planner_decision.planner_decision is None
    assert "gap closed" in run.planner_decision.rationale
    assert run.shadow_guard_kind == "gap_closed"
    assert run.shadow_planner_decision is None
    assert run.shadow_planner_error == "AttributeError"
    dumped = state.model_dump(mode="json")
    assert "shadow_planner_decision" not in dumped["runs"][0]


@pytest.mark.parametrize(
    ("train_accs", "val_accs", "max_iterations", "patience", "expected_kind", "expected_text", "off_calls"),
    [
        # Patience exhausted before budget (it0: no_improve=0, it1: 1, it2: 2 -> stop).
        ([0.90, 0.90, 0.90], [0.75, 0.75, 0.75], 4, 2, "patience", "not improved", 2),
        # Budget reached while patience still remains (it0: 0, it1: 1 -> budget stop).
        ([0.90, 0.90], [0.75, 0.75], 2, 3, "iteration_budget", "iteration budget", 1),
        # Gap closed wins over iteration budget on final iteration.
        ([0.8333], [0.8333], 1, 2, "gap_closed", "gap closed", 0),
        # Patience wins over iteration budget on final iteration.
        ([0.90, 0.90, 0.90], [0.75, 0.75, 0.75], 3, 2, "patience", "not improved", 2),
        # Collapse blocks convergence; patience subsequently stops the run.
        ([0.375, 0.375, 0.375], [0.3333, 0.3333, 0.3333], 4, 2, "patience", "not improved", 2),
        # Regression blocks convergence; patience subsequently stops the run.
        ([0.95, 0.55, 0.55], [0.75, 0.50, 0.50], 4, 2, "patience", "not improved", 2),
    ],
)
def test_shadow_planner_guard_kinds_and_precedence(
    train_accs, val_accs, max_iterations, patience, expected_kind, expected_text, off_calls,
):
    class _CountingStrategy:
        name = "counting"

        def __init__(self) -> None:
            self.calls = 0

        async def decide(self, state):
            self.calls += 1
            return PlannerDecision(
                action=PlannerAction.TRAIN,
                rationale=f"step {self.calls}",
                updated_params={"dropout": min(0.1 * self.calls, 0.8)},
            )

    off_strategy = _CountingStrategy()
    off_train = _ScriptedTrain(train_accs)
    off_state = asyncio.run(
        ExperimentLoop(
            strategy=off_strategy,
            train_backend=off_train,
            infer_backend=_ScriptedInfer(val_accs),
        ).run(
            hypothesis="h", train_ref=_ref3(), val_ref=_ref3(),
            architecture=_arch(), training_config=_cfg(),
            max_iterations=max_iterations, gap_threshold=0.06, patience=patience,
            shadow_planner=False,
        )
    )

    on_strategy = _CountingStrategy()
    on_train = _ScriptedTrain(train_accs)
    on_state = asyncio.run(
        ExperimentLoop(
            strategy=on_strategy,
            train_backend=on_train,
            infer_backend=_ScriptedInfer(val_accs),
        ).run(
            hypothesis="h", train_ref=_ref3(), val_ref=_ref3(),
            architecture=_arch(), training_config=_cfg(),
            max_iterations=max_iterations, gap_threshold=0.06, patience=patience,
            shadow_planner=True,
        )
    )

    assert off_strategy.calls == off_calls
    assert on_strategy.calls == off_calls + 1
    assert on_train.n == off_train.n
    assert len(on_state.runs) == len(off_state.runs)
    last = on_state.runs[-1]
    assert last.planner_decision == off_state.runs[-1].planner_decision
    assert last.planner_decision.action == PlannerAction.REPORT
    assert last.planner_decision.source == "loop_guard"
    assert last.planner_decision.planner_decision is None
    assert expected_text in last.planner_decision.rationale
    assert last.shadow_guard_kind == expected_kind
    assert last.shadow_planner_decision.action == PlannerAction.TRAIN
    assert last.shadow_planner_decision.source == "planner"
    assert last.shadow_planner_error is None


@pytest.mark.parametrize(
    ("declare_source", "source_value", "expect_shadow"),
    [
        (False, None, True),
        (True, None, True),
        (True, "random_search", False),
        (True, "tree_search", False),
        (True, "heuristic", False),
    ],
)
def test_shadow_planner_strategy_eligibility_by_decision_source(
    declare_source, source_value, expect_shadow,
):
    class _Strategy:
        name = "test-strategy"

        def __init__(self) -> None:
            self.calls = 0

        async def decide(self, state):
            self.calls += 1
            return PlannerDecision(
                action=PlannerAction.TRAIN,
                rationale="shadow candidate",
                updated_params={"dropout": 0.3},
            )

    strategy = _Strategy()
    if declare_source:
        strategy.decision_source = source_value

    state = asyncio.run(
        ExperimentLoop(
            strategy=strategy,
            train_backend=_ScriptedTrain([0.8333]),
            infer_backend=_ScriptedInfer([0.8333]),
        ).run(
            hypothesis="h", train_ref=_ref3(), val_ref=_ref3(),
            architecture=_arch(), training_config=_cfg(),
            max_iterations=3, gap_threshold=0.06, shadow_planner=True,
        )
    )

    run = state.runs[0]
    assert run.planner_decision.action == PlannerAction.REPORT
    assert run.planner_decision.source == "loop_guard"
    dumped = state.model_dump(mode="json")["runs"][0]
    if expect_shadow:
        assert strategy.calls == 1
        assert run.shadow_guard_kind == "gap_closed"
        assert run.shadow_planner_decision.source == "planner"
    else:
        assert strategy.calls == 0
        for key in ("shadow_planner_decision", "shadow_guard_kind", "shadow_planner_error"):
            assert key not in dumped


@pytest.mark.parametrize("mode", ["context_enabled", "diagnostics_off", "context_unavailable"])
def test_shadow_planner_dispatch_and_context_isolation(mode):
    events: list[tuple[str, dict | None]] = []

    class _BaseStrategy:
        name = f"dispatch-{mode}"
        include_diagnostics = mode != "diagnostics_off"

        async def decide(self, state):
            events.append(("decide", None))
            state.runs[-1].train_result.metrics["train_accuracy"] = -1.0
            return PlannerDecision(
                action=PlannerAction.TRAIN,
                rationale="from decide",
                updated_params={"dropout": 0.2},
            )

    class _ContextStrategy(_BaseStrategy):
        async def decide_with_context(self, state, loop_context):
            snapshot = dict(loop_context)
            events.append(("decide_with_context", snapshot))
            loop_context["gap_threshold"] = 999.0
            state.runs[-1].train_result.metrics["train_accuracy"] = -1.0
            return PlannerDecision(
                action=PlannerAction.TRAIN,
                rationale="from decide_with_context",
                updated_params={"dropout": 0.2},
            )

    strategy = _BaseStrategy() if mode == "context_unavailable" else _ContextStrategy()
    state = asyncio.run(
        ExperimentLoop(
            strategy=strategy,
            train_backend=_ScriptedTrain([0.8333]),
            infer_backend=_ScriptedInfer([0.8333]),
        ).run(
            hypothesis="h", train_ref=_ref3(), val_ref=_ref3(),
            architecture=_arch(), training_config=_cfg(),
            max_iterations=3, gap_threshold=0.06, patience=2,
            min_val_delta=0.005, max_val_regression=0.10,
            shadow_planner=True,
        )
    )

    assert len(events) == 1
    assert state.runs[0].train_result.metrics["train_accuracy"] == pytest.approx(0.8333)
    if mode == "context_enabled":
        kind, ctx = events[0]
        assert kind == "decide_with_context"
        assert ctx == {
            "gap_threshold": 0.06,
            "val_floor": pytest.approx(1 / 3 + 0.05),
            "patience": 2,
            "no_improve": 0,
            "min_val_delta": 0.005,
            "max_val_regression": 0.10,
        }
    else:
        assert events[0][0] == "decide"


class UnexpectedModelBehavior(Exception):
    pass


@pytest.mark.parametrize(
    ("exc_cls", "expected"),
    [
        pytest.param(
            UnexpectedModelBehavior,
            "UnexpectedModelBehavior",
            id="custom-class",
        ),
        pytest.param(type("A" * 64, (Exception,), {}), "A" * 64, id="len-64"),
        pytest.param(type("A" * 65, (Exception,), {}), "PlannerError", id="len-65"),
        pytest.param(
            type("a b", (Exception,), {}),
            "PlannerError",
            id="invalid-identifier",
        ),
    ],
)
def test_shadow_planner_records_bounded_error_class_name(exc_cls, expected):
    class _FailingStrategy:
        name = "failing-class-name"

        def __init__(self) -> None:
            self.calls = 0

        async def decide(self, state):
            self.calls += 1
            raise exc_cls("shadow_message_827_private")

    strategy = _FailingStrategy()
    train = _ScriptedTrain([0.8333])
    state = asyncio.run(
        ExperimentLoop(
            strategy=strategy,
            train_backend=train,
            infer_backend=_ScriptedInfer([0.8333]),
        ).run(
            hypothesis="h", train_ref=_ref3(), val_ref=_ref3(),
            architecture=_arch(), training_config=_cfg(),
            max_iterations=3, gap_threshold=0.06, shadow_planner=True,
        )
    )

    assert strategy.calls == 1
    assert train.n == 1
    run = state.runs[0]
    assert run.planner_decision.action == PlannerAction.REPORT
    assert run.planner_decision.source == "loop_guard"
    assert run.planner_decision.planner_decision is None
    assert "gap closed" in run.planner_decision.rationale
    assert run.shadow_guard_kind == "gap_closed"
    assert run.shadow_planner_decision is None
    assert run.shadow_planner_error == expected
    payload = state.model_dump(mode="json")
    assert payload["runs"][0]["shadow_planner_error"] == expected
    assert "shadow_planner_decision" not in payload["runs"][0]
    assert "shadow_message_827_private" not in json.dumps(payload)


def test_shadow_planner_preserves_normal_exception_and_cancellation():
    class _NormalBoom:
        name = "normal-boom"

        async def decide(self, state):
            raise RuntimeError("normal failure")

    with pytest.raises(RuntimeError, match="normal failure"):
        asyncio.run(
            ExperimentLoop(
                strategy=_NormalBoom(),
                train_backend=_ScriptedTrain([0.90]),
                infer_backend=_ScriptedInfer([0.75]),
            ).run(
                hypothesis="h", train_ref=_ref3(), val_ref=_ref3(),
                architecture=_arch(), training_config=_cfg(),
                max_iterations=3, gap_threshold=0.06, shadow_planner=True,
            )
        )

    class _CancelShadow:
        name = "cancel-shadow"

        async def decide(self, state):
            raise asyncio.CancelledError("cancelled")

    with pytest.raises(asyncio.CancelledError):
        asyncio.run(
            ExperimentLoop(
                strategy=_CancelShadow(),
                train_backend=_ScriptedTrain([0.8333]),
                infer_backend=_ScriptedInfer([0.8333]),
            ).run(
                hypothesis="h", train_ref=_ref3(), val_ref=_ref3(),
                architecture=_arch(), training_config=_cfg(),
                max_iterations=3, gap_threshold=0.06, shadow_planner=True,
            )
        )


@pytest.mark.parametrize(
    ("action", "params", "expected_source"),
    [
        (PlannerAction.TRAIN, {"dropout": 1.0}, "loop_guard"),
        (PlannerAction.STOP, {}, "planner"),
        (PlannerAction.REPORT, {}, "planner"),
    ],
)
def test_shadow_planner_skips_post_planner_guard_and_normal_stop(
    action, params, expected_source,
):
    class _OneShotStrategy:
        name = "one-shot"

        def __init__(self) -> None:
            self.calls = 0

        async def decide(self, state):
            self.calls += 1
            return PlannerDecision(
                action=action,
                rationale="one-shot decision",
                updated_params=params,
            )

    strategy = _OneShotStrategy()
    state = asyncio.run(
        ExperimentLoop(
            strategy=strategy,
            train_backend=_ScriptedTrain([0.90]),
            infer_backend=_ScriptedInfer([0.75]),
        ).run(
            hypothesis="h", train_ref=_ref3(), val_ref=_ref3(),
            architecture=_arch(), training_config=_cfg(),
            max_iterations=3, gap_threshold=0.06, patience=3, shadow_planner=True,
        )
    )

    assert strategy.calls == 1
    assert len(state.runs) == 1
    decision = state.runs[0].planner_decision
    assert decision.source == expected_source
    if expected_source == "loop_guard":
        assert decision.action == PlannerAction.REPORT
        assert decision.planner_decision is not None
        assert decision.planner_decision.action == action
        assert decision.planner_decision.updated_params == params
    else:
        assert decision.action == action
        assert decision.planner_decision is None
    dumped = state.model_dump(mode="json")["runs"][0]
    for key in ("shadow_planner_decision", "shadow_guard_kind", "shadow_planner_error"):
        assert key not in dumped


def test_loop_patience_counts_only_consecutive_stalls():
    # Stall, gain, stall, gain: the gain at iteration 2 resets the counter,
    # so patience=2 is never reached and the run ends at the budget.
    state = _run_scripted(
        train_accs=[0.99] * 5,
        val_accs=[0.80, 0.79, 0.85, 0.84, 0.90],
        decisions=_DECISIONS,
        val_ref=_ref3(n=1000), patience=2, max_iterations=5,
    )
    assert len(state.runs) == 5
    assert "not improved" not in state.runs[-1].planner_decision.rationale


class _FailsOnSecondDecision:
    """Proposes one change, then raises ``error`` once two runs have trained."""

    name = "fails-on-second"

    def __init__(self, error: Exception) -> None:
        self.error = error

    async def decide(self, state):
        if len(state.runs) == 2:
            raise self.error
        return PlannerDecision(
            action=PlannerAction.TRAIN, rationale="add dropout", updated_params={"dropout": 0.3}
        )


def _run_with_planner_error(error: Exception) -> ExperimentState:
    loop = ExperimentLoop(
        strategy=_FailsOnSecondDecision(error),
        train_backend=MockTrainBackend(),
        infer_backend=MockInferBackend(),
    )
    return asyncio.run(loop.run(
        hypothesis="h", train_ref=_ref(), val_ref=_ref(),
        architecture=_arch(), training_config=_cfg(),
        max_iterations=4, patience=4,
    ))


@pytest.mark.parametrize(
    ("error", "class_name"),
    [
        (
            ModelHTTPError(status_code=429, model_name="fake", body="secret-request-detail"),
            "ModelHTTPError",
        ),
        (
            ModelAPIError(model_name="fake", message="Connection error. secret-request-detail"),
            "ModelAPIError",
        ),
    ],
    ids=["http-429", "connection"],
)
def test_planner_api_error_keeps_completed_runs(capsys, error, class_name):
    with pytest.raises(PlannerCallError) as exc_info:
        _run_with_planner_error(error)

    assert exc_info.value.__cause__ is error
    state = exc_info.value.state
    assert [run.iteration for run in state.runs] == [0, 1]
    assert state.runs[0].planner_decision.source == "planner"
    guard = state.runs[1].planner_decision
    assert guard.action == PlannerAction.REPORT
    assert guard.source == "loop_guard"
    assert guard.rationale == f"[loop guard] planner call failed ({class_name})"
    # The class name is recorded; the error's own text is not.
    assert "secret-request-detail" not in state.model_dump_json()
    assert "secret-request-detail" not in str(exc_info.value)
    assert "secret-request-detail" not in capsys.readouterr().out


def test_unexpected_model_behavior_still_propagates_unchanged():
    error = pydantic_ai_exceptions.UnexpectedModelBehavior("invalid planner output")
    with pytest.raises(pydantic_ai_exceptions.UnexpectedModelBehavior) as exc_info:
        _run_with_planner_error(error)
    assert exc_info.value is error


class _FailingStage:
    """Mock train and infer backend in one; ``stage`` fails on run ``fail_on`` (1-based)."""

    name = "fake"

    def __init__(self, stage: str, error: BaseException | None, fail_on: int) -> None:
        self.stage = stage
        self.error = error
        self.fail_on = fail_on
        self.run = 0

    def _fails(self, stage: str) -> bool:
        return self.stage == stage and self.run == self.fail_on

    def train(self, dataset, architecture, config):
        self.run += 1
        if self._fails("training"):
            raise self.error
        result = MockTrainBackend().train(dataset, architecture, config)
        if self._fails("checksum check"):
            # A real file that does not hash to the recorded digest.
            return result.model_copy(
                update={"weights_path": __file__, "weights_sha256": "0" * 64}
            )
        return result

    def infer(self, weights_path, dataset):
        if self._fails("inference"):
            raise self.error
        return MockInferBackend().infer(weights_path, dataset)


def _run_with_failing_stage(
    stage: str, error: BaseException | None, *, fail_on: int
) -> ExperimentState:
    decisions = [
        {"action": "train", "rationale": "add dropout", "updated_params": {"dropout": 0.3}},
        {"action": "train", "rationale": "larger batch", "updated_params": {"batch_size": 64}},
    ]
    backend = _FailingStage(stage, error, fail_on)
    loop = ExperimentLoop(
        strategy=_scripted_strategy(decisions), train_backend=backend, infer_backend=backend
    )
    return asyncio.run(loop.run(
        hypothesis="h", train_ref=_ref(), val_ref=_ref(),
        architecture=_arch(), training_config=_cfg(),
        max_iterations=4, patience=4,
    ))


@pytest.mark.parametrize(
    ("stage", "error", "error_type"),
    [
        ("training", RuntimeError("MPS backend out of memory"), RuntimeError),
        ("checksum check", None, ChecksumMismatchError),
        ("inference", RuntimeError("MPS backend out of memory"), RuntimeError),
        ("inference", OSError("cannot read the checkpoint"), OSError),
    ],
    ids=["train-oom", "checksum", "infer-oom", "infer-os-error"],
)
def test_failed_stage_on_a_later_run_keeps_completed_runs(capsys, stage, error, error_type):
    with pytest.raises(RunFailedError) as exc_info:
        _run_with_failing_stage(stage, error, fail_on=3)

    failure = exc_info.value
    assert isinstance(failure, ExperimentLoopError)
    assert type(failure.__cause__) is error_type
    if error is not None:
        assert failure.__cause__ is error
    assert str(failure) == f"{stage} failed ({error_type.__name__})"

    first, last = failure.state.runs
    assert (first.iteration, last.iteration) == (0, 1)
    assert first.planner_decision.source == "planner"
    guard = last.planner_decision
    assert guard.action == PlannerAction.REPORT
    assert guard.source == "loop_guard"
    assert guard.rationale == f"[loop guard] {stage} failed ({error_type.__name__})"
    # The decision that led to the failed run is still there.
    assert guard.planner_decision.source == "planner"
    assert guard.planner_decision.updated_params == {"batch_size": 64}
    # The class name is recorded; the error's own text is not.
    message = str(failure.__cause__)
    assert message not in failure.state.model_dump_json()
    assert message not in capsys.readouterr().out


def test_failed_stage_on_the_second_run_keeps_the_first():
    with pytest.raises(RunFailedError) as exc_info:
        _run_with_failing_stage("training", RuntimeError("MPS backend out of memory"), fail_on=2)

    (run,) = exc_info.value.state.runs
    assert run.planner_decision.source == "loop_guard"
    assert run.planner_decision.planner_decision.updated_params == {"dropout": 0.3}


@pytest.mark.parametrize("stage", ["training", "inference"])
def test_failed_stage_on_the_first_run_propagates_unchanged(stage):
    error = RuntimeError("MPS backend out of memory")
    with pytest.raises(RuntimeError) as exc_info:
        _run_with_failing_stage(stage, error, fail_on=1)
    assert exc_info.value is error


def test_checksum_mismatch_on_the_first_run_propagates_unchanged():
    with pytest.raises(ChecksumMismatchError):
        _run_with_failing_stage("checksum check", None, fail_on=1)


@pytest.mark.parametrize("stage", ["training", "inference"])
def test_keyboard_interrupt_on_a_later_run_passes_straight_through(stage):
    error = KeyboardInterrupt()
    with pytest.raises(KeyboardInterrupt) as exc_info:
        _run_with_failing_stage(stage, error, fail_on=3)
    assert exc_info.value is error


def test_loop_retries_misspelled_updated_params_and_trains_again():
    # The planner first misspells ``updated_params`` as ``updated_param``. The schema
    # must refuse it so the planner is asked again; the corrected reply then gives a
    # second training run with the new learning rate (#1009).
    calls = []

    def respond(messages, info):
        calls.append(1)
        key = "updated_param" if len(calls) == 1 else "updated_params"
        return ModelResponse(parts=[ToolCallPart(info.output_tools[0].name, {
            "action": "train",
            "rationale": "lower the learning rate",
            key: {"learning_rate": 1e-4},
        })])

    train = _CountingTrain()
    loop = ExperimentLoop(
        strategy=ReActPlannerStrategy(ExperimentPlanner(model=FunctionModel(respond))),
        train_backend=train,
        infer_backend=MockInferBackend(),
    )
    state = asyncio.run(loop.run(
        hypothesis="h", train_ref=_ref(), val_ref=_ref(),
        architecture=_arch(), training_config=_cfg(learning_rate=1e-3),
        max_iterations=4, gap_threshold=0.06, patience=3,
    ))
    assert len(calls) >= 2  # the misspelled reply was asked for again
    assert len(train.calls) == 2
    assert len(state.runs) == 2
    assert state.runs[1].training_config.learning_rate == 1e-4
    assert state.runs[0].planner_decision.updated_params == {"learning_rate": 1e-4}


# --------------------------------------------------------------------------- #
# Going back to a setup an earlier iteration already trained. The #72 and #120
# guards compare only with the previous run, so A -> B -> A trained A twice.
# --------------------------------------------------------------------------- #


def _run_moves(moves: list[dict], architecture=None, **kw):
    train = _CountingTrain()
    loop = ExperimentLoop(
        strategy=_scripted_strategy(
            [{"action": "train", "rationale": "next move", "updated_params": m} for m in moves]
        ),
        train_backend=train,
        infer_backend=MockInferBackend(),
    )
    state = asyncio.run(loop.run(
        hypothesis="h", train_ref=_ref(), val_ref=_ref(),
        architecture=architecture or _arch(), training_config=_cfg(dropout=0.0),
        max_iterations=len(moves) + 1, gap_threshold=-1.0, patience=len(moves) + 1, **kw,
    ))
    return state, train


def test_loop_reuses_the_result_when_a_change_is_undone():
    state, train = _run_moves([{"dropout": 0.3}, {"dropout": 0.0}, {"augment": True}])
    first, _, undone, last = state.runs
    assert len(train.calls) == 3
    assert [r.reused_from_iteration for r in state.runs] == [None, None, 0, None]
    assert undone.training_config == first.training_config
    assert undone.train_result == first.train_result
    assert undone.infer_result == first.infer_result
    assert undone.analysis_result is first.analysis_result
    # The planner still gets its next turn, starting from the earlier setup.
    assert last.training_config.dropout == 0.0 and last.training_config.augment is True


def test_repeated_reuse_points_at_the_iteration_that_trained():
    state, train = _run_moves([{"dropout": 0.3}, {"dropout": 0.0}, {"dropout": 0.3}, {"dropout": 0.0}])
    assert len(train.calls) == 2
    assert [r.reused_from_iteration for r in state.runs] == [None, None, 0, 1, 0]


def test_loop_compares_the_built_model_when_it_reuses_a_result():
    # Same training config as iteration 0, but another preset: a new run.
    state, train = _run_moves([{"dropout": 0.3}, {"dropout": 0.0, "name": "resnet34"}])
    assert len(train.calls) == 3
    assert state.runs[2].reused_from_iteration is None
    # A new label on explicit depths/widths builds the model of iteration 0.
    state, train = _run_moves(
        [{"dropout": 0.3}, {"dropout": 0.0, "name": "renamed"}], _searched(ArchFamily.RESNET)
    )
    assert len(train.calls) == 2
    assert state.runs[2].reused_from_iteration == 0


def test_only_a_reused_run_records_where_its_result_came_from():
    state, _ = _run_moves([{"dropout": 0.3}, {"dropout": 0.0}])
    saved = [r.model_dump(mode="json") for r in state.runs]
    assert ["reused_from_iteration" in r for r in saved] == [False, False, True]
    assert ExperimentState.model_validate(state.model_dump()).runs[2].reused_from_iteration == 0
