"""Regression tests for checkpoint selection in scripts/run_paper_experiment.py (#1199)."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from dlens.agents._experiment_loop import best_run_by_val_accuracy
from dlens.schemas._downstream import AnalysisResult, DatasetRef, InferResult, TrainResult
from dlens.schemas._experiment import ExperimentRun, ExperimentState
from dlens.schemas._model_design import ArchFamily, ArchitectureSpec, TrainingConfig
from scripts import run_paper_experiment as paper


def _make_dataset_dirs(root: Path) -> None:
    for name in ("train_small", "val", "test"):
        (root / name).mkdir(parents=True, exist_ok=True)


def _make_arch(name: str = "cnn_stub") -> ArchitectureSpec:
    return ArchitectureSpec(
        name=name,
        family=ArchFamily.CNN,
        input_shape=(150, 150),
        channels=1,
        num_classes=3,
        depths=[1, 1],
        widths=[8, 16],
        rationale="stub",
    )


def _make_run(
    iteration: int,
    arch: ArchitectureSpec,
    *,
    infer_acc: float | None = None,
    analysis_acc: float | None = None,
    include_infer: bool = True,
    include_analysis: bool = True,
    macro_auc: float | None = 0.85,
) -> ExperimentRun:
    train = TrainResult(
        run_id=f"tr-{iteration}",
        weights_path=f"weights_iter_{iteration}.pt",
        backend="mock",
        num_classes=3,
        metrics={"train_accuracy": 0.90},
    )
    infer = (
        InferResult(
            run_id=f"ir-{iteration}",
            num_samples=10,
            num_classes=3,
            predictions=[0] * 10,
            accuracy=infer_acc,
            backend="mock",
        )
        if include_infer
        else None
    )
    analysis = (
        AnalysisResult(
            accuracy=analysis_acc,
            macro_auc=macro_auc,
            confusion_matrix=[[10, 0, 0], [0, 0, 0], [0, 0, 0]],
            per_class={},
            summary=f"iter {iteration}",
        )
        if include_analysis
        else None
    )
    return ExperimentRun(
        iteration=iteration,
        architecture=arch,
        training_config=TrainingConfig(loss="cross_entropy", epochs=1, batch_size=8),
        train_result=train,
        infer_result=infer,
        analysis_result=analysis,
        planner_decision=None,
    )


def _run_paper_main(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    state: ExperimentState,
) -> tuple[dict, dict[str, dict]]:
    """Run paper.main() completely offline with a fixed ExperimentState per arm."""
    _make_dataset_dirs(tmp_path)
    out_json = tmp_path / "paper_run.json"
    winner = _make_arch()
    dataset = DatasetRef(
        root=str(tmp_path / "train_small"),
        class_names=["no_sub", "cdm", "axion"],
        image_shape=(150, 150),
        num_samples=6,
    )
    captured_arms: dict[str, dict] = {}

    class _StubSearch:
        def __init__(self, **kwargs):
            pass

        async def search(self, **kwargs):
            return SimpleNamespace(
                winner=winner,
                model_dump=lambda mode="json": {"winner": winner.name},
            )

    class _StubLoop:
        def __init__(self, **kwargs):
            pass

        async def run(self, **kwargs):
            return state

    def _stub_final_test(test_root: str, classes: list[str], arms: dict[str, dict]) -> dict:
        captured_arms.update(arms)
        return {
            arm: {
                "test_accuracy": 0.80,
                "test_macro_auc": 0.85,
                "per_class": {},
                "confusion": [],
            }
            for arm in arms
        }

    monkeypatch.setenv("DLENS_LLM", "gpt-5.2")
    monkeypatch.setitem(paper._ARMS_COMPLETE, "done", False)
    monkeypatch.setattr(paper, "_ref", lambda *args: dataset)
    monkeypatch.setattr(
        paper, "build_llm", lambda model_id=None: SimpleNamespace(model_name="gpt-5.2")
    )
    monkeypatch.setattr(paper, "_llm_model_id", lambda: "gpt-5.2")
    monkeypatch.setattr(paper, "ArchitectureGenerator", lambda **kwargs: None)
    monkeypatch.setattr(paper, "ArchitectureJudge", lambda **kwargs: None)
    monkeypatch.setattr(paper, "ExperimentPlanner", lambda **kwargs: None)
    monkeypatch.setattr(paper, "ReActPlannerStrategy", lambda planner: planner)
    monkeypatch.setattr(paper, "TorchTrainBackend", lambda **kwargs: None)
    monkeypatch.setattr(paper, "TorchInferBackend", lambda **kwargs: None)
    monkeypatch.setattr(paper, "ArchitectureSearch", _StubSearch)
    monkeypatch.setattr(paper, "ExperimentLoop", _StubLoop)
    monkeypatch.setattr(paper, "final_test_evaluation", _stub_final_test)
    monkeypatch.setattr(
        "sys.argv",
        [
            "run_paper_experiment.py",
            "--data-root",
            str(tmp_path),
            "--test-root",
            str(tmp_path / "test"),
            "--out-json",
            str(out_json),
        ],
    )

    rc = asyncio.run(paper.main())
    assert rc == 0
    payload = json.loads(out_json.read_text(encoding="utf-8"))
    return payload, captured_arms


def test_uses_shared_best_run_helper():
    assert not hasattr(paper, "_best_val_run")
    assert paper.best_run_by_val_accuracy is best_run_by_val_accuracy


@pytest.mark.parametrize(
    "case_name, runs, expected_iter, expected_val_acc",
    [
        (
            "skips_missing_infer_result",
            lambda arch: [
                _make_run(0, arch, infer_acc=0.80, analysis_acc=0.80),
                _make_run(1, arch, include_infer=False, analysis_acc=0.95),
            ],
            0,
            0.80,
        ),
        (
            "skips_missing_analysis_result",
            lambda arch: [
                _make_run(0, arch, infer_acc=0.80, analysis_acc=0.80),
                _make_run(1, arch, infer_acc=0.95, include_analysis=False),
            ],
            0,
            0.80,
        ),
        (
            "ranks_by_analysis_accuracy_on_conflict",
            lambda arch: [
                _make_run(0, arch, infer_acc=0.95, analysis_acc=0.91),
                _make_run(1, arch, infer_acc=0.90, analysis_acc=0.96),
                _make_run(2, arch, include_infer=False, analysis_acc=0.99),
            ],
            1,
            0.96,
        ),
        (
            "handles_none_infer_accuracy",
            lambda arch: [
                _make_run(0, arch, infer_acc=None, analysis_acc=0.75),
                _make_run(1, arch, infer_acc=None, analysis_acc=0.88),
            ],
            1,
            0.88,
        ),
        (
            "skips_nonfinite_analysis_accuracy",
            lambda arch: [
                _make_run(0, arch, infer_acc=0.99, analysis_acc=float("nan")),
                _make_run(1, arch, infer_acc=0.80, analysis_acc=0.80),
            ],
            1,
            0.80,
        ),
        (
            "preserves_normal_valid_selection",
            lambda arch: [
                _make_run(0, arch, infer_acc=0.72, analysis_acc=0.72),
                _make_run(1, arch, infer_acc=0.87, analysis_acc=0.87),
                _make_run(2, arch, infer_acc=0.85, analysis_acc=0.85),
            ],
            1,
            0.87,
        ),
    ],
)
def test_main_selects_checkpoint_via_shared_helper(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    case_name: str,
    runs,
    expected_iter: int,
    expected_val_acc: float,
):
    arch = _make_arch()
    state = ExperimentState(hypothesis=f"case: {case_name}", runs=runs(arch))
    expected_run = best_run_by_val_accuracy(state)
    assert expected_run is not None
    assert expected_run.iteration == expected_iter

    payload, captured_arms = _run_paper_main(tmp_path, monkeypatch, state)
    for arm in ("search_winner", "resnet34_ref"):
        selected = payload["arms"][arm]["final"]
        assert selected["selected_iteration"] == expected_iter
        assert selected["val_accuracy"] == pytest.approx(expected_val_acc)
        assert selected["weights_path"] == f"weights_iter_{expected_iter}.pt"
        assert captured_arms[arm]["weights_path"] == f"weights_iter_{expected_iter}.pt"


@pytest.mark.parametrize(
    "runs_factory",
    [
        lambda arch: [],
        lambda arch: [
            _make_run(0, arch, include_infer=False, analysis_acc=0.90),
            _make_run(1, arch, infer_acc=0.85, include_analysis=False),
        ],
    ],
    ids=["empty_runs", "all_runs_incomplete"],
)
def test_main_raises_and_keeps_test_set_locked_when_no_run_eligible(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    runs_factory,
):
    _make_dataset_dirs(tmp_path)
    out_json = tmp_path / "paper_run.json"
    winner = _make_arch()
    state = ExperimentState(hypothesis="no eligible runs", runs=runs_factory(winner))
    dataset = DatasetRef(
        root=str(tmp_path / "train_small"),
        class_names=["no_sub", "cdm", "axion"],
        image_shape=(150, 150),
        num_samples=6,
    )
    test_called = {"called": False}

    class _StubSearch:
        def __init__(self, **kwargs):
            pass

        async def search(self, **kwargs):
            return SimpleNamespace(
                winner=winner,
                model_dump=lambda mode="json": {"winner": winner.name},
            )

    class _StubLoop:
        def __init__(self, **kwargs):
            pass

        async def run(self, **kwargs):
            return state

    def _forbidden_test(*args, **kwargs):
        test_called["called"] = True
        raise AssertionError("final_test_evaluation must not be called")

    monkeypatch.setenv("DLENS_LLM", "gpt-5.2")
    monkeypatch.setitem(paper._ARMS_COMPLETE, "done", False)
    monkeypatch.setattr(paper, "_ref", lambda *args: dataset)
    monkeypatch.setattr(
        paper, "build_llm", lambda model_id=None: SimpleNamespace(model_name="gpt-5.2")
    )
    monkeypatch.setattr(paper, "_llm_model_id", lambda: "gpt-5.2")
    monkeypatch.setattr(paper, "ArchitectureGenerator", lambda **kwargs: None)
    monkeypatch.setattr(paper, "ArchitectureJudge", lambda **kwargs: None)
    monkeypatch.setattr(paper, "ExperimentPlanner", lambda **kwargs: None)
    monkeypatch.setattr(paper, "ReActPlannerStrategy", lambda planner: planner)
    monkeypatch.setattr(paper, "TorchTrainBackend", lambda **kwargs: None)
    monkeypatch.setattr(paper, "TorchInferBackend", lambda **kwargs: None)
    monkeypatch.setattr(paper, "ArchitectureSearch", _StubSearch)
    monkeypatch.setattr(paper, "ExperimentLoop", _StubLoop)
    monkeypatch.setattr(paper, "final_test_evaluation", _forbidden_test)
    monkeypatch.setattr(
        "sys.argv",
        [
            "run_paper_experiment.py",
            "--data-root",
            str(tmp_path),
            "--test-root",
            str(tmp_path / "test"),
            "--out-json",
            str(out_json),
        ],
    )

    with pytest.raises(RuntimeError, match="usable validation accuracy"):
        asyncio.run(paper.main())

    assert not test_called["called"]
    assert not paper._ARMS_COMPLETE["done"]
