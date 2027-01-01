"""Offline regression tests for partial saves in scripts/run_paper_experiment.py (#1218)."""

from __future__ import annotations

import asyncio
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pytest
from pydantic_ai import ModelResponse, ToolCallPart
from pydantic_ai.exceptions import ModelHTTPError, UnexpectedModelBehavior
from pydantic_ai.models.function import FunctionModel

from dlens.tools._inference import MockInferBackend
from dlens.tools._training import MockTrainBackend

SCRIPT = Path(__file__).resolve().parents[1] / "scripts/run_paper_experiment.py"
SPEC = importlib.util.spec_from_file_location("run_paper_experiment_partial", SCRIPT)
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


def _make_dataset_dir(folder: Path) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    for cls in ("no_sub", "cdm", "axion"):
        np.save(folder / f"{cls}_0.npy", np.zeros((4, 4), dtype=np.float32))
    return folder


def _run_case(monkeypatch, tmp_path: Path, out: Path, fail_phase: str) -> int:
    data_root = tmp_path / "data"
    _make_dataset_dir(data_root / "train_small")
    _make_dataset_dir(data_root / "val")
    test_root = _make_dataset_dir(tmp_path / "test")
    out.write_bytes(b"earlier completed result")

    cand_a = {
        "name": "cnn_a",
        "family": "cnn",
        "input_shape": [4, 4],
        "depths": [1, 1],
        "widths": [8, 16],
        "rationale": "x",
    }
    cand_b = {
        "name": "cnn_b",
        "family": "cnn",
        "input_shape": [4, 4],
        "depths": [2, 2],
        "widths": [8, 16],
        "rationale": "x",
    }
    calls = {"gen": 0, "plan": 0}
    real_ref = MODULE._ref

    def guarded_ref(root, classes):
        if Path(root).resolve() == test_root.resolve():
            raise AssertionError("test_root must never be read on a partial run")
        return real_ref(root, classes)

    def llm(messages, info):
        tool = info.output_tools[0]
        props = tool.parameters_json_schema["properties"]
        if "candidates" in props:
            calls["gen"] += 1
            if fail_phase == "phase_a_round2" and calls["gen"] == 2:
                raise ModelHTTPError(
                    status_code=429, model_name="gpt-5.2", body="secret-request-detail"
                )
            cands = [cand_a] if calls["gen"] == 1 else [cand_b]
            return ModelResponse(
                parts=[ToolCallPart(tool.name, {"candidates": cands, "reasoning": "ok"})]
            )
        if "ranking" in props:
            return ModelResponse(
                parts=[ToolCallPart(tool.name, {"ranking": [0], "reasoning": "ok"})]
            )
        calls["plan"] += 1
        if calls["plan"] == 1:
            return ModelResponse(
                parts=[
                    ToolCallPart(
                        tool.name,
                        {"action": "stop", "rationale": "arm1 done", "updated_params": {}},
                    )
                ]
            )
        if fail_phase == "arm2_it2_planner":
            if calls["plan"] == 2:
                return ModelResponse(
                    parts=[
                        ToolCallPart(
                            tool.name,
                            {
                                "action": "adjust_hyperparams",
                                "rationale": "step",
                                "updated_params": {"dropout": 0.2},
                            },
                        )
                    ]
                )
            raise ModelHTTPError(
                status_code=429, model_name="gpt-5.2", body="secret-request-detail"
            )
        if fail_phase == "arm2_wrapped_raw":
            cause = ValueError("inner-validation-error")
            raise UnexpectedModelBehavior("invalid planner reply") from cause
        return ModelResponse(
            parts=[ToolCallPart(tool.name, {"action": "stop", "rationale": "done", "updated_params": {}})]
        )

    class FailingTrain(MockTrainBackend):
        def train(self, dataset, architecture, config):
            if fail_phase == "arm2_first_train" and architecture.name == "resnet34":
                raise OSError("local-training-detail")
            if fail_phase == "arm2_interrupt" and architecture.name == "resnet34":
                raise KeyboardInterrupt()
            return super().train(dataset, architecture, config)

    monkeypatch.setattr(MODULE, "_ARMS_COMPLETE", {"done": False})
    monkeypatch.setattr(MODULE, "_ref", guarded_ref)
    monkeypatch.setattr(
        MODULE, "build_llm", lambda *a, **kw: FunctionModel(llm, model_name="gpt-5.2")
    )
    monkeypatch.setattr(MODULE, "TorchTrainBackend", lambda output_root: FailingTrain())
    monkeypatch.setattr(MODULE, "TorchInferBackend", MockInferBackend)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "run_paper_experiment.py",
            "--data-root",
            str(data_root),
            "--test-root",
            str(test_root),
            "--num-candidates",
            "1",
            "--top-k",
            "1",
            "--rounds",
            "2",
            "--candidate-epochs",
            "1",
            "--tune-epochs",
            "1",
            "--tune-iterations",
            "2",
            "--out-json",
            str(out),
        ],
    )
    return asyncio.run(MODULE.main())


def test_phase_a_search_call_error_saves_partial_and_keeps_out(
    tmp_path, monkeypatch, capsys
):
    out = tmp_path / "paper_run.json"

    assert _run_case(monkeypatch, tmp_path, out, "phase_a_round2") == 1

    assert out.read_bytes() == b"earlier completed result"
    assert MODULE._ARMS_COMPLETE["done"] is False
    partial_path = tmp_path / "paper_run.partial.json"
    text = partial_path.read_text(encoding="utf-8")
    written = json.loads(text)
    assert written["completed"] is False
    assert written["error_class"] == "ModelHTTPError"
    assert len(written["search"]["round_records"]) == 1
    assert "arms" not in written
    assert "phase_a_s" in written["timings_s"]

    captured = capsys.readouterr()
    assert "PHASE B" not in captured.out
    assert "generator call failed in round 2 (ModelHTTPError)" in captured.err
    assert "Traceback" not in captured.err
    assert "secret-request-detail" not in text + captured.out + captured.err


def test_phase_b_planner_outage_saves_search_arm1_and_arm2_progress(
    tmp_path, monkeypatch, capsys
):
    out = tmp_path / "run.v2"

    assert _run_case(monkeypatch, tmp_path, out, "arm2_it2_planner") == 1

    assert out.read_bytes() == b"earlier completed result"
    assert MODULE._ARMS_COMPLETE["done"] is False
    partial_path = tmp_path / "run.v2.partial.json"
    text = partial_path.read_text(encoding="utf-8")
    written = json.loads(text)
    assert written["completed"] is False
    assert written["error_class"] == "ModelHTTPError"
    assert written["failed_arm"] == "resnet34_ref"
    assert written["search"]["winner"]["name"] == "cnn_a"
    assert "final" in written["arms"]["search_winner"]
    assert "predictions" not in written["arms"]["search_winner"]["trajectory"]["runs"][0]["infer_result"]
    assert len(written["arms"]["resnet34_ref"]["trajectory"]["runs"]) == 1
    assert "predictions" not in written["arms"]["resnet34_ref"]["trajectory"]["runs"][0]["infer_result"]

    captured = capsys.readouterr()
    assert "planner call failed (ModelHTTPError)" in captured.err
    assert "Traceback" not in captured.err
    assert "secret-request-detail" not in text + captured.out + captured.err


def test_phase_b_arm2_first_training_failure_saves_search_and_arm1(
    tmp_path, monkeypatch, capsys
):
    out = tmp_path / "paper_run.json"

    assert _run_case(monkeypatch, tmp_path, out, "arm2_first_train") == 1

    assert out.read_bytes() == b"earlier completed result"
    assert MODULE._ARMS_COMPLETE["done"] is False
    partial_path = tmp_path / "paper_run.partial.json"
    text = partial_path.read_text(encoding="utf-8")
    written = json.loads(text)
    assert written["completed"] is False
    assert written["error_class"] == "OSError"
    assert written["failed_arm"] == "resnet34_ref"
    assert written["search"]["winner"]["name"] == "cnn_a"
    assert "search_winner" in written["arms"]
    assert "resnet34_ref" not in written["arms"]

    captured = capsys.readouterr()
    assert "tuning arm 'resnet34_ref' failed (OSError)" in captured.err
    assert "Traceback" in captured.err
    assert "OSError: local-training-detail" in captured.err
    assert "local-training-detail" not in text


def test_phase_b_raw_error_uses_own_class_not_cause(tmp_path, monkeypatch, capsys):
    out = tmp_path / "paper_run.json"

    assert _run_case(monkeypatch, tmp_path, out, "arm2_wrapped_raw") == 1

    assert out.read_bytes() == b"earlier completed result"
    assert MODULE._ARMS_COMPLETE["done"] is False
    written = json.loads((tmp_path / "paper_run.partial.json").read_text(encoding="utf-8"))
    assert written["completed"] is False
    assert written["error_class"] == "UnexpectedModelBehavior"
    assert written["failed_arm"] == "resnet34_ref"
    assert "search_winner" in written["arms"]
    assert "resnet34_ref" not in written["arms"]
    assert "tuning arm 'resnet34_ref' failed (UnexpectedModelBehavior)" in capsys.readouterr().err


def test_phase_b_keyboard_interrupt_propagates_without_partial_save(tmp_path, monkeypatch):
    out = tmp_path / "paper_run.json"

    with pytest.raises(KeyboardInterrupt):
        _run_case(monkeypatch, tmp_path, out, "arm2_interrupt")

    assert out.read_bytes() == b"earlier completed result"
    assert not (tmp_path / "paper_run.partial.json").exists()
    assert MODULE._ARMS_COMPLETE["done"] is False
