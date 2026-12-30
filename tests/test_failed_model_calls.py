"""Offline regression tests for failed model calls and partial results (#1070)."""

from __future__ import annotations

import asyncio
import io
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from pydantic_ai.exceptions import ModelAPIError, ModelHTTPError

from dlens.agents import _experiment_planner, _models
from dlens.schemas._codegen import SimSpec
from dlens.tools._sandbox import ExecResult
from scripts import model_comparison_eval, run_planner_reliability


def _good_image() -> ExecResult:
    buffer = io.BytesIO()
    np.save(buffer, np.arange(64 * 64, dtype=float).reshape(64, 64))
    return ExecResult(ok=True, returncode=0, output=buffer.getvalue())


GOOD = _good_image()
CRASH = ExecResult(
    ok=False, returncode=1, stderr="ValueError: boom", error="exited with code 1"
)
REPLY_ERROR = "no valid reply"
SCHEMA_FEEDBACK = (
    "Your previous response was not valid structured output. Return the schema exactly."
)
LEARNING_RATE = {"training": {"learning_rate": 0.001}}


def _without_timings(record: dict) -> dict:
    """Compare the complete meaningful record, excluding wall-clock timings."""
    return {
        key: value
        for key, value in record.items()
        if key not in {"gen_s", "exec_s", "seconds", "wall_s"}
    }


class StubAgent:
    """One model reply per attempt; only successful generation runs the sandbox."""

    def __init__(self, replies, runs):
        self.replies = iter(replies)
        self.runs = iter(runs)
        self.told = []
        self.executed = []
        self.sandbox = SimpleNamespace(run=self.run)

    async def generate(self, spec, last_error=None):
        self.told.append(last_error)
        reply = next(self.replies)
        if isinstance(reply, Exception):
            raise reply
        return SimpleNamespace(output=SimpleNamespace(code=reply))

    def run(self, code, timeout):
        self.executed.append((code, timeout))
        return next(self.runs)


def _evaluate(replies, runs):
    agent = StubAgent(replies, runs)
    result = asyncio.run(
        model_comparison_eval.eval_prompt(
            agent,
            SimSpec(description="a lens"),
            max_retries=len(replies),
            timeout=1.0,
        )
    )
    return result, agent


def _successful_attempt(n: int) -> dict:
    return {"n": n, "schema_ok": True, "parses": True, "ran": True, "validated": True}


def test_invalid_structured_reply_is_recorded_and_retried():
    result, agent = _evaluate([RuntimeError(REPLY_ERROR), "pass"], [GOOD])

    assert [_without_timings(a) for a in result["attempts"]] == [
        {"n": 1, "schema_ok": False, "error": "schema: RuntimeError: no valid reply"},
        _successful_attempt(2),
    ]
    assert result["ok"] is True
    assert result["n_attempts"] == 2
    assert agent.executed == [("pass", 1.0)]


def test_retry_receives_exact_schema_feedback():
    result, agent = _evaluate([RuntimeError(REPLY_ERROR), "pass"], [GOOD])

    assert agent.told == [None, SCHEMA_FEEDBACK]
    assert result["ok"] is True


def test_unparseable_generated_script_is_recorded():
    result, agent = _evaluate(["x = ("], [CRASH])

    assert [_without_timings(a) for a in result["attempts"]] == [
        {
            "n": 1,
            "schema_ok": True,
            "parses": False,
            "ran": False,
            "validated": False,
            "error": "exited with code 1 | ValueError: boom",
        }
    ]
    assert result["ok"] is False
    assert result["n_attempts"] == 1
    assert agent.executed == [("x = (", 1.0)]


def test_first_validated_image_stops_further_attempts():
    result, agent = _evaluate(["pass", "pass"], [GOOD, GOOD])

    assert result["ok"] is True
    assert result["image_shape"] == (64, 64)
    assert result["n_attempts"] == 1
    assert [_without_timings(a) for a in result["attempts"]] == [_successful_attempt(1)]
    assert agent.told == [None]
    assert agent.executed == [("pass", 1.0)]


def test_retry_receives_sandbox_traceback():
    result, agent = _evaluate(["pass", "pass"], [CRASH, GOOD])

    assert agent.told == [None, "exited with code 1\nValueError: boom"]
    assert result["n_attempts"] == 2
    assert result["ok"] is True


def test_model_comparison_saves_completed_model_before_interrupt(monkeypatch, tmp_path):
    out = tmp_path / "comparison.json"
    prompt = {"name": "lens", "description": "a lens", "approx_shape": (64, 64)}
    monkeypatch.setattr(model_comparison_eval, "SYNTHETIC_PROMPTS", [prompt])
    monkeypatch.setattr(model_comparison_eval, "get_sandbox", lambda _: object())
    monkeypatch.setattr(model_comparison_eval, "build_model", lambda model_id: model_id)

    class ComparisonAgent(StubAgent):
        def __init__(self, *, model, sandbox, max_retries):
            super().__init__(["pass"], [GOOD])
            self.model = model

        async def generate(self, spec, last_error=None):
            if self.model == "model-b":
                raise KeyboardInterrupt
            return await super().generate(spec, last_error=last_error)

    monkeypatch.setattr(model_comparison_eval, "SimulationCodegenAgent", ComparisonAgent)
    monkeypatch.setattr(
        "sys.argv",
        ["model_comparison_eval.py", "--models", "model-a,model-b", "--out", str(out)],
    )

    with pytest.raises(KeyboardInterrupt):
        asyncio.run(model_comparison_eval.main())

    saved = json.loads(out.read_text(encoding="utf-8"))
    assert list(saved["models"]) == ["model-a"]
    assert list(saved["models"]["model-a"]) == ["lens"]
    record = saved["models"]["model-a"]["lens"]
    assert _without_timings(record) == {
        "ok": True,
        "n_attempts": 1,
        "image_shape": [64, 64],
        "attempts": record["attempts"],
    }
    assert [_without_timings(a) for a in record["attempts"]] == [_successful_attempt(1)]


@pytest.mark.parametrize(
    "make_exc",
    [
        lambda: ModelAPIError(model_name="stub", message="SECRET_TRANSPORT"),
        lambda: ModelHTTPError(status_code=401, model_name="stub", body={"secret": "SECRET_401"}),
        lambda: ModelHTTPError(status_code=429, model_name="stub", body={"secret": "SECRET_429"}),
    ],
    ids=["transport", "http_401", "http_429"],
)
def test_eval_prompt_reraises_model_api_error_without_retrying(make_exc):
    calls = 0

    class ApiFailAgent:
        sandbox = object()

        async def generate(self, spec, last_error=None):
            nonlocal calls
            calls += 1
            raise make_exc()

    with pytest.raises(ModelAPIError):
        asyncio.run(model_comparison_eval.eval_prompt(ApiFailAgent(), SimSpec(description="a lens"), 3, 1.0))
    assert calls == 1


@pytest.mark.parametrize(
    ("make_exc", "expected_class"),
    [
        (lambda: ModelAPIError(model_name="stub", message="SECRET_TRANSPORT"), "ModelAPIError"),
        (lambda: ModelHTTPError(status_code=401, model_name="stub", body="SECRET_401"), "ModelHTTPError"),
        (lambda: ModelHTTPError(status_code=429, model_name="stub", body="SECRET_429"), "ModelHTTPError"),
    ],
    ids=["transport", "http_401", "http_429"],
)
def test_model_comparison_saves_partial_results_on_model_api_error(
    monkeypatch, tmp_path, capsys, make_exc, expected_class
):
    out = tmp_path / "comparison.json"
    prompts = [
        {"name": "p1", "description": "lens 1", "approx_shape": (64, 64)},
        {"name": "p2", "description": "lens 2", "approx_shape": (64, 64)},
    ]
    monkeypatch.setattr(model_comparison_eval, "SYNTHETIC_PROMPTS", prompts)
    monkeypatch.setattr(model_comparison_eval, "get_sandbox", lambda _: object())
    monkeypatch.setattr(model_comparison_eval, "build_model", lambda model_id: model_id)

    class ApiFailAgent(StubAgent):
        def __init__(self, *, model, sandbox, max_retries):
            super().__init__(["pass"], [GOOD])
            self.calls = 0

        async def generate(self, spec, last_error=None):
            self.calls += 1
            if self.calls == 2:
                raise make_exc()
            return await super().generate(spec, last_error=last_error)

    monkeypatch.setattr(model_comparison_eval, "SimulationCodegenAgent", ApiFailAgent)
    monkeypatch.setattr(
        "sys.argv",
        ["model_comparison_eval.py", "--models", "model-a", "--out", str(out)],
    )

    code = asyncio.run(model_comparison_eval.main())
    assert code == 1
    raw = out.read_text(encoding="utf-8")
    saved = json.loads(raw)
    assert list(saved["models"]["model-a"]) == ["p1"]
    assert saved["completed"] is False
    assert saved["error_class"] == expected_class
    assert "SECRET_" not in raw
    err = capsys.readouterr().err
    assert expected_class in err
    assert "SECRET_" not in err


def test_model_comparison_success_omits_error_fields(monkeypatch, tmp_path):
    out = tmp_path / "comparison_ok.json"
    prompts = [{"name": "p1", "description": "lens 1", "approx_shape": (64, 64)}]
    monkeypatch.setattr(model_comparison_eval, "SYNTHETIC_PROMPTS", prompts)
    monkeypatch.setattr(model_comparison_eval, "get_sandbox", lambda _: object())
    monkeypatch.setattr(model_comparison_eval, "build_model", lambda model_id: model_id)

    class OkAgent(StubAgent):
        def __init__(self, *, model, sandbox, max_retries):
            super().__init__(["pass"], [GOOD])

    monkeypatch.setattr(model_comparison_eval, "SimulationCodegenAgent", OkAgent)
    monkeypatch.setattr(
        "sys.argv",
        ["model_comparison_eval.py", "--models", "model-a", "--out", str(out)],
    )

    assert asyncio.run(model_comparison_eval.main()) == 0
    saved = json.loads(out.read_text(encoding="utf-8"))
    assert "completed" not in saved
    assert "error_class" not in saved


def _run_planner(monkeypatch, out: Path, replies):
    """Run the real script entry point with a scripted, offline planner."""
    responses = iter(replies)

    class Planner:
        def __init__(self, *, model):
            pass

        async def decide(self, state):
            reply = next(responses)
            if isinstance(reply, BaseException):
                raise reply
            return SimpleNamespace(
                output=SimpleNamespace(
                    action=SimpleNamespace(value="adjust_hyperparameters"),
                    updated_params=reply,
                    rationale="why",
                )
            )

    monkeypatch.setattr(_experiment_planner, "ExperimentPlanner", Planner)
    monkeypatch.setattr(_models, "OpenAIModel", lambda **kwargs: None)
    monkeypatch.setattr(
        "sys.argv",
        [
            "run_planner_reliability.py",
            "--out", str(out),
            "--trials", str(len(replies)),
            "--states", "overfit",
            "--model", "stub-model",
        ],
    )
    return asyncio.run(run_planner_reliability.main())


def _planner_state(out: Path) -> dict:
    return json.loads(out.read_text(encoding="utf-8"))["states"]["overfit"]


def _trial(n: int, params: dict, knobs: list[str], quality: str) -> dict:
    return {
        "trial": n,
        "action": "adjust_hyperparameters",
        "updated_params": params,
        "knobs": knobs,
        "rationale": "why",
        "quality": quality,
    }


def test_planner_records_failed_trial_and_continues(monkeypatch, tmp_path):
    out = tmp_path / "planner.json"
    assert _run_planner(
        monkeypatch, out, [LEARNING_RATE, RuntimeError(REPLY_ERROR), LEARNING_RATE]
    ) == 0

    assert [_without_timings(t) for t in _planner_state(out)["trials"]] == [
        _trial(1, LEARNING_RATE, ["training.learning_rate"], "ok"),
        {"trial": 2, "error": "RuntimeError: no valid reply"},
        _trial(3, LEARNING_RATE, ["training.learning_rate"], "ok"),
    ]


def test_planner_saves_each_trial_before_interrupt(monkeypatch, tmp_path):
    out = tmp_path / "planner.json"

    with pytest.raises(KeyboardInterrupt):
        _run_planner(monkeypatch, out, [LEARNING_RATE, {}, KeyboardInterrupt()])

    saved = json.loads(out.read_text(encoding="utf-8"))
    state = saved["states"]["overfit"]
    assert [_without_timings(t) for t in state["trials"]] == [
        _trial(1, LEARNING_RATE, ["training.learning_rate"], "ok"),
        _trial(2, {}, [], "noop"),
    ]
    assert "summary" not in state
    assert "finished_utc" not in saved


def test_planner_excludes_failed_calls_from_summary(monkeypatch, tmp_path):
    out = tmp_path / "planner.json"
    assert _run_planner(
        monkeypatch, out, [LEARNING_RATE, RuntimeError(REPLY_ERROR), LEARNING_RATE]
    ) == 0

    state = _planner_state(out)
    assert len(state["trials"]) == 3
    assert state["summary"] == {
        "n": 2,
        "actions": {"adjust_hyperparameters": 2},
        "knob_sets": {"training.learning_rate": 2},
        "quality": {"ok": 2},
        "action_entropy_bits": 0.0,
        "knobset_entropy_bits": 0.0,
        "modal_knob_set": ["training.learning_rate", 2],
    }


def test_planner_labels_empty_knob_set(monkeypatch, tmp_path):
    out = tmp_path / "planner.json"
    assert _run_planner(monkeypatch, out, [{}, LEARNING_RATE, LEARNING_RATE]) == 0

    assert _planner_state(out)["summary"]["knob_sets"] == {
        "(none)": 1,
        "training.learning_rate": 2,
    }


def test_planner_all_failed_calls_still_have_summary(monkeypatch, tmp_path):
    out = tmp_path / "planner.json"
    assert _run_planner(
        monkeypatch,
        out,
        [RuntimeError(REPLY_ERROR) for _ in range(3)],
    ) == 0

    state = _planner_state(out)
    assert [_without_timings(t) for t in state["trials"]] == [
        {"trial": n, "error": "RuntimeError: no valid reply"} for n in range(1, 4)
    ]
    assert state["summary"] == {
        "n": 0,
        "actions": {},
        "knob_sets": {},
        "quality": {},
        "action_entropy_bits": 0.0,
        "knobset_entropy_bits": 0.0,
        "modal_knob_set": None,
    }
