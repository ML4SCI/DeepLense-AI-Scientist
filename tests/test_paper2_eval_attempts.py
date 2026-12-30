"""Regression tests for paper2_eval's failure categories and attempt loop (#971).

Each test pins one condition in ``scripts/paper2_eval.py`` (plus every regex
alternative in ``FAILURE_PATTERNS`` L39-41) so switching that condition off
makes a test fail. Uses an in-memory stub agent: no API key, no Docker.
"""

from __future__ import annotations

import asyncio
import io
from types import SimpleNamespace

import numpy as np
import pytest
from pydantic_ai.exceptions import ModelAPIError, ModelHTTPError

from dlens.tools._sandbox import ExecResult
from scripts import paper2_eval


def _image(array: np.ndarray) -> ExecResult:
    buf = io.BytesIO()
    np.save(buf, array)
    return ExecResult(ok=True, returncode=0, output=buf.getvalue())


def _crash(last_line: str) -> ExecResult:
    return ExecResult(
        ok=False,
        returncode=1,
        stderr=f"Traceback (most recent call last):\n{last_line}\n",
    )


GOOD = _image(np.arange(16.0).reshape(4, 4))
ZEROS = _image(np.zeros((4, 4)))  # rejected by validate_output(), with no stderr
CRASH = _crash("ValueError: bad numPix")
BAD_KEYWORD = _crash("TypeError: f() got an unexpected keyword argument 'z'")
OK = ("x = 1", GOOD)


class StubAgent:
    """Stands in for SimulationCodegenAgent without model calls or Docker.

    Attempt k uses step k: either an exception for generate() to raise, or
    ``(code, sandbox_result)``.
    """

    def __init__(self, steps):
        self.steps = steps
        self.told: list[str | None] = []
        self.sandbox = SimpleNamespace(run=lambda code, timeout: self._step[1])

    async def generate(self, spec, last_error=None):
        self.told.append(last_error)
        self._step = self.steps[len(self.told) - 1]
        if isinstance(self._step, Exception):
            raise self._step
        return SimpleNamespace(output=SimpleNamespace(code=self._step[0]))


def _evaluate(*steps, shape: list[int] | None = None) -> tuple[dict, list[str | None]]:
    agent = StubAgent(steps)
    prompt = {"description": "a lens", "expected_shape": shape}
    rec = asyncio.run(
        paper2_eval.eval_one(agent, prompt, max_retries=len(steps), timeout=5.0)
    )
    return rec, agent.told


@pytest.mark.parametrize(
    "stderr, validation_msg, expected",
    [
        # L39: each wrong_signature alternative tested in isolation.
        ("TypeError: f() got an unexpected keyword argument 'z'", "", "wrong_signature"),
        ("TypeError: f() takes 2 positional arguments but 3 were given", "", "wrong_signature"),
        ("TypeError: f() got multiple values for argument 'x'", "", "wrong_signature"),
        # L40: each wrong_api_import alternative tested in isolation.
        ("ImportError: bad symbol", "", "wrong_api_import"),
        ("ModuleNotFoundError: No module named 'lens'", "", "wrong_api_import"),
        ("cannot import name 'Lens'", "", "wrong_api_import"),
        # L41: each wrong_api_attribute alternative tested in isolation.
        ("AttributeError: bad lookup", "", "wrong_api_attribute"),
        ("'Lens' object has no attribute 'run'", "", "wrong_api_attribute"),
        # L42-43: timeout and syntax patterns.
        ("", "timed out after 240.0s", "timeout"),
        ("SyntaxError: '(' was never closed", "", "syntax"),
        # L52: validation failure without matching regex.
        ("", "failed checks: non_trivial", "bad_output"),
        # Fallback when nothing matches.
        ("ValueError: bad numPix", "", "other"),
    ],
    ids=[
        "wrong_signature_unexpected_keyword",
        "wrong_signature_takes_positional",
        "wrong_signature_multiple_values",
        "wrong_api_import_import_error",
        "wrong_api_import_module_not_found",
        "wrong_api_import_cannot_import",
        "wrong_api_attribute_attribute_error",
        "wrong_api_attribute_has_no_attribute",
        "timeout",
        "syntax",
        "bad_output",
        "other_fallback",
    ],
)
def test_categorize_matches_each_pattern_and_alternative(
    stderr: str, validation_msg: str, expected: str
):
    assert paper2_eval.categorize(stderr, validation_msg) == expected


def test_eval_one_enforces_expected_shape():
    # L59: prompt asks for 8x8, so a valid 4x4 image must fail as bad_output.
    rec, _told = _evaluate(OK, shape=[8, 8])
    assert rec["ok"] is False
    assert rec["final_category"] == "bad_output"


def test_eval_one_catches_invalid_model_reply():
    # L68: generate() raising must be recorded as a schema failure, not stop eval.
    rec, _told = _evaluate(ValueError("bad reply"), OK)
    assert rec["ok"] is True
    assert rec["n_attempts"] == 2
    assert rec["attempts"][0]["schema_ok"] is False
    assert rec["attempts"][0]["category"] == "schema"
    assert rec["attempts"][1]["schema_ok"] is True


def test_eval_one_tells_next_attempt_about_invalid_reply():
    # L72: retry receives the structured-output error message.
    _rec, told = _evaluate(ValueError("bad reply"), OK)
    assert told[0] is None
    assert told[1] == "Previous response was not valid structured output."


def test_eval_one_records_unparseable_script_without_crashing():
    # L78: ast.parse() SyntaxError sets parses=False; script still runs in sandbox.
    rec, _told = _evaluate(("x = (", CRASH))
    att = rec["attempts"][0]
    assert att["parses"] is False
    assert att["ran"] is False
    assert rec["ok"] is False


def test_eval_one_categorizes_crash_from_stderr():
    # L86: crash stderr drives both category and recorded last error line.
    rec, _told = _evaluate(("x = 1", BAD_KEYWORD))
    att = rec["attempts"][0]
    assert att["category"] == "wrong_signature"
    assert att["error"] == "TypeError: f() got an unexpected keyword argument 'z'"


def test_eval_one_falls_back_to_validation_message_without_stderr():
    # L87: an all-zero image fails validation with empty stderr (no IndexError).
    rec, _told = _evaluate(("x = 1", ZEROS))
    att = rec["attempts"][0]
    assert att["error"] == "failed checks: non_trivial"
    assert att["category"] == "bad_output"


def test_eval_one_stops_at_first_passing_image():
    # L89: break immediately when v.passed is True; no failure category recorded.
    rec, told = _evaluate(OK, OK)
    assert rec["ok"] is True
    assert rec["n_attempts"] == 1
    assert len(told) == 1
    assert rec["image_shape"] == (4, 4)
    assert "category" not in rec["attempts"][0]
    assert "final_category" not in rec


def test_eval_one_passes_crash_details_to_next_attempt():
    # L92: failed run forwards validation message and traceback to next attempt.
    rec, told = _evaluate(("x = 1", CRASH), OK)
    assert rec["ok"] is True
    assert rec["n_attempts"] == 2
    assert rec["attempts"][0]["category"] == "other"
    assert told[0] is None
    assert told[1] == (
        "process failed before producing output\n"
        "Traceback (most recent call last):\n"
        "ValueError: bad numPix\n"
    )


def test_eval_one_uses_last_attempt_for_final_category():
    # L95: two distinct failures verify final_category comes from the last attempt.
    rec, _told = _evaluate(("x = 1", CRASH), ("x = 1", ZEROS))
    assert rec["ok"] is False
    assert rec["n_attempts"] == 2
    assert rec["attempts"][0]["category"] == "other"
    assert rec["attempts"][1]["category"] == "bad_output"
    assert rec["final_category"] == "bad_output"


@pytest.mark.parametrize(
    "make_exc",
    [
        lambda: ModelAPIError(model_name="stub", message="SECRET_TRANSPORT"),
        lambda: ModelHTTPError(status_code=401, model_name="stub", body={"secret": "SECRET_401"}),
        lambda: ModelHTTPError(status_code=429, model_name="stub", body={"secret": "SECRET_429"}),
    ],
    ids=["transport", "http_401", "http_429"],
)
def test_eval_one_reraises_model_api_error_without_retrying(make_exc):
    calls = 0

    class ApiFailAgent:
        sandbox = object()

        async def generate(self, spec, last_error=None):
            nonlocal calls
            calls += 1
            raise make_exc()

    with pytest.raises(ModelAPIError):
        asyncio.run(paper2_eval.eval_one(ApiFailAgent(), {"description": "a lens"}, 3, 1.0))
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
def test_paper2_eval_main_saves_partial_results_on_model_api_error(
    monkeypatch, tmp_path, capsys, make_exc, expected_class
):
    import json

    out = tmp_path / "paper2.json"
    prompts = [
        {"name": "p1", "category": "canonical", "description": "lens 1", "expected_shape": None},
        {"name": "p2", "category": "canonical", "description": "lens 2", "expected_shape": None},
    ]
    monkeypatch.setattr(paper2_eval, "get_sandbox", lambda _: SimpleNamespace(run=lambda code, timeout: OK[1]))
    monkeypatch.setattr(paper2_eval, "_build_openai_model", lambda m: m)

    import dlens.data.sim_prompts as sim_prompts

    monkeypatch.setattr(sim_prompts, "SYNTHETIC_PROMPTS", prompts)

    class ApiFailAgent:
        def __init__(self, *, model, sandbox, max_retries, grounded):
            self.sandbox = sandbox
            self.calls = 0

        async def generate(self, spec, last_error=None):
            self.calls += 1
            if self.calls == 2:
                raise make_exc()
            return SimpleNamespace(output=SimpleNamespace(code="x = 1"))

    monkeypatch.setattr(paper2_eval, "SimulationCodegenAgent", ApiFailAgent)
    monkeypatch.setattr(
        "sys.argv",
        ["paper2_eval.py", "--prompts", "canonical", "--arms", "grounded", "--out", str(out)],
    )

    code = asyncio.run(paper2_eval.main())
    assert code == 1
    raw = out.read_text(encoding="utf-8")
    saved = json.loads(raw)
    assert list(saved["arms"]["grounded"]) == ["p1"]
    assert saved["completed"] is False
    assert saved["error_class"] == expected_class
    assert "SECRET_" not in raw
    err = capsys.readouterr().err
    assert expected_class in err
    assert "SECRET_" not in err


def test_paper2_eval_main_success_omits_error_fields(monkeypatch, tmp_path):
    import json

    out = tmp_path / "paper2_ok.json"
    prompts = [
        {"name": "p1", "category": "canonical", "description": "lens 1", "expected_shape": None},
    ]
    monkeypatch.setattr(paper2_eval, "get_sandbox", lambda _: SimpleNamespace(run=lambda code, timeout: OK[1]))
    monkeypatch.setattr(paper2_eval, "_build_openai_model", lambda m: m)

    import dlens.data.sim_prompts as sim_prompts

    monkeypatch.setattr(sim_prompts, "SYNTHETIC_PROMPTS", prompts)

    class OkAgent:
        def __init__(self, *, model, sandbox, max_retries, grounded):
            self.sandbox = sandbox

        async def generate(self, spec, last_error=None):
            return SimpleNamespace(output=SimpleNamespace(code="x = 1"))

    monkeypatch.setattr(paper2_eval, "SimulationCodegenAgent", OkAgent)
    monkeypatch.setattr(
        "sys.argv",
        ["paper2_eval.py", "--prompts", "canonical", "--arms", "grounded", "--out", str(out)],
    )

    assert asyncio.run(paper2_eval.main()) == 0
    saved = json.loads(out.read_text(encoding="utf-8"))
    assert "completed" not in saved
    assert "error_class" not in saved


def test_paper2_eval_main_saves_only_finished_prompts_on_mid_prompt_error(
    monkeypatch, tmp_path, capsys
):
    import json

    out = tmp_path / "paper2_repeat.json"
    prompts = [
        {"name": "p1", "category": "canonical", "description": "lens 1", "expected_shape": None},
        {"name": "p2", "category": "canonical", "description": "lens 2", "expected_shape": None},
    ]
    monkeypatch.setattr(
        paper2_eval, "get_sandbox", lambda _: SimpleNamespace(run=lambda code, timeout: OK[1])
    )
    monkeypatch.setattr(paper2_eval, "_build_openai_model", lambda m: m)

    import dlens.data.sim_prompts as sim_prompts

    monkeypatch.setattr(sim_prompts, "SYNTHETIC_PROMPTS", prompts)

    class RepeatFailAgent:
        def __init__(self, *, model, sandbox, max_retries, grounded):
            self.sandbox = sandbox
            self.calls = 0

        async def generate(self, spec, last_error=None):
            self.calls += 1
            if self.calls == 4:
                raise ModelAPIError(model_name="stub", message="SECRET_REPEAT_ERR")
            return SimpleNamespace(output=SimpleNamespace(code="x = 1"))

    monkeypatch.setattr(paper2_eval, "SimulationCodegenAgent", RepeatFailAgent)
    monkeypatch.setattr(
        "sys.argv",
        [
            "paper2_eval.py",
            "--prompts",
            "canonical",
            "--arms",
            "grounded",
            "--repeats",
            "2",
            "--out",
            str(out),
        ],
    )

    code = asyncio.run(paper2_eval.main())
    assert code == 1
    raw = out.read_text(encoding="utf-8")
    saved = json.loads(raw)
    assert list(saved["arms"]["grounded"]) == ["p1"]
    assert len(saved["arms"]["grounded"]["p1"]["runs"]) == 2
    assert saved["completed"] is False
    assert saved["error_class"] == "ModelAPIError"
    assert "SECRET_" not in raw
    err = capsys.readouterr().err
    assert "ModelAPIError" in err
    assert "SECRET_" not in err
