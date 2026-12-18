from __future__ import annotations

import asyncio
from pathlib import Path
from types import SimpleNamespace

import pytest

from dlens.tools._sandbox import ExecResult
from scripts import model_comparison_eval


@pytest.fixture
def forbid_construction(monkeypatch):
    monkeypatch.setattr(
        model_comparison_eval,
        "get_sandbox",
        lambda *_args, **_kwargs: pytest.fail("Sandbox must not be created"),
    )
    monkeypatch.setattr(
        model_comparison_eval,
        "build_model",
        lambda *_args, **_kwargs: pytest.fail("Model must not be created"),
    )
    monkeypatch.setattr(
        model_comparison_eval,
        "SimulationCodegenAgent",
        lambda **_kwargs: pytest.fail("Agent must not be constructed"),
    )


@pytest.mark.parametrize(
    ("models", "destination"),
    [
        ("a", "missing"),
        ("a", "published"),
        ("a", "symlink"),
        (",", "fresh"),
        ("   ", "fresh"),
        ("a,a", "fresh"),
        ("a,b, a ", "fresh"),
    ],
)
def test_invalid_output_or_models(
    models, destination, forbid_construction, monkeypatch, tmp_path, capsys
):
    published = Path(__file__).resolve().parents[1] / "docs/model_comparison_results.json"
    before = published.read_bytes()
    fresh = tmp_path / "nested/results.json"
    argv = ["model_comparison_eval.py", "--models", models]
    if destination == "symlink":
        link = tmp_path / "alias.json"
        link.symlink_to(published)
        argv.extend(["--out", str(link)])
    elif destination != "missing":
        argv.extend(["--out", str(published if destination == "published" else fresh)])
    monkeypatch.setattr("sys.argv", argv)

    with pytest.raises(SystemExit) as exc:
        asyncio.run(model_comparison_eval.main())

    assert exc.value.code == 2
    assert ("--models" if destination == "fresh" else "--out") in capsys.readouterr().err
    assert published.read_bytes() == before
    assert not fresh.parent.exists()


@pytest.mark.parametrize(
    ("flag", "value"),
    [
        ("--max-retries", "0"),
        ("--max-retries", "-1"),
        ("--timeout", "0"),
        ("--timeout", "-1"),
        ("--timeout", "nan"),
        ("--timeout", "inf"),
        ("--timeout", "-inf"),
    ],
)
def test_invalid_numeric_flags_exit_before_sandbox_or_model_construction(
    forbid_construction,
    flag: str,
    value: str,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    out = tmp_path / "nested" / "results.json"
    monkeypatch.setattr(
        "sys.argv",
        [
            "model_comparison_eval.py",
            "--models",
            "gpt-5.2",
            "--out",
            str(out),
            f"{flag}={value}",
        ],
    )
    with pytest.raises(SystemExit) as exc:
        asyncio.run(model_comparison_eval.main())

    assert exc.value.code == 2
    assert f"argument {flag}" in capsys.readouterr().err
    assert not out.parent.exists()


def test_valid_numeric_flags_run_normally(
    monkeypatch: pytest.MonkeyPatch, tmp_path
) -> None:
    seen: dict[str, object] = {}

    class FakeAgent:
        def __init__(self, *, model, sandbox, max_retries):
            seen["agent_max_retries"] = max_retries

    async def fake_eval_prompt(agent, spec, max_retries, timeout):
        seen.setdefault("calls", []).append((max_retries, timeout))
        return {"ok": True, "n_attempts": 1, "attempts": []}

    out = tmp_path / "results.json"
    monkeypatch.setattr(
        "sys.argv",
        [
            "model_comparison_eval.py",
            "--models",
            "gpt-5.2",
            "--max-retries",
            "2",
            "--timeout",
            "1.5",
            "--out",
            str(out),
        ],
    )
    monkeypatch.setattr(model_comparison_eval, "get_sandbox", lambda *_args: object())
    monkeypatch.setattr(model_comparison_eval, "build_model", lambda *_args: object())
    monkeypatch.setattr(model_comparison_eval, "SimulationCodegenAgent", FakeAgent)
    monkeypatch.setattr(model_comparison_eval, "eval_prompt", fake_eval_prompt)

    assert asyncio.run(model_comparison_eval.main()) == 0
    assert seen["agent_max_retries"] == 2
    assert all(call == (2, 1.5) for call in seen["calls"])
    assert out.exists()


class _Sandbox:
    def __init__(self, result):
        self._result = result

    def run(self, code, timeout):
        return self._result


class _Agent:
    def __init__(self, result):
        self.sandbox = _Sandbox(result)

    async def generate(self, spec, last_error=None):
        return SimpleNamespace(output=SimpleNamespace(code="pass"))


def _failed_attempt_error(stderr: str, error: str = "process exited with code 1") -> str:
    result = ExecResult(ok=False, returncode=1, stderr=stderr, error=error)
    rec = asyncio.run(
        model_comparison_eval.eval_prompt(_Agent(result), spec=None, max_retries=1, timeout=1.0)
    )
    assert rec["ok"] is False
    assert rec["n_attempts"] == 1
    return rec["attempts"][0]["error"]


@pytest.mark.parametrize("stderr", ["\n", "   \n\t\n  "])
def test_blank_stderr_records_the_validation_message_alone(stderr: str) -> None:
    assert _failed_attempt_error(stderr) == "process exited with code 1"


def test_traceback_keeps_the_last_line_after_the_message() -> None:
    stderr = "Traceback (most recent call last):\n  File \"x.py\", line 1\nValueError: boom\n"
    assert _failed_attempt_error(stderr) == "process exited with code 1 | ValueError: boom"
