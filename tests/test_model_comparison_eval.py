from __future__ import annotations

import asyncio

import pytest

from scripts import model_comparison_eval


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
