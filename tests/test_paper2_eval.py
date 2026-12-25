from __future__ import annotations

import asyncio

import pytest

from scripts import paper2_eval


@pytest.mark.parametrize(
    "arms",
    [
        "Grounded",
        "grounded,",
        "grounded,grounded",
        "ungruonded",
    ],
)
def test_invalid_arms_exit_before_agent_construction(
    arms, monkeypatch, tmp_path
):
    agent_constructions = []

    monkeypatch.setattr(
        "sys.argv",
        [
            "paper2_eval.py",
            "--prompts",
            "canonical",
            "--arms",
            arms,
            "--out",
            str(tmp_path / "results.json"),
        ],
    )

    monkeypatch.setattr(
        paper2_eval,
        "get_sandbox",
        lambda *_args, **_kwargs: pytest.fail("Sandbox must not be created"),
    )
    monkeypatch.setattr(
        paper2_eval,
        "OpenAIModel",
        lambda *_args, **_kwargs: pytest.fail("Model must not be created"),
    )
    monkeypatch.setattr(
        paper2_eval,
        "SimulationCodegenAgent",
        lambda **_kwargs: agent_constructions.append(True),
    )

    with pytest.raises(SystemExit) as exc:
        asyncio.run(paper2_eval.main())

    assert exc.value.code == 2
    assert agent_constructions == []


@pytest.mark.parametrize(
    "arms, expected_arms",
    [
        ("grounded", ["grounded"]),
        ("ungrounded", ["ungrounded"]),
        ("grounded,ungrounded", ["grounded", "ungrounded"]),
        ("ungrounded,grounded", ["ungrounded", "grounded"]),
        ("grounded, ungrounded", ["grounded", "ungrounded"]),
    ],
)
def test_valid_arms_are_accepted(
    arms, expected_arms, monkeypatch, tmp_path
):
    built_arms = []

    class FakeAgent:
        def __init__(self, *, model, sandbox, max_retries, grounded):
            built_arms.append("grounded" if grounded else "ungrounded")

    monkeypatch.setattr(
        "sys.argv",
        [
            "paper2_eval.py",
            "--prompts",
            "canonical",
            "--arms",
            arms,
            "--out",
            str(tmp_path / "results.json"),
        ],
    )
    monkeypatch.setattr(paper2_eval, "get_sandbox", lambda *_args: object())
    monkeypatch.setattr(paper2_eval, "OpenAIModel", lambda **_kwargs: object())
    monkeypatch.setattr(paper2_eval, "SimulationCodegenAgent", FakeAgent)

    async def fake_eval_one(*_args, **_kwargs):
        return {
            "ok": True,
            "n_attempts": 1,
            "wall_s": 0.0,
            "attempts": [],
        }

    monkeypatch.setattr(paper2_eval, "eval_one", fake_eval_one)

    assert asyncio.run(paper2_eval.main()) == 0
    assert built_arms == expected_arms


@pytest.mark.parametrize(
    ("flag", "value"),
    [
        ("--max-retries", "0"),
        ("--max-retries", "-1"),
        ("--repeats", "0"),
        ("--repeats", "-1"),
        ("--timeout", "0"),
        ("--timeout", "-1"),
        ("--timeout", "nan"),
        ("--timeout", "inf"),
        ("--timeout", "-inf"),
    ],
)
def test_invalid_numeric_flags_exit_before_sandbox_or_agent_construction(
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
            "paper2_eval.py",
            "--prompts",
            "canonical",
            "--out",
            str(out),
            f"{flag}={value}",
        ],
    )
    monkeypatch.setattr(
        paper2_eval,
        "get_sandbox",
        lambda *_args, **_kwargs: pytest.fail("Sandbox must not be created"),
    )
    monkeypatch.setattr(
        paper2_eval,
        "OpenAIModel",
        lambda *_args, **_kwargs: pytest.fail("Model must not be created"),
    )
    monkeypatch.setattr(
        paper2_eval,
        "SimulationCodegenAgent",
        lambda **_kwargs: pytest.fail("Agent must not be constructed"),
    )

    with pytest.raises(SystemExit) as exc:
        asyncio.run(paper2_eval.main())

    assert exc.value.code == 2
    assert f"argument {flag}" in capsys.readouterr().err
    assert not out.parent.exists()


def test_valid_numeric_flags_run_normally(
    monkeypatch: pytest.MonkeyPatch, tmp_path
) -> None:
    seen: dict[str, object] = {}

    class FakeAgent:
        def __init__(self, *, model, sandbox, max_retries, grounded):
            seen["agent_max_retries"] = max_retries

    async def fake_eval_one(agent, prompt, max_retries, timeout):
        seen.setdefault("calls", []).append((max_retries, timeout))
        return {"ok": True, "n_attempts": 1, "wall_s": 0.0, "attempts": []}

    out = tmp_path / "results.json"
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
            "--max-retries",
            "1",
            "--timeout",
            "1.5",
            "--out",
            str(out),
        ],
    )
    monkeypatch.setattr(paper2_eval, "get_sandbox", lambda *_args: object())
    monkeypatch.setattr(paper2_eval, "OpenAIModel", lambda **_kwargs: object())
    monkeypatch.setattr(paper2_eval, "SimulationCodegenAgent", FakeAgent)
    monkeypatch.setattr(paper2_eval, "eval_one", fake_eval_one)

    assert asyncio.run(paper2_eval.main()) == 0
    assert seen["agent_max_retries"] == 1
    assert all(call == (1, 1.5) for call in seen["calls"])
    assert out.exists()


def test_main_builds_responses_model_for_gpt56(monkeypatch, tmp_path):
    from pydantic_ai.models.openai import OpenAIResponsesModel

    built_models = []

    class FakeAgent:
        def __init__(self, *, model, sandbox, max_retries, grounded):
            built_models.append(model)

    async def fake_eval_one(*_args, **_kwargs):
        return {"ok": True, "n_attempts": 1, "wall_s": 0.0, "attempts": []}

    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    monkeypatch.setattr(
        "sys.argv",
        [
            "paper2_eval.py",
            "--model",
            "gpt-5.6-luna",
            "--prompts",
            "canonical",
            "--arms",
            "grounded",
            "--out",
            str(tmp_path / "results.json"),
        ],
    )
    monkeypatch.setattr(paper2_eval, "get_sandbox", lambda *_args: object())
    monkeypatch.setattr(paper2_eval, "SimulationCodegenAgent", FakeAgent)
    monkeypatch.setattr(paper2_eval, "eval_one", fake_eval_one)

    assert asyncio.run(paper2_eval.main()) == 0
    assert len(built_models) == 1
    assert isinstance(built_models[0], OpenAIResponsesModel)
    assert built_models[0].model_name == "gpt-5.6-luna"
