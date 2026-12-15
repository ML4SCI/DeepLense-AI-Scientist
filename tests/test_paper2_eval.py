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