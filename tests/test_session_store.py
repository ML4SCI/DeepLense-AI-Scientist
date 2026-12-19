"""Regression tests for InMemorySessionStore trimming (#97).

Trimming used to keep the last N messages blindly. That dropped the first request,
which carries the system prompt, and could start the history in the middle of a
turn. Everything here runs offline: plain message objects, plus FunctionModel and
the mock backend for the agent-level check.
"""

from __future__ import annotations

import asyncio
from pathlib import Path

from pydantic_ai.messages import (
    ModelRequest,
    ModelResponse,
    SystemPromptPart,
    TextPart,
    ToolCallPart,
    ToolReturnPart,
    UserPromptPart,
)
from pydantic_ai.models.function import FunctionModel

from dlens.agents._data_simulation import DataSimulationAgent
from dlens.agents._scripted import make_scripted_sim_model
from dlens.memory import InMemorySessionStore
from dlens.tools._sim_backends import MockBackend


def _turn(n: int, *, system: bool = False, tool: bool = False) -> list:
    """One user turn: request, optional tool call + return, final text response."""
    parts = [SystemPromptPart("rules")] if system else []
    messages = [ModelRequest(parts=[*parts, UserPromptPart(f"question {n}")])]
    if tool:
        messages += [
            ModelResponse(parts=[ToolCallPart("lookup", {}, tool_call_id=f"c{n}")]),
            ModelRequest(parts=[ToolReturnPart("lookup", "ok", tool_call_id=f"c{n}")]),
        ]
    messages.append(ModelResponse(parts=[TextPart(f"answer {n}")]))
    return messages


def _store_with(turns: list[list], max_messages: int) -> tuple[InMemorySessionStore, str]:
    store = InMemorySessionStore(max_messages_per_session=max_messages)
    sid = store.create_session()
    for turn in turns:
        store.add_messages(sid, turn)
    return store, sid


def _has_system_prompt(message) -> bool:
    return any(isinstance(p, SystemPromptPart) for p in message.parts)


def _first_user_prompt(message) -> str:
    return next(p.content for p in message.parts if isinstance(p, UserPromptPart))


def test_history_under_the_limit_is_unchanged():
    turns = [_turn(1, system=True), _turn(2)]
    store, sid = _store_with(turns, max_messages=10)

    assert store.get_history(sid) == [m for t in turns for m in t]


def test_trim_keeps_the_system_prompt():
    turns = [_turn(1, system=True)] + [_turn(n) for n in range(2, 8)]
    store, sid = _store_with(turns, max_messages=4)

    history = store.get_history(sid)
    assert len(history) == 4
    assert _has_system_prompt(history[0])
    assert _first_user_prompt(history[0]) == "question 6"


def test_trim_never_starts_mid_turn():
    turns = [_turn(1, system=True, tool=True)] + [_turn(n, tool=True) for n in range(2, 6)]
    store, sid = _store_with(turns, max_messages=10)

    history = store.get_history(sid)
    assert isinstance(history[0], ModelRequest)
    assert _first_user_prompt(history[0]) == "question 4"
    assert _has_system_prompt(history[0])
    calls = {p.tool_call_id for m in history for p in m.parts if isinstance(p, ToolCallPart)}
    returns = {p.tool_call_id for m in history for p in m.parts if isinstance(p, ToolReturnPart)}
    assert calls == returns


def test_a_single_turn_longer_than_the_limit_is_kept_whole():
    turns = [_turn(1, system=True), _turn(2, tool=True)]
    store, sid = _store_with(turns, max_messages=3)

    history = store.get_history(sid)
    assert history[1:] == turns[1][1:]
    assert _first_user_prompt(history[0]) == "question 2"
    assert _has_system_prompt(history[0])


def test_system_prompt_is_not_duplicated_across_trims():
    turns = [_turn(1, system=True)] + [_turn(n) for n in range(2, 12)]
    store, sid = _store_with(turns, max_messages=4)

    parts = [p for m in store.get_history(sid) for p in m.parts]
    assert sum(isinstance(p, SystemPromptPart) for p in parts) == 1


def test_history_without_a_system_prompt_is_trimmed_by_turn():
    turns = [_turn(n) for n in range(1, 6)]
    store, sid = _store_with(turns, max_messages=4)

    history = store.get_history(sid)
    assert len(history) == 4
    assert not any(_has_system_prompt(m) for m in history)
    assert _first_user_prompt(history[0]) == "question 4"


def test_data_simulation_agent_keeps_its_system_prompt_for_the_whole_session(tmp_path: Path):
    """The repro from #97: on main the last request went out without the prompt."""
    scripted = make_scripted_sim_model()
    seen = []

    def spy(messages, info):
        seen.append(messages)
        return scripted.function(messages, info)

    async def run():
        agent = DataSimulationAgent(
            model=FunctionModel(spy), backend=MockBackend(seed=3),
            output_root=str(tmp_path), make_preview=False,
        )
        await agent.arun("Generate some lensing images for me.")
        await agent.arun("CDM substructure, Euclid model, 4 images.")
        await agent.approve()
        await agent.arun("Thanks, what did you run?")
        await agent.arun("Where are the files?")
        await agent.arun("And the configuration?")

    asyncio.run(run())

    assert len(seen) >= 6
    for messages in seen:
        assert any(
            isinstance(p, SystemPromptPart)
            for m in messages if isinstance(m, ModelRequest) for p in m.parts
        )
        assert isinstance(messages[0], ModelRequest)
        assert any(isinstance(p, UserPromptPart) for p in messages[0].parts)


def test_get_history_returns_a_copy():
    store = InMemorySessionStore()
    sid = store.create_session()
    store.add_messages(sid, _turn(1))

    history = store.get_history(sid)
    history.clear()
    assert len(store.get_history(sid)) == len(_turn(1))


def test_conversational_arun_stream_persists_and_reuses_session():
    from pydantic_ai.models.test import TestModel

    from dlens.agents._base import BaseAgentConfig, DLensConversationalAgent

    async def run():
        agent = DLensConversationalAgent(
            config=BaseAgentConfig(name="conv", description="test", model=TestModel())
        )
        sid = agent.create_session()

        r1 = await agent.arun_stream("first turn", session_id=sid)
        assert r1 is not None
        assert len(agent._session_store.get_history(sid)) > 0

        first_count = len(agent._session_store.get_history(sid))
        await agent.arun_stream("second turn", session_id=sid)
        assert len(agent._session_store.get_history(sid)) > first_count

        r_stateless = await agent.arun_stream("stateless", session_id=None)
        assert r_stateless is not None

    asyncio.run(run())


def test_conversational_arun_stream_saves_before_yielding_result():
    from pydantic_ai import AgentRunResultEvent
    from pydantic_ai.models.test import TestModel

    from dlens.agents._base import BaseAgentConfig, DLensConversationalAgent

    async def run():
        agent = DLensConversationalAgent(
            config=BaseAgentConfig(name="conv", description="test", model=TestModel())
        )
        sid = agent.create_session()
        async for event in agent._arun_stream_events("early stop", session_id=sid):
            if isinstance(event, AgentRunResultEvent):
                assert len(agent._session_store.get_history(sid)) > 0
                break

    asyncio.run(run())


def test_conversational_message_history_validation():
    import pytest
    from pydantic_ai.models.test import TestModel

    from dlens.agents._base import BaseAgentConfig, DLensConversationalAgent

    async def run():
        agent = DLensConversationalAgent(
            config=BaseAgentConfig(name="conv", description="test", model=TestModel())
        )
        sid = agent.create_session()

        res = await agent.arun("no session", message_history=_turn(1))
        assert res is not None

        with pytest.raises(ValueError, match="message_history"):
            await agent.arun("conflict", session_id=sid, message_history=[])

        with pytest.raises(ValueError, match="message_history"):
            await agent.arun_stream("conflict", session_id=sid, message_history=[])

    asyncio.run(run())


def test_data_simulation_agent_arun_stream_respects_pending_plan(tmp_path):
    import pytest
    from pydantic_ai import DeferredToolRequests
    from pydantic_ai.models.test import TestModel

    async def run():
        model = make_scripted_sim_model(
            plan={
                "substructure_type": "no_sub",
                "model_config_name": "Model_I",
                "num_images": 2,
            },
            clarify_after=0,
        )
        agent = DataSimulationAgent(
            model=model,
            backend=MockBackend(seed=1),
            output_root=str(tmp_path),
            make_preview=False,
        )
        r1 = await agent.arun("Smooth lens, Model_I, 2 images.")
        assert isinstance(r1.output, DeferredToolRequests)

        with pytest.raises(RuntimeError, match="awaiting approval"):
            await agent.arun_stream("Another request")

        stream_agent = DataSimulationAgent(
            model=TestModel(),
            backend=MockBackend(seed=1),
            output_root=str(tmp_path),
            make_preview=False,
        )
        r2 = await stream_agent.arun_stream("hello")
        assert r2 is not None

    asyncio.run(run())
