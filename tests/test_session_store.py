"""Regression tests for InMemorySessionStore trimming (#97).

Trimming used to keep the last N messages blindly. That dropped the first request,
which carries the system prompt, and could start the history in the middle of a
turn. Everything here runs offline: plain message objects, plus FunctionModel and
the mock backend for the agent-level check.
"""

from __future__ import annotations

import asyncio
import pytest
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

@pytest.mark.parametrize("limit", [3, 6, 10])
def test_trim_does_not_start_at_mixed_tool_return_request(limit):
    turns = [
        _turn(1, system=True, tool=True),
        _turn(2, tool=True),
        _turn(3, tool=True),
        _turn(4, tool=True),
        _turn(5, tool=True),
        _turn(6, tool=True),
    ]

    store, sid = _store_with(turns, max_messages=limit)
    history = store.get_history(sid)

    calls = {
        p.tool_call_id
        for message in history
        for p in message.parts
        if isinstance(p, ToolCallPart)
    }
    returns = {
        p.tool_call_id
        for message in history
        for p in message.parts
        if isinstance(p, ToolReturnPart)
    }

    assert returns <= calls
    assert _has_system_prompt(history[0])
    assert _first_user_prompt(history[0]).startswith("question")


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


def test_conversational_agent_guards_overlapping_arun_and_clear_session():
    import pytest
    from dlens.agents._base import BaseAgentConfig, DLensConversationalAgent

    async def run():
        entered, release = asyncio.Event(), asyncio.Event()
        calls = 0

        async def respond(messages, info):
            nonlocal calls
            calls += 1
            entered.set()
            await release.wait()
            return ModelResponse(parts=[TextPart(f"reply {calls}")])

        agent = DLensConversationalAgent(
            config=BaseAgentConfig(
                name="conv",
                description="test",
                custom_system_prompt="You are helpful.",
                model=FunctionModel(respond),
            )
        )
        sid = agent.create_session()
        first = asyncio.create_task(agent.arun("turn 1", session_id=sid))
        await asyncio.wait_for(entered.wait(), timeout=5)

        try:
            with pytest.raises(RuntimeError, match="already in progress"):
                await asyncio.wait_for(
                    agent.arun("overlapping", session_id=sid), timeout=5
                )

            with pytest.raises(RuntimeError, match="Cannot clear a session"):
                agent.clear_session(sid)
        finally:
            release.set()

        await asyncio.wait_for(first, timeout=5)
        assert calls == 1

        # Cleared session can be reused and sends the system prompt again.
        agent.clear_session(sid)
        await agent.arun("fresh turn", session_id=sid)
        assert any(_has_system_prompt(m) for m in agent._session_store.get_history(sid))

    asyncio.run(run())


def test_conversational_agent_stream_guard_and_token_ownership():
    import pytest
    from pydantic_ai import AgentRunResultEvent

    from dlens.agents._base import BaseAgentConfig, DLensConversationalAgent

    async def run():
        entered, release = asyncio.Event(), asyncio.Event()
        second_entered, second_release = asyncio.Event(), asyncio.Event()
        turn = 0

        async def stream_respond(messages, info):
            nonlocal turn
            turn += 1
            if turn == 1:
                entered.set()
                await release.wait()
                yield "one"
            else:
                second_entered.set()
                await second_release.wait()
                yield "two"

        agent = DLensConversationalAgent(
            config=BaseAgentConfig(
                name="conv",
                description="test",
                custom_system_prompt="rules",
                model=FunctionModel(stream_function=stream_respond),
            )
        )
        sid = agent.create_session()
        stream = agent._arun_stream_events("first", session_id=sid)
        next_task = asyncio.create_task(anext(stream))
        await asyncio.wait_for(entered.wait(), timeout=5)

        async def drain(s):
            async for _ in s:
                pass

        with pytest.raises(RuntimeError, match="already in progress"):
            await asyncio.wait_for(
                drain(agent._arun_stream_events("overlap", session_id=sid)), timeout=5
            )

        release.set()
        first_event = await asyncio.wait_for(next_task, timeout=5)
        assert not isinstance(first_event, AgentRunResultEvent)

        # Break on AgentRunResultEvent; guard must already be released.
        async for event in stream:
            if isinstance(event, AgentRunResultEvent):
                break

        assert sid not in agent._in_progress

        # Start a second turn and then close the first generator; the old finally
        # must not release the second turn's guard.
        second_stream = agent._arun_stream_events("second", session_id=sid)
        second_task = asyncio.create_task(anext(second_stream))
        await asyncio.wait_for(second_entered.wait(), timeout=5)

        await stream.aclose()
        assert sid in agent._in_progress

        with pytest.raises(RuntimeError, match="already in progress"):
            await asyncio.wait_for(agent.arun("blocked", session_id=sid), timeout=5)

        second_release.set()
        await asyncio.wait_for(second_task, timeout=5)
        async for _ in second_stream:
            pass
        assert sid not in agent._in_progress

    asyncio.run(run())


def test_conversational_agent_concurrent_different_sessions_and_none():
    from dlens.agents._base import BaseAgentConfig, DLensConversationalAgent

    async def run():
        both_entered = asyncio.Event()
        release = asyncio.Event()
        active = 0

        async def respond(messages, info):
            nonlocal active
            active += 1
            if active >= 2:
                both_entered.set()
            await release.wait()
            return ModelResponse(parts=[TextPart("ok")])

        agent = DLensConversationalAgent(
            config=BaseAgentConfig(name="conv", description="test", model=FunctionModel(respond))
        )
        s1, s2 = agent.create_session(), agent.create_session()
        t1 = asyncio.create_task(agent.arun("a", session_id=s1))
        t2 = asyncio.create_task(agent.arun("b", session_id=s2))
        await asyncio.wait_for(both_entered.wait(), timeout=5)
        release.set()
        await asyncio.wait_for(asyncio.gather(t1, t2), timeout=5)

        # session_id=None runs stay independent and concurrent.
        active = 0
        both_entered.clear()
        release.clear()
        n1 = asyncio.create_task(agent.arun("x", session_id=None))
        n2 = asyncio.create_task(agent.arun("y", session_id=None))
        await asyncio.wait_for(both_entered.wait(), timeout=5)
        release.set()
        await asyncio.wait_for(asyncio.gather(n1, n2), timeout=5)

    asyncio.run(run())


def test_arun_stream_closes_stream_and_releases_guard_on_loop_exception(monkeypatch):
    import pytest
    import dlens.agents._base as base_mod
    from dlens.agents._base import BaseAgentConfig, DLensConversationalAgent

    orig_info = base_mod.logger.info

    def fail_on_started(msg, *args, **kwargs):
        if str(msg).startswith("[STARTED]"):
            raise RuntimeError("boom in stream loop")
        return orig_info(msg, *args, **kwargs)

    monkeypatch.setattr(base_mod.logger, "info", fail_on_started)

    async def stream_respond(messages, info):
        yield "hello"

    async def run():
        agent = DLensConversationalAgent(
            config=BaseAgentConfig(
                name="conv",
                description="test",
                model=FunctionModel(stream_function=stream_respond),
            )
        )
        sid = agent.create_session()
        with pytest.raises(RuntimeError, match="boom in stream loop"):
            await agent.arun_stream("hello", session_id=sid)
        assert sid not in agent._in_progress

    asyncio.run(run())


def test_conversational_agent_concurrent_first_turns_do_not_duplicate_system_prompt():
    from dlens.agents._base import BaseAgentConfig, DLensConversationalAgent

    async def run():
        entered, release = asyncio.Event(), asyncio.Event()
        per_call_sys_counts: list[int] = []

        async def respond(messages, info):
            per_call_sys_counts.append(
                sum(isinstance(p, SystemPromptPart) for m in messages for p in m.parts)
            )
            entered.set()
            await release.wait()
            return ModelResponse(parts=[TextPart("ok")])

        agent = DLensConversationalAgent(
            config=BaseAgentConfig(
                name="conv",
                description="test",
                custom_system_prompt="rules",
                max_history_messages=4,
                model=FunctionModel(respond),
            )
        )
        sid = agent.create_session()

        tasks = [
            asyncio.create_task(agent.arun(f"first {i}", session_id=sid))
            for i in range(3)
        ]
        await asyncio.wait_for(entered.wait(), timeout=5)
        release.set()
        results = await asyncio.wait_for(
            asyncio.gather(*tasks, return_exceptions=True), timeout=5
        )

        successes = [r for r in results if not isinstance(r, BaseException)]
        errors = [r for r in results if isinstance(r, RuntimeError)]
        assert len(successes) == 1
        assert len(errors) == 2

        for i in range(3):
            await agent.arun(f"follow-up {i}", session_id=sid)

        assert per_call_sys_counts == [1, 1, 1, 1]
        stored_counts = [
            sum(isinstance(p, SystemPromptPart) for p in m.parts)
            for m in agent._session_store.get_history(sid)
        ]
        assert stored_counts == [1, 0, 0, 0]

    asyncio.run(run())
    

def test_session_store_rejects_invalid_max_messages():
    import pytest

    for bad in (0, -1, -5, True, False, 2.5, "10"):
        with pytest.raises(ValueError, match="positive integer"):
            InMemorySessionStore(max_messages_per_session=bad)

    assert InMemorySessionStore(max_messages_per_session=1)._max_messages == 1


def test_base_agent_config_rejects_invalid_max_history_messages():
    import pytest
    from pydantic import ValidationError
    from pydantic_ai.models.test import TestModel

    from dlens.agents._base import BaseAgentConfig

    for bad in (0, -1, -5, True, False, 2.5, 3.0, "3"):
        with pytest.raises(ValidationError):
            BaseAgentConfig(
                name="conv",
                description="test",
                model=TestModel(),
                max_history_messages=bad,
            )

    default_cfg = BaseAgentConfig(name="conv", description="test", model=TestModel())
    assert default_cfg.max_history_messages == 10

def test_conversational_agent_keeps_tool_calls_and_returns_paired():
    from dlens.agents._base import BaseAgentConfig, DLensConversationalAgent

    seen = []

    def model_function(messages, info):
        seen.append(list(messages))

        last = messages[-1]
        has_tool_return = (
            isinstance(last, ModelRequest)
            and any(isinstance(p, ToolReturnPart) for p in last.parts)
        )

        if has_tool_return:
            return ModelResponse(parts=[TextPart("done")])

        return ModelResponse(
            parts=[
                ToolCallPart(
                    "lookup",
                    {},
                    tool_call_id=f"call-{len(seen)}",
                )
            ]
        )

    def register_tools(agent):
        @agent.tool_plain
        def lookup() -> str:
            return "ok"

    async def run():
        agent = DLensConversationalAgent(
            config=BaseAgentConfig(
                name="conv",
                description="test conversational agent",
                model=FunctionModel(model_function),
            ),
            register_tools=register_tools,
        )

        assert agent.config.max_history_messages == 10

        sid = agent.create_session()

        for i in range(6):
            await agent.arun(f"question {i}", session_id=sid)

    asyncio.run(run())

    assert len(seen) >= 12

    for messages in seen:
        calls = {
            p.tool_call_id
            for m in messages
            for p in m.parts
            if isinstance(p, ToolCallPart)
        }
        returns = {
            p.tool_call_id
            for m in messages
            for p in m.parts
            if isinstance(p, ToolReturnPart)
        }

        assert calls == returns