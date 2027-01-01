"""Offline regression tests for core DLens agent, logging, session, and reset behaviors."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

import pytest
from loguru import logger
from pydantic_ai import DeferredToolRequests
from pydantic_ai.messages import (
    ModelRequest,
    ModelResponse,
    SystemPromptPart,
    TextPart,
    ToolCallPart,
    ToolReturnPart,
    UserPromptPart,
)
from pydantic_ai.models.function import AgentInfo, DeltaToolCall, FunctionModel
from pydantic_ai.models.test import TestModel

from dlens.agents._base import (
    BaseAgentConfig,
    DLensBaseAgent,
    DLensConversationalAgent,
    InputSchema,
)
from dlens.agents._data_simulation import (
    DataSimulationAgent,
    SimClarification,
    SimReport,
)
from dlens.agents._scripted import make_scripted_sim_model
from dlens.memory import InMemorySessionStore
from dlens.tools._sim_backends import MockBackend


class _SampleInput(InputSchema):
    question: str
    count: int = 3
    tags: list[str] = ["lensing", "cdm"]


def _sim_agent(tmp_path: Path, model: FunctionModel) -> DataSimulationAgent:
    return DataSimulationAgent(
        model=model,
        backend=MockBackend(seed=3),
        output_root=str(tmp_path),
        make_preview=False,
    )


def _user_prompts(messages: list[Any]) -> list[str]:
    return [
        p.content
        for m in messages
        if isinstance(m, ModelRequest)
        for p in m.parts
        if isinstance(p, UserPromptPart) and isinstance(p.content, str)
    ]


def _system_prompt_count(messages: list[Any]) -> int:
    return sum(
        isinstance(p, SystemPromptPart) for m in messages for p in m.parts
    )


@pytest.mark.parametrize("case", ["base_arun", "base_arun_stream", "conv_arun"])
def test_input_schema_is_sent_as_json(case: str):
    """DLensBaseAgent.arun/arun_stream and DLensConversationalAgent.arun serialize InputSchema as JSON."""
    payload = _SampleInput(question="Simulate CDM lens", count=5, tags=["euclid", "cdm"])
    seen_prompts: list[list[str]] = []

    def respond(messages: list[Any], info: AgentInfo) -> ModelResponse:
        seen_prompts.append(_user_prompts(messages))
        return ModelResponse(parts=[TextPart("ok")])

    async def stream_respond(messages: list[Any], info: AgentInfo):
        seen_prompts.append(_user_prompts(messages))
        yield "ok"

    model = FunctionModel(respond, stream_function=stream_respond)
    config = BaseAgentConfig(name="JsonTest", description="test json input", model=model)

    async def run():
        if case == "base_arun":
            agent = DLensBaseAgent(config=config)
            return await agent.arun(payload)
        if case == "base_arun_stream":
            agent = DLensBaseAgent(config=config)
            return await agent.arun_stream(payload)
        agent = DLensConversationalAgent(config=config)
        sid = agent.create_session()
        return await agent.arun(payload, session_id=sid)

    result = asyncio.run(run())

    assert result is not None
    assert len(seen_prompts) == 1
    assert seen_prompts[0] == [payload.model_dump_json()]
    sent = seen_prompts[0][0]
    assert sent != str(payload)
    assert json.loads(sent) == payload.model_dump()


@pytest.mark.parametrize("debug", [False, True])
def test_system_prompt_logging_depends_on_debug(debug: bool):
    """System prompt is logged at DEBUG level only when debug=True."""
    marker = "UNIQUE_SYSTEM_PROMPT_MARKER_1207"
    records: list[tuple[str, str]] = []
    sink_id = logger.add(
        lambda msg: records.append((msg.record["level"].name, msg.record["message"])),
        level="DEBUG",
    )
    try:
        DLensBaseAgent(
            config=BaseAgentConfig(
                name="DebugPromptTest",
                description="test system prompt debug logging",
                custom_system_prompt=marker,
                model=TestModel(),
                debug=debug,
            )
        )
    finally:
        logger.remove(sink_id)

    matches = [
        (level, message)
        for level, message in records
        if "System prompt:" in message or marker in message
    ]
    if debug:
        assert any(
            level == "DEBUG" and "System prompt:" in message and marker in message
            for level, message in matches
        )
    else:
        assert matches == []


@pytest.mark.parametrize("debug", [False, True])
def test_tool_argument_logging_depends_on_debug(debug: bool):
    """Tool call arguments are logged by arun_stream only when debug=True."""
    secret_value = "TOP_SECRET_TOOL_ARG_1207"
    expected_args = {"secret": secret_value}

    def register_tools(agent: Any) -> None:
        @agent.tool_plain
        def echo(secret: str) -> str:
            return f"echo:{secret}"

    async def stream_respond(messages: list[Any], info: AgentInfo):
        has_tool_return = any(
            isinstance(p, ToolReturnPart) for m in messages for p in m.parts
        )
        if not has_tool_return:
            yield {
                0: DeltaToolCall(
                    name="echo",
                    json_args=json.dumps(expected_args),
                    tool_call_id="echo-call-1",
                )
            }
            return
        yield "done"

    agent = DLensBaseAgent(
        config=BaseAgentConfig(
            name="DebugToolTest",
            description="test tool arg debug logging",
            model=FunctionModel(stream_function=stream_respond),
            debug=debug,
        ),
        register_tools=register_tools,
    )

    messages: list[str] = []
    sink_id = logger.add(
        lambda msg: messages.append(msg.record["message"]),
        level="DEBUG",
    )
    try:
        result = asyncio.run(agent.arun_stream("Call echo tool."))
    finally:
        logger.remove(sink_id)

    assert result is not None
    assert result.output == "done"
    assert any("[TOOL CALL INVOKED]" in m and "Tool: echo" in m for m in messages)

    arg_logs = [m for m in messages if m.startswith("[TOOL CALL ARGUMENTS] ")]
    if debug:
        assert len(arg_logs) == 1
        logged_json = arg_logs[0].removeprefix("[TOOL CALL ARGUMENTS] ").strip()
        assert json.loads(logged_json) == expected_args
    else:
        assert arg_logs == []
        assert not any(secret_value in m for m in messages)


def test_long_first_turn_trim_preserves_single_system_prompt():
    """Trimming a first turn longer than max_messages keeps it whole with one system prompt."""
    store = InMemorySessionStore(max_messages_per_session=3)
    sid = store.create_session()
    long_first_turn = [
        ModelRequest(
            parts=[
                SystemPromptPart("system rules"),
                UserPromptPart("long first question " + ("details " * 80)),
            ]
        ),
        ModelResponse(parts=[ToolCallPart("lookup", {"step": 1}, tool_call_id="c1")]),
        ModelRequest(parts=[ToolReturnPart("lookup", "r1", tool_call_id="c1")]),
        ModelResponse(parts=[ToolCallPart("lookup", {"step": 2}, tool_call_id="c2")]),
        ModelRequest(parts=[ToolReturnPart("lookup", "r2", tool_call_id="c2")]),
        ModelResponse(parts=[TextPart("first answer")]),
    ]

    store.add_messages(sid, long_first_turn)
    history = store.get_history(sid)

    assert len(history) == len(long_first_turn)
    assert history == long_first_turn
    assert _system_prompt_count(history) == 1

    # Subsequent turns that trigger trimming must still keep exactly one system prompt.
    follow_up_turn = [
        ModelRequest(parts=[UserPromptPart("second question")]),
        ModelResponse(parts=[TextPart("second answer")]),
    ]
    store.add_messages(sid, follow_up_turn)
    trimmed = store.get_history(sid)

    assert _system_prompt_count(trimmed) == 1
    assert any(
        isinstance(p, SystemPromptPart) for p in trimmed[0].parts
    )


def test_clear_unknown_session_does_not_raise():
    """Clearing an unknown session ID is a no-op and preserves existing sessions."""
    store = InMemorySessionStore()
    sid = store.create_session()
    store.add_messages(sid, [ModelRequest(parts=[UserPromptPart("hello")])])

    store.clear_session("unknown-session-id")

    assert store.list_sessions() == [sid]
    assert len(store.get_history(sid)) == 1


def test_list_sessions_returns_active_session_ids():
    """list_sessions() reflects session creation and removal accurately."""
    store = InMemorySessionStore()
    assert store.list_sessions() == []

    s1 = store.create_session()
    s2 = store.create_session()
    sessions = store.list_sessions()
    assert sessions == [s1, s2]

    # Returned list must be a copy.
    sessions.clear()
    assert store.list_sessions() == [s1, s2]

    store.clear_session(s1)
    assert store.list_sessions() == [s2]

    store.clear_session(s2)
    assert store.list_sessions() == []


def test_data_simulation_agent_reset_clears_conversation_and_pending_plan(
    tmp_path: Path,
):
    """reset() drops the previous session history and any pending approval plan."""

    async def run():
        agent = _sim_agent(tmp_path, make_scripted_sim_model())
        first = await agent.arun("Generate some lensing images.")
        assert isinstance(first.output, SimClarification)

        pending = await agent.arun("CDM substructure, Euclid model, 2 images.")
        assert isinstance(pending.output, DeferredToolRequests)

        old_session = agent._session
        assert len(agent._session_store.get_history(old_session)) > 0
        assert agent.format_pending_plan() is not None

        agent.reset()

        assert agent._session != old_session
        assert agent._session_store.list_sessions() == [agent._session]
        assert agent._session_store.get_history(old_session) == []
        assert agent._session_store.get_history(agent._session) == []
        assert agent.format_pending_plan() is None
        assert agent.format_pending_plan(old_session) is None

        with pytest.raises(RuntimeError, match="No plan is awaiting approval"):
            await agent.approve()
        with pytest.raises(RuntimeError, match="No plan is awaiting approval"):
            await agent.approve(session_id=old_session)

        # Previous conversation history is gone, so the scripted model clarifies again.
        fresh = await agent.arun("Generate some lensing images.")
        assert isinstance(fresh.output, SimClarification)

    asyncio.run(run())


def test_data_simulation_agent_reset_clears_last_output(tmp_path: Path):
    """reset() clears last_output after an approved simulation and leaves one fresh session."""

    async def run():
        model = make_scripted_sim_model(
            plan={
                "substructure_type": "no_sub",
                "model_config_name": "Model_I",
                "num_images": 2,
            },
            clarify_after=0,
        )
        agent = _sim_agent(tmp_path, model)
        turn = await agent.arun("Smooth lens, Model_I, 2 images.")
        assert isinstance(turn.output, DeferredToolRequests)
        assert agent.last_output is None

        final = await agent.approve()
        assert isinstance(final.output, SimReport)
        assert agent.last_output is not None

        old_session = agent._session
        agent.reset()

        assert agent.last_output is None
        assert agent._session != old_session
        assert agent._session_store.list_sessions() == [agent._session]
        assert agent._session_store.get_history(old_session) == []
        assert agent.format_pending_plan() is None

    asyncio.run(run())
