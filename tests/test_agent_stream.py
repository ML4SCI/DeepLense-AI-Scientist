"""Offline regression tests for DLensBaseAgent.arun_stream on pydantic-ai v2.

The project declares pydantic-ai>=2. In v2, ``run_stream_events`` returns an async
context manager that yields an ``AgentRunResultEvent`` carrying the final result.
These tests use a ``TestModel`` so they run with no network, credentials, or a real
provider, and they fail on the pre-v2 streaming code path.
"""

import asyncio
import json
import unittest

from loguru import logger
from pydantic_ai.messages import (
    PartDeltaEvent,
    PartEndEvent,
    PartStartEvent,
    TextPart,
    TextPartDelta,
    ThinkingPart,
    ThinkingPartDelta,
    ToolCallPart,
    ToolCallPartDelta,
)
from pydantic_ai.models.test import TestModel

from dlens.agents._base import BaseAgentConfig, DLensBaseAgent, InputSchema


def _agent(*, debug: bool = False):
    return DLensBaseAgent(
        config=BaseAgentConfig(
            name="StreamTest",
            description="offline streaming regression",
            model=TestModel(),
            debug=debug,
        )
    )


class ArunStreamTests(unittest.TestCase):
    def test_run_stream_events_is_an_async_context_manager(self):
        """The v2 contract: run_stream_events returns an async context manager."""
        agent = _agent()
        cm = agent._agent.run_stream_events("hello")
        self.assertTrue(hasattr(cm, "__aenter__") and hasattr(cm, "__aexit__"))
        asyncio.run(self._drain(cm))

    async def _drain(self, cm):
        async with cm as events:
            async for event in events:
                self.assertIsNotNone(event)

    def test_arun_stream_returns_result(self):
        result = asyncio.run(_agent().arun_stream("hello"))
        self.assertIsNotNone(result)
        self.assertTrue(hasattr(result, "output"))

    def test_arun_stream_accepts_input_schema(self):
        result = asyncio.run(_agent().arun_stream(InputSchema()))
        self.assertIsNotNone(result)

    def test_arun_stream_empty_stream_does_not_raise(self):
        """An empty event stream must return None, not raise UnboundLocalError."""
        agent = _agent()

        async def _empty(query, *, deps=None, **kwargs):
            if False:  # pragma: no cover - makes this an async generator with no yields
                yield None

        agent._arun_stream_events = _empty  # type: ignore[method-assign]
        result = asyncio.run(agent.arun_stream("hello"))
        self.assertIsNone(result)

    def _run_with_events(self, events, *, debug: bool = False) -> list[str]:
        agent = _agent(debug=debug)

        async def _fake_stream(query, *, deps=None, **kwargs):
            for ev in events:
                yield ev

        agent._arun_stream_events = _fake_stream  # type: ignore[method-assign]
        messages: list[str] = []
        sink_id = logger.add(lambda msg: messages.append(msg.record["message"]))
        try:
            asyncio.run(agent.arun_stream("hello"))
        finally:
            logger.remove(sink_id)
        return messages

    def test_arun_stream_thinking_none_delta_and_keeps_initial_text(self):
        events = [
            PartStartEvent(index=0, part=ThinkingPart(content="initial ")),
            PartDeltaEvent(
                index=0,
                delta=ThinkingPartDelta(content_delta=None, signature_delta="sig"),
            ),
            PartDeltaEvent(index=0, delta=ThinkingPartDelta(content_delta="thought")),
            PartEndEvent(index=0, part=ThinkingPart(content="initial thought")),
        ]
        messages = self._run_with_events(events)
        self.assertIn("[THINKING]\ninitial thought\n", messages)

    def test_arun_stream_tool_call_none_delta(self):
        events = [
            PartStartEvent(index=0, part=ToolCallPart(tool_name="t", args="")),
            PartDeltaEvent(
                index=0,
                delta=ToolCallPartDelta(tool_name_delta="t", args_delta=None),
            ),
            PartEndEvent(index=0, part=ToolCallPart(tool_name="t", args="")),
        ]
        messages = self._run_with_events(events, debug=True)
        self.assertIn("[TOOL CALL INVOKED]\nTool: t\n", messages)
        self.assertIn("[TOOL CALL ARGUMENTS] {}\n", messages)

    def test_arun_stream_tool_call_multiple_dict_deltas(self):
        events = [
            PartStartEvent(index=0, part=ToolCallPart(tool_name="t", args={})),
            PartDeltaEvent(index=0, delta=ToolCallPartDelta(args_delta={"a": 1})),
            PartDeltaEvent(index=0, delta=ToolCallPartDelta(args_delta={"b": 2})),
            PartEndEvent(
                index=0, part=ToolCallPart(tool_name="t", args={"a": 1, "b": 2})
            ),
        ]
        messages = self._run_with_events(events, debug=True)
        self.assertIn("[TOOL CALL INVOKED]\nTool: t\n", messages)
        arg_msgs = [m for m in messages if m.startswith("[TOOL CALL ARGUMENTS] ")]
        self.assertEqual(len(arg_msgs), 1)
        payload = arg_msgs[0].removeprefix("[TOOL CALL ARGUMENTS] ").strip()
        self.assertEqual(json.loads(payload), {"a": 1, "b": 2})

    def test_arun_stream_tool_call_with_no_deltas(self):
        events = [
            PartStartEvent(index=0, part=ToolCallPart(tool_name="t", args={"k": 1})),
            PartEndEvent(index=0, part=ToolCallPart(tool_name="t", args={"k": 1})),
        ]
        messages = self._run_with_events(events, debug=True)
        self.assertIn("[TOOL CALL INVOKED]\nTool: t\n", messages)
        self.assertIn('[TOOL CALL ARGUMENTS] {"k":1}\n', messages)

    def test_arun_stream_text_part_keeps_initial_text(self):
        events = [
            PartStartEvent(index=0, part=TextPart(content="hello ")),
            PartDeltaEvent(index=0, delta=TextPartDelta(content_delta="world")),
            PartEndEvent(index=0, part=TextPart(content="hello world")),
        ]
        messages = self._run_with_events(events)
        self.assertIn("[TEXT]\nhello world\n", messages)


if __name__ == "__main__":
    unittest.main()
