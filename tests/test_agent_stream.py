"""Offline regression tests for DLensBaseAgent.arun_stream on pydantic-ai v2.

The project declares pydantic-ai>=2. In v2, ``run_stream_events`` returns an async
context manager that yields an ``AgentRunResultEvent`` carrying the final result.
These tests use a ``TestModel`` so they run with no network, credentials, or a real
provider, and they fail on the pre-v2 streaming code path.
"""

import asyncio
import unittest

from pydantic_ai.models.test import TestModel

from dlens.agents._base import BaseAgentConfig, DLensBaseAgent, InputSchema


def _agent():
    return DLensBaseAgent(
        config=BaseAgentConfig(
            name="StreamTest",
            description="offline streaming regression",
            model=TestModel(),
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


if __name__ == "__main__":
    unittest.main()
