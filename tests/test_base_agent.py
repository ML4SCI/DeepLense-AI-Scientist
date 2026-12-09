"""Regression tests for DLensBaseAgent.__getattr__ (#74).

Before `__init__` assigns `_agent`, attribute forwarding must raise AttributeError
instead of recursing. These tests use a ``TestModel``, so they run offline.
"""

import copy
import unittest

from pydantic_ai.models.test import TestModel

from dlens.agents._base import BaseAgentConfig, DLensBaseAgent


def _config():
    return BaseAgentConfig(
        name="GetattrTest", description="offline getattr regression", model=TestModel()
    )


def _agent():
    return DLensBaseAgent(config=_config())


class BaseAgentGetattrTests(unittest.TestCase):
    def test_copy_shares_the_underlying_agent(self):
        agent = _agent()

        copied = copy.copy(agent)

        self.assertIsNot(copied, agent)
        self.assertIs(copied._agent, agent._agent)
        self.assertIs(copied.config, agent.config)

    def test_attribute_read_before_init_raises_attribute_error(self):
        class EarlyRead(DLensBaseAgent):
            def __init__(self, **kwargs):
                _ = self.strict  # read before super().__init__() sets _agent
                super().__init__(**kwargs)

        with self.assertRaises(AttributeError) as ctx:
            EarlyRead(config=_config())
        self.assertIn("strict", str(ctx.exception))

    def test_getattr_on_uninitialized_instance_raises_attribute_error(self):
        bare = DLensBaseAgent.__new__(DLensBaseAgent)

        self.assertFalse(hasattr(bare, "_agent"))
        self.assertFalse(hasattr(bare, "tools"))

    def test_built_agent_still_forwards_to_the_pydantic_ai_agent(self):
        agent = _agent()
        marker = object()
        agent._agent.forwarding_marker = marker

        self.assertIs(agent.forwarding_marker, marker)
        with self.assertRaises(AttributeError):
            _ = agent.does_not_exist


if __name__ == "__main__":
    unittest.main()
