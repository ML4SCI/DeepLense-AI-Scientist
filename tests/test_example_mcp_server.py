"""Regression test for #54: the example MCP server must import on pydantic-ai v2."""

from pydantic_ai.mcp import MCPToolset


def test_example_mcp_server_builds_toolset():
    from dlens.tools import example_mcp_server

    assert isinstance(example_mcp_server.EXAMPLE_TOOLSET, MCPToolset)
