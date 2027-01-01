"""Offline tests for mcp_rest_tool (#117): signature copying, async path,
wrap_exceptions=False, and the tool's name and description."""

import asyncio
import functools
import json

import pytest
from mcp.server.fastmcp import FastMCP
from mcp.server.fastmcp.exceptions import ToolError

from dlens.tools import mcp_rest_tool
from dlens.tools._rest_client import make_api_request


def get_planet(name: str, moons: bool = False) -> dict:
    """Look up a planet."""
    return {"name": name, "moons": moons}


def _only_tool(mcp):
    (tool,) = asyncio.run(mcp.list_tools())
    return tool


def _call(mcp, tool_name, arguments):
    result = asyncio.run(mcp.call_tool(tool_name, arguments))
    content = result[0] if isinstance(result, tuple) else result
    return content[0].text


def test_input_schema_matches_rest_fn_signature():
    mcp = FastMCP("test")
    mcp_rest_tool(mcp=mcp, name="get_planet", rest_fn=get_planet)

    schema = _only_tool(mcp).inputSchema

    assert set(schema["properties"]) == {"name", "moons"}
    assert schema["properties"]["name"]["type"] == "string"
    assert schema["properties"]["moons"]["type"] == "boolean"
    assert schema["properties"]["moons"]["default"] is False
    assert schema["required"] == ["name"]


def test_async_rest_fn_is_awaited():
    async def get_planet_async(name: str) -> dict:
        return {"name": name}

    mcp = FastMCP("test")
    mcp_rest_tool(mcp=mcp, name="get_planet_async", rest_fn=get_planet_async)

    text = _call(mcp, "get_planet_async", {"name": "mars"})

    assert json.loads(text) == {"name": "mars"}


def test_wrap_exceptions_false_lets_the_error_propagate():
    def broken(name: str) -> dict:
        raise ValueError("server down")

    mcp = FastMCP("test")
    mcp_rest_tool(mcp=mcp, name="broken", rest_fn=broken, wrap_exceptions=False)

    with pytest.raises(ToolError, match="server down"):
        asyncio.run(mcp.call_tool("broken", {"name": "mars"}))


def test_name_and_doc_set_the_tool_name_and_description():
    mcp = FastMCP("test")
    mcp_rest_tool(
        mcp=mcp, name="planet_lookup", rest_fn=get_planet, doc="Find a planet."
    )

    tool = _only_tool(mcp)

    assert tool.name == "planet_lookup"
    assert tool.description == "Find a planet."


def test_description_falls_back_to_the_docstring():
    mcp = FastMCP("test")
    mcp_rest_tool(mcp=mcp, name="get_planet", rest_fn=get_planet)

    assert _only_tool(mcp).description == "Look up a planet."


def test_partial_rest_fn_resolves_string_annotations():
    mcp = FastMCP("test")
    bound = functools.partial(make_api_request, timeout=5)
    mcp_rest_tool(mcp=mcp, name="api_call", rest_fn=bound)

    schema = _only_tool(mcp).inputSchema

    assert set(schema["properties"]) == {"url", "params", "timeout"}
    assert schema["properties"]["url"]["type"] == "string"
    assert schema["properties"]["timeout"]["default"] == 5
    assert schema["required"] == ["url", "params"]


def test_unresolvable_annotation_keeps_the_rest_fn_parameters():
    def get_moon(name: "Planet", craters: bool = False) -> dict:  # noqa: F821
        """Look up a moon."""
        return {"name": name, "craters": craters}

    mcp = FastMCP("test")
    mcp_rest_tool(mcp=mcp, name="get_moon", rest_fn=get_moon)

    schema = _only_tool(mcp).inputSchema

    assert set(schema["properties"]) == {"name", "craters"}
    assert schema["properties"]["craters"]["type"] == "boolean"
    assert schema["required"] == ["name"]
    assert json.loads(_call(mcp, "get_moon", {"name": "io"})) == {
        "name": "io",
        "craters": False,
    }


def _postponed_module(source: str) -> dict:
    """A namespace compiled with postponed annotations, so every annotation is a string."""
    namespace: dict = {}
    exec(
        compile("from __future__ import annotations\n" + source, "<fixture>", "exec"),
        namespace,
    )

    return namespace


def test_resolvable_annotations_keep_their_type_beside_an_unresolvable_one():
    namespace = _postponed_module(
        "def lookup(name: Planet, limit: int = 3) -> dict:\n"
        "    'Look something up.'\n"
        "    return {'name': name, 'limit': limit}\n"
    )

    mcp = FastMCP("test")
    mcp_rest_tool(mcp=mcp, name="lookup", rest_fn=namespace["lookup"])

    schema = _only_tool(mcp).inputSchema

    assert schema["properties"]["limit"]["type"] == "integer"
    assert "type" not in schema["properties"]["name"]
    assert json.loads(_call(mcp, "lookup", {"name": "mars", "limit": 2})) == {
        "name": "mars",
        "limit": 2,
    }


def test_partial_annotations_resolve_against_the_wrapped_function():
    namespace = _postponed_module(
        "def lookup(client: Planet, name: str, limit: int = 3) -> dict:\n"
        "    'Look something up.'\n"
        "    return {'name': name, 'limit': limit}\n"
    )

    mcp = FastMCP("test")
    mcp_rest_tool(
        mcp=mcp,
        name="lookup",
        rest_fn=functools.partial(namespace["lookup"], client=None),
    )

    schema = _only_tool(mcp).inputSchema

    assert schema["properties"]["limit"]["type"] == "integer"
    assert schema["properties"]["name"]["type"] == "string"


def test_callable_object_annotations_resolve_against_call_method():
    from pathlib import Path

    namespace = _postponed_module(
        "from pathlib import Path\n"
        "class Lookup:\n"
        "    def __init__(self):\n"
        "        self.seen = None\n"
        "    def __call__(self, client: Planet, path: Path, limit: int = 3) -> dict:\n"
        "        self.seen = path\n"
        "        return {'is_path': isinstance(path, Path), 'limit': limit}\n"
    )
    tool_obj = namespace["Lookup"]()

    mcp = FastMCP("test")
    mcp_rest_tool(mcp=mcp, name="lookup", rest_fn=tool_obj)

    schema = _only_tool(mcp).inputSchema

    assert "type" not in schema["properties"]["client"]
    assert schema["properties"]["path"]["type"] == "string"
    assert schema["properties"]["limit"]["type"] == "integer"
    assert json.loads(
        _call(mcp, "lookup", {"client": None, "path": "/data/x", "limit": 2})
    ) == {"is_path": True, "limit": 2}
    assert isinstance(tool_obj.seen, Path)
    assert tool_obj.seen == Path("/data/x")


def test_partial_and_decorated_callable_object_annotations_resolve():
    from pathlib import Path

    def passthrough(fn):
        @functools.wraps(fn)
        def wrapper(*args, **kwargs):
            return fn(*args, **kwargs)

        return wrapper

    source = (
        "from pathlib import Path\n"
        "class Lookup:\n"
        "    def __init__(self):\n"
        "        self.seen = None\n"
        "    def __call__(self, client: Planet, path: Path, limit: int = 3) -> dict:\n"
        "        self.seen = path\n"
        "        return {'is_path': isinstance(path, Path), 'limit': limit}\n"
    )

    partial_obj = _postponed_module(source)["Lookup"]()
    mcp_partial = FastMCP("test")
    mcp_rest_tool(
        mcp=mcp_partial,
        name="lookup_partial",
        rest_fn=functools.partial(partial_obj, client=None),
    )

    partial_schema = _only_tool(mcp_partial).inputSchema
    assert partial_schema["properties"]["path"]["type"] == "string"
    assert partial_schema["properties"]["limit"]["type"] == "integer"
    assert json.loads(
        _call(mcp_partial, "lookup_partial", {"path": "/data/x", "limit": 4})
    ) == {"is_path": True, "limit": 4}
    assert isinstance(partial_obj.seen, Path)
    assert partial_obj.seen == Path("/data/x")

    decorated_cls = _postponed_module(source)["Lookup"]
    decorated_cls.__call__ = passthrough(decorated_cls.__call__)
    decorated_obj = decorated_cls()
    mcp_decorated = FastMCP("test")
    mcp_rest_tool(mcp=mcp_decorated, name="lookup_decorated", rest_fn=decorated_obj)

    decorated_schema = _only_tool(mcp_decorated).inputSchema
    assert "type" not in decorated_schema["properties"]["client"]
    assert decorated_schema["properties"]["path"]["type"] == "string"
    assert decorated_schema["properties"]["limit"]["type"] == "integer"
    assert json.loads(
        _call(mcp_decorated, "lookup_decorated", {"client": None, "path": "/data/x"})
    ) == {"is_path": True, "limit": 3}
    assert isinstance(decorated_obj.seen, Path)
    assert decorated_obj.seen == Path("/data/x")


def test_builtin_callable_can_still_be_registered():
    mcp = FastMCP("test")
    mcp_rest_tool(mcp=mcp, name="length", rest_fn=len)

    assert _only_tool(mcp).name == "length"


def test_a_callable_without_a_signature_is_not_registered():
    mcp = FastMCP("test")

    with pytest.raises(ValueError):
        mcp_rest_tool(mcp=mcp, name="make_range", rest_fn=range)


def test_async_callable_object_is_awaited():
    import asyncio
    import warnings

    class AsyncClient:
        async def __call__(self, x: int) -> dict:
            return {"ok": x}

    mcp = FastMCP("test")
    handler = mcp_rest_tool(mcp=mcp, name="async_obj", rest_fn=AsyncClient())
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        out = asyncio.run(handler(x=3))
    assert '"ok": 3' in out
    assert not any("was never awaited" in str(w.message) for w in caught)


def test_sync_wrapped_async_fn_is_awaited():
    import asyncio
    import warnings

    def passthrough(fn):
        @functools.wraps(fn)
        def wrapper(*args, **kwargs):
            return fn(*args, **kwargs)

        return wrapper

    @passthrough
    async def fetch(x: int) -> dict:
        return {"ok": x}

    mcp = FastMCP("test")
    handler = mcp_rest_tool(mcp=mcp, name="wrapped_async", rest_fn=fetch)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        out = asyncio.run(handler(x=7))
    assert '"ok": 7' in out
    assert not any("was never awaited" in str(w.message) for w in caught)
