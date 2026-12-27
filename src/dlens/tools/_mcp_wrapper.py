"""
A generalizable REST -> FastMCP wrapper.

# Your REST functions are synchronous (blocking), but Pydantic AI expects async functions for MCP tools, so we need to wrap the original function in an async function and run it in a thread to avoid blocking the agent loop.

Adds:
- Sync → async bridging
- JSON-safe output handling
- Uniform error handling
- Signature copying

Assumptions:
- Your REST functions return Optional[Dict[str, Any]] (None on failure).
- You want MCP tools to return JSON strings (pretty) or an error dict.
"""

from __future__ import annotations

import json
import inspect
import asyncio
import functools
import traceback
from typing import Any, Callable, Optional
from mcp.server.fastmcp import FastMCP
from loguru import logger

from dlens.tools._rest_client import redact_secrets


def _safe_json_dumps(obj: Any, *, indent: int = 2) -> str:
    """JSON dump with a couple of safe defaults for tool outputs."""
    return json.dumps(obj, indent=indent, ensure_ascii=False, default=str)


def _globals_of(rest_fn: Callable) -> dict:
    """The namespace a callable's own annotations were written against."""
    target = rest_fn
    while isinstance(target, functools.partial):
        target = target.func
    target = inspect.unwrap(target)

    globals_dict = getattr(target, "__globals__", None)
    if globals_dict is not None:
        return globals_dict
    if not isinstance(target, type):
        call = getattr(target, "__call__", None)
        if call is not None:
            return getattr(inspect.unwrap(call), "__globals__", {})
    return {}


def _signature_per_parameter(rest_fn: Callable) -> inspect.Signature:
    """The signature with each annotation resolved on its own, Any where it will not.

    Resolving the whole mapping at once loses every annotation when one name is
    unresolvable, so each parameter is evaluated separately and only the ones that
    fail become Any.
    """
    sig = inspect.signature(rest_fn)
    namespace = _globals_of(rest_fn)
    parameters = []

    for parameter in sig.parameters.values():
        annotation = parameter.annotation
        if isinstance(annotation, str):
            try:
                annotation = eval(annotation, namespace)  # noqa: S307
            except Exception:
                annotation = Any
        parameters.append(parameter.replace(annotation=annotation))

    return sig.replace(parameters=parameters)


def mcp_rest_tool(
    *,
    mcp: FastMCP,
    name: str,
    rest_fn: Callable[..., Any],
    doc: Optional[str] = None,
    indent: int = 2,
    none_error: str = "Request failed",
    wrap_exceptions: bool = True,
) -> Callable[..., Any]:
    tool_doc = doc or (rest_fn.__doc__ or "")

    # handler function to wrap the original function and return the result in a JSON string.
    # Async and error handling.
    async def _handler(*args: Any, **kwargs: Any) -> Any:
        try:
            if inspect.iscoroutinefunction(rest_fn) or inspect.iscoroutinefunction(
                getattr(rest_fn, "__call__", None)
            ):
                result = await rest_fn(*args, **kwargs)
            else:
                result = await asyncio.to_thread(rest_fn, *args, **kwargs)
            if inspect.isawaitable(result):
                result = await result

            if result is None:
                return {"error": none_error}

            if isinstance(result, (dict, list)):
                return _safe_json_dumps(result, indent=indent)

            return _safe_json_dumps(result, indent=indent)

        except Exception as e:
            if not wrap_exceptions:
                raise
            logger.error(
                "Tool {} failed calling {}\n{}",
                name,
                getattr(rest_fn, "__name__", str(rest_fn)),
                redact_secrets(traceback.format_exc()),
            )
            return {"error": f"{name} failed: {redact_secrets(str(e))}"}

    _handler.__name__ = name
    _handler.__doc__ = tool_doc

    # Signature copying to make the generic wrapper look like the original function to the Pydantic AI model.
    try:
        sig = inspect.signature(rest_fn, eval_str=True)
    except Exception as e:
        logger.warning(f"Resolving annotations one at a time for tool {name}: {e}")
        sig = _signature_per_parameter(rest_fn)
    _handler.__signature__ = sig.replace(return_annotation=Any)

    return mcp.tool(name)(_handler)
