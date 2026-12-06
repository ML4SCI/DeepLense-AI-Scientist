"""Offline tests for RestClient secret redaction and mcp_rest_tool wrapper."""

from __future__ import annotations

import asyncio
import json
import logging

import pytest
import requests
from dlens.tools._mcp_wrapper import mcp_rest_tool
from dlens.tools._rest_client import RestClient
from mcp.server.fastmcp import FastMCP


@pytest.mark.parametrize(
    "param_name",
    ["api_key", "key", "token", "access_token", "password"],
)
def test_timeout_redacts_sensitive_params_and_url_query(caplog, param_name):
    client = RestClient()
    secret = "MY-SECRET-VALUE-123"

    def fake_get(*_args, **_kwargs):
        raise requests.Timeout("read timed out")

    client.session.get = fake_get
    with caplog.at_level(logging.ERROR, logger="dlens.tools._rest_client"):
        result = client.get_json(
            f"https://example.org/data?{param_name}={secret}&date=2024-01-01",
            params={param_name: secret, "date": "2024-01-01"},
        )

    assert result is None
    assert secret not in caplog.text
    assert "***" in caplog.text
    assert "2024-01-01" in caplog.text


@pytest.mark.parametrize(
    "param_name",
    ["api_key", "key", "token", "access_token", "password"],
)
def test_http_error_redacts_params_and_exception_url(caplog, param_name):
    client = RestClient()
    secret = "TOP-SECRET-KEY-999"

    class FakeResponse:
        status_code = 403
        text = f"forbidden for https://api.nasa.gov/planetary/apod?{param_name}={secret}"

        def raise_for_status(self):
            raise requests.HTTPError(
                f"403 Client Error: Forbidden for url: "
                f"https://api.nasa.gov/planetary/apod?{param_name}={secret}&date=2024-01-01",
                response=self,
            )

    client.session.get = lambda *_args, **_kwargs: FakeResponse()
    with caplog.at_level(logging.ERROR, logger="dlens.tools._rest_client"):
        result = client.get_json(
            "https://api.nasa.gov/planetary/apod",
            params={param_name: secret, "date": "2024-01-01"},
        )

    assert result is None
    assert secret not in caplog.text
    assert "***" in caplog.text


def test_post_json_redacts_body_and_returns_none_on_error(caplog):
    client = RestClient()
    secret = "POST-SECRET-PASS"

    def fake_post(*_args, **_kwargs):
        raise requests.Timeout("post timed out")

    client.session.post = fake_post
    with caplog.at_level(logging.ERROR, logger="dlens.tools._rest_client"):
        result = client.post_json(
            "https://example.org/auth",
            json_body={"password": secret, "user": "alice"},
        )

    assert result is None
    assert secret not in caplog.text
    assert "***" in caplog.text
    assert "alice" in caplog.text


def test_get_json_and_post_json_return_payload_on_success():
    client = RestClient()

    class OkResponse:
        def __init__(self, payload):
            self._payload = payload

        def raise_for_status(self):
            return None

        def json(self):
            return self._payload

    client.session.get = lambda *_a, **_kw: OkResponse({"ok": "get"})
    client.session.post = lambda *_a, **_kw: OkResponse({"ok": "post"})

    assert client.get_json("https://example.org/get") == {"ok": "get"}
    assert client.post_json("https://example.org/post", json_body={"a": 1}) == {"ok": "post"}


def test_mcp_rest_tool_success_none_and_exception():
    mcp = FastMCP("test")

    def ok_fn(q: str):
        return {"query": q}

    def none_fn():
        return None

    def fail_fn():
        raise RuntimeError("boom")

    ok_tool = mcp_rest_tool(mcp=mcp, name="ok_tool", rest_fn=ok_fn)
    none_tool = mcp_rest_tool(mcp=mcp, name="none_tool", rest_fn=none_fn, none_error="no data")
    fail_tool = mcp_rest_tool(mcp=mcp, name="fail_tool", rest_fn=fail_fn)

    ok_out = asyncio.run(ok_tool(q="lens"))
    assert json.loads(ok_out) == {"query": "lens"}

    assert asyncio.run(none_tool()) == {"error": "no data"}
    assert asyncio.run(fail_tool()) == {"error": "fail_tool failed: boom"}
