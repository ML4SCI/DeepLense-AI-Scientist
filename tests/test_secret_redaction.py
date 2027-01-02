"""Offline tests for secret redaction in REST client and MCP wrapper logs (#56)."""

from __future__ import annotations

import asyncio
import json
from unittest.mock import MagicMock

import pytest
import requests
from loguru import logger as loguru_logger
from mcp.server.fastmcp import FastMCP

from dlens.tools import _rest_client, mcp_rest_tool
from dlens.tools._rest_client import (
    REDACTED,
    RestClient,
    _redact_params,
    redact_secrets,
)

SECRET = "MY-SECRET-KEY"
URL = "https://api.nasa.gov/planetary/apod"


def _client_whose_get_raises(exc: Exception) -> RestClient:
    client = RestClient()
    client.session.get = MagicMock(side_effect=exc)  # type: ignore[method-assign]
    return client


def _http_error_response(url: str) -> MagicMock:
    resp = MagicMock(spec=requests.Response)
    resp.status_code = 403
    resp.text = "Forbidden"
    error = requests.HTTPError(f"403 Client Error: Forbidden for url: {url}")
    resp.raise_for_status.side_effect = error
    return resp


class TestRedactSecrets:
    @pytest.mark.parametrize(
        "name", ["api_key", "key", "token", "access_token", "password"]
    )
    def test_masks_each_sensitive_query_parameter(self, name: str) -> None:
        text = f"https://host/path?{name}={SECRET}&date=2024-01-01"
        assert redact_secrets(text) == (
            f"https://host/path?{name}={REDACTED}&date=2024-01-01"
        )

    def test_matching_is_case_insensitive(self) -> None:
        assert SECRET not in redact_secrets(f"https://host/?API_KEY={SECRET}")
        assert SECRET not in redact_secrets(f"https://host/?Access_Token={SECRET}")

    @pytest.mark.parametrize(
    "name",
    [
        "auth_token", "auth-token", "AUTH_TOKEN",
        "refresh_token", "refresh-token", "REFRESH_TOKEN",
        "id_token", "id-token", "ID_TOKEN",
        "x_api_key", "x-api-key", "X_API_KEY",
    ],
)
    def test_masks_new_sensitive_query_parameters(self, name: str) -> None:
        text = f"https://host/path?{name}={SECRET}&date=2024-01-01"
        assert redact_secrets(text) == (
            f"https://host/path?{name}={REDACTED}&date=2024-01-01"
        )

    def test_leaves_page_token_and_max_tokens_alone(self) -> None:
        text = "https://host/?page_token=abc&max_tokens=100&tokens=3"
        assert redact_secrets(text) == text

    def test_leaves_other_parameters_and_lookalike_names_alone(self) -> None:
        text = "https://host/?keyword=mars&monkey=1&query=key&page=2"
        assert redact_secrets(text) == text

    def test_masks_only_the_sensitive_values_in_a_multi_parameter_url(self) -> None:
        text = f"https://host/?a=1&api_key={SECRET}&b=2&token=t0k"
        assert redact_secrets(text) == (
            f"https://host/?a=1&api_key={REDACTED}&b=2&token={REDACTED}"
        )

    def test_masks_userinfo_in_a_url(self) -> None:
        masked = redact_secrets("https://alice:hunter2@example.com/data?x=1")
        assert masked == f"https://{REDACTED}@example.com/data?x=1"

    def test_masks_a_url_inside_exception_text(self) -> None:
        text = (
            "HTTPSConnectionPool(host='api.nasa.gov', port=443): Max retries "
            f"exceeded with url: /planetary/apod?api_key={SECRET}&date=1 (Caused by X)"
        )
        assert SECRET not in redact_secrets(text)

    def test_masks_a_password_that_contains_an_at_sign(self) -> None:
        masked = redact_secrets("https://alice:x@Zq9SECRET@h.example/p")
        assert masked == f"https://{REDACTED}@h.example/p"

    def test_an_at_sign_in_the_query_is_not_userinfo(self) -> None:
        assert redact_secrets("https://h?mail=a@b") == "https://h?mail=a@b"
        assert (
            redact_secrets("https://alice:SECRET@h?mail=a@b")
            == f"https://{REDACTED}@h?mail=a@b"
        )

    def test_text_without_secrets_is_unchanged(self) -> None:
        assert redact_secrets("read timed out") == "read timed out"
        assert redact_secrets("user@example.com wrote") == "user@example.com wrote"


class TestRedactParams:
    def test_masks_nested_values_without_mutating_the_original(self) -> None:
        original = {
            "api_key": SECRET,
            "date": "2024-01-01",
            "auth": {"Token": SECRET, "items": [{"password": SECRET}, "plain"]},
        }
        snapshot = json.loads(json.dumps(original))

        redacted = _redact_params(original)

        assert SECRET not in json.dumps(redacted)
        assert redacted["date"] == "2024-01-01"
        assert redacted["auth"]["items"][1] == "plain"
        assert original == snapshot

    def test_masks_secrets_inside_string_values(self) -> None:
        redacted = _redact_params({"callback": f"https://x/?token={SECRET}"})
        assert SECRET not in json.dumps(redacted)

    def test_non_container_values_pass_through(self) -> None:
        assert _redact_params(None) is None
        assert _redact_params(5) == 5
    @pytest.mark.parametrize(
            "name",
            [
                "auth_token", "auth-token", "AUTH_TOKEN",
                "refresh_token", "refresh-token", "REFRESH_TOKEN",
                "id_token", "id-token", "ID_TOKEN",
                "x_api_key", "x-api-key", "X_API_KEY",
            ],
        )
    def test_masks_new_sensitive_params(self, name: str) -> None:
        assert _redact_params({name: SECRET}) == {name: REDACTED}

    def test_leaves_page_token_and_max_tokens_params_alone(self) -> None:
        params = {"page_token": "abc", "max_tokens": 100}
        assert _redact_params(params) == params
    


class TestRestClientErrorLogging:
    def test_timeout_does_not_log_the_api_key(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        client = _client_whose_get_raises(requests.Timeout("read timed out"))

        with caplog.at_level("ERROR"):
            result = client.get_json(
                URL, params={"api_key": SECRET, "date": "2024-01-01"}
            )

        assert result is None
        assert SECRET not in caplog.text
        assert REDACTED in caplog.text
        assert "2024-01-01" in caplog.text

    def test_http_error_masks_the_key_in_params_and_in_the_url(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        client = RestClient()
        resp = _http_error_response(f"{URL}?api_key={SECRET}&date=2024-01-01")
        client.session.get = MagicMock(return_value=resp)  # type: ignore[method-assign]

        with caplog.at_level("ERROR"):
            result = client.get_json(
                URL, params={"api_key": SECRET, "date": "2024-01-01"}
            )

        assert result is None
        assert SECRET not in caplog.text
        assert caplog.text.count(REDACTED) >= 2

    def test_credentials_in_the_url_are_not_logged(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        client = _client_whose_get_raises(requests.Timeout("read timed out"))

        with caplog.at_level("ERROR"):
            client.get_json("https://alice:hunter2@example.com/data")

        assert "hunter2" not in caplog.text
        assert "alice" not in caplog.text

    def test_response_body_secret_is_masked(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        client = RestClient()
        resp = _http_error_response(URL)
        resp.text = f"invalid key: ?api_key={SECRET}"
        client.session.get = MagicMock(return_value=resp)  # type: ignore[method-assign]

        with caplog.at_level("ERROR"):
            client.get_json(URL)

        assert SECRET not in caplog.text

    def test_unexpected_error_traceback_is_masked(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        client = _client_whose_get_raises(RuntimeError(f"boom {URL}?token={SECRET}"))

        with caplog.at_level("ERROR"):
            result = client.get_json(URL)

        assert result is None
        assert SECRET not in caplog.text
        assert "RuntimeError" in caplog.text

    def test_post_error_masks_the_json_body(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        client = RestClient()
        client.session.post = MagicMock(  # type: ignore[method-assign]
            side_effect=requests.Timeout("read timed out")
        )

        with caplog.at_level("ERROR"):
            result = client.post_json(URL, json_body={"password": SECRET, "user": "a"})

        assert result is None
        assert SECRET not in caplog.text

    def test_params_given_as_a_list_of_pairs_are_masked(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        client = _client_whose_get_raises(requests.Timeout("read timed out"))

        with caplog.at_level("ERROR"):
            client.get_json(URL, params=[("api_key", SECRET)])  # type: ignore[arg-type]

        assert SECRET not in caplog.text
        assert REDACTED in caplog.text

    def test_the_request_still_receives_the_real_params(self) -> None:
        client = _client_whose_get_raises(requests.Timeout("read timed out"))
        params = {"api_key": SECRET}

        client.get_json(URL, params=params)

        client.session.get.assert_called_once_with(
            URL, params={"api_key": SECRET}, timeout=10
        )
        assert params == {"api_key": SECRET}

    def test_nasa_apod_repro_from_the_issue(
        self, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
    ) -> None:
        from dlens.tools.example_rest_tools import get_nasa_apod

        monkeypatch.setenv("NASA_API_KEY", SECRET)
        monkeypatch.setattr(
            _rest_client._default_client.session,
            "get",
            MagicMock(side_effect=requests.Timeout("read timed out")),
        )

        with caplog.at_level("ERROR"):
            assert get_nasa_apod(date="2024-01-01") is None

        assert SECRET not in caplog.text


class TestErrorReturnValues:
    def test_get_json_returns_none_on_error(self) -> None:
        client = _client_whose_get_raises(requests.ConnectionError("down"))
        assert client.get_json(URL) is None

    def test_post_json_returns_none_on_error(self) -> None:
        client = RestClient()
        client.session.post = MagicMock(  # type: ignore[method-assign]
            side_effect=requests.ConnectionError("down")
        )
        assert client.post_json(URL, json_body={}) is None


def _call(mcp: FastMCP, tool_name: str, arguments: dict):
    result = asyncio.run(mcp.call_tool(tool_name, arguments))
    content = result[0] if isinstance(result, tuple) else result
    return content[0].text


class TestMcpRestToolErrors:
    def test_successful_call_returns_json(self) -> None:
        mcp = FastMCP("test")
        mcp_rest_tool(mcp=mcp, name="ok", rest_fn=lambda: {"a": 1})

        assert json.loads(_call(mcp, "ok", {})) == {"a": 1}

    def test_none_result_returns_the_none_error(self) -> None:
        mcp = FastMCP("test")
        mcp_rest_tool(mcp=mcp, name="none", rest_fn=lambda: None, none_error="no data")

        assert json.loads(_call(mcp, "none", {})) == {"error": "no data"}

    def test_exception_text_and_log_do_not_leak_the_key(self) -> None:
        def failing() -> dict:
            raise requests.HTTPError(
                f"403 Client Error for url: {URL}?api_key={SECRET}"
            )

        logs: list[str] = []
        sink_id = loguru_logger.add(logs.append, level="ERROR")
        try:
            mcp = FastMCP("test")
            mcp_rest_tool(mcp=mcp, name="failing", rest_fn=failing)
            text = _call(mcp, "failing", {})
        finally:
            loguru_logger.remove(sink_id)

        assert json.loads(text)["error"].startswith("failing failed: ")
        assert SECRET not in text
        assert REDACTED in text
        assert logs
        assert SECRET not in "".join(logs)
