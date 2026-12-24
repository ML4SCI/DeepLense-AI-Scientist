"""Offline unit tests for src/dlens/tools/_rest_client.py."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import FrozenInstanceError
from datetime import datetime, timedelta, timezone
from email.utils import format_datetime
from http.server import BaseHTTPRequestHandler, HTTPServer
import math
import threading
from unittest.mock import MagicMock

import numpy as np
import pytest
import requests

from dlens.tools import _rest_client as rest_client_mod
from dlens.tools._rest_client import (
    RestClient,
    RestClientConfig,
    get_api_key,
    make_api_post_request,
    make_api_request,
)


def _mock_ok_response(json_data: dict | None = None) -> MagicMock:
    resp = MagicMock(spec=requests.Response)
    resp.status_code = 200
    resp.raise_for_status.return_value = None
    resp.json.return_value = json_data if json_data is not None else {}
    return resp


class TestGetApiKey:
    def test_returns_env_value_when_set(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("DLENS_TEST_API_KEY", "secret-123")
        assert get_api_key("DLENS_TEST_API_KEY", fallback_key="fallback") == "secret-123"

    def test_uses_fallback_when_missing_or_empty(
        self, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
    ) -> None:
        monkeypatch.setenv("DLENS_TEST_API_KEY", "")
        with caplog.at_level("WARNING"):
            result = get_api_key("DLENS_TEST_API_KEY", fallback_key="fallback-val")
        assert result == "fallback-val"
        assert "DLENS_TEST_API_KEY" in caplog.text

    def test_raises_environment_error_when_missing_without_fallback(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.delenv("DLENS_MISSING_KEY", raising=False)
        with pytest.raises(EnvironmentError, match="DLENS_MISSING_KEY"):
            get_api_key("DLENS_MISSING_KEY")


class TestRestClientConfigAndSession:
    def test_config_is_frozen(self) -> None:
        cfg = RestClientConfig()
        with pytest.raises(FrozenInstanceError):
            cfg.timeout_s = 30  # type: ignore[misc]

    def test_post_is_not_retried_by_default(self) -> None:
        client = RestClient(RestClientConfig())
        adapter = client.session.get_adapter("https://example.com")

        assert adapter.max_retries.is_retry("POST", 503) is False

    def test_get_is_retried_by_default(self) -> None:
        client = RestClient(RestClientConfig())
        adapter = client.session.get_adapter("https://example.com")

        assert adapter.max_retries.is_retry("GET", 503) is True

    def test_post_retry_can_be_enabled_explicitly(self) -> None:
        client = RestClient(RestClientConfig(retry_methods=("GET", "POST")))
        adapter = client.session.get_adapter("https://example.com")

        assert adapter.max_retries.is_retry("POST", 503) is True

    def test_session_applies_user_agent_and_retry_policy(self) -> None:
        cfg = RestClientConfig(
            retries_total=5,
            retries_backoff_factor=0.25,
            retry_statuses=(502, 503),
            retry_methods=("get", "post"),
            user_agent="dlens-test-agent/0.1",
        )
        client = RestClient(cfg)
        assert client.session.headers["User-Agent"] == "dlens-test-agent/0.1"

        https_adapter = client.session.get_adapter("https://example.com")
        http_adapter = client.session.get_adapter("http://example.com")
        assert https_adapter is http_adapter
        retry = https_adapter.max_retries
        assert retry.total == 5
        assert retry.backoff_factor == 0.25
        assert set(retry.status_forcelist) == {502, 503}
        assert retry.allowed_methods == {"GET", "POST"}
        assert retry.raise_on_status is False
        assert retry.respect_retry_after_header is True


class TestRestClientGetJson:
    def test_get_json_success_forwards_params_and_default_timeout(self) -> None:
        client = RestClient(RestClientConfig(timeout_s=15))
        mock_get = MagicMock(return_value=_mock_ok_response({"ok": True}))
        client.session.get = mock_get  # type: ignore[method-assign]

        result = client.get_json("https://api.example.com/items", params={"limit": 5})
        assert result == {"ok": True}
        mock_get.assert_called_once_with(
            "https://api.example.com/items",
            params={"limit": 5},
            timeout=15,
        )

    def test_get_json_timeout_override(self) -> None:
        client = RestClient(RestClientConfig(timeout_s=15))
        mock_get = MagicMock(return_value=_mock_ok_response({"status": "ok"}))
        client.session.get = mock_get  # type: ignore[method-assign]

        result = client.get_json("https://api.example.com/ping", timeout_s=3)
        assert result == {"status": "ok"}
        mock_get.assert_called_once_with(
            "https://api.example.com/ping",
            params={},
            timeout=3,
        )


class TestRestClientPostJson:
    def test_post_json_success_forwards_defaults(self) -> None:
        client = RestClient(RestClientConfig(timeout_s=12))
        mock_post = MagicMock(return_value=_mock_ok_response({"ok": True}))
        client.session.post = mock_post  # type: ignore[method-assign]

        result = client.post_json("https://api.example.com/jobs")
        assert result == {"ok": True}
        mock_post.assert_called_once_with(
            "https://api.example.com/jobs",
            json=None,
            headers=None,
            timeout=12,
        )

    def test_post_json_success_forwards_body_headers_and_timeout(self) -> None:
        client = RestClient(RestClientConfig(timeout_s=12))
        mock_post = MagicMock(return_value=_mock_ok_response({"created": 1}))
        client.session.post = mock_post  # type: ignore[method-assign]

        result = client.post_json(
            "https://api.example.com/jobs",
            json_body={"model": "resnet18"},
            headers={"Authorization": "Bearer tok"},
            timeout_s=25,
        )
        assert result == {"created": 1}
        mock_post.assert_called_once_with(
            "https://api.example.com/jobs",
            json={"model": "resnet18"},
            headers={"Authorization": "Bearer tok"},
            timeout=25,
        )


class TestConvenienceWrappers:
    def test_make_api_request_delegates_to_default_client(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        mock_get_json = MagicMock(return_value={"items": [1, 2]})
        monkeypatch.setattr(rest_client_mod._default_client, "get_json", mock_get_json)

        out = make_api_request("https://api.example.com/v1", {"q": "lens"}, timeout=7)
        assert out == {"items": [1, 2]}
        mock_get_json.assert_called_once_with(
            "https://api.example.com/v1", params={"q": "lens"}, timeout_s=7
        )

    def test_make_api_post_request_delegates_to_default_client(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        mock_post_json = MagicMock(return_value={"id": 42})
        monkeypatch.setattr(rest_client_mod._default_client, "post_json", mock_post_json)

        out = make_api_post_request(
            "https://api.example.com/v1",
            {"name": "sim"},
            headers={"X-Test": "1"},
            timeout=9,
        )
        assert out == {"id": 42}
        mock_post_json.assert_called_once_with(
            "https://api.example.com/v1",
            json_body={"name": "sim"},
            headers={"X-Test": "1"},
            timeout_s=9,
        )


class TestRestClientTimeoutValidationAndErrors:
    @pytest.mark.parametrize("bad_timeout", [-1, -5, 0, math.nan, math.inf, True])
    def test_config_rejects_invalid_timeout_s(self, bad_timeout: object) -> None:
        with pytest.raises(ValueError):
            RestClientConfig(timeout_s=bad_timeout)  # type: ignore[arg-type]

    @pytest.mark.parametrize("valid_timeout", [1, 0.5, 10])
    def test_config_accepts_positive_finite_timeout_s(
        self, valid_timeout: int | float
    ) -> None:
        cfg = RestClientConfig(timeout_s=valid_timeout)
        assert cfg.timeout_s == valid_timeout

    @pytest.mark.parametrize("bad_timeout", [-1, -5, 0, math.nan, math.inf, True])
    def test_get_json_rejects_invalid_timeout_override_without_calling_session(
        self, bad_timeout: object
    ) -> None:
        client = RestClient(RestClientConfig(timeout_s=10))
        mock_get = MagicMock()
        client.session.get = mock_get  # type: ignore[method-assign]

        with pytest.raises(ValueError):
            client.get_json("https://api.example.com/items", timeout_s=bad_timeout)  # type: ignore[arg-type]
        mock_get.assert_not_called()

    @pytest.mark.parametrize("bad_timeout", [-1, -5, 0, math.nan, math.inf, True])
    def test_post_json_rejects_invalid_timeout_override_without_calling_session(
        self, bad_timeout: object
    ) -> None:
        client = RestClient(RestClientConfig(timeout_s=10))
        mock_post = MagicMock()
        client.session.post = mock_post  # type: ignore[method-assign]

        with pytest.raises(ValueError):
            client.post_json(
                "https://api.example.com/jobs",
                json_body={"a": 1},
                timeout_s=bad_timeout,  # type: ignore[arg-type]
            )
        mock_post.assert_not_called()

    def test_get_json_float_timeout_and_none_fallback(self) -> None:
        client = RestClient(RestClientConfig(timeout_s=15))
        mock_get = MagicMock(return_value=_mock_ok_response({"ok": True}))
        client.session.get = mock_get  # type: ignore[method-assign]

        assert client.get_json("https://api.example.com/items", timeout_s=0.5) == {
            "ok": True
        }
        assert mock_get.call_args.kwargs["timeout"] == 0.5

        assert client.get_json("https://api.example.com/items", timeout_s=None) == {
            "ok": True
        }
        assert mock_get.call_args.kwargs["timeout"] == 15

    def test_missing_schema_logs_invalid_request_not_invalid_json(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        client = RestClient()
        with caplog.at_level("ERROR", logger="dlens.tools._rest_client"):
            result = client.get_json("not-a-url")

        assert result is None
        messages = [rec.getMessage() for rec in caplog.records]
        assert any("Invalid request" in msg for msg in messages)
        assert not any("Invalid JSON response" in msg for msg in messages)

    def test_json_decode_error_logs_invalid_json_response(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        resp = requests.Response()
        resp.status_code = 200
        resp._content = b"<html>not json</html>"
        client = RestClient()
        client.session.get = MagicMock(return_value=resp)  # type: ignore[method-assign]

        with caplog.at_level("ERROR", logger="dlens.tools._rest_client"):
            result = client.get_json("https://api.example.com/malformed")

        assert result is None
        assert any(
            "Invalid JSON response" in rec.getMessage() for rec in caplog.records
        )

    def test_numpy_timeout_reaches_requests_as_a_float(self) -> None:
        # socket.settimeout rejects np.float32, so requests must get the validated float.
        client = RestClient(RestClientConfig(timeout_s=np.float32(2.0)))
        mock_get = MagicMock(return_value=_mock_ok_response({"ok": True}))
        client.session.get = mock_get  # type: ignore[method-assign]

        client.get_json("https://api.example.com/items")
        client.get_json("https://api.example.com/items", timeout_s=np.float32(0.5))
        timeouts = [call.kwargs["timeout"] for call in mock_get.call_args_list]
        assert timeouts == [2.0, 0.5]
        assert all(type(t) is float for t in timeouts)


class _RetryServer:
    """Local server that replays (status, Retry-After) pairs, repeating the last."""

    def __init__(self) -> None:
        self.responses: list[tuple[int, str | None]] = []
        self.requests = 0
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def do_GET(self) -> None:
                index = min(outer.requests, len(outer.responses) - 1)
                status, retry_after = outer.responses[index]
                outer.requests += 1
                self.send_response(status)
                if retry_after is not None:
                    self.send_header("Retry-After", retry_after)
                self.send_header("Content-Length", "0")
                self.end_headers()

            def log_message(self, *args: object) -> None:
                pass

        self.httpd = HTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.httpd.server_port}/"


@pytest.fixture
def retry_server(monkeypatch: pytest.MonkeyPatch) -> Iterator[_RetryServer]:
    monkeypatch.setenv("NO_PROXY", "127.0.0.1")
    server = _RetryServer()
    thread = threading.Thread(target=server.httpd.serve_forever, daemon=True)
    thread.start()
    yield server
    server.httpd.shutdown()
    server.httpd.server_close()
    thread.join()


@pytest.fixture
def sleeps(monkeypatch: pytest.MonkeyPatch) -> list[float]:
    """Record urllib3's waits between retries instead of sleeping."""
    recorded: list[float] = []
    monkeypatch.setattr("urllib3.util.retry.time.sleep", recorded.append)
    return recorded


class TestRetryAfterLimit:
    """Retry-After must not block a call for longer than max_retry_after_s (#852)."""

    @pytest.mark.parametrize("status", [413, 429, 500, 503])
    def test_long_retry_after_is_not_retried(
        self,
        status: int,
        retry_server: _RetryServer,
        sleeps: list[float],
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        retry_server.responses = [(status, "3600")]
        with caplog.at_level("ERROR", logger="dlens.tools._rest_client"):
            assert RestClient().get_json(retry_server.url) is None

        assert retry_server.requests == 1
        assert sleeps == []
        assert f"HTTP error {status}" in caplog.text

    def test_long_http_date_is_not_retried(
        self, retry_server: _RetryServer, sleeps: list[float]
    ) -> None:
        later = datetime.now(timezone.utc) + timedelta(hours=2)
        retry_server.responses = [(429, format_datetime(later, usegmt=True))]
        assert RestClient().get_json(retry_server.url) is None

        assert retry_server.requests == 1
        assert sleeps == []

    @pytest.mark.parametrize("seconds", [2, 10])
    def test_retry_after_up_to_the_limit_is_respected(
        self, seconds: int, retry_server: _RetryServer, sleeps: list[float]
    ) -> None:
        retry_server.responses = [(429, str(seconds))]
        assert RestClient().get_json(retry_server.url) is None

        assert retry_server.requests == 4
        assert sleeps == [seconds] * 3

    @pytest.mark.parametrize(
        ("retry_after", "expected_sleeps"), [("5", [5, 5, 5]), ("6", [])]
    )
    def test_custom_limit_is_used(
        self,
        retry_after: str,
        expected_sleeps: list[float],
        retry_server: _RetryServer,
        sleeps: list[float],
    ) -> None:
        retry_server.responses = [(429, retry_after)]
        client = RestClient(RestClientConfig(max_retry_after_s=5))
        assert client.get_json(retry_server.url) is None

        assert sleeps == expected_sleeps
        assert retry_server.requests == len(expected_sleeps) + 1

    def test_custom_limit_survives_to_later_attempts(
        self, retry_server: _RetryServer, sleeps: list[float]
    ) -> None:
        # 30 is above the default limit and 3600 above the custom one, so losing
        # the custom limit after the first attempt changes the result.
        retry_server.responses = [(503, "2"), (503, "30"), (503, "3600")]
        client = RestClient(RestClientConfig(max_retry_after_s=60))
        assert client.get_json(retry_server.url) is None

        assert retry_server.requests == 3
        assert sleeps == [2, 30]

    @pytest.mark.parametrize(
        ("status", "expected_sleeps"), [(429, []), (503, [1.0, 2.0])]
    )
    def test_responses_without_the_header_are_unchanged(
        self,
        status: int,
        expected_sleeps: list[float],
        retry_server: _RetryServer,
        sleeps: list[float],
    ) -> None:
        retry_server.responses = [(status, None)]
        assert RestClient().get_json(retry_server.url) is None

        assert retry_server.requests == (1 if status == 429 else 4)
        assert sleeps == expected_sleeps

    def test_malformed_header_is_left_to_urllib3(
        self,
        retry_server: _RetryServer,
        sleeps: list[float],
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        # With no retries left, urllib3 returns the response without parsing the
        # header, so the HTTP error must still be the one that is logged.
        retry_server.responses = [(503, "soon")]
        client = RestClient(RestClientConfig(retries_total=0))
        with caplog.at_level("ERROR", logger="dlens.tools._rest_client"):
            assert client.get_json(retry_server.url) is None

        assert retry_server.requests == 1
        assert sleeps == []
        assert "HTTP error 503" in caplog.text

    @pytest.mark.parametrize("bad_limit", [-1, math.nan, math.inf, True, "10", None])
    def test_config_rejects_invalid_limit(self, bad_limit: object) -> None:
        with pytest.raises(ValueError, match="max_retry_after_s"):
            RestClientConfig(max_retry_after_s=bad_limit)  # type: ignore[arg-type]

    @pytest.mark.parametrize("valid_limit", [0, 0.5, 60])
    def test_config_accepts_non_negative_finite_limit(self, valid_limit: float) -> None:
        assert RestClientConfig(max_retry_after_s=valid_limit).max_retry_after_s == (
            valid_limit
        )
