"""Offline unit tests for src/dlens/tools/_rest_client.py."""

from __future__ import annotations

from dataclasses import FrozenInstanceError
import math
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
