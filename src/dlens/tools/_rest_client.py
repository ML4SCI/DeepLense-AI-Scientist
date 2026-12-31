"""
REST API utilities for MCP-wrapped tools.

Usage (recommended):
- Load env vars once in your MCP server entrypoint (e.g., mcp_server.py):
    from dotenv import load_dotenv
    load_dotenv()

- Then import and use these helpers in tool modules.

This file provides:
- get_api_key(): strict env lookup with optional fallback
- RestClient: requests.Session + retries + timeouts + JSON handling
- make_api_request(): thin convenience wrapper around the default client
"""

from __future__ import annotations

import math
import numbers
import os
import re
import logging
import traceback
from dataclasses import dataclass
from typing import Any, Dict, Optional, Mapping

import requests
from requests.adapters import HTTPAdapter
from urllib3.exceptions import InvalidHeader, MaxRetryError, ResponseError
from urllib3.util.retry import Retry


# Logging
logger = logging.getLogger(__name__)


def _validate_timeout_s(value: object, *, field_name: str = "timeout_s") -> float:
    if isinstance(value, bool) or not isinstance(value, numbers.Real):
        raise ValueError(
            f"{field_name} must be a positive finite number, got {value!r}"
        )
    numeric = float(value)
    if not math.isfinite(numeric) or numeric <= 0:
        raise ValueError(
            f"{field_name} must be a positive finite number, got {value!r}"
        )
    return numeric


def _validate_max_retry_after_s(value: object) -> None:
    if (
        isinstance(value, bool)
        or not isinstance(value, numbers.Real)
        or not math.isfinite(value)
        or value < 0
    ):
        raise ValueError(
            f"max_retry_after_s must be a non-negative finite number, got {value!r}"
        )


# Configuration for the REST client.
@dataclass(frozen=True)
class RestClientConfig:
    """Configuration for REST client behavior.

    GET requests are retried by default. POST requests are not retried by
    default; include "POST" in retry_methods to enable POST retries explicitly.

    max_retry_after_s is the longest Retry-After wait to accept before a retry.
    When a response asks for more, the request is not retried.
    """

    timeout_s: float = 10
    retries_total: int = 3
    retries_backoff_factor: float = 0.5
    retry_statuses: tuple[int, ...] = (500, 502, 503, 504)
    retry_methods: tuple[str, ...] = ("GET",)
    user_agent: str = "mcp-rest-client/1.0"
    max_retry_after_s: float = 10

    def __post_init__(self) -> None:
        _validate_timeout_s(self.timeout_s, field_name="timeout_s")
        _validate_max_retry_after_s(self.max_retry_after_s)


REDACTED = "***"

_SENSITIVE_NAMES = frozenset(
    {
        "api_key",
        "apikey",
        "key",
        "token",
        "access_token",
        "refresh_token",
        "id_token",
        "auth_token",
        "session_token",
        "password",
        "passwd",
        "secret",
        "client_secret",
        "private_key",
        "authorization",
    }
)

# A name that ends in one of these is sensitive whatever prefix it carries,
# so ``x-api-key``, ``refresh_token`` and ``client_secret`` are covered.
_SENSITIVE_SUFFIXES = (
    "_key",
    "_token",
    "_secret",
    "_password",
    "_signature",
    "_credential",
    "_credentials",
)

# The name of a credential, with the prefixes it is written with
# (``x-``, ``auth_``, ``refresh_``, ``client_``, ...).
_SENSITIVE_NAME = (
    r"(?:[A-Za-z0-9]+[-_])*"
    r"(?:api[-_]?key|key|token|password|passwd|secret|signature|"
    r"credentials?|private[-_]?key|client[-_]?secret)"
)

# ``name=value`` in a query string, a form body or a log line, and
# ``name: value`` in a header or a log line.
_SENSITIVE_PAIR = re.compile(
    rf"(?<![\w-])(?P<name>{_SENSITIVE_NAME})(?P<sep>\s*[=:]\s*)"
    r"(?P<value>[^&\s'\",;#]+)",
    re.IGNORECASE,
)

# ``"name": "value"`` in JSON, where both the name and the value are quoted.
_SENSITIVE_JSON = re.compile(
    rf'(?P<keyquote>["\'])(?P<name>{_SENSITIVE_NAME})(?P=keyquote)'
    r"(?P<sep>\s*:\s*)"
    r'(?P<valuequote>["\'])(?P<value>[^"\']*)(?P=valuequote)',
    re.IGNORECASE,
)

# ``Authorization: Bearer <token>`` keeps the scheme and hides the credential.
_AUTH_HEADER = re.compile(
    r"(?<![\w-])(?P<name>authorization)(?P<sep>\s*[=:]\s*)"
    r"(?:(?P<scheme>bearer|basic|token|digest)\s+)?"
    r"(?P<value>[^\s,;'\"]+)",
    re.IGNORECASE,
)

# A bare ``Bearer <token>`` with no header name in front of it.
_BEARER = re.compile(
    r"(?P<scheme>\b(?:bearer|basic)\s+)[A-Za-z0-9\-._~+/]+=*",
    re.IGNORECASE,
)

_URL_USERINFO = re.compile(r"(?P<scheme>[a-zA-Z][a-zA-Z0-9+.-]*://)[^/?#\s]*@")


def _is_sensitive_name(name: object) -> bool:
    """True when a parameter name holds a credential."""
    normalized = str(name).lower().replace("-", "_")
    return normalized in _SENSITIVE_NAMES or normalized.endswith(_SENSITIVE_SUFFIXES)


def _mask_json_pair(match: re.Match[str]) -> str:
    quote = match.group("keyquote")
    value_quote = match.group("valuequote")
    return (
        f"{quote}{match.group('name')}{quote}"
        f"{match.group('sep')}{value_quote}{REDACTED}{value_quote}"
    )


def _mask_auth_header(match: re.Match[str]) -> str:
    scheme = match.group("scheme")
    prefix = f"{scheme} " if scheme else ""
    return f"{match.group('name')}{match.group('sep')}{prefix}{REDACTED}"


def redact_secrets(text: str) -> str:
    """Mask credentials in free text such as a URL, a header or a JSON body.

    Hides the value of sensitive parameters (api_key, token, auth_token,
    refresh_token, x-api-key, password, secret, ...) written as
    ``name=value``, ``name: value`` or ``"name": "value"``, the credential of
    an ``Authorization`` header or of a bare ``Bearer`` token, and the
    user:pass@ part of a URL.
    """
    text = _URL_USERINFO.sub(rf"\g<scheme>{REDACTED}@", text)
    text = _AUTH_HEADER.sub(_mask_auth_header, text)
    text = _SENSITIVE_JSON.sub(_mask_json_pair, text)
    text = _SENSITIVE_PAIR.sub(rf"\g<name>\g<sep>{REDACTED}", text)
    return _BEARER.sub(rf"\g<scheme>{REDACTED}", text)


def _redact_params(value: Any) -> Any:
    """Copy of request params or a body with sensitive values masked."""
    if isinstance(value, Mapping):
        return {
            k: REDACTED if _is_sensitive_name(k) else _redact_params(v)
            for k, v in value.items()
        }
    if isinstance(value, (list, tuple)):
        return [_redact_params(v) for v in value]
    if isinstance(value, str):
        return redact_secrets(value)
    return value


# Helper function to get the API key from the environment variables.
def get_api_key(key_name: str, fallback_key: Optional[str] = None) -> str:
    """
    Fetch an API key from environment variables.

    Args:
        key_name: Environment variable name (e.g. "NASA_API_KEY")
        fallback_key: Optional fallback value (use sparingly; prefer raising)

    Returns:
        API key as string

    Raises:
        EnvironmentError if missing and no fallback is provided.
    """
    api_key = os.getenv(key_name)
    if api_key:
        return api_key

    if fallback_key is not None:
        logger.warning(
            "Environment variable %s is not set; using fallback key.", key_name
        )
        return fallback_key

    raise EnvironmentError(f"Missing required environment variable: {key_name}")


class _BoundedRetry(Retry):
    """Retry policy that gives up when Retry-After is above max_retry_after_s.

    With raise_on_status=False, urllib3 then returns the response as it is.
    """

    def __init__(
        self, *args: Any, max_retry_after_s: float = 10, **kwargs: Any
    ) -> None:
        super().__init__(*args, **kwargs)
        self.max_retry_after_s = max_retry_after_s

    def new(self, **kw: Any) -> _BoundedRetry:
        # urllib3 builds a new Retry on every attempt, so carry the limit over.
        kw.setdefault("max_retry_after_s", self.max_retry_after_s)
        return super().new(**kw)

    def increment(
        self,
        method: str | None = None,
        url: str | None = None,
        response: Any = None,
        *args: Any,
        **kwargs: Any,
    ) -> _BoundedRetry:
        if response is not None and self._waits_too_long(response):
            raise MaxRetryError(
                kwargs.get("_pool"),
                url,
                ResponseError("Retry-After is above max_retry_after_s"),
            )
        return super().increment(method, url, response, *args, **kwargs)

    def _waits_too_long(self, response: Any) -> bool:
        try:
            wait = self.get_retry_after(response)
        except (InvalidHeader, ValueError, OverflowError):
            return False  # Malformed header: leave it to urllib3.
        return wait is not None and wait > self.max_retry_after_s


# REST client class.
class RestClient:
    """
    A small, reusable REST client intended for MCP tool backends.

    Features:
    - requests.Session connection pooling
    - retries on transient 5xx errors, and on 413, 429 and 503 when the response
      has a Retry-After header (GET only by default; add "POST" to
      RestClientConfig.retry_methods to retry POST requests)
    - no retry when Retry-After is above RestClientConfig.max_retry_after_s
    - consistent JSON response handling
    - structured logging (no print spam)
    """

    def __init__(self, config: RestClientConfig | None = None) -> None:
        self.config = config or RestClientConfig()
        self.session = self._create_session(self.config)

    @staticmethod
    def _create_session(config: RestClientConfig) -> requests.Session:
        session = requests.Session()
        session.headers.update({"User-Agent": config.user_agent})

        retry = _BoundedRetry(
            total=config.retries_total,
            backoff_factor=config.retries_backoff_factor,
            status_forcelist=list(config.retry_statuses),
            allowed_methods=set(m.upper() for m in config.retry_methods),
            raise_on_status=False,
            respect_retry_after_header=True,
            max_retry_after_s=config.max_retry_after_s,
        )
        adapter = HTTPAdapter(max_retries=retry)
        session.mount("https://", adapter)
        session.mount("http://", adapter)
        return session

    def _handle_error(
        self, method: str, url: str, params_or_body: Any, e: Exception, resp: Any = None
    ) -> None:
        """Shared error logging for GET and POST. Secrets are masked first."""
        url = redact_secrets(url)
        params_or_body = _redact_params(params_or_body)
        err = redact_secrets(str(e))
        if isinstance(e, requests.Timeout):
            logger.error("Timeout | %s %s | %s", method, url, params_or_body)
        elif isinstance(e, requests.ConnectionError):
            logger.error("Connection error | %s %s | err=%s", method, url, err)
        elif isinstance(e, requests.HTTPError):
            status = getattr(resp, "status_code", "unknown")
            body_snippet = ""
            try:
                body_snippet = redact_secrets((resp.text or "")[:300])
            except Exception:
                pass
            logger.error(
                "HTTP error %s | %s %s | %s | err=%s | body=%s",
                status,
                method,
                url,
                params_or_body,
                err,
                body_snippet,
            )
        elif isinstance(e, requests.exceptions.JSONDecodeError):
            logger.error("Invalid JSON response | %s %s | err=%s", method, url, err)
        elif isinstance(e, ValueError):
            logger.error("Invalid request | %s %s | err=%s", method, url, err)
        elif isinstance(e, requests.RequestException):
            logger.error("Request exception | %s %s | err=%s", method, url, err)
        else:
            trace = redact_secrets("".join(traceback.format_exception(e)))
            logger.error("Unexpected error | %s %s | %s", method, url, trace)

    def get_json(
        self,
        url: str,
        params: Mapping[str, Any] | None = None,
        *,
        timeout_s: Optional[float] = None,
    ) -> Optional[Dict[str, Any]]:
        """
        Perform a GET request and parse JSON.

        Returns:
            dict JSON on success, else None.
        Raises:
            ValueError: If timeout_s is not a positive, finite number or is a bool.
        """
        effective_timeout = _validate_timeout_s(
            timeout_s if timeout_s is not None else self.config.timeout_s
        )
        resp = None
        query: Any = params
        try:
            query = dict(params or {})
            resp = self.session.get(url, params=query, timeout=effective_timeout)
            resp.raise_for_status()
            return resp.json()
        except Exception as e:
            self._handle_error("GET", url, query, e, resp)
            return None

    def post_json(
        self,
        url: str,
        json_body: Dict[str, Any] | None = None,
        *,
        headers: Dict[str, str] | None = None,
        timeout_s: Optional[float] = None,
    ) -> Optional[Dict[str, Any]]:
        """
        Perform a POST request with a JSON body and parse the JSON response.

        Returns:
            dict JSON on success, else None.
        Raises:
            ValueError: If timeout_s is not a positive, finite number or is a bool.
        """
        effective_timeout = _validate_timeout_s(
            timeout_s if timeout_s is not None else self.config.timeout_s
        )
        resp = None
        try:
            resp = self.session.post(
                url,
                json=json_body,
                headers=headers,
                timeout=effective_timeout,
            )
            resp.raise_for_status()
            return resp.json()
        except Exception as e:
            self._handle_error("POST", url, json_body, e, resp)
            return None


# Convenience: module-level default client + thin wrappers.
_default_client = RestClient()


def make_api_request(
    url: str, params: Dict[str, Any], timeout: int = 10
) -> Optional[Dict[str, Any]]:
    """
    Convenience wrapper for GET requests.
    """
    return _default_client.get_json(url, params=params, timeout_s=timeout)


def make_api_post_request(
    url: str,
    json_body: Dict[str, Any],
    headers: Dict[str, str] | None = None,
    timeout: int = 10,
) -> Optional[Dict[str, Any]]:
    """
    Convenience wrapper for POST requests.
    """
    return _default_client.post_json(
        url, json_body=json_body, headers=headers, timeout_s=timeout
    )
