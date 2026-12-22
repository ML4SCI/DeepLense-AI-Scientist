"""Env-driven, local-first model configuration (no network)."""

from __future__ import annotations

import pytest

from dlens.config import (
    DEFAULT_LLM,
    DEFAULT_MODEL,
    DEFAULT_PROVIDER,
    ModelSettings,
    _llm_model_id,
    build_model_from_env,
)


def _clear(monkeypatch):
    for var in (
        "DLENS_MODEL_PROVIDER", "DLENS_MODEL", "DLENS_MODEL_PORT",
        "DLENS_MODEL_BASE_URL", "DLENS_MODEL_API_KEY", "OPENAI_API_KEY", "DLENS_LLM",
    ):
        monkeypatch.delenv(var, raising=False)


def test_defaults_are_local_ollama_qwen(monkeypatch):
    _clear(monkeypatch)
    s = ModelSettings.from_env()
    assert s.provider == DEFAULT_PROVIDER == "ollama"
    assert s.model == DEFAULT_MODEL == "qwen3:8b"
    model = build_model_from_env()
    # OllamaModel subclasses OpenAIChatModel; tag is qwen3:8b.
    assert "qwen3:8b" in str(getattr(model, "model_name", ""))


def test_env_overrides_provider_and_model(monkeypatch):
    _clear(monkeypatch)
    monkeypatch.setenv("DLENS_MODEL_PROVIDER", "vllm")
    monkeypatch.setenv("DLENS_MODEL", "Qwen/Qwen3-8B")
    s = ModelSettings.from_env()
    assert s.provider == "vllm" and s.model == "Qwen/Qwen3-8B"
    build_model_from_env()  # constructs without error / network


def test_openai_compatible_requires_base_url(monkeypatch):
    _clear(monkeypatch)
    monkeypatch.setenv("DLENS_MODEL_PROVIDER", "openai_compatible")
    monkeypatch.setenv("DLENS_MODEL_API_KEY", "shared-key")
    with pytest.raises(ValueError, match="DLENS_MODEL_BASE_URL"):
        build_model_from_env()
    # With a base URL it builds (shared-key / gateway path).
    monkeypatch.setenv("DLENS_MODEL_BASE_URL", "https://gateway.example/v1")
    build_model_from_env()


def test_unknown_provider_raises(monkeypatch):
    _clear(monkeypatch)
    monkeypatch.setenv("DLENS_MODEL_PROVIDER", "nonsense")
    with pytest.raises(ValueError, match="Unknown DLENS_MODEL_PROVIDER"):
        build_model_from_env()


def test_describe_is_key_safe(monkeypatch):
    _clear(monkeypatch)
    monkeypatch.setenv("DLENS_MODEL_PROVIDER", "openai_compatible")
    monkeypatch.setenv("DLENS_MODEL_API_KEY", "super-secret")
    monkeypatch.setenv("DLENS_MODEL_BASE_URL", "https://gateway.example/v1")
    desc = ModelSettings.from_env().describe()
    assert "super-secret" not in desc
    assert "api_key=set" in desc


@pytest.mark.parametrize(
    ("raw_url", "expected_url", "leaked_parts"),
    [
        (
            "https://alice:s3cret-pass@llm.example.org/v1",
            "https://***@llm.example.org/v1",
            ("alice", "s3cret-pass"),
        ),
        (
            "https://alice:s3cret-pass@llm.example.org:8443/v1",
            "https://***@llm.example.org:8443/v1",
            ("alice", "s3cret-pass"),
        ),
        (
            "https://alice:p@ss@llm.example.org/v1",
            "https://***@llm.example.org/v1",
            ("alice", "p@ss"),
        ),
        (
            "https://tok@host.example/v1",
            "https://***@host.example/v1",
            ("tok@",),
        ),
        (
            "http://u:p@[::1]:8000/v1",
            "http://***@[::1]:8000/v1",
            ("u:p@",),
        ),
        (
            "https://gateway.example.org/v1?api_key=sk-in-the-query",
            "https://gateway.example.org/v1?***",
            ("sk-in-the-query", "?api_key="),
        ),
        (
            "https://gateway.example.org/v1#access_token=secret-frag",
            "https://gateway.example.org/v1#***",
            ("secret-frag", "access_token="),
        ),
        (
            "http://u:secret@[::1/v1",
            "<invalid-url>",
            ("secret", "[::1/v1"),
        ),
        (
            "alice:s3cret@llm.example.org/v1",
            "<invalid-url>",
            ("alice", "cret"),
        ),
        (
            "https://alice:s3/cret@llm.example.org/v1",
            "<invalid-url>",
            ("alice", "cret"),
        ),
        (
            "https://alice:s3?cret@llm.example.org/v1",
            "<invalid-url>",
            ("alice", "cret"),
        ),
        (
            "https://alice:p@ss/word@llm.example.org/v1",
            "<invalid-url>",
            ("alice", "ss/word"),
        ),
        (
            "https://alice:p@ss?word@llm.example.org/v1",
            "<invalid-url>",
            ("alice", "@ss"),
        ),
        (
            "https://alice:p@ss#word@llm.example.org/v1",
            "<invalid-url>",
            ("alice", "@ss"),
        ),
        (
            "https://LLM.Example.org:8443/v1",
            "https://LLM.Example.org:8443/v1",
            (),
        ),
    ],
)
def test_describe_redacts_base_url_secrets(monkeypatch, raw_url, expected_url, leaked_parts):
    _clear(monkeypatch)
    monkeypatch.setenv("DLENS_MODEL_PROVIDER", "openai_compatible")
    monkeypatch.setenv("DLENS_MODEL_API_KEY", "sk-not-a-real-key")
    monkeypatch.setenv("DLENS_MODEL_BASE_URL", raw_url)

    settings = ModelSettings.from_env()
    assert settings.base_url == raw_url

    desc = settings.describe()
    assert f"base_url={expected_url}" in desc
    for secret in leaked_parts:
        assert secret not in desc


def test_openai_provider_defaults_to_gpt_4o_mini(monkeypatch):
    _clear(monkeypatch)
    monkeypatch.setenv("DLENS_MODEL_PROVIDER", "openai")
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    s = ModelSettings.from_env()
    assert s.provider == "openai"
    assert s.model == "gpt-4o-mini"  # provider-specific default, not the ollama tag
    assert s.api_key == "sk-test"
    build_model_from_env()  # constructs without a network call


def test_openai_provider_uses_dlens_model_api_key(monkeypatch):
    _clear(monkeypatch)
    monkeypatch.setenv("DLENS_MODEL_PROVIDER", "openai")
    monkeypatch.setenv("DLENS_MODEL_API_KEY", "dlens-key")
    model = build_model_from_env()  # would raise "Missing credentials" if the key were dropped
    assert model.model_name == "gpt-4o-mini"
    assert model.client.api_key == "dlens-key"


def test_dlens_model_api_key_takes_precedence_over_openai_api_key(monkeypatch):
    _clear(monkeypatch)
    monkeypatch.setenv("DLENS_MODEL_PROVIDER", "openai")
    monkeypatch.setenv("DLENS_MODEL_API_KEY", "dlens-key")
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    assert build_model_from_env().client.api_key == "dlens-key"


def test_blank_provider_falls_back_to_the_default(monkeypatch):
    _clear(monkeypatch)
    monkeypatch.setenv("DLENS_MODEL_PROVIDER", "")
    s = ModelSettings.from_env()
    assert s.provider == DEFAULT_PROVIDER
    assert s.model == DEFAULT_MODEL


def test_whitespace_port_is_unset(monkeypatch):
    _clear(monkeypatch)
    monkeypatch.setenv("DLENS_MODEL_PORT", "   ")
    assert ModelSettings.from_env().port is None


def test_whitespace_api_key_does_not_hide_the_openai_key(monkeypatch):
    _clear(monkeypatch)
    monkeypatch.setenv("DLENS_MODEL_PROVIDER", "openai")
    monkeypatch.setenv("DLENS_MODEL_API_KEY", "   ")
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    assert ModelSettings.from_env().api_key == "sk-test"


@pytest.mark.parametrize("provider, expected", [("openai", "gpt-4o-mini"), ("ollama", DEFAULT_MODEL)])
def test_blank_model_falls_back_to_provider_default(monkeypatch, provider, expected):
    _clear(monkeypatch)
    monkeypatch.setenv("DLENS_MODEL_PROVIDER", provider)
    monkeypatch.setenv("DLENS_MODEL", "   ")
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    assert ModelSettings.from_env().model == expected


def test_whitespace_base_url_is_unset(monkeypatch):
    _clear(monkeypatch)
    monkeypatch.setenv("DLENS_MODEL_PROVIDER", "openai_compatible")
    monkeypatch.setenv("DLENS_MODEL_API_KEY", "shared-key")
    monkeypatch.setenv("DLENS_MODEL_BASE_URL", "   ")
    with pytest.raises(ValueError, match="DLENS_MODEL_BASE_URL"):
        build_model_from_env()


def test_whitespace_dlens_llm_falls_back_to_the_default(monkeypatch):
    _clear(monkeypatch)
    monkeypatch.setenv("DLENS_LLM", "   ")
    assert _llm_model_id() == DEFAULT_LLM


def test_dlens_llm_overrides_the_default(monkeypatch):
    _clear(monkeypatch)
    monkeypatch.setenv("DLENS_LLM", "gpt-5.2")
    assert _llm_model_id() == "gpt-5.2"


def test_blank_model_id_argument_falls_back(monkeypatch):
    _clear(monkeypatch)
    assert _llm_model_id("   ") == DEFAULT_LLM
    assert _llm_model_id("gpt-5.2") == "gpt-5.2"
