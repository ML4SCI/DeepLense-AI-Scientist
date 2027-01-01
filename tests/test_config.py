"""Env-driven, local-first model configuration (no network)."""

from __future__ import annotations

import pytest

from pydantic_ai.models.openai import OpenAIChatModel, OpenAIResponsesModel

from dlens.agents._models import LlamaCppModel, OllamaModel, OpenAIModel, VLLMModel
from dlens.config import (
    DEFAULT_LLM,
    DEFAULT_MODEL,
    DEFAULT_PROVIDER,
    OPEN_WEIGHT_PROVIDERS,
    ModelSettings,
    _llm_model_id,
    build_llm,
    build_model_from_env,
    needs_responses_api,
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


# --------------------------------------------------------------------------- #
# Open-weight providers for the AI-Scientist planner (issue #494, milestone 2).
# --------------------------------------------------------------------------- #


def test_open_weight_providers_exclude_the_hosted_path():
    assert "openai" not in OPEN_WEIGHT_PROVIDERS
    assert set(OPEN_WEIGHT_PROVIDERS) == {
        "ollama", "vllm", "llamacpp", "openai_compatible",
    }


def test_hosted_default_is_unchanged_when_no_provider_is_given(monkeypatch):
    _clear(monkeypatch)
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    model = build_llm()
    # gpt-5.6* ids keep the Responses API; the open-weight path must not touch this.
    assert isinstance(model, OpenAIResponsesModel)
    assert model.model_name == DEFAULT_LLM


def test_ollama_provider_selects_the_ollama_wrapper_without_a_server(monkeypatch):
    _clear(monkeypatch)
    model = build_llm(provider="ollama")
    assert isinstance(model, OllamaModel)
    assert model.model_name == DEFAULT_MODEL == "qwen3:8b"
    assert str(model.client.base_url).rstrip("/").endswith(":11434/v1")


def test_provider_model_and_port_are_forwarded(monkeypatch):
    _clear(monkeypatch)
    model = build_llm("qwen3:32b", provider="ollama", port="11500")
    assert model.model_name == "qwen3:32b"
    assert str(model.client.base_url).rstrip("/").endswith(":11500/v1")


def test_build_model_from_env_rejects_invalid_port(monkeypatch):
    _clear(monkeypatch)
    monkeypatch.setenv("DLENS_MODEL_PORT", "11434/v1")

    with pytest.raises(ValueError, match="port must be a whole number"):
        build_model_from_env()


def test_build_llm_rejects_invalid_environment_port(monkeypatch):
    _clear(monkeypatch)
    monkeypatch.setenv("DLENS_MODEL_PORT", "11434/v1")

    with pytest.raises(ValueError, match="port must be a whole number"):
        build_llm(provider="ollama")


def test_build_llm_rejects_out_of_range_explicit_port(monkeypatch):
    _clear(monkeypatch)

    with pytest.raises(ValueError, match="port must be a whole number"):
        build_llm(provider="vllm", port="70000")


@pytest.mark.parametrize(
    "provider, wrapper, port",
    [("vllm", VLLMModel, "8000"), ("llamacpp", LlamaCppModel, "8080")],
)
def test_other_local_providers_use_their_wrapper_and_default_port(
    monkeypatch, provider, wrapper, port
):
    _clear(monkeypatch)
    model = build_llm(provider=provider)
    assert isinstance(model, wrapper)
    assert str(model.client.base_url).rstrip("/").endswith(f":{port}/v1")


def test_dlens_llm_does_not_leak_into_the_open_weight_path(monkeypatch):
    _clear(monkeypatch)
    # DLENS_LLM names a hosted model; a local provider must ignore it.
    monkeypatch.setenv("DLENS_LLM", "gpt-5.2")
    assert build_llm(provider="ollama").model_name == DEFAULT_MODEL


def test_openai_compatible_provider_needs_a_base_url(monkeypatch):
    _clear(monkeypatch)
    with pytest.raises(ValueError, match="DLENS_MODEL_BASE_URL"):
        build_llm(provider="openai_compatible")
    model = build_llm(
        "qwen3:8b",
        provider="openai_compatible",
        base_url="https://gateway.example/v1",
        api_key="shared-key",
    )
    assert str(model.client.base_url).rstrip("/") == "https://gateway.example/v1"
    assert model.client.api_key == "shared-key"


@pytest.mark.parametrize("provider", OPEN_WEIGHT_PROVIDERS)
def test_no_open_weight_provider_sends_the_hosted_key(monkeypatch, provider):
    _clear(monkeypatch)
    # The hosted key belongs to Phase A. No provider may pick it up, including
    # llama.cpp, whose OpenAI client would otherwise read it from the environment.
    monkeypatch.setenv("OPENAI_API_KEY", "sk-hosted")
    monkeypatch.setenv("DLENS_MODEL_BASE_URL", "https://gateway.example/v1")
    assert build_llm(provider=provider).client.api_key != "sk-hosted"


@pytest.mark.parametrize("provider", ("llamacpp", "vllm", "openai_compatible"))
def test_open_weight_provider_uses_the_dlens_model_api_key(monkeypatch, provider):
    _clear(monkeypatch)
    monkeypatch.setenv("OPENAI_API_KEY", "sk-hosted")
    monkeypatch.setenv("DLENS_MODEL_API_KEY", "gateway-key")
    monkeypatch.setenv("DLENS_MODEL_BASE_URL", "https://gateway.example/v1")
    assert build_llm(provider=provider).client.api_key == "gateway-key"


def test_local_factory_llamacpp_prefers_the_dlens_key(monkeypatch):
    _clear(monkeypatch)
    monkeypatch.setenv("DLENS_MODEL_PROVIDER", "llamacpp")
    monkeypatch.setenv("OPENAI_API_KEY", "sk-hosted")
    monkeypatch.setenv("DLENS_MODEL_API_KEY", "gw-key")
    assert build_model_from_env().client.api_key == "gw-key"


def test_open_weight_provider_falls_back_to_the_dlens_model_env_vars(monkeypatch):
    _clear(monkeypatch)
    monkeypatch.setenv("DLENS_MODEL_PORT", "12000")
    assert str(build_llm(provider="ollama").client.base_url).rstrip("/").endswith(
        ":12000/v1"
    )


def test_hosted_provider_name_is_rejected_with_a_pointer_to_the_default(monkeypatch):
    _clear(monkeypatch)
    # `openai` would quietly differ from the default (chat completions vs the
    # Responses API), so it is refused rather than accepted.
    with pytest.raises(ValueError, match="hosted default"):
        build_llm(provider="openai")


def test_unknown_open_weight_provider_raises(monkeypatch):
    _clear(monkeypatch)
    with pytest.raises(ValueError, match="Unknown open-weight provider"):
        build_llm(provider="nonsense")


def test_blank_provider_keeps_the_hosted_default(monkeypatch):
    _clear(monkeypatch)
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    assert isinstance(build_llm(provider="   "), OpenAIResponsesModel)


# --------------------------------------------------------------------------- #
# gpt-5.6* routing on the ModelSettings path (issue #848).
# --------------------------------------------------------------------------- #


def test_needs_responses_api_matches_only_gpt56():
    assert needs_responses_api("gpt-5.6-luna")
    assert needs_responses_api("gpt-5.6")
    assert not needs_responses_api("gpt-5.2")
    assert not needs_responses_api("gpt-4o-mini")


def test_model_settings_openai_gpt56_with_key_uses_responses_api(monkeypatch):
    _clear(monkeypatch)
    model = ModelSettings(
        provider="openai", model="gpt-5.6-luna", api_key="sk-test"
    ).build()
    assert isinstance(model, OpenAIResponsesModel)
    assert model.model_name == "gpt-5.6-luna"
    assert model.client.api_key == "sk-test"


def test_model_settings_openai_gpt56_without_key_uses_responses_api(monkeypatch):
    _clear(monkeypatch)
    monkeypatch.setenv("OPENAI_API_KEY", "sk-env")
    model = ModelSettings(provider="openai", model="gpt-5.6-luna").build()
    assert isinstance(model, OpenAIResponsesModel)
    assert model.model_name == "gpt-5.6-luna"


def test_model_settings_openai_other_ids_unchanged(monkeypatch):
    _clear(monkeypatch)
    monkeypatch.setenv("OPENAI_API_KEY", "sk-env")
    with_key = ModelSettings(
        provider="openai", model="gpt-5.2", api_key="sk-test"
    ).build()
    assert type(with_key) is OpenAIChatModel
    without_key = ModelSettings(provider="openai", model="gpt-5.2").build()
    assert type(without_key) is OpenAIModel


@pytest.mark.parametrize(
    "provider", ("llamacpp", "ollama", "vllm", "openai_compatible")
)
def test_local_factory_does_not_use_the_hosted_key(monkeypatch, provider):
    _clear(monkeypatch)
    monkeypatch.setenv("DLENS_MODEL_PROVIDER", provider)
    monkeypatch.setenv("OPENAI_API_KEY", "sk-hosted")
    monkeypatch.setenv("DLENS_MODEL_BASE_URL", "https://gateway.example/v1")

    settings = ModelSettings.from_env()
    assert settings.api_key is None
    assert "api_key=none" in settings.describe()
    assert build_model_from_env().client.api_key != "sk-hosted"


def test_local_factory_openai_still_uses_the_hosted_key(monkeypatch):
    _clear(monkeypatch)
    monkeypatch.setenv("DLENS_MODEL_PROVIDER", "openai")
    monkeypatch.setenv("OPENAI_API_KEY", "sk-hosted")

    settings = ModelSettings.from_env()
    assert "api_key=set" in settings.describe()
    assert build_model_from_env().client.api_key == "sk-hosted"
