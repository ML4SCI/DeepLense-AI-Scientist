"""Offline contract tests for OpenAI-compatible local model wrappers."""

from __future__ import annotations

import sys
import types

import pytest

from dlens.agents._models import (
    LiteLLMModel,
    LlamaCppModel,
    OllamaModel,
    OutlinesLlamaCppModel,
    VLLMModel,
)


def test_vllm_model_uses_local_default_configuration():
    model = VLLMModel()

    assert model.model_name == "gpt-oss:20b"
    assert str(model.provider.base_url) == "http://localhost:8000/v1/"


def test_vllm_model_accepts_custom_model_and_port():
    model = VLLMModel(model_name="Qwen/Qwen3-8B", port="9001")

    assert model.model_name == "Qwen/Qwen3-8B"
    assert str(model.provider.base_url) == "http://localhost:9001/v1/"


@pytest.mark.parametrize("api_key", (None, "", "   "))
def test_llamacpp_model_without_a_key_uses_the_local_placeholder(monkeypatch, api_key):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-hosted")

    model = LlamaCppModel(api_key=api_key)

    assert model.client.api_key == "local"


def test_llamacpp_model_passes_an_explicit_api_key():
    model = LlamaCppModel(model_name="gpt-oss:20b", port="8090", api_key="gw-key")

    assert str(model.provider.base_url) == "http://localhost:8090/v1/"
    assert model.client.api_key == "gw-key"


def test_litellm_model_uses_local_default_configuration():
    model = LiteLLMModel()

    assert model.model_name == "local-ollama"
    assert str(model.provider.base_url) == "http://127.0.0.1:4000/v1/"


def test_litellm_model_accepts_custom_model_and_port():
    model = LiteLLMModel(model_name="local-qwen", port="4100")

    assert model.model_name == "local-qwen"
    assert str(model.provider.base_url) == "http://127.0.0.1:4100/v1/"


def test_outlines_llamacpp_checks_pydantic_ai_before_llama_cpp(monkeypatch):
    # Even without llama_cpp installed, the pydantic-ai v2 error comes first.
    monkeypatch.setitem(sys.modules, "llama_cpp", None)
    with pytest.raises(RuntimeError, match="pydantic_ai.models.outlines"):
        OutlinesLlamaCppModel()


def test_outlines_llamacpp_missing_extra_names_install_command(monkeypatch):
    fake_outlines = types.ModuleType("pydantic_ai.models.outlines")
    fake_outlines.OutlinesModel = object()
    monkeypatch.setitem(sys.modules, "pydantic_ai.models.outlines", fake_outlines)
    monkeypatch.setitem(sys.modules, "llama_cpp", None)

    with pytest.raises(RuntimeError, match=r"uv sync --extra llamacpp"):
        OutlinesLlamaCppModel()


LOCAL_MODEL_CLASSES = [OllamaModel, LlamaCppModel, VLLMModel, LiteLLMModel]


@pytest.mark.parametrize("model_class", LOCAL_MODEL_CLASSES)
@pytest.mark.parametrize(
    "port",
    [
        "11434/v1",
        "８０００",
        "²",
        "",
        0,
        65536,
        8000.0,
        "0",
        "65536",
        "-1",
        "abc",
        "http://localhost:11434",
        True,
    ],
)
def test_local_model_wrappers_reject_invalid_ports(model_class, port):
    with pytest.raises(ValueError, match="port must be a whole number") as exc_info:
        model_class(port=port)

    assert repr(port) in str(exc_info.value)


@pytest.mark.parametrize("model_class", LOCAL_MODEL_CLASSES)
@pytest.mark.parametrize("port", ["1", "65535", 9001])
def test_local_model_wrappers_accept_valid_ports(model_class, port):
    model = model_class(port=port)
    expected_port = str(port)
    assert f":{expected_port}/" in str(model.provider.base_url)
