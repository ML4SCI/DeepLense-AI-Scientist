"""Offline contract tests for OpenAI-compatible local model wrappers."""

from __future__ import annotations

import asyncio
import json
import sys
import types

import httpx
import pytest
from pydantic_ai.messages import ModelResponse, TextPart, ThinkingPart, ToolCallPart
from pydantic_ai.models.openai import OpenAIChatModel
from pydantic_ai.providers.ollama import OllamaProvider

from dlens.agents import _models
from dlens.agents._experiment_planner import ExperimentPlanner
from dlens.agents._models import (
    LiteLLMModel,
    LlamaCppModel,
    OllamaModel,
    OutlinesLlamaCppModel,
    VLLMModel,
)
from dlens.schemas._experiment import ExperimentState, PlannerAction


def test_ollama_retries_reasoning_only_response(monkeypatch):
    requests = []

    def handler(request):
        body = json.loads(request.content)
        requests.append(body)
        if len(requests) == 1:
            message = {
                "role": "assistant",
                "reasoning": "Considering the decision.",
                "content": "",
            }
            finish = "stop"
        else:
            # Match Ollama's validation of assistant messages with no tool calls.
            if any(
                m["role"] == "assistant"
                and m.get("content") is None
                and not m.get("tool_calls")
                for m in body["messages"]
            ):
                return httpx.Response(
                    400,
                    json={
                        "error": {
                            "message": "invalid message content type: <nil>",
                            "type": "invalid_request_error",
                        }
                    },
                )
            message = {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "id": "call_decision",
                        "type": "function",
                        "function": {
                            "name": body["tools"][0]["function"]["name"],
                            "arguments": json.dumps(
                                {"action": "stop", "rationale": "Finished."}
                            ),
                        },
                    }
                ],
            }
            finish = "tool_calls"
        return httpx.Response(
            200,
            json={
                "id": "completion",
                "object": "chat.completion",
                "created": 1,
                "model": "qwen3:8b-q4_K_M",
                "choices": [{"index": 0, "message": message, "finish_reason": finish}],
                "usage": {
                    "prompt_tokens": 10,
                    "completion_tokens": 10,
                    "total_tokens": 20,
                },
            },
        )

    async def run():
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            monkeypatch.setattr(
                _models,
                "OllamaProvider",
                lambda **kwargs: OllamaProvider(http_client=client, **kwargs),
            )
            planner = ExperimentPlanner(model=OllamaModel("qwen3:8b-q4_K_M"))
            return await planner.decide(ExperimentState(hypothesis="Offline check"))

    result = asyncio.run(run())
    assert result.output.action == PlannerAction.STOP
    assert len(requests) == 2
    assert [m for m in requests[1]["messages"] if m["role"] == "assistant"] == [
        {"role": "assistant", "reasoning": "Considering the decision.", "content": ""}
    ]


@pytest.mark.parametrize(
    "parts",
    [
        [],
        [TextPart("A decision.")],
        [ThinkingPart("Considering the decision."), TextPart("A decision.")],
        [ToolCallPart("final_result", {"action": "stop"}, tool_call_id="call_1")],
        [
            ThinkingPart("Considering the decision."),
            ToolCallPart("final_result", {"action": "stop"}, tool_call_id="call_2"),
        ],
    ],
)
def test_ollama_preserves_other_assistant_messages(parts):
    model = OllamaModel("qwen3:8b-q4_K_M")
    response = ModelResponse(parts=parts)
    original = OpenAIChatModel._MapModelResponseContext(model).map_assistant_message(
        response
    )
    actual = model._MapModelResponseContext(model).map_assistant_message(response)
    assert actual == original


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


@pytest.mark.parametrize("api_key", (None, "", "   "))
def test_vllm_model_without_a_key_uses_the_local_placeholder(monkeypatch, api_key):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-hosted")

    model = VLLMModel(api_key=api_key)

    assert model.client.api_key == "local"


def test_vllm_model_passes_an_explicit_api_key():
    model = VLLMModel(model_name="gpt-oss:20b", port="8090", api_key="gw-key")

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
