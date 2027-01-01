from __future__ import annotations
from openai.types.chat import ChatCompletionAssistantMessageParam
from pydantic_ai.models.openai import OpenAIChatModel
from pydantic_ai.providers.ollama import OllamaProvider
from pydantic_ai.providers.openai import OpenAIProvider
from pydantic_ai.providers.litellm import LiteLLMProvider


def needs_responses_api(model_id: str) -> bool:
    """Whether an OpenAI model id must use the Responses API, not chat completions.

    gpt-5.6* models reject function tools on chat completions when reasoning
    is enabled (HTTP 400), which breaks pydantic-ai structured output.
    """
    return model_id.startswith("gpt-5.6")
def _validate_local_port(port: int | str) -> str:
    if isinstance(port, bool):
        valid = False
    elif isinstance(port, int):
        valid = 1 <= port <= 65535
    elif isinstance(port, str) and port.isascii() and port.isdigit():
        valid = 1 <= int(port) <= 65535
    else:
        valid = False

    if not valid:
        raise ValueError(
            "port must be a whole number from 1 to 65535, "
            f"got {port!r} (check the port argument, DLENS_MODEL_PORT or --planner-port)"
        )

    return str(port)


# Wrapper for OpenAI model (when you want to use OpenAI API)
# pydantic-ai v2 dropped the deprecated `OpenAIModel` alias; base on `OpenAIChatModel`.
class OpenAIModel(OpenAIChatModel):
    def __init__(self, model_name: str = "gpt-4o-mini"):
        super().__init__(model_name=model_name)


# Wrapper for Ollama model
class OllamaModel(OpenAIChatModel):
    class _MapModelResponseContext(OpenAIChatModel._MapModelResponseContext):
        def _into_message_param(self) -> ChatCompletionAssistantMessageParam | None:
            message = super()._into_message_param()
            # Ollama rejects null content when there are no tool calls, including
            # when a reasoning-only response is replayed during an output retry.
            if (
                message is not None
                and message.get("content") is None
                and not message.get("tool_calls")
            ):
                message["content"] = ""
            return message

    def __init__(self, model_name: str = "gpt-oss:20b", port: int | str = "11434"):
        port = _validate_local_port(port)
        super().__init__(
            model_name=model_name,
            provider=OllamaProvider(base_url=f"http://localhost:{port}/v1"),
        )


# Wrapper for Llama cpp model
class LlamaCppModel(OpenAIChatModel):
    def __init__(
        self,
        model_name: str = "gpt-oss:20b",
        port: int | str = "8080",
        api_key: str | None = None,
    ):
        port = _validate_local_port(port)
        # Pass the key explicitly: with none, the OpenAI client reads
        # OPENAI_API_KEY from the environment itself and would send the hosted
        # key to the local server.
        super().__init__(
            model_name=model_name,
            provider=OpenAIProvider(
                base_url=f"http://localhost:{port}/v1",
                api_key=(api_key or "").strip() or "local",
            ),
        )


# Wrapper for Outlines Llama cpp model - When you want to strictly force output JSON format
# NOTE: pydantic-ai v2 removed the built-in Outlines integration
# (`pydantic_ai.models.outlines`). Kept for API stability; imports are lazy so the
# package still imports, and instantiation raises a clear error until Outlines is
# re-integrated.
class OutlinesLlamaCppModel:
    def __init__(
        self,
        repo_id: str = "ggml-org/gpt-oss-20b-GGUF",
        filename: str = "gpt-oss-20b-mxfp4.gguf",
        *,
        n_ctx: int = 32768,
        chat_format: str | None = None,
    ):
        try:
            from pydantic_ai.models.outlines import OutlinesModel
        except ModuleNotFoundError as exc:  # pragma: no cover - depends on pydantic-ai version
            raise RuntimeError(
                "OutlinesLlamaCppModel is unavailable: pydantic-ai v2 removed the built-in "
                "Outlines integration (pydantic_ai.models.outlines)."
            ) from exc
        try:
            from llama_cpp import Llama
        except ModuleNotFoundError as exc:
            raise RuntimeError(
                "OutlinesLlamaCppModel requires the optional 'llamacpp' dependency. "
                "Install it with `uv sync --extra llamacpp`."
            ) from exc

        self.model = OutlinesModel.from_llamacpp(
            Llama.from_pretrained(
                repo_id=repo_id,
                filename=filename,
                n_ctx=n_ctx,
                chat_format=chat_format,
                verbose=False,
            )
        )


# Wrapper for vLLM model [Work in progress]
class VLLMProvider(OpenAIProvider):
    """OpenAI-compatible provider for a local vLLM server."""

    def __init__(
        self, base_url: str = "http://localhost:8000/v1", api_key: str = "local"
    ):
        super().__init__(base_url=base_url, api_key=api_key)


class VLLMModel(OpenAIChatModel):
    def __init__(
        self,
        model_name: str = "gpt-oss:20b",
        port: int | str = "8000",
        api_key: str | None = None,
    ):
        port = _validate_local_port(port)
        super().__init__(
            model_name=model_name,
            provider=VLLMProvider(
                base_url=f"http://localhost:{port}/v1",
                api_key=(api_key or "").strip() or "local",
            ),
        )


# Wrapper for LiteLLM model [Work in progress]
class LiteLLMModel(OpenAIChatModel):
    def __init__(self, model_name: str = "local-ollama", port: int | str = "4000"):
        port = _validate_local_port(port)
        super().__init__(
            model_name=model_name,
            provider=LiteLLMProvider(
                api_base=f"http://127.0.0.1:{port}/v1",
                api_key="local",
            ),
        )
