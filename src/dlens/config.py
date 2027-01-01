# config.py
"""Environment-driven model selection. Model-agnostic and local-first.

Lets the local model be chosen via environment variables without code changes,
while reusing the model wrappers in ``dlens.agents._models`` (no parallel factory).
Defaults to a local Qwen model on Ollama (``qwen3:8b`` — ~5.2 GB, runs on a single
workstation GPU and supports tool calling).

Recognized variables (all optional):

    DLENS_MODEL_PROVIDER   ollama | vllm | llamacpp | openai | openai_compatible
                           (default: ollama)
    DLENS_MODEL            model name/tag                     (default: qwen3:8b)
    DLENS_MODEL_PORT       port for local servers             (provider default)
    DLENS_MODEL_BASE_URL   base URL for openai_compatible (e.g. a shared vLLM gateway / OpenRouter)
    DLENS_MODEL_API_KEY    API key for openai / openai_compatible / llamacpp / vllm
                           (ollama does not use it; OPENAI_API_KEY fallback
                           applies to openai only)

Recommended local models:
    qwen3:8b   (default, ~5.2 GB) — single-GPU friendly, tool calling.
    gpt-oss:20b (~14 GB)          — stronger reasoning when a larger GPU is available.
Smaller/larger Qwen tags (qwen3:4b ~2.5 GB ... qwen3:32b ~20 GB) trade VRAM for capability.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from urllib.parse import urlsplit, urlunsplit

try:  # load a local .env if present (used for keys on the shared/API paths)
    from dotenv import load_dotenv

    load_dotenv()
except Exception:  # pragma: no cover - dotenv is a declared dep; stay defensive
    pass

from pydantic_ai.models import Model
from pydantic_ai.models.openai import OpenAIChatModel
from pydantic_ai.providers.openai import OpenAIProvider

from dlens.agents._models import (
    LlamaCppModel,
    OllamaModel,
    OpenAIModel,
    VLLMModel,
    needs_responses_api,
)

DEFAULT_PROVIDER = "ollama"
DEFAULT_MODEL = "qwen3:8b"
_DEFAULT_PORT = {"ollama": "11434", "vllm": "8000", "llamacpp": "8080"}
# Default model per provider when DLENS_MODEL is not set (local tags vs a hosted name).
_DEFAULT_MODEL_BY_PROVIDER = {
    "ollama": "qwen3:8b",
    "vllm": "qwen3:8b",
    "llamacpp": "qwen3:8b",
    "openai": "gpt-4o-mini",
    "openai_compatible": "qwen3:8b",
}


def _env(name: str) -> str | None:
    """Read an environment variable, treating a missing or blank value as unset.

    ``os.getenv(name, default)`` only falls back when the variable is absent, so a
    ``DLENS_MODEL_PROVIDER=`` line in a ``.env`` file would otherwise produce an
    empty provider instead of the default.
    """
    return (os.getenv(name) or "").strip() or None


@dataclass(frozen=True)
class ModelSettings:
    """Resolved local-model configuration."""

    provider: str = DEFAULT_PROVIDER
    model: str = DEFAULT_MODEL
    port: str | None = None
    base_url: str | None = None
    api_key: str | None = None

    @classmethod
    def from_env(cls) -> "ModelSettings":
        provider = (_env("DLENS_MODEL_PROVIDER") or DEFAULT_PROVIDER).lower()
        # Model default is provider-specific (e.g. gpt-4o-mini for openai), unless set.
        model = _env("DLENS_MODEL") or _DEFAULT_MODEL_BY_PROVIDER.get(provider, DEFAULT_MODEL)
        return cls(
            provider=provider,
            model=model,
            port=_env("DLENS_MODEL_PORT"),
            base_url=_env("DLENS_MODEL_BASE_URL"),
            # OPENAI_API_KEY belongs to the hosted provider only. Falling back
            # to it for a local server or gateway would send that key to
            # another service.
            api_key=_env("DLENS_MODEL_API_KEY")
            or (_env("OPENAI_API_KEY") if provider == "openai" else None),
        )

    def build(self) -> Model:
        """Construct a pydantic-ai model, reusing the dlens model wrappers."""
        if self.provider == "ollama":
            return OllamaModel(model_name=self.model, port=self.port or _DEFAULT_PORT["ollama"])
        if self.provider == "vllm":
            return VLLMModel(
                model_name=self.model,
                port=self.port or _DEFAULT_PORT["vllm"],
                api_key=self.api_key,
            )
        if self.provider == "llamacpp":
            return LlamaCppModel(
                model_name=self.model,
                port=self.port or _DEFAULT_PORT["llamacpp"],
                api_key=self.api_key,
            )
        if self.provider == "openai":
            if needs_responses_api(self.model):
                from pydantic_ai.models.openai import OpenAIResponsesModel

                if self.api_key:
                    return OpenAIResponsesModel(
                        self.model, provider=OpenAIProvider(api_key=self.api_key)
                    )
                return OpenAIResponsesModel(self.model)
            if self.api_key:
                return OpenAIChatModel(self.model, provider=OpenAIProvider(api_key=self.api_key))
            return OpenAIModel(model_name=self.model)
        if self.provider == "openai_compatible":
            # Shared key / remote OpenAI-compatible gateway (e.g. a shared vLLM
            # endpoint or OpenRouter). Switchable for later without code changes.
            if not self.base_url:
                raise ValueError(
                    "provider=openai_compatible requires DLENS_MODEL_BASE_URL "
                    "(and usually DLENS_MODEL_API_KEY)."
                )
            return OpenAIChatModel(
                self.model,
                provider=OpenAIProvider(base_url=self.base_url, api_key=self.api_key or "local"),
            )
        raise ValueError(
            f"Unknown DLENS_MODEL_PROVIDER={self.provider!r} "
            "(expected ollama | vllm | llamacpp | openai | openai_compatible)."
        )

    def describe(self) -> str:
        """One-line, key-safe summary for logs/demos."""
        key = "set" if self.api_key else "none"
        return (
            f"provider={self.provider} model={self.model} "
            f"port={self.port or _DEFAULT_PORT.get(self.provider, '-')} "
            f"base_url={_redact_base_url(self.base_url)} api_key={key}"
        )


def _redact_base_url(url: str | None) -> str:
    """Return a log-safe URL with userinfo, query parameters, and fragments redacted."""
    if not url:
        return "-"
    try:
        parsed = urlsplit(url)
    except ValueError:
        return "<invalid-url>"

    _, at, hostport = parsed.netloc.rpartition("@")
    if url.count("@") != parsed.netloc.count("@"):
        # An "@" outside the host part means an unencoded password: don't guess.
        return "<invalid-url>"
    netloc = f"***@{hostport}" if at else hostport
    return urlunsplit(
        (
            parsed.scheme,
            netloc,
            parsed.path,
            "***" if parsed.query else "",
            "***" if parsed.fragment else "",
        )
    )


def build_model_from_env() -> Model:
    """Build a model from environment variables (defaults to local Ollama qwen3:8b)."""
    return ModelSettings.from_env().build()


# --------------------------------------------------------------------------- #
# Hosted-LLM selection for the AI-Scientist agents (planner / search / judge).
# Local models hallucinate on structured tool output, so these default to a
# hosted model: gpt-5.6-luna (chosen over gpt-5.2 — comparable results, faster,
# ~2-3x cheaper). Override with DLENS_LLM (e.g. DLENS_LLM=gpt-5.2).
# --------------------------------------------------------------------------- #

DEFAULT_LLM = "gpt-5.6-luna"

# Open-weight providers an AI-Scientist agent can opt into (issue #494, milestone 2).
# Each one serves a model the user runs or controls, and reuses the wrappers above:
# Ollama, vLLM, llama.cpp, or any OpenAI-compatible gateway. The hosted OpenAI path
# stays the default and needs no provider.
OPEN_WEIGHT_PROVIDERS = ("ollama", "vllm", "llamacpp", "openai_compatible")


def _llm_model_id(model_id: str | None = None) -> str:
    """Resolve the hosted LLM id: the argument, then DLENS_LLM, then the default.

    A missing, blank or whitespace value counts as unset at every step, so a
    blank ``DLENS_LLM`` line in a ``.env`` file cannot produce an empty model
    name.
    """
    return (model_id or "").strip() or _env("DLENS_LLM") or DEFAULT_LLM


def build_llm(
    model_id: str | None = None,
    *,
    provider: str | None = None,
    port: str | None = None,
    base_url: str | None = None,
    api_key: str | None = None,
) -> Model:
    """Build the LLM for AI-Scientist reasoning.

    Without ``provider`` this is the hosted path and behaves exactly as before
    (reads OPENAI_API_KEY). gpt-5.6* models REQUIRE the OpenAI Responses API: they
    reject function tools on chat completions when reasoning is enabled (HTTP
    400), which breaks pydantic-ai structured output. Other ids use chat
    completions.

    With ``provider`` it builds an open-weight model from the wrappers
    ``build_model_from_env`` already uses, so one agent (the experiment planner)
    can run on a model served locally or on a gateway while the rest of the
    pipeline stays hosted. ``model_id`` then defaults to that provider's tag
    (``qwen3:8b``) and never to ``DLENS_LLM``, which names a hosted model.
    ``port``, ``base_url`` and ``api_key`` fall back to ``DLENS_MODEL_PORT``,
    ``DLENS_MODEL_BASE_URL`` and ``DLENS_MODEL_API_KEY``, and the key otherwise
    becomes the ``"local"`` placeholder. ``OPENAI_API_KEY`` is deliberately not
    used here: it belongs to the hosted model, and every provider on this path
    (including llama.cpp, whose OpenAI client would otherwise read it from the
    environment) must not hand that key to another service.
    """
    name = (provider or "").strip().lower()
    if not name:
        mid = _llm_model_id(model_id)
        if needs_responses_api(mid):
            from pydantic_ai.models.openai import OpenAIResponsesModel

            return OpenAIResponsesModel(mid)
        return OpenAIChatModel(mid)
    if name not in OPEN_WEIGHT_PROVIDERS:
        raise ValueError(
            f"Unknown open-weight provider {provider!r} "
            f"(expected {' | '.join(OPEN_WEIGHT_PROVIDERS)}). "
            "The hosted default takes no provider; use DLENS_LLM for that path."
        )
    return ModelSettings(
        provider=name,
        model=(model_id or "").strip() or _DEFAULT_MODEL_BY_PROVIDER[name],
        port=(port or "").strip() or _env("DLENS_MODEL_PORT"),
        base_url=(base_url or "").strip() or _env("DLENS_MODEL_BASE_URL"),
        api_key=(api_key or "").strip() or _env("DLENS_MODEL_API_KEY") or "local",
    ).build()
