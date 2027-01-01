# Model configuration

DLens has two model-configuration paths: a local model factory for the pipeline agents, and a hosted model for the AI-Scientist reasoning agents. Copy `.env.example` to `.env` and set the variables for the workflows you plan to run:

```bash
cp .env.example .env
```

On Windows PowerShell, use `Copy-Item .env.example .env`. The configuration module loads values from `.env` when `dlens.config` is imported. Do not commit `.env` or put real API keys in `.env.example`.

## Local model path

Agents and workflows that call `build_model_from_env()` use the local-model settings below. The defaults select Ollama with `qwen3:8b`.

| Variable | Purpose |
|---|---|
| `DLENS_MODEL_PROVIDER` | Provider: `ollama` (default), `vllm`, `llamacpp`, `openai` or `openai_compatible`. |
| `DLENS_MODEL` | Model name or tag. Defaults to `qwen3:8b` for the local providers. |
| `DLENS_MODEL_PORT` | Optional port number (1–65535; do not include a host or URL path). Defaults are 11434 for Ollama, 8000 for vLLM and 8080 for llama.cpp. |
| `DLENS_MODEL_BASE_URL` | Base URL for the `openai_compatible` provider. |
| `DLENS_MODEL_API_KEY` | API key for `openai`, `openai_compatible`, `llamacpp` or `vllm`; `ollama` does not use it. When omitted, `OPENAI_API_KEY` is used only for `openai`, and `llamacpp` and `vllm` send the placeholder `local`. |

These settings configure the model factory `build_model_from_env()`; they do not select the AI-Scientist reasoning model described below. To install and serve a local model, see the [Ollama](../Tutorials/ollama-installation-guide.md) and [llama.cpp](../Tutorials/llama-cpp-guide.md) guides.

## Hosted AI-Scientist model path

The AI-Scientist reasoning agents use `build_llm()`, which defaults to `gpt-5.6-luna`. Set `OPENAI_API_KEY` for authentication and optionally set `DLENS_LLM` to select a different hosted model. This path is used by `run_ai_scientist.py`, `run_paper_experiment.py`, `run_multi_seed.py`, `finish_broader_search.py` and `ArchitectureSearch`.

`DLENS_LLM` is separate from `DLENS_MODEL`: changing the local model settings does not change the hosted AI-Scientist model, and changing `DLENS_LLM` does not change the local model factory.

### Open-weight planner (opt-in)

`scripts/run_ai_scientist.py` can run Phase B's planner on an open-weight model you serve yourself, while Phase A (the architecture generator and judge) stays on the hosted model. It is opt-in and the default is unchanged:

```bash
uv run python scripts/run_ai_scientist.py --data-root /path/to/model1 \
    --planner-provider ollama --planner-model qwen3:8b
```

| Option | Purpose |
|---|---|
| `--planner-provider` | `ollama`, `vllm`, `llamacpp` or `openai_compatible`. Phase B only. |
| `--planner-model` | Model id or tag. Defaults to the provider's tag (`qwen3:8b`), never to `DLENS_LLM`. |
| `--planner-port` | Port of the local server. Defaults to the provider's (11434, 8000, 8080). Not used with `openai_compatible`, which takes a base URL. |

`build_llm(model_id, provider=...)` builds these from the same wrappers as `build_model_from_env()`. When the options are not passed, `DLENS_MODEL_PORT`, `DLENS_MODEL_BASE_URL` and `DLENS_MODEL_API_KEY` supply the server settings. The planner keeps the typed `PlannerDecision` output and the existing retries: if the local model still cannot produce a valid decision, the run fails rather than falling back to the hosted model. Serve the model first with the [Ollama](../Tutorials/ollama-installation-guide.md) or [llama.cpp](../Tutorials/llama-cpp-guide.md) guide.

[Back to the README](../README.md)
