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
| `DLENS_MODEL_PORT` | Optional server port. Defaults are 11434 for Ollama, 8000 for vLLM and 8080 for llama.cpp. |
| `DLENS_MODEL_BASE_URL` | Base URL for the `openai_compatible` provider. |
| `DLENS_MODEL_API_KEY` | API key for `openai` or `openai_compatible`; when omitted, `OPENAI_API_KEY` is used if set. |

These settings configure the model factory `build_model_from_env()`; they do not select the AI-Scientist reasoning model described below. To install and serve a local model, see the [Ollama](../Tutorials/ollama-installation-guide.md) and [llama.cpp](../Tutorials/llama-cpp-guide.md) guides.

## Hosted AI-Scientist model path

The AI-Scientist reasoning agents use `build_llm()`, which defaults to `gpt-5.6-luna`. Set `OPENAI_API_KEY` for authentication and optionally set `DLENS_LLM` to select a different hosted model. This path is used by `run_ai_scientist.py`, `run_paper_experiment.py`, `run_multi_seed.py`, `finish_broader_search.py` and `ArchitectureSearch`.

`DLENS_LLM` is separate from `DLENS_MODEL`: changing the local model settings does not change the hosted AI-Scientist model, and changing `DLENS_LLM` does not change the local model factory.

[Back to the README](../README.md)
