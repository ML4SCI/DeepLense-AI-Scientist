<p align="center">
  <picture>
    <source media="(prefers-reduced-motion: reduce)" srcset="docs/assets/deeplense-header.png">
    <img src="docs/assets/deeplense-header.webp" width="100%" alt="DeepLense — a simulated gravitational lens in brightness relief.">
  </picture>
</p>

<h1 align="center">DLens</h1>
<h3 align="center">DeepLense AI Scientist</h3>

<p align="center">
Agentic AI for autonomous scientific workflows in gravitational lensing research
</p>

<div align="center">
  <a href="https://www.python.org/"><img src="https://img.shields.io/badge/Python-3.12%2B-3776AB?logo=python&logoColor=white" alt="Python"></a>
  <a href="https://ai.pydantic.dev/"><img src="https://img.shields.io/badge/Pydantic-AI-E92063?logo=pydantic&logoColor=white" alt="Pydantic AI"></a>
  <a href="https://deeplense.org/"><img src="https://img.shields.io/badge/DeepLense-ML4SCI-blueviolet?logo=telescope&logoColor=white" alt="DeepLense"></a>
  <a href="https://ojs.aaai.org/index.php/AAAI-SS/article/view/43459"><img src="https://img.shields.io/badge/AAAI%202026-Spotlight-7C3AED" alt="AAAI 2026 Spotlight"></a>
</div>

<p align="center">
  <a href="https://deeplense.org/"><strong>DeepLense Website</strong></a> ·
  <a href="./docs/DOCUMENTATION.md"><strong>Technical Documentation</strong></a> ·
  <a href="./docs/AGENT_TRACKER.md"><strong>Agent Tracker</strong></a>
</p>

## Overview

DLens is a multi-agent framework for autonomously orchestrating scientific workflows in gravitational lensing research. It provides agentic capabilities for reasoning, decision-making, and workflow automation, enabling LLM-powered agents to coordinate complex multi-step processes with minimal human supervision.

## Publication

DLens was presented as a **spotlight talk at the AAAI 2026 Fall Symposium on Parsimonious Scientific Machine Learning** and published in the *Proceedings of the AAAI Symposium Series*. [Read the paper](https://ojs.aaai.org/index.php/AAAI-SS/article/view/43459) · [Symposium program](https://sites.google.com/view/parsciml-fss26/)

## Reproducing the paper

The code and results behind the paper are preserved in the [DLens: AAAI 2026 Fall Symposium](https://github.com/ML4SCI/DeepLense-AI-Scientist/releases/tag/dlens-aaai-fss-2026) release. `main` keeps improving and may behave differently, so start from that tag:

```bash
git checkout dlens-aaai-fss-2026
```

The release notes list which commit produced each result in the paper.

## Technical Foundation

DLens is built as an abstraction layer over [Pydantic AI](https://ai.pydantic.dev/), leveraging its type-safe agent framework to create robust, composable agentic workflows. This foundation provides structured data validation, seamless integration with language models, and a clean API for building complex multi-agent systems.

## Design Guidelines

DLens is designed to operate primarily with **locally hosted or on-premise language models**, avoiding dependencies on third-party model services. System prompts are **constrained, focused, and information-dense**, minimizing context usage to reduce both computational overhead and the risk of hallucination.

DLens follows a **divide-and-conquer approach** to agent design. Complex tasks are decomposed into smaller, well-scoped subproblems, each handled by a dedicated agent or a single LLM call. This improves reliability, reduces cognitive load on individual models, and enables more predictable and debuggable workflows.

For complex multi-tool-use agents that require larger LLMs with API access, DLens also supports a **ReAct (Reasoning + Acting) framework**, enabling iterative reasoning-action loops where agents can plan, execute tools, observe results, and adapt their strategy across multiple steps.

## Configure models
DLens has two model-configuration paths. Copy `.env.example` to `.env` and set
the variables for the workflows you plan to run:
```bash
cp .env.example .env
```
On Windows PowerShell, use `Copy-Item .env.example .env`. The configuration
module loads values from `.env` when `dlens.config` is imported. Do not commit
`.env` or put real API keys in `.env.example`.

### Local model path
Agents and workflows that call `build_model_from_env()` use the local-model
settings below. The defaults select Ollama with `qwen3:8b`.
| Variable | Purpose |
|---|---|
| `DLENS_MODEL_PROVIDER` | provider: ollama (default), vllm, llamacpp, openai, or openai_compatible. |
| `DLENS_MODEL` | Model name or tag. Defaults to qwen3:8b for the local providers. |
| `DLENS_MODEL_PORT` | Optional server port. Defaults are 11434 for Ollama, 8000 for vLLM, and 8080 for llama.cpp. |
| `DLENS_MODEL_BASE_URL` | Base URL for the openai_compatible provider. |
| `DLENS_MODEL_API_KEY` | API key for openai or openai_compatible; when omitted, OPENAI_API_KEY is used if set. |

These settings configure the model factory `build_model_from_env()`; they do
not select the AI-Scientist reasoning model described below.

### Hosted AI-Scientist model path
The AI-Scientist reasoning agents use `build_llm()`, which defaults to
`gpt-5.6-luna`. Set `OPENAI_API_KEY` for authentication and optionally set
`DLENS_LLM` to select a different hosted model. This path is used by
`run_ai_scientist.py`, `run_paper_experiment.py`, `run_multi_seed.py`,
`finish_broader_search.py`, and `ArchitectureSearch`.

`DLENS_LLM` is separate from `DLENS_MODEL`: changing the local model settings
does not change the hosted AI-Scientist model, and changing `DLENS_LLM` does
not change the local model factory.

# Quick Start

This guide walks you through setting up the `dlens` library.

## 1. Install `uv`

`uv` is a fast Python package and environment manager used by this project.

### macOS / Linux

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

### Windows

Do yourself a favor and switch to Linux or macOS.

_(But if you insist: `powershell -c "irm https://astral.sh/uv/install.ps1 | iex"`)_

Restart your terminal, then verify:

```bash
uv --version
```

## 2. Clone the repository

```bash
git clone https://github.com/ML4SCI/DeepLense-AI-Scientist.git
cd DeepLense-AI-Scientist
```

## 3. Create a virtual environment

```bash
uv venv
source .venv/bin/activate  # macOS/Linux
# .venv\Scripts\activate   # Windows
```

## 4. Install the package and dependencies

```bash
uv sync            # installs everything, including torch
```

`uv pip install -e .` works too. `torch` is a **main** dependency, not an extra:
the AI-Scientist pipeline's training/inference backends need it, so a plain
`uv sync` is all a fresh clone requires.

**Verified environments** (offline suite + both live pipelines):

| Python | torch | Notes |
|---|---|---|
| 3.12.13 | 2.x | the interpreter the paper results were produced on |
| 3.14.5 | 2.13.0 | also verified end to end; Apple-Silicon MPS detected and used |

The repository's `.python-version` file pins Python 3.12, the interpreter the paper
runs used, so `uv venv`, `uv sync` and `uv run` use 3.12 and download it if needed.
To use another supported version, set it in your shell first, for example
`export UV_PYTHON=3.14`, then run `uv sync`.

## 5. Run the sanity check or pytest

```bash
uv run python scripts/sanity_check.py
```

Or run the test suite:

```bash
uv run pytest
```

## Super-resolution workflow

DLens also supports x2 grayscale super-resolution experiments. Train and evaluate
the compact iterative autoencoder baseline for 50 epochs on the same paired dataset before
running the SR scientist. See the [super-resolution workflow guide](docs/SR_WORKFLOW.md)
for the data contract, baseline and scientist commands, validation checks,
and report generation.

## Citation

If you use DLens in your research, please cite the paper. [AAAI publication record](https://doi.org/10.1609/aaaiss.v10i1.43459)

```bibtex
@article{salunke2026dlens,
  author  = {Amol Salunke, Aatmaj and Anand, Mywish and Kumbam, Pranath Reddy
             and Toomey, Michael W. and V. Gleyzer, Sergei},
  title   = {{DLens}: Closed-Loop {AI} Agents for Parsimonious Scientific
             Machine Learning in Dark Matter Gravitational Lensing},
  journal = {Proceedings of the AAAI Symposium Series},
  year    = {2026},
  volume  = {10},
  number  = {1},
  pages   = {586--591},
  doi     = {10.1609/aaaiss.v10i1.43459},
  url     = {https://ojs.aaai.org/index.php/AAAI-SS/article/view/43459}
}
```
