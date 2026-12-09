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

`uv` picks the newest interpreter satisfying `requires-python = ">=3.12"`. Pin one
explicitly with `uv venv --python 3.12` if you want to match the paper runs.

## Configure models

Copy `.env.example` to `.env` to keep your settings in one place. `src/dlens/config.py`
loads `.env` automatically, and `.env` is ignored by Git. The local Ollama, vLLM,
and llama.cpp paths do not require an OpenAI API key; hosted providers may require
their own key. Keep any key private in your own `.env`. Never share it, add it to
`.env.example`, or commit it.

### ModelSettings path

The local-agent settings are `DLENS_MODEL_PROVIDER`, `DLENS_MODEL`,
`DLENS_MODEL_PORT`, `DLENS_MODEL_BASE_URL`, and `DLENS_MODEL_API_KEY`. The defaults
are Ollama and `qwen3:8b`. Supported providers are `ollama`, `vllm`, `llamacpp`,
`openai`, and `openai_compatible`. `DLENS_MODEL_PORT` overrides a local server's
port; `DLENS_MODEL_BASE_URL` is used by `openai_compatible`. Set
`DLENS_MODEL_API_KEY` for a keyed provider, or use `OPENAI_API_KEY` as its fallback.

This path is used by `scripts/run_pipeline.py --live` and
`scripts/run_sr_scientist.py --use-llm`.

### Hosted AI-Scientist path

The hosted reasoning scripts use `OPENAI_API_KEY` and `DLENS_LLM`. The default
model is `gpt-5.6-luna`; `scripts/run_ai_scientist.py` also accepts `--llm` to
override it. These specific scripts require an OpenAI API key:
`scripts/run_ai_scientist.py`, `scripts/run_paper_experiment.py`,
`scripts/run_multi_seed.py`, and `scripts/finish_broader_search.py`.
`ArchitectureSearch` also uses this hosted path.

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
