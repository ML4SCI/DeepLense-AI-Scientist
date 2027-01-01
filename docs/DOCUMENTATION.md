# DLens (DeepLense AI Scientist) Technical Documentation
**Last updated: 2026-12-03**

## Table of Contents

1. [High-Level Architecture](#1-high-level-architecture)
2. [Core Framework Components](#2-core-framework-components)
3. [Agent Workflow Design](#3-agent-workflow-design)
4. [Tooling Layer](#4-tooling-layer)
5. [Model Integration](#5-model-integration)
6. [Design Principles](#6-design-principles)
7. [Code Organization Map](#7-code-organization-map)
8. [Developer Usage Guide](#8-developer-usage-guide)
9. [Known Limitations and TODOs](#9-known-limitations-and-todos)

---

## 1. High-Level Architecture

DLens runs machine-learning experiments on simulated gravitational lenses. Pydantic AI agents propose architectures and training changes. Python tools generate images, train and score models, and record the measurements that guide the next experiment. The [Agent Tracker](AGENT_TRACKER.md) lists the implementation and example or test for each role.

The DLens classification paper was presented as a **spotlight talk at the AAAI 2026 Fall Symposium on Parsimonious Scientific Machine Learning**. With 1,800 training images, the search found a 2.54-million-parameter CNN that reached 87.06% accuracy on the held-out test set. The ResNet-34 reference reached 81.00% with 21.28 million parameters. [Published paper](https://ojs.aaai.org/index.php/AAAI-SS/article/view/43459) · [Experiment protocol and results](PAPER_RUN_RESULTS.md) · [Citation](../CITATION.cff)

### Running the offline demo

Run these commands from the repository root with Python 3.12 or later.

```bash
uv sync
uv run python scripts/run_pipeline.py
```

The demo simulates three classes with a mock backend, builds a temporary labeled dataset, runs the experiment loop, and prints a report. It uses scripted models and mock training and inference. Adding `--live` switches the planner and report writer to the configured language model. [Pipeline runner](../scripts/run_pipeline.py)

---

## 2. Core Framework Components

### 2.1 DLensBaseAgent

`DLensBaseAgent` wraps a Pydantic AI `Agent` with a DLens system prompt. Pass a `BaseAgentConfig`, an optional `output_type`, and a `register_tools` callback for agents that call tools. `await agent.arun(query, deps=...)` returns a run result with the validated response in `result.output`. `arun_stream()` logs events and returns the final run result. [Base classes](../src/dlens/agents/_base.py) · [Streaming example](../scripts/simple_agent_stream.py)

### 2.2 DLensConversationalAgent

`create_session()` returns a session ID. Pass that ID to successive `arun()` calls to reuse message history or to `clear_session()` to clear it. The simulation agent extends this mechanism to resume a pending tool call after plan approval. [Session store](../src/dlens/memory/session_store.py) · [Simulation agent](../src/dlens/agents/_data_simulation.py)

### 2.3 BaseAgentConfig

The required fields are `name`, `description`, and `model`. Optional fields include `custom_system_prompt`, `max_history_messages` (default 10), and `debug` (default false).

### 2.4 AbstractBaseAgent

`AbstractBaseAgent` provides a generic input/output interface for custom workflows. The classification runners use the concrete `ArchitectureSearch` and `ExperimentLoop` coordinators described below.

### 2.5 OutputSchema

`OutputSchema` adds a required `reasoning` string to a Pydantic model. An agent can also use a domain-specific model directly as its output type. For example, the experiment planner returns a `PlannerDecision`. [Planner implementation](../src/dlens/agents/_experiment_planner.py)

---

## 3. Agent Workflow Design

### 3.1 Simulation

`DataSimulationAgent` turns a request into a typed `SimConfig`, asks for clarification when needed, and presents a plan for approval. If the model proposes several runs in one turn, `approve()` runs only the plan that was shown; the others are denied, and the model proposes them again one at a time. The approved tool call writes NumPy images and a `metadata.json` file and returns a `SimOutput`. `metadata.json` is written atomically as strict JSON (non-finite floats raise `ValueError`). `execute_simulation` also takes an optional `seed`, a non-negative Python or NumPy integer that is checked before anything is rendered: the same config and seed give the same images, and the seed is written to a `seed.json` next to `metadata.json` (unseeded runs write no `seed.json`). Image *i* depends only on the seed and *i*, so a single image can be regenerated on its own, as described in `image_seed` in the backends module. Instead of one `axion_mass`, a vortex can take `axion_mass_range=(lo, hi)` in eV: each image then gets its own mass, drawn log-uniformly as DeepLenseSim's Model I recipe does with `(1e-24, 1e-22)`, from a stream of its own that depends only on the seed and *i*. The masses are recorded by filename in `metadata.json`, or in `manifest.json` for a dataset plan. Select `deeplense` for the installed DeepLenseSim backend or `mock` for synthetic demo data. In `auto` mode the backend depends on whether DeepLenseSim is importable. [Simulation demo](../scripts/data_simulation_demo.py) · [Backends](../src/dlens/tools/_sim_backends.py)

Model_II and Model_III images rendered with DeepLenseSim have no noise and twice the model's flux, because DeepLenseSim's `simple_sim_2()` computes the noise but doesn't add it, and returns the model image added to itself. We haven't measured the effect on accuracy.

A separate path generates a lenstronomy script from a physics description and validates its output image. The live code-generation demo runs the script in Docker. Its optional `--two-stage` mode first extracts and validates lens parameters, then checks whether the generated code uses those values. [Code-generation demo](../scripts/simulation_codegen_demo.py) · [Sandbox setup](../sandbox/README.md) · [Parameter validation](PARAMETER_EXTRACTION.md)

### 3.2 Classification and experiment planning

| Runner | Inputs and behavior |
| --- | --- |
| [Classification](../scripts/run_classification.py) | Reads `train/` and `val/` under `--data-root`. Runs the model-design, training, inference, and analysis agents once using PyTorch. The runner takes the measured results from the tools. |
| [Architecture search and tuning](../scripts/run_ai_scientist.py) | Reads `train_small/` and `val/` by default. A generator proposes architectures and a judge shortlists them. Short PyTorch training runs determine the winner by validation accuracy. The planner then tunes that architecture. |
| [Paper experiment](../scripts/run_paper_experiment.py) | Tunes the search winner and a ResNet-34 reference. The runner chooses each checkpoint by validation accuracy and evaluates both on a separate test set once both tuning runs finish. |

`ExperimentLoop` calls the training and inference backends directly, computes analysis metrics, and appends each run to `ExperimentState`. The planner gets a compact history with accuracy, confusion, and per-class metrics. The loop validates changes before applying them. It can stop on a planner decision, convergence, stalled validation accuracy, or the iteration limit. A small training–validation gap counts as convergence only when validation accuracy stays above the configured floor and within the allowed drop from its previous best. [Loop implementation](../src/dlens/agents/_experiment_loop.py) · [Planner strategy](EXPERIMENT_PLANNER.md)

To run the paper protocol, supply the Model I training and validation directories under `--data-root` and a separate test directory under `--test-root`. The default class prefixes are `no_sub`, `cdm`, and `axion`, with filenames such as `cdm_0000.npy`. Set `OPENAI_API_KEY` in the environment. The command below selects the model used in the published run.

```bash
DLENS_LLM=gpt-5.2 uv run python scripts/run_paper_experiment.py \
  --data-root /path/to/model1 --test-root /path/to/model1_test
```

The runner writes `paper_run.json` under the data root by default. The repository includes the recorded run and follow-up evaluations of architecture ranking and planner decisions. [Recorded run](paper_run.json) · [Agent reliability](AGENT_RELIABILITY.md)

### 3.3 Super-resolution

The super-resolution runner trains candidate models on paired low- and high-resolution grayscale images at 2× scale. It compares validation PSNR and SSIM against a baseline measured on the same image pairs. Planning and selection are deterministic by default. With `--use-llm`, agents propose candidates, select epoch budgets, tune models, and judge eligible checkpoints. The runner saves state for resuming experiments. [Data layout, baseline, and commands](SR_WORKFLOW.md)

---

## 4. Tooling Layer

| Capability | Implementation |
| --- | --- |
| Simulation | `execute_simulation` accepts a validated configuration, calls the backend, and writes images and run metadata. The Slurm helper can generate a batch script and check it for later submission. [Simulation runner](../src/dlens/tools/_sim_runner.py) · [Slurm helper](../src/dlens/tools/_slurm.py) |
| Classification | The training and inference protocols have mock and nearest-centroid implementations. The search and paper runners explicitly select the PyTorch backends. [Training](../src/dlens/tools/_training.py) · [Inference](../src/dlens/tools/_inference.py) · [PyTorch](../src/dlens/tools/_torch_backends.py) |
| Metrics | `compute_analysis` calculates accuracy, a confusion matrix, per-class precision, recall and F1, and macro AUC where defined. The super-resolution workflow measures PSNR and SSIM. [Classification metrics](../src/dlens/tools/_analysis.py) · [Super-resolution metrics](../src/dlens/sr_metrics.py) |
| External tools | `AbstractBaseTool` provides a typed interface. `RestClient` handles HTTP requests and retries. `mcp_rest_tool` registers a Python function with FastMCP, runs synchronous functions in a worker thread, and serializes results. [Tool interface](../src/dlens/tools/_base.py) · [HTTP client](../src/dlens/tools/_rest_client.py) · [MCP adapter](../src/dlens/tools/_mcp_wrapper.py) |

---

## 5. Model Integration

| Workflow | Configuration |
| --- | --- |
| Agents using `build_model_from_env()`, the live pipeline demo, and LLM-assisted super-resolution | Set `DLENS_MODEL_PROVIDER` and `DLENS_MODEL`. With neither set, DLens uses `qwen3:8b` on Ollama. Other provider values are `llamacpp`, `vllm`, `openai`, and `openai_compatible`. The compatible endpoint requires `DLENS_MODEL_BASE_URL`. |
| Combined architecture search and tuning | Uses a hosted OpenAI model via `build_llm()`. Set `OPENAI_API_KEY`. The runner accepts `--llm` or `DLENS_LLM` to override its default. |
| Standalone classification and paper runners | Classification takes an OpenAI model via `--model`. The paper runner checks that `DLENS_LLM=gpt-5.2`. |

The local server ports default to 11434 for Ollama, 8080 for llama.cpp, and 8000 for vLLM. Set `DLENS_MODEL_PORT` to override them when using the environment-driven configuration. [Configuration](../src/dlens/config.py) · [Model wrappers](../src/dlens/agents/_models.py) · [Example environment](../.env.example)

---

## 6. Design Principles

- **Typed handoffs.** `DatasetRef` identifies images on disk. `ArchitectureSpec` and `TrainingConfig` describe what to train. `ExperimentState` records results and planner decisions across iterations. [Domain schemas](../src/dlens/schemas/)
- **Measured results.** In the standalone classification runner, train, inference, and analysis tools retain their full results on the agent dependencies. The runner uses these values for reporting. [Classification runner](../scripts/run_classification.py)
- **Validation-based selection.** In the paper experiment the judge decides which candidates receive training time. Measured validation accuracy determines the search winner. [Architecture search](../src/dlens/agents/_architecture_search.py)

---

## 7. Code Organization Map

| Location | Contents |
| --- | --- |
| [agents](../src/dlens/agents/) and [prompts](../src/dlens/prompts/) | Agent implementations, workflow coordinators, scripted models for offline runs, and task instructions |
| [schemas](../src/dlens/schemas/) and [tools](../src/dlens/tools/) | Typed inputs and results, simulation and PyTorch backends, metrics, sandbox execution, and REST/MCP adapters |
| [memory](../src/dlens/memory/) | In-process conversational session history |
| [dlens](../src/dlens/) and [data](../src/dlens/data/) | Super-resolution models, training, losses, selection, metrics, visual comparisons, and paired-image loading |
| [scripts](../scripts/) and [baselines](../baselines/atal_gupta/) | Workflow entry points, evaluation scripts, and the iterative super-resolution baseline |
| [tests](../tests/) and [CI workflows](../.github/workflows/) | Tests for schemas, backends, agents, orchestration, and super-resolution |
| [Tutorials](../Tutorials/) | Local Ollama and llama.cpp setup guides |

---

## 8. Developer Usage Guide

### 8.1 Creating a New Agent

This example uses Pydantic AI’s test model to exercise a typed response offline. To use a configured model for real requests, pass `build_model_from_env()` from `dlens.config` as the model.

```python
import asyncio

from pydantic_ai.models.test import TestModel

from dlens.agents import BaseAgentConfig, DLensBaseAgent, OutputSchema


class ImageShape(OutputSchema):
    height: int
    width: int


config = BaseAgentConfig(
    name="Image shape reader",
    description="Extract the dimensions stated in an image description.",
    model=TestModel(custom_output_args={
        "height": 64, "width": 64, "reasoning": "The image is 64 by 64 pixels."
    }),
)
agent = DLensBaseAgent(config=config, output_type=ImageShape)
result = asyncio.run(agent.arun("The image is 64 by 64 pixels."))
print(result.output.height, result.output.width)
```

### 8.2 Adding a New MCP Tool

This example registers a search function with an MCP server. A client calling `search_images` supplies the query, and the adapter calls the REST function.

```python
from mcp.server.fastmcp import FastMCP

from dlens.tools import RestClient, mcp_rest_tool

mcp = FastMCP("Astronomy tools")
client = RestClient()


def search_images(query: str) -> dict | None:
    """Search the NASA image library."""
    return client.get_json("https://images-api.nasa.gov/search", params={"q": query})


mcp_rest_tool(mcp=mcp, name="search_images", rest_fn=search_images)
```

To give these tools to an agent, wrap the server in a Pydantic AI `MCPToolset` and pass it in `toolsets`. Here `config` is a `BaseAgentConfig`, as in §8.1:

```python
from pydantic_ai.mcp import MCPToolset

from dlens.agents import DLensBaseAgent

toolset = MCPToolset(mcp)
agent = DLensBaseAgent(config=config, toolsets=[toolset])
```

[`example_mcp_server.py`](../src/dlens/tools/example_mcp_server.py) follows the same pattern and exports its toolset as `EXAMPLE_TOOLSET`.

### 8.3 Running Tests

```bash
uv sync
uv run pytest
```

---

## 9. Known Limitations and TODOs

- Conversational sessions use in-memory storage scoped to the agent instance. [Session store](../src/dlens/memory/session_store.py)
- The classification PyTorch backend selects Apple MPS when available and otherwise uses CPU. [Device selection](../src/dlens/tools/_torch_backends.py)
- Simulation code generation checks execution and image properties. The two-stage path adds checks for supported parameter values in the script. [Parameter extraction and checks](PARAMETER_EXTRACTION.md)
- `OutlinesLlamaCppModel` relies on an integration removed in Pydantic AI v2. For a running llama.cpp server, use the `llamacpp` provider. [Wrapper implementation](../src/dlens/agents/_models.py)

---

## Appendix: Dependencies

| Package | Purpose |
|---------|---------|
| `torch` | Classification and super-resolution training and inference |
| `numpy` | Simulation images, datasets, and metrics |
| `pydantic-ai` | Agent framework |
| `pydantic` | Data validation |
| `mcp` | Model Context Protocol |
| `llama-cpp-python` | Optional local LLM bindings (`uv sync --extra llamacpp`) |
| `outlines` | Constrained decoding |
| `loguru` | Logging |
| `requests` | HTTP client |
| `xmltodict` | XML parsing |
| `pandas` | Data manipulation |
| `numba` | JIT compilation |
