<p align="center">
  <picture>
    <source media="(prefers-reduced-motion: reduce)" srcset="docs/assets/deeplense-header.png">
    <img src="docs/assets/deeplense-header.webp" width="100%" alt="DeepLense — a simulated gravitational lens in brightness relief.">
  </picture>
</p>

<h1 align="center">DLens</h1>
<h3 align="center">DeepLense AI Scientist</h3>

<p align="center">
Closed loop AI agents that discover compact models for dark matter gravitational lensing
</p>

<p align="center">
  <a href="https://github.com/ML4SCI/DeepLense-AI-Scientist/actions/workflows/ci.yml"><img src="https://github.com/ML4SCI/DeepLense-AI-Scientist/actions/workflows/ci.yml/badge.svg?branch=main" alt="CI"></a>
  <a href="https://www.python.org/"><img src="https://img.shields.io/badge/Python-3.12%2B-3776AB?logo=python&logoColor=white" alt="Python 3.12+"></a>
  <a href="LICENSE"><img src="https://img.shields.io/github/license/ML4SCI/DeepLense-AI-Scientist" alt="MIT license"></a>
  <a href="https://github.com/ML4SCI/DeepLense-AI-Scientist/releases"><img src="https://img.shields.io/github/v/release/ML4SCI/DeepLense-AI-Scientist?label=release" alt="Latest release"></a>
  <a href="https://ojs.aaai.org/index.php/AAAI-SS/article/view/43459"><img src="https://img.shields.io/badge/AAAI%202026-Spotlight-7C3AED" alt="AAAI 2026 Spotlight"></a>
  <a href="https://github.com/ML4SCI/DeepLense-AI-Scientist/issues?q=is%3Aissue%20is%3Aopen%20label%3A%22good%20first%20issue%22%20no%3Aassignee"><img src="https://img.shields.io/github/issues-search?query=repo%3AML4SCI%2FDeepLense-AI-Scientist%20is%3Aissue%20is%3Aopen%20label%3A%22good%20first%20issue%22%20no%3Aassignee&label=good%20first%20issues&color=7057ff" alt="Good first issues"></a>
</p>

<p align="center">
  <a href="https://ojs.aaai.org/index.php/AAAI-SS/article/view/43459"><strong>Paper</strong></a> ·
  <a href="./docs/DOCUMENTATION.md"><strong>Documentation</strong></a> ·
  <a href="./docs/AGENT_TRACKER.md"><strong>Agent Tracker</strong></a> ·
  <a href="https://deeplense.org/"><strong>DeepLense</strong></a>
</p>

<p align="center">
  Follow&nbsp;
  <a href="https://www.linkedin.com/company/deeplense/" title="Follow DeepLense on LinkedIn"><img src="docs/assets/social-linkedin.svg" width="16" height="16" align="absmiddle" alt="">&nbsp;LinkedIn</a>&nbsp;&nbsp;·&nbsp;
  <a href="https://x.com/DeepLenseAI" title="Follow DeepLense on X"><img src="docs/assets/social-x.svg" width="16" height="16" align="absmiddle" alt="X"></a>&nbsp;&nbsp;·&nbsp;
  <a href="https://bsky.app/profile/deeplense.org" title="Follow DeepLense on Bluesky"><img src="docs/assets/social-bluesky.svg" width="16" height="16" align="absmiddle" alt="">&nbsp;Bluesky</a>
</p>

## What it does

DLens is a multi-agent framework, built on [Pydantic AI](https://ai.pydantic.dev/), that runs machine learning experiments on simulated strong gravitational lenses. Language-model agents make the decisions; Python tools do the work and compute every metric.

- **Simulates lenses.** It generates labelled lensing images with [DeepLenseSim](https://github.com/mwt5345/DeepLenseSim) (lenstronomy and pyHalo), or writes its own lenstronomy script, runs it in a sandbox and checks the image.
- **Searches for compact architectures.** An LLM proposes candidate networks, a judge shortlists them and PyTorch trains each one. Measured validation accuracy picks the winner.
- **Tunes in a closed loop.** A ReAct planner reads compact training and validation metrics and proposes one change at a time, such as data augmentation, until a stopping rule is met.
- **Keeps reasoning and data apart.** Agents pass typed Pydantic schemas to each other, never raw image arrays, so prompts stay small.

<p align="center"><b>Simulate lenses</b> → <b>Search architectures</b> → <b>Train and score</b> ⇄ <b>Planner</b> → <b>Test once and report</b></p>

The planner either proposes a change, and the model is trained and scored again, or stops the loop. The [workflow design](docs/WORKFLOW_DESIGN.md) has the full diagram of the paper run.

## Results

DLens was presented as a **spotlight talk at the AAAI 2026 Fall Symposium on Parsimonious Scientific Machine Learning** and published in the *Proceedings of the AAAI Symposium Series*. [Read the paper](https://ojs.aaai.org/index.php/AAAI-SS/article/view/43459) · [Symposium program](https://sites.google.com/view/parsciml-fss26/)

On a three-class dark matter substructure benchmark (no substructure, cold dark matter and ultralight axion dark matter) with 1,800 training images, the search found a compact CNN, `cnn_medium_s4`, that beats a ResNet-34 baseline with 8.4× fewer parameters (Table 2 of the paper):

| Model | Test accuracy | Test ROC-AUC |
|---|---:|---:|
| DLens CNN, 2.54M parameters | **87.06%** | **0.9700** |
| ResNet-34, 21.28M parameters | 81.00% | 0.9293 |

Both models were scored once on a separate 1,800-image test set. The complete search and tuning pipeline ran in 21.0 minutes on a single workstation. [Protocol and per-class results](docs/PAPER_RUN_RESULTS.md)

[HSC/HST 2× super-resolution results](docs/sr_results/hsc_hst_bb358f6/README.md)

## Quick start

After the two install steps, everything in this section runs offline, with no API key, GPU or network.

**1. Install [uv](https://docs.astral.sh/uv/)**, the package manager this project uses.

macOS and Linux:

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

Windows (PowerShell):

```powershell
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
```

Restart your terminal, then check that `uv --version` works.

**2. Clone the repository and install it.** You only need git (no C/C++ compiler is required for the default install; a compiler is only needed if you install the optional `llamacpp` bindings with `uv sync --extra llamacpp`).

```bash
git clone https://github.com/ML4SCI/DeepLense-AI-Scientist.git
cd DeepLense-AI-Scientist
uv sync
```

`uv sync` creates the environment, downloads Python 3.12 if you don't have it, and installs every dependency, including PyTorch (a large download). The repository pins Python 3.12 in `.python-version`, the version CI and the paper runs use.

**3. Run the whole pipeline offline.**

```bash
uv run python scripts/run_pipeline.py
```

It simulates three classes with a mock backend, trains and scores a model with mock backends, lets a scripted planner make one change, then prints a report and `PASSED`. It takes a few seconds.

**4. Run the test suite.**

```bash
uv run pytest
```

`uv run` uses the project environment automatically. To activate it yourself, run `source .venv/bin/activate` on macOS or Linux, or `.venv\Scripts\Activate.ps1` in Windows PowerShell.

Two more offline demos show single agents:

- `scripts/data_simulation_demo.py`: the simulation agent clarifies a request, waits for plan approval and runs a mock simulation.
- `scripts/simulation_codegen_demo.py`: the code-generation agent writes a simulation script, runs it in a local sandbox and validates the image.

Each of the three scripts takes `--live` to use a real model instead; its `--help` says which model and services it needs.

## Agents

| Stage | Agents |
|---|---|
| Simulation | `DataSimulationAgent`, plus code generation with `SimulationCodegenAgent`, `ParamExtractionAgent` and `TwoStageSimulationAgent` |
| Model design | `ModelDesignAgent`, plus architecture search with `ArchitectureGenerator`, `ArchitectureJudge` and `ArchitectureSearch` |
| Training, inference and analysis | `TrainAgent`, `InferAgent` and `AnalysisAgent` |
| Experiment planning | `ExperimentPlanner`, run by `ExperimentLoop` |
| Reporting | `ReportAgent` |
| Super-resolution | `SRGenerator`, `SREpochPlanner`, `SRPlanner` and `SRJudge` |

The [Agent Tracker](docs/AGENT_TRACKER.md) links each agent to its source code and tests.

**Design principles**

- **Local first.** DLens is designed to run with locally hosted models, with no dependency on third-party model services. Hosted APIs are supported where a larger model is needed.
- **Small, focused agents.** Each task is split into well-scoped steps, handled by a dedicated agent or a single LLM call with a short, information-dense prompt. Agents that need several tool calls use a ReAct loop.
- **Measured results.** Metrics come from the tools, and measured validation accuracy, not the LLM, decides which model wins.

## Configure models

DLens works with local models (Ollama with `qwen3:8b` by default, or vLLM and llama.cpp) and with OpenAI or OpenAI-compatible APIs. The AI-Scientist reasoning agents use a hosted model, `gpt-5.6-luna` by default, and need `OPENAI_API_KEY`. Copy the example settings and fill in what you need:

```bash
cp .env.example .env
```

[Model configuration](docs/CONFIGURATION.md) lists every variable and links the guides for serving a local model.

## Running real experiments

- **Classification experiments:** [paper run results](docs/PAPER_RUN_RESULTS.md) describes the protocol, and [dataset generation](scripts/gen_model1_dataset.py) builds the DeepLense Model I images it uses. The live runners need `OPENAI_API_KEY`.
- **Super-resolution:** the [super-resolution workflow guide](docs/SR_WORKFLOW.md) covers x2 grayscale experiments. Train and evaluate the compact iterative autoencoder baseline for 50 epochs on the same paired dataset before running the SR scientist.
- **Live simulation code generation:** the [sandbox guide](sandbox/README.md) builds the Docker image the code-generation agent runs its scripts in.

## Reproducing the paper

The code and results behind the paper are preserved in the [DLens: AAAI 2026 Fall Symposium](https://github.com/ML4SCI/DeepLense-AI-Scientist/releases/tag/dlens-aaai-fss-2026) release. `main` keeps improving and may behave differently, so start from that tag:

```bash
git checkout dlens-aaai-fss-2026
uv sync --python 3.12
```

The tag predates the `.python-version` pin, so `--python 3.12` keeps the environment on Python 3.12, the version the paper results were produced on. The release notes list which commit produced each result in the paper.

## Documentation

| Guide | What it covers |
|---|---|
| [Technical documentation](docs/DOCUMENTATION.md) | Architecture, core classes, tools and the developer guide |
| [Workflow design](docs/WORKFLOW_DESIGN.md) | The paper pipeline, step by step |
| [Agent Tracker](docs/AGENT_TRACKER.md) | Every agent, with its source code and tests |
| [Model configuration](docs/CONFIGURATION.md) | Settings for local and hosted models |
| [Paper run results](docs/PAPER_RUN_RESULTS.md) | Protocol, tuning trajectories and per-class metrics |
| [Model I reading notes](docs/model1_reading_notes.md) | Dated notes on how to read the published Model I results |
| [Agent reliability](docs/AGENT_RELIABILITY.md) | What the agents' decisions are actually worth |
| [Dataset split-integrity audit](docs/DATASET_SPLIT_AUDIT.md) | Detecting byte-identical `.npy` files within and across dataset splits |
| [Super-resolution workflow](docs/SR_WORKFLOW.md) | Data contract, baseline and scientist commands |

The [docs folder](docs/) holds the other experiment write-ups.

## Contributing

Contributions are welcome. Please read [CONTRIBUTING.md](CONTRIBUTING.md) first. In short:

- Comment on an issue and wait to be assigned before you start. One assigned issue per person at a time.
- Bug fixes need a regression test that fails without the fix.
- Before opening a pull request, run `uv run pytest` and `uv run ruff check .` (CI lints the whole repository).

New here? Pick one of the [unassigned good first issues](https://github.com/ML4SCI/DeepLense-AI-Scientist/issues?q=is%3Aissue%20is%3Aopen%20label%3A%22good%20first%20issue%22%20no%3Aassignee).

Questions? Use GitHub issues and pull requests. See [Community](CONTRIBUTING.md#community) for the ML4SCI chat and how to reach the mentors.

## Maintainer

[Aatmaj Salunke](https://github.com/aatmaj28), a Google Summer of Code 2026 contributor with ML4SCI, maintains this repository day to day. He reviews pull requests, triages issues and guides new contributors. Questions and ideas are welcome: open an issue. To contribute code, follow the steps in [Contributing](#contributing).

## Citation

If you use DLens in your research, please cite the paper. GitHub's **Cite this repository** button gives the same reference from [CITATION.cff](CITATION.cff). [AAAI publication record](https://doi.org/10.1609/aaaiss.v10i1.43459)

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

## License

DLens is released under the [MIT License](LICENSE).

## Acknowledgements

DLens is developed within the [DeepLense](https://deeplense.org/) project of [ML4SCI](https://ml4sci.org/), through [Google Summer of Code](https://summerofcode.withgoogle.com/). Thanks to our mentors, Mywish Anand, Pranath Reddy Kumbam, Michael W. Toomey and Sergei V. Gleyzer, and to [everyone who has contributed](https://github.com/ML4SCI/DeepLense-AI-Scientist/graphs/contributors) code, reviews and issues.
