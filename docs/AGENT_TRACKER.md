# Agent Tracker

**Last updated: 2026-12-03**

DLens uses seven core roles for gravitational-lensing experiments. The table links each implemented role to its source and a test or runner that exercises it. The published classification experiment combines architecture search and closed-loop tuning. It was presented as a spotlight talk at the AAAI 2026 Fall Symposium. [Paper](https://ojs.aaai.org/index.php/AAAI-SS/article/view/43459) · [Paper run](PAPER_RUN_RESULTS.md) · [Technical Documentation](DOCUMENTATION.md)

## Core workflow agents

| Role and implementation | What it does | Test or runner |
| --- | --- | --- |
| Simulation · [DataSimulationAgent](../src/dlens/agents/_data_simulation.py) | Clarifies a request, proposes a typed simulation configuration, and runs the backend after approval. The agent exposes the resulting `SimOutput` through `last_output`. | [Simulation demo](../scripts/data_simulation_demo.py) |
| Model design · [ModelDesignAgent](../src/dlens/agents/_model_design.py) | Uses dataset characteristics to recommend an `ArchitectureSpec` and `TrainingConfig`. | [Model design tests](../tests/test_model_design_agent.py) |
| Training · [TrainAgent](../src/dlens/agents/_train.py) | Trains the specified architecture and records the weights path and training metrics in `TrainResult`. | [Classification runner](../scripts/run_classification.py) |
| Inference · [InferAgent](../src/dlens/agents/_inference.py) | Scores a dataset with saved weights. The full predictions and probabilities are available through `last_result`. | [Downstream agent tests](../tests/test_downstream_agents.py) |
| Analysis · [AnalysisAgent](../src/dlens/agents/_analysis.py) | Computes accuracy, a confusion matrix, per-class metrics, and macro AUC when the predictions support it. | [Downstream agent tests](../tests/test_downstream_agents.py) |
| Experiment planning · [ExperimentPlanner](../src/dlens/agents/_experiment_planner.py) | Reads a compact experiment history and returns a `PlannerDecision` with the next action, rationale, and proposed changes. | [Experiment loop tests](../tests/test_experiment_loop.py) |
| Reporting · [ReportAgent](../src/dlens/agents/_report.py) | Summarizes the experiment history, best result, architecture, and findings in a `ReportDocument`. | [End-to-end demo](../scripts/run_pipeline.py) |

The standalone classification runner calls the design, training, inference, and analysis agents. During tuning, `ExperimentLoop` calls the training and inference backends and metric functions directly, then consults its planner strategy when another decision is needed. [Classification runner](../scripts/run_classification.py) · [ExperimentLoop](../src/dlens/agents/_experiment_loop.py)

## Simulation code generation

| Implementation | What it does | Test or runner |
| --- | --- | --- |
| [SimulationCodegenAgent](../src/dlens/agents/_simulation_codegen.py) | Generates a lenstronomy script from a `SimSpec`. Runs it in a sandbox, checks the output image, and feeds validation errors back into bounded retries. | [Code-generation tests](../tests/test_simulation_codegen.py) |
| [ParamExtractionAgent](../src/dlens/agents/_param_extraction.py) | Extracts a `LensParameterSet` from a physics description for deterministic validation. | [Parameter extraction tests](../tests/test_param_extraction.py) |
| [TwoStageSimulationAgent](../src/dlens/agents/_two_stage_codegen.py) | Coordinates extraction, parameter validation, and code generation. Compares the script with the validated parameters and records each generation pass. | [Code-generation demo](../scripts/simulation_codegen_demo.py) with `--two-stage` |

## Classification architecture search

[ArchitectureGenerator and ArchitectureJudge](../src/dlens/agents/_architecture_search.py) propose candidate architectures and shortlist them for training. The `ArchitectureSearch` coordinator filters duplicates and unbuildable proposals, trains the shortlisted candidates, and carries the best measured validation result across rounds. The combined runner passes the winner to `ExperimentLoop` for tuning. [Search tests](../tests/test_architecture_search.py) · [Combined runner](../scripts/run_ai_scientist.py)

## Super-resolution agents

The 2× grayscale super-resolution runner uses deterministic planning and selection by default. Passing `--use-llm` enables the four roles below. The runner enforces epoch bounds and checks candidate eligibility using measured validation PSNR and SSIM. [Agent implementations](../src/dlens/agents/_sr_scientist.py) · [Runner](../scripts/run_sr_scientist.py) · [Workflow and baselines](SR_WORKFLOW.md)

| Agent | Decision |
| --- | --- |
| `SRGenerator` | Proposes a batch of architectures and their initial screening budgets. |
| `SREpochPlanner` | Chooses how many additional epochs a promoted or tuned checkpoint receives. |
| `SRPlanner` | Proposes a tuning change using prior runs, the current configuration, and baseline metrics. |
| `SRJudge` | Selects eligible candidates for promotion and chooses a round winner from the measured results. |
