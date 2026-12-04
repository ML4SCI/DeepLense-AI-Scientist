# DLens Workflow Design

**Last updated: 2026-12-03**

The AAAI 2026 Fall Symposium paper tested whether DLens could find a compact classifier for three kinds of simulated gravitational lenses: no dark matter substructure (`no_sub`), cold dark matter subhalos (`cdm`), and axion dark matter (`axion`). In the headline experiment, GPT-5.2 proposed architectures, shortlisted candidates, and planned tuning changes. PyTorch trained the models, and Python computed the metrics used to select checkpoints. [Published paper](https://ojs.aaai.org/index.php/AAAI-SS/article/view/43459) · [Paper runner at the recorded revision](https://github.com/ML4SCI/DeepLense-AI-Scientist/blob/f714fe1aebe4f288393064a324063d3e8374253b/scripts/run_paper_experiment.py)

## Pipeline

DeepLenseSim’s Model I recipe produced 150 × 150 grayscale images before the experiment. The runner used 1,800 training images (600 per class) drawn from a 7,200-image training pool, plus 1,800 validation images. A separately seeded set of 1,800 images was reserved for the final comparison. [Dataset generation](../scripts/gen_model1_dataset.py) · [Split provenance](PAPER_RUN_RESULTS.md#dataset)

```mermaid
flowchart TD
    data["Model I training and validation splits"] --> propose
    subgraph search["A. Architecture search"]
        propose["Generator proposes 10 architectures"] --> judge["Judge shortlists 4"]
        judge --> trials["Train each for 10 epochs and score on validation"]
        trials --> refine["Propose and score 3 variants of the leader"]
        refine --> winner["Highest validation accuracy: cnn_medium_s4"]
    end

    winner --> fit
    ref["ResNet-34 reference"] --> fit
    subgraph tuning["B. Tune each architecture independently"]
        fit["Train, score on validation, and compute metrics"] --> guard{"Stop condition met?"}
        guard -->|No| plan["ReAct planner enables augmentation"]
        plan --> fit
        guard -->|Yes| select["Keep this arm's best validation checkpoint"]
    end

    select -->|Both arms complete| evaluate
    test["Held-out Model I test set"] --> evaluate
    subgraph finaltest["C. Final evaluation"]
        evaluate["Score each selected checkpoint once"] --> record["Write metrics and trajectories to paper_run.json"]
    end
```

**A. Architecture search.** The generator returned structured `ArchitectureSpec` candidates. After the buildability check, the judge ranked the candidates using their structure and parameter counts. PyTorch trained the four shortlisted models and then three variants of the first-round leader. The original `cnn_medium_s4` retained the highest validation accuracy (77.33%). This refinement step describes the recorded run. The current search implementation uses earlier measurements to propose a fresh batch in each subsequent round. [Recorded search implementation](https://github.com/ML4SCI/DeepLense-AI-Scientist/blob/f714fe1aebe4f288393064a324063d3e8374253b/src/dlens/agents/_architecture_search.py) · [Current implementation](../src/dlens/agents/_architecture_search.py)

**B. Closed-loop tuning.** The runner tuned the search winner and ResNet-34 separately with the same starting training configuration and a four-iteration limit. After the first training run, the planner identified overfitting in each arm and enabled random flips and 90-degree rotations. On the second run, the training–validation accuracy gaps fell to 2.72 and 0.66 percentage points, respectively. Both met the six-percentage-point stopping threshold. The runner selected the checkpoint with the highest validation accuracy in each arm. [Tuning trajectories](paper_run.json)

**C. Held-out evaluation.** Once both checkpoints were selected, the runner loaded the test set and scored each checkpoint once. The selected CNN reached **87.06% test accuracy with 2.54M parameters**. ResNet-34 reached **81.00% with 21.28M parameters**. The comparison in Table 2 of the paper uses these held-out scores. [Published paper](https://ojs.aaai.org/index.php/AAAI-SS/article/view/43459) · [Results and per-class metrics](PAPER_RUN_RESULTS.md)

## Agents

The numbers below match the roles referenced in the source code and Agent Tracker. The middle column identifies which components actually performed each role in the paper run. [Agent Tracker](AGENT_TRACKER.md)

| Framework role | Paper-run component | Responsibility and output |
| --- | --- | --- |
| 1. Simulation | DeepLenseSim Model I dataset preparation | Produced the labeled image files upstream. The paper runner opened the prepared splits through `DatasetRef`. |
| 2. Model design | `ArchitectureGenerator`, `ArchitectureJudge`, and `ArchitectureSearch` | The generator proposed architectures and refinement variants. The judge chose the initial shortlist. The search coordinator selected the winner from measured validation accuracy. |
| 3. Training | `TorchTrainBackend` | Built each network from its specification and trained it on the training split. Each `TrainResult` supplied a checkpoint path and training metrics. |
| 4. Inference | `TorchInferBackend` | Scored a saved checkpoint against the requested split and returned predictions, class probabilities, and labels in an `InferResult`. |
| 5. Analysis | `compute_analysis` | Computed accuracy, macro ROC-AUC, a confusion matrix, and per-class precision, recall, and F1. These measurements populated `AnalysisResult`. |
| 6. Experiment planning | `ExperimentPlanner` via `ReActPlannerStrategy` | Read the compact history of each tuning arm and returned a `PlannerDecision` with the proposed change and rationale. `ExperimentLoop` applied changes and enforced stopping rules. |
| 7. Reporting | Paper runner | Wrote the search, selected checkpoints, per-arm trajectories, held-out results, and timings to `paper_run.json`. The separate `ReportAgent` produces a narrative report in the pipeline demo. |

## Inter-agent data flow

The backends load image arrays from disk using `DatasetRef`. During tuning, `ExperimentLoop` records each architecture, training configuration, checkpoint path, inference result, analysis, and decision in an `ExperimentRun`. Each arm keeps its own `ExperimentState`. The planner receives a compact view containing training and validation metrics, including the confusion matrix and per-class scores. The final JSON retains the measurements and decisions and omits the per-image prediction arrays from the trajectories. [State schemas](../src/dlens/schemas/_experiment.py) · [Planner input](../src/dlens/agents/_experiment_planner.py) · [Recorded experiment](paper_run.json)
