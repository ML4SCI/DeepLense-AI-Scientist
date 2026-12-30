# Experiment Planner — ReAct prototype (working)

**Last updated: 2026-12-06** · **Status: on `main`. `ExperimentPlanner` is in [`src/dlens/agents/_experiment_planner.py`](../src/dlens/agents/_experiment_planner.py), with tests in [`tests/test_experiment_loop.py`](../tests/test_experiment_loop.py).**

The Experiment Planner is the reasoning core of the AI-Scientist loop (see
[WORKFLOW_DESIGN.md](./WORKFLOW_DESIGN.md), agent #6). The earlier version of this
document proposed two strategies — a ReAct loop vs agentic tree search. **ReAct is the
default and runs end to end for real.** Random search and a best-first tree search are
available as opt-in baselines that need no LLM (see [Tree-search strategy](#tree-search-strategy-opt-in)
below). Whether either beats ReAct at equal compute has not been measured yet (#494).

## The loop (implemented)

```
initial (arch, config)
   └─> TRAIN (torch, real) ─> INFER (held-out val) ─> ANALYSIS (metrics)
            └────────────── ExperimentRun appended to ExperimentState ─┐
   ┌───────────────────────────────────────────────────────────────────┘
   OBSERVE:  planner sees COMPACT state (metrics only — prediction arrays excluded)
   REASON:   gpt-5.2 diagnoses (e.g. train>>val = overfitting) and picks ONE change
   ACT:      typed PlannerDecision.updated_params applied to arch/config (re-validated)
   ... repeat until stop
```

- **Code:** `agents/_experiment_loop.py` (loop + guards), `agents/_experiment_planner.py`
  (LLM planner + `ReActPlannerStrategy`), `prompts/_planner.py` (metrics-only prompt).
- **Strategy is swappable:** the loop takes any `PlannerStrategy` (`async decide(state)
  -> PlannerDecision`). Random search (`--strategy random`) and tree search
  (`--strategy tree`) are opt-in strategies on this same protocol; the loop is unchanged.
- **Inference is not a decision point** — it only scores the trained model.

## Knobs the planner can turn (typed, re-validated on application)

- architecture: `name` (`resnet18` | `resnet34`)
- training: `learning_rate`, `batch_size`, `epochs`, `weight_decay`, `lr_scheduler`,
  `dropout`, `augment` (flip/rot90), `early_stop_patience` (10% train holdout,
  best-weights restore)

The regularization knobs are implemented for real in `tools/_torch_backends.py`.

## Stop conditions

Planner-decided (`report`/`stop`) **plus** code-side guards recorded as
`[loop guard]` decisions: gap ≤ threshold (default 0.06), no val improvement for 2
iterations, or the iteration budget (default 4).

If training, the checksum check, inference or the planner's API call fails after the
first run, the loop raises an `ExperimentLoopError` with the completed runs in `.state`.
`scripts/run_experiment_loop.py` saves those runs with `"completed": false` and exits 1.
A diverged training run is still a normal loop-guard stop.

## How `train_accuracy` is measured

The gap is `train_accuracy` minus validation accuracy. `train_accuracy` is now
measured on the saved checkpoint (the restored best-holdout weights when early
stopping is on), in eval mode, on the training data without augmentation and
without the early-stopping holdout (#40, #41). That is the same way validation
accuracy is measured. `final_loss` is still the mean training loss of the last
epoch run.

Earlier code reported the accuracy accumulated during the last epoch's training
steps, in training mode (dropout, BatchNorm batch statistics and augmentation
active), even when early stopping had restored an earlier checkpoint. The gaps in
the paper used that earlier definition. They are frozen in the
[`dlens-aaai-fss-2026`](https://github.com/ML4SCI/DeepLense-AI-Scientist/releases/tag/dlens-aaai-fss-2026)
release, so gaps from current `main` are not directly comparable with them.

New runs with early stopping fit normalization statistics on the retained training
samples. Published early-stopping runs used statistics from all training files;
their results remain frozen in the `dlens-aaai-fss-2026` release.

## Bias control (the research point)

The planner prompt contains **no domain preferences** — no lensing-specific or
equivariance hints, no "known best" architectures. It is instructed to reason only
from the observed metrics and to prefer the smallest intervention. Whether the loop
converges toward the team's expectations on its own is exactly the question the
experiments should answer.

## Scaling note

`ExperimentPlanner.decide()` serializes a **compact** state view — prediction arrays
(`predictions`/`probabilities`/`true_labels`) are excluded; the planner reasons over
aggregate metrics. Full arrays stay in `ExperimentState` (code-side, authoritative).

## Opt-in diagnostic context

The planner also supports an optional `include_diagnostics=True` mode on
`ExperimentPlanner` (and `ReActPlannerStrategy`), disabled by default. When disabled,
default planner prompts, payloads, and deterministic stop guards remain unchanged. When
enabled, the planner receives an additive `diagnostic_summary` covering current metrics,
bounded recent metric trends, non-causal prior configuration diffs, and active runtime
loop thresholds (`loop_context` when run via `ExperimentLoop`), along with guidance on
interpreting those fields.

On the CLI, pass `--planner-diagnostics` to `scripts/run_experiment_loop.py` (which
records top-level `"include_diagnostics"` in the trajectory JSON) or
`scripts/run_planner_reliability_v2.py` (which records `"include_diagnostics"` and
defaults to `docs/agent_reliability/e1_planner_v2_diagnostics.json` unless `--out` is
provided).

## Combined design (added 2026-07-25, per Michael)

The planner now has TWO cooperating stages:

1. **Tree-based architecture search** (`agents/_architecture_search.py`): LLM
   generates ~10 buildable candidates -> LLM-as-judge takes the top-4 -> short REAL
   training ranks them -> code-side pruning keeps the best (one optional refinement
   round of variants). Candidates are constrained to the torch backend's buildable
   space (`resnet`/`cnn` with typed depths/widths) and validated code-side. A
   candidate without `depths` is dropped (listed in `dropped_unbuildable`) unless
   it is a `resnet`/`cnn` named after a preset (`resnet18`, `resnet34`), because
   it would train a default-size model under a name that doesn't describe it.
2. **Closed-loop hyperparameter tuning** (this document's ReAct loop) then tunes
   the winning architecture.

Orchestrated end to end by `scripts/run_ai_scientist.py` (all knobs configurable,
every phase timed). LLM default is gpt-5.6-luna via the Responses API
(`dlens.config.build_llm`; gpt-5.2 switchable with DLENS_LLM). Phase B's planner
can also run on an open-weight model served locally, with `--planner-provider`
(see [CONFIGURATION.md](./CONFIGURATION.md#open-weight-planner-opt-in)); Phase A
and the default stay hosted.

## Results

See [EXPERIMENT_PLANNER_RESULTS.md](./EXPERIMENT_PLANNER_RESULTS.md) for the real
closed-loop run on DeepLense Model_I data (overfitting-reduction trajectory), and
[ARCHITECTURE_SEARCH_RESULTS.md](./ARCHITECTURE_SEARCH_RESULTS.md) for the combined
tree-search + tuning runs with the per-phase runtime breakdown.

## Decisions that do not change the model

An architecture-search winner carries explicit `depths`/`widths`, and
`build_model` prefers them over the preset named by `name`. A `design_model`
decision that only changes the name (for example `{"name": "resnet34"}`) therefore
builds the same network. Training is seeded, so retraining would reproduce the
previous run while the history showed a new architecture name. After applying a
decision, the loop compares what `build_model` would build (labels such as `name`
and `physics_informed` ignored). If the architecture is unchanged and the training
config is unchanged, the loop ends with a `[loop guard]` decision instead of
retraining. The same applies to any decision, whatever its action, that changes
nothing: keys the loop does not know (such as `lr` for `learning_rate`, flat or
grouped), values that are already set, or no params at all. The guard's rationale
names the ignored or unchanged params. A decision that also changes the training
config, or that changes the built model (for example preset `resnet18` ->
`resnet34`), still trains a new run. Making a name-only change take effect on a
searched spec is a separate design question (see the open item on routing
`design_model` below).

A decision that goes back to a setup from an *earlier* iteration (for example, taking
back a change that didn't help) isn't trained again either. The iteration reuses the
earlier training, inference and analysis results and records where they came from in
`reused_from_iteration`. It adds no training run, epochs or training time, but it counts
toward `max_iterations` and patience. A reused run is never an improvement, so with the
default `patience=2`, going back right after a change that didn't help still ends the
loop there. Reuse then only saves a training. With a longer patience the planner gets
its next turn.

## Names that are not a preset

Without explicit `depths`, a `cnn`/`resnet` spec is built from the preset named by
`name` (`resnet18` or `resnet34`), and `build_model` falls back to resnet18's blocks
for any other name. A decision that changes the name to something else (for example
`resnet50` or `resnet-34`) would therefore train a resnet18 and record it under the
requested name. The loop ends with a `[loop guard]` decision instead, also when the
same decision changes the training config. A custom name set by the caller on the
starting spec is not checked.

## Tree-search strategy (opt-in)

`TreeSearchPlannerStrategy` (`agents/_tree_planner.py`) is a second non-LLM baseline next to
random search, built on the same `PlannerStrategy` protocol. It needs no API key and the
default ReAct path is unchanged.

```
python scripts/run_experiment_loop.py --strategy tree --planner-seed 0 \
    --tree-branching 3 --tree-max-depth 3 --max-iterations 8
```

- The loop runs one config per iteration and trains it unless an earlier iteration already
  did. Tree search never proposes a config twice, so its budget is still the number of
  training runs (`--max-iterations`). The loop's stop guards (gap closed, patience,
  collapse, iteration budget) apply exactly as for the other strategies.
- The strategy keeps a tree of configs. Each node is a training config plus the
  validation accuracy of the run that trained it. After a node is trained, it is
  expanded with up to `--tree-branching` children, each one random change to a training
  field (the same proposer as random search, seeded by `--planner-seed`).
- The next config trained is the best unevaluated node in the tree: highest parent
  validation accuracy first, ties to the node created earliest. It can be a sibling or
  cousin of the config just trained, so the returned update is the difference between the
  two configs, not a single child step.
- No config is proposed twice, `--tree-max-depth` caps the depth, and an empty frontier
  ends the run with a REPORT decision.
- `experiment_loop_tree.json` records the strategy, seed, branching, depth, epochs run,
  wall-clock seconds and the full tree (`tree`: node, parent, change, validation accuracy).
  Decisions are attributed to `tree_search`, never to a model-supplied source.

## Paired planner comparisons

`scripts/compare_planners.py` compares planners under the same training-run
budget, paired training seeds and stopping conditions. For an offline smoke test
of the three arms that require no hosted API credentials:

```bash
uv run python scripts/compare_planners.py --mock --skip-hosted --include-tree \
    --planner-provider ollama --out-dir results/local_smoke
```

For real training, replace `--mock` with the dataset arguments and serve the
selected open-weight model using the [provider settings](CONFIGURATION.md).
Use `--skip-hosted` with `--planner-provider` or `--include-tree` to omit hosted
ReAct while comparing at least two strategies. The report records
`react_model: null` when the hosted arm is omitted.

Tree search and random search use the same seeded proposal generator. Their first
training change can be identical, and they may share subsequent configurations.
Differences between the two arms reflect the runs where their search paths diverge.

The report retains the paired differences against random search. When both ReAct
arms run, `summary.paired_open_weight_minus_react` additionally reports paired
validation and held-out accuracy differences (open-weight minus hosted), with
95% seed-level intervals when at least three seeds are available.
`matched_best_val_accuracy` compares each pair after the same number of training runs.
An iteration that reuses an earlier result counts toward `--max-runs`, but not toward
`training_runs`.

## Open items (for discussion)

- Routing `design_model` decisions through the ModelDesignAgent (currently the loop
  applies typed architecture deltas directly — the agent's recommender carries a
  baseline bias we deliberately keep out of the planner's loop).
- Larger decision space: LR schedules, longer budgets, dataset-size decisions
  (`simulate` action is plumbed but unused in this prototype).
