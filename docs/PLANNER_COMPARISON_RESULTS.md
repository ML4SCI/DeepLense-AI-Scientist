# Milestone 4 — measured planner comparison

Measured on 29 December 2026. Runner: `scripts/compare_planners.py`. [Comparison JSON](planner_comparison.json). Refs [#494](https://github.com/ML4SCI/DeepLense-AI-Scientist/issues/494), [#1122](https://github.com/ML4SCI/DeepLense-AI-Scientist/pull/1122) and the [dated protocol amendment](https://github.com/ML4SCI/DeepLense-AI-Scientist/issues/494#issuecomment-8197466496).

## Protocol and provenance

Kaggle Version 4 used commit `e62ebd572d06ffed934dced75b58338ee83a70f8`. All 15 arm records report this commit, a clean checkout, and the Torch backend. Random search, tree search and open-weight ReAct used ResNet-34, paired seeds 0–4, at most four training runs per arm and 12 baseline epochs. The baseline configuration used AdamW, cross-entropy, learning rate 0.0003, batch size 32, cosine scheduler, weight decay 0.0001, no dropout or augmentation, and early-stop patience 0. Subsequent proposals could tune training parameters within the agreed search space. The selected checkpoint was evaluated on the held-out test split.

Each split contains 1,800 images, with the approved class order `no_sub, cdm, axion`. Preflight recorded matching SHA-256 manifests:

- Train: `a45df20b89814704c80571e494547f0cea484b0561f77fc9c8b65b98fad7db8d`
- Validation: `cde05b5eb4161bcb48345610fae3eb4f6321a5e0a9887e951b2eda111f132985`
- Test: `a01aebcd1ac87c6b137da840b514611e50df2ab8b7b163166b99f21940736270`

Environment: Kaggle Tesla T4, driver `580.178.04`, CUDA 13.0, PyTorch `2.13.0+cu130`, Python 3.12.3. The notebook exposed a single GPU via `CUDA_VISIBLE_DEVICES=0`. Ollama 0.40.26 served `qwen3:8b-q4_K_M` (digest `500a1f067a9f782620b40bee6f7b0c89e17ae61f686b92c24933e4ca4b2b8b41`), with thinking enabled, 8,192-token context and 100% GPU model placement during preflight.

The prepared data matches the pinned Model I recipe from [#689](https://github.com/ML4SCI/DeepLense-AI-Scientist/pull/689). With the same environment and prepared splits at `/tmp/model1-494/data`, the measured invocation was:

```bash
git checkout --detach e62ebd572d06ffed934dced75b58338ee83a70f8
uv sync --frozen --python 3.12
export CUDA_VISIBLE_DEVICES=0
export OLLAMA_CONTEXT_LENGTH=8192
export OLLAMA_NUM_PARALLEL=1
# Serve the pinned Ollama version and model before running.
uv run --frozen python -u scripts/compare_planners.py \
  --data-root /tmp/model1-494/data \
  --train-dir train_small --val-dir val \
  --test-root /tmp/model1-494/data/test \
  --skip-hosted --include-tree \
  --planner-provider ollama --planner-model qwen3:8b-q4_K_M \
  --seeds 0,1,2,3,4 --max-runs 4 --epochs 12 \
  --out-dir /kaggle/working/restart-e62ebd5/measured-comparison
```

## Held-out results

Accuracy is expressed as a percentage, intervals are 95% Student-t intervals across the five seeds, and differences are in percentage points (pp).

| Strategy | Mean best validation accuracy | Mean test accuracy | Test 95% CI | Completed trainings | Epochs | Training min | Planner min | Arm wall min |
|---|---:|---:|---|---:|---:|---:|---:|---:|
| Random | 77.44% | 76.56% | [73.08, 80.03]% | 15 | 174 | 18.09 | <0.01 | 18.81 |
| Tree | 78.80% | 77.33% | [74.90, 79.77]% | 14 | 162 | 16.89 | <0.01 | 17.55 |
| Open-weight ReAct | 76.58% | 75.53% | [72.59, 78.47]% | 5 | 60 | 6.32 | 9.56 | 16.11 |

Total: 15 arms, 34 completed trainings, 396 epochs, 41.30 training minutes and 52.47 combined arm wall minutes. Arm wall time excludes the single held-out evaluation per arm and includes training, planning and validation. These totals exclude environment setup. No training divergence or out-of-scope stop was recorded.

| Seed | Random test | Tree test | Open-weight test | Tree − random (pp) | Open-weight − random (pp) |
|---|---:|---:|---:|---:|---:|
| 0 | 72.78% | 76.00% | 71.78% | +3.22 | −1.00 |
| 1 | 79.00% | 78.22% | 77.94% | −0.78 | −1.06 |
| 2 | 79.44% | 79.67% | 76.11% | +0.22 | −3.33 |
| 3 | 74.89% | 74.72% | 74.94% | −0.17 | +0.06 |
| 4 | 76.67% | 78.06% | 76.89% | +1.39 | +0.22 |
| Mean | 76.56% | 77.33% | 75.53% | +0.78 | −1.02 |

Primary paired test difference (open-weight minus random): −1.02 pp, 95% CI [−2.78, +0.74] pp. Secondary paired test difference (tree minus random): +0.78 pp, 95% CI [−1.18, +2.74] pp. Both intervals include zero. This run does not establish an accuracy advantage for either planner over random search.

At matched training-run counts, the paired best-validation differences were +0.14 pp for open-weight versus random (95% CI [−2.35, +2.64]) and +1.36 pp for tree versus random (95% CI [−1.82, +4.53]). The open-weight matched prefix is one run in every seed.

## Planner failures and token usage

All five open-weight arms completed their baseline and then stopped after failing the first planner decision. For seeds 0, 1, 2, 3 and 4, `planner_failed=true` and `stop_reason` is `Planner gave no valid decision: Exceeded maximum output retries (2)`. The results are retained as agreed, with no retry of any completed arm. There were 15 measured chat requests (three per seed) and one preflight request; all 16 returned HTTP 200. There were zero truncated replies. The maximum full prompt plus generation count was 3,795 tokens (1,697 prompt + 2,098 generated, including context reused from cache), below the 8,192 limit. The log does not record exact finish reasons or response bodies, so the cause of the invalid structured decisions cannot be determined from these artifacts. Lower training cost for open-weight reflects early stopping at its baseline; these data do not measure successful iterative ReAct tuning.

| Seed | Planner attempts | Full prompt + generated counts | Truncated | Planner time (s) |
|---|---:|---|---:|---:|
| 0 | 3 | 2080, 2786, 2201 | 0 | 102.67 |
| 1 | 3 | 2097, 3795, 2363 | 0 | 142.83 |
| 2 | 3 | 2638, 2718, 2643 | 0 | 131.27 |
| 3 | 3 | 2272, 2219, 2362 | 0 | 81.39 |
| 4 | 3 | 2420, 2649, 2572 | 0 | 115.26 |

## Coinciding configurations and variability

Random and tree shared identical training configurations at iterations 0 and 1 for every seed, and also at iteration 2 for seed 2. Thus 11 of the 14 shared iteration positions had identical configurations. All three arms shared the same baseline configuration. Their baseline validation accuracies differed within each seed by 1.22–2.50 pp (seed 0: 2.50; 1: 1.44; 2: 2.39; 3: 1.22; 4: 1.78). The reports record `rng_isolation=false`; comparisons include training variability, and overlapping search configurations and modest paired effects limit interpretation.

The earlier Kaggle Version 3 run stopped on HTTP 400 at the first open-weight decision on seed 0, before the compatibility fix. Its completed random and tree arms had best validation accuracies 77.39% and 77.17%, and held-out accuracies 77.11% and 75.67%, respectively. Version 4 repeated all arms and seeds as approved, retaining Version 3 only as a separate record of run-to-run variation. The completed rerun has no recorded session interruption.

## Artifact verification

Verified the supplied aggregate comparison JSON and training log against all 15 embedded arm records, including seed coverage, commit, clean state, training budgets, epochs and selected best validation accuracy. Recomputed arm and paired means and standard deviations. Checked the supplied model, dataset, GPU and Ollama log records against the protocol. The aggregate JSON contains all 15 arm trajectories. Independent cross-checking of the individual original `seed_*.json` files against the aggregate is pending. Original Kaggle outputs are retained separately.
