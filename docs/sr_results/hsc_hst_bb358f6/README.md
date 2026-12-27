# HSC/HST 2× super-resolution rerun

I reran the SR workflow on [`bb358f60928a08b6a5719feacf0a596818438f95`](https://github.com/ML4SCI/DeepLense-AI-Scientist/commit/bb358f60928a08b6a5719feacf0a596818438f95), which includes the window-attention fix in [#47](https://github.com/ML4SCI/DeepLense-AI-Scientist/pull/47) and the MLP-Mixer fix in [#51](https://github.com/ML4SCI/DeepLense-AI-Scientist/pull/51). The [run manifest](rerun_manifest.json) records the two Kaggle sessions, data fingerprint, model settings and baseline checkpoint.

## Validation results

The `hsc_hst_legacy_80_10_10` split contains 2,339 training pairs, 292 validation pairs and 293 test pairs. Each pair contains a 64 × 64 LR image and a 128 × 128 HR image. I used the 292 validation pairs for every candidate score and all model selection decisions.

| Result | Earlier model | Earlier PSNR (dB) | Earlier SSIM | Rerun model | Rerun PSNR (dB) | Rerun SSIM | Δ PSNR (dB) | Δ SSIM |
|---|---|---:|---:|---|---:|---:|---:|---:|
| Bicubic | Bicubic | 22.662 | 0.4022 | Bicubic | 22.662 | 0.4022 | 0.000 | 0.0000 |
| Iterative baseline | Autoencoder | 32.204 | 0.7785 | Autoencoder | 31.846 | 0.7650 | −0.358 | −0.0135 |
| Round 2 winner | RealESRGAN | 34.625 | 0.8512 | ResNet | 34.933 | 0.8560 | +0.308 | +0.0048 |
| Selected model | IMDN | 34.450 | 0.8524 | EDSR | 34.926 | 0.8585 | +0.476 | +0.0061 |

The earlier values come from my original two-round Kaggle report for the workflow merged in [#36](https://github.com/ML4SCI/DeepLense-AI-Scientist/pull/36). I used the rounded values reported there. The two campaigns used different workflow revisions and model proposals. The differences describe the full campaigns and cannot isolate the effects of the residual fixes.

The rerun completed 34 model stages across two rounds. Each round screened five candidates, ran six promotions and ran six tuning stages. Both round winners used `l1_ssim`. ResNet ranked first on PSNR and EDSR ranked first on SSIM. Their rank sums tied at 3, so the smaller EDSR won the parameter-count tie-break.

| Round | Winner | Width | Depth | Total epochs | Parameters | PSNR (dB) | SSIM |
|---|---|---:|---:|---:|---:|---:|---:|
| 1 | EDSR | 64 | 4 | 45 | 335,300 | 34.926 | 0.8585 |
| 2 | ResNet | 64 | 5 | 35 | 370,497 | 34.933 | 0.8560 |

![Four validation examples comparing the LR input, bicubic interpolation, EDSR, ResNet and the HR reference](visualizations/round_winners.png)

Four fixed validation examples. The scores below each image are per-image PSNR and SSIM. The table above reports means over all 292 validation pairs.

## Final held-out test

**I used the 293 test pairs once, after selecting EDSR on validation.** The test scores played no role in training, tuning, checkpoint selection or ranking. I evaluated the frozen EDSR and autoencoder checkpoints alongside bicubic interpolation in a single CPU pass. The earlier campaign held out its test split, so there is no earlier test score.

| Model | Test PSNR (dB) | Test SSIM |
|---|---:|---:|
| Bicubic | 22.434 | 0.3914 |
| Iterative autoencoder | 31.364 | 0.7503 |
| **EDSR** | **34.694** | **0.8511** |

EDSR improved on the autoencoder by 3.330 dB and 0.1009 SSIM on average. It scored higher on both metrics for 203 of 293 pairs. The [test summary](heldout_test/test_summary.json) includes the checkpoint hashes, source file revisions and per-metric statistics. Both splits used the same metric policy with data range 1, unclipped predictions, an 11 × 11 SSIM window, Gaussian sigma 1.5 and a 150 dB PSNR cap.

## Commands and seeds

Training and validation used Python 3.12.3, PyTorch 2.13.0+cu130 and a Tesla T4 on Kaggle. The scientist used OpenRouter with `nvidia/nemotron-3-ultra-550b-a55b` and a 4,096-token output cap. I set the training seed to **42** for the autoencoder and the scientist. The autoencoder uses **43** for checkpoint validation and **42 + the zero-based pair index** for eight-step inference on each split. The LLM calls had no explicit seed.

The commands below use the original Kaggle paths. `$PY` is the Python interpreter in the checked-out repository’s virtual environment for each session. The notebook supplied the API key through Kaggle Secrets.

```bash
PY="$PWD/.venv/bin/python"
SPLITS=/kaggle/input/datasets/shivambamba/hsc-hst
RUN=/kaggle/working/hsc_hst_residual_fix_bb358f6_20261222T080248Z_6ad03789
BASELINE="$RUN/iterative_autoencoder_baseline"
RESULTS="$RUN/sr_results"
export DLENS_MODEL_PROVIDER=openai_compatible
export DLENS_MODEL=nvidia/nemotron-3-ultra-550b-a55b
export DLENS_MODEL_BASE_URL=https://openrouter.ai/api/v1
export DLENS_MODEL_MAX_TOKENS=4096

"$PY" baselines/atal_gupta/iterative_train.py \
  --splits-root "$SPLITS" --out-dir "$BASELINE" --epochs 50 --batch-size 4 \
  --base-width 32 --max-train-batches 200 --checkpoint-val-pairs 128 --seed 42 --device cuda

"$PY" baselines/atal_gupta/iterative_evaluate.py \
  --splits-root "$SPLITS" --checkpoint "$BASELINE/best_model.pt" --out-dir "$BASELINE" \
  --inference-steps 8 --device cuda

"$PY" scripts/run_sr_scientist.py \
  --splits-root "$SPLITS" --baseline-dir "$BASELINE" --out-dir "$RESULTS" \
  --train-split train --lr-size 64 --device cuda --use-llm --proposal-rounds 2 \
  --seed 42 --rounds-this-run 2
```

An OpenRouter HTTP 402 interrupted the first session during Round 2. I restored its saved output directory, including all 29 completed stages, and ran the following commands in the second session. The saved campaign configuration reflects the original launch. The manifest records both session budgets.

```bash
"$PY" scripts/run_sr_scientist.py \
  --splits-root "$SPLITS" --baseline-dir "$BASELINE" --out-dir "$RESULTS" \
  --train-split train --lr-size 64 --device cuda --use-llm --proposal-rounds 2 \
  --seed 42 --rounds-this-run 1 --resume

"$PY" scripts/report_sr_scientist.py "$RESULTS/sr_scientist_run.json" \
  --out "$RESULTS/SR_EXPERIMENT_REPORT.md"
```

I ran the final evaluation locally from the project workspace with this temporary script and PyTorch 2.13.0+cu130 on CPU.

```bash
SR_ai_scientist_integration/.venv/bin/python -u /tmp/evaluate_sr_heldout_20261223.py
```

The script verified the train and validation fingerprint against the manifest and checked that all test IDs were disjoint. It loaded the selected EDSR weights and the autoencoder’s epoch 49 `best_model.pt`, then evaluated the test pairs in sorted filename order with batch size 1. It used the model, loader and scoring code from the pinned commit. The temporary script is outside this results package.

## Records

The [workflow summary](workflow_summary.json) contains both round winners, the overall selection and the baseline metrics. The [campaign record](sr_results/sr_scientist_run.json) includes all 34 stages, proposals, training schedules and rankings. This published copy omits the full training and validation sample ID lists and retains the four IDs used in the figure. The [manifest](rerun_manifest.json) records the dataset fingerprint. Paths in the JSON refer to the original Kaggle workspace.
