# HSC/HST 2× super-resolution rerun

This rerun used the workflow from [#36](https://github.com/ML4SCI/DeepLense-AI-Scientist/pull/36) at [`bb358f6`](https://github.com/ML4SCI/DeepLense-AI-Scientist/commit/bb358f60928a08b6a5719feacf0a596818438f95). The `hsc_hst_legacy_80_10_10` split has 2,339 training pairs, 292 validation pairs and 293 test pairs. Each pair maps 64 × 64 to 128 × 128 pixels.

## Results

**Model selection used only the 292 validation pairs and chose EDSR. The 293 held-out test pairs were used once for final evaluation after model selection.** Both splits used the same [metric settings](heldout_test/test_summary.json).

| Result | Earlier model | Earlier validation PSNR / SSIM | Rerun model | Rerun validation PSNR / SSIM | Rerun test PSNR / SSIM |
|---|---|---:|---|---:|---:|
| Bicubic | Bicubic | 22.662 / 0.4022 | Bicubic | 22.662 / 0.4022 | 22.434 / 0.3914 |
| Baseline | Autoencoder | 32.204 / 0.7785 | Autoencoder | 31.846 / 0.7650 | 31.364 / 0.7503 |
| Round 2 winner | RealESRGAN | 34.625 / 0.8512 | ResNet | 34.933 / 0.8560 | — |
| Selected model | IMDN | 34.450 / 0.8524 | **EDSR (Round 1)** | **34.926 / 0.8585** | **34.694 / 0.8511** |

Both winners used `l1_ssim`. ResNet led on PSNR and EDSR on SSIM. Their combined ranks tied, so EDSR won with fewer parameters (335,300 vs. 370,497). On test, EDSR beat the autoencoder on both metrics for 203 of 293 pairs.

PSNR is in dB. EDSR improved on the earlier IMDN by 0.476 dB and 0.0061 SSIM on validation. The workflow and model proposals changed between campaigns. The earlier Kaggle run held out its test set.

![LR input, bicubic, EDSR, ResNet and HR reference](visualizations/round_winners.png)

Four fixed validation examples with per-image PSNR and SSIM.

## Commands and seeds

Training ran on a Kaggle Tesla T4 with seed 42 for both the autoencoder and the SR scientist. The autoencoder used seed 43 for checkpoint selection and 42 + the zero-based pair index for eight-step inference. Nemotron had no explicit seed. Kaggle Secrets supplied the OpenRouter key.

<details>
<summary>Show training, resume, reporting and evaluation commands</summary>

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

After an OpenRouter HTTP 402 interrupted Round 2, the run resumed from the 29 completed stages.

```bash
"$PY" scripts/run_sr_scientist.py \
  --splits-root "$SPLITS" --baseline-dir "$BASELINE" --out-dir "$RESULTS" \
  --train-split train --lr-size 64 --device cuda --use-llm --proposal-rounds 2 \
  --seed 42 --rounds-this-run 1 --resume

"$PY" scripts/report_sr_scientist.py "$RESULTS/sr_scientist_run.json" \
  --out "$RESULTS/SR_EXPERIMENT_REPORT.md"
```

The original CPU evaluation of the frozen EDSR and epoch 49 autoencoder checkpoints used this local command.

```bash
SR_ai_scientist_integration/.venv/bin/python -u /tmp/evaluate_sr_heldout_20261223.py
```

To reproduce the evaluation, run the [portable evaluator](heldout_test/evaluate.py) from the repository root. Supply the original paired ZIP and the extracted Kaggle run directory containing `iterative_autoencoder_baseline/` and `sr_results/`. The script reads the pinned sources from Git, checks the dataset and checkpoint hashes, and writes to a new directory.

```bash
git fetch https://github.com/ML4SCI/DeepLense-AI-Scientist.git bb358f60928a08b6a5719feacf0a596818438f95
uv run --locked python docs/sr_results/hsc_hst_bb358f6/heldout_test/evaluate.py \
  --data-zip /path/to/hsc_hst_legacy_80_10_10.zip \
  --run-dir /path/to/extracted_kaggle_run \
  --out-dir /path/to/new_test_results
```

</details>

The [test summary](heldout_test/test_summary.json) records the evaluated checkpoint hashes and metric settings. The [evaluation script](heldout_test/evaluate.py) adapts the original local script for use with a Git checkout.

The [manifest](rerun_manifest.json) records the data fingerprint and sessions. The [workflow summary](workflow_summary.json) and [campaign record](sr_results/sr_scientist_run.json) cover both rounds and all 34 stages. The published record omits the full training and validation ID lists and retains the four IDs in the figure.
