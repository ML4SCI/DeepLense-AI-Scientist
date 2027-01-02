# HSC/HST 2× super-resolution rerun

This rerun used the workflow from [#36](https://github.com/ML4SCI/DeepLense-AI-Scientist/pull/36) at [`bb358f6`](https://github.com/ML4SCI/DeepLense-AI-Scientist/commit/bb358f60928a08b6a5719feacf0a596818438f95). The `hsc_hst_legacy_80_10_10` split has 2,339 training pairs, 292 validation pairs and 293 test pairs. Each pair maps 64 × 64 to 128 × 128 pixels.

## Dataset and access

The preprocessed train, validation, and test splits used in this rerun are publicly available as [HSC/HST Gravitational Lensing Super-Resolution on Kaggle](https://www.kaggle.com/datasets/shivambamba/hsc-hst). The dataset card includes a BibTeX citation for the [DiffLense paper](https://arxiv.org/abs/2406.08442).

The pairs were prepared from Subaru Hyper Suprime-Cam Subaru Strategic Program (HSC-SSP) and Hubble Space Telescope (HST) cutouts described in [DiffLense](https://arxiv.org/abs/2406.08442). The licence and reuse terms for this preprocessed paired dataset have yet to be confirmed.

After excluding 14 pairs with a constant image, preprocessing scaled each input and target independently to [0, 1] using its own minimum and maximum, then resized both with bicubic interpolation without clipping. PSNR and SSIM use a fixed data range of 1.0. For example, the native target for `2923_C` spans only 0.00000763 before scaling, so normalization amplifies small pixel differences. This may contribute to its low PSNR (2.71 dB).

## Results

**Model selection used only the 292 validation pairs and chose EDSR. The 293 held-out test pairs were used once for final evaluation after model selection.** Both splits used the same [metric settings](heldout_test/test_summary.json).

| Result | Earlier model | Earlier validation PSNR / SSIM | Rerun model | Rerun validation PSNR / SSIM | Rerun test PSNR / SSIM |
|---|---|---:|---|---:|---:|
| Bicubic | Bicubic | 22.662 / 0.4022 | Bicubic | 22.662 / 0.4022 | 22.434 / 0.3914 |
| Baseline | Autoencoder | 32.204 / 0.7785 | Autoencoder | 31.846 / 0.7650 | 31.364 / 0.7503 |
| Round 2 winner | RealESRGAN | 34.625 / 0.8512 | ResNet | 34.933 / 0.8560 | — |
| Selected model | IMDN | 34.450 / 0.8524 | **EDSR (Round 1)** | **34.926 / 0.8585** | **34.694 / 0.8511** |

EDSR used `l1` for the first 30 epochs and ResNet used `charbonnier` for the first 20. Both used `l1_ssim` for the final 15 epochs. ResNet led on PSNR and EDSR on SSIM. Their combined ranks tied, so EDSR won with fewer parameters (335,300 vs. 370,497). On test, EDSR beat the autoencoder on both metrics for 203 of 293 pairs.

The autoencoder baseline trained for 10,000 optimizer steps. The selected EDSR accumulated 26,325 steps across four stages. The full two-round search used 219,960 optimizer steps across 34 stages, including those EDSR steps.

PSNR is in dB. EDSR improved on the earlier IMDN by 0.476 dB and 0.0062 SSIM on validation. The workflow and model proposals changed between campaigns. The earlier Kaggle run held out its test set. The [earlier campaign summary](earlier_campaign_summary.json) records the source archive and unrounded validation scores.

A follow-up Kaggle GPU check evaluated the earlier epoch 33 and rerun epoch 49 autoencoder checkpoints on the same 292 validation pairs, with the `bb358f6` evaluator and the same per-pair inference seeds. It reproduced 32.204 dB / 0.7785 SSIM and 31.846 dB / 0.7650 SSIM, respectively. The 0.358 dB gap follows the saved weights. The cause of the difference between the training runs remains unconfirmed. This check used only the validation split.

![LR input, bicubic, EDSR, ResNet and HR reference](visualizations/round_winners.png)

Four fixed validation examples with per-image PSNR and SSIM.

## Commands and seeds

Training ran on a Kaggle Tesla T4 with seed 42 for both the autoencoder and the SR scientist. The autoencoder used seed 43 for checkpoint selection and 42 + the zero-based pair index for eight-step inference. Nemotron had no explicit seed. Kaggle Secrets supplied the OpenRouter key.

<details>
<summary>Show training, resume, reporting and evaluation commands</summary>

From the repository root at `bb358f6`, set `SPLITS` to the extracted HSC/HST split directory and `RUN` to a new output directory. Use the same `RUN` directory when resuming. Set `DLENS_MODEL_API_KEY` through your environment or notebook secrets. The commands use CUDA and default to the repository's virtual environment. Set `PY` to use a different Python executable.

```bash
PY="${PY:-$PWD/.venv/bin/python}"
: "${SPLITS:?Set SPLITS to the extracted HSC/HST split directory}"
: "${RUN:?Set RUN to the output directory}"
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

If a run stops with one round left, resume with the same output directory and settings. The original run resumed from 29 completed stages after an OpenRouter HTTP 402 during Round 2.

```bash
"$PY" scripts/run_sr_scientist.py \
  --splits-root "$SPLITS" --baseline-dir "$BASELINE" --out-dir "$RESULTS" \
  --train-split train --lr-size 64 --device cuda --use-llm --proposal-rounds 2 \
  --seed 42 --rounds-this-run 1 --resume
```

Generate the report after both rounds finish.

```bash
"$PY" scripts/report_sr_scientist.py "$RESULTS/sr_scientist_run.json" \
  --out "$RESULTS/SR_EXPERIMENT_REPORT.md"
```

The [held-out evaluator](heldout_test/evaluate.py) reproduces the original CPU evaluation with the pinned source and frozen checkpoints. From the repository root, supply the original paired ZIP from the [HSC/HST Kaggle dataset](https://www.kaggle.com/datasets/shivambamba/hsc-hst) and the extracted rerun output containing `iterative_autoencoder_baseline/` and `sr_results/`. The evaluator checks the source, dataset and checkpoint hashes before scoring. The original run outputs are required to reproduce inference.

```bash
git fetch https://github.com/ML4SCI/DeepLense-AI-Scientist.git bb358f60928a08b6a5719feacf0a596818438f95
uv run --locked python docs/sr_results/hsc_hst_bb358f6/heldout_test/evaluate.py \
  --data-zip /path/to/hsc_hst_legacy_80_10_10.zip \
  --run-dir /path/to/extracted_kaggle_run \
  --out-dir /path/to/new_test_results
```

</details>

The [test summary](heldout_test/test_summary.json) records the evaluated checkpoint hashes and metric settings. The [per-image test CSV](heldout_test/test_per_image.csv) preserves the 293 original rows for bicubic, the iterative autoencoder and EDSR. Average each metric column to recompute the test means. EDSR scores strictly higher than the autoencoder on both metrics in 203 rows.

The [manifest](rerun_manifest.json) records the data fingerprint and sessions. The [workflow summary](workflow_summary.json) and [campaign record](sr_results/sr_scientist_run.json) cover both rounds and all 34 stages. The published record omits the full training and validation ID lists and retains the four IDs in the figure.
