# Model I: Training-Free BatchNorm Recalibration (#783)

Standalone, strictly training-free follow-up to [#783](https://github.com/ML4SCI/DeepLense-AI-Scientist/issues/783) and [#1195](https://github.com/ML4SCI/DeepLense-AI-Scientist/issues/1195). Zero gradient updates, zero optimizer steps, zero retraining: all learnable parameters and BatchNorm affine `weight`/`bias` stay bit-identical on copied checkpoints. Published pages (`docs/model1_measured_run/`, `docs/model1_distribution_shift.md`, `docs/model1_phase4_results/`), the trainer defaults, and the `#731` holdout are untouched.

## Summary

- **Both independent 25-epoch runs collapse to almost the exact same mean after `RE-BN-primary`:**
  - **Set A (`#360`, seeds 0–4):** `0.7774 ± 0.0781` → **`0.8422 ± 0.0322`** (`Δ = +6.47 pp`, 95% t-CI `[-3.16, +16.10] pp`; pairwise disagreement `26.2% → 11.0%`).
  - **Set B (`#426` measured run, seeds 0–4):** `0.7314 ± 0.0713` → **`0.8416 ± 0.0421`** (`Δ = +11.01 pp`, 95% t-CI `[+2.74, +19.28] pp`; pairwise disagreement `32.7% → 12.4%`).
- **`ORIG` verification:** every untouched checkpoint matches [`docs/model1_measured_run/checkpoint_comparison.md`](../model1_measured_run/checkpoint_comparison.md) (`#958`) to 4 decimal places (10/10 seeds).
- **Replay control (`momentum=0.1`, no reset, `#1195`):** under the pre-specified thresholds (`close`: `|Δ_turns| <= 0.03`, `clearly better`: `Δ >= +0.05`, else `unclear`), **5 of 10 seeds classify as `wrong_orientation`** (Set A seeds `1, 3`; Set B seeds `1, 2, 3`), **1 as `lagging_averages`** (Set B seed `4`: `0.7081 → 0.7936` with turns, `0.8567` upright), and **4 as `unclear`** (already high-accuracy seeds where `ORIG` is near ceiling or slightly dipped on replay). Plain-average replay (`reset_stats=True, momentum=None`) washes out the final ~20 batches (e.g., Set B seed 1 jumps `0.6486 → 0.7761` even with turns, vs. `0.6506` with `momentum=0.1`).
- **Late-learning separation (H2) and regressions:** Set B seed 2 (which stalled near `ln(3)` until epoch 19) improves `0.6917 → 0.7667` (`+7.50 pp`) yet stays ~9 pp below the other four seeds (`0.8542–0.8656`) and its ECE **worsens** (`0.0915 → 0.1746`). Set A seed 2 slightly **drops** (`0.7908 → 0.7875`, `-0.33 pp`), and Set A seed 0 ECE ticks up (`0.0198 → 0.0381`).
- **Shuffled equal batches match exact population moments:** `RE-BN-primary` (`8 × 225`, `default_rng(783)`) agrees with exact topological Chan/Welford population statistics to `0.0006` (`0.8422` vs. `0.8421` on Set A; `0.8416` vs. `0.8410` on Set B) and outperforms sorted order (`sens-sorted-alpha-bs256`, `bs225`, `sens-bs32-sorted`) by `+1.2 to +1.5 pp`.

## Frozen Protocol

Posted on [#783](https://github.com/ML4SCI/DeepLense-AI-Scientist/issues/783#issuecomment-8224298660) (updated in [#8263310541](https://github.com/ML4SCI/DeepLense-AI-Scientist/issues/783#issuecomment-8263310541)) before the final run:

- **Inputs:** `train_1800` only (digest `88738158b813e36cb2699b7d1c0e1520a69aa75a4bde90146ec7319e96c80c35`), evaluated on `order[2400:]` (`3,600` images, `1,200` per class), using each checkpoint's own training-only `mean`/`std`.
- **`RE-BN-primary`:** single fixed permutation `np.random.default_rng(783).permutation(1800)` applied to the 1,800 training files sorted by filename (`axion`, `cdm`, `no_sub`), split into **8 equal batches of 225** (`65–89` images per class in every batch). `reset_running_stats()` with `momentum=None`, `torch.no_grad()`, non-BN layers kept in `eval()`.
- **Replay control (`#1195`):** starts from each checkpoint's saved running averages with `momentum=0.1` and **no reset**, passing the trainer's exact last-epoch 57 batches (`batch_size=32`, `epochs=25`, `rng_isolation=True`, `augment_mode='batch'`, ordered via `iter_class_files(root, ('no_sub', 'cdm', 'axion'))`) once with their real training turns and once upright. Plain-average replay (`reset_stats=True, momentum=None`) is kept alongside as context.
- **Pre-specified replay reading thresholds:** `wrong_orientation` if `|turns - ORIG| <= 0.03` and `upright - ORIG >= 0.05`; `lagging_averages` if `turns - ORIG >= 0.05`; `unclear` otherwise.
- **`model.train()` diagnostic:** evaluated strictly on cloned models with `track_running_stats=False` and never reported as held-out accuracy.

### Results Known Before Locking This Protocol

- Preliminary `#360` recalibration notes in the `#783` issue body: seed 1 `0.6506 → 0.8269`, seed 2 `0.7908 → 0.7656`, seed 3 `0.7692 → 0.8342`.
- `#426` measured-run training diagnostics (`docs/model1_measured_run/`): seed 1 (`loss 0.3157`, `train_acc 0.8772`, `val_acc 0.6486`, `ECE 0.1097`), seed 4 (`0.3146 / 0.8789 / 0.7081`), seed 2 (epoch 19 `1.0627 / 0.4272` → final `0.7594 / 0.6917`).
- `#1195` orientation-replay table across `#426`, `#360`, `cnn_medium_s4_ep25_t4`, `cnn_medium_s4_ep60`, `resnet_small_s4_ep60`, and `c4_equiv_matched_ep60` (e.g., `#360` seed 1 `0.6506 → 0.8050` at 90° / `0.6453` w/ turns / `0.8383` upright; `#426` seed 1 `0.6486 → 0.8292 / 0.6378 / 0.8533`).
- `@supremeinferno`'s three sorted-vs-shuffled pairs on `#360` seeds 1–3 (`0.823, 0.773, 0.846` sorted vs. `0.838, 0.786, 0.854` shuffled).

## Primary Results (`RE-BN-primary` vs. `ORIG`, 3,600 Validation Images)

### Set A — `#360` Frozen Checkpoints

| Seed | `ORIG` Acc | `RE-BN` Acc | `Δ Acc` | `ORIG` → `RE-BN` ECE | `ORIG` → `RE-BN` NLL | `ORIG` → `RE-BN` Brier | `ORIG` Recall (`no_sub, cdm, axion`) | `RE-BN` Recall (`no_sub, cdm, axion`) |
|---|---:|---:|---:|---:|---:|---:|---|---|
| 0 | 0.8564 | 0.8658 | +0.0094 | 0.0198 → 0.0381 | 0.3385 → 0.3288 | 0.2013 → 0.1907 | `0.996, 0.693, 0.881` | `0.993, 0.759, 0.845` |
| 1 | 0.6506 | 0.8394 | +0.1889 | 0.1000 → 0.0306 | 0.6944 → 0.3819 | 0.4580 → 0.2273 | `0.348, 0.908, 0.695` | `0.974, 0.720, 0.824` |
| 2 | 0.7908 | 0.7875 | -0.0033 | 0.1192 → 0.1126 | 0.5566 → 0.5565 | 0.3232 → 0.3227 | `0.915, 0.640, 0.818` | `0.943, 0.591, 0.828` |
| 3 | 0.7692 | 0.8553 | +0.0861 | 0.0895 → 0.0321 | 0.5465 → 0.3561 | 0.3248 → 0.2079 | `0.999, 0.408, 0.900` | `0.996, 0.748, 0.823` |
| 4 | 0.8203 | 0.8628 | +0.0425 | 0.0473 → 0.0416 | 0.4406 → 0.3380 | 0.2681 → 0.1971 | `0.849, 0.924, 0.688` | `0.988, 0.771, 0.830` |
| **Mean ± SD** | **0.7774 ± 0.0781** | **0.8422 ± 0.0322** | **+0.0647 ± 0.0775** | — | — | — | — | — |
| **5-seed ens.** | **0.8650** | **0.8664** | **+0.0014** | 0.1372 → 0.0847 | 0.4282 → 0.3695 | — | disagree: `0.2624 → 0.1097` | 95% t-CI (Δ): `[-0.0316, +0.1610]` |

### Set B — `#426` Measured-Run Checkpoints

| Seed | `ORIG` Acc | `RE-BN` Acc | `Δ Acc` | `ORIG` → `RE-BN` ECE | `ORIG` → `RE-BN` NLL | `ORIG` → `RE-BN` Brier | `ORIG` Recall (`no_sub, cdm, axion`) | `RE-BN` Recall (`no_sub, cdm, axion`) |
|---|---:|---:|---:|---:|---:|---:|---|---|
| 0 | 0.8231 | 0.8656 | +0.0425 | 0.0335 → 0.0342 | 0.4094 → 0.3356 | 0.2441 → 0.1928 | `0.998, 0.577, 0.895` | `0.996, 0.768, 0.833` |
| 1 | 0.6486 | 0.8542 | +0.2056 | 0.1097 → 0.0311 | 0.6900 → 0.3526 | 0.4499 → 0.2071 | `0.315, 0.893, 0.738` | `0.970, 0.756, 0.837` |
| 2 | 0.6917 | 0.7667 | +0.0750 | 0.0915 → 0.1746 | 0.6710 → 0.6580 | 0.3936 → 0.3844 | `0.985, 0.195, 0.895` | `0.973, 0.497, 0.830` |
| 3 | 0.7858 | 0.8622 | +0.0764 | 0.0651 → 0.0319 | 0.4850 → 0.3459 | 0.2925 → 0.1999 | `0.999, 0.455, 0.903` | `0.996, 0.751, 0.840` |
| 4 | 0.7081 | 0.8592 | +0.1511 | 0.0575 → 0.0328 | 0.6180 → 0.3418 | 0.3997 → 0.2004 | `0.514, 0.942, 0.668` | `0.973, 0.764, 0.841` |
| **Mean ± SD** | **0.7314 ± 0.0713** | **0.8416 ± 0.0421** | **+0.1101 ± 0.0666** | — | — | — | — | — |
| **5-seed ens.** | **0.8625** | **0.8694** | **+0.0069** | 0.1607 → 0.1000 | 0.4590 → 0.3750 | — | disagree: `0.3272 → 0.1239` | 95% t-CI (Δ): `[+0.0274, +0.1928]` |

## Last-Epoch Replay Control (`#1195`)

### Set A (`#360`)

| Seed | `ORIG` | Turns (`mom=0.1`) | Upright (`mom=0.1`) | Outcome | Turns (plain) | Upright (plain) |
|---|---:|---:|---:|---|---:|---:|
| 0 | 0.8564 | 0.8431 | 0.8708 | `unclear` | 0.8542 | 0.8703 |
| 1 | 0.6506 | 0.6644 | 0.8467 | `wrong_orientation` | 0.7750 | 0.8428 |
| 2 | 0.7908 | 0.7892 | 0.7886 | `unclear` | 0.7883 | 0.7883 |
| 3 | 0.7692 | 0.7858 | 0.8561 | `wrong_orientation` | 0.7825 | 0.8556 |
| 4 | 0.8203 | 0.8503 | 0.8644 | `unclear` | 0.8417 | 0.8647 |

### Set B (`#426`)

| Seed | `ORIG` | Turns (`mom=0.1`) | Upright (`mom=0.1`) | Outcome | Turns (plain) | Upright (plain) |
|---|---:|---:|---:|---|---:|---:|
| 0 | 0.8231 | 0.7675 | 0.8692 | `unclear` | 0.8081 | 0.8661 |
| 1 | 0.6486 | 0.6506 | 0.8531 | `wrong_orientation` | 0.7761 | 0.8564 |
| 2 | 0.6917 | 0.6872 | 0.7606 | `wrong_orientation` | 0.6825 | 0.7653 |
| 3 | 0.7858 | 0.8086 | 0.8644 | `wrong_orientation` | 0.8100 | 0.8661 |
| 4 | 0.7081 | 0.7936 | 0.8567 | `lagging_averages` | 0.7542 | 0.8578 |

## Sensitivity Controls (Mean ± SD Across Seeds 0–4)

| Recipe | Set A Mean ± SD (Ens.) | Set B Mean ± SD (Ens.) |
|---|---|---|
| `RE-BN-primary` (`alpha`, `8 × 225`, `seed=783`) | `0.8422 ± 0.0322` (`0.8664`) | `0.8416 ± 0.0421` (`0.8694`) |
| `sens-shuffle-0-bs225` | `0.8421 ± 0.0319` (`0.8661`) | `0.8413 ± 0.0420` (`0.8694`) |
| `sens-shuffle-1-bs225` | `0.8422 ± 0.0319` (`0.8664`) | `0.8414 ± 0.0420` (`0.8694`) |
| `sens-shuffle-2-bs225` | `0.8422 ± 0.0321` (`0.8667`) | `0.8421 ± 0.0419` (`0.8700`) |
| `sens-exact-pop` (Chan/Welford, `float64`) | `0.8421 ± 0.0323` (`0.8656`) | `0.8410 ± 0.0416` (`0.8697`) |
| `sens-sorted-alpha-bs256` | `0.8299 ± 0.0344` (`0.8536`) | `0.8302 ± 0.0457` (`0.8600`) |
| `sens-sorted-alpha-bs225` | `0.8293 ± 0.0313` (`0.8494`) | `0.8261 ± 0.0473` (`0.8536`) |
| `sens-bs32-sorted` | `0.8286 ± 0.0293` (`0.8475`) | `0.8263 ± 0.0471` (`0.8525`) |
| `sens-d4-bs225` (8× D4 expansion) | `0.7979 ± 0.0459` (`0.8636`) | `0.7559 ± 0.0454` (`0.8567`) |

`sens-d4-bs225` mixes flipped and unflipped orientations inside the same buffers (reproducing the `e2=0.1` tilt conflict), which lowers single-seed accuracy sharply compared with unaugmented `RE-BN-primary` (`-4.43 pp` Set A, `-8.57 pp` Set B).

## `model.train()` Diagnostic Only

With `track_running_stats=False` on class-sorted validation batches of 32 (each batch contains a single class), accuracies collapse to near chance:
- Set A: `0.3025, 0.3050, 0.2842, 0.2950, 0.2939`
- Set B: `0.3008, 0.3089, 0.2553, 0.2911, 0.3017`

This illustrates why `model.train()` validation-batch evaluation depends completely on batch composition and is never reported as an accuracy result.

## Artifacts & Reproduction

- Scripts: `scripts/recalibrate_bn.py`, `scripts/run_model1_bn_recalibration.py`
- Offline tests: `tests/test_bn_recalibration.py` (`11 passed`)
- Schema-v2 `RE-BN-primary` `val_probabilities.json` files (10 files, sorted per class matching `#958`, for `@ADxSD-143`'s standalone overlap PR) + both `bn_recalibration_summary.json` files: [`v3.0.0-bn783-val-probs`](https://github.com/ThatKJ/deeplense-robustness-research/releases/tag/v3.0.0-bn783-val-probs) (`bn783_rebn_primary_val_probabilities_v1.tar.gz`, SHA-256 `6b00744ba6ab7e4af8a86da04586457ae327a9cf809a9e7b7590c2e0c4e324cf`).
- Repro command (repeat with Set B directory and hashes):

```sh
uv run --locked python scripts/run_model1_bn_recalibration.py \
    --repo-root . \
    --raw-root <raw-10800> \
    --train-dir <train-1800> \
    --checkpoints-dir <shift360_model1_checkpoints>/checkpoints \
    --hashes-json <hashes_set_a.json> \
    --out-dir <out_set_a> \
    --device mps
```
