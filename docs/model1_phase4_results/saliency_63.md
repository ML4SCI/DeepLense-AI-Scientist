# Model I Phase 4 Integrated Gradients Saliency — 63 Benchmark Images (`#731`)

Descriptive follow-up to [`README.md`](README.md) completing the 63-image Integrated Gradients saliency step from the frozen `#731` protocol ([comment `8025198486`](https://github.com/ML4SCI/DeepLense-AI-Scientist/issues/731#issuecomment-8025198486), [comment `8047768067`](https://github.com/ML4SCI/DeepLense-AI-Scientist/issues/731#issuecomment-8047768067)). Per-image values for all 35 checkpoints × 63 images (`2,205` rows) are in [`saliency_63_per_image.csv`](saliency_63_per_image.csv). All previously merged files in `docs/model1_phase4_results/` (`README.md`, `phase4_analysis.json`, `confusion_counts.csv`, `figures/`) are unchanged.

## Executive Summary

Across the 63 original benchmark images at the narrow Einstein-ring annulus (`±0.25″`), every arm except `resnet_small_s4` concentrates more Integrated Gradients attribution on the ring than its randomized-weights control (`ig_over_input` vs. `random_ig_over_input`):

- **`c4_equiv_matched` (60 ep, P2):** `1.512` vs. `0.976` (`Δ = +0.537`), uniform across all three classes (`+0.575` `no_sub`, `+0.521` `cdm`, `+0.514` `axion`). `c4_equiv_small` (60 ep, extra) is similarly uniform across classes (`1.433` vs. `1.118`, `Δ = +0.316`).
- **`cnn_medium_s4` (25 ep MPS / 25 ep T4 / 60 ep T4):** `1.342` / `1.348` / `1.465` (all `Δ > 0`, `95% t-CIs` above zero), but strongly **class-asymmetric**: `no_sub` and `axion` sit well above random (`+0.287` to `+0.443`), while `cdm` is much closer to random (`+0.003` to `+0.151`).
- **`resnet_small_s4` (60 ep, P1):** **`1.114` vs. `1.100` (`Δ = +0.014`, 95% *t*-CI `[-0.112, +0.140]`)** — indistinguishable from its own randomized-weights control at `±0.25″`. It still shows among the lowest signal-pixel Spearman values vs. random (`0.528 ± 0.014`, alongside `c4_equiv_matched` at `0.532 ± 0.038`), meaning its attribution differs from random weights without concentrating in the narrow Einstein-ring annulus.
- **Wide annulus (`±0.50″`):** `resnet_small_s4` stands out at the narrow width only — at `±0.50″`, both 25-ep CNN arms' 95% *t*-CIs cover zero as well (`[-0.009, +0.351]` MPS ref, `[-0.017, +0.210]` T4 ctrl), and the 25-ep T4 arm's `+0.097` is close to `resnet_small_s4`'s `+0.086` (`[-0.020, +0.193]`).
- **`hybrid_matched_256` (60 ep, P3, undertrained):** `1.304` vs. `1.040` (`Δ = +0.264`), read next to its unfinished training (`56.4–67.4%` training accuracy in [`README.md`](README.md)).

Three caveats when reading `ig_over_input` and `Δ` across arms:
- **Compare against each checkpoint's own `random_ig_over_input`, not `1.0`** — raw IG is zero wherever pixels equal the blank baseline, so randomized networks do not always score `1.000` (especially at `±0.50″`, where randomized models reach ~`1.05–1.25`).
- **Randomized-weight draw variance is noticeable at `n = 5`:** even for the identical `cnn_medium_s4` architecture, SHA-256-derived `sanity_seed` draws span `0.977–1.226` across our 15 runs (`0.994–1.197` in `#426` Set B), shifting `ref_cnn_ep25_mps`'s mean baseline (`1.042`) below the T4 CNN arms (`1.143` / `1.147`). Treat modest `Δ` differences between arms cautiously (compare raw `ig_over_input` alongside `random_ig_over_input`).
- **Completeness gaps & sample size:** median `|gap/Δscore|` is `0.002–0.010` across all arms, with only `0–5/315` image-seed rows exceeding `0.5` (mostly small-logit cases where `|Δscore| < 0.11`; max `3.775` in `c4_equiv_matched` seed 1 `099_cdm_mass_0975`, `|Δscore| = 0.018`). Only 3 source groups (`000`, `050`, `099`) are scored, so everything here is strictly descriptive.

## Provenance & Settings

| Field | Value |
|---|---|
| Script & repo commit (`main`) | Unmodified `scripts/run_saliency.py` at `14c80257b55dc8ce362a2b3d7dd88d8f2286b130` (run via a lightweight namespace import shim for unused `pydantic_ai`, which is not preinstalled on Kaggle) |
| Image set (`benchmark_11cond` 7 orig. conditions) | Groups `000`, `050`, `099` × 3 classes × 7 conditions (`nominal`, `noise_redraw`, `mass_095`, `mass_0975`, `mass_1025`, `mass_105`, `ring_matched`) = **63 images** (9 nominal) |
| Parent `manifest.json` SHA-256 | `a36f093244522606768c140f8afbae059ca3afda2a7d6573f5d2233a9b82befe` (same 63 images as `docs/model1_measured_run/`) |
| Integrated Gradients | `steps=256`, `batch_size=16`, blank baseline (zero counts, normalized), true-class logit |
| Annulus definitions | `±0.25″` and `±0.50″` around each group's `ring_matched` target radius (`pixel_scale=0.05″/px`, center `(74.5, 74.5)`) |
| Randomized-weights sanity check | ON (`sanity_seed` derived from each checkpoint's SHA-256) |
| Grad-CAM cross-check | `cnn` and `resnet` families only (built-in) |
| Hardware & software | `Tesla T4, 580.178.04, 15360 MiB; Tesla T4, 580.178.04, 15360 MiB` (2 GPU(s)), Python `3.13.16`, PyTorch **`2.11.0+cu130`** *(note: differs from `uv.lock` PyTorch `2.13.0`)*, NumPy `2.1.3`, Pydantic `2.14.1` |
| Total wall-clock time (all 35 checkpoints) | `2161.1s` (`36.02 min`) |
| Checkpoints | All 35 Phase 4 checkpoints verified against `README.md` SHA-256s (`v1.0.0-checkpoints` + `v2.0.0-phase4-checkpoints`) |

## Per-Class Ring Concentration (`ig_over_input`, 5-Seed Mean ± SD)

### Narrow Annulus (`±0.25″` around the Einstein ring)

| Arm | `no_sub` IG/in (rnd, `Δ`) | `cdm` IG/in (rnd, `Δ`) | `axion` IG/in (rnd, `Δ`) | All-63 IG/in (rnd, `Δ` [95% *t*-CI]) |
|---|---|---|---|---|
| cnn_medium_s4 (25 ep, MPS ref) | `1.423 ± 0.134` (`1.038`, `+0.385`) | `1.123 ± 0.083` (`1.039`, `+0.084`) | `1.479 ± 0.087` (`1.048`, `+0.431`) | **`1.342 ± 0.095`** (`1.042`, `+0.300` `[+0.142, +0.458]`) |
| cnn_medium_s4 (25 ep, T4 ctrl) | `1.430 ± 0.095` (`1.143`, `+0.287`) | `1.147 ± 0.128` (`1.143`, `+0.003`) | `1.467 ± 0.128` (`1.142`, `+0.325`) | **`1.348 ± 0.098`** (`1.143`, `+0.205` `[+0.091, +0.319]`) |
| cnn_medium_s4 (60 ep, epoch ctrl) | `1.585 ± 0.099` (`1.142`, `+0.443`) | `1.303 ± 0.111` (`1.152`, `+0.151`) | `1.507 ± 0.096` (`1.147`, `+0.359`) | **`1.465 ± 0.098`** (`1.147`, `+0.318` `[+0.191, +0.445]`) |
| resnet_small_s4 (60 ep, P1) | `1.127 ± 0.080` (`1.123`, `+0.004`) | `1.016 ± 0.089` (`1.093`, `-0.077`) | `1.199 ± 0.084` (`1.085`, `+0.114`) | **`1.114 ± 0.082`** (`1.100`, `+0.014` `[-0.112, +0.140]`) |
| c4_equiv_matched (60 ep, P2) | `1.540 ± 0.027` (`0.965`, `+0.575`) | `1.493 ± 0.072` (`0.972`, `+0.521`) | `1.504 ± 0.073` (`0.989`, `+0.514`) | **`1.512 ± 0.052`** (`0.976`, `+0.537` `[+0.416, +0.657]`) |
| hybrid_matched_256 (60 ep, P3) | `1.316 ± 0.118` (`1.028`, `+0.287`) | `1.270 ± 0.139` (`1.050`, `+0.221`) | `1.327 ± 0.174` (`1.043`, `+0.283`) | **`1.304 ± 0.136`** (`1.040`, `+0.264` `[+0.100, +0.427]`) |
| c4_equiv_small (60 ep, extra) | `1.425 ± 0.041` (`1.100`, `+0.325`) | `1.452 ± 0.028` (`1.127`, `+0.325`) | `1.423 ± 0.028` (`1.126`, `+0.297`) | **`1.433 ± 0.028`** (`1.118`, `+0.316` `[+0.269, +0.362]`) |
| *Context: `#426` Set B (`docs/model1_measured_run/`, 25 ep, CPU)* | `1.476 ± 0.056` (`1.084`, `+0.392`) | `1.288 ± 0.100` (`1.080`, `+0.208`) | `1.506 ± 0.073` (`1.069`, `+0.437`) | *(see `docs/model1_measured_run/`)* |

### Wide Annulus (`±0.50″` around the Einstein ring)

| Arm | `no_sub` IG/in (rnd, `Δ`) | `cdm` IG/in (rnd, `Δ`) | `axion` IG/in (rnd, `Δ`) | All-63 IG/in (rnd, `Δ` [95% *t*-CI]) |
|---|---|---|---|---|
| cnn_medium_s4 (25 ep, MPS ref) | `1.333 ± 0.108` (`1.126`, `+0.207`) | `1.109 ± 0.097` (`1.091`, `+0.018`) | `1.371 ± 0.080` (`1.084`, `+0.287`) | **`1.271 ± 0.092`** (`1.100`, `+0.171` `[-0.009, +0.351]`) |
| cnn_medium_s4 (25 ep, T4 ctrl) | `1.353 ± 0.079` (`1.203`, `+0.150`) | `1.134 ± 0.121` (`1.184`, `-0.050`) | `1.375 ± 0.103` (`1.185`, `+0.191`) | **`1.288 ± 0.090`** (`1.191`, `+0.097` `[-0.017, +0.210]`) |
| cnn_medium_s4 (60 ep, epoch ctrl) | `1.458 ± 0.090` (`1.208`, `+0.250`) | `1.237 ± 0.095` (`1.210`, `+0.027`) | `1.382 ± 0.084` (`1.191`, `+0.191`) | **`1.359 ± 0.086`** (`1.203`, `+0.156` `[+0.058, +0.254]`) |
| resnet_small_s4 (60 ep, P1) | `1.159 ± 0.075` (`1.072`, `+0.087`) | `1.063 ± 0.080` (`1.045`, `+0.019`) | `1.186 ± 0.076` (`1.033`, `+0.154`) | **`1.136 ± 0.076`** (`1.050`, `+0.086` `[-0.020, +0.193]`) |
| c4_equiv_matched (60 ep, P2) | `1.428 ± 0.017` (`1.082`, `+0.346`) | `1.387 ± 0.053` (`1.064`, `+0.323`) | `1.400 ± 0.049` (`1.057`, `+0.342`) | **`1.405 ± 0.036`** (`1.068`, `+0.337` `[+0.151, +0.524]`) |
| hybrid_matched_256 (60 ep, P3) | `1.368 ± 0.083` (`1.067`, `+0.301`) | `1.348 ± 0.095` (`1.079`, `+0.268`) | `1.374 ± 0.072` (`1.069`, `+0.305`) | **`1.363 ± 0.082`** (`1.072`, `+0.292` `[+0.179, +0.404]`) |
| c4_equiv_small (60 ep, extra) | `1.363 ± 0.036` (`1.241`, `+0.122`) | `1.409 ± 0.008` (`1.206`, `+0.203`) | `1.356 ± 0.034` (`1.190`, `+0.167`) | **`1.376 ± 0.023`** (`1.212`, `+0.164` `[+0.123, +0.206]`) |
| *Context: `#426` Set B (`docs/model1_measured_run/`, 25 ep, CPU)* | `1.385 ± 0.048` (`1.125`, `+0.260`) | `1.249 ± 0.111` (`1.145`, `+0.104`) | `1.414 ± 0.035` (`1.129`, `+0.285`) | *(see `docs/model1_measured_run/`)* |

## Per-Condition Breakdown (`±0.25″`, `ig_over_input` vs. Randomized Control)

| Arm | `nominal` (n=9) | `noise_redraw` (n=9) | Host Mass (4 conds, n=36) | `ring_matched` (n=9) | Correct (`63` / `nom 9` / `ring 9`, mean) |
|---|---|---|---|---|---|
| cnn_medium_s4 (25 ep, MPS ref) | `1.343` (`+0.301`) | `1.355` (`+0.311`) | `1.336` (`+0.294`) | `1.351` (`+0.312`) | `36.6` / `7.6` / `3.2` |
| cnn_medium_s4 (25 ep, T4 ctrl) | `1.346` (`+0.204`) | `1.358` (`+0.213`) | `1.341` (`+0.200`) | `1.367` (`+0.221`) | `37.2` / `7.8` / `3.2` |
| cnn_medium_s4 (60 ep, epoch ctrl) | `1.448` (`+0.304`) | `1.449` (`+0.301`) | `1.456` (`+0.309`) | `1.530` (`+0.382`) | `38.8` / `8.6` / `3.0` |
| resnet_small_s4 (60 ep, P1) | `1.112` (`+0.012`) | `1.119` (`+0.007`) | `1.109` (`+0.010`) | `1.134` (`+0.039`) | `36.0` / `8.0` / `3.0` |
| c4_equiv_matched (60 ep, P2) | `1.519` (`+0.550`) | `1.530` (`+0.552`) | `1.505` (`+0.528`) | `1.514` (`+0.543`) | `38.4` / `7.6` / `3.4` |
| hybrid_matched_256 (60 ep, P3) | `1.296` (`+0.258`) | `1.339` (`+0.290`) | `1.297` (`+0.257`) | `1.305` (`+0.271`) | `32.4` / `5.0` / `4.4` |
| c4_equiv_small (60 ep, extra) | `1.438` (`+0.324`) | `1.440` (`+0.327`) | `1.432` (`+0.312`) | `1.429` (`+0.310`) | `43.8` / `6.2` / `6.0` |

## Blank-Baseline Class & Attribution Sign (`score < baseline_score`)

Integrated Gradients sums to `score − baseline_score` (up to Riemann error), so `#1090` highlighted that the blank (zero-count) image itself receives a confident predicted class that varies by arm and seed. The table below records the blank image's predicted class (argmax of the three `baseline_score` values) for seeds `0–4`, and how many of the `105` image-seed evaluations per class (`5 × 21`) have `score < baseline_score`:

| Arm | Blank image class (seeds `0–4`) | `no_sub` `< base` (`/105`) | `cdm` `< base` (`/105`) | `axion` `< base` (`/105`) |
|---|---|---:|---:|---:|
| cnn_medium_s4 (25 ep, MPS ref) | `no_sub`, `cdm`, `no_sub`, `no_sub`, `no_sub` | `79` | `35` | `8` |
| cnn_medium_s4 (25 ep, T4 ctrl) | `no_sub`, `no_sub`, `no_sub`, `no_sub`, `no_sub` | `93` | `24` | `0` |
| cnn_medium_s4 (60 ep, epoch ctrl) | `no_sub`, `no_sub`, `no_sub`, `no_sub`, `cdm` | `72` | `34` | `0` |
| resnet_small_s4 (60 ep, P1) | `no_sub`, `cdm`, `cdm`, `cdm`, `no_sub` | `42` | `63` | `9` |
| c4_equiv_matched (60 ep, P2) | `cdm`, `cdm`, `cdm`, `cdm`, `cdm` | `12` | `80` | `21` |
| hybrid_matched_256 (60 ep, P3) | `axion`, `no_sub`, `axion`, `no_sub`, `cdm` | `24` | `38` | `40` |
| c4_equiv_small (60 ep, extra) | `no_sub`, `no_sub`, `cdm`, `no_sub`, `no_sub` | `84` | `62` | `0` |

## Per-Lens-Group Breakdown (`±0.25″`, `ig_over_input` vs. Randomized Control)

Mean over 21 images × 5 seeds (`105` evaluations per group):

| Arm | Group `000` (IG vs. rnd) | Group `050` (IG vs. rnd) | Group `099` (IG vs. rnd) |
|---|---|---|---|
| cnn_medium_s4 (25 ep, MPS ref) | `1.308` vs. `1.017` | `1.692` vs. `0.999` | `1.025` vs. `1.109` |
| cnn_medium_s4 (25 ep, T4 ctrl) | `1.311` vs. `1.136` | `1.677` vs. `1.093` | `1.055` vs. `1.199` |
| cnn_medium_s4 (60 ep, epoch ctrl) | `1.425` vs. `1.139` | `1.776` vs. `1.092` | `1.194` vs. `1.210` |
| resnet_small_s4 (60 ep, P1) | `1.075` vs. `1.051` | `1.268` vs. `1.155` | `0.999` vs. `1.094` |
| c4_equiv_matched (60 ep, P2) | `1.539` vs. `0.950` | `1.734` vs. `0.897` | `1.263` vs. `1.079` |
| hybrid_matched_256 (60 ep, P3) | `1.297` vs. `1.029` | `1.480` vs. `0.992` | `1.136` vs. `1.100` |
| c4_equiv_small (60 ep, extra) | `1.494` vs. `1.123` | `1.574` vs. `1.012` | `1.232` vs. `1.219` |

## Randomized-Weights Sanity Check, Grad-CAM & IG Completeness

| Arm | Signal-px Spearman (IG vs. rnd) | All-px Spearman (IG vs. rnd) | Grad-CAM vs. IG (sig-px) | Grad-CAM vs. rnd (all-px) | Rel. Gap med / p95 / max | `\|gap/Δscore\| > 0.5` | Mean s / seed |
|---|---|---|---|---|---|---:|---:|
| cnn_medium_s4 (25 ep, MPS ref) | `0.553 ± 0.022` | `0.915 ± 0.004` | `0.345 ± 0.052` | `0.044 ± 0.040` | `0.004` / `0.073` / `2.645` | `1/315` | `94.3s` |
| cnn_medium_s4 (25 ep, T4 ctrl) | `0.589 ± 0.010` | `0.922 ± 0.002` | `0.345 ± 0.025` | `0.162 ± 0.112` | `0.008` / `0.106` / `1.825` | `5/315` | `94.2s` |
| cnn_medium_s4 (60 ep, epoch ctrl) | `0.589 ± 0.016` | `0.922 ± 0.003` | `0.362 ± 0.017` | `0.144 ± 0.104` | `0.005` / `0.073` / `1.990` | `2/315` | `94.5s` |
| resnet_small_s4 (60 ep, P1) | `0.528 ± 0.014` | `0.910 ± 0.003` | `0.232 ± 0.050` | `0.115 ± 0.193` | `0.002` / `0.023` / `0.227` | `0/315` | `37.3s` |
| c4_equiv_matched (60 ep, P2) | `0.532 ± 0.038` | `0.911 ± 0.007` | n/a | n/a | `0.010` / `0.126` / `3.775` | `5/315` | `249.9s` |
| hybrid_matched_256 (60 ep, P3) | `0.570 ± 0.049` | `0.918 ± 0.009` | n/a | n/a | `0.002` / `0.072` / `0.883` | `1/315` | `72.6s` |
| c4_equiv_small (60 ep, extra) | `0.601 ± 0.012` | `0.924 ± 0.002` | n/a | n/a | `0.003` / `0.028` / `0.166` | `0/315` | `177.2s` |

**Cross-device check (`resnet_small_s4_ep60` seed 0, Kaggle CUDA vs. local MPS/CPU):** `63/63` identical predicted classes; max `|Δ ig_over_input|` = `1.12e-05` (`±0.25″`) / `5.38e-06` (`±0.50″`), mean = `1.93e-06` (`±0.25″`).

## Per-Seed `±0.25″` Summary (`ig_over_input` / `random_ig_over_input`, All 63 Images)

| Arm | Seed 0 | Seed 1 | Seed 2 | Seed 3 | Seed 4 | Mean `Δ` |
|---|---:|---:|---:|---:|---:|---:|
| cnn_medium_s4 (25 ep, MPS ref) | `1.385/1.076` | `1.190/1.080` | `1.417/1.021` | `1.308/1.054` | `1.408/0.977` | `+0.300` |
| cnn_medium_s4 (25 ep, T4 ctrl) | `1.412/1.160` | `1.324/1.126` | `1.264/1.151` | `1.255/1.128` | `1.484/1.148` | `+0.205` |
| cnn_medium_s4 (60 ep, epoch ctrl) | `1.590/1.140` | `1.358/1.147` | `1.528/1.132` | `1.467/1.226` | `1.381/1.090` | `+0.318` |
| resnet_small_s4 (60 ep, P1) | `1.137/1.114` | `1.039/1.043` | `1.060/1.147` | `1.089/1.131` | `1.246/1.066` | `+0.014` |
| c4_equiv_matched (60 ep, P2) | `1.555/0.884` | `1.522/1.090` | `1.514/0.966` | `1.545/1.092` | `1.425/0.846` | `+0.537` |
| hybrid_matched_256 (60 ep, P3) | `1.158/0.958` | `1.512/1.043` | `1.224/1.078` | `1.273/1.088` | `1.354/1.035` | `+0.264` |
| c4_equiv_small (60 ep, extra) | `1.470/1.114` | `1.419/1.093` | `1.431/1.152` | `1.451/1.177` | `1.396/1.054` | `+0.316` |

## Output Checksums (`saliency.json` & Source Checkpoints)

| Arm | Seed | Checkpoint SHA-256 | `saliency.json` SHA-256 | `maps.npz` SHA-256 | `sanity_seed` |
|---|---:|---|---|---|---:|
| `ref_cnn_ep25_mps` | `0` | `9cb35eaf127f2665bd2f0ccff67be04c9d5af7d300f9ea6c08b068b9a94e9859` | `98966fd85501c4f3fc42386821e804d9c700b273ffbc95e44eb62739f68112c4` | `760a7610f168c1a366c3201a18c3996bd46891789030fa8a729cef43a24a6c3d` | `705717049798160998` |
| `ref_cnn_ep25_mps` | `1` | `3a593700dabb45f6675037ce45ff6fff787984bcc12231562c8286380afb04e8` | `e185c1732a595119c000f279aef9437631ef1703e2c64940b048b275d99fa324` | `3adec1c0ae1e97ba70a386cdf273e225b78f3e710fd8dbd6f9a218c98cab677f` | `262778262746018911` |
| `ref_cnn_ep25_mps` | `2` | `65f260f94a5afa2c0c538df0ecdae1126df193eb82fe33430c1bbad0578871d6` | `b324e4d8c2319c519962b8c1b1c7a736a19292fb2f9c01067492fda90fbd9ecc` | `e97aefa246d1aaaec2ae7fa17863b060c173ecf955fe67be42b4ac00734b04bb` | `459127535375331234` |
| `ref_cnn_ep25_mps` | `3` | `1d261182b98d7c53df612e3934deacbfaf02f4c2cf1a3da0dfec406d911a7672` | `afe630102b96798a0bdc33d26228e593d21ad0e5f26bec512bcfb770e5223320` | `d9f15ee548040ad8a1185102537116619d2d0c04af5c5bda65f2e71e21e5de64` | `131274095585712069` |
| `ref_cnn_ep25_mps` | `4` | `d44311f10af530cad4bf0975f243d2c070622ca22cbc0a6907a446cdac92565e` | `4872552320cc45c2c92e0d5455bd2ce382bda1657d6616e69a372c4abb7f1771` | `a46711f135b579bc4adc659addbbc657b273a9cfe61c67cd0304b854c6f6218e` | `955943030403060492` |
| `cnn_medium_s4_ep25_t4` | `0` | `2f95a051497ef59b84f7f7d3b66fff5451bb280fa7313e3222ccf4fe0c2a6dec` | `37f10acef20949c1950cae94d2736e30edb6f7e39f935f449ba523cd33f40636` | `25efa122f3f708e58ee24432f7944d79a62d5626448862697cf36e51e7dadc05` | `214301435143647065` |
| `cnn_medium_s4_ep25_t4` | `1` | `bff1c9bb9750e2050005ac50a55ec3b7b884cbdf042e1a8fef3a128764e1f002` | `2d52544cd94edf88b85e698319937551612c2dd8f57ba3f39c735deadf875a39` | `003296cb930e387ece916b3c194305bfd50ce1f8de78f5abb8b8727a042de883` | `864441108635389472` |
| `cnn_medium_s4_ep25_t4` | `2` | `8314a855fb39131d602d700dd7966de645857c2b04b26c96762f366119bd719a` | `0df8dd8420107e19c46c13641700c5f8aaea193a525872d1a83d51a5fa405f77` | `7d277e7dcf91eaadb5378a9de39992f2a89b96d019b22d3d19115f5b1f6b4491` | `590334962858955057` |
| `cnn_medium_s4_ep25_t4` | `3` | `b68389d4be160408988f25b91a43b21ad1c5474ddfc86389368545041fc0f79d` | `8bc9f8ec19d15cf898cbf95e8f12a5492f17752d5501c6d01689ebc17d3cf45e` | `6c1d5948437c32a98894d45bd71c5cf64c2612a22dfd3749850b53e2b8f2a85b` | `821969180229197888` |
| `cnn_medium_s4_ep25_t4` | `4` | `3931d3aee419aa10223c390974c92951a8d8891577fd3edef11d0211211b9a0c` | `42f47c0a1c31d6691a9ea372d4b2c17fd9bde7d285360830dee8290241554f03` | `e2c808f9ecd9ec2e0565e3d5b86fe70ab7bbd78c00c9e05c0234e58b0e21e4f5` | `257581742632835745` |
| `cnn_medium_s4_ep60` | `0` | `7b86755ed2b71cc72e27931c43d43b64da9a2bc5643df1565041a742e1338ec8` | `f4d58c7053bb1406ca6dc66a5d3adb1d286571393a15efb1823409e712fba07f` | `6b7a320d748f97298ea970924caee7f706958e0572ccd96bb56ee83186418686` | `556308172729184716` |
| `cnn_medium_s4_ep60` | `1` | `98009d464765c15eefca430858a70c5c7ae8b4ff8a6c59196dfa97882c958a38` | `d69e6cec58a95a99d3898d265f0b012f00f4b8da6e71fd8f05904f7cd54a3b66` | `82889533771601f92c7b3bccf0db3101b4fadce578c8f1c5e8005aee611e8021` | `684557951183510549` |
| `cnn_medium_s4_ep60` | `2` | `f9308e3147c3e0774d8fd7c1676866ce9cde40206e2fc5340ec8c7b752fafa40` | `ee5a70cda58e02fe834cbaed3bfc32f009c37ffef37ddfed0129fd9903fe97c1` | `b439d78f7ee951520b7592baad5e5b65688cab6e24d878d837f26c0840ce773d` | `1122250503539670535` |
| `cnn_medium_s4_ep60` | `3` | `0a78c60e4aecc9f17044bd319c17f56c82a297cd6837a2a2734c46534ec30065` | `52b6aa878ed9af3eafb872c65c238c64bbb36bbfd6694900c5801c6581d49eba` | `afd97dd1266dc71b92ab9b9ccc76197a48a79b4b2dc843568a48b9fa0fa162f7` | `47160668892089503` |
| `cnn_medium_s4_ep60` | `4` | `66083383d62ef45085de3efe0308e1ca6c59e36e2591a8e598af4c52bf3638b6` | `ecd66f2ab273dbcd12e789e8bc76499c5f050c1c0a4c9ba30e00e76679939e57` | `61a3042e8b9f5534f358e1327dd03e553bd59429ed04b1d7e99b4482d1084279` | `459511439563091781` |
| `resnet_small_s4_ep60` | `0` | `8afa616e28505846adb67ff1af47160692c527b2ab50258b631ca1362c03a6b2` | `83e5aaf9d9d47e09cbcda7e02609d946d99483e1d59c77902dec2ad300a699c0` | `d0e5cff130e802c9b7059a535b5c378ea6f4c7b523e4e6e2aa39ed0d122b9830` | `625901490447648132` |
| `resnet_small_s4_ep60` | `1` | `37ef945aba797919baf8bcd9735944115e7e11caa171c47a441ed90d3f3c4d50` | `28e7dc047d460a5fd367a701be2943d3aad86fe896d6e577a4b44140ae384b2c` | `5c9acb2a1925cf80f93f352a19a4a8e4b73b0c65f1b212e58f4ba22fb2b4420a` | `251912706807273361` |
| `resnet_small_s4_ep60` | `2` | `1a630f845aeb42e056d06405f164667f6b38a401f90552a8909188967d7b179b` | `2d1607cfd6da0dfe0ed5a0f9f1d832a066a4a5378fd2f512b48a59cd7659d35f` | `08807e14c3d480de5f2107638b97e240ff2fca14a928ec299120228395ac76e8` | `118836283050996782` |
| `resnet_small_s4_ep60` | `3` | `e7d5c29478e75c2afbc322f40b6998284ea4f5be9f0f3f724563a1c92af6ae5e` | `148e40a583884a7e28171ed9463903c870f1a2c95c8be094bee85bf91d032bec` | `83d167ea7666382bd2c783d87cc1738c9fefdab99300df634c212b235f2a50c9` | `1044092020983756226` |
| `resnet_small_s4_ep60` | `4` | `2afd3c1a7478391c3cabdc059af0a82ffd064e2427d7c692d968b4b7053e2225` | `17ef2feaedc05f278195ab808b5c7d18f51761029012d8be0059537df67e2968` | `028149b0defb17a2a33a004da1690179f2b6a5c1f518d33fc1991ccce0fb038e` | `193606137688851345` |
| `c4_equiv_matched_ep60` | `0` | `d1c380c125c4c3e033bd82562209f822ba4c0af4b528fc52497f0b1cb3fe4367` | `5c5787eb56005ddf638b3562dd20e531ddea889b10907a0ed6c0f9070b568316` | `c624257eb5a28e9750227d1cf8e773c8b19a658517913b4a15cdcad0851f7fa4` | `944691646339763262` |
| `c4_equiv_matched_ep60` | `1` | `8569347614c5a5d88dfa2f70a706c5f8ebe7bbc07b6ff0877ae4a396e459f0fb` | `79e1f3bb42129f78a0ad0753c900eb2454c1ec6eb6305391ae4b305b6c06af6f` | `e0493d21ba227417f7f3b362bfa02e9efd33d9b8a6f512067fe04b62b49133f7` | `600829535084894813` |
| `c4_equiv_matched_ep60` | `2` | `afa86ed11f329476e3460f722e186b78e31b71baac24e2a8f83c9fc4050ee9cd` | `748e42e8b5f54516cf3598ebb979156544a513d60927402dc0e989f88901fbac` | `6f365b0a313a793dc9a3e04231a1807a2ecc888188a734a1542b20f47782e993` | `791093037323462983` |
| `c4_equiv_matched_ep60` | `3` | `55a81bcad7b090916bacc66e7ec03b9c40eb61659bf5597446ffc443a8482db4` | `382e288cf3a09e6b57413f044ec14cae6c8eddf4c8dcd89a2ead80d96cf5d00a` | `a9c7de2ee4f41ead6e5581b32bf2fa276d575ec22cb10e0362df975dbb0ebb9d` | `385763365457955081` |
| `c4_equiv_matched_ep60` | `4` | `f5f76537097a8fc032cbbb16d24399316c6f654b741d7407bb8f7275a6b7c3d1` | `b5369f70078dbff78037e0a6c7f70bfb89f4abd2dbe7959160f3737bf3bc4221` | `af9fa30caa1b0e082f4d6d698221c58f03b967e2f1c927da35a3f29b7b690811` | `1107734134099781884` |
| `hybrid_matched_256_ep60` | `0` | `98cbabc8996d70b7ba5ccf5496afe146052e462d9bb8e1315b82f264b4dc35d0` | `48a1a904137d8995291497533c8038e39f3230e37bf4f38183adc667d014fafc` | `7265fe5b359d170e013414dda8f0a8255e5000d39ae37362938233ef03a73822` | `688130162005825291` |
| `hybrid_matched_256_ep60` | `1` | `862de51cae8a41607ce5f28a1ecc7c05b6f12abfb955838f09f6f95b37394af3` | `19599e155223d2ac5e427fb31f4ef550911179e38976c53111a4d45118655dba` | `de1f276f339531171f88bf58c5f451b6cdba67034e6f43da4d84b6544d9f6410` | `604289742899029014` |
| `hybrid_matched_256_ep60` | `2` | `2bb2296e7098ccf8421af279f800dfc49d08690e4d4ed07e9acd31080e7b8171` | `c2f25323a0826d718c7ca80ec9ab7fccd1aaec0e1ee721bddd0892f5a6d46ec6` | `5590626ad5425e395f0f23527d959b1d2cdcf99789e362244a28e7e036cea1cb` | `196789040237350095` |
| `hybrid_matched_256_ep60` | `3` | `4f735da6d58a5b78fe9e5ae31410470415ad73889e2ae9d30c83e313072bba8d` | `96ddd263984329dc1f95049af45e4ff5a4d70cb45b28586a8bf02a7a780dd5f8` | `a5d66763a7e045c6e699c6d56fa05a080915274d790a02d77f40b91dc7a4c34d` | `357813907652912567` |
| `hybrid_matched_256_ep60` | `4` | `f23430acc76db79add3288dc5717895e8c78b1f400c8b3091e40e647c859dc02` | `1ee7fce5e6c8665932d2cf00a41b359b0a3328509fe82fce2fbd461126263757` | `a74ff7dbdd1320330caaf9b925d988b64ba73e5c55ba467c84ed44c1b2d1eeb8` | `1090789248412867449` |
| `c4_equiv_small_ep60` | `0` | `12d25c35583804c1bfce9acbe4d3803e0376af53a4e4457e8132b8685a28e180` | `1cce62591c4730b81c69dbd2c8d3bde19f319fae36ce2b0845516319815c1fe6` | `0ed29432a385f69f81bd6906ec526f550f5872fbb063ee13ce2b8a9eb6848ae4` | `84765488873439308` |
| `c4_equiv_small_ep60` | `1` | `07a45afa351d18caad353a479ab555326a04f635bead52e92702cac6591a65e9` | `e3c45e2e4eb3c1640acd612bba97ab31cb7bbc79616407f34fc95dd58acdf1bc` | `3fad99767e9c1a9d954ceba9649baa40007cf0ad207b32f2a20817c2ad3b8634` | `34416567820341644` |
| `c4_equiv_small_ep60` | `2` | `dd47ef690d9462fb44e5915fbb9f98597c0f4af04a9bb90ceb708fd449888d93` | `63129c5ba4028d9304a1be6ae457c0e1fccb780c181f7b760ae9259484c950db` | `5f98230ef59cb93382149782af76ddc3dfcc891f62b982d0e331ab966017eb3f` | `996561015012935215` |
| `c4_equiv_small_ep60` | `3` | `5dd2d6db1aebe2a203efd63255a46b5dc40702ea72074792714e120404d62c7d` | `396046b4411c1db8008fd1dfb067d352854bb16a87ffec38711c6723264bf10d` | `e73ee5606af5457f099787f81792a55f645e99d8ae7a6604bcafc462f1295b91` | `422543889198399018` |
| `c4_equiv_small_ep60` | `4` | `74a80af4550fedc9428c7502fce60b464d858296c0fd34fef5eb4ea5856e66eb` | `756ff05753f9aaefa540284767867c30d7ce799391cd7a9996e9ce37a30253fc` | `623beca11f4500472ace55339a1dcb35d6b62736bd3fce509750ecfb21cd9369` | `525373796812652252` |

## Reproduction

```sh
# Run on any downloaded Phase 4 checkpoint from v1.0.0-checkpoints or v2.0.0-phase4-checkpoints
uv run python scripts/run_saliency.py \
    --checkpoint <checkpoint.pt> \
    --manifest <benchmark_11cond>/manifest.json \
    --groups 0,50,99 \
    --conditions nominal,mass_095,mass_0975,mass_1025,mass_105,noise_redraw,ring_matched \
    --steps 256 --batch-size 16 --device cuda \
    --output <out_dir>
```

## Limitations

- **Small descriptive sample:** Only 3 source groups (`000`, `050`, `099`, 63 images total) are evaluated, matching `#426` / `docs/model1_measured_run/`; no formal hypothesis tests are run on these numbers.
- **All-pixel Spearman inflation:** Shared zero-count background pixels keep all-pixel Spearman high even for random maps; use signal-pixel Spearman (`x != baseline`) and `ig_over_input − random_ig_over_input` instead.
- **Unfinished `hybrid_matched_256` training:** As documented in [`README.md`](README.md), `hybrid_matched_256` stayed stalled through epoch 15 on 5/5 seeds and ended at `56.4–67.4%` training accuracy, so its saliency maps reflect an undertrained checkpoint.
- **Annulus share is not causal localization:** A higher Einstein-ring attribution share indicates where the true-class logit reacts to pixel changes relative to the blank baseline, not proof that the model identifies dark-matter substructure rather than radial brightness or host mass (see `#865` for counterfactual controls).
- **External release & kept maps:** All 35 `saliency.json` files, the 7 kept seed-0 `maps.npz` files, `run_meta.json`, and `SHA256SUMS` are published at [`v2.1.0-phase4-saliency-63`](https://github.com/ThatKJ/deeplense-robustness-research/releases/tag/v2.1.0-phase4-saliency-63) (`phase4_731_saliency_63_v1.tar.gz`, SHA-256 `f11b002531ac02a41959b23b1cd991046f9c26d7758dce67f22cb7b28c52c969`). The **28 seed 1–4 `maps.npz` files were not kept**; only their SHA-256 digests were recorded above. Per-image scalar values for all 35 checkpoints × 63 images are committed in [`saliency_63_per_image.csv`](saliency_63_per_image.csv).
