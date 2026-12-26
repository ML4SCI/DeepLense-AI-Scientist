# Model I Phase 4 Cross-Architecture Distribution-Shift Results (`#731`)

Confirmatory cross-architecture evaluation on the fresh **`[731, 1]` holdout** (`100` paired source groups × `3` classes × `11` conditions = `3,300` images, `campaign="holdout"`), plus descriptive replication on `benchmark_11cond` (`[360, 2]`) using the **same checkpoint SHA-256s** (not new training runs). Follows the protocol locked in [#731 comment `8025198486`](https://github.com/ML4SCI/DeepLense-AI-Scientist/issues/731#issuecomment-8025198486) (2026-12-24 07:36Z) and [#731 comment `8047768067`](https://github.com/ML4SCI/DeepLense-AI-Scientist/issues/731#issuecomment-8047768067) (2026-12-24 22:08Z).

Existing documents [`docs/model1_distribution_shift.md`](../model1_distribution_shift.md) and [`docs/model1_reference_run/`](../model1_reference_run/) are untouched. Machine-readable outputs are in [`phase4_analysis.json`](phase4_analysis.json) and per-seed confusion matrices (770 rows: 2 sets × 7 arms × 11 conditions × 5 seeds) are in [`confusion_counts.csv`](confusion_counts.csv).

> **Pending follow-up (`Part of #731`):** Integrated Gradients saliency on the 63 benchmark images from the frozen protocol has **not** been run in this PR and will follow in a separate small PR adding `saliency_63.md` in this folder and closing `#731` (`#865` asks a separate question and does not cover it).

---

## Summary of Key Findings

In short, **the `ring_matched` failure is not specific to `cnn_medium_s4`**: `resnet_small_s4` (`-51.9 pp`) and `c4_equiv_matched` (`-41.9 pp`) drop about as much as the 60-epoch CNN (`-48.7 pp`).

1. **Primary Holm-adjusted contrasts (`m = 3`, two-sided Welch's t-test vs. frozen 25-ep MPS `cnn_medium_s4` on `[731, 1]`):** **no primary arm is significant after Holm correction at `α = 0.05`** (`p_holm = 0.0930`, `0.7478`, `0.0930`). `c4_equiv_matched` shows a small estimate (`-1.2 pp`, unadjusted 95% CI `[-10.7, +8.2]`), while `resnet_small_s4` (`-10.4 pp`, `[-19.8, -0.9]`) and `hybrid_matched_256` (`+10.9 pp`, `[+1.5, +20.3]`) remain **inconclusive** rather than null — both unadjusted intervals exclude zero, and both estimates lie just below the ~13 pp 5-seed MDE.
2. **Hardware control (`cnn_medium_s4`, 25 ep T4 vs. 25 ep MPS):** mean `Δ̄₉` agrees closely (`-20.01` vs. `-20.69 pp`, `diff = +0.67 pp`, 95% CI **`[-10.90, +12.24]`**, `p_raw = 0.896`), though five seeds cannot rule out a ~10 pp difference (seed 4 differs by ~11 pp) and PyTorch versions differ (`2.11.0+cu130` vs. `2.13.0`).
3. **Epoch control (`cnn_medium_s4`, 60 ep T4 vs. 25 ep T4):** separates epochs from hardware. Training to 60 epochs gives `Δ̄₉ = -7.13 pp` (SE `3.73`, df `4.41`, `p_raw = 0.122`, 95% CI `[-17.12, +2.86]`) and nominal accuracy `+9.33 pp` (`[-1.48, +20.15]`). Both mean intervals cover zero; the clearest difference is **seed spread**, where `Δ̄₉` SD drops from **`8.13` to `1.84 pp`**.
4. **Among the 60-epoch arms (descriptive, matched epoch budget):**
   - **`c4_equiv_matched`** reaches the **highest nominal accuracy (`92.00% ± 0.94%`)** and outperforms `cnn_medium_s4` (60 ep) in mean 9-shift absolute accuracy on both sets (`70.08%` vs. `62.12%`, **`+7.96 pp`** on holdout; `67.53%` vs. `60.17%`, **`+7.36 pp`** on benchmark). Its `Δ̄₉` lead over `cnn_ep60` is `+5.23 pp` (`p_raw = 0.0049`) on the holdout and `+3.02 pp` (`p_raw = 0.101`) on `benchmark_11cond`.
   - **`resnet_small_s4`** matches `cnn_medium_s4` (60 ep) nominally (`88.73%` vs. `89.27%`) with the largest mean drop (`Δ̄₉ = -31.08 pp`, `ring_matched = 36.87%`, `psf_016` `axion` recall `0.200`).
   - **`hybrid_matched_256`** triggered `stalled_early` through epoch 15 on `5/5` seeds; its training loss first fell below `ln 3 − 0.05` at epochs **`41, 37, 34, 47, and 27`**, ending at **`56.4–67.4%` training accuracy**. It has not finished training, so its `Δ̄₉` (`-9.80 pp`) does not yet characterize the architecture.
5. **Crossover in `c4_equiv_small` (1.17M params, descriptive extra outside Holm):** keeps **`75.07%` on `ring_matched`** (`Δ = -10.00 pp`, AUC `0.9139`, `cdm` recall `0.840`) and **`80.15%`** on host-mass shifts, while dropping to **`38.30%` on background noise** (`bkg_002 = 39.53%`, `bkg_003 = 37.07%`, predicting `0.0%` `no_sub` and `86.7%` / `79.1%` `axion`). Against `c4_equiv_matched`, the five seeds do **not** overlap on `ring_matched`, `bkg_002`, or `bkg_003` on either dataset.
6. **Same-checkpoint check on `benchmark_11cond` (`[360, 2]`):** the `Δ̄₉` ordering matches the holdout, while nominal accuracy is `1.2–5.5 pp` higher on the holdout for every arm and `cnn_medium_s4` (60 ep) swaps nominal order with `resnet_small_s4`. These are the **same checkpoints scored on two image sets**, not independent training runs.

![Nominal accuracy vs. Delta_9 on fresh holdout](figures/fig1_nominal_vs_delta9.png)
![Per-family absolute accuracy heatmap](figures/fig2_family_accuracy_heatmap.png)
![Holdout vs benchmark_11cond replication](figures/fig3_holdout_vs_benchmark_replication.png)

---

## Provenance & Execution Environment

| Field | Value |
|---|---|
| Training & scoring commit (`main`) | `e080ca85b4ba2933467c505e3d42af36069d2ffb` (includes `#784`, `#833`, `#896` @ `36fabd0`, `#818`) |
| Holdout generator commit | `ecd4c8b6f9ab3c1ccbcb0114fea9571bc1f48e6a` (PR `#896` head, in `main` history) |
| Holdout manifest (`[731, 1]`, `campaign="holdout"`) | SHA-256 `28a5291b388493480a16c9950451c98aa3eb7bdf38f84c06415827a0b9755004` (also attached separately to the checkpoint release) |
| Holdout uniqueness | `3,300` files / `3,200` unique SHA-256s (100 repeated `no_sub` `ring_matched == nominal` pairs by design); `0` overlap vs. `train_1800`, `val_e1_3600`, `benchmark_11cond` |
| Training dataset | `train_1800` (`600`/class), canonical SHA-256 `88738158b813e36cb2699b7d1c0e1520a69aa75a4bde90146ec7319e96c80c35` |
| Nominal dev validation (`at_chance_final`) | `val_e1_3600` (`1,200`/class), canonical SHA-256 `7c08f94e2a4b9205cead7957dcdb9c2ef10f2d4ed21a892663acf439267cff50` |
| Training recipe (all new arms) | Exact `#360`: `AdamW`, `lr=3e-4`, `weight_decay=1e-4`, `batch_size=32`, `CosineAnnealingLR(T_max=epochs)`, batch-wide flips/90° rotations, `dropout=0.0`, `fp32`, BN stats as trained |
| Training software & GPU (T4) | `Tesla T4, 580.178.04` (×2, total wall `8300.6s` = `2.31 h`), PyTorch **`2.11.0+cu130`**, NumPy `2.1.3` *(note: differs from `uv.lock` PyTorch `2.13.0`)* |
| Scoring software & device (MPS) | Unmodified `scripts/eval_model1_distribution_shift.py` at `e080ca8`, Python `3.12.16`, PyTorch **`2.13.0`**, NumPy `2.4.6`, Pydantic `2.13.4`, `n_boot=2000`, `bootstrap_seed=0` |
| Checkpoint release (`v2.0.0-phase4-checkpoints`) | [`ThatKJ/deeplense-robustness-research` release](https://github.com/ThatKJ/deeplense-robustness-research/releases/tag/v2.0.0-phase4-checkpoints) (`phase4_731_model1_checkpoints_v2.tar.gz`, SHA-256 `d0903a63fd3f06fd5a430cd103a2429e519b1d3455c31bcd153b0152dce39013`) |
| Reference 25-ep MPS checkpoints (`v1.0.0-checkpoints`) | [`ThatKJ/deeplense-robustness-research` release](https://github.com/ThatKJ/deeplense-robustness-research/releases/tag/v1.0.0-checkpoints) (`shift360_model1_checkpoints_v1.tar.gz`, SHA-256 `cc42ac2b613125c6dc1f5f7c57b737bd1e5d1c3f21faae17dbc90565ed74c6a4`) |
| Radial brightness baseline | Shared `train_1800`-only `radial_baseline.npz` (`b50a111f1c44541b6dd576f030d9229e158b8b91ed53b0320e199f9c8af8a99b`); holdout nominal `0.7667`, `Δ̄₉ = -20.22 pp` |
| Reference per-epoch logs | Original Phase 2 artifacts do not store per-epoch loss curves, so `stalled_early` is **not** retroactively guessed for the 25-ep MPS reference |

---

## Confirmatory Results — Fresh `[731, 1]` Holdout

Primary endpoint $\bar{\Delta}_9$ = equally weighted mean paired accuracy change (`pp`) across the 9 non-control shifts (**excluding `noise_redraw`**). Image-level `grp b95` (2,000-rep bootstrap over the 100 source groups after averaging each group's paired Δ over the 9 shifts and 5 seeds, `default_rng(0)`) and 5-seed Student-*t* `seed t95` (`df = 4`) are kept strictly separate.

| Arm | Params | Nom. Acc (`±SD`) | `Δ̄₉` (pp) | `grp b95` (`Δ̄₉`) | `seed t95` (`Δ̄₉`) | Host Mass | Ring Matched | Background | PSF | `noise_redraw` *(ctrl)* |
|---|---:|---:|---:|---|---|---:|---:|---:|---:|---:|
| `cnn_medium_s4` (25 ep, MPS ref) | `2,538,787` | `0.7820 ± 0.0911` | **`-20.69`** | `[-22.54, -18.77]` | `[-30.27, -11.11]` | `0.5543 (-22.77)` | `0.3413 (-44.07)` | `0.5800 (-20.20)` | `0.7287 (-5.33)` | `0.7933 (+1.13)` |
| `cnn_medium_s4` (25 ep, T4 ctrl) | `2,538,787` | `0.7993 ± 0.0878` | **`-20.01`** | `[-21.82, -18.20]` | `[-30.12, -9.91]` | `0.5942 (-20.52)` | `0.3753 (-42.40)` | `0.6170 (-18.23)` | `0.7033 (-9.60)` | `0.7887 (-1.07)` |
| `cnn_medium_s4` (60 ep, epoch ctrl) | `2,538,787` | `0.8927 ± 0.0162` | **`-27.15`** | `[-28.84, -25.53]` | `[-29.43, -24.86]` | `0.6043 (-28.83)` | `0.4053 (-48.73)` | `0.5940 (-29.87)` | `0.7900 (-10.27)` | `0.8773 (-1.53)` |
| `resnet_small_s4` (60 ep, P1) | `2,796,515` | `0.8873 ± 0.0130` | **`-31.08`** | `[-33.03, -29.14]` | `[-33.62, -28.55]` | `0.5412 (-34.62)` | `0.3687 (-51.87)` | `0.5480 (-33.93)` | `0.7797 (-10.77)` | `0.9080 (+2.07)` |
| `c4_equiv_matched` (60 ep, P2) | `2,537,427` | `0.9200 ± 0.0094` | **`-21.92`** | `[-23.33, -20.53]` | `[-24.83, -19.01]` | `0.6437 (-27.63)` | `0.5007 (-41.93)` | `0.7303 (-18.97)` | `0.8857 (-3.43)` | `0.9147 (-0.53)` |
| `hybrid_matched_256` (60 ep, P3) | `2,706,851` | `0.6160 ± 0.0467` | **`-9.80`** | `[-11.52, -8.11]` | `[-13.35, -6.25]` | `0.5912 (-2.48)` | `0.5587 (-5.73)` | `0.3597 (-25.63)` | `0.5097 (-10.63)` | `0.6120 (-0.40)` |
| `c4_equiv_small` (60 ep, extra) | `1,172,403` | `0.8507 ± 0.0306` | **`-16.44`** | `[-18.19, -14.60]` | `[-19.08, -13.81]` | `0.8015 (-4.92)` | `0.7507 (-10.00)` | `0.3830 (-46.77)` | `0.7267 (-12.40)` | `0.8393 (-1.13)` |

### Primary Hypothesis Tests (`m = 3` Holm–Bonferroni, Two-Sided Welch's t-Test vs. Frozen 25-ep MPS Reference)

**Power note:** With 5 vs. 5 seeds and the reference's seed spread (`SD = 7.72 pp` on `[731, 1]`; `6.36 pp` on `benchmark_11cond`), 80% power detects differences of roughly **`~13 pp`**, or **`~16 pp`** at Holm's first step (`α = 0.05/3`).

| Primary Arm | `Δ(Δ̄₉)` (pp) | 95% CI (unadj.) | SE (pp) | Welch `df` | `t` | `p_raw` | `p_holm` | Interpretation (`α = 0.05`) |
|---|---:|---|---:|---:|---:|---:|---:|---|
| `resnet_small_s4` (60 ep, P1) | `-10.39` | `[-19.85, -0.94]` | `3.57` | `4.56` | `-2.911` | `0.03728` | **`0.09297`** | Not sig. after Holm (inconclusive) |
| `c4_equiv_matched` (60 ep, P2) | `-1.23` | `[-10.66, +8.20]` | `3.61` | `4.73` | `-0.341` | `0.7478` | **`0.7478`** | Not sig. (small estimate) |
| `hybrid_matched_256` (60 ep, P3) | `+10.89` | `[+1.47, +20.31]` | `3.68` | `5.08` | `+2.958` | `0.03099` | **`0.09297`** | Not sig. after Holm (inconclusive; undertrained) |

### Descriptive Welch Contrasts (Outside Holm Family)

| Contrast | `Δ` (pp) | 95% CI (unadj.) | SE (pp) | Welch `df` | `t` | `p_raw` |
|---|---:|---|---:|---:|---:|---:|
| `cnn_medium_s4` (25 ep T4) − frozen ref (25 ep MPS) *(hardware, `Δ̄₉`)* | `+0.67` | `[-10.90, +12.24]` | `5.01` | `7.98` | `+0.134` | `0.8964` |
| `cnn_medium_s4` (60 ep T4) − `cnn_medium_s4` (25 ep T4) *(epoch, `Δ̄₉`)* | `-7.13` | `[-17.12, +2.86]` | `3.73` | `4.41` | `-1.912` | `0.1218` |
| `cnn_medium_s4` (60 ep T4) − `cnn_medium_s4` (25 ep T4) *(epoch, nominal)* | `+9.33` | `[-1.48, +20.15]` | `3.99` | `4.27` | `+2.338` | `0.07542` |
| `cnn_medium_s4` (60 ep T4) − frozen ref (25 ep MPS) *(epochs + hardware, `Δ̄₉`)* | `-6.46` | `[-15.93, +3.01]` | `3.55` | `4.45` | `-1.820` | `0.1355` |
| `c4_equiv_small` (60 ep) − frozen ref (25 ep MPS) *(`Δ̄₉`)* | `+4.24` | `[-5.20, +13.69]` | `3.58` | `4.60` | `+1.186` | `0.2933` |
| `resnet_small_s4` (60 ep) − `cnn_medium_s4` (60 ep) *(`Δ̄₉`)* | `-3.93` | `[-6.77, -1.09]` | `1.23` | `7.92` | `-3.199` | `0.01281` |
| `c4_equiv_matched` (60 ep) − `cnn_medium_s4` (60 ep) *(`Δ̄₉`)* | `+5.23` | `[+2.13, +8.33]` | `1.33` | `7.58` | `+3.925` | `0.004879` |
| `hybrid_matched_256` (60 ep) − `cnn_medium_s4` (60 ep) *(`Δ̄₉`)* | `+17.35` | `[+13.73, +20.97]` | `1.52` | `6.83` | `+11.396` | `1.084e-05` |

### Per-Seed `Δ̄₉` (pp) — Fresh `[731, 1]` Holdout

| Arm | Seed 0 | Seed 1 | Seed 2 | Seed 3 | Seed 4 | Mean (`SD`) |
|---|---:|---:|---:|---:|---:|---:|
| `cnn_medium_s4` (25 ep, MPS ref) | `-25.96` | `-8.26` | `-26.41` | `-18.07` | `-24.74` | `-20.69 (7.72)` |
| `cnn_medium_s4` (25 ep, T4 ctrl) | `-28.78` | `-9.74` | `-26.48` | `-21.30` | `-13.78` | `-20.01 (8.13)` |
| `cnn_medium_s4` (60 ep, epoch ctrl) | `-28.00` | `-26.59` | `-24.56` | `-29.56` | `-27.04` | `-27.15 (1.84)` |
| `resnet_small_s4` (60 ep, P1) | `-31.30` | `-29.93` | `-34.52` | `-29.41` | `-30.26` | `-31.08 (2.04)` |
| `c4_equiv_matched` (60 ep, P2) | `-20.22` | `-19.44` | `-21.44` | `-25.22` | `-23.26` | `-21.92 (2.34)` |
| `hybrid_matched_256` (60 ep, P3) | `-12.15` | `-7.70` | `-13.44` | `-6.85` | `-8.85` | `-9.80 (2.86)` |
| `c4_equiv_small` (60 ep, extra) | `-18.96` | `-14.93` | `-16.33` | `-18.11` | `-13.89` | `-16.44 (2.12)` |

### Selected Per-Class Recall (Holdout `[731, 1]`, Pooled Across 5 Seeds; Verifiable in [`confusion_counts.csv`](confusion_counts.csv))

| Arm | Condition | `no_sub` recall | `cdm` recall | `axion` recall | Pred. share (`no_sub` / `cdm` / `axion`) |
|---|---|---:|---:|---:|---|
| `cnn_medium_s4` (25 ep, MPS ref) | `ring_matched` | `0.802` | `0.192` | `0.030` | `79.0% / 19.7% / 1.3%` |
| `cnn_medium_s4` (25 ep, T4 ctrl) | `ring_matched` | `0.766` | `0.300` | `0.060` | `75.3% / 22.7% / 2.0%` |
| `cnn_medium_s4` (60 ep, epoch ctrl) | `ring_matched` | `0.954` | `0.238` | `0.024` | `88.6% / 10.5% / 0.9%` |
| `resnet_small_s4` (60 ep, P1) | `ring_matched` | `0.982` | `0.108` | `0.016` | `94.6% / 4.7% / 0.7%` |
| `c4_equiv_matched` (60 ep, P2) | `ring_matched` | `0.994` | `0.498` | `0.010` | `81.3% / 18.2% / 0.5%` |
| `hybrid_matched_256` (60 ep, P3) | `ring_matched` | `0.634` | `0.498` | `0.544` | `44.5% / 26.5% / 29.1%` |
| `c4_equiv_small` (60 ep, extra) | `ring_matched` | `0.888` | `0.840` | `0.524` | `46.8% / 33.3% / 19.9%` |
| `resnet_small_s4` (60 ep, P1) | `psf_016` | `0.958` | `0.974` | `0.200` | `32.7% / 60.4% / 6.9%` |
| `c4_equiv_small` (60 ep, extra) | `bkg_002` | `0.000` | `0.244` | `0.942` | `0.0% / 13.3% / 86.7%` |
| `c4_equiv_small` (60 ep, extra) | `bkg_003` | `0.000` | `0.270` | `0.842` | `0.0% / 20.9% / 79.1%` |

---

## Descriptive Check — `benchmark_11cond` (`[360, 2]`, Same Checkpoint SHA-256s)

| Arm | Holdout Nom. | Bench Nom. | Holdout `Δ̄₉` (`grp b95`) | Bench `Δ̄₉` (`grp b95`) | Holdout `ring_matched` | Bench `ring_matched` | Holdout `bkg` | Bench `bkg` |
|---|---:|---:|---|---|---:|---:|---:|---:|
| `cnn_medium_s4` (25 ep, MPS ref) | `0.7820` | `0.7700` | `-20.69 [-22.54, -18.77]` | `-19.81 [-21.69, -17.85]` | `0.3413` | `0.3460` | `0.5800` | `0.5880` |
| `cnn_medium_s4` (25 ep, T4 ctrl) | `0.7993` | `0.7773` | `-20.01 [-21.82, -18.20]` | `-18.88 [-20.89, -16.81]` | `0.3753` | `0.3713` | `0.6170` | `0.6203` |
| `cnn_medium_s4` (60 ep, epoch ctrl) | `0.8927` | `0.8380` | `-27.15 [-28.84, -25.53]` | `-23.63 [-25.66, -21.66]` | `0.4053` | `0.3993` | `0.5940` | `0.5993` |
| `resnet_small_s4` (60 ep, P1) | `0.8873` | `0.8693` | `-31.08 [-33.03, -29.14]` | `-30.19 [-32.28, -28.05]` | `0.3687` | `0.3780` | `0.5480` | `0.5393` |
| `c4_equiv_matched` (60 ep, P2) | `0.9200` | `0.8813` | `-21.92 [-23.33, -20.53]` | `-20.61 [-22.27, -18.81]` | `0.5007` | `0.4800` | `0.7303` | `0.7153` |
| `hybrid_matched_256` (60 ep, P3) | `0.6160` | `0.5820` | `-9.80 [-11.52, -8.11]` | `-8.06 [-9.69, -6.45]` | `0.5587` | `0.5280` | `0.3597` | `0.3470` |
| `c4_equiv_small` (60 ep, extra) | `0.8507` | `0.8247` | `-16.44 [-18.19, -14.60]` | `-16.41 [-18.19, -14.53]` | `0.7507` | `0.7120` | `0.3830` | `0.3733` |

---

## Training Convergence Flags, Wall-Clock Times & Re-Scoring Notes

- **Epoch notes (per protocol):**
  - The pilot's literal plateau rule picked `25` epochs for `c4_equiv_matched` because of a transient validation dip at epoch 35 (`va_loss 0.4796 → 0.6061`, `va_acc 0.8542 → 0.8619`), immediately before epochs 40–60 climbed to `0.9142 / 0.9122`; locking all four new arms at `60` epochs kept the budget uniform.
  - The pilot ran one `CosineAnnealingLR(T_max=60)` schedule read at epochs 25, 40, and 60, so its epoch-25 checkpoint still had `~63%` of its initial learning rate.
  - `hybrid_matched_256` was still rising at epoch 60 in the pilot (`0.5689 → 0.6681`), stalled through epoch 15 on all 5 confirmatory seeds, first fell below `ln 3 − 0.05` at epochs `41, 37, 34, 47, and 27`, and ended at `56.4–67.4%` training accuracy.
- **All 5 seeds trained fresh at `e080ca8` (pilot seed 0 not reused).** `at_chance_final` evaluated on nominal `val_e1_3600`.

| Run Tag | `stalled_early` (ep 15) | `at_chance_final` (`val_e1_3600`) | Mean Train / Seed (T4) | Mean Infer / Seed (MPS, 3,300 imgs) | Final `val_e1_3600` Acc (s0..s4) |
|---|---:|---:|---:|---:|---|
| `resnet_small_s4_ep60` | `0/5` | `0/5` | `89.9s` | `1.81s` | `0.8742, 0.8844, 0.8789, 0.8797, 0.8731` |
| `c4_equiv_matched_ep60` | `0/5` | `0/5` | `1160.8s` | `17.26s` | `0.9067, 0.9006, 0.9131, 0.9014, 0.9042` |
| `hybrid_matched_256_ep60` | `5/5` | `0/5` | `340.9s` | `3.85s` | `0.5753, 0.5897, 0.6128, 0.5389, 0.6239` |
| `c4_equiv_small_ep60` | `0/5` | `0/5` | `828.5s` | `11.28s` | `0.8528, 0.8083, 0.8258, 0.8619, 0.8031` |
| `cnn_medium_s4_ep60` | `0/5` | `0/5` | `434.3s` | `4.94s` | `0.8981, 0.8578, 0.8494, 0.8825, 0.8625` |
| `cnn_medium_s4_ep25_t4` | `0/5` | `0/5` | `182.4s` | `5.02s` | `0.8564, 0.6633, 0.8628, 0.8250, 0.6994` |
| `ref_cnn_ep25_mps` | `n/a (no ep logs)` | `n/a` | *(MPS Phase 2)* | `5.19s` | *(see `#717` / `#958`)* |

### Re-Scoring Commands

`scripts/eval_model1_distribution_shift.py --checkpoints-dir` expects `radial_baseline.npz` inside the checkpoints folder and a matching **evaluator** parent `manifest.json` one level up (`"artifact_type": "distribution_shift_evaluation"`, listing training images, training config, seeds, and checkpoint hashes). Do **not** place the holdout image `manifest.json` (`28a5291b…5004`, attached separately on `v2.0.0-phase4-checkpoints`) there—it describes the 3,300 holdout images and fails validation with `Unexpected artifact_type None`. The `v2.0.0-phase4-checkpoints` tarball stores raw `.pt` checkpoints only, `radial_baseline.npz` is in `v1.0.0-checkpoints`, and the per-arm evaluator parent manifests aren't released:

```sh
# Regenerate the frozen [731, 1] holdout in the pinned simulator environment,
# then compare each image's sha256 with the attached manifest.json
# (the generator writes the current git commit into manifest.json, so the
# file's own SHA-256 only matches when run at ecd4c8b)
python scripts/gen_model1_distribution_shift.py ~/model1-holdout-731-1 \
    --groups 100 --include-observational --seed-namespace 731 1
# Score any arm once radial_baseline.npz + evaluator parent manifest.json are co-located
uv run python scripts/eval_model1_distribution_shift.py <out_dir> \
    --train-dir ~/model1-nominal-train-1800 --benchmark-dir ~/model1-holdout-731-1 \
    --checkpoints-dir <wrapper>/checkpoints --architecture <arch_name> --epochs <25|60> \
    --seeds 0,1,2,3,4 --n-boot 2000 --bootstrap-seed 0 --device mps
```

### Checkpoint SHA-256 Hashes (All 35 Checkpoints, Verified Identical Across Holdout & Benchmark Scoring)

| Arm | Seed | File | SHA-256 |
|---|---:|---|---|
| `ref_cnn_ep25_mps` | `0` | `checkpoints/cnn_medium_s4_seed0.pt` | `9cb35eaf127f2665bd2f0ccff67be04c9d5af7d300f9ea6c08b068b9a94e9859` |
| `ref_cnn_ep25_mps` | `1` | `checkpoints/cnn_medium_s4_seed1.pt` | `3a593700dabb45f6675037ce45ff6fff787984bcc12231562c8286380afb04e8` |
| `ref_cnn_ep25_mps` | `2` | `checkpoints/cnn_medium_s4_seed2.pt` | `65f260f94a5afa2c0c538df0ecdae1126df193eb82fe33430c1bbad0578871d6` |
| `ref_cnn_ep25_mps` | `3` | `checkpoints/cnn_medium_s4_seed3.pt` | `1d261182b98d7c53df612e3934deacbfaf02f4c2cf1a3da0dfec406d911a7672` |
| `ref_cnn_ep25_mps` | `4` | `checkpoints/cnn_medium_s4_seed4.pt` | `d44311f10af530cad4bf0975f243d2c070622ca22cbc0a6907a446cdac92565e` |
| `cnn_medium_s4_ep25_t4` | `0` | `checkpoints/cnn_medium_s4_seed0.pt` | `2f95a051497ef59b84f7f7d3b66fff5451bb280fa7313e3222ccf4fe0c2a6dec` |
| `cnn_medium_s4_ep25_t4` | `1` | `checkpoints/cnn_medium_s4_seed1.pt` | `bff1c9bb9750e2050005ac50a55ec3b7b884cbdf042e1a8fef3a128764e1f002` |
| `cnn_medium_s4_ep25_t4` | `2` | `checkpoints/cnn_medium_s4_seed2.pt` | `8314a855fb39131d602d700dd7966de645857c2b04b26c96762f366119bd719a` |
| `cnn_medium_s4_ep25_t4` | `3` | `checkpoints/cnn_medium_s4_seed3.pt` | `b68389d4be160408988f25b91a43b21ad1c5474ddfc86389368545041fc0f79d` |
| `cnn_medium_s4_ep25_t4` | `4` | `checkpoints/cnn_medium_s4_seed4.pt` | `3931d3aee419aa10223c390974c92951a8d8891577fd3edef11d0211211b9a0c` |
| `cnn_medium_s4_ep60` | `0` | `checkpoints/cnn_medium_s4_seed0.pt` | `7b86755ed2b71cc72e27931c43d43b64da9a2bc5643df1565041a742e1338ec8` |
| `cnn_medium_s4_ep60` | `1` | `checkpoints/cnn_medium_s4_seed1.pt` | `98009d464765c15eefca430858a70c5c7ae8b4ff8a6c59196dfa97882c958a38` |
| `cnn_medium_s4_ep60` | `2` | `checkpoints/cnn_medium_s4_seed2.pt` | `f9308e3147c3e0774d8fd7c1676866ce9cde40206e2fc5340ec8c7b752fafa40` |
| `cnn_medium_s4_ep60` | `3` | `checkpoints/cnn_medium_s4_seed3.pt` | `0a78c60e4aecc9f17044bd319c17f56c82a297cd6837a2a2734c46534ec30065` |
| `cnn_medium_s4_ep60` | `4` | `checkpoints/cnn_medium_s4_seed4.pt` | `66083383d62ef45085de3efe0308e1ca6c59e36e2591a8e598af4c52bf3638b6` |
| `resnet_small_s4_ep60` | `0` | `checkpoints/resnet_small_s4_seed0.pt` | `8afa616e28505846adb67ff1af47160692c527b2ab50258b631ca1362c03a6b2` |
| `resnet_small_s4_ep60` | `1` | `checkpoints/resnet_small_s4_seed1.pt` | `37ef945aba797919baf8bcd9735944115e7e11caa171c47a441ed90d3f3c4d50` |
| `resnet_small_s4_ep60` | `2` | `checkpoints/resnet_small_s4_seed2.pt` | `1a630f845aeb42e056d06405f164667f6b38a401f90552a8909188967d7b179b` |
| `resnet_small_s4_ep60` | `3` | `checkpoints/resnet_small_s4_seed3.pt` | `e7d5c29478e75c2afbc322f40b6998284ea4f5be9f0f3f724563a1c92af6ae5e` |
| `resnet_small_s4_ep60` | `4` | `checkpoints/resnet_small_s4_seed4.pt` | `2afd3c1a7478391c3cabdc059af0a82ffd064e2427d7c692d968b4b7053e2225` |
| `c4_equiv_matched_ep60` | `0` | `checkpoints/c4_equiv_matched_seed0.pt` | `d1c380c125c4c3e033bd82562209f822ba4c0af4b528fc52497f0b1cb3fe4367` |
| `c4_equiv_matched_ep60` | `1` | `checkpoints/c4_equiv_matched_seed1.pt` | `8569347614c5a5d88dfa2f70a706c5f8ebe7bbc07b6ff0877ae4a396e459f0fb` |
| `c4_equiv_matched_ep60` | `2` | `checkpoints/c4_equiv_matched_seed2.pt` | `afa86ed11f329476e3460f722e186b78e31b71baac24e2a8f83c9fc4050ee9cd` |
| `c4_equiv_matched_ep60` | `3` | `checkpoints/c4_equiv_matched_seed3.pt` | `55a81bcad7b090916bacc66e7ec03b9c40eb61659bf5597446ffc443a8482db4` |
| `c4_equiv_matched_ep60` | `4` | `checkpoints/c4_equiv_matched_seed4.pt` | `f5f76537097a8fc032cbbb16d24399316c6f654b741d7407bb8f7275a6b7c3d1` |
| `hybrid_matched_256_ep60` | `0` | `checkpoints/hybrid_matched_256_seed0.pt` | `98cbabc8996d70b7ba5ccf5496afe146052e462d9bb8e1315b82f264b4dc35d0` |
| `hybrid_matched_256_ep60` | `1` | `checkpoints/hybrid_matched_256_seed1.pt` | `862de51cae8a41607ce5f28a1ecc7c05b6f12abfb955838f09f6f95b37394af3` |
| `hybrid_matched_256_ep60` | `2` | `checkpoints/hybrid_matched_256_seed2.pt` | `2bb2296e7098ccf8421af279f800dfc49d08690e4d4ed07e9acd31080e7b8171` |
| `hybrid_matched_256_ep60` | `3` | `checkpoints/hybrid_matched_256_seed3.pt` | `4f735da6d58a5b78fe9e5ae31410470415ad73889e2ae9d30c83e313072bba8d` |
| `hybrid_matched_256_ep60` | `4` | `checkpoints/hybrid_matched_256_seed4.pt` | `f23430acc76db79add3288dc5717895e8c78b1f400c8b3091e40e647c859dc02` |
| `c4_equiv_small_ep60` | `0` | `checkpoints/c4_equiv_small_seed0.pt` | `12d25c35583804c1bfce9acbe4d3803e0376af53a4e4457e8132b8685a28e180` |
| `c4_equiv_small_ep60` | `1` | `checkpoints/c4_equiv_small_seed1.pt` | `07a45afa351d18caad353a479ab555326a04f635bead52e92702cac6591a65e9` |
| `c4_equiv_small_ep60` | `2` | `checkpoints/c4_equiv_small_seed2.pt` | `dd47ef690d9462fb44e5915fbb9f98597c0f4af04a9bb90ceb708fd449888d93` |
| `c4_equiv_small_ep60` | `3` | `checkpoints/c4_equiv_small_seed3.pt` | `5dd2d6db1aebe2a203efd63255a46b5dc40702ea72074792714e120404d62c7d` |
| `c4_equiv_small_ep60` | `4` | `checkpoints/c4_equiv_small_seed4.pt` | `74a80af4550fedc9428c7502fce60b464d858296c0fd34fef5eb4ea5856e66eb` |

---

## Limitations

- **Pending saliency:** Integrated Gradients on the 63 benchmark images from the frozen protocol will follow in a separate small PR closing `#731`.
- **5-seed statistical power:** Primary Holm contrasts vs. the noisy 25-ep reference have ~80% power only for `~13–16 pp` differences; `resnet_small_s4` and `hybrid_matched_256` remain inconclusive after Holm correction.
- **Hardware & software version confounder:** T4 runs used PyTorch `2.11.0+cu130` while MPS reference and scoring used PyTorch `2.13.0` (`uv.lock`), so the hardware control compares platform and PyTorch version together.
- **No compute-parity claim:** Wall-clock training times vary `~13×` across architectures (`89.9s` vs. `1160.8s` per seed on Tesla T4), and inference times vary `~9.5×` on MPS (`1.81s` vs. `17.26s`).
- **`hybrid_matched_256` unfinished training:** Loss first dropped below `ln 3 − 0.05` at epochs `27–47`, ending at `56.4–67.4%` training accuracy.
- **Descriptive controls & crossover:** The 60-ep CNN, 25-ep T4 CNN, and `c4_equiv_small` arms sit outside the confirmatory Holm family; mechanistic causes of `c4_equiv_small`'s ring-vs-background crossover remain to be tested.
