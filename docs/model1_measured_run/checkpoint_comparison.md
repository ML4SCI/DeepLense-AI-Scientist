# Model I: the #360 checkpoints next to the measured run

Part of [#717](https://github.com/ML4SCI/DeepLense-AI-Scientist/issues/717).
The [measured run](README.md) reports five `cnn_medium_s4` checkpoints trained for
[#426](https://github.com/ML4SCI/DeepLense-AI-Scientist/issues/426). Its caveats note
that the five checkpoints trained for
[#360](https://github.com/ML4SCI/DeepLense-AI-Scientist/issues/360) have different
weights, and that a side-by-side comparison was pending. This page is that comparison:
the #360 checkpoints scored on the same 3,600 validation images and explained on the
same 63 saliency images, with the same scripts, settings, machine and devices as the
measured run. The two sets were trained on different machines (see [Setup](#setup)).

Nothing published changes. The measured-run numbers below are copied from its
[`README.md`](README.md) and [`summary.json`](summary.json), which stay exactly as they
are. The #360 set's reports are in [`checkpoint_comparison/`](checkpoint_comparison/).
The two sets are shown side by side and never pooled.

In short:

- **Accuracy** is 0.649–0.823 for the measured run (mean 0.731, 95% interval
  [0.643, 0.820]) and 0.651–0.856 for the #360 set (mean 0.777, [0.680, 0.874]). The
  intervals overlap, so five seeds per set can't tell the two means apart: the #360
  mean is higher by 0.046, with a 95% Welch interval of [−0.063, +0.155].
- **Some seed patterns repeat.** Seed 1 is the weakest in both sets (0.6486 and
  0.6506), and the class each seed misses most is the same in seeds 0–3. Others don't:
  in seeds 0, 2 and 4 the two sets' bootstrap accuracy intervals don't overlap, and
  seeds 0 and 4 have temperatures on opposite sides of 1. With five seeds, two
  unrelated sets would share the same weakest seed one time in five, so this is a lead
  for [#783](https://github.com/ML4SCI/DeepLense-AI-Scientist/issues/783), not a
  result.
- **Split-half temperature scaling lowers the pooled ECE in every seed of both sets**:
  mean 0.0715 → 0.0395 for the measured run and 0.0752 → 0.0253 for the #360 set. The
  fitted temperature is on the same side of 1 in seeds 1, 2 and 3 only.
- **Saliency:** at 0.25″, averaged over the 21 images of each class, no_sub and axion
  put more attribution on the ring than the randomised-weights model in every seed of
  both sets; lens group by lens group they don't always (see [Caveats](#caveats)). cdm
  is weaker in both sets, and in #360 seeds 0, 1 and 3 it is not above its randomised
  value at 0.5″.

## Setup

| | Measured run | #360 set |
|---|---|---|
| Checkpoints | trained in the run for #426, seeds 0–4 | the #360 archive `shift360_model1_checkpoints_v1.tar.gz` (SHA-256 `cc42ac2b613125c6dc1f5f7c57b737bd1e5d1c3f21faae17dbc90565ed74c6a4`), seeds 0–4, the same checkpoints as [`model1_reference_run`](../model1_reference_run/README.md) |
| Training | the #360 config, training-set digest `88738158b813e36cb2699b7d1c0e1520a69aa75a4bde90146ec7319e96c80c35`, on the machine below (MPS) | the same config and digest, checked against the archive's `manifest.json` (SHA-256 `fa256e1f0d542a9b902c74c363ca28a44c7d371cf14172dd8f96318be96443cf`), but on another machine: Python 3.13.13, torch 2.13.0, macOS 27.2.1 (arm64), as recorded in the archive's `checkpoint_metadata.json` and the measured run's caveats |
| Scoring | `run_model1_calibration_seeds.py`, commit `9d5305f`, MPS | the same script at commit `63984acd673c8eb5beaa4cdfd40e28446044748f` with `--checkpoints-dir` ([#785](https://github.com/ML4SCI/DeepLense-AI-Scientist/pull/785)), MPS |
| Saliency | `run_saliency.py`, defaults, CPU | `run_saliency.py` at `63984ac`, defaults, CPU |
| BatchNorm | running statistics as trained (`model.eval()`) | the same |
| Machine for scoring and saliency | Apple M1 (8 GB), macOS 27.0.1; Python 3.12.15, torch 2.13.0, numpy 2.4.6 | the same machine and versions |
| Date | 2026-12-19 | 2026-12-24 |
| Time | about 570 s of training per seed; about 1,330 s of saliency per seed | 12.0–12.8 s of inference per seed (202 s for the whole scoring run); 1,314–1,336 s of saliency per seed |
| LLM calls | none | none |

The saliency settings are `run_saliency.py`'s defaults in both runs: groups 000, 050
and 099, 256 Integrated Gradients steps, a blank baseline, the true-class target,
annulus half-widths 0.25″ and 0.5″, and the randomised-weights check. The randomised
model's seed comes from each checkpoint's SHA-256, so it differs from the measured
run's by design.

Commands for the #360 set, run from the repository root (`<...>` are directories
outside it):

```sh
uv run --locked python scripts/run_model1_calibration_seeds.py --raw-root <raw> \
    --train-dir <train-1800> --checkpoints-dir <shift360_model1_checkpoints>/checkpoints \
    --out-dir <thatkj-run> --seeds 0,1,2,3,4 --device mps
uv run --locked python scripts/run_saliency.py --checkpoint <thatkj-run>/seed<N>/model.pt \
    --manifest <model1-benchmark>/manifest.json --output <thatkj-saliency>/seed<N> --device cpu
```

`<thatkj-run>/seed<N>/model.pt` is the scoring script's copy of the archive checkpoint;
the script checks that its hash is unchanged.

## Inputs

The images were regenerated, not copied, and checked against the published hashes
before use:

| Input | Check | Result |
|---|---|---|
| Raw images, 10,800 | raw-data list hash from the [measured run](README.md#files-outside-the-repository-sha-256) | `b731fe6ea5ec9f00720f71c9024225aa8c2a91a659998e2522692c273a6c157e`, equal |
| Training set, 1,800 | canonical digest | `88738158b813e36cb2699b7d1c0e1520a69aa75a4bde90146ec7319e96c80c35`, equal |
| Validation set, 3,600 | canonical digest of the images outside the 2,400-per-class train slice, against the same digest of the measured run's validation files | `7c08f94e2a4b9205cead7957dcdb9c2ef10f2d4ed21a892663acf439267cff50`, equal |
| Benchmark, groups 000–099 | benchmark list hash (2,100 images and `manifest.json`) | `d12c9b6089f5c16b96e6ccc1ec7e8aaa460ba4346c83d3c86f15d0624a0001b8`, equal with the published `manifest.json` in the folder; with the regenerated one it is `86bafcd7bd34f395830e5b41fd7548314bd59937f0f3460f59665265314741ef` (see below) |

The images were made with the measured run's commands (`gen_model1_dataset.py` and
`gen_model1_distribution_shift.py --groups 100`, at commit `9d5305f`), with the
simulator versions pinned in `sandbox/Dockerfile` (Python 3.10, numpy 1.26.4, scipy
1.13.1, astropy 5.3.4, pyerfa 2.0.1.5, colossus 1.4.2, lenstronomy 1.9.2, pyHalo
`64582db`, DeepLenseSim `a0c0191`) installed outside Docker on x86-64. All 12,900
images are byte-identical to the measured run's. The regenerated benchmark
`manifest.json` differs from the published one only in the last digit of 15
floating-point metadata values (for example `exposure` 1181.307157479427 against
1181.3071574794271); its SHA-256 is
`76448f831b847a45aa92025f58de69c7cb4a831dd12417a82ff00cbf8704fcd5`. The published
manifest (SHA-256 `d4fc6b19b17fc5a10a2ab50a68749c7d5391a3ffdb755c67b1da08aad7911cfd`)
was used instead, so the image hashes and ring radii are exactly the measured run's.
It describes the same 2,100 images, and every `saliency.json` records its hash.

## Calibration per seed (3,600 validation images)

ECE is the 10-bin ECE before temperature scaling. The temperature is the mean of the
two split-half fits. The 95% bootstrap intervals for the #360 set are in each
`checkpoint_comparison/seed<N>/val_calibration.json`.

| Seed | Accuracy, measured / #360 | ECE, measured / #360 | Brier, measured / #360 | NLL, measured / #360 | Mean confidence, measured / #360 | Temperature, measured / #360 |
|---|---|---|---|---|---|---|
| 0 | 0.8231 / 0.8564 | 0.0335 / 0.0198 | 0.2441 / 0.2013 | 0.4094 / 0.3385 | 0.8562 / 0.8421 | 1.127 / 0.849 |
| 1 | 0.6486 / 0.6506 | 0.1097 / 0.1000 | 0.4499 / 0.4580 | 0.6900 / 0.6944 | 0.7584 / 0.7506 | 1.466 / 1.446 |
| 2 | 0.6917 / 0.7908 | 0.0915 / 0.1192 | 0.3936 / 0.3232 | 0.6710 / 0.5566 | 0.6385 / 0.6752 | 0.648 / 0.582 |
| 3 | 0.7858 / 0.7692 | 0.0651 / 0.0895 | 0.2925 / 0.3248 | 0.4850 / 0.5465 | 0.8509 / 0.8568 | 1.278 / 1.456 |
| 4 | 0.7081 / 0.8203 | 0.0575 / 0.0473 | 0.3997 / 0.2681 | 0.6180 / 0.4406 | 0.7610 / 0.7781 | 1.278 / 0.830 |

- In the #360 set, seeds 0, 2 and 4 are under-confident (temperature below 1; for
  example seed 2 has mean confidence 0.675 against accuracy 0.791). In the measured run,
  only seed 2 is.
- Seeds 0 and 4 have temperatures on opposite sides of 1 in the two sets, so a seed's
  temperature does not carry over from one set to the other.

## Across seeds (n = 5 per set, Student-t 95% interval)

| Metric | Measured: mean (std) [95% interval] | #360: mean (std) [95% interval] |
|---|---|---|
| Accuracy | 0.7314 (0.0713) [0.6429, 0.8200] | 0.7774 (0.0781) [0.6804, 0.8745] |
| ECE | 0.0715 (0.0298) [0.0345, 0.1085] | 0.0752 (0.0406) [0.0247, 0.1256] |
| Brier | 0.3560 (0.0847) [0.2508, 0.4611] | 0.3151 (0.0945) [0.1977, 0.4325] |
| NLL | 0.5747 (0.1223) [0.4228, 0.7266] | 0.5153 (0.1338) [0.3492, 0.6815] |
| Temperature (split-half) | 1.159 (0.310) [0.774, 1.544] | 1.033 (0.396) [0.540, 1.525] |

As on the measured-run page, the interval describes seed-to-seed variation only, not
the sampling error of the fixed validation set. With five seeds per set, every interval
overlaps the other set's.

## Temperature scaling, fitted on one half and scored on the other

The same split-half procedure as the [measured run](README.md#temperature-scaling-fitted-on-one-half-and-scored-on-the-other).
"Pooled" scores every image once with the temperature from the other half; "averaged"
is the mean of the two 1,800-image values. The pooled value is the one to quote.

| Seed | ECE before, measured / #360 | ECE after, pooled, measured / #360 | ECE after, averaged, measured / #360 | NLL before → after, #360 | Brier before → after, #360 |
|---|---|---|---|---|---|
| 0 | 0.0335 / 0.0198 | 0.0237 / 0.0146 | 0.0269 / 0.0277 | 0.3385 → 0.3352 | 0.2013 → 0.2019 |
| 1 | 0.1097 / 0.1000 | 0.0501 / 0.0339 | 0.0570 / 0.0399 | 0.6944 → 0.6685 | 0.4580 → 0.4373 |
| 2 | 0.0915 / 0.1192 | 0.0603 / 0.0117 | 0.0622 / 0.0158 | 0.5566 → 0.5048 | 0.3232 → 0.2982 |
| 3 | 0.0651 / 0.0895 | 0.0368 / 0.0343 | 0.0368 / 0.0359 | 0.5465 → 0.5120 | 0.3248 → 0.3068 |
| 4 | 0.0575 / 0.0473 | 0.0266 / 0.0321 | 0.0365 / 0.0361 | 0.4406 → 0.4349 | 0.2681 → 0.2644 |
| Mean | 0.0715 / 0.0752 | 0.0395 [0.0202, 0.0588] / 0.0253 [0.0114, 0.0392] | 0.0439 [0.0252, 0.0625] / 0.0311 [0.0191, 0.0431] | 0.5153 → 0.4911 | 0.3151 → 0.3017 |

The averaged ECE before scaling is 0.0727 for the measured run and 0.0761 for the
#360 set (means of the two halves). In #360 seed 0, scaling lowers the pooled ECE
(0.0198 → 0.0146) but raises the averaged one (0.0228 → 0.0277); in every other seed
of both sets, both fall.

The measured run's NLL and Brier before and after scaling are in its
[README](README.md#temperature-scaling-fitted-on-one-half-and-scored-on-the-other)
(means 0.5747 → 0.5563 and 0.3560 → 0.3461). In the #360 set, NLL falls in every seed;
Brier falls in every seed except seed 0, where it rises from 0.2013 to 0.2019.

## Recall per class

The share of a class's 1,200 validation images predicted as that class, computed from
each seed's `val_probabilities.json` (outside the repository; hashes at the end), as on
the measured-run page.

| Seed | no_sub, measured / #360 | cdm, measured / #360 | axion, measured / #360 |
|---|---|---|---|
| 0 | 0.998 / 0.996 | 0.577 / 0.693 | 0.895 / 0.881 |
| 1 | 0.315 / 0.348 | 0.892 / 0.908 | 0.738 / 0.695 |
| 2 | 0.985 / 0.915 | 0.195 / 0.640 | 0.895 / 0.818 |
| 3 | 0.999 / 0.999 | 0.455 / 0.408 | 0.903 / 0.900 |
| 4 | 0.514 / 0.849 | 0.942 / 0.924 | 0.668 / 0.688 |

The weakest class is the same in seeds 0–3 (cdm, no_sub, cdm, cdm). In seed 4 it is
no_sub for the measured run and axion for the #360 set. The largest differences between
the sets are cdm in seed 2 (0.195 against 0.640) and no_sub in seed 4 (0.514 against
0.849). Why the two sets' weights differ is outside this page;
[#783](https://github.com/ML4SCI/DeepLense-AI-Scientist/issues/783) looks at BatchNorm
running statistics.

## Saliency

`ig_over_input` is the share of IG attribution inside the annulus divided by the share
of input light inside it. Each cell is the mean over the 21 images of a class, for the
trained model / the randomised-weights model. The comparison is against the randomised
model, not against 1.

Half-width 0.25″:

| Seed | no_sub, measured | no_sub, #360 | cdm, measured | cdm, #360 | axion, measured | axion, #360 |
|---|---|---|---|---|---|---|
| 0 | 1.56 / 1.00 | 1.53 / 1.07 | 1.29 / 1.02 | 1.10 / 1.08 | 1.55 / 0.99 | 1.52 / 1.08 |
| 1 | 1.48 / 1.20 | 1.23 / 1.09 | 1.27 / 1.18 | 0.99 / 1.08 | 1.61 / 1.17 | 1.35 / 1.08 |
| 2 | 1.47 / 1.21 | 1.52 / 1.02 | 1.45 / 1.20 | 1.18 / 1.02 | 1.46 / 1.19 | 1.54 / 1.02 |
| 3 | 1.40 / 0.99 | 1.34 / 1.03 | 1.19 / 0.99 | 1.17 / 1.06 | 1.43 / 1.00 | 1.42 / 1.08 |
| 4 | 1.47 / 1.02 | 1.49 / 0.99 | 1.24 / 1.01 | 1.18 / 0.96 | 1.48 / 1.00 | 1.55 / 0.98 |

Half-width 0.5″:

| Seed | no_sub, measured | no_sub, #360 | cdm, measured | cdm, #360 | axion, measured | axion, #360 |
|---|---|---|---|---|---|---|
| 0 | 1.43 / 1.05 | 1.40 / 1.12 | 1.24 / 1.13 | 1.10 / 1.13 | 1.43 / 1.09 | 1.40 / 1.08 |
| 1 | 1.35 / 1.26 | 1.18 / 1.12 | 1.21 / 1.27 | 0.95 / 1.10 | 1.44 / 1.20 | 1.26 / 1.10 |
| 2 | 1.43 / 1.21 | 1.42 / 1.11 | 1.44 / 1.20 | 1.21 / 1.06 | 1.43 / 1.27 | 1.43 / 1.06 |
| 3 | 1.32 / 1.03 | 1.25 / 1.27 | 1.14 / 1.08 | 1.11 / 1.17 | 1.36 / 1.03 | 1.32 / 1.18 |
| 4 | 1.39 / 1.07 | 1.41 / 1.01 | 1.22 / 1.05 | 1.17 / 1.00 | 1.41 / 1.04 | 1.45 / 1.00 |

- At 0.25″, no_sub and axion are above their randomised values in every seed of both
  sets. The smallest #360 margin is seed 1 no_sub (1.23 against 1.09).
- cdm has the weakest preference in every #360 seed. At 0.25″ it is barely above its
  randomised value in seed 0 (1.10 against 1.08) and below it in seed 1 (0.99 against
  1.08). At 0.5″ it is not above its randomised value in seeds 0, 1 and 3, so there is
  no ring-preference claim for cdm in those seeds. In the measured run, cdm at 0.5″ is
  below its randomised value only in seed 1.
- In #360 seed 3 at 0.5″, no_sub is also not above its randomised value (1.25 against
  1.27).
- The measured run's seed 2 is flat across the three classes (1.43–1.47 at both
  widths); #360 seed 2 is not (cdm 1.18 against 1.52 and 1.54 at 0.25″).

As on the measured-run page, this describes where IG puts attribution. It does not
show that the model "uses" the ring.

Sanity and completeness per seed, #360 set (the measured run's are in its
[README](README.md#saliency)):

| Seed | Correct predictions (of 63) | Spearman trained vs random, signal pixels / all pixels | Median \|gap\| | Max \|gap\| | Images with gap ratio > 0.1 (max ratio) |
|---|---|---|---|---|---|
| 0 | 37 | 0.54 / 0.91 | 0.028 | 0.146 | 0 (0.025) |
| 1 | 36 | 0.57 / 0.92 | 0.016 | 0.095 | 1 (0.241) |
| 2 | 35 | 0.54 / 0.91 | 0.025 | 0.224 | 0 (0.020) |
| 3 | 35 | 0.58 / 0.92 | 0.089 | 0.282 | 9 (2.645) |
| 4 | 40 | 0.53 / 0.91 | 0.028 | 0.244 | 0 (0.072) |

The completeness gap and its ratio are defined as on the measured-run page. The largest
ratio, 2.645 in seed 3 (`050_no_sub_mass_0975`), is where `score − baseline_score` is
small (6.964 against 6.857), so report the absolute gap with the ratio. Median ratios
are 0.002–0.021.

## Caveats

- Five seeds per set. The two sets differ in individual seeds (seed 2: accuracy
  0.692 against 0.791; seed 4: 0.708 against 0.820), so quote the five values, not
  only the mean.
- The measured run's checkpoints were scored in the run that trained them; the #360
  checkpoints were loaded from files. #785's test scores one checkpoint both ways and
  gets identical outputs apart from the seed metadata.
- Saliency explains the true-class logit, and the #360 models predict the true class
  on only 35–40 of the 63 images per seed, so some maps explain a wrong prediction.
- The blank baseline image is itself put in a class: no_sub in all five measured seeds
  and in four of the five #360 seeds, and cdm in #360 seed 1. IG adds up to the
  difference from the blank image's score, so 83 of the 105 measured and 79 of the 105
  #360 no_sub maps add up to a drop in the no_sub logit. In #360 seed 1, none of the 21
  no_sub maps adds up to a drop, but all 21 cdm maps add up to a drop in the cdm logit.
  `ig_over_input` uses absolute values, so it doesn't show the direction
  ([#1090](https://github.com/ML4SCI/DeepLense-AI-Scientist/issues/1090)).
- The 21 images per class are 7 conditions of 3 lens groups, so they are not 21
  independent images. Group by group, the 0.25″ preference does not hold everywhere:
  in group 099, no_sub is below its randomised value in #360 seeds 1 and 3 and in
  measured seed 1, and axion in #360 seed 1 and measured seeds 1 and 2. cdm in group
  099 is below its randomised value in every #360 seed and in measured seeds 0, 1, 3
  and 4, and cdm in group 000 in #360 seeds 0 and 1 (1.013 against 1.058, and 0.941
  against 1.031).
- For no_sub, `ring_matched` is byte-identical to `nominal` by design, so those rows
  repeat each other, as on the measured-run page.
- The measured run (2026-12-19, commit `9d5305f`) predates
  [#773](https://github.com/ML4SCI/DeepLense-AI-Scientist/pull/773), which seeds only
  the CPU generator for the randomised model. That model is built on the CPU, so the
  change leaves its weights unchanged: with #360 seed 0's sanity seed, all 74
  state-dict tensors are identical under the old and the new seeding.

## Checks

- Every reused checkpoint's SHA-256 in `summary.json` equals the archive's
  `SHA256SUMS`, and every `saliency.json` records the same hash and the benchmark
  manifest hash `d4fc6b19…1cfd`.
- `run_calibration.py --fit-temperature` at `63984ac`, rerun on another machine
  (x86-64) from each saved `val_probabilities.json`, reproduces the committed
  `val_calibration.json` of both sets. Apart from the source path, the only differences
  among the 4,016 values per report are 7 values across the five #360 reports (all
  post-scaling bootstrap interval endpoints, at most 2.7e-9) and 13 across the five
  measured-run reports (at most 4.3e-11).
- The measured run's seed-0 saliency, rerun with `run_saliency.py` at `63984ac` on
  another machine (x86-64 CPU), gives the same predictions and sanity seed, and the
  per-class `ig_over_input` and `random_ig_over_input` differ from the published
  `seed0/saliency.json` by at most 6e-6. Every rounded value in its saliency and sanity
  rows is unchanged except the maximum gap ratio (0.735 → 0.741, on an image where
  `score − baseline_score` is near zero). The largest per-image differences are 6.5e-4
  in the completeness gap and 2.8e-3 in the Grad-CAM Spearman cross-check.
- The #360 tables on this page are computed from the committed files in the same way as
  the measured-run tables. The same code applied to the measured run's files
  reproduces its calibration, recall, saliency and sanity tables.

## Files in `checkpoint_comparison/`

| File | Contents |
|---|---|
| `summary.json` | per-seed rows and, for each metric, the mean, all five values and the Student-t 95% interval; `seed_metadata` records each checkpoint's `reused_checkpoint` (file, SHA-256, parent-manifest SHA-256) |
| `seed<N>/val_calibration.json` | the `run_calibration.py` report |
| `seed<N>/split_half_temperature.json` | the split-half temperature fits, per fold and pooled |
| `seed<N>/saliency.json` | the `run_saliency.py` output for the 63 images |
| `scoring_log.txt` | the scoring run's console output, unchanged |

One edit was made to the files as the scripts wrote them: in each `saliency.json`,
the absolute local paths in `checkpoint` and `image_set.manifest` were made relative
(`thatkj-run/` is the scoring output folder and `model1-benchmark/` the benchmark
folder, both outside the repository). The other files are unchanged.

## Files outside the repository (SHA-256)

The #360 checkpoints are the archive's; `model.pt` in each seed folder is a
byte-identical copy.

The measured run's five checkpoints (as `cnn_medium_s4_seed<N>.pt`) and five
`maps.npz` files (as `measured_run_seed<N>_maps.npz`), and the ten
`val_probabilities.json` files, five per set, are in the release
[`model1-measured-run-checkpoints-v1`](https://github.com/WadekarPrashant/DeepLense-AI-Scientist/releases/tag/model1-measured-run-checkpoints-v1).
Its `SHA256SUMS` lists the same hashes as the table below and the measured run's
[file table](README.md#files-outside-the-repository-sha-256); renaming a file does not
change its hash.

| Seed | Checkpoint | `val_probabilities.json` | `maps.npz` | `saliency.json` before the path edit |
|---|---|---|---|---|
| 0 | `9cb35eaf127f2665bd2f0ccff67be04c9d5af7d300f9ea6c08b068b9a94e9859` | `c1f42d0521d3652f6c225c6fab86f3aad76dcf2f47488894b7560ca1cac3bba7` | `7e0f5afab712d342d2e47a0852c5df2f7625b2d335d732eb5493d87aa1a126d8` | `7470331cce7f5b749c01b2bedd13bbd2170810da313d707a5c08b6948a9af4a1` |
| 1 | `3a593700dabb45f6675037ce45ff6fff787984bcc12231562c8286380afb04e8` | `05414957bf66ca9fd0c2d2b105c62bae8c3a60b46653874f2e161ebffbd4dde0` | `3b526e3e4e0c71ba6bf021754b8d7e8a7aba3a2d261988dff0564cc636f43cc1` | `4792c25ecbc39033b9d70a124dbad69d04615c02465db363709c61edfdbb169b` |
| 2 | `65f260f94a5afa2c0c538df0ecdae1126df193eb82fe33430c1bbad0578871d6` | `c0d5e38ae86f1a82e7b21f785cfd7c735b13ac619260a4dfb9d8132bae43443e` | `bc760fec6dc473031cc8c24b7fe5066ad9c055a09906e335b796a77a18b9f2d7` | `7b7f48d79f52f1f6e1cb9030f710ca83540633e994f55e59b76da402fc0687ff` |
| 3 | `1d261182b98d7c53df612e3934deacbfaf02f4c2cf1a3da0dfec406d911a7672` | `d6749eb869afac5262bb97f02552d2259bf9ea84a430e13f47746eeb43516d7d` | `93c4623e21c569ad34f215ac1af76009f5ce4c3e25563eca9189e94ad86c4f27` | `687552e1ce2854a25ab3f2df9ef938fc71060d9558cae76d8c73927864b4aa25` |
| 4 | `d44311f10af530cad4bf0975f243d2c070622ca22cbc0a6907a446cdac92565e` | `5640c144e6b2f255af457c110cab926d08b36cb9b0d328e715c208844d56ab44` | `6c146327682923573a2d0ca223530585d1af9e1d9475a149eebf7c3315c82450` | `d5ef5cc354a226f12e872941b8b6e15378330a2cee4b3ae1ff75f2bf902b5659` |
