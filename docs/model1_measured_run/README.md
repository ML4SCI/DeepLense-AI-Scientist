# Model I measured run: calibration and saliency over five seeds

Milestone 5 of [#426](https://github.com/ML4SCI/DeepLense-AI-Scientist/issues/426).
This folder records one run of `cnn_medium_s4`, seeds 0–4, on the 1,800-image
training set from [#360](https://github.com/ML4SCI/DeepLense-AI-Scientist/issues/360):
calibration with held-out temperature scaling, a Student-t interval across seeds,
and Integrated Gradients saliency on benchmark groups 000, 050 and 099.

The run was made on 2026-12-19 with `scripts/run_model1_calibration_seeds.py`
([#668](https://github.com/ML4SCI/DeepLense-AI-Scientist/pull/668), branch commit
`9d5305f`) and `scripts/run_saliency.py`. Checkpoints, saliency maps and the
per-sample probabilities stay outside the repository; their SHA-256 hashes are
listed at the end. No existing file in `docs/` is changed.

## Setup

| | |
|---|---|
| Model | `cnn_medium_s4`, 2,538,787 parameters |
| Training config | the #360 training config from `eval_model1_distribution_shift.default_training_config()`: AdamW, lr 3e-4, weight decay 1e-4, batch 32, 25 epochs, cosine schedule, augmentation on, no early stopping |
| Seeds | 0, 1, 2, 3, 4 |
| Training set | 1,800 images (600 per class), staged with the recipe in [`docs/model1_distribution_shift.md`](../model1_distribution_shift.md); canonical digest `88738158b813e36cb2699b7d1c0e1520a69aa75a4bde90146ec7319e96c80c35`, equal to the documented one |
| Validation set | the 1,200 images per class outside the 2,400-per-class train slice (3,600 images, the same for every seed) |
| Raw data | 3,600 images per class from `scripts/gen_model1_dataset.py` (seeds 20261213, 20261214, 20261215) in the `sandbox/Dockerfile` simulator image, built for arm64 |
| Saliency images | `gen_model1_distribution_shift.py --groups 100`, groups 000, 050, 099: 3 groups × 3 classes × 7 conditions = 63 images; manifest SHA-256 `d4fc6b19b17fc5a10a2ab50a68749c7d5391a3ffdb755c67b1da08aad7911cfd` |
| Hardware and software | Apple M1 (8 cores, 8 GB), macOS 27.0.1; Python 3.12.15, torch 2.13.0, numpy 2.4.6; training and calibration on MPS, saliency on CPU |
| Time | about 570 s of training per seed; about 1,330 s of saliency per seed |
| LLM calls | none |

Commands, run from the repository root (`<...>` are directories outside it):

```sh
python scripts/gen_model1_dataset.py <class> 3600 <raw>/<class> <seed>     # in the simulator image
python scripts/gen_model1_distribution_shift.py <model1-benchmark> --groups 100   # in the simulator image
uv run python scripts/run_model1_calibration_seeds.py --raw-root <raw> \
    --train-dir <train-1800> --out-dir <m5-run> --seeds 0,1,2,3,4 --device mps
uv run python scripts/run_saliency.py --checkpoint <m5-run>/seed<N>/model.pt \
    --manifest <model1-benchmark>/manifest.json --output <m5-saliency>/seed<N> --device cpu
```

## Files in this folder

| File | Contents |
|---|---|
| `summary.json` | per-seed rows and, for each metric, the mean, all five values and the Student-t 95% interval (`dlens.tools._seed_intervals`) |
| `seed<N>/val_calibration.json` | the `run_calibration.py` report: 10-bin ECE, Brier, NLL, reliability bins, 1,000-replicate bootstrap intervals, and the in-sample temperature fit |
| `seed<N>/split_half_temperature.json` | temperature fitted on one class-stratified half and scored on the other, both directions, with the per-fold results, their mean, and the pooled result |
| `seed<N>/saliency.json` | the `run_saliency.py` output for the 63 images |
| `train_log.txt` | the run's console output, unchanged (SHA-256 `c3a3bdc5cee0b7d97a11a7110e046266aa59b5bc63149e2a565b315a735cf998`): training loss and accuracy for every epoch of every seed, then each seed's train and inference seconds and accuracy |

Two edits were made to the files as the run wrote them, and nothing else changed:

- Absolute local paths were made relative. `m5-run/` is the run's output folder
  and `model1-benchmark/` the benchmark folder, both outside the repository.
- The `pooled` block in `split_half_temperature.json` and the `pooled_ece_before` /
  `pooled_ece_after` entries in `summary.json` were added afterwards from the saved
  probabilities and the saved fold temperatures, with the code now in #668. Refitting
  the temperatures from scratch gives the same values. The original files' hashes are
  listed at the end.

## Calibration per seed (3,600 validation images)

Brackets are the 95% bootstrap intervals from `val_calibration.json` (1,000 replicates).
The temperature is the mean of the two split-half fits.

| Seed | Accuracy | ECE | Brier | NLL | Mean confidence | Temperature |
|---|---|---|---|---|---|---|
| 0 | 0.8231 [0.8106, 0.8361] | 0.0335 [0.0247, 0.0461] | 0.2441 | 0.4094 | 0.8562 | 1.127 |
| 1 | 0.6486 [0.6344, 0.6636] | 0.1097 [0.0948, 0.1234] | 0.4499 | 0.6900 | 0.7584 | 1.466 |
| 2 | 0.6917 [0.6767, 0.7072] | 0.0915 [0.0787, 0.1050] | 0.3936 | 0.6710 | 0.6385 | 0.648 |
| 3 | 0.7858 [0.7733, 0.7992] | 0.0651 [0.0554, 0.0776] | 0.2925 | 0.4850 | 0.8509 | 1.278 |
| 4 | 0.7081 [0.6933, 0.7233] | 0.0575 [0.0467, 0.0729] | 0.3997 | 0.6180 | 0.7610 | 1.278 |

## Across seeds (n = 5, Student-t 95% interval)

| Metric | Mean | Std | 95% interval |
|---|---|---|---|
| Accuracy | 0.7314 | 0.0713 | [0.6429, 0.8200] |
| ECE | 0.0715 | 0.0298 | [0.0345, 0.1085] |
| Brier | 0.3560 | 0.0847 | [0.2508, 0.4611] |
| NLL | 0.5747 | 0.1223 | [0.4228, 0.7266] |
| Temperature (split-half) | 1.159 | 0.310 | [0.774, 1.544] |

The Student-t interval describes seed-to-seed variation only. It does not include the
sampling error of the fixed 3,600-image validation set, which the per-seed bootstrap
brackets above cover.

The seeds disagree a lot, so the five values matter more than the mean.

## Temperature scaling, fitted on one half and scored on the other

The 3,600 images are split into two class-stratified halves. A temperature is fitted
on each half and scored on the other, so no score is in-sample. "Pooled" scores every
image once, with the temperature from the other half, and computes ECE on all 3,600.
"Averaged" is the mean of the two 1,800-image values. ECE is biased upward on smaller
samples, so the pooled value is the one to quote.

| Seed | ECE before | ECE after, pooled | ECE after, averaged | NLL before → after | Brier before → after |
|---|---|---|---|---|---|
| 0 | 0.0335 | 0.0237 | 0.0269 | 0.4094 → 0.4073 | 0.2441 → 0.2421 |
| 1 | 0.1097 | 0.0501 | 0.0570 | 0.6900 → 0.6617 | 0.4499 → 0.4277 |
| 2 | 0.0915 | 0.0603 | 0.0622 | 0.6710 → 0.6346 | 0.3936 → 0.3858 |
| 3 | 0.0651 | 0.0368 | 0.0368 | 0.4850 → 0.4713 | 0.2925 → 0.2835 |
| 4 | 0.0575 | 0.0266 | 0.0365 | 0.6180 → 0.6067 | 0.3997 → 0.3913 |
| Mean | 0.0715 | 0.0395 [0.0202, 0.0588] | 0.0439 [0.0252, 0.0625] | 0.5747 → 0.5563 | 0.3560 → 0.3461 |

The "before" ECE averaged over the two halves is 0.0727. NLL and Brier are means over
images, so pooling does not change them.

The temperature differs by seed, and seed 2 is below 1: that model is under-confident
(mean confidence 0.639 against accuracy 0.692). A single mean temperature (1.159) would
hide this, so it is not a recommended value.

## Why the seeds differ

The training loss stays near ln 3 (1.0986) for several epochs before the model starts
to learn: 7, 4, 19, 7 and 5 epochs with loss above 1.0 for seeds 0–4 (counted from
the per-epoch losses in `train_log.txt`). Seed 2 only starts learning around epoch 19.
The seeds also fail on different classes. Recall per class, computed from each seed's
`val_probabilities.json` (outside the repository; hashes at the end) as the share of a
class's 1,200 validation images that are predicted as that class:

| Seed | no_sub | cdm | axion |
|---|---|---|---|
| 0 | 0.998 | 0.577 | 0.895 |
| 1 | 0.315 | 0.892 | 0.738 |
| 2 | 0.985 | 0.195 | 0.895 |
| 3 | 0.999 | 0.455 | 0.903 |
| 4 | 0.514 | 0.942 | 0.668 |

## Saliency

Settings: Integrated Gradients with 256 steps, a blank (zero-count) baseline and the
true-class logit as target; annulus half-widths 0.25″ and 0.5″ around the Einstein
ring; Grad-CAM as a cross-check; a randomised-weights model as the null.

`ig_over_input` is the share of IG attribution inside the annulus divided by the share
of input light inside it. Each cell is the mean over the 21 images of a class, for the
trained model / the randomised-weights model. The comparison is against the
randomised model, not against 1.

Half-width 0.25″:

| Seed | no_sub | cdm | axion |
|---|---|---|---|
| 0 | 1.56 / 1.00 | 1.29 / 1.02 | 1.55 / 0.99 |
| 1 | 1.48 / 1.20 | 1.27 / 1.18 | 1.61 / 1.17 |
| 2 | 1.47 / 1.21 | 1.45 / 1.20 | 1.46 / 1.19 |
| 3 | 1.40 / 0.99 | 1.19 / 0.99 | 1.43 / 1.00 |
| 4 | 1.47 / 1.02 | 1.24 / 1.01 | 1.48 / 1.00 |

Half-width 0.5″:

| Seed | no_sub | cdm | axion |
|---|---|---|---|
| 0 | 1.43 / 1.05 | 1.24 / 1.13 | 1.43 / 1.09 |
| 1 | 1.35 / 1.26 | 1.21 / 1.27 | 1.44 / 1.20 |
| 2 | 1.43 / 1.21 | 1.44 / 1.20 | 1.43 / 1.27 |
| 3 | 1.32 / 1.03 | 1.14 / 1.08 | 1.36 / 1.03 |
| 4 | 1.39 / 1.07 | 1.22 / 1.05 | 1.41 / 1.04 |

- At 0.25″ the trained model puts more attribution on the ring than its input light
  alone would, in every seed and class. In seeds 0, 3 and 4 the randomised model is
  near 1.0, so the margin is large.
- In seeds 1 and 2 the randomised model itself is near 1.2, so the margin is smaller
  (about 0.25 for seed 2).
- cdm has the weakest preference in seeds 0, 1, 3 and 4. At 0.5″, cdm in seed 1
  (1.21) is not above its randomised value (1.27), so there is no ring-preference
  claim for cdm in that seed.
- Seed 2 is flat across the three classes (1.43–1.47).

This describes where IG puts attribution. It does not show that the model "uses" the ring.

Sanity and completeness per seed:

| Seed | Correct predictions (of 63) | Spearman trained vs random, signal pixels / all pixels | Median \|gap\| | Max \|gap\| | Images with gap ratio > 0.1 (max ratio) |
|---|---|---|---|---|---|
| 0 | 37 | 0.51 / 0.91 | 0.026 | 0.135 | 1 (0.735) |
| 1 | 38 | 0.59 / 0.92 | 0.019 | 0.111 | 1 (0.167) |
| 2 | 33 | 0.61 / 0.93 | 0.005 | 0.037 | 0 (0.061) |
| 3 | 36 | 0.56 / 0.92 | 0.020 | 0.220 | 5 (1.044) |
| 4 | 36 | 0.53 / 0.91 | 0.015 | 0.145 | 1 (0.131) |

The completeness gap is `sum(attribution) − (score − baseline_score)`; the ratio divides
its absolute value by `|score − baseline_score|`. The all-pixel Spearman is high because
both maps follow the image brightness.

## Caveats

- **These are not the #360 checkpoints.** A second set of five `cnn_medium_s4`
  checkpoints, trained for #360 with the same config and the same training-set digest
  on another machine (Python 3.13.13, macOS 27.2.1), has different weights: for each
  seed, 62 of the 74 state-dict tensors differ from the checkpoint here. The cause has
  not been isolated. The numbers on this page describe these five models only. A
  side-by-side comparison on the same validation images is pending.
- The seeds differ strongly in accuracy (0.649–0.823) and in which class they miss,
  and seed 2 learns late. Quote the five values, not only the mean.
- Saliency explains the true-class logit, and the model predicts the true class on only
  33–38 of the 63 images per seed, so some maps explain a wrong prediction.
- For no_sub, `ring_matched` is byte-identical to `nominal` by design
  (`gen_model1_distribution_shift.py`; checked on groups 000, 050 and 099), so those
  rows repeat each other. For cdm and axion they differ.
- 256 IG steps do not always close the completeness gap. The large ratios occur where
  `score − baseline_score` is close to zero (for example seed 3, `099_cdm_mass_0975`,
  score −0.035 against baseline 0.011), so report the absolute gap with the ratio.
  Median ratios are 0.003–0.013.
- Grad-CAM varies a lot between conditions, while IG is steadier; Grad-CAM alone is
  not relied on.
- The 10,800 raw images were generated on arm64 only. The arm64 and amd64 simulator
  images gave byte-identical output on 30 checked images (10 per class), and the
  rebuilt training set matches the documented digest.

## Checks

- Seed 0 was trained twice (a pilot and the full run): identical checkpoint hash and
  identical probabilities.
- Seed 0 inference on CPU against MPS: 0 of 3,600 predictions differ, maximum
  probability difference 1.3e-5.
- `run_calibration.py --fit-temperature` on each `val_probabilities.json` reproduces
  accuracy, ECE, Brier, NLL and temperature in `val_calibration.json` exactly.
- Every `saliency.json` records the SHA-256 of the checkpoint it used; all five equal
  the hashes below.

## Files outside the repository (SHA-256)

| Seed | `model.pt` (10,188,325 bytes each) | `val_probabilities.json` | `maps.npz` |
|---|---|---|---|
| 0 | `3d6a6e0102be5e1da2131ac287a97e368c98ccaa53d4b49d85cb6a30d3504eea` | `f2f71355784b0d43698b0c5981fcf9cbcffdbbbce64ac20fa7be895f80a0aca2` | `f304099165ab63a854ffc2e974d46a34a2bf17b2f311b82c0ebd1b7b60fe42ac` |
| 1 | `bf94185a8d20fc31dbde41c4dfe6262b2f81bc8e14ccbbf32c730d21293fd47f` | `9d1efa84a13cd40731a6f01c8a6099418168d72238746af9b2133d26e3d40a97` | `436663373a4e90f0f2a83944fcc9fe75ecea7207203630e50e6eb2be334b9457` |
| 2 | `93fb06b991ebc0a968ecb1022697aedbacb34eb1c75316020f0edc9b45177e89` | `91cbf2c61e2d7cffcb2bfddba00bb2504624852d75ef5c669efc354a9b37d196` | `c51c8aaffcbbe92345a2e7e677afaa15201d68e7cb4904d28f1a1fc91b98957a` |
| 3 | `d09fad8139e8b9f95a8440e79feaf846c814a57b1d653f6784c27d1016411006` | `6f0a7cd988b30505200d08bcc43ecedc84df30bb3ac892c63e02ea4cec099d7f` | `6f719444df8f27cca2a39ee6b742e30a42d0e48a0cd89bbfd9f014581acae200` |
| 4 | `9c579d0ae97d05ddd85618ea3435508bbd5774306c6ad8fbffe1e343989544bd` | `4e9caba75985829bd3ed727ed4a8b148c6b429a9698826814a82fccb606300fa` | `3698afcdf3e3490464bb43ab8f67ee7af4ca20db689b5a201aed727f6f02ca9d` |

Original output files before the two edits above:

| Seed | `val_calibration.json` | `saliency.json` | `split_half_temperature.json` |
|---|---|---|---|
| 0 | `c61f110ae9ef6331824b9549a1f9532b8df181aa95f23ef9009cd6465cc0a270` | `89b0b6c700b961b2db0706163557172e012af0da393e6bb1f000668f042bb7be` | `ae553ddf0bc210daf3cf295867d1f4b66494dd408478d58a98f39638d01badfa` |
| 1 | `edb9f4b78dcff2f3491372fdcbd0c213df13b204201daef894a3cf14c47ae27a` | `3e6ebb0c926ebb789f60d147effed32bf8ff1903089b9b6b0a0964ba9a968c28` | `2aab079160807f0b3a75abc44b2842769a9fdc307da5077990a7d6db64574caa` |
| 2 | `23d0ec09eaf2a0d287701f38993cfdef13ca0e8b18e36eb924dcc8b0061f8c5a` | `b6800182e14b7829861e3a57711fd90960bfeb646a9c738f43a4ed6adb0fc4c8` | `bd827e6b75bd1503d5100f6e6a8be592582caa8374ceaafcf0425a2595dcf0b8` |
| 3 | `62e75c19366804c3633b55df0d52c4310b57d95a12cd7834b6b0bb0b85e20f6f` | `04cb36a1109ebff35351f5c6e0d597d62c42dcfee0a9d2065e0110fad02f9d45` | `5df9d263e2cabd9e5902de24a29801e1c301d37fa6f7513a4002708f9cd74e64` |
| 4 | `8a86256a792146a2071c182f5d92a7c8785fe9ac1aa42ceb121a0fd28f537c77` | `3ebbabbc98479d8399e0d4698106e45b7cda63d3bad17b9202125c146e872105` | `8cef277a1b0a6759973dcd3b53168439a2695e2e6b0369b2eb227330de4d8c95` |

Original `summary.json`: `18b06572261e50f778de1c95c66e7ccd2ff215eb53ec9084e40356f0d7c287ea`.

Data lists. Both use the line format of the canonical training digest: one
`<sha256>  <path>\n` line per file (64 lowercase hex digits, two spaces, the path, LF),
sorted by path in byte order (`LC_ALL=C sort`). The hash given is the SHA-256 of the
whole list.

- Raw images: all 10,800 `.npy` files, with the path relative to the raw root,
  `<class>/<file>` (for example `axion/axion_00000.npy`), so the class folder is part
  of the name: `b731fe6ea5ec9f00720f71c9024225aa8c2a91a659998e2522692c273a6c157e`.
- Benchmark: all 2,101 files in the benchmark folder (2,100 `.npy` images and
  `manifest.json`), with bare file names (for example `000_axion_mass_095.npy`):
  `d12c9b6089f5c16b96e6ccc1ec7e8aaa460ba4346c83d3c86f15d0624a0001b8`.
