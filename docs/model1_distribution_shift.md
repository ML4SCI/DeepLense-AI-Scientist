# Paired Model I distribution shifts

Generator and evaluation benchmark for [#360](https://github.com/ML4SCI/DeepLense-AI-Scientist/issues/360).
The full benchmark has 100 source groups × three classes (no_sub, cdm,
axion) × seven conditions (2,100 evaluation images). Training and scoring are
separate, and no benchmark results are stored in `docs/` or published tables.

Use the Model I simulator environment with
[DeepLenseSim revision a0c0191](https://github.com/mwt5345/DeepLenseSim/blob/a0c01910820a1c30593c56e728c7fdb3ac3701b4/deeplense/lens.py)
and Git, from a checkout of this project.

```sh
python scripts/gen_model1_distribution_shift.py /tmp/model1-smoke --smoke --groups 2
python scripts/gen_model1_distribution_shift.py ~/model1-benchmark --groups 100
python -m pytest -q tests/test_gen_model1_distribution_shift.py
```

Use a fresh directory outside the repository and existing data. The default
is one group. Discard runs containing INCOMPLETE. Never mix smoke and final
data. Reserve all final groups for evaluation and keep paired samples together.

## Output and replay

Each group writes 21 float32 count arrays of shape (150, 150) named
`{group:03}_{label}_{condition}.npy`. In manifest.json v2, images lists
group, label, condition, host_mass (solar masses), factor relative to
nominal_host, relative path and file SHA-256. Ring rows also give target,
achieved and signed residual in arcsec. The top level records shape, dtype,
campaign, namespace, Git HEAD, script hash, package versions and simulator
hash. Retain the exact script and environment for byte-level replay.

Index streams by zero-based group. NumPy SeedSequence([360, 2, group])
generates four uint32 seeds in order: lens, source, observation, redraw.
Smoke runs use [360, 1, group]. The final seeds exclude the pilot values
20261213, 20261214, 20261215 and 990002. Resetting the streams pairs the
source across classes and the substructure within each class. Streams are
shared across classes, so images are dependent. Equal seeds on different
signals need not produce identical noise.

## Conditions

The nominal, mass_095, mass_0975, mass_1025 and mass_105 conditions use
the same observation stream. The nominal host parameter is 1e12 solar masses. The four multipliers are
0.95, 0.975, 1.025 and 1.05. Ring matching retains substructure and changes
only the host through make_single_halo. At the no_sub radius R, the circular
mean radial deflection of the host plus shear is R. The scale-free SIE
contribution scales with the square root of the host parameter and external
shear averages to zero. Interior point masses contribute sum(theta_i²)/R,
so the matched mass factor is (1 − sum(theta_i²)/R²)². We use a 512-angle
host average and check the local solution within 1e-6 arcsec, rejecting
ambiguous boundary masses and nonpositive host scales. This sensitivity
control targets a circular aperture, not a unique outer critical curve,
observed light peak or equal total mass. The no_sub image repeats by design.

For noise_redraw, reuse the nominal image_model directly. This retains the
150-pixel grid, 0.05 arcsec pixels, Gaussian PSF (0.087 arcsec FWHM,
truncation 3), supersampling factor 1 and disabled supersampling convolution.
The pinned simple_sim draws exposure first as 10**Uniform(3, 3.5). Record
that value in streams[group].exposure. Replay this draw from observation
before calling lenstronomy add_poisson (Gaussian approximation), then
add_background (sigma 0.01). Multiply the left-associated sum of model
and both noise arrays by exposure, clip below zero, then draw Poisson counts.
Require exact nominal count and dtype agreement before reseeding only this
noise tail with redraw, without consuming another exposure draw. Conversion
to float32 occurs only for storage. An unrecognized simulator digest or
replay mismatch stops generation.

This controls one noise realization at fixed exposure. It does not vary
noise severity or establish classifier robustness or shortcut use.

## Evaluation benchmark (Phase 2)

`scripts/eval_model1_distribution_shift.py` trains the `cnn_medium_s4`
architecture on a balanced 1,800-image nominal training directory (600 images per
class) across five seeds (`0,1,2,3,4`) and evaluates the final epoch (epoch 25,
`early_stop_patience=0`) on all seven benchmark conditions without retraining on
shifted images.

### Rebuilding the 1,800-image nominal training set

Using the same pinned Python 3.10 Model I simulator environment
(`deeplensesim==0.1`, `lenstronomy==1.9.2`, `numpy==1.26.4`, `astropy==5.3.4`,
`pyHalo==0.1.0`, `deeplense/lens.py` SHA-256
`ef006070f99f57615601b9ff0bf87a659e8bc67b2b82ba7557b969019c4efc74`), generate
3,600 images per class outside the repository with `scripts/gen_model1_dataset.py`:

```sh
python scripts/gen_model1_dataset.py no_sub 3600 ~/model1-raw/no_sub 20261213
python scripts/gen_model1_dataset.py cdm    3600 ~/model1-raw/cdm    20261214
python scripts/gen_model1_dataset.py axion  3600 ~/model1-raw/axion  20261215
```

Then select the deterministic `SPLIT_SEED=20261213` training subset (first 600
sorted files from the 2,400-image `train` slice per class; 1,800 images total):

```sh
python - <<'PY'
from pathlib import Path
import numpy as np

raw_root = Path("~/model1-raw").expanduser()
out_dir = Path("~/model1-nominal-train-1800").expanduser()
out_dir.mkdir(parents=True, exist_ok=False)

for cls in ("no_sub", "cdm", "axion"):
    files = sorted((raw_root / cls).glob("*.npy"))
    assert len(files) == 3600
    order = np.random.default_rng(20261213).permutation(len(files))
    train_files = sorted(files[int(i)] for i in order[:2400])[:600]
    for src in train_files:
        (out_dir / src.name).symlink_to(src.resolve())
PY
```

Verify the canonical SHA-256 digest of the 1,800-file staged set
(ASCII filename-sorted `<sha256>  <filename>\n` lines encoded as UTF-8, portable
across operating systems):

```sh
python - <<'PY'
from hashlib import sha256
from pathlib import Path

train_dir = Path("~/model1-nominal-train-1800").expanduser()
files = sorted(
    (p for p in train_dir.glob("*.npy") if p.is_file()),
    key=lambda p: p.name,
)
assert len(files) == 1800
manifest_lines = [
    f"{sha256(p.read_bytes()).hexdigest()}  {p.name}\n" for p in files
]
digest = sha256("".join(manifest_lines).encode("utf-8")).hexdigest()
print(digest)
assert (
    digest
    == "88738158b813e36cb2699b7d1c0e1520a69aa75a4bde90146ec7319e96c80c35"
)
PY
```

Expected digest:
`88738158b813e36cb2699b7d1c0e1520a69aa75a4bde90146ec7319e96c80c35`
(verified across all 1,800 staged training files and their recorded
`manifest.json` file hashes; full 10,800-image regeneration was not re-run in
later recalculation audits).

Python callers can calculate the same digest with
`dlens.tools.canonical_dataset_sha256(dataset_directory, class_names)`. Dataset
plan manifests can opt in to per-file and canonical dataset hashes with
`execute_dataset_plan(..., hash_files=True)`; simulation runs use the same
`hash_files=True` option on `execute_simulation`. Hashes cover the serialized
`.npy` files, including their NumPy headers. Before conversion to a training
`DatasetRef`, a manifest is checked against the exact class-prefixed `.npy`
inventory discovered by both training loaders, so unlisted matching files are
rejected even when recorded-file checksums are valid. Hash-enabled use requires
the shared `dlens.tools._hashing` utility; if it is unavailable, the request
fails before creating output.

Notes on training-set provenance:

- `gen_model1_dataset.py` uses one sequential `np.random.seed(seed)` stream per
  class in the pinned simulator environment; these generation seeds
  (`20261213`, `20261214`, `20261215`) are excluded from the evaluation
  `SeedSequence([360, 2, group])` streams.
- Individual `.npy` arrays do not embed per-image seeds internally, and this
  1,800-image set is a newly simulated nominal training population distinct from
  the unseeded Jul 2026 paper training set (whose raw files are not in the
  repository).

### Running evaluation and recalculation

```sh
uv run python scripts/eval_model1_distribution_shift.py \
    ~/model1-shift-eval \
    --train-dir ~/model1-nominal-train-1800 \
    --benchmark-dir ~/model1-benchmark
uv run python scripts/eval_model1_distribution_shift.py --recalculate-only ~/model1-shift-eval
uv run pytest -q tests/test_eval_model1_distribution_shift.py
```

By default, `load_and_verify_benchmark` requires `campaign="benchmark"` and
`namespace=[360, 2]`, rejecting smoke/development runs unless
`--allow-development` is passed explicitly. The output directory must be fresh
and outside both the repository and protected data directories (`docs`,
`model1_test`, `test`, `_artifacts`, `agent_reliability`, `deeplense_data`,
`results`, `experiments`). Runs write an `INCOMPLETE` marker until all artifacts
finish.

### Models and baseline

- **`cnn_medium_s4`:** Trained with `TorchTrainBackend` (`depths=[2, 3, 3, 4]`,
  `widths=[32, 64, 128, 256]`, AdamW `lr=3e-4`, `weight_decay=1e-4`,
  `batch_size=32`, `epochs=25`, cosine schedule, `dropout=0.0`, `augment=True`,
  `early_stop_patience=0`) and scored identically across all seven conditions
  with `TorchInferBackend`.
- **Radial-brightness-only baseline:** Computes circularly averaged brightness in
  3-pixel radial annuli around image center `(74.5, 74.5)` (36 bins),
  standardizes on the training split, and fits closed-form NumPy ridge
  regression (`alpha=10.0`, unpenalized intercept) on the training images only.
  It sees no angular structure and serves as a diagnostic for radial cues.

### Metrics, uncertainty, and recalculation

Saved outputs include `checkpoints/`, per-seed and baseline `predictions/`,
`manifest.json`, `saliency_sample_selection.json`, and `metrics.json`. Metrics
are computed solely from `predictions/` and `manifest.json`, so deleting
`metrics.json` and running `--recalculate-only` reproduces it identically.
`manifest.json` records `seeds`, `bootstrap.n_boot`, and
`bootstrap.bootstrap_seed`: `--recalculate-only` reads those recorded settings
from `manifest.json`, rejects partial or malformed bootstrap sections as well as
inconsistent CLI overrides and missing/extra/mismatched prediction files before
modifying `metrics.json`. For genuine legacy manifests lacking a `bootstrap`
entry, `--recalculate-only` recovers the original bootstrap settings from the
existing `metrics.json` when available (rejecting CLI mismatches), and refuses
recalculation if neither file records them unless both `--n-boot` and
`--bootstrap-seed` are supplied explicitly (emitting a `RuntimeWarning` that
the original bootstrap settings cannot be independently verified).

- **Per-seed and aggregate metrics:** Nominal accuracy, shifted accuracy, paired
  accuracy change in percentage points (`delta_pp`), unrounded macro-F1 (matching
  the bootstrap estimator), unrounded `per_class_recall` and `per_class_f1`
  (while nested `per_class` dictionaries retain existing 4-decimal
  `AnalysisResult` formatting for compatibility), confusion matrices, flip rate
  relative to `nominal`, predicted class shares, and a saturation flag when any
  predicted class share reaches `>= 0.90`.
- **Separated uncertainty:** Test-sample uncertainty resamples whole source
  groups (2,000 paired group-bootstrap replicates, holding the trained models
  fixed). Training-seed variation summarizes the five independent seeds via mean,
  sample SD, and Student-t 95% intervals (`dlens.tools._seed_intervals`). The
  two uncertainties are never merged.
- **Saliency coordination (#426):** `saliency_sample_selection.json` selects
  groups `000`, `050`, and `099` across all three classes and all seven
  conditions (63 images, including 9 nominal images) exclusively from the
  generator manifest, recording `source_manifest.manifest_sha256` and remaining
  independent of predictions or confidence.

### Integrity checks and scope

Before training, the evaluator verifies manifest version, image shapes/dtypes,
file SHA-256 checksums, pairing invariants (`no_sub` `ring_matched` byte-identical
to `nominal`; `noise_redraw` distinct from `nominal`; ring residuals `< 1e-6`),
training class balance, and zero SHA-256 overlap between training and evaluation
images.

Benchmark numbers live in external evaluation artifacts, not in `docs/` or the
published paper tables, and are not directly comparable to the held-out
`87.06%` headline run in `docs/PAPER_RUN_RESULTS.md`.

## Observational shift extension (Phase 3)

Passing `--include-observational` to `scripts/gen_model1_distribution_shift.py`
appends four observational conditions (`bkg_002` at `background_rms=0.02`,
`bkg_003` at `0.03`, `psf_012` at Gaussian PSF FWHM `0.12` arcsec, and
`psf_016` at `0.16` arcsec) to a fresh output directory while preserving the
seven base conditions, source/substructure realizations, exposure, nominal
noise-replay check, `manifest.json` `version=2`, and `ring_matched` targets:

```sh
python scripts/gen_model1_distribution_shift.py \
    ~/model1-benchmark-11cond --groups 100 --include-observational
uv run python scripts/eval_model1_distribution_shift.py \
    ~/model1-shift-eval-11cond \
    --train-dir ~/model1-nominal-train-1800 \
    --benchmark-dir ~/model1-benchmark-11cond \
    --checkpoints-dir ~/model1-shift-eval/checkpoints
```

- **Simulation ordering:** `psf_012` and `psf_016` re-render the noiseless
  `image_model` at the target Gaussian PSF FWHM before calling the pinned
  exposure-replay and Poisson/background noise tail; `bkg_002` and `bkg_003`
  reuse the nominal `image_model` with coupled `observation` noise streams.
- **Additive zero-retrain reuse:** `--checkpoints-dir` requires a co-located
  parent `manifest.json` (`artifact_type="distribution_shift_evaluation"`) and
  strictly verifies `train.images`, `training_config`, `seeds`, and exact
  SHA-256 digests for `radial_baseline.npz` and every requested
  `cnn_medium_s4_seed{N}.pt` before creating any output directory, in addition
  to read-only validation of `cnn_medium_s4` (`torch.load(..., weights_only=True)`,
  strict `state_dict` loading, `architecture`, `class_names`, `dropout`, finite
  weights, and training-set normalization statistics) and `radial_baseline.npz`
  (`n_bins`, strictly positive `std`, ridge hyperparameters, and training-set
  statistics). Missing manifests, missing/duplicate checkpoint entries, or hash
  mismatches fail preflight before creating output directories.
- **Strict metadata and prediction completeness:** 11-condition manifests must
  record `background_rms` and `psf_fwhm` on every image row (preserving optional
  omission on legacy 7-condition manifests), and metrics calculation enforces
  exact prediction condition-set equality across all seeds and radial baseline.
- **Saliency subset:** On 11-condition manifests, `saliency_sample_selection.json`
  expands manifest-only selection across groups `000`, `050`, and `099` to 99
  images (preserving the 9 nominal images). All observational results remain
  external to `docs/`.
