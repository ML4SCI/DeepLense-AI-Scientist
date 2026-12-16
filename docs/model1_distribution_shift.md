# Paired Model I distribution shifts

Generator only for [#360](https://github.com/ML4SCI/DeepLense-AI-Scientist/issues/360).
The full benchmark has 100 source groups × three classes (no_sub, cdm,
axion) × seven conditions. Training and scoring are separate.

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
