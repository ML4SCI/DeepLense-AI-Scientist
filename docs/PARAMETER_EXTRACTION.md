# Two-Stage Simulation Path: Parameter Extraction + Validation

Michael and Lucca proposed this design in the 2026-08-01 meeting: instead of going
straight from natural language to lenstronomy code, go **NL -> physical parameter
set -> deterministic validation -> code generation -> verification**. The reasoning
is that validating generated physics *code* is a trust problem, but validating the
*parameters* against known physical distributions is tractable and deterministic.

## Design

Four pieces, composed — the existing direct NL->code path is untouched and remains
the default (my 168-run grounding ablation depends on its exact behavior):

1. **`ParamExtractionAgent`** (`agents/_param_extraction.py`, gpt-5.2): NL ->
   `LensParameterSet` (`schemas/_lens_params.py`). The schema mirrors lenstronomy
   1.9.2's *actual* input dictionaries — model lists paired positionally with lists
   of kwargs dicts, camelCase `numPix`/`deltaPix` data block, `fwhm`-based PSF —
   all introspected from the pinned install, same method as the codegen cheat-sheet.
2. **`validate_parameters`** (`tools/_param_validator.py`): a plain function, no
   LLM. Every range is configurable (`ValidationRanges`) and every failure returns
   a specific, actionable message. Ranges are now empirically derived — see the
   provenance table below.
3. **`TwoStageSimulationAgent`** (`agents/_two_stage_codegen.py`): runs extraction,
   validates, retries extraction with the failure messages (bounded), then hands
   the validated set to the **unchanged** `SimulationCodegenAgent` as binding
   constraints. Caller-provided `SimSpec.notes` are preserved as a separate
   advisory section after the validated parameters on both the initial and retry
   codegen passes (validated values take precedence); empty notes leave the
   stage-2 notes unchanged. Codegen never runs on unvalidated parameters. The sandbox check
   also requires the saved image to be `numPix` x `numPix`, so a script that
   crops or resamples the image fails, and the retry feedback gives the expected
   and actual shape.
4. **`compare_code_to_params`** (`tools/_code_param_check.py`) — closes the loop:
   the validated parameters used to bind only via prompt. After codegen passes the
   sandbox, this parses the lenstronomy input dicts back OUT of the generated
   script (AST, not regex) and diffs them field-by-field against the validated
   set: matched / diverged / missing / **unresolved**. A value the script computes
   at runtime is reported unresolved and does NOT pass — never guessed. Divergence
   triggers a fresh codegen pass carrying the exact per-field feedback (bounded,
   default 2 passes). Resolution follows literals, names, constant-folded
   arithmetic, and dict/list subscripts of literals (`kwargs_data["exposure_time"]`
   — an idiom gpt-5.2 actually produces; the first live run failed on exactly this
   and the resolver was extended, still zero-guessing), plus `**` expansions of
   such dicts. The script is followed the way it runs: the model lists, PSF, grid
   and noise come from the `LensModel`/`LightModel`/`PSF`/`ImageData` given to the
   `ImageModel` that renders; code in a branch that cannot run, in a function that
   is never called, or after a `return` or `sys.exit()` does not count; and a value
   that depends on a runtime condition or a loop, comes from a call the check does
   not follow, or is mutated in place or escapes into an unmodeled call, expression,
   or non-call method read (e.g., subscript/attribute writes, `del`,
   mutating container methods, non-`image()` method calls on tracked lenstronomy
   objects, or writes inside `kwargs_data` values) is unresolved; any script that mentions dynamic
   execution or namespace/frame access (`exec`, `eval`, `globals`, `locals`,
   `vars`, `__import__`, `sys._getframe`, `__main__`, `f_globals`, `f_locals`)
   anywhere as a name, attribute, import, keyword, or string leaves every checked
   parameter unresolved (outside an unmodified `if __name__ == "__main__":`
   guard).

Select it explicitly: `TwoStageSimulationAgent` in code, or
`scripts/simulation_codegen_demo.py --two-stage`.

## SNR calibration against real data

I measured SNR on real Model_I images from the unmodified recipe
(`~/GSoC/deeplense_data`, 150x150 Poisson-count images):

| Definition | Real images (n) | median | IQR | p5 / p95 |
|---|---|---|---|---|
| aperture-integrated | 2,400 (train+test, all 3 classes) | **304.9** | 269.9–353.8 | 230.9 / 449.5 |
| peak-pixel | 900 | **18.1** | 16.3–20.1 | 14.8 / 22.0 |

The story, honestly: my v1 estimator was peak-pixel without any lensing term —
it under-predicted by ~6x and failed every live extraction. I "fixed" it by
switching to aperture-integrated — self-consistent, but real images score ~305
under that definition, nowhere near the nominal "SNR ~25" from the meeting. The
peak-pixel measurement lands at ~18, which IS the same scale as ~25 — so
peak-pixel is evidently the definition family the recipe means, and what was
actually missing was the lensing amplification.

The estimator was first **peak-pixel x an empirical lensing boost of 5.9**,
calibrated so canonical recipe parameters (amp=20, deltaPix=0.05,
background_rms=1e-2, lens.py L196/L229-233) reproduce the measured median. That
matched real images, but 5.9 is mostly the n=1 Sersic's centre-to-R_sersic
brightness ratio exp(b_1) = 5.3, so it misjudged every other Sersic index: the
peak came out 2-3x too bright below n=1 and ~3x too faint above n=2.

It now predicts the brightest pixel from the source profile itself:
- **signal:** the profile's centre blurred by the PSF and the pixel. A Sersic's
  amp is its brightness at R_sersic, rising toward amp x exp(b_n) at the centre
  (flattened inside 0.001", as lenstronomy 1.9.2 does). In the source plane
  the lens shrinks that blur along the arc by its tangential stretch
  (mu_t = 1 + theta_E / beta for an SIE or SIS), so a stretched source keeps more
  of its central light. With several lenses, the stretch comes from the one with
  the largest Einstein radius (on a tie, the one closest to the source), whatever
  their order. A Gaussian source (amp = total flux) has a closed form.
- **noise:** the recipe's, which clips the Gaussian background at zero before
  its Poisson draw, so the corners the SNR is measured from are quieter than
  the arc. One calibrated constant (`snr_noise_excess` = 1.35, how far the
  noisy brightest pixel sits above the noiseless peak) makes canonical recipe
  parameters reproduce the measured median.

Check: the recipe's draws of exposure `10**U(3, 3.5)` (lens.py L230) and source
centre then predict p5 / median / p95 of 14.7 / 18.1 / 21.7, against measured
14.8 / 18.1 / 22.0. Against 500 lenstronomy renders with random pixel scales
(0.03-0.2"), PSFs, backgrounds and n_sersic 0.5-6, the estimate's median error is
within 2% up to n=4.5; its scatter grows with n (p5-p95 within 10% below n=1,
25% at n=2-3) because without supersampling a sub-pixel cusp lands at a random
offset from the pixel centres. No rendering happens at validation time (~0.1 ms
per source). With several sources, the light is added up in the source plane: at each
source's centre, its own blurred peak plus every other source's profile at that
distance, which is at most that source's own blurred peak. The largest sum is the peak.
Sources whose light misses the image are left out, and if one in the image can't be
estimated, the SNR check is left out. The acceptance band is [14, 60]: floor = measured p5, ceiling = a
~3x-p95 runaway-amp guard (heuristic).

**EPL and NFW lenses** have their own magnification. The outer image solves
theta - alpha(theta) = beta, which gives mu_t = theta / beta along the arc and
mu_r = 1 / (1 - d alpha / d theta) across it, each capped at 10^4. (An SIE or SIS
has mu_r = 1.) An NFW's Einstein radius, used to pick the main lens, solves
alpha(theta) = theta. An EPL slope outside 1 to 3 is treated as an SIS, and an NFW
with Rs or alpha_Rs at 0 or below as no lens. Limits: the lens is treated as
round, only the main lens counts, and the outer image is assumed to be inside the
frame, so the estimate is too high when it is cut off (large rings, or EPL slopes
near 1). For an NFW weaker than the blur (alpha(sigma) < sigma, with sigma the width
of the PSF and pixel blur), both factors are limited to sigma / (sigma - alpha(sigma)),
the mean stretch of the blur itself, and the estimate can then be too low for a very
compact source.

**Flag for Lucca:** real DeepLenseSim Model_I images measure ~18 peak SNR — a
strict ">= 25" threshold would reject *every real image the recipe produces*.
Either his SNR definition differs in detail or his own sims are brighter; needs
his exact definition eventually.

## Validation ranges and provenance

Sources: `recipe <file>:<line>` = DeepLenseSim's actual code; `measured` = the
real-image statistics above; `1.9.2` = introspected lenstronomy;
`Collett 2015` = verified population statistics (corroboration only);
`heuristic` = still a guess.

| Check | Default | Provenance |
|---|---|---|
| z_lens < z_source | — | physics; recipe fixes z_halo=0.5, z_gal=1.0 (lens.py:37) |
| z guards | (0,5) / (0,10) | **heuristic** (recipe fixes single values; OM10 medians not verifiable enough to cite) |
| Einstein radius | 0.12–13.0" | derived: recipe mass_to_radius (lens.py:69-101) over the halo rails: 1e10->0.128", 1e12->1.281" (canonical), 1e14->12.8". Corroborated by Collett 2015: Euclid-discoverable theta_E ~ 0.66+/-0.40" |
| \|e\| = sqrt(e1² + e2²) | <= 0.5 (axis ratio q >= 1/3) | **heuristic**; bounds \|e\| rather than each component, so the check does not depend on the position angle; recipe fixes lens (0.1, 0) (lens.py:113), source (-0.1, 0.1) (lens.py:196) |
| SHEAR \|γ\| = sqrt(γ1² + γ2²) | < 1 | physics: external shear has det A = 1 − \|γ\|², which is <= 0 over the whole field at \|γ\| >= 1; bounds \|γ\| rather than each component, so the check does not depend on the shear angle. A tighter maximum is still open (a methodology choice, like #142) |
| lens mass profile | at least one of SIE, SIS, EPL, NFW | physics: SHEAR alone has no mass and cannot form a strong lens (NFW counts, though it has no theta_E) |
| n_sersic | 0.36–8 | floor: lenstronomy numerics; upper **heuristic**; recipe fixes n=1 (lens.py:196) |
| source light in the image | within 3 × (R_sersic or sigma) + PSF fwhm of a source centre, plus 1 × \|e\| × the lens's deflection (`source_margin_*`) | **heuristic**; traces image positions back to the source plane with each theta_E lens as a round power law (SIS, or the EPL's own slope; NFW and SHEAR exact). Calibrated per setup below on at least 600 random geometries each, rendered noiseless with lenstronomy 1.14.2 (64/100/150 px, 0.05–0.1", Gaussian PSF fwhm 0.15", supersampling 2); visible means a peak of at least 3 × `background_rms` (0.01). Source sizes were 0.03–0.5" and amplitudes 0.25–490, set so that the estimated SNR is 15–59. The check does not look at brightness, so this holds inside the SNR band: a far brighter source can still be visible from outside the margin |
| — SIE, \|e\| = 0.1 | | **heuristic**; flags 384 of 482 invisible sets, wrongly rejects 0 of 118 visible ones |
| — SIE, \|e\| 0.3–0.5 | | **heuristic**; flags 298 of 463 invisible sets, wrongly rejects 0 of 137 visible ones |
| — SIE, n = 4 Sersic or Gaussian source | | **heuristic**; flags 385 of 482 invisible sets, wrongly rejects 0 of 118 visible ones |
| — EPL, slope 1.4–2.6, \|e\| up to 0.1 | | **heuristic**; flags 777 of 960 invisible sets, wrongly rejects 0 of 240 visible ones. Known limit, for all EPL rows: in a targeted search at slopes 2.1–2.6, 5 of about 11,000 rejected sets were faintly visible counter-images (3.0–4.5σ). A slope outside 1–3 is not traced and passes |
| — EPL, slope 1.4–2.6, \|e\| up to 0.5 | | **heuristic**; flags 315 of 481 invisible sets, wrongly rejects 0 of 119 visible ones |
| — EPL 1–8" outside the image, slope 1.4–2.6, \|e\| up to 0.1 | | **heuristic**; flags 318 of 549 invisible sets, wrongly rejects 0 of 651 visible ones |
| — EPL 1–8" outside the image, slope 1.4–2.6, \|e\| up to 0.5 | | **heuristic**; flags 129 of 273 invisible sets, wrongly rejects 0 of 327 visible ones |
| — SIE + SHEAR, \|γ\| up to 0.3 | | **heuristic**; flags 372 of 467 invisible sets, wrongly rejects 0 of 133 visible ones |
| — two lenses, SIE + SIS | | **heuristic**; flags 394 of 492 invisible sets, wrongly rejects 0 of 108 visible ones |
| — NFW only | | **heuristic**; flags 418 of 477 invisible sets, wrongly rejects 0 of 123 visible ones |
| probably not strongly lensed (a note; never changes `passed`) | every source further from the lens than theta_E + 1 × (R_sersic or sigma) (`single_image_margin_sizes`) | **heuristic**; only for exactly one SIE or SIS, with or without SHEAR. Measured on 400 random sets per setup from `GOOD_PARAMS`: a main SIE at the centre with theta_E 0.5–2.0", the source centre uniform over the image, amp 2–30, keeping the sets that passed. "Not strongly lensed" means that the source centre and 8 points one R_sersic around it each have one image in lenstronomy 1.14.2's lens equation solver. SIE, \|e\| up to 0.1: notes 193 of 193 such sets, and 0 of 64 strongly lensed ones. SIE, \|e\| up to 0.5: 182 of 187, and 1 of 74. SIE + SHEAR, \|e\| and \|γ\| up to 0.3: 180 of 183, and 2 of 68 |
| numPix | 16–1024 | guard around recipe 150 (lens.py:231) and 64 (lens.py:295) |
| deltaPix | 0.01–0.5" | spans recipe 0.05 (lens.py:232) + 1.9.2 configs: HST 0.08, Euclid 0.101, LSST 0.2, DES 0.263 (margins **heuristic**; no Roman config exists in 1.9.2) |
| PSF | fwhm>0, pixel_size==deltaPix | 1.9.2 API; recipe fwhm=0.087 (lens.py:233) |
| halo mass | 1e10–1e14 M_sun | **heuristic rails** around the FIXED recipe 1e12 (Model_I/sim_no_sub.py:13) |
| axion mass | 1e-24–1e-22 eV | derived EXACTLY: recipe draw 10**U(-24,-22) (Model_I/sim_axion.py:12) |
| vortex mass | 1e9–1e12 M_sun | **heuristic rails** around the FIXED recipe 3e10 (Model_I/sim_axion.py:17) |
| profile names/keys | exact 1.9.2 param_names | introspected |
| peak SNR | 14–60 (profile-aware estimate) | **measured** (900 real images); ceiling heuristic |

Recipe facts recorded for completeness (not yet in `LensParameterSet`): CDM
subhalos are 25 (Poisson) point masses drawn from 1e6–1e10 M_sun with beta=-0.9
(lens.py:52) placed at r ~ U(0.25, 2.0)" (lens.py:179); the vortex is 100 point
masses along a de-Broglie-length line (lens.py:131); source centers are drawn
U(-0.35, 0.35)" (lens.py:193).

Until the set can hold them, a request for subhalos or a vortex stops after the
extraction, before any code is written, with `ok=False` and the reason in
`TwoStageResult.unsupported_reason` (#1262). This has two limits: it relies on the
extractor's `substructure` answer, so a wrong `no_sub` still gets through, and it also
stops a request whose subhalos were written as `NFW` clumps, which the validator and
the code check would accept.

## Live results (gpt-5.2)

- **Extraction + validation, 6 of my 28 eval prompts: 6/6 first-attempt pass**
  with the derived ranges; SNR estimates 18.8–29.0 — right in the real-data band
  (the noiseless custom-grid prompt correctly skips the SNR check).
- **Full two-stage incl. verification** (extract -> validate -> codegen -> Docker
  -> AST diff): PASSED, 19/19 fields verified, 2 codegen passes — the first pass
  was caught by the verifier and the per-field feedback fixed it. In the run
  before the subscript-resolver fix, verification correctly FAILED a
  sandbox-passing script — exactly the gap this stage was built to close.

## Slurm generation (`tools/_slurm.py`)

Unchanged: `write_job()` emits program + sbatch script, all site specifics in
`SlurmJobConfig`, never submits (no submit function exists); `check_sbatch()`
dry-runs via `sbatch --test-only` where available. Still untested on a real
cluster — I have no access. A single-node WSL 2 smoke test (`.sif` conversion,
unprivileged Apptainer, and an 8-task seed-alignment run) is recorded in
[SLURM_SMOKE_TEST.md](SLURM_SMOKE_TEST.md); that run does not substitute for a
real multi-node cluster test.

## Still pending from Michael / Lucca

- **Michael's 10–20 ground-truth prompts -> lenstronomy input dictionaries** (the
  seam is unchanged: `LensParameterSet` fixtures + `params_to_codegen_notes()`).
- **Lucca's exact SNR definition** — my estimator is calibrated to real Model_I
  images and models the recipe's noise, so another noise model needs its own
  calibration; and the ~18-vs-25 discrepancy above needs his input.
- **Genuinely still heuristic:** redshift guards, ellipticity bound, Sersic upper
  bound, halo/vortex mass rails (recipe fixes single values — only Lucca's
  population distributions can turn these into real ranges), deltaPix margins,
  and the SNR ceiling.
