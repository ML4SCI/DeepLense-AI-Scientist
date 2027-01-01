# tools/_param_validator.py
"""Deterministic physical-plausibility validator for extracted lens parameters.

This is a plain function, not an LLM: the two-stage design's whole point is
that this step is tractable and reproducible. Every range is configurable via
``ValidationRanges`` and every failure produces a specific, actionable message
that gets fed back to the extraction agent's retry.

Range provenance is cited per field below. Sources, strongest first:
  * "recipe <file>:<line>" — the ACTUAL values/draws in DeepLenseSim's code
    (the local mwt5345/DeepLenseSim checkout; lens.py + Model_*/sim_*.py).
  * "measured" — statistics measured on 900-2,400 real Model_I images from
    ~/GSoC/deeplense_data (generated with the unmodified recipe).
  * "lenstronomy 1.9.2" — introspected library facts (profile param_names,
    ObservationConfig band values; no Roman config exists in 1.9.2 — the
    available classes are Euclid, HST, LSST, DES, ZTF).
  * "Collett 2015 (LensPop)" — verified population statistics used as
    corroboration only (Euclid-discoverable lenses: theta_E ~ 0.66 +/- 0.40").
  * "heuristic" — still a guess; needs Lucca's distributions. OM10 redshift
    medians could not be verified precisely, so redshift guards stay heuristic.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass, field
from functools import partial

from dlens.schemas._lens_params import LensParameterSet, ParamValidationResult

# Per-profile parameter names, introspected from lenstronomy 1.9.2
# (LensModel(...).lens_model.func_list[n].param_names). Extend as profiles are
# added to the extraction prompt.
PROFILE_PARAMS: dict[str, list[str]] = {
    # lens mass profiles
    "SIE": ["theta_E", "e1", "e2", "center_x", "center_y"],
    "SIS": ["theta_E", "center_x", "center_y"],
    "EPL": ["theta_E", "gamma", "e1", "e2", "center_x", "center_y"],
    "SHEAR": ["gamma1", "gamma2", "ra_0", "dec_0"],
    "NFW": ["Rs", "alpha_Rs", "center_x", "center_y"],
    # source light profiles
    "SERSIC": ["amp", "R_sersic", "n_sersic", "center_x", "center_y"],
    "SERSIC_ELLIPSE": ["amp", "R_sersic", "n_sersic", "e1", "e2", "center_x", "center_y"],
    "GAUSSIAN": ["amp", "sigma", "center_x", "center_y"],
}

# The arguments each profile's lenstronomy ``function`` takes without a default
# (introspected from 1.9.2; identical in 1.14.2). Leaving one out makes
# lenstronomy raise a TypeError at render time. The remaining names (centres,
# the shear origin) default to 0.
REQUIRED_PARAMS: dict[str, list[str]] = {
    "SIE": ["theta_E", "e1", "e2"],
    "SIS": ["theta_E"],
    "EPL": ["theta_E", "gamma", "e1", "e2"],
    "SHEAR": ["gamma1", "gamma2"],
    "NFW": ["Rs", "alpha_Rs"],
    "SERSIC": ["amp", "R_sersic", "n_sersic"],
    "SERSIC_ELLIPSE": ["amp", "R_sersic", "n_sersic", "e1", "e2"],
    "GAUSSIAN": ["amp", "sigma"],
}

# Which profiles each model list may use: LensModel rejects the light profiles and
# LightModel the lens profiles (lenstronomy raises a ValueError at construction).
COMPONENT_PROFILES: dict[str, list[str]] = {
    "lens": ["SIE", "SIS", "EPL", "SHEAR", "NFW"],
    "source": ["SERSIC", "SERSIC_ELLIPSE", "GAUSSIAN"],
}

# Lens profiles that carry mass and can produce a strong lens on their own.
# SHEAR is the only lens profile that is not one: it is an external field.
MASS_PROFILES = ("SIE", "SIS", "EPL", "NFW")

# The psf_type values lenstronomy's PSF accepts; anything else raises a ValueError.
PSF_TYPES = ("GAUSSIAN", "PIXEL", "NONE")


@dataclass
class ValidationRanges:
    """Configurable bounds. Defaults cite their source; see module docstring
    for the provenance categories."""

    # heuristic guards: the recipe FIXES z_halo=0.5, z_gal=1.0
    # (recipe deeplense/lens.py:37 constructor defaults).
    z_lens_max: float = 5.0
    z_source_max: float = 10.0
    # DERIVED: the recipe's own mass_to_radius (recipe deeplense/lens.py:69-101)
    # maps the halo-mass rails below to theta_E at the recipe redshifts:
    # 1e10 -> 0.128", 1e12 -> 1.281" (canonical), 1e14 -> 12.8".
    # Corroboration: Collett 2015 (LensPop) Euclid-discoverable population has
    # theta_E ~ 0.66 +/- 0.40" — comfortably inside this band.
    theta_e_min: float = 0.12
    theta_e_max: float = 13.0
    # heuristic bound on |e| = sqrt(e1^2 + e2^2) (|e|<=0.5 keeps axis ratio
    # q>=1/3); the recipe fixes lens
    # (e1,e2)=(0.1,0) (recipe deeplense/lens.py:113) and source (-0.1,0.1)
    # (recipe deeplense/lens.py:196) — points, not a range.
    ellipticity_max: float = 0.5
    # floor = lenstronomy Sersic numerical validity (~0.36); upper heuristic.
    # The recipe fixes n_sersic=1 (recipe deeplense/lens.py:196).
    n_sersic_min: float = 0.36
    n_sersic_max: float = 8.0
    # guards around the recipe grids: 150 px (recipe deeplense/lens.py:231)
    # and 64 px (recipe deeplense/lens.py:295).
    numpix_min: int = 16
    numpix_max: int = 1024
    # guards spanning the recipe's 0.05"/px (recipe deeplense/lens.py:232) and
    # lenstronomy 1.9.2 ObservationConfig pixel scales: HST 0.08, Euclid 0.101,
    # LSST 0.2, DES 0.263 (introspected; margins heuristic).
    deltapix_min: float = 0.01
    deltapix_max: float = 0.5
    # heuristic rails around the FIXED recipe halo 1e12 M_sun
    # (recipe Model_I/sim_no_sub.py:13, same in cdm/axion and Model_II/III).
    halo_mass_min: float = 1e10
    halo_mass_max: float = 1e14
    # DERIVED exactly: the recipe draws axion mass 10**U(-24, -22) eV
    # (recipe Model_I/sim_axion.py:12).
    axion_mass_min: float = 1e-24
    axion_mass_max: float = 1e-22
    # heuristic rails around the FIXED recipe vortex 3e10 M_sun
    # (recipe Model_I/sim_axion.py:17).
    vortex_mass_min: float = 1e9
    vortex_mass_max: float = 1e12
    # MEASURED: peak SNR of 900 real Model_I images: median 18.1,
    # IQR [16.3, 20.1], p5 14.8, p95 22.0. snr_min = p5 rounded down (the
    # recipe's own lowest-exposure draws sit exactly there); snr_max is a
    # heuristic runaway-amp guard (~3x measured p95). Note: real recipe images
    # score ~18, slightly BELOW the nominal "SNR ~25" from the meeting.
    snr_min: float = 14.0
    snr_max: float = 60.0
    # MEASURED calibration: how far the brightest pixel of a noisy image sits
    # above the noiseless peak, in units of that pixel's noise. 1.35 makes
    # canonical recipe parameters reproduce the measured median (18.1); the
    # recipe's draws of exposure 10**U(3,3.5) and source centre U(-0.35,0.35)
    # then predict p5/p95 [14.7, 21.7] vs measured [14.8, 22.0].
    snr_noise_excess: float = 1.35
    # heuristic: how far a source's light is taken to reach from its centre, in units
    # of its size (R_sersic or sigma); the PSF fwhm is added on top.
    source_margin_sizes: float = 3.0
    # heuristic: the check traces an elliptical lens as a round one, so the margin grows by
    # this factor times |e| times the lens's deflection. 1.0 rejects no visible render in
    # the calibration (docs/PARAMETER_EXTRACTION.md).
    source_margin_ellipticity: float = 1.0
    # heuristic: a source further from a single SIE or SIS than theta_E plus this many source
    # sizes (R_sersic or sigma) gets a note that it is probably not strongly lensed.
    single_image_margin_sizes: float = 1.0
    profile_params: dict[str, list[str]] = field(default_factory=lambda: PROFILE_PARAMS)
    required_params: dict[str, list[str]] = field(default_factory=lambda: REQUIRED_PARAMS)
    component_profiles: dict[str, list[str]] = field(default_factory=lambda: COMPONENT_PROFILES)


_FWHM_TO_SIGMA = 1.0 / (2.0 * math.sqrt(2.0 * math.log(2.0)))
_MAX_STRETCH = 1e4  # cap on each magnification factor, e.g. for a source right behind the lens
_SERSIC_CORE = 1e-3  # arcsec; lenstronomy 1.9.2's LightModel flattens Sersic profiles inside it
_NODES = 400
_FIELD_NODES = 64  # grid steps per axis for the source-in-field check
_BISECTIONS = 64  # fixed step count, enough to reach float precision in the lens equation


def _i0e(z: float) -> float:
    """exp(-z) * I0(z) for z >= 0 (Abramowitz & Stegun 9.8.1-9.8.2, rel. error < 3e-7)."""
    t = z / 3.75
    if t <= 1.0:
        t2 = t * t
        return math.exp(-z) * (1.0 + t2 * (3.5156229 + t2 * (3.0899424 + t2 * (1.2067492 + t2 * (
            0.2659732 + t2 * (0.0360768 + t2 * 0.0045813))))))
    poly = 0.00392377
    for c in (-0.01647633, 0.02635537, -0.02057706, 0.00916281, -0.00157565,
              0.00225319, 0.01328592, 0.39894228):
        poly = c + poly / t
    return poly / math.sqrt(z)


def _blurred_centre(profile, sigma_r: float, sigma_t: float) -> float:
    """Centre value of a circular profile convolved with a Gaussian of widths sigma_r >= sigma_t.

    That is the mean of profile(|X|) for X ~ N(0, diag(sigma_r^2, sigma_t^2)), whose
    radius has density r / (sigma_r sigma_t) exp(-r^2 / 2 sigma_r^2) i0e(k r^2) with
    k = (1/sigma_t^2 - 1/sigma_r^2) / 4. Integrated on a log grid, so a high-n
    Sersic cusp is resolved.
    """
    k = (1.0 / sigma_t**2 - 1.0 / sigma_r**2) / 4.0
    lo, hi = math.log(1e-6 * sigma_t), math.log(10.0 * sigma_r)
    step = (hi - lo) / (_NODES - 1)
    total = 0.0
    for i in range(_NODES):
        r = math.exp(lo + i * step)
        density = r / (sigma_r * sigma_t) * math.exp(-r * r / (2.0 * sigma_r**2)) * _i0e(k * r * r)
        total += (0.5 if i in (0, _NODES - 1) else 1.0) * profile(r) * density * r
    return total * step


def _outer_radius(deflection: Callable[[float], float], beta: float, lo: float, hi: float) -> float:
    """Largest radius in ``[lo, hi]`` with theta - deflection(theta) <= beta, by bisection.

    That is the outer image of a source at offset ``beta``; ``beta = 0`` gives the
    Einstein radius. The left side must grow over the interval, which holds outside the
    Einstein radius of any lens whose density falls outwards. Returns ``lo`` or ``hi``
    when the crossing lies beyond that end. The midpoint is geometric, so the precision
    is relative however far apart the ends are.
    """
    for _ in range(_BISECTIONS):
        mid = math.sqrt(lo) * math.sqrt(hi)
        if mid - deflection(mid) <= beta:
            lo = mid
        else:
            hi = mid
    return lo


def _nfw_einstein_radius(rs: float, alpha_rs: float) -> float:
    """Einstein radius of an NFW lens: the positive root of alpha(theta) = theta.

    Every NFW has one, but for alpha_Rs below about 0.044 Rs it is under 1e-6 Rs, where
    ``_nfw_deflection`` stops following the profile; that returns 0.0. theta = 0 also
    solves the equation, so the search starts above it.
    """
    def deflection(theta: float) -> float:
        return _nfw_deflection(theta, rs, alpha_rs)

    lo = 1e-6 * rs
    if deflection(lo) <= lo:
        return 0.0
    return _outer_radius(deflection, 0.0, lo, 1.02 * alpha_rs)  # the deflection peaks just above alpha_Rs


def _image_stretch(params: LensParameterSet, src: dict[str, float], sigma: float) -> tuple[float, float]:
    """Tangential and radial magnification of the source centre's outer image.

    Uses only the lens with the largest Einstein radius (on a tie, the one closest to the
    source), as a round lens; the order of the lenses doesn't matter. An SIE or SIS has
    mu_t = 1 + theta_E / beta and mu_r = 1. For an EPL or NFW, the outer image solves
    theta - alpha(theta) = beta, and mu_t = theta / beta, mu_r = 1 / (1 - d alpha / d theta).
    An EPL slope outside 1 to 3 counts as an SIS, and an NFW without a positive Rs and
    alpha_Rs doesn't count. Both factors are capped at ``_MAX_STRETCH``.

    They hold at a point, which is too much near the centre of an NFW weaker than the blur
    of width ``sigma``, alpha(sigma) < sigma. For such an NFW, both are limited to the mean
    stretch of the blur itself, sigma / (sigma - alpha(sigma)).
    """
    lenses = []
    for i, kw in enumerate(params.kwargs_lens):
        name = params.lens_model_list[i] if i < len(params.lens_model_list) else ""
        theta_e, deflection = kw.get("theta_E", 0.0), None
        if name == "NFW" and kw.get("Rs", 0.0) > 0 and kw.get("alpha_Rs", 0.0) > 0:
            theta_e = _nfw_einstein_radius(kw["Rs"], kw["alpha_Rs"])
            deflection = partial(_nfw_deflection, rs=kw["Rs"], alpha_rs=kw["alpha_Rs"])
        elif not theta_e > 0:
            continue
        elif name == "EPL" and 1.0 <= kw.get("gamma", 2.0) <= 3.0:
            deflection = partial(_epl_deflection, theta_e=theta_e, slope=kw.get("gamma", 2.0))
        beta = math.hypot(src.get("center_x", 0.0) - kw.get("center_x", 0.0),
                          src.get("center_y", 0.0) - kw.get("center_y", 0.0))
        lenses.append((theta_e, beta, name, deflection))
    if not lenses:
        return 1.0, 1.0
    theta_e, beta, name, deflection = min(lenses, key=lambda lens: (-lens[0], lens[1]))
    if deflection is None:
        return (min(1.0 + theta_e / beta, _MAX_STRETCH) if beta > 0 else _MAX_STRETCH), 1.0
    # The image lies outside both theta_E and beta. Beyond this upper end mu_t is capped anyway.
    theta = _outer_radius(deflection, beta, max(theta_e, beta), theta_e + _MAX_STRETCH * beta)
    stretch_t = min(theta / beta, _MAX_STRETCH) if beta > 0 else _MAX_STRETCH
    stretch_r = 1.0
    if theta > 0:  # 0 right behind an NFW whose Einstein radius is too small to resolve
        step = 1e-4 * theta
        gap = 1.0 - (deflection(theta + step) - deflection(theta - step)) / (2.0 * step)
        # mu_r <= mu_t holds for any density that falls outwards (d alpha / d theta <= alpha / theta),
        # so the last min() only removes rounding errors, at radii below about 1e-5 Rs.
        stretch_r = min(1.0 / gap if gap > 1.0 / _MAX_STRETCH else _MAX_STRETCH, stretch_t)
    if name == "NFW" and deflection(sigma) < sigma:
        limit = sigma / (sigma - deflection(sigma))
        return min(stretch_t, limit), min(stretch_r, limit)
    return stretch_t, stretch_r


def _source_profile(name: str, kw: dict[str, float]) -> Callable[[float], float] | None:
    """Surface brightness of a round source against the distance from its centre, before any blur.

    None when the profile isn't known or a parameter it needs is missing or not positive.
    """
    amp = kw.get("amp")
    if name in ("SERSIC", "SERSIC_ELLIPSE"):
        r_e, n = kw.get("R_sersic", 0.0), kw.get("n_sersic", 0.0)
        if amp is None or r_e <= 0 or n <= 0:
            return None
        b_n = max(1.9992 * n - 0.3271, 1e-5)  # lenstronomy 1.9.2's SersicUtil.b_n
        # amp is the brightness at R_sersic, rising toward amp * exp(b_n) at the centre.
        # (r / R_sersic)**(1/n) is taken in log space and capped, so a tiny R_sersic
        # cannot overflow; past the cap the profile is 0 anyway.
        return lambda r: amp * math.exp(-b_n * (math.exp(min(math.log(max(r, _SERSIC_CORE) / r_e) / n, 700.0))
                                                - 1.0))
    if name == "GAUSSIAN":
        s = kw.get("sigma", 0.0)
        if amp is None or s <= 0:
            return None

        def gaussian(r: float) -> float:
            fall = math.exp(-0.5 * (r / s) * (r / s))
            # amp is the total flux. Dividing by s twice keeps a tiny s * s from becoming 0.
            return amp / (2.0 * math.pi * s) / s * fall if fall > 0 else 0.0
        return gaussian
    return None


def _source_peak(params: LensParameterSet, name: str, kw: dict[str, float], sigma: float) -> float | None:
    """Surface brightness at the brightest pixel of one lensed source.

    The PSF and the pixel blur the profile by a Gaussian of width ``sigma``. In
    the source plane the lens divides that blur by its tangential stretch along
    the arc and by its radial stretch across it, so a stretched source keeps more
    of its central brightness.
    """
    stretch_t, stretch_r = _image_stretch(params, kw, sigma)
    sigma_t, sigma_r = sigma / stretch_t, sigma / stretch_r
    profile = _source_profile(name, kw)
    if profile is None:
        return None
    if name == "GAUSSIAN":
        # amp is the total flux; the blurred Gaussian's centre has a closed form.
        amp, s = kw["amp"], kw["sigma"]
        return amp / (2.0 * math.pi * math.sqrt((s * s + sigma_r * sigma_r) * (s * s + sigma_t * sigma_t)))
    return _blurred_centre(profile, sigma_r, sigma_t)


def _combined_peak(sources: list[tuple[str, dict[str, float]]], peaks: list[float]) -> float:
    """Surface brightness at the brightest pixel of several sources, given each one's own peak.

    Lensing keeps surface brightness, so the light of all sources adds up in the source
    plane. At each source's centre this takes that source's peak plus the profile of every
    other source at that distance, which is at most that source's own (blurred) peak, and
    returns the largest sum. Sources on top of each other add up fully, and sources far
    apart don't add. Elliptical sources count as round, and a brightest point between two
    centres is missed.
    """
    sums = []
    for i, (_, here) in enumerate(sources):
        total = peaks[i]
        for j, (name, kw) in enumerate(sources):
            if j != i:
                distance = math.hypot(here.get("center_x", 0.0) - kw.get("center_x", 0.0),
                                      here.get("center_y", 0.0) - kw.get("center_y", 0.0))
                total += min(_source_profile(name, kw)(distance), peaks[j])
        sums.append(total)
    return max(sums)


def _snr_inputs_valid(params: LensParameterSet, r: ValidationRanges) -> bool:
    """The SNR estimate needs every source shape to have passed its own check."""
    for name, kw in zip(params.source_model_list, params.kwargs_source):
        if name in ("SERSIC", "SERSIC_ELLIPSE"):
            if not r.n_sersic_min <= kw.get("n_sersic", 0.0) <= r.n_sersic_max or kw.get("R_sersic", 0.0) <= 0:
                return False
        elif name == "GAUSSIAN" and kw.get("sigma", 0.0) <= 0:
            return False
    return True


def _estimate_snr(params: LensParameterSet, noise_excess: float,
                  in_view: list[bool] | None = None) -> float | None:
    """Peak SNR of the lensed image, on the scale real Model_I images were measured on.

    Signal: the brightest source pixel, from each source profile's centre blurred by
    the PSF and the pixel (``_source_peak``); several sources add up where they
    overlap (``_combined_peak``). Noise: DeepLenseSim's recipe, which
    adds Poisson and Gaussian background noise to the model and then draws Poisson
    counts, clipping the background at zero. The measured SNR is
    (brightest pixel - background mean) / sqrt(brightest pixel + background variance).
    With a background sigma of sb counts, a pixel of P counts has variance
    2 P + sb^2 (Poisson noise is added twice) and the brightest pixel sits
    ``noise_excess`` of that noise above the peak; the clipped background has mean
    sb / sqrt(2 pi) and variance sb / sqrt(2 pi) + sb^2 (pi - 1) / (2 pi).

    With several sources, only those whose light falls inside the image count
    (``in_view``, from ``_source_in_field``). There is no estimate when that isn't
    known, when none is in view, or when one in view has no peak of its own.

    Definition history, for honesty: v1 was peak-pixel WITHOUT any lensing term
    (under-predicted ~6x — every live extraction failed); v2 switched to
    aperture-integrated (self-consistent but placed real images at ~305, nowhere
    near the nominal 25 — wrong definition family); v3 was amp * deltaPix^2 *
    exposure * 5.9, which matched real images, but 5.9 is mostly the n = 1 Sersic's
    centre-to-R_sersic ratio exp(b_1) = 5.3, so it misjudged every other Sersic
    index: its peak was 2-3x too bright below n = 1 and ~3x too faint above n = 2.
    """
    sources = list(zip(params.source_model_list, params.kwargs_source))
    if len(params.kwargs_source) > 1:
        if in_view is None or len(params.source_model_list) != len(params.kwargs_source):
            return None
        sources = [source for source, visible in zip(sources, in_view) if visible]
    data = params.kwargs_data
    if data.exposure_time is None or data.background_rms is None:
        return None
    if data.exposure_time <= 0 or data.background_rms <= 0 or data.deltaPix <= 0:
        return None  # covered by their own checks
    psf = params.kwargs_psf
    fwhm = psf.fwhm if psf.psf_type != "NONE" and psf.fwhm and psf.fwhm > 0 else 0.0
    sigma = math.sqrt((fwhm * _FWHM_TO_SIGMA) ** 2 + data.deltaPix**2 / 12.0)
    peaks = [_source_peak(params, name, kw, sigma) for name, kw in sources]
    if not peaks or any(p is None for p in peaks):
        return None
    peak = max(0.0, _combined_peak(sources, peaks)) * data.deltaPix**2 * data.exposure_time  # amp <= 0: no signal
    sb = data.background_rms * data.exposure_time
    top = peak + noise_excess * math.sqrt(2.0 * peak + sb * sb)
    bkg_mean = sb / math.sqrt(2.0 * math.pi)
    bkg_var = bkg_mean + sb * sb * (math.pi - 1.0) / (2.0 * math.pi)
    return (top - bkg_mean) / math.sqrt(top + bkg_var)


def _nfw_deflection(r: float, rs: float, alpha_rs: float) -> float:
    """Deflection (arcsec) of an NFW lens at radius r > 0, scaled to ``alpha_rs`` at ``rs``."""
    def shape(x: float) -> float:
        if x < 1:
            return (math.log(x / 2.0) + math.acosh(1.0 / x) / math.sqrt(1.0 - x * x)) / x
        if x > 1:
            return (math.log(x / 2.0) + math.acos(1.0 / x) / math.sqrt(x * x - 1.0)) / x
        return 1.0 - math.log(2.0)
    return alpha_rs * shape(max(r / rs, 1e-6)) / shape(1.0)


def _epl_deflection(r: float, theta_e: float, slope: float) -> float:
    """Deflection (arcsec) of a round EPL lens at radius r: theta_E * (r / theta_E)^(2 - slope).

    Slope 2 is the SIS. Meant for slopes 1 to 3: ``_source_in_field`` does not trace others,
    and an extreme one would overflow.
    """
    return theta_e * max(r / theta_e, 1e-6) ** (2.0 - slope)


def _source_in_field(params: LensParameterSet, src: dict[str, float], half: float,
                     margin: float, r: ValidationRanges) -> bool:
    """Whether the lensed source can put light in the image, the square ``[-half, half]^2``.

    Traces a grid of image positions x back to the source plane, beta = x - alpha(x),
    and asks whether one lands within ``margin`` (the source's own extent plus the
    PSF) of the source centre. A lens with a theta_E is traced as a round power law
    (an SIS unless it is an EPL with another slope); NFW and SHEAR use their own
    formulas. An EPL slope outside 1 to 3 is not traced, and the source counts as in view.
    The ellipticity this leaves out shifts beta by about |e| times the
    deflection, so the margin grows with that (``source_margin_ellipticity`` in
    ``ValidationRanges``) and the check errs toward passing.
    """
    sx, sy = src.get("center_x", 0.0), src.get("center_y", 0.0)
    lenses, nfws, shears = [], [], []
    reach = 0.0  # no image lies further than this from the source
    for name, kw in zip(params.lens_model_list, params.kwargs_lens):
        theta_e = kw.get("theta_E", 0.0)
        if theta_e > 0:
            slope = kw.get("gamma", 2.0) if name == "EPL" else 2.0
            if not 1.0 <= slope <= 3.0:
                return True  # not traced: err toward passing
            cx, cy = kw.get("center_x", 0.0), kw.get("center_y", 0.0)
            tolerance = r.source_margin_ellipticity * math.hypot(kw.get("e1", 0.0), kw.get("e2", 0.0))
            lenses.append((theta_e, slope, tolerance, cx, cy))
            if slope > 2.0:
                reach = math.inf  # the deflection has no upper bound near the centre
            else:
                corner = max(math.hypot(half + abs(cx), half + abs(cy)), theta_e)
                reach += (1.0 + tolerance) * _epl_deflection(corner, theta_e, slope)
        elif name == "NFW" and kw.get("Rs", 0.0) > 0:
            nfws.append((kw["Rs"], kw.get("alpha_Rs", 0.0), kw.get("center_x", 0.0), kw.get("center_y", 0.0)))
            reach += 1.02 * abs(kw.get("alpha_Rs", 0.0))  # the NFW deflection peaks just above alpha_Rs
        elif name == "SHEAR":
            g1, g2 = kw.get("gamma1", 0.0), kw.get("gamma2", 0.0)
            ra_0, dec_0 = kw.get("ra_0", 0.0), kw.get("dec_0", 0.0)
            shears.append((g1, g2, ra_0, dec_0))
            reach += math.hypot(g1, g2) * math.hypot(half + abs(ra_0), half + abs(dec_0))
    reach += margin
    x_lo, x_hi = max(-half, sx - reach), min(half, sx + reach)
    y_lo, y_hi = max(-half, sy - reach), min(half, sy + reach)
    if x_lo > x_hi or y_lo > y_hi:
        return False
    dx, dy = (x_hi - x_lo) / _FIELD_NODES, (y_hi - y_lo) / _FIELD_NODES
    near = margin + math.hypot(dx, dy)  # a match may fall between grid points
    for i in range(_FIELD_NODES + 1):
        for j in range(_FIELD_NODES + 1):
            x, y = x_lo + i * dx, y_lo + j * dy
            bx, by, slack = x, y, near
            for theta_e, slope, tolerance, cx, cy in lenses:
                dist = math.hypot(x - cx, y - cy)
                # On the centre itself the direction is undefined, but not the size.
                ux, uy = ((x - cx) / dist, (y - cy) / dist) if dist > 0 else (1.0, 0.0)
                alpha = _epl_deflection(dist, theta_e, slope)
                bx -= alpha * ux
                by -= alpha * uy
                slack += tolerance * _epl_deflection(max(dist, theta_e), theta_e, slope)
            for rs, alpha_rs, cx, cy in nfws:
                dist = math.hypot(x - cx, y - cy)
                if dist > 0:
                    alpha = _nfw_deflection(dist, rs, alpha_rs)
                    bx -= alpha * (x - cx) / dist
                    by -= alpha * (y - cy) / dist
            for g1, g2, ra_0, dec_0 in shears:
                bx -= g1 * (x - ra_0) + g2 * (y - dec_0)
                by -= g2 * (x - ra_0) - g1 * (y - dec_0)
            if math.hypot(bx - sx, by - sy) <= slack:
                return True
    return False


def _single_image_note(params: LensParameterSet, margin_sizes: float) -> str | None:
    """A note when no source is close enough to the lens for a second image, else None.

    Covers exactly one SIE or SIS, with or without SHEAR. Other lens lists get no note:
    the rule is unreliable for two lenses, an NFW has no theta_E, and an EPL steeper than
    slope 2 always has a second, very faint image.
    """
    if (len(params.lens_model_list) != len(params.kwargs_lens)
            or len(params.source_model_list) != len(params.kwargs_source)):
        return None
    lenses = [(name, kw) for name, kw in zip(params.lens_model_list, params.kwargs_lens) if name != "SHEAR"]
    if len(lenses) != 1 or lenses[0][0] not in ("SIE", "SIS"):
        return None
    lens = lenses[0][1]
    theta_e = lens.get("theta_E", 0.0)
    if not params.kwargs_source or not theta_e > 0:
        return None
    sources = []
    for i, (name, kw) in enumerate(zip(params.source_model_list, params.kwargs_source)):
        size_key = "sigma" if name == "GAUSSIAN" else "R_sersic"
        size = kw.get(size_key, 0.0)
        dist = math.hypot(kw.get("center_x", 0.0) - lens.get("center_x", 0.0),
                          kw.get("center_y", 0.0) - lens.get("center_y", 0.0))
        if not size > 0 or not dist > theta_e + margin_sizes * size:
            return None
        sources.append(f"kwargs_source[{i}] is {dist:.3g} arcsec from the lens ({size_key} = {size:.3g} arcsec)")
    return (f"Probably not strongly lensed: {', '.join(sources)}, further than theta_E = {theta_e:.3g} arcsec "
            f"plus {margin_sizes:g} x the source size. The image will probably show a single image of "
            f"{'the' if len(sources) == 1 else 'each'} source, without an arc or a counter-image.")


def _non_finite_fields(params: LensParameterSet) -> list[str]:
    """The numeric fields holding inf or NaN, which pydantic accepts for floats."""
    values = [("z_lens", params.z_lens), ("z_source", params.z_source)]
    for label, kws in (("kwargs_lens", params.kwargs_lens), ("kwargs_source", params.kwargs_source)):
        values += [(f"{label}[{i}].{k}", v) for i, kw in enumerate(kws) for k, v in kw.items()]
    data, psf = params.kwargs_data, params.kwargs_psf
    values += [(f"kwargs_data.{k}", getattr(data, k)) for k in ("deltaPix", "exposure_time", "background_rms")]
    values += [(f"kwargs_psf.{k}", getattr(psf, k)) for k in ("fwhm", "pixel_size")]
    values += [(k, getattr(params, k)) for k in ("halo_mass", "axion_mass", "vortex_mass")]
    return [name for name, v in values if v is not None and not math.isfinite(v)]


def validate_parameters(
    params: LensParameterSet, ranges: ValidationRanges | None = None
) -> ParamValidationResult:
    """Run every computable check; omit (rather than fail) uncomputable ones."""
    r = ranges or ValidationRanges()
    checks: dict[str, bool] = {}
    messages: list[str] = []
    notes: list[str] = []

    def fail(name: str, msg: str) -> None:
        checks[name] = False
        messages.append(msg)

    def ok(name: str) -> None:
        # Never overwrite an earlier failure on the same check (e.g. multi-source Sersic loop).
        checks.setdefault(name, True)

    # --- every number finite -------------------------------------------------
    # No range check below bounds a centre or an amplitude, and NaN slips past
    # every comparison, so inf and NaN are rejected up front.
    non_finite = _non_finite_fields(params)
    if non_finite:
        fail("finite_values", f"{', '.join(non_finite)} must be finite (got inf or NaN).")
    else:
        ok("finite_values")

    # --- redshifts ---------------------------------------------------------
    if 0 < params.z_lens < r.z_lens_max:
        ok("z_lens_range")
    else:
        fail("z_lens_range", f"z_lens={params.z_lens} outside (0, {r.z_lens_max}); "
             "typical DeepLense lenses sit near z=0.5.")
    if 0 < params.z_source < r.z_source_max:
        ok("z_source_range")
    else:
        fail("z_source_range", f"z_source={params.z_source} outside (0, {r.z_source_max}); "
             "typical DeepLense sources sit near z=1.0.")
    if params.z_lens < params.z_source:
        ok("redshift_order")
    else:
        fail("redshift_order", f"z_lens={params.z_lens} must be strictly less than "
             f"z_source={params.z_source} — the source must sit behind the lens.")

    # --- model list / kwargs pairing and profile keys ----------------------
    for label, models, kwargs in (
        ("lens", params.lens_model_list, params.kwargs_lens),
        ("source", params.source_model_list, params.kwargs_source),
    ):
        if len(models) == len(kwargs) and len(models) > 0:
            ok(f"{label}_pairing")
        else:
            fail(f"{label}_pairing",
                 f"{label}_model_list has {len(models)} profiles but kwargs_{label} has "
                 f"{len(kwargs)} dicts — lenstronomy pairs them positionally, one dict "
                 "per profile.")
            continue
        other = "source" if label == "lens" else "lens"
        allowed = [p for p in r.component_profiles[label] if p in r.profile_params]
        for i, (name, kw) in enumerate(zip(models, kwargs)):
            if name not in allowed:
                where = (f" '{name}' is a {other} profile."
                         if name in r.component_profiles[other] else "")
                fail(f"{label}_profile_{i}_known",
                     f"Unknown {label} profile '{name}' — supported (1.9.2-verified): "
                     f"{allowed}.{where}")
                continue
            known = r.profile_params[name]
            unknown_keys = sorted(set(kw) - set(known))
            required = r.required_params.get(name, [])
            missing_keys = [k for k in required if k not in kw]
            if unknown_keys:
                fail(f"{label}_profile_{i}_keys",
                     f"{name} kwargs contain unknown key(s) {unknown_keys}; 1.9.2 "
                     f"accepts exactly {known}. Check for version-blended names.")
            if missing_keys:
                fail(f"{label}_profile_{i}_keys",
                     f"{name} kwargs are missing required key(s) {missing_keys}; "
                     f"lenstronomy needs {required} and defaults the rest to 0.")
            if not unknown_keys and not missing_keys:
                ok(f"{label}_profile_{i}_keys")

    # --- Einstein radius ----------------------------------------------------
    # Every lens profile with a theta_E is checked; any one out of range fails.
    thetas = [(i, kw["theta_E"]) for i, kw in enumerate(params.kwargs_lens) if "theta_E" in kw]
    bad_thetas = [(i, t) for i, t in thetas if not r.theta_e_min <= t <= r.theta_e_max]
    for i, t in bad_thetas:
        fail("einstein_radius",
             f"kwargs_lens[{i}] theta_E={t} arcsec outside [{r.theta_e_min}, {r.theta_e_max}]; "
             "galaxy-scale lenses are typically ~0.5–3 arcsec (canonical DeepLense "
             "configuration is ~1 arcsec).")
    if thetas and not bad_thetas:
        ok("einstein_radius")

    # --- ellipticity (lens + source e1/e2) ----------------------------------
    # The axis ratio is q = (1 - |e|) / (1 + |e|) with |e| = sqrt(e1^2 + e2^2);
    # e1 and e2 also carry the position angle. Bounding |e| rather than each
    # component keeps the check independent of how the profile is rotated.
    e_bad = []
    e_degenerate = []
    for name, kws in (("lens", params.kwargs_lens), ("source", params.kwargs_source)):
        for i, kw in enumerate(kws):
            if "e1" not in kw and "e2" not in kw:
                continue
            e1, e2 = kw.get("e1", 0.0), kw.get("e2", 0.0)
            mag = math.hypot(e1, e2)
            if mag >= 1:
                e_degenerate.append((name, i, mag))
            elif mag > r.ellipticity_max:
                e_bad.append((name, i, e1, e2, mag))
    if any("e1" in kw or "e2" in kw for kw in params.kwargs_lens + params.kwargs_source):
        if e_bad:
            name, i, e1, e2, mag = e_bad[0]
            q = (1.0 - mag) / (1.0 + mag)
            fail("ellipticity",
                 f"kwargs_{name}[{i}] e1={e1}, e2={e2} has |e| = sqrt(e1^2 + e2^2) = "
                 f"{mag:.3g} > {r.ellipticity_max} (axis ratio q = {q:.2f} would be "
                 "extreme); use param_util.phi_q2_ellipticity with q>~1/3.")
        if e_degenerate:
            name, i, mag = e_degenerate[0]
            fail("ellipticity",
                 f"kwargs_{name}[{i}] has sqrt(e1^2 + e2^2) = {mag:.3g} >= 1, which has no "
                 "positive axis ratio; use param_util.phi_q2_ellipticity with q>~1/3.")
        if not e_bad and not e_degenerate:
            ok("ellipticity")

    # --- external shear (SHEAR gamma1/gamma2) --------------------------------
    # External shear alone maps the lens plane with the Jacobian
    # [[1 - gamma1, -gamma2], [-gamma2, 1 + gamma1]], so det = 1 - |gamma|^2 with
    # |gamma| = sqrt(gamma1^2 + gamma2^2). At |gamma| >= 1 the determinant is zero
    # or negative everywhere away from the main lens: the whole field would be
    # infinitely magnified or parity-flipped, which no real lens does. As with
    # |e|, bounding |gamma| keeps the check independent of the shear angle.
    shears = [(i, kw.get("gamma1", 0.0), kw.get("gamma2", 0.0))
              for i, (name, kw) in enumerate(zip(params.lens_model_list, params.kwargs_lens))
              if name == "SHEAR"]
    degenerate_shears = [(i, g1, g2, math.hypot(g1, g2)) for i, g1, g2 in shears
                         if math.hypot(g1, g2) >= 1]
    if degenerate_shears:
        i, g1, g2, mag = degenerate_shears[0]
        fail("shear",
             f"kwargs_lens[{i}] SHEAR gamma1={g1}, gamma2={g2} has |gamma| = "
             f"sqrt(gamma1^2 + gamma2^2) = {mag:.3g} >= 1, which makes det A = "
             "1 - |gamma|^2 <= 0 across the whole field (no physical lens does "
             "this); keep |gamma| below 1.")
    elif shears:
        ok("shear")

    # --- at least one mass profile --------------------------------------------
    # SHEAR only distorts the field around a lens; it has no mass of its own, so
    # it cannot produce a strong lens or an Einstein radius. A lens list made only
    # of SHEAR would otherwise pass, because the Einstein-radius check is skipped
    # when no profile carries theta_E. NFW counts as a mass profile even though
    # it is parameterised by Rs / alpha_Rs rather than theta_E.
    if params.lens_model_list:
        if any(name in MASS_PROFILES for name in params.lens_model_list):
            ok("lens_mass_profile")
        else:
            fail("lens_mass_profile",
                 f"lens_model_list {params.lens_model_list} has no mass profile; external "
                 f"SHEAR alone cannot produce a strong lens. Add one of {list(MASS_PROFILES)}.")

    # --- source light inside the image ----------------------------------------------
    # lenstronomy centres the numPix x numPix grid on (0, 0), so the image spans
    # [-half, half] arcsec in both axes. The checks above never compare a centre or
    # theta_E with that span, and the SNR estimate assumes the brightest source
    # pixel is in the image, so a source whose lensed light lands outside it would
    # pass with a normal SNR while the rendered image held only noise.
    # This does not depend on the SNR estimate, which is skipped for noiseless sets.
    # One source in view is enough to fill the image; with several, the estimate
    # leaves out those that are not in view.
    grid, psf_block = params.kwargs_data, params.kwargs_psf
    sources = list(zip(params.source_model_list, params.kwargs_source))
    grid_ok = (r.numpix_min <= grid.numPix <= r.numpix_max
               and r.deltapix_min <= grid.deltaPix <= r.deltapix_max)  # else its own check fails
    in_view: list[bool] | None = None  # not known
    if not non_finite and sources and grid_ok:
        half = grid.numPix * grid.deltaPix / 2.0
        blur = max(psf_block.fwhm or 0.0, 0.0) if psf_block.psf_type != "NONE" else 0.0
        in_view = [
            _source_in_field(
                params, kw, half,
                r.source_margin_sizes * max(kw.get("sigma" if name == "GAUSSIAN" else "R_sersic", 0.0), 0.0)
                + blur, r)
            for name, kw in sources
        ]
        if any(in_view):
            ok("source_in_field")
        else:
            where = ", ".join(
                f"kwargs_source[{i}] at ({kw.get('center_x', 0.0):g}, {kw.get('center_y', 0.0):g})"
                for i, (_, kw) in enumerate(sources))
            fail("source_in_field",
                 f"No lensed source light falls inside the image: {where}. The image is centred on "
                 f"(0, 0) and its half-width is numPix * deltaPix / 2 = {half:.3g} arcsec, so the "
                 "render would hold only noise. Keep the lens and source centres (arcsec) and "
                 "theta_E within that half-width, or enlarge the field.")

    # --- strong lensing (a note, not a check) ----------------------------------
    # Skipped when the light misses the image: that render holds no image at all.
    if not non_finite and checks.get("source_in_field") is not False:
        note = _single_image_note(params, r.single_image_margin_sizes)
        if note is not None:
            notes.append(note)

    # --- Sersic index / radius ----------------------------------------------
    for kw in params.kwargs_source:
        if "n_sersic" in kw:
            n = kw["n_sersic"]
            if r.n_sersic_min <= n <= r.n_sersic_max:
                ok("sersic_index")
            else:
                fail("sersic_index",
                     f"n_sersic={n} outside [{r.n_sersic_min}, {r.n_sersic_max}] "
                     "(1 = exponential disk, 4 = de Vaucouleurs; below ~0.36 the "
                     "profile is numerically invalid in lenstronomy).")
        if "R_sersic" in kw:
            if kw["R_sersic"] > 0:
                ok("sersic_radius")
            else:
                fail("sersic_radius", f"R_sersic={kw['R_sersic']} must be positive (arcsec).")

    # --- Gaussian source width ------------------------------------------------
    gaussian_sigmas = [kw["sigma"] for name, kw in zip(params.source_model_list, params.kwargs_source)
                       if name == "GAUSSIAN" and "sigma" in kw]
    bad_sigmas = [s for s in gaussian_sigmas if not s > 0]
    if bad_sigmas:
        fail("gaussian_sigma", f"GAUSSIAN sigma={bad_sigmas[0]} must be positive (arcsec); "
             "a zero-width Gaussian is undefined.")
    elif gaussian_sigmas:
        ok("gaussian_sigma")

    # --- data / instrument block ---------------------------------------------
    data = params.kwargs_data
    if r.numpix_min <= data.numPix <= r.numpix_max:
        ok("numpix")
    else:
        fail("numpix", f"numPix={data.numPix} outside [{r.numpix_min}, {r.numpix_max}]; "
             "DeepLense recipes use 150 (Model_I) or 64 (Model_II/III).")
    if r.deltapix_min <= data.deltaPix <= r.deltapix_max:
        ok("deltapix")
    else:
        fail("deltapix", f"deltaPix={data.deltaPix} arcsec outside [{r.deltapix_min}, "
             f"{r.deltapix_max}]; e.g. Model_I uses 0.05, HST 0.08, Euclid 0.101.")
    if data.exposure_time is not None:
        if data.exposure_time > 0:
            ok("exposure_time")
        else:
            fail("exposure_time", f"exposure_time={data.exposure_time} must be positive "
                 "seconds (HST F160W: 5400; Euclid VIS: 565), or omit for noiseless.")
    if data.background_rms is not None:
        if data.background_rms > 0:
            ok("background_rms")
        else:
            fail("background_rms", f"background_rms={data.background_rms} must be positive, "
                 "or omit for noiseless.")

    # --- PSF ------------------------------------------------------------------
    psf = params.kwargs_psf
    if psf.psf_type == "PIXEL":
        fail("psf_kernel", "a PIXEL PSF needs kernel_point_source, which LensParameterSet cannot "
             "carry (lenstronomy raises a ValueError without one); use psf_type='GAUSSIAN' with fwhm.")
    if psf.psf_type in PSF_TYPES:
        ok("psf_type")
    else:
        fail("psf_type", f"psf_type={psf.psf_type!r} is not one of {list(PSF_TYPES)}; "
             "lenstronomy's PSF raises a ValueError for anything else.")
    if psf.psf_type == "GAUSSIAN":
        if psf.fwhm is not None and psf.fwhm > 0:
            ok("psf_fwhm")
        else:
            fail("psf_fwhm", f"GAUSSIAN PSF requires positive fwhm (got {psf.fwhm}); "
                 "1.9.2 has no 'sigma' argument.")
    if psf.pixel_size is not None:
        if abs(psf.pixel_size - data.deltaPix) < 1e-9:
            ok("psf_pixel_size")
        else:
            fail("psf_pixel_size", f"PSF pixel_size={psf.pixel_size} != grid "
                 f"deltaPix={data.deltaPix}; they must match.")

    # --- DeepLense-recipe masses ----------------------------------------------
    if params.halo_mass is not None:
        if r.halo_mass_min <= params.halo_mass <= r.halo_mass_max:
            ok("halo_mass")
        else:
            fail("halo_mass", f"halo_mass={params.halo_mass:g} M_sun outside "
                 f"[{r.halo_mass_min:g}, {r.halo_mass_max:g}]; canonical DeepLense "
                 "value is 1e12.")
    if params.axion_mass is not None:
        if r.axion_mass_min <= params.axion_mass <= r.axion_mass_max:
            ok("axion_mass")
        else:
            fail("axion_mass", f"axion_mass={params.axion_mass:g} eV outside "
                 f"[{r.axion_mass_min:g}, {r.axion_mass_max:g}] (DeepLenseSim range).")
    if params.vortex_mass is not None:
        if r.vortex_mass_min <= params.vortex_mass <= r.vortex_mass_max:
            ok("vortex_mass")
        else:
            fail("vortex_mass", f"vortex_mass={params.vortex_mass:g} M_sun outside "
                 f"[{r.vortex_mass_min:g}, {r.vortex_mass_max:g}]; canonical value 3e10.")

    # --- SNR in the real-data band (where computable) -----------------------------
    snr = None
    if not non_finite and _snr_inputs_valid(params, r):
        try:
            snr = _estimate_snr(params, r.snr_noise_excess, in_view)
        except OverflowError:
            fail("snr", "SNR estimation overflowed; reduce extreme PSF, grid, "
                 "source, exposure or background parameters.")
        except ZeroDivisionError:
            fail("snr", "SNR estimation divided by zero; increase extremely small "
                 "grid, source, exposure or background parameters.")
        if snr is not None and not math.isfinite(snr):
            fail("snr", "SNR estimation produced a non-finite result; reduce extreme "
                 "source, exposure or background parameters.")
            snr = None
    if snr is not None:
        if r.snr_min <= snr <= r.snr_max:
            ok("snr")
        elif snr < r.snr_min:
            fail("snr", f"estimated peak SNR {snr:.1f} < {r.snr_min:g} (real "
                 "DeepLenseSim Model_I images measure median 18, p5 15); raise "
                 "source amp roughly proportionally, increase exposure_time, or "
                 "lower background_rms.")
        else:
            fail("snr", f"estimated peak SNR {snr:.1f} > {r.snr_max:g} — "
                 "implausibly bright vs real DeepLenseSim images (p95 = 22); "
                 "the source amp is likely runaway. Lower it.")

    return ParamValidationResult(
        passed=all(checks.values()),
        checks=checks,
        messages=messages,
        snr_estimate=snr,
        notes=notes,
    )
