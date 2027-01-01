"""Two-stage path: parameter schema, deterministic validator, extraction agent,
and the extract -> validate -> codegen wiring — fully offline."""

from __future__ import annotations

import asyncio
import copy
import itertools
import json
import math
import sys

import pytest
from pydantic import ValidationError

from dlens.agents._param_extraction import ExtractedParameters, ParamExtractionAgent
from dlens.agents._scripted_codegen import make_scripted_codegen_model
from dlens.agents._scripted_param_extraction import (
    GOOD_PARAMS,
    OfflineSandbox,
    make_scripted_extraction_model,
    render_offline_program,
)
from dlens.agents._simulation_codegen import SimulationCodegenAgent
from dlens.agents._two_stage_codegen import TwoStageSimulationAgent, params_to_codegen_notes
from dlens.schemas._codegen import SimSpec
from dlens.schemas._lens_params import (
    InstrumentBlock,
    LensParameterSet,
    ParamValidationResult,
    PSFBlock,
    TwoStageResult,
)
from dlens.schemas._simulation import SubstructureType
from dlens.tools._param_validator import ValidationRanges, _epl_deflection, _nfw_deflection, validate_parameters
from dlens.tools._sandbox import LocalSandbox


def _params(**overrides) -> LensParameterSet:
    payload = copy.deepcopy(GOOD_PARAMS)
    payload.update(overrides)
    return LensParameterSet.model_validate(payload)


# --------------------------------------------------------------------------- #
# Validator: the valid case, then one test per failure class
# --------------------------------------------------------------------------- #


def test_validator_passes_canonical_params():
    res = validate_parameters(_params())
    assert res.passed, res.messages
    assert res.messages == []
    # Inside the real-data acceptance band (measured on real Model_I images).
    assert res.snr_estimate is not None and 14.0 <= res.snr_estimate <= 60.0


def test_validator_redshift_order():
    res = validate_parameters(_params(z_lens=1.5, z_source=1.0))
    assert not res.passed
    assert res.checks["redshift_order"] is False
    assert any("behind the lens" in m for m in res.messages)


def test_validator_einstein_radius():
    bad = copy.deepcopy(GOOD_PARAMS)
    bad["kwargs_lens"][0]["theta_E"] = 40.0
    res = validate_parameters(LensParameterSet.model_validate(bad))
    assert res.checks["einstein_radius"] is False
    assert any("theta_E=40.0" in m for m in res.messages)


def test_validator_ellipticity_bound():
    bad = copy.deepcopy(GOOD_PARAMS)
    bad["kwargs_lens"][0]["e1"] = 0.9
    res = validate_parameters(LensParameterSet.model_validate(bad))
    assert res.checks["ellipticity"] is False
    assert any("e1=0.9" in m for m in res.messages)


def test_validator_sersic_index():
    bad = copy.deepcopy(GOOD_PARAMS)
    bad["kwargs_source"][0]["n_sersic"] = 12.0
    res = validate_parameters(LensParameterSet.model_validate(bad))
    assert res.checks["sersic_index"] is False


def test_validator_later_valid_sersic_does_not_overwrite_failure():
    good = copy.deepcopy(GOOD_PARAMS["kwargs_source"][0])
    for field, bad_val, check_key in (
        ("n_sersic", 12.0, "sersic_index"),
        ("R_sersic", -0.5, "sersic_radius"),
    ):
        bad = {**good, field: bad_val}
        for sources in ([bad, good], [good, bad]):
            params = copy.deepcopy(GOOD_PARAMS)
            params["source_model_list"] = ["SERSIC_ELLIPSE", "SERSIC_ELLIPSE"]
            params["kwargs_source"] = copy.deepcopy(sources)
            res = validate_parameters(LensParameterSet.model_validate(params))
            assert res.passed is False
            assert res.checks[check_key] is False
            assert any(field in m for m in res.messages)


def test_validator_exposure_and_background():
    res = validate_parameters(
        _params(kwargs_data={"numPix": 64, "deltaPix": 0.08,
                             "exposure_time": -5.0, "background_rms": 0.0})
    )
    assert res.checks["exposure_time"] is False
    assert res.checks["background_rms"] is False


def test_validator_grid_sanity():
    res = validate_parameters(
        _params(kwargs_data={"numPix": 4, "deltaPix": 3.0,
                             "exposure_time": 5400.0, "background_rms": 0.01})
    )
    assert res.checks["numpix"] is False
    assert res.checks["deltapix"] is False


def test_validator_psf_checks():
    res = validate_parameters(
        _params(kwargs_psf={"psf_type": "GAUSSIAN", "fwhm": None, "pixel_size": 0.05})
    )
    assert res.checks["psf_fwhm"] is False
    assert res.checks["psf_pixel_size"] is False  # 0.05 != deltaPix 0.08
    assert any("no 'sigma'" in m for m in res.messages)


def test_validator_mass_ranges():
    res = validate_parameters(
        _params(halo_mass=1e16, axion_mass=1e-10, vortex_mass=1e6)
    )
    assert res.checks["halo_mass"] is False
    assert res.checks["axion_mass"] is False
    assert res.checks["vortex_mass"] is False


def test_validator_snr_band():
    dim = copy.deepcopy(GOOD_PARAMS)
    dim["kwargs_source"][0]["amp"] = 0.001
    res = validate_parameters(LensParameterSet.model_validate(dim))
    assert res.checks["snr"] is False
    assert res.snr_estimate is not None and res.snr_estimate < 14.0
    assert any("SNR" in m for m in res.messages)

    runaway = copy.deepcopy(GOOD_PARAMS)
    runaway["kwargs_source"][0]["amp"] = 1e5
    res = validate_parameters(LensParameterSet.model_validate(runaway))
    assert res.checks["snr"] is False
    assert res.snr_estimate is not None and res.snr_estimate > 60.0
    assert any("runaway" in m for m in res.messages)


@pytest.mark.parametrize("block,field", [
    ("kwargs_psf", "fwhm"),
    ("kwargs_data", "deltaPix"),
])
def test_validator_snr_overflow_returns_failed_result(block, field):
    bad = copy.deepcopy(GOOD_PARAMS)
    bad[block][field] = 1e200
    res = validate_parameters(LensParameterSet.model_validate(bad))
    assert res.passed is False
    assert res.checks["snr"] is False
    assert res.snr_estimate is None
    assert any("SNR estimation overflowed" in msg for msg in res.messages)


@pytest.mark.parametrize("changes", [
    # deltaPix**2 underflows, so the blur width that _blurred_centre divides by is 0.
    pytest.param({"kwargs_psf": {"psf_type": "NONE"}, "kwargs_data": {"deltaPix": 1e-170}},
                 id="psf-none-pixel-scale-underflow"),
    # The peak and the background both reach 0, so the SNR's noise term is 0.
    pytest.param({"kwargs_data": {"exposure_time": 5e-324}, "kwargs_source": {"R_sersic": 5e-324}},
                 id="exposure-and-source-radius-underflow"),
    pytest.param({"kwargs_data": {"exposure_time": 1e-170, "background_rms": 1e-170},
                  "kwargs_source": {"amp": 0.0}},
                 id="zero-amplitude-background-underflow"),
])
def test_validator_snr_division_by_zero_returns_failed_result(changes):
    bad = copy.deepcopy(GOOD_PARAMS)
    for block, values in changes.items():
        target = bad[block][0] if block == "kwargs_source" else bad[block]
        target.update(values)
    res = validate_parameters(LensParameterSet.model_validate(bad))
    assert res.passed is False
    assert res.checks["snr"] is False
    assert res.snr_estimate is None
    assert any("SNR estimation divided by zero" in msg for msg in res.messages)


def test_validator_rejects_nonfinite_snr_from_finite_inputs():
    bad = copy.deepcopy(GOOD_PARAMS)
    bad["kwargs_data"].update(exposure_time=1e200, background_rms=1e200)
    res = validate_parameters(LensParameterSet.model_validate(bad))
    assert res.checks["finite_values"] is True
    assert res.passed is False
    assert res.checks["snr"] is False
    assert res.snr_estimate is None
    assert any("non-finite result" in msg for msg in res.messages)


def test_validator_snr_skipped_when_noiseless():
    # No exposure/noise -> SNR not computable -> check omitted, not failed.
    res = validate_parameters(
        _params(kwargs_data={"numPix": 64, "deltaPix": 0.08},
                kwargs_psf={"psf_type": "GAUSSIAN", "fwhm": 0.15, "pixel_size": 0.08})
    )
    assert "snr" not in res.checks
    assert res.snr_estimate is None
    assert res.passed


# lenstronomy 1.9.2 renders of one lens at Model_I settings (150 px at 0.05", Gaussian
# PSF FWHM 0.087", no supersampling, 1778 s, background_rms 0.01, the recipe's noise),
# with amp set so each image measures SNR ~24: the median over 50 noise draws of
# (brightest pixel - mean of the 10 px corners) / sqrt(brightest pixel + their variance),
# the measurement the [14, 60] band comes from. Their amps span 25x, so amp alone
# cannot predict the SNR: it is the brightness at R_sersic for a Sersic profile (the
# centre is exp(b_n) brighter, then blurred) and the total flux for a Gaussian.
_SNR_REFERENCES = [
    ("SERSIC_ELLIPSE", {"amp": 76.0, "R_sersic": 0.3, "n_sersic": 0.5}, 25.3),
    ("SERSIC_ELLIPSE", {"amp": 32.0, "R_sersic": 0.3, "n_sersic": 1.0}, 24.2),
    ("SERSIC_ELLIPSE", {"amp": 10.0, "R_sersic": 0.3, "n_sersic": 2.0}, 23.3),
    ("SERSIC_ELLIPSE", {"amp": 3.1, "R_sersic": 0.3, "n_sersic": 4.0}, 23.6),
    ("GAUSSIAN", {"amp": 9.9, "sigma": 0.1}, 24.5),
]


@pytest.mark.parametrize("source,kwargs,measured", _SNR_REFERENCES)
def test_validator_snr_tracks_the_source_profile(source, kwargs, measured):
    shape = {"e1": -0.05, "e2": 0.05} if source == "SERSIC_ELLIPSE" else {}
    params = LensParameterSet(
        z_lens=0.5, z_source=1.0, lens_model_list=["SIE"],
        kwargs_lens=[{"theta_E": 1.2, "e1": 0.1, "e2": 0.0, "center_x": 0.0, "center_y": 0.0}],
        source_model_list=[source],
        kwargs_source=[{**kwargs, **shape, "center_x": 0.12, "center_y": 0.05}],
        kwargs_data={"numPix": 150, "deltaPix": 0.05, "exposure_time": 1778.0, "background_rms": 0.01},
        kwargs_psf={"psf_type": "GAUSSIAN", "fwhm": 0.087, "pixel_size": 0.05},
    )
    res = validate_parameters(params)
    assert res.checks["snr"] is True, res.messages
    assert res.snr_estimate == pytest.approx(measured, rel=0.15)


def test_validator_snr_negative_amp_fails_instead_of_crashing():
    bad = copy.deepcopy(GOOD_PARAMS)
    bad["kwargs_source"][0]["amp"] = -100.0
    res = validate_parameters(LensParameterSet.model_validate(bad))
    assert res.checks["snr"] is False
    assert any("raise source amp" in m for m in res.messages)


def test_validator_psf_type_must_be_one_lenstronomy_accepts():
    res = validate_parameters(_params(kwargs_psf={"psf_type": "GAUSIAN", "fwhm": 0.15, "pixel_size": 0.08}))
    assert res.checks["psf_type"] is False
    assert any("GAUSIAN" in m and "NONE" in m for m in res.messages)
    assert validate_parameters(_params()).checks["psf_type"] is True


def test_validator_profiles_are_checked_against_their_own_component():
    res = validate_parameters(_params(source_model_list=["SIE"],
                                      kwargs_source=[{"theta_E": 1.0, "e1": 0.1, "e2": 0.0}]))
    assert res.checks["source_profile_0_known"] is False
    assert any("'SIE' is a lens profile" in m for m in res.messages)

    res = validate_parameters(_params(lens_model_list=["SERSIC"],
                                      kwargs_lens=[{"amp": 1.0, "R_sersic": 0.3, "n_sersic": 1.0}]))
    assert res.checks["lens_profile_0_known"] is False


def test_validator_combined_ellipticity_must_stay_below_one():
    # |e| = 1.13 has no axis ratio, whatever the bound.
    wide = ValidationRanges(ellipticity_max=0.8)
    bad = copy.deepcopy(GOOD_PARAMS)
    bad["kwargs_lens"][0].update(e1=0.8, e2=0.8)
    res = validate_parameters(LensParameterSet.model_validate(bad), wide)
    assert res.checks["ellipticity"] is False
    assert any("sqrt(e1^2 + e2^2) = 1.13" in m for m in res.messages)

    strong = copy.deepcopy(GOOD_PARAMS)
    strong["kwargs_lens"][0].update(e1=0.55, e2=0.55)  # |e| = 0.78: extreme but within 0.8
    assert validate_parameters(LensParameterSet.model_validate(strong), wide).checks["ellipticity"] is True


@pytest.mark.parametrize("component", ["kwargs_lens", "kwargs_source"])
def test_validator_ellipticity_bound_ignores_rotation(component):
    # The same shape (|e| = 0.6, axis ratio q = 0.25) at two position angles:
    # along e1 alone, and rotated so that e1 = e2. Both exceed |e| <= 0.5.
    mag = 0.6
    for e1, e2 in ((mag, 0.0), (mag / math.sqrt(2), mag / math.sqrt(2))):
        bad = copy.deepcopy(GOOD_PARAMS)
        bad[component][0].update(e1=e1, e2=e2)
        res = validate_parameters(LensParameterSet.model_validate(bad))
        assert res.checks["ellipticity"] is False, (e1, e2)
        assert any("sqrt(e1^2 + e2^2) = 0.6 > 0.5" in m for m in res.messages)


def _with_shear(gamma1: float, gamma2: float) -> dict:
    params = copy.deepcopy(GOOD_PARAMS)
    params["lens_model_list"] = ["SIE", "SHEAR"]
    params["kwargs_lens"].append({"gamma1": gamma1, "gamma2": gamma2})
    return params


@pytest.mark.parametrize("gamma1, gamma2", [(1.0, 0.0), (5.0, 0.0), (-3.0, 4.0), (0.8, 0.8)])
def test_validator_rejects_shear_magnitude_at_or_above_one(gamma1, gamma2):
    # det A = 1 - |gamma|^2 <= 0 everywhere once |gamma| >= 1; (0.8, 0.8) has
    # components below 1 but |gamma| = 1.13.
    res = validate_parameters(LensParameterSet.model_validate(_with_shear(gamma1, gamma2)))
    assert res.passed is False
    assert res.checks["shear"] is False
    mag = math.hypot(gamma1, gamma2)
    assert any(f"sqrt(gamma1^2 + gamma2^2) = {mag:.3g} >= 1" in m for m in res.messages)


def test_validator_shear_bound_ignores_rotation():
    # The same |gamma| = 0.99 along gamma1 alone and rotated so gamma1 = gamma2
    # both pass, and |gamma| = 1.01 fails at both angles.
    for mag, expected in ((0.99, True), (1.01, False)):
        for g1, g2 in ((mag, 0.0), (mag / math.sqrt(2), mag / math.sqrt(2))):
            res = validate_parameters(LensParameterSet.model_validate(_with_shear(g1, g2)))
            assert res.checks["shear"] is expected, (g1, g2)


def test_validator_accepts_ordinary_shear():
    res = validate_parameters(LensParameterSet.model_validate(_with_shear(0.05, -0.02)))
    assert res.passed, res.messages
    assert res.checks["shear"] is True
    assert res.checks["lens_mass_profile"] is True


def test_validator_shear_check_only_runs_with_a_shear_profile():
    res = validate_parameters(LensParameterSet.model_validate(copy.deepcopy(GOOD_PARAMS)))
    assert "shear" not in res.checks


def test_validator_rejects_a_lens_list_without_a_mass_profile():
    shear_only = copy.deepcopy(GOOD_PARAMS)
    shear_only["lens_model_list"] = ["SHEAR"]
    shear_only["kwargs_lens"] = [{"gamma1": 0.1, "gamma2": 0.0}]
    res = validate_parameters(LensParameterSet.model_validate(shear_only))
    assert res.passed is False
    assert res.checks["lens_mass_profile"] is False
    assert any("has no mass profile" in m for m in res.messages)
    # The Einstein-radius check is still skipped (nothing carries theta_E);
    # the mass-profile check is what catches this set.
    assert "einstein_radius" not in res.checks


@pytest.mark.parametrize("profile, kwargs", [
    ("SIE", {"theta_E": 1.0, "e1": 0.1, "e2": 0.0}),
    ("SIS", {"theta_E": 1.0}),
    ("EPL", {"theta_E": 1.0, "gamma": 2.0, "e1": 0.1, "e2": 0.0}),
    ("NFW", {"Rs": 5.0, "alpha_Rs": 1.0}),
])
def test_validator_counts_each_mass_profile(profile, kwargs):
    # NFW counts as a mass profile even though it has no theta_E.
    params = copy.deepcopy(GOOD_PARAMS)
    params["lens_model_list"] = [profile, "SHEAR"]
    params["kwargs_lens"] = [kwargs, {"gamma1": 0.05, "gamma2": 0.0}]
    res = validate_parameters(LensParameterSet.model_validate(params))
    assert res.checks["lens_mass_profile"] is True


def test_mass_profiles_cover_every_lens_profile_but_shear():
    from dlens.tools._param_validator import COMPONENT_PROFILES, MASS_PROFILES

    assert set(MASS_PROFILES) == set(COMPONENT_PROFILES["lens"]) - {"SHEAR"}


def test_validator_snr_skipped_for_a_nonpositive_pixel_scale():
    res = validate_parameters(_params(
        kwargs_data={"numPix": 64, "deltaPix": 0.0, "exposure_time": 5400.0, "background_rms": 0.01},
        kwargs_psf={"psf_type": "NONE"}))
    assert res.checks["deltapix"] is False
    assert res.snr_estimate is None and "snr" not in res.checks


def test_validator_rejects_non_finite_numbers():
    # pydantic accepts inf and NaN for float fields; json.loads turns 1e400 into inf.
    lens = GOOD_PARAMS["kwargs_lens"][0]
    for overrides, field in (
        ({"kwargs_lens": [dict(lens, center_x=float("inf"))]}, "kwargs_lens[0].center_x"),
        ({"kwargs_lens": [dict(lens, e1=float("nan"))]}, "kwargs_lens[0].e1"),
        ({"kwargs_data": dict(GOOD_PARAMS["kwargs_data"], exposure_time=float("inf"))}, "kwargs_data.exposure_time"),
    ):
        res = validate_parameters(_params(**overrides))
        assert res.checks["finite_values"] is False, field
        assert any(field in m for m in res.messages)
        assert res.snr_estimate is None
    assert validate_parameters(_params()).checks["finite_values"] is True


def test_validator_gaussian_source_width_must_be_positive():
    source = {"amp": 9.9, "sigma": 0.0, "center_x": 0.05, "center_y": 0.05}
    res = validate_parameters(_params(source_model_list=["GAUSSIAN"], kwargs_source=[source]))
    assert res.checks["gaussian_sigma"] is False
    res = validate_parameters(_params(source_model_list=["GAUSSIAN"], kwargs_source=[dict(source, sigma=0.1)]))
    assert res.checks["gaussian_sigma"] is True


def test_validator_pixel_psf_needs_a_kernel_the_schema_cannot_carry():
    res = validate_parameters(_params(kwargs_psf={"psf_type": "PIXEL", "pixel_size": 0.08}))
    assert res.checks["psf_kernel"] is False
    assert any("kernel_point_source" in m for m in res.messages)
    assert "psf_kernel" not in validate_parameters(_params()).checks


def test_validator_snr_is_not_estimated_from_an_invalid_source_shape():
    # n_sersic = 0.001 fails its own check; the estimate used to overflow on it.
    bad = copy.deepcopy(GOOD_PARAMS)
    bad["kwargs_source"][0]["n_sersic"] = 0.001
    res = validate_parameters(LensParameterSet.model_validate(bad))
    assert res.checks["sersic_index"] is False
    assert "snr" not in res.checks and res.snr_estimate is None

    # A tiny but positive R_sersic is valid, so it is estimated, without overflowing.
    tiny = copy.deepcopy(GOOD_PARAMS)
    tiny["kwargs_source"][0].update(R_sersic=1e-300, n_sersic=0.5)
    assert validate_parameters(LensParameterSet.model_validate(tiny)).checks["snr"] is False


_MAIN_LENS = ("SIE", {"theta_E": 1.0, "e1": 0.1, "e2": 0.0, "center_x": 0.0, "center_y": 0.0})


def _snr_result(*lenses):
    """Validate GOOD_PARAMS at source amp 2.5 with these (profile, kwargs) lenses, in this order."""
    params = copy.deepcopy(GOOD_PARAMS)
    params["kwargs_source"][0]["amp"] = 2.5
    params["lens_model_list"] = [name for name, _ in lenses]
    params["kwargs_lens"] = [dict(kw) for _, kw in lenses]
    return validate_parameters(LensParameterSet.model_validate(params))


# The second perturber almost covers the source, so it also has the larger theta_E / beta.
@pytest.mark.parametrize("position", [(1.0, 0.0), (0.051, 0.05)])
def test_validator_snr_ignores_the_order_of_the_lenses(position):
    # lenstronomy adds the deflections of all lenses, so their order doesn't change the image.
    small = ("SIS", {"theta_E": 0.12, "center_x": position[0], "center_y": position[1]})
    shear = ("SHEAR", {"gamma1": 0.03, "gamma2": 0.02})
    alone = _snr_result(_MAIN_LENS)
    assert alone.checks["snr"] is True
    for lenses in ([_MAIN_LENS, small], [_MAIN_LENS, small, shear]):
        for order in itertools.permutations(lenses):
            res = _snr_result(*order)
            assert res.snr_estimate == alone.snr_estimate, [name for name, _ in order]
            assert res.passed, res.messages


def test_validator_snr_of_equal_lenses_uses_the_one_closest_to_the_source():
    near = ("SIS", {"theta_E": 0.8, "center_x": 0.0, "center_y": 0.0})
    far = ("SIS", {"theta_E": 0.8, "center_x": 1.0, "center_y": 0.0})
    expected = _snr_result(near).snr_estimate
    assert expected != _snr_result(far).snr_estimate
    assert _snr_result(near, far).snr_estimate == expected
    assert _snr_result(far, near).snr_estimate == expected


def _epl(slope):
    return "EPL", {"theta_E": 1.0, "gamma": slope, "e1": 0.0, "e2": 0.0}


def _sersic(amp, offset=0.1):
    return "SERSIC", {"amp": amp, "R_sersic": 0.1, "n_sersic": 1.0, "center_x": offset, "center_y": 0.0}


def _gaussian(offset=0.1):
    return "GAUSSIAN", {"amp": 0.5, "sigma": 0.05, "center_x": offset, "center_y": 0.0}


_SIS_LENS = ("SIS", {"theta_E": 1.0})
_SIE_LENS = ("SIE", {"theta_E": 1.0, "e1": 0.1, "e2": 0.0})
_NFW_LENS = ("NFW", {"Rs": 5.0, "alpha_Rs": 1.65})  # Einstein radius 0.996"
_SMALL_NFW = ("NFW", {"Rs": 1.0, "alpha_Rs": 0.1, "center_x": 1.5, "center_y": 0.0})


def _lensed(lenses, source) -> LensParameterSet:
    """GOOD_PARAMS' grid, noise and PSF with these (profile, kwargs) lenses and this source."""
    return _params(lens_model_list=[name for name, _ in lenses], kwargs_lens=[dict(kw) for _, kw in lenses],
                   source_model_list=[source[0]], kwargs_source=[dict(source[1])])


def _stretch(lenses, offset=0.1, sigma=0.0678):  # GOOD_PARAMS' blur width
    from dlens.tools._param_validator import _image_stretch

    params = _lensed(lenses, _sersic(5.0, offset))
    return _image_stretch(params, params.kwargs_source[0], sigma)


# Reference SNRs: the brightest pixel of a noiseless lenstronomy 1.14.3 render of the same
# parameters (64 px, 0.08"/px, Gaussian PSF, supersampling 3 with supersampled convolution),
# put through the noise formula in _estimate_snr's docstring. Supersampling 5 agrees within 3%.
@pytest.mark.parametrize("lenses, source, rendered", [
    pytest.param([_SIS_LENS], _sersic(8.07), 18.005, id="sis"),
    pytest.param([_epl(1.5)], _sersic(5.75), 18.000, id="epl-1.5"),
    pytest.param([_NFW_LENS], _sersic(5.46), 18.027, id="nfw"),
    pytest.param([_epl(2.5)], _sersic(10.0), 17.655, id="epl-2.5"),
    pytest.param([_epl(2.9)], _sersic(10.0), 15.642, id="epl-2.9"),
    pytest.param([_epl(1.1)], _sersic(5.0), 19.620, id="epl-1.1"),
    pytest.param([_SIS_LENS], _gaussian(), 16.832, id="gaussian-sis"),
    pytest.param([_epl(1.5)], _gaussian(), 22.009, id="gaussian-epl-1.5"),
    pytest.param([_epl(2.5)], _gaussian(), 13.776, id="gaussian-epl-2.5"),
    pytest.param([_NFW_LENS], _gaussian(), 22.732, id="gaussian-nfw"),
    pytest.param([_SIE_LENS], _sersic(8.0), 18.138, id="sie"),
    pytest.param([_SIE_LENS, _SMALL_NFW], _sersic(8.0), 18.186, id="sie-small-nfw"),
    pytest.param([_NFW_LENS, ("SIS", {"theta_E": 0.12, "center_x": 1.5, "center_y": 0.0})], _sersic(5.46), 17.096,
                 id="nfw-small-sis"),
    pytest.param([_SIS_LENS], _sersic(8.0, 0.0), 18.636, id="aligned-sis"),
    pytest.param([_epl(1.5)], _sersic(5.75, 0.0), 18.323, id="aligned-epl-1.5"),
    pytest.param([_epl(2.5)], _sersic(10.0, 0.0), 18.352, id="aligned-epl-2.5"),
    pytest.param([_NFW_LENS], _sersic(5.46, 0.0), 17.643, id="aligned-nfw"),
])
def test_validator_snr_matches_the_render(lenses, source, rendered):
    res = validate_parameters(_lensed(lenses, source))
    assert res.snr_estimate == pytest.approx(rendered, rel=0.15)
    assert res.checks["snr"] is (rendered >= 14.0), res.messages


def _several(lenses, *sources) -> LensParameterSet:
    """Like ``_lensed``, with any number of (profile, kwargs) sources."""
    return _params(lens_model_list=[name for name, _ in lenses], kwargs_lens=[dict(kw) for _, kw in lenses],
                   source_model_list=[name for name, _ in sources], kwargs_source=[dict(kw) for _, kw in sources])


def _wide_gaussian(amp, x, sigma=0.1, y=0.0):
    return "GAUSSIAN", {"amp": amp, "sigma": sigma, "center_x": x, "center_y": y}


_FAR_TWIN = ("SERSIC", {"amp": 8.0, "R_sersic": 0.1, "n_sersic": 1.0, "center_x": -0.5, "center_y": 0.5})


# Rendered like the single-source references above. In all but "far-apart", the brightest
# source alone would give an SNR of 8.8 to 14.4, and fail the check or come close to it.
@pytest.mark.parametrize("lenses, sources, rendered", [
    pytest.param([_SIE_LENS], [_sersic(4.0), _sersic(4.0)], 18.138, id="on-top-of-each-other"),
    pytest.param([_SIE_LENS], [_sersic(8.0), _FAR_TWIN], 18.138, id="far-apart"),
    pytest.param([_SIE_LENS], [_sersic(5.0), _wide_gaussian(0.6, 0.2)], 17.203, id="sersic-and-gaussian"),
    pytest.param([_SIE_LENS], [_sersic(3.0), _sersic(3.0, 0.15), _wide_gaussian(0.2, 0.1, 0.05, 0.05)], 17.773,
                 id="three"),
    pytest.param([_NFW_LENS], [_sersic(3.0), _wide_gaussian(0.3, 0.18, 0.05)], 18.582, id="nfw"),
    pytest.param([_epl(1.5)], [_sersic(3.0), _wide_gaussian(0.3, 0.18, 0.05)], 18.271, id="epl-1.5"),
])
def test_validator_snr_of_several_sources_matches_the_render(lenses, sources, rendered):
    for order in itertools.permutations(sources):
        res = validate_parameters(_several(lenses, *order))
        assert res.snr_estimate == pytest.approx(rendered, rel=0.1)
        assert res.passed, res.messages


def test_validator_snr_adds_sources_on_top_of_each_other_but_not_far_apart():
    one = validate_parameters(_several([_SIE_LENS], _sersic(8.0))).snr_estimate
    halves = validate_parameters(_several([_SIE_LENS], _sersic(4.0), _sersic(4.0))).snr_estimate
    apart = validate_parameters(_several([_SIE_LENS], _sersic(8.0), _FAR_TWIN)).snr_estimate
    assert halves == pytest.approx(one, rel=1e-12)
    assert apart == pytest.approx(one, rel=1e-3)


@pytest.mark.parametrize("amp, message", [(0.005, "raise source amp"), (1e6, "Lower it")])
def test_validator_snr_band_applies_to_several_sources(amp, message):
    res = validate_parameters(_several([_SIE_LENS], _sersic(amp), _sersic(amp)))
    assert res.checks["snr"] is False and not res.passed
    assert any(message in m for m in res.messages)


def test_validator_snr_leaves_out_sources_outside_the_image():
    def outside(amp):
        return "SERSIC", {**amp, "R_sersic": 0.1, "n_sersic": 1.0, "center_x": 40.0, "center_y": 40.0}

    alone = validate_parameters(_several([_SIE_LENS], _sersic(8.0)))
    assert alone.passed
    for far in (outside({"amp": 800.0}), outside({})):  # much brighter, or without a peak estimate
        for sources in itertools.permutations([_sersic(8.0), far]):
            res = validate_parameters(_several([_SIE_LENS], *sources))
            assert res.snr_estimate == alone.snr_estimate


def test_validator_snr_is_skipped_when_a_source_in_view_has_no_estimate():
    name, kwargs = _sersic(8.0)
    no_amp = (name, {k: v for k, v in kwargs.items() if k != "amp"})
    for sources in itertools.permutations([_sersic(8.0), no_amp]):
        res = validate_parameters(_several([_SIE_LENS], *sources))
        assert res.snr_estimate is None and "snr" not in res.checks


def test_validator_snr_of_several_sources_needs_matching_lists_and_a_valid_grid():
    # Without a valid grid it isn't known which sources are in view.
    params = _several([_SIE_LENS], _sersic(4.0), _sersic(4.0))
    bad_grid = params.model_copy(update={"kwargs_data": params.kwargs_data.model_copy(update={"numPix": 4})})
    unpaired = params.model_copy(update={"source_model_list": ["SERSIC"]})
    for bad in (bad_grid, unpaired):
        res = validate_parameters(bad)
        assert not res.passed
        assert res.snr_estimate is None and "snr" not in res.checks


def test_validator_snr_caps_what_each_source_adds_at_its_own_peak():
    # Unblurred, this narrow Gaussian is about 20 times brighter at its centre than after the blur.
    narrow = _wide_gaussian(0.2, 0.1, 0.005)
    sersic = validate_parameters(_several([_SIE_LENS], _sersic(4.0)))
    both = validate_parameters(_several([_SIE_LENS], _sersic(4.0), narrow))
    assert sersic.snr_estimate < both.snr_estimate < 60.0
    # A width whose square underflows to 0 doesn't crash the estimate.
    tiny = validate_parameters(_several([_SIE_LENS], _sersic(8.0), _wide_gaussian(0.01, 0.1, 1e-200)))
    assert tiny.checks["snr"] is True, tiny.messages


# The estimates before EPL and NFW got their own magnification (commit 8e15fe2). The
# tolerance only covers last-digit differences between platforms' math libraries.
@pytest.mark.parametrize("lenses, source, before", [
    pytest.param([_SIS_LENS], _sersic(8.07), 18.30107005223004, id="sis"),
    pytest.param([_SIE_LENS], _sersic(8.0), 18.18466347205368, id="sie"),
    pytest.param([_SIS_LENS], _gaussian(), 17.07011792139803, id="gaussian-sis"),
    pytest.param([_SIS_LENS], _sersic(8.0, 0.0), 18.42156362162831, id="aligned-sis"),
])
def test_validator_snr_of_sis_and_sie_is_unchanged(lenses, source, before):
    assert validate_parameters(_lensed(lenses, source)).snr_estimate == pytest.approx(before, rel=1e-12)


def _peak_before(theta_e, offset, source, sigma):
    """_source_peak of commit 8e15fe2 for one SIE or SIS, operation for operation."""
    from dlens.tools._param_validator import _blurred_centre

    name, kw = source
    sigma_t = sigma / (min(1.0 + theta_e / offset, 1e4) if offset > 0 else 1e4)
    if name == "GAUSSIAN":
        s = kw["sigma"]
        return kw["amp"] / (2.0 * math.pi * math.sqrt((s * s + sigma * sigma) * (s * s + sigma_t * sigma_t)))
    amp, r_e, n = kw["amp"], kw["R_sersic"], kw["n_sersic"]
    b_n = max(1.9992 * n - 0.3271, 1e-5)
    return _blurred_centre(
        lambda r: amp * math.exp(-b_n * (math.exp(min(math.log(max(r, 1e-3) / r_e) / n, 700.0)) - 1.0)),
        sigma, sigma_t)


@pytest.mark.parametrize("name", ["SIS", "SIE"])
def test_source_peak_behind_an_sis_or_sie_is_bit_identical(name):
    # Exact ==, unlike the stored constants above: both sides run on the same platform.
    from dlens.tools._param_validator import _source_peak

    ellipticity = {"e1": 0.1, "e2": 0.0} if name == "SIE" else {}
    for theta_e, offset, sigma in itertools.product((0.12, 0.7, 1.3), (0.0, 1e-5, 0.1, 0.37, 2.0), (0.03, 0.0678)):
        for source in (_sersic(8.07, offset), _gaussian(offset)):
            params = _lensed([(name, {"theta_E": theta_e, **ellipticity})], source)
            assert _source_peak(params, *source, sigma) == _peak_before(theta_e, offset, source, sigma)


def test_validator_snr_main_lens_has_the_largest_einstein_radius():
    alone = validate_parameters(_lensed([_SIE_LENS], _sersic(8.0))).snr_estimate
    nfw = _stretch([_NFW_LENS])
    larger, smaller = ("SIS", {"theta_E": 1.01}), ("SIS", {"theta_E": 0.98})  # the NFW's is 0.996"
    for order in itertools.permutations([_SIE_LENS, _SMALL_NFW]):
        assert validate_parameters(_lensed(order, _sersic(8.0))).snr_estimate == alone
    for order in itertools.permutations([_NFW_LENS, smaller]):
        assert _stretch(order) == nfw
    for order in itertools.permutations([_NFW_LENS, larger]):
        assert _stretch(order) == _stretch([larger])


@pytest.mark.parametrize("rs, alpha_rs", [(5.0, 1.65), (1.0, 1.0), (0.2, 3.0), (10.0, 1.0), (1e-6, 1e6)])
def test_nfw_einstein_radius_is_the_positive_root(rs, alpha_rs):
    from dlens.tools._param_validator import _nfw_einstein_radius

    theta_e = _nfw_einstein_radius(rs, alpha_rs)
    assert theta_e > 1e-6 * rs
    assert _nfw_deflection(theta_e, rs, alpha_rs) == pytest.approx(theta_e, rel=1e-6)


def test_validator_snr_behind_an_nfw_with_an_unresolved_einstein_radius():
    # Its Einstein radius is about 3e-13", so the search for it finds nothing. The lens still
    # magnifies a source 0.1" away. Reference: a render as in the test above.
    weak = ("NFW", {"Rs": 5.0, "alpha_Rs": 0.1})
    res = validate_parameters(_lensed([weak], _sersic(5.46)))
    assert res.snr_estimate == pytest.approx(10.044, rel=0.15)
    assert res.checks["snr"] is False


# Renders as above. The Einstein radius is 0.0002", far below the blur, so the magnification at
# a point is far too large here: without the limit the estimates are 22 (n=1) and 47 (n=4).
@pytest.mark.parametrize("offset", [0.0, 1e-4])
@pytest.mark.parametrize("amp, n_sersic, rendered", [(5.46, 1.0, 12.482), (1.0, 4.0, 7.350)])
def test_validator_snr_near_the_centre_of_a_weak_nfw(amp, n_sersic, rendered, offset):
    name, source = _sersic(amp, offset)
    params = _lensed([("NFW", {"Rs": 5.0, "alpha_Rs": 0.3})], (name, {**source, "n_sersic": n_sersic}))
    res = validate_parameters(params)
    assert res.snr_estimate == pytest.approx(rendered, rel=0.15)
    assert res.checks["snr"] is False


def test_image_stretch_limit_is_only_for_an_nfw_weaker_than_the_blur():
    weak = ("NFW", {"Rs": 5.0, "alpha_Rs": 0.3})
    for sigma in (0.01, 0.0678, 0.4):
        limit = sigma / (sigma - _nfw_deflection(sigma, 5.0, 0.3))
        assert _stretch([weak], 0.0, sigma) == (limit, limit)
        assert _stretch([weak], 10.0, sigma) == _stretch([weak], 10.0, 1e-4)  # already below it
    # The limit switches on where alpha(sigma) = sigma, at the Einstein radius of 0.996".
    assert _stretch([_NFW_LENS], 0.0, 0.99) == _stretch([_NFW_LENS], 0.0, 0.01)
    assert _stretch([_NFW_LENS], 0.0, 1.1)[0] < 100.0
    # A theta_E lens has no limit, however wide the blur.
    for lens in (_SIS_LENS, _SIE_LENS, _epl(1.5), _epl(2.5)):
        for offset in (0.0, 0.1):
            assert _stretch([lens], offset, 5.0) == _stretch([lens], offset, 0.01)


@pytest.mark.parametrize("slope", [1.0, 1.0 + 1e-12, 1.0 + 1e-6, 1.001])
def test_image_stretch_is_capped_near_epl_slope_one(slope):
    # At slope 1 the lens is a uniform sheet that focuses perfectly, so both factors diverge.
    for offset in (0.0, 1e-9, 0.1, 2.0):
        stretch_t, stretch_r = _stretch([_epl(slope)], offset)
        assert 100.0 < stretch_r <= stretch_t <= 1e4
    snr = validate_parameters(_lensed([_epl(slope)], _sersic(5.0))).snr_estimate
    assert snr is not None and math.isfinite(snr)


@pytest.mark.parametrize("slope", [-400.0, 0.0, 0.999, 3.001, 400.0])
def test_validator_snr_treats_an_unsupported_epl_slope_as_an_sis(slope):
    for source in (_sersic(8.0), _sersic(8.0, 0.0), _gaussian()):
        sis = validate_parameters(_lensed([_SIS_LENS], source)).snr_estimate
        assert validate_parameters(_lensed([_epl(slope)], source)).snr_estimate == sis


@pytest.mark.parametrize("rs, alpha_rs", [(0.0, 1.0), (-5.0, 1.0), (5.0, 0.0), (5.0, -1.0), (0.0, 0.0)])
def test_validator_snr_ignores_an_nfw_without_positive_parameters(rs, alpha_rs):
    nfw = ("NFW", {"Rs": rs, "alpha_Rs": alpha_rs})
    shear = ("SHEAR", {"gamma1": 0.0, "gamma2": 0.0})
    for offset in (0.0, 0.1):
        assert _stretch([nfw], offset) == (1.0, 1.0)
        assert _stretch([_SIE_LENS, nfw], offset) == _stretch([_SIE_LENS], offset)
        unlensed = validate_parameters(_lensed([shear], _sersic(8.0, offset))).snr_estimate
        assert validate_parameters(_lensed([nfw], _sersic(8.0, offset))).snr_estimate == unlensed


def test_image_stretch_stays_finite_for_extreme_parameters():
    sizes = (1e-300, 1e-12, 1e-3, 1.0, 1e3, 1e12, 1e150)
    lenses = [("NFW", {"Rs": rs, "alpha_Rs": alpha_rs}) for rs in sizes for alpha_rs in sizes]
    lenses += [("EPL", {**_epl(slope)[1], "theta_E": theta_e}) for slope in (1.0, 1.5, 2.5, 3.0) for theta_e in sizes]
    for lens in lenses:
        for offset in (0.0, *sizes):
            stretch_t, stretch_r = _stretch([lens], offset)
            assert 1.0 - 1e-12 <= stretch_t <= 1e4 and 0.0 < stretch_r <= stretch_t, (lens, offset)


def test_blurred_centre_matches_the_gaussian_closed_form():
    from dlens.tools._param_validator import _blurred_centre

    # A Gaussian of width s blurred by widths (sr, st) peaks at s^2 / sqrt((s^2+sr^2)(s^2+st^2)).
    for s, sr, st in ((0.1, 0.04, 0.04), (0.05, 0.08, 0.002), (0.3, 0.02, 0.01)):
        exact = s * s / math.sqrt((s * s + sr * sr) * (s * s + st * st))
        assert _blurred_centre(lambda r: math.exp(-r * r / (2 * s * s)), sr, st) == pytest.approx(exact, rel=1e-4)


def test_validator_unknown_profile_and_keys():
    bad = copy.deepcopy(GOOD_PARAMS)
    bad["lens_model_list"] = ["SIE_FANCY"]
    res = validate_parameters(LensParameterSet.model_validate(bad))
    assert res.checks["lens_profile_0_known"] is False

    blended = copy.deepcopy(GOOD_PARAMS)
    blended["kwargs_source"][0]["sigma"] = 0.2  # version-blended key on SERSIC_ELLIPSE
    res = validate_parameters(LensParameterSet.model_validate(blended))
    assert res.checks["source_profile_0_keys"] is False
    assert any("version-blended" in m for m in res.messages)


def test_validator_pairing_mismatch():
    bad = copy.deepcopy(GOOD_PARAMS)
    bad["lens_model_list"] = ["SIE", "SHEAR"]  # kwargs_lens still has one dict
    res = validate_parameters(LensParameterSet.model_validate(bad))
    assert res.checks["lens_pairing"] is False
    assert any("positionally" in m for m in res.messages)


def test_validator_ranges_configurable():
    tight = ValidationRanges(theta_e_max=0.5)
    res = validate_parameters(_params(), tight)  # canonical theta_E=1.0 now fails
    assert res.checks["einstein_radius"] is False


# --------------------------------------------------------------------------- #
# Extraction agent (scripted model) + two-stage wiring
# --------------------------------------------------------------------------- #


def test_extraction_agent_returns_typed_params():
    agent = ParamExtractionAgent(model=make_scripted_extraction_model())
    out = asyncio.run(agent.extract("canonical DeepLense configuration")).output
    assert isinstance(out, ExtractedParameters)
    assert isinstance(out.params, LensParameterSet)
    assert out.params.lens_model_list == ["SIE"]


def test_two_stage_happy_path():
    agent = TwoStageSimulationAgent(
        extractor=ParamExtractionAgent(model=make_scripted_extraction_model()),
        codegen=SimulationCodegenAgent(
            model=make_scripted_codegen_model(code=render_offline_program(GOOD_PARAMS)),
            sandbox=OfflineSandbox(),
        ),
    )
    res = asyncio.run(agent.run(SimSpec(description="canonical lens")))
    assert res.ok
    assert res.param_validation.passed and res.extraction_attempts == 1
    assert res.codegen is not None and res.codegen.ok
    assert res.codegen.validation.checks["matches_requested_size"] is True
    # The generated script verifiably used the validated parameters.
    assert res.code_param_comparison is not None and res.code_param_comparison.passed
    assert res.unsupported_reason is None
    # The validated parameters are injected verbatim into the codegen spec seam.
    assert "theta_E" in params_to_codegen_notes(res.params)


class _RecordingCodegen(SimulationCodegenAgent):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.specs = []

    async def generate_and_validate(self, spec, *, expected_shape=None):
        self.specs.append(spec)
        return await super().generate_and_validate(spec, expected_shape=expected_shape)


def _recording_codegen(codes):
    from pydantic_ai import ModelResponse, ToolCallPart
    from pydantic_ai.models.function import FunctionModel

    responses = iter(codes)

    def respond(messages, info):
        return ModelResponse(parts=[ToolCallPart(
            info.output_tools[0].name,
            {"reasoning": "scripted", "code": next(responses)},
        )])

    return _RecordingCodegen(model=FunctionModel(respond), sandbox=OfflineSandbox())


def test_two_stage_preserves_caller_notes_on_both_codegen_passes():
    tampered = copy.deepcopy(GOOD_PARAMS)
    tampered["kwargs_lens"] = [dict(tampered["kwargs_lens"][0], theta_E=9.9)]
    codegen = _recording_codegen(
        [render_offline_program(tampered), render_offline_program(GOOD_PARAMS)]
    )
    agent = TwoStageSimulationAgent(
        extractor=ParamExtractionAgent(model=make_scripted_extraction_model()),
        codegen=codegen,
    )
    caller_notes = "Prefer theta_E rounded to 2 decimals; keep the ring thin."
    res = asyncio.run(agent.run(SimSpec(description="lens", notes=caller_notes)))

    assert res.ok
    assert res.codegen_passes == 2
    assert len(codegen.specs) == 2
    base_notes = params_to_codegen_notes(res.params)
    for spec in codegen.specs:
        assert spec.description == "lens"
        assert spec.notes.startswith(base_notes)
        assert "theta_E" in spec.notes
        assert caller_notes in spec.notes
        assert spec.notes.endswith(caller_notes)
        assert "validated parameter values above take precedence" in spec.notes
        assert spec.notes.index(base_notes) < spec.notes.index(caller_notes)


def test_two_stage_codegen_notes_unchanged_without_caller_notes():
    tampered = copy.deepcopy(GOOD_PARAMS)
    tampered["kwargs_lens"] = [dict(tampered["kwargs_lens"][0], theta_E=9.9)]
    codegen = _recording_codegen(
        [render_offline_program(tampered), render_offline_program(GOOD_PARAMS)]
    )
    agent = TwoStageSimulationAgent(
        extractor=ParamExtractionAgent(model=make_scripted_extraction_model()),
        codegen=codegen,
    )
    res = asyncio.run(agent.run(SimSpec(description="lens", notes="")))

    assert res.ok
    assert res.codegen_passes == 2
    base_notes = params_to_codegen_notes(res.params)
    assert codegen.specs[0].notes == base_notes
    retry_notes = codegen.specs[1].notes
    assert retry_notes.startswith(
        base_notes
        + "\n\nThe previous script did not verifiably use the validated parameters:"
    )
    assert "Rewrite the script using the validated values as literals." in retry_notes
    assert "Additional caller notes" not in retry_notes


def _wrong_size_program() -> str:
    # Declares the validated numPix, but saves only every second pixel.
    good = render_offline_program(GOOD_PARAMS)
    small = good.replace(
        "np.save(os.environ['DLENS_OUTPUT'], image)",
        "np.save(os.environ['DLENS_OUTPUT'], image[::2, ::2])",
    )
    assert small != good
    return small


def test_two_stage_rejects_image_of_the_wrong_size():
    agent = TwoStageSimulationAgent(
        extractor=ParamExtractionAgent(model=make_scripted_extraction_model()),
        codegen=SimulationCodegenAgent(
            model=make_scripted_codegen_model(code=_wrong_size_program()),
            sandbox=OfflineSandbox(),
            max_retries=2,
        ),
    )
    res = asyncio.run(agent.run(SimSpec(description="x")))
    assert not res.ok
    assert res.codegen is not None and not res.codegen.ok
    assert res.codegen.attempts == 2
    assert res.codegen.validation.image_shape == (32, 32)
    assert res.codegen.validation.checks["matches_requested_size"] is False
    assert "expected shape (64, 64), got (32, 32)" in res.codegen.validation.message
    # The pass ends at the size check, before the AST comparison.
    assert res.code_param_comparison is None
    assert len(res.codegen_pass_log) == 1
    assert res.codegen_pass_log[0].comparison is None
    assert not res.codegen_pass_log[0].accepted


def test_two_stage_retries_codegen_when_image_size_is_wrong():
    from pydantic_ai import ModelResponse, ToolCallPart
    from pydantic_ai.models.function import FunctionModel

    responses = iter([_wrong_size_program(), render_offline_program(GOOD_PARAMS)])
    prompts = []

    def respond(messages, info):
        prompts.append(str(messages[-1]))
        return ModelResponse(parts=[ToolCallPart(
            info.output_tools[0].name,
            {"reasoning": "scripted", "code": next(responses)},
        )])

    agent = TwoStageSimulationAgent(
        extractor=ParamExtractionAgent(model=make_scripted_extraction_model()),
        codegen=SimulationCodegenAgent(model=FunctionModel(respond), sandbox=OfflineSandbox()),
    )
    res = asyncio.run(agent.run(SimSpec(description="x")))
    assert res.ok
    assert res.codegen.attempts == 2
    assert res.codegen.validation.image_shape == (64, 64)
    assert "matches_requested_size" not in prompts[0]
    assert "expected shape (64, 64), got (32, 32)" in prompts[1]


def test_two_stage_retries_extraction_on_validation_failure():
    agent = TwoStageSimulationAgent(
        extractor=ParamExtractionAgent(model=make_scripted_extraction_model(fail_first=True)),
        codegen=SimulationCodegenAgent(
            model=make_scripted_codegen_model(code=render_offline_program(GOOD_PARAMS)),
            sandbox=OfflineSandbox(),
        ),
    )
    res = asyncio.run(agent.run(SimSpec(description="x")))
    assert res.ok and res.extraction_attempts == 2


def test_two_stage_gives_up_after_bounded_retries():
    always_bad = {**copy.deepcopy(GOOD_PARAMS), "z_lens": 2.0, "z_source": 1.0}
    agent = TwoStageSimulationAgent(
        extractor=ParamExtractionAgent(model=make_scripted_extraction_model(always_bad)),
        codegen=SimulationCodegenAgent(
            model=make_scripted_codegen_model(), sandbox=LocalSandbox()
        ),
        max_extraction_retries=2,
    )
    res = asyncio.run(agent.run(SimSpec(description="x")))
    assert not res.ok
    assert res.extraction_attempts == 2
    assert res.codegen is None  # codegen never ran on unvalidated parameters
    assert res.unsupported_reason is None  # a failure, not a request the path can't handle


@pytest.mark.parametrize("max_extraction_retries", [-1, True, False, 1.5, 2.0, "2", None])
def test_two_stage_rejects_invalid_max_extraction_retries(max_extraction_retries):
    with pytest.raises(ValueError, match="max_extraction_retries") as exc_info:
        TwoStageSimulationAgent(
            extractor=ParamExtractionAgent(model=make_scripted_extraction_model()),
            codegen=SimulationCodegenAgent(
                model=make_scripted_codegen_model(code=render_offline_program(GOOD_PARAMS)),
                sandbox=LocalSandbox(),
            ),
            max_extraction_retries=max_extraction_retries,
        )
    assert repr(max_extraction_retries) in str(exc_info.value)


@pytest.mark.parametrize("max_codegen_passes", [1.5, 2.0, "2", None])
def test_two_stage_rejects_non_int_max_codegen_passes(max_codegen_passes):
    with pytest.raises(ValueError, match="max_codegen_passes") as exc_info:
        TwoStageSimulationAgent(
            extractor=ParamExtractionAgent(model=make_scripted_extraction_model()),
            codegen=SimulationCodegenAgent(
                model=make_scripted_codegen_model(code=render_offline_program(GOOD_PARAMS)),
                sandbox=LocalSandbox(),
            ),
            max_codegen_passes=max_codegen_passes,
        )
    assert repr(max_codegen_passes) in str(exc_info.value)


def test_two_stage_zero_extraction_retries_makes_no_attempt():
    from pydantic_ai.models.function import FunctionModel

    def fail_if_called(messages, info):
        raise AssertionError("model should not be called when max_extraction_retries=0")

    agent = TwoStageSimulationAgent(
        extractor=ParamExtractionAgent(model=FunctionModel(fail_if_called)),
        codegen=SimulationCodegenAgent(
            model=FunctionModel(fail_if_called), sandbox=LocalSandbox()
        ),
        max_extraction_retries=0,
    )
    res = asyncio.run(agent.run(SimSpec(description="x")))
    assert not res.ok
    assert not res.param_validation.passed
    assert res.extraction_attempts == 0
    assert res.params is None
    assert res.codegen is None
    assert res.param_validation.messages == ["no attempt made"]


def test_two_stage_accepts_one_extraction_retry():
    agent = TwoStageSimulationAgent(
        extractor=ParamExtractionAgent(model=make_scripted_extraction_model()),
        codegen=SimulationCodegenAgent(
            model=make_scripted_codegen_model(code=render_offline_program(GOOD_PARAMS)),
            sandbox=OfflineSandbox(),
        ),
        max_extraction_retries=1,
    )
    res = asyncio.run(agent.run(SimSpec(description="x")))
    assert res.ok
    assert res.extraction_attempts == 1


def test_validator_checks_every_lens_profile_einstein_radius():
    # Only the first profile with a theta_E used to be checked, so a bad
    # second profile passed.
    good = GOOD_PARAMS["kwargs_lens"][0]
    params = copy.deepcopy(GOOD_PARAMS)
    params["lens_model_list"] = ["SIE", "SIE"]
    params["kwargs_lens"] = [dict(good), {**good, "theta_E": 40.0}]
    res = validate_parameters(LensParameterSet.model_validate(params))
    assert res.passed is False
    assert res.checks["einstein_radius"] is False
    assert any("kwargs_lens[1]" in m and "theta_E=40.0" in m for m in res.messages)


def test_validator_requires_each_profiles_required_keys():
    # Only unknown keys used to be rejected, so an SIE with no theta_E passed;
    # lenstronomy then raises a TypeError when it renders.
    no_theta = copy.deepcopy(GOOD_PARAMS)
    del no_theta["kwargs_lens"][0]["theta_E"]
    res = validate_parameters(LensParameterSet.model_validate(no_theta))
    assert res.passed is False
    assert res.checks["lens_profile_0_keys"] is False
    assert any("missing required key(s) ['theta_E']" in m for m in res.messages)

    no_gamma2 = copy.deepcopy(GOOD_PARAMS)
    no_gamma2["lens_model_list"] = ["SIE", "SHEAR"]
    no_gamma2["kwargs_lens"].append({"gamma1": 0.02})
    res = validate_parameters(LensParameterSet.model_validate(no_gamma2))
    assert res.checks["lens_profile_1_keys"] is False

    # Centres and the shear origin default to 0 in lenstronomy, so they stay optional.
    centred = copy.deepcopy(GOOD_PARAMS)
    centred["lens_model_list"] = ["SIE", "SHEAR"]
    centred["kwargs_lens"].append({"gamma1": 0.02, "gamma2": 0.0})
    for kw in centred["kwargs_lens"] + centred["kwargs_source"]:
        kw.pop("center_x", None)
        kw.pop("center_y", None)
    res = validate_parameters(LensParameterSet.model_validate(centred))
    assert res.passed, res.messages


def test_required_keys_are_all_named_in_the_extraction_prompt():
    # The stricter key check must never reject a profile written the way the
    # extraction prompt tells the agent to write it.
    import re

    from dlens.prompts._param_extraction import PARAM_EXTRACTION_SYSTEM_PROMPT
    from dlens.tools._param_validator import PROFILE_PARAMS, REQUIRED_PARAMS

    # Prompt lines read "SIE: theta_E, e1, e2, center_x, center_y"; a trailing
    # "(optionally ...)" lists keys the agent may leave out.
    prompted = {
        m.group(1): {k.strip() for k in m.group(2).split(",") if k.strip()}
        for m in re.finditer(r"\b([A-Z_]+): ([A-Za-z0-9_, ]+)", PARAM_EXTRACTION_SYSTEM_PROMPT)
        if m.group(1) in PROFILE_PARAMS
    }
    assert set(prompted) == set(PROFILE_PARAMS)
    for name, required in REQUIRED_PARAMS.items():
        assert set(required) <= prompted[name], name
        assert set(required) <= set(PROFILE_PARAMS[name]), name


# --------------------------------------------------------------------------- #
# Schema: unknown fields are rejected, not silently dropped (#734)
# --------------------------------------------------------------------------- #


def test_instrument_block_rejects_misspelled_fields():
    # ``exposure``/``bkg_rms`` used to be dropped, which skipped the SNR check.
    with pytest.raises(ValidationError, match="exposure"):
        InstrumentBlock(numPix=64, deltaPix=0.08, exposure=5400.0)
    with pytest.raises(ValidationError, match="bkg_rms"):
        LensParameterSet.model_validate(
            {**copy.deepcopy(GOOD_PARAMS),
             "kwargs_data": {"numPix": 64, "deltaPix": 0.08, "bkg_rms": 0.01}}
        )


def test_psf_block_rejects_sigma():
    # lenstronomy 1.9.2 has no ``sigma`` argument; Gaussian PSFs take ``fwhm``.
    with pytest.raises(ValidationError, match="sigma"):
        PSFBlock(fwhm=0.15, sigma=0.1)
    blended = copy.deepcopy(GOOD_PARAMS)
    blended["kwargs_psf"] = {**blended["kwargs_psf"], "sigma": 0.1}
    with pytest.raises(ValidationError, match="sigma"):
        LensParameterSet.model_validate(blended)


def test_lens_parameter_set_rejects_unknown_top_level_field():
    with pytest.raises(ValidationError, match="axion_mass_ev"):
        LensParameterSet.model_validate({**copy.deepcopy(GOOD_PARAMS), "axion_mass_ev": 1e-23})


def test_good_params_still_validate_with_extra_forbid():
    params = LensParameterSet.model_validate(copy.deepcopy(GOOD_PARAMS))
    assert params.kwargs_data.exposure_time == 5400.0
    assert params.kwargs_psf.fwhm == 0.15


def test_extraction_agent_retries_on_misspelled_field():
    # First response misspells ``exposure_time``; the schema error must make the
    # agent retry, and the valid second response is returned.
    from pydantic_ai import ModelResponse, ToolCallPart
    from pydantic_ai.models.function import FunctionModel

    misspelled = copy.deepcopy(GOOD_PARAMS)
    misspelled["kwargs_data"] = {"numPix": 64, "deltaPix": 0.08,
                                 "exposure": 5400.0, "background_rms": 0.01}
    calls = []

    def respond(messages, info):
        calls.append(messages)
        payload = misspelled if len(calls) == 1 else GOOD_PARAMS
        return ModelResponse(parts=[ToolCallPart(
            info.output_tools[0].name,
            {"reasoning": "scripted", "substructure": "no_sub", "params": payload},
        )])

    agent = ParamExtractionAgent(model=FunctionModel(respond))
    out = asyncio.run(agent.extract("canonical DeepLense configuration")).output
    assert len(calls) == 2
    assert out.params.kwargs_data.exposure_time == 5400.0


# --------------------------------------------------------------------------- #
# Requests for substructure (#1262)
# --------------------------------------------------------------------------- #


def _scripted_extractions(*answers: dict) -> ParamExtractionAgent:
    """An extraction agent whose model gives these answers, one per call."""
    from pydantic_ai import ModelResponse, ToolCallPart
    from pydantic_ai.models.function import FunctionModel

    remaining = iter(answers)

    def respond(messages, info):
        return ModelResponse(parts=[ToolCallPart(
            info.output_tools[0].name, {"reasoning": "scripted", **next(remaining)},
        )])

    return ParamExtractionAgent(model=FunctionModel(respond))


def _codegen_that_must_not_run() -> SimulationCodegenAgent:
    from pydantic_ai.models.function import FunctionModel

    def fail_if_called(messages, info):
        raise AssertionError("the code model should not be called")

    return SimulationCodegenAgent(model=FunctionModel(fail_if_called), sandbox=LocalSandbox())


@pytest.mark.parametrize("z_lens, valid", [(0.5, True), (2.0, False)], ids=["valid", "invalid"])
@pytest.mark.parametrize("kind", ["cdm", "vortex"])
def test_two_stage_stops_before_codegen_when_substructure_is_requested(kind, z_lens, valid):
    # The code check used to reject a script that rendered the substructure, and a smooth lens
    # then passed with ok=True. An invalid set stops as well: a second attempt would fail here,
    # since the model has only one answer.
    params = {**copy.deepcopy(GOOD_PARAMS), "z_lens": z_lens}
    agent = TwoStageSimulationAgent(
        extractor=_scripted_extractions({"substructure": kind, "params": params}),
        codegen=_codegen_that_must_not_run(),
    )
    res = asyncio.run(agent.run(SimSpec(description="a lens with substructure")))
    assert not res.ok
    assert f"asks for '{kind}' substructure" in res.unsupported_reason
    assert res.extraction_attempts == 1
    assert res.params == LensParameterSet.model_validate(params)
    assert res.param_validation == validate_parameters(res.params)
    assert res.param_validation.passed is valid
    assert res.codegen is None and res.codegen_passes == 0 and res.codegen_pass_log == []


def test_two_stage_stops_when_a_retry_reports_substructure():
    invalid = {**copy.deepcopy(GOOD_PARAMS), "z_lens": 2.0}
    agent = TwoStageSimulationAgent(
        extractor=_scripted_extractions(
            {"substructure": "no_sub", "params": invalid},
            {"substructure": "vortex", "params": GOOD_PARAMS},
        ),
        codegen=_codegen_that_must_not_run(),
    )
    res = asyncio.run(agent.run(SimSpec(description="a lens with a vortex")))
    assert not res.ok
    assert "asks for 'vortex' substructure" in res.unsupported_reason
    assert res.extraction_attempts == 2


@pytest.mark.parametrize("first", [{}, {"substructure": "axion"}], ids=["missing", "unknown"])
def test_extraction_agent_refuses_an_answer_without_a_known_substructure(first):
    # A default would let a model that leaves the field out pass as a smooth lens.
    agent = _scripted_extractions(
        {**first, "params": GOOD_PARAMS}, {"substructure": "cdm", "params": GOOD_PARAMS}
    )
    out = asyncio.run(agent.extract("a lens with CDM subhalos")).output
    assert out.substructure is SubstructureType.CDM


def test_extraction_prompt_names_every_substructure_type():
    from dlens.prompts._param_extraction import PARAM_EXTRACTION_SYSTEM_PROMPT

    for kind in SubstructureType:
        assert f"'{kind.value}'" in PARAM_EXTRACTION_SYSTEM_PROMPT


def test_two_stage_result_saved_without_the_reason_still_loads():
    saved = TwoStageResult(
        reasoning="r", spec=SimSpec(description="x"), extraction_attempts=1, ok=True,
        param_validation=ParamValidationResult(passed=True),
    ).model_dump(exclude={"unsupported_reason"})
    assert TwoStageResult.model_validate(saved).unsupported_reason is None


# --------------------------------------------------------------------------- #
# Source light inside the image (#600)
# --------------------------------------------------------------------------- #
# GOOD_PARAMS renders a 64 x 0.08" image, which spans +/-2.56 arcsec around (0, 0).
# Every geometry below was rendered with lenstronomy 1.14.2: the rejected ones peak
# below 0.1 background sigma, the accepted ones above 6.

_WIDE = {"numPix": 150, "deltaPix": 0.05}  # spans +/-3.75 arcsec


def _with_geometry(lens=None, source=None, data=None) -> dict:
    params = copy.deepcopy(GOOD_PARAMS)
    params["kwargs_lens"][0].update(lens or {})
    params["kwargs_source"][0].update(source or {})
    params["kwargs_data"].update(data or {})
    params["kwargs_psf"]["pixel_size"] = params["kwargs_data"]["deltaPix"]
    return params


def _at(x, y) -> dict:
    return {"center_x": x, "center_y": y}


@pytest.mark.parametrize("geometry", [
    pytest.param({"lens": {"theta_E": 12.0}}, id="ring-outside"),
    pytest.param({"source": _at(40.0, 40.0)}, id="source-far-outside"),
    pytest.param({"lens": _at(40.0, 40.0), "source": _at(40.0, 40.0)}, id="lens-and-source-outside"),
    # 3" from the lens, beyond theta_E = 1: its one image sits at 4".
    pytest.param({"source": _at(3.0, 0.0)}, id="source-just-outside"),
    pytest.param({"lens": {"e1": 0.3}, "source": _at(4.5, 0.0)}, id="elliptical-lens"),
    pytest.param({"source": _at(0.0, 4.8), "data": _WIDE}, id="150px"),
])
def test_validator_rejects_a_source_whose_light_misses_the_image(geometry):
    res = validate_parameters(LensParameterSet.model_validate(_with_geometry(**geometry)))
    assert res.passed is False
    assert res.checks["source_in_field"] is False
    # The SNR estimate does not see this: only the new check fails.
    assert [name for name, passed in res.checks.items() if not passed] == ["source_in_field"]


@pytest.mark.parametrize("geometry", [
    pytest.param({}, id="good-params"),
    pytest.param({"lens": {"theta_E": 2.5}}, id="large-ring"),
    pytest.param({"source": _at(0.8, -0.3)}, id="source-inside-ring"),
    pytest.param({"lens": _at(2.0, 2.0)}, id="off-centre-lens"),
    pytest.param({"lens": {"theta_E": 5.0}, "source": _at(2.0, 3.0)}, id="counter-image"),
    pytest.param({"lens": {"theta_E": 0.2, **_at(0.6, 0.0)}, "source": _at(-1.8, 0.0)}, id="near-edge"),
    # An elliptical lens with the source near the edge, where the SIS is roughest.
    pytest.param({"lens": {"e1": 0.3}, "source": _at(-2.0, 0.0)}, id="elliptical-near-edge"),
    # Renders at 17 sigma, though the two images of an SIS would both miss the field.
    pytest.param({"lens": {"theta_E": 3.65, "e1": 0.28, "e2": 0.32, **_at(-0.27, -5.05)},
                  "source": _at(3.07, 0.09), "data": _WIDE}, id="strongly-elliptical"),
    pytest.param({"source": _at(0.0, 2.6), "data": _WIDE}, id="150px-near-edge"),
    pytest.param({"lens": {"e1": 0.3}, "source": _at(2.6, 0.0), "data": _WIDE}, id="150px-elliptical-near-edge"),
])
def test_validator_accepts_a_source_whose_light_reaches_the_image(geometry):
    res = validate_parameters(LensParameterSet.model_validate(_with_geometry(**geometry)))
    assert res.checks["source_in_field"] is True, res.messages


def test_validator_source_check_without_a_theta_e_lens():
    params = copy.deepcopy(GOOD_PARAMS)
    params["lens_model_list"] = ["NFW"]
    params["kwargs_lens"] = [{"Rs": 5.0, "alpha_Rs": 1.0}]
    assert validate_parameters(LensParameterSet.model_validate(params)).checks["source_in_field"] is True
    params["kwargs_source"][0].update(_at(10.0, 0.0))
    assert validate_parameters(LensParameterSet.model_validate(params)).checks["source_in_field"] is False
    # The source is 4" out, but a strong NFW bends its light into the image (44 sigma).
    params["kwargs_lens"] = [{"Rs": 1.7, "alpha_Rs": 3.6, **_at(0.45, -2.95)}]
    params["kwargs_source"][0].update(_at(0.0, -4.0))
    assert validate_parameters(LensParameterSet.model_validate(params)).checks["source_in_field"] is True


@pytest.mark.parametrize("radius, deflection", [
    (0.001, 0.0168240507), (0.3, 1.3041787949), (1.7, 2.3), (5.0, 2.1104810268), (40.0, 0.8059848473),
])
def test_nfw_deflection_matches_lenstronomy(radius, deflection):
    # Reference: lenstronomy 1.14.2, NFW().derivatives(radius, 0, Rs=1.7, alpha_Rs=2.3)[0].
    assert _nfw_deflection(radius, 1.7, 2.3) == pytest.approx(deflection, rel=1e-8)


@pytest.mark.parametrize("slope, radius, deflection", [
    (1.5, 0.1, 0.1732050808), (1.5, 6.0, 1.3416407865), (2.0, 6.0, 0.3), (2.5, 0.1, 0.5196152423), (2.5, 6.0, 0.0670820393),
])
def test_epl_deflection_matches_lenstronomy(slope, radius, deflection):
    # Reference: lenstronomy 1.14.2, EPL().derivatives(radius, 0, theta_E=0.3, gamma=slope, e1=0, e2=0)[0].
    assert _epl_deflection(radius, 0.3, slope) == pytest.approx(deflection, rel=1e-6)


def _with_lenses(names, lenses, source) -> LensParameterSet:
    params = _with_geometry(source=source)
    params["lens_model_list"], params["kwargs_lens"] = names, copy.deepcopy(lenses)
    return LensParameterSet.model_validate(params)


def _source_check(params, ranges=None) -> bool:
    return validate_parameters(params, ranges).checks["source_in_field"]


_SHALLOW_EPL = {"theta_E": 0.3, "gamma": 1.5, "e1": 0.0, "e2": 0.0, **_at(8.5, 0.0)}


def test_validator_source_check_follows_a_shallow_epl():
    # A slope below 2 bends light more the further it is from the lens: this lens is 6"
    # outside the image and still brings the source in (42 sigma). An SIS would not (0 sigma).
    params = _with_lenses(["EPL"], [_SHALLOW_EPL], {"amp": 60.0, "R_sersic": 0.05, "n_sersic": 1.0,
                                                    "e1": 0.0, "e2": 0.0, **_at(3.6, 0.0)})
    params.kwargs_psf.fwhm = 0.1
    assert _source_check(params) is True
    params.kwargs_lens[0]["gamma"] = 2.0
    assert _source_check(params) is False


def _epl_set(lens, source) -> LensParameterSet:
    params = _with_lenses(["EPL"], [{"e1": 0.0, "e2": 0.0, **lens}],
                          {"n_sersic": 1.0, "e1": 0.0, "e2": 0.0, **source})
    params.kwargs_data.deltaPix = params.kwargs_psf.pixel_size = 0.1
    params.kwargs_psf.fwhm = 0.12
    return params


def test_validator_source_check_reaches_a_lens_far_outside():
    # 34 sigma: the deflection grows with the distance to the lens, here 8" from the centre,
    # so the search area has to allow for where the lens sits.
    assert _source_check(_epl_set({"theta_E": 0.6, "gamma": 1.4, **_at(8.0, 0.0)},
                                  {"amp": 20.0, "R_sersic": 0.07, **_at(3.6, 0.0)})) is True


@pytest.mark.parametrize("slope", [0.9, -400.0, 400.0])
def test_validator_source_check_passes_an_epl_slope_it_does_not_trace(slope):
    # Slope 0.9 renders at 38 sigma; the extreme slopes must not overflow.
    assert _source_check(_epl_set({"theta_E": 0.8, "gamma": slope, **_at(0.0, 4.0)},
                                  {"amp": 10.0, "R_sersic": 0.08, **_at(0.0, 4.6)})) is True


def test_validator_source_check_follows_a_steep_epl():
    # A slope above 2 bends light more than theta_E close to the lens, so the image can sit
    # further than theta_E from its source (23 sigma). An SIS would put it outside.
    lens = {"theta_E": 3.8, "gamma": 2.6, "e1": 0.1, "e2": 0.0, **_at(1.2, -1.7)}
    assert _source_check(_with_lenses(["EPL"], [lens], _at(1.1, -5.0))) is True


def test_validator_source_check_allows_for_ellipticity():
    # 35 sigma, and only the ellipticity margin keeps it.
    params = LensParameterSet.model_validate(_with_geometry(
        lens={"theta_E": 5.866794066449155, "e1": 0.2994511393601538, "e2": 0.09258448756289969,
              **_at(6.403560604397106, 6.40257715739195)},
        source=_at(-1.7926136429539086, 0.7143824913690278), data={"numPix": 100, "deltaPix": 0.1}))
    assert _source_check(params) is True
    assert _source_check(params, ValidationRanges(source_margin_ellipticity=0.0)) is False


def test_validator_ellipticity_margin_grows_with_the_deflection():
    # 57 sigma. Far from a shallow lens the deflection is several theta_E, and so is
    # the shift the ellipticity causes: |e| * theta_E alone would reject this.
    lens = {"theta_E": 1.6, "gamma": 1.3, "e1": 0.45, "e2": -0.16, **_at(11.4, 0.5)}
    assert _source_check(_with_lenses(["EPL"], [lens], _at(2.6, 1.0))) is True


def test_validator_source_check_follows_the_shear():
    # 46 sigma: the light reaches the image only through the shear, and only with this sign.
    sie = {"theta_E": 0.8, "e1": 0.1, "e2": 0.0, **_at(0.8, -1.9)}
    source = _at(3.6, 1.4)
    shear, flipped = {"gamma1": -0.3, "gamma2": -0.3}, {"gamma1": 0.3, "gamma2": 0.3}
    assert _source_check(_with_lenses(["SIE", "SHEAR"], [sie, shear], source)) is True
    assert _source_check(_with_lenses(["SIE", "SHEAR"], [sie, flipped], source)) is False
    assert _source_check(_with_lenses(["SIE"], [sie], source)) is False


def test_validator_source_check_uses_every_lens():
    # Neither lens alone brings this source's light into the image; both together do (55 sigma).
    sie = {"theta_E": 2.7, "e1": 0.1, "e2": 0.0, **_at(-1.8, 3.8)}
    sis = {"theta_E": 3.6, **_at(-3.7, -1.8)}
    source = _at(-4.1, 1.5)
    assert _source_check(_with_lenses(["SIE", "SIS"], [sie, sis], source)) is True
    assert _source_check(_with_lenses(["SIE"], [sie], source)) is False
    assert _source_check(_with_lenses(["SIS"], [sis], source)) is False


def test_validator_source_check_needs_one_source_in_view():
    params = _with_geometry(source=_at(40.0, 40.0))
    params["source_model_list"] = ["SERSIC_ELLIPSE", "SERSIC_ELLIPSE"]
    params["kwargs_source"].append({**params["kwargs_source"][0], **_at(0.05, 0.05)})
    assert validate_parameters(LensParameterSet.model_validate(params)).checks["source_in_field"] is True
    params["kwargs_source"][1].update(_at(-30.0, 0.0))
    res = validate_parameters(LensParameterSet.model_validate(params))
    assert res.snr_estimate is None and "snr" not in res.checks  # no source in view, no estimate
    assert res.checks["source_in_field"] is False
    message = next(m for m in res.messages if "source light" in m)
    assert "kwargs_source[0] at (40, 40)" in message and "kwargs_source[1] at (-30, 0)" in message


@pytest.mark.parametrize("field", ["exposure_time", "background_rms"])
def test_validator_source_check_runs_when_the_snr_is_skipped(field):
    params = _with_geometry(source=_at(40.0, 40.0), data={field: None})
    res = validate_parameters(LensParameterSet.model_validate(params))
    assert res.snr_estimate is None and "snr" not in res.checks
    assert res.checks["source_in_field"] is False
    # The message names what the extraction retry has to fix.
    message = next(m for m in res.messages if "source light" in m)
    assert "kwargs_source[0] at (40, 40)" in message and "= 2.56 arcsec" in message


def test_validator_source_margin_is_configurable():
    params = LensParameterSet.model_validate(_with_geometry(source=_at(3.0, 0.0)))
    wide = validate_parameters(params, ValidationRanges(source_margin_sizes=10.0))
    assert wide.checks["source_in_field"] is True


def _notes(params, ranges=None) -> list[str]:
    return validate_parameters(LensParameterSet.model_validate(params), ranges).notes


def test_validator_strongly_lensed_set_has_no_note():
    res = validate_parameters(LensParameterSet.model_validate(GOOD_PARAMS))
    assert res.notes == []
    # An empty list is left out, so results saved before the field existed look the same.
    assert list(res.model_dump()) == ["passed", "checks", "messages", "snr_estimate"]
    assert list(json.loads(res.model_dump_json())) == ["passed", "checks", "messages", "snr_estimate"]


@pytest.mark.parametrize("center_x", [1.5, 2.0])
def test_validator_notes_a_source_too_far_out_for_a_second_image(center_x):
    # lenstronomy 1.14.2's lens equation solver finds one image for both.
    good = validate_parameters(LensParameterSet.model_validate(GOOD_PARAMS))
    res = validate_parameters(LensParameterSet.model_validate(_with_geometry(source=_at(center_x, 0.05))))
    assert res.passed is True
    assert res.checks == good.checks
    assert res.messages == []
    assert len(res.notes) == 1
    assert f"{center_x:g} arcsec from the lens" in res.notes[0]
    assert "theta_E = 1 arcsec" in res.notes[0] and "R_sersic = 0.3 arcsec" in res.notes[0]
    assert "will probably show a single image" in res.notes[0]
    assert json.loads(res.model_dump_json())["notes"] == res.notes


def test_validator_single_image_note_needs_theta_e_plus_one_source_size():
    # theta_E = 1 and R_sersic = 0.3, so the limit is 1.3 arcsec from the lens, wherever it is.
    lens = _at(0.2, -0.1)
    inside, outside = _at(1.49, -0.1), _at(1.51, -0.1)
    assert _notes(_with_geometry(lens=lens, source=inside)) == []
    assert len(_notes(_with_geometry(lens=lens, source=outside))) == 1
    assert len(_notes(_with_geometry(lens=lens, source=inside),
                      ValidationRanges(single_image_margin_sizes=0.5))) == 1
    assert _notes(_with_geometry(lens=lens, source=outside), ValidationRanges(single_image_margin_sizes=2.0)) == []


def test_validator_single_image_note_uses_a_gaussian_sources_sigma():
    params = _with_geometry()
    params["source_model_list"] = ["GAUSSIAN"]
    for x, count in ((1.15, 0), (1.25, 1)):
        params["kwargs_source"] = [{"amp": 10.0, "sigma": 0.2, **_at(x, 0.0)}]
        assert len(_notes(params)) == count
    assert "sigma = 0.2 arcsec" in _notes(params)[0]


def test_validator_single_image_note_needs_every_source_far_out():
    params = _with_geometry(source=_at(2.0, 0.05))
    params["source_model_list"] = ["SERSIC_ELLIPSE", "SERSIC_ELLIPSE"]
    params["kwargs_source"].append({**params["kwargs_source"][0], **_at(-1.8, 0.0)})
    (note,) = _notes(params)
    assert "kwargs_source[0] is 2 arcsec" in note and "kwargs_source[1] is 1.8 arcsec" in note
    params["kwargs_source"][1].update(_at(0.05, 0.05))
    assert _notes(params) == []


_FAR_SOURCE = _at(2.0, 0.05)
_SIE = {"theta_E": 1.0, "e1": 0.1, "e2": 0.0, **_at(0.0, 0.0)}
_SIS = {"theta_E": 1.0, **_at(0.0, 0.0)}
_SHEAR = {"gamma1": 0.05, "gamma2": 0.02}


@pytest.mark.parametrize("names,lenses", [
    (["SIS"], [_SIS]),
    (["SIE", "SHEAR"], [_SIE, _SHEAR]),
    (["SHEAR", "SIS"], [_SHEAR, _SIS]),
])
def test_validator_single_image_note_covers_one_lens_with_or_without_shear(names, lenses):
    assert len(validate_parameters(_with_lenses(names, lenses, _FAR_SOURCE)).notes) == 1


@pytest.mark.parametrize("names,lenses", [
    (["EPL"], [{**_SIE, "gamma": 2.0}]),
    (["NFW"], [{"Rs": 5.0, "alpha_Rs": 1.0, **_at(0.0, 0.0)}]),
    (["SIE", "SIS"], [_SIE, {"theta_E": 0.3, **_at(-0.5, 0.0)}]),
    (["SIE", "NFW"], [_SIE, {"Rs": 5.0, "alpha_Rs": 0.1, **_at(0.0, 0.0)}]),
    (["SIE", "EPL", "SHEAR"], [_SIE, {**_SIE, "gamma": 2.0}, _SHEAR]),
    (["SHEAR"], [_SHEAR]),
])
def test_validator_single_image_note_skips_other_lens_lists(names, lenses):
    assert validate_parameters(_with_lenses(names, lenses, _FAR_SOURCE)).notes == []


@pytest.mark.parametrize("changes", [
    pytest.param({"lens": {"theta_E": 0.0}}, id="zero-theta_E"),
    pytest.param({"lens": {"theta_E": -1.0}}, id="negative-theta_E"),
    pytest.param({"source": {"R_sersic": 0.0}}, id="zero-size"),
    pytest.param({"source": {"R_sersic": -0.3}}, id="negative-size"),
    pytest.param({"source": {"amp": math.inf}}, id="infinite-amp"),
    pytest.param({"lens": {"center_y": math.nan}}, id="nan-centre"),
])
def test_validator_single_image_note_is_skipped_for_unusable_values(changes):
    source = {**_at(1.5, 0.05), **changes.get("source", {})}  # noted without the change
    res = validate_parameters(LensParameterSet.model_validate(_with_geometry(lens=changes.get("lens"), source=source)))
    assert res.passed is False
    assert res.checks.get("source_in_field") is not False  # so that isn't why the note is skipped
    assert res.notes == []


@pytest.mark.parametrize("key", ["kwargs_lens", "kwargs_source"])
def test_validator_single_image_note_is_skipped_for_unpaired_lists(key):
    params = _with_geometry(source=_FAR_SOURCE)
    assert len(_notes(params)) == 1
    params[key] = params[key] * 2
    assert _notes(params) == []


def test_validator_single_image_note_is_skipped_when_the_light_misses_the_image():
    # That render holds only noise, so it doesn't show a single image either.
    res = validate_parameters(LensParameterSet.model_validate(_with_geometry(source=_at(3.0, 0.0))))
    assert res.checks["source_in_field"] is False
    assert res.notes == []


@pytest.mark.parametrize("center_x,shown", [(0.05, False), (2.0, True)])
def test_codegen_demo_prints_the_notes(center_x, shown, monkeypatch, capsys):
    from scripts import simulation_codegen_demo as demo

    validation = validate_parameters(LensParameterSet.model_validate(_with_geometry(source=_at(center_x, 0.05))))

    async def fake_run(self, spec):
        return TwoStageResult(reasoning="", spec=spec, param_validation=validation, extraction_attempts=1, ok=False)

    monkeypatch.setattr(TwoStageSimulationAgent, "run", fake_run)
    monkeypatch.setattr(sys, "argv", ["simulation_codegen_demo.py", "--two-stage"])
    asyncio.run(demo.main())
    out = capsys.readouterr().out
    assert ("  note: Probably not strongly lensed" in out) is shown
