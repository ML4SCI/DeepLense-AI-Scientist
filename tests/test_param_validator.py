"""Profile shape bounds in validate_parameters (#142)."""

from __future__ import annotations

import copy

import pytest

from dlens.agents._scripted_param_extraction import GOOD_PARAMS
from dlens.schemas._lens_params import LensParameterSet
from dlens.tools._param_validator import validate_parameters


def _validate(mutate=None):
    params = copy.deepcopy(GOOD_PARAMS)
    if mutate is not None:
        mutate(params)
    return validate_parameters(LensParameterSet.model_validate(params))


def test_good_params_still_pass():
    result = _validate()
    assert result.passed, result.messages


def test_epl_with_invalid_slope_fails():
    def mutate(p):
        p["lens_model_list"] = ["EPL"]
        p["kwargs_lens"] = [{"theta_E": 1.0, "gamma": -5.0, "e1": 0.1, "e2": 0.0}]

    result = _validate(mutate)

    assert not result.passed
    assert any("gamma" in message and "EPL" in message for message in result.messages)


def test_epl_at_gamma_one_fails():
    def mutate(p):
        p["lens_model_list"] = ["EPL"]
        p["kwargs_lens"] = [{"theta_E": 1.0, "gamma": 1.0, "e1": 0.1, "e2": 0.0}]

    assert not _validate(mutate).passed


def test_epl_with_physical_slope_passes():
    def mutate(p):
        p["lens_model_list"] = ["EPL"]
        p["kwargs_lens"] = [{"theta_E": 1.0, "gamma": 2.0, "e1": 0.1, "e2": 0.0}]

    assert _validate(mutate).passed


@pytest.mark.parametrize(
    "kwargs",
    [{"Rs": 0.0, "alpha_Rs": -5.0}, {"Rs": 0.5, "alpha_Rs": 0.0}, {"Rs": -1.0, "alpha_Rs": 2.0}],
    ids=["zero-Rs-negative-alpha", "zero-alpha", "negative-Rs"],
)
def test_nfw_with_non_positive_parameters_fails(kwargs):
    def mutate(p):
        p["lens_model_list"] = ["NFW"]
        p["kwargs_lens"] = [dict(kwargs)]

    result = _validate(mutate)

    assert not result.passed
    assert any("NFW" in message for message in result.messages)


def test_nfw_with_positive_parameters_passes():
    def mutate(p):
        p["lens_model_list"] = ["NFW"]
        p["kwargs_lens"] = [{"Rs": 0.5, "alpha_Rs": 2.0}]

    assert _validate(mutate).passed


def test_negative_source_amplitude_fails():
    def mutate(p):
        p["kwargs_data"].update(exposure_time=None, background_rms=None)
        p["kwargs_source"][0].update(amp=-100.0)

    result = _validate(mutate)

    assert not result.passed
    assert any("amp" in message for message in result.messages)
