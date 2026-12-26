"""Each range check in ``validate_parameters`` at the value right on its bound.

The existing tests use values far outside each range, so nothing tells ``<``
from ``<=`` at the edge. Each case changes one value in a copy of GOOD_PARAMS
and asserts the result of the named check only, not ``res.passed``: other
checks can fail at some edges (for example the SNR estimate at n_sersic=8.0).
"""

from __future__ import annotations

import copy

import pytest

from dlens.agents._scripted_param_extraction import GOOD_PARAMS
from dlens.schemas._lens_params import LensParameterSet
from dlens.tools._param_validator import validate_parameters


def _validate(**changes):
    """Validate GOOD_PARAMS with ``changes`` applied, and return the result."""
    data = copy.deepcopy(GOOD_PARAMS)
    for path, value in changes.items():
        *parents, last = path.split("__")
        d = data
        for key in parents:
            d = d[int(key)] if key.isdigit() else d[key]
        d[int(last) if last.isdigit() else last] = value
    return validate_parameters(LensParameterSet.model_validate(data))


# (id, check name, changes, result of that check on main)
EDGE_CASES = [
    ("z_lens_0", "z_lens_range", dict(z_lens=0.0), False),
    ("z_lens_5", "z_lens_range", dict(z_lens=5.0, z_source=6.0), False),
    ("z_source_0", "z_source_range", dict(z_source=0.0), False),
    ("z_source_10", "z_source_range", dict(z_source=10.0), False),
    ("z_lens_equals_z_source", "redshift_order", dict(z_lens=1.0), False),
    (
        "no_profiles",
        "lens_pairing",
        dict(lens_model_list=[], kwargs_lens=[], source_model_list=[], kwargs_source=[]),
        False,
    ),
    ("theta_E_low", "einstein_radius", dict(kwargs_lens__0__theta_E=0.12), True),
    ("theta_E_high", "einstein_radius", dict(kwargs_lens__0__theta_E=13.0), True),
    ("ellipticity_1", "ellipticity", dict(kwargs_lens__0__e1=1.0), False),
    ("ellipticity_half", "ellipticity", dict(kwargs_lens__0__e1=0.5), True),
    ("n_sersic_low", "sersic_index", dict(kwargs_source__0__n_sersic=0.36), True),
    ("n_sersic_high", "sersic_index", dict(kwargs_source__0__n_sersic=8.0), True),
    ("R_sersic_0", "sersic_radius", dict(kwargs_source__0__R_sersic=0.0), False),
    ("numPix_low", "numpix", dict(kwargs_data__numPix=16), True),
    ("numPix_high", "numpix", dict(kwargs_data__numPix=1024), True),
    (
        "deltaPix_low",
        "deltapix",
        dict(kwargs_data__deltaPix=0.01, kwargs_psf__pixel_size=0.01),
        True,
    ),
    (
        "deltaPix_high",
        "deltapix",
        dict(kwargs_data__deltaPix=0.5, kwargs_psf__pixel_size=0.5),
        True,
    ),
    ("psf_fwhm_0", "psf_fwhm", dict(kwargs_psf__fwhm=0.0), False),
    ("halo_mass_low", "halo_mass", dict(halo_mass=1e10), True),
    ("halo_mass_high", "halo_mass", dict(halo_mass=1e14), True),
    ("axion_mass_low", "axion_mass", dict(axion_mass=1e-24), True),
    ("axion_mass_high", "axion_mass", dict(axion_mass=1e-22), True),
    ("vortex_mass_low", "vortex_mass", dict(vortex_mass=1e9), True),
    ("vortex_mass_high", "vortex_mass", dict(vortex_mass=1e12), True),
]


def test_good_params_pass():
    assert validate_parameters(LensParameterSet.model_validate(GOOD_PARAMS)).passed


@pytest.mark.parametrize(
    "check,changes,expected",
    [pytest.param(c, ch, e, id=i) for i, c, ch, e in EDGE_CASES],
)
def test_named_check_at_its_edge(check, changes, expected):
    res = _validate(**changes)
    assert res.checks[check] is expected

# Rows where the check fails at its edge: the check's own message must be reported.
# For ellipticity_1 this is the only thing that changes if "|e| >= 1" becomes "|e| > 1"
# (the fallback message is "axis ratio q = 0.00 would be extreme").
FAILING_MESSAGES = {
    "z_lens_0": "z_lens=0.0 outside (0, 5.0)",
    "z_lens_5": "z_lens=5.0 outside (0, 5.0)",
    "z_source_0": "z_source=0.0 outside (0, 10.0)",
    "z_source_10": "z_source=10.0 outside (0, 10.0)",
    "z_lens_equals_z_source": "must be strictly less than z_source=1.0",
    "no_profiles": "lens_model_list has 0 profiles but kwargs_lens has 0 dicts",
    "ellipticity_1": "has no positive axis ratio",
    "R_sersic_0": "R_sersic=0.0 must be positive",
    "psf_fwhm_0": "requires positive fwhm (got 0.0)",
}


def test_every_failing_edge_has_a_message_case():
    failing = {case_id for case_id, _, _, expected in EDGE_CASES if expected is False}
    assert failing == set(FAILING_MESSAGES)


@pytest.mark.parametrize(
    "case_id,changes,fragment",
    [
        pytest.param(case_id, changes, FAILING_MESSAGES[case_id], id=case_id)
        for case_id, _, changes, expected in EDGE_CASES
        if expected is False
    ],
)
def test_failing_edge_reports_its_own_message(case_id, changes, fragment):
    res = _validate(**changes)
    assert any(fragment in message for message in res.messages), res.messages
