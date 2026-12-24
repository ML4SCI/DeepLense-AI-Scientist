"""Edge-value tests for every range limit in validate_parameters.

Each case sits exactly on one bound documented in ValidationRanges, so flipping
a `<` to `<=` (or `>` to `>=`) changes the result of the named check. We assert
the named check rather than ``res.passed`` because other checks (notably SNR)
may fail at some of these edges, and new checks may be added later.
"""

from __future__ import annotations

import copy

import pytest

from dlens.agents._scripted_param_extraction import GOOD_PARAMS
from dlens.schemas._lens_params import LensParameterSet
from dlens.tools._param_validator import validate_parameters


def _validate(changes: dict):
    data = copy.deepcopy(GOOD_PARAMS)
    for path, value in changes.items():
        *parents, last = path.split("__")
        target = data
        for key in parents:
            target = target[int(key)] if key.isdigit() else target[key]
        target[int(last) if last.isdigit() else last] = value
    return validate_parameters(LensParameterSet.model_validate(data))


EDGE_CASES = [
    # (id, changes, check name, expected result, expected message fragment)
    (
        "z_lens_lower",
        {"z_lens": 0.0},
        "z_lens_range",
        False,
        "z_lens=0.0 outside (0, 5.0)",
    ),
    (
        "z_lens_upper",
        {"z_lens": 5.0, "z_source": 6.0},
        "z_lens_range",
        False,
        "z_lens=5.0 outside (0, 5.0)",
    ),
    (
        "z_source_lower",
        {"z_source": 0.0},
        "z_source_range",
        False,
        "z_source=0.0 outside (0, 10.0)",
    ),
    (
        "z_source_upper",
        {"z_source": 10.0},
        "z_source_range",
        False,
        "z_source=10.0 outside (0, 10.0)",
    ),
    (
        "redshift_order_equal",
        {"z_lens": 1.0, "z_source": 1.0},
        "redshift_order",
        False,
        "must be strictly less",
    ),
    (
        "lens_pairing_empty",
        {
            "lens_model_list": [],
            "kwargs_lens": [],
            "source_model_list": [],
            "kwargs_source": [],
        },
        "lens_pairing",
        False,
        "lens_model_list has 0 profiles",
    ),
    (
        "source_pairing_empty",
        {
            "lens_model_list": [],
            "kwargs_lens": [],
            "source_model_list": [],
            "kwargs_source": [],
        },
        "source_pairing",
        False,
        "source_model_list has 0 profiles",
    ),
    (
        "theta_e_lower",
        {"kwargs_lens__0__theta_E": 0.12},
        "einstein_radius",
        True,
        None,
    ),
    (
        "theta_e_upper",
        {"kwargs_lens__0__theta_E": 13.0},
        "einstein_radius",
        True,
        None,
    ),
    (
        "ellipticity_degenerate",
        {"kwargs_lens__0__e1": 1.0},
        "ellipticity",
        False,
        "no positive axis ratio",
    ),
    (
        "ellipticity_upper",
        {"kwargs_lens__0__e1": 0.5},
        "ellipticity",
        True,
        None,
    ),
    (
        "n_sersic_lower",
        {"kwargs_source__0__n_sersic": 0.36},
        "sersic_index",
        True,
        None,
    ),
    (
        "n_sersic_upper",
        {"kwargs_source__0__n_sersic": 8.0},
        "sersic_index",
        True,
        None,
    ),
    (
        "sersic_radius_lower",
        {"kwargs_source__0__R_sersic": 0.0},
        "sersic_radius",
        False,
        "R_sersic=0.0 must be positive",
    ),
    (
        "numpix_lower",
        {"kwargs_data__numPix": 16},
        "numpix",
        True,
        None,
    ),
    (
        "numpix_upper",
        {"kwargs_data__numPix": 1024},
        "numpix",
        True,
        None,
    ),
    (
        "deltapix_lower",
        {"kwargs_data__deltaPix": 0.01, "kwargs_psf__pixel_size": 0.01},
        "deltapix",
        True,
        None,
    ),
    (
        "deltapix_upper",
        {"kwargs_data__deltaPix": 0.5, "kwargs_psf__pixel_size": 0.5},
        "deltapix",
        True,
        None,
    ),
    (
        "psf_fwhm_lower",
        {"kwargs_psf__fwhm": 0.0},
        "psf_fwhm",
        False,
        "GAUSSIAN PSF requires positive fwhm",
    ),
    (
        "halo_mass_lower",
        {"halo_mass": 1e10},
        "halo_mass",
        True,
        None,
    ),
    (
        "halo_mass_upper",
        {"halo_mass": 1e14},
        "halo_mass",
        True,
        None,
    ),
    (
        "axion_mass_lower",
        {"axion_mass": 1e-24},
        "axion_mass",
        True,
        None,
    ),
    (
        "axion_mass_upper",
        {"axion_mass": 1e-22},
        "axion_mass",
        True,
        None,
    ),
    (
        "vortex_mass_lower",
        {"vortex_mass": 1e9},
        "vortex_mass",
        True,
        None,
    ),
    (
        "vortex_mass_upper",
        {"vortex_mass": 1e12},
        "vortex_mass",
        True,
        None,
    ),
]


@pytest.mark.parametrize(
    ("changes", "check_name", "expected", "message_fragment"),
    [case[1:] for case in EDGE_CASES],
    ids=[case[0] for case in EDGE_CASES],
)
def test_validate_parameters_edge(changes, check_name, expected, message_fragment):
    res = _validate(changes)
    assert res.checks[check_name] is expected
    if message_fragment is not None:
        assert any(message_fragment in m for m in res.messages), res.messages
