"""A script that renders through DeepLenseSim's DeepLens wrapper (#116).

The wrapper never calls ImageModel.image, so nothing in the script shows that
the declared parameters reach the saved image. Those fields must stay
unresolved instead of being matched from the declarations.
"""

from __future__ import annotations

from dlens.agents._scripted_param_extraction import GOOD_PARAMS
from dlens.schemas._lens_params import LensParameterSet
from dlens.tools._code_param_check import compare_code_to_params

_PARAMS = LensParameterSet.model_validate(GOOD_PARAMS)

_DECLARATIONS = '''
import os, numpy as np
import lenstronomy.Util.simulation_util as sim_util
from lenstronomy.Data.psf import PSF
kwargs_data = sim_util.data_configure_simple(150, 0.05, exposure_time=1500.0, background_rms=0.01)
psf_class = PSF(psf_type='GAUSSIAN', fwhm=0.1, pixel_size=0.05)
lens_model_list = ['SIE']
kwargs_lens = [{'theta_E': 1.0, 'e1': 0.1, 'e2': 0.0, 'center_x': 0.0, 'center_y': 0.0}]
source_model_list = ['SERSIC_ELLIPSE']
kwargs_source = [{'amp': 12.0, 'R_sersic': 0.3, 'n_sersic': 1.5, 'e1': 0.1, 'e2': 0.0,
                  'center_x': 0.05, 'center_y': 0.05}]
'''

_WRAPPER = _DECLARATIONS + '''
from deeplense.lens import DeepLens
lens = DeepLens(); lens.make_single_halo(1e12); lens.make_no_sub()
lens.make_source_light(); lens.simple_sim()
np.save(os.environ["DLENS_OUTPUT"], lens.image_real)
'''

_ALIASED_WRAPPER = _DECLARATIONS + '''
from deeplense.lens import DeepLens as Wrapper
lens = Wrapper(); lens.make_single_halo(1e12); lens.simple_sim()
np.save(os.environ["DLENS_OUTPUT"], lens.image_real)
'''


def test_wrapper_script_does_not_pass():
    comp = compare_code_to_params(_WRAPPER, _PARAMS)

    assert not comp.passed
    assert "kwargs_lens" in comp.unresolved
    assert "kwargs_lens[0].theta_E" not in comp.matched


def test_wrapper_script_under_an_aliased_import_does_not_pass():
    comp = compare_code_to_params(_ALIASED_WRAPPER, _PARAMS)

    assert not comp.passed
    assert "kwargs_lens" in comp.unresolved


# Only the wrapper makes the render unfollowable; a script without it keeps the
# conventional-name fallback covered by tests/test_code_param_check.py.
