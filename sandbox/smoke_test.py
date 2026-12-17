"""Render a fixed 64x64 lens used to check sandbox image reproducibility."""

from __future__ import annotations

import hashlib
import json

import numpy as np
import lenstronomy.Util.simulation_util as sim_util
from lenstronomy.Data.imaging_data import ImageData
from lenstronomy.Data.psf import PSF
from lenstronomy.ImSim.image_model import ImageModel
from lenstronomy.LensModel.lens_model import LensModel
from lenstronomy.LightModel.light_model import LightModel

num_pix = 64
pixel_size = 0.08
data = ImageData(
    **sim_util.data_configure_simple(
        num_pix, pixel_size, exposure_time=5400.0, background_rms=0.01
    )
)
psf = PSF(psf_type="GAUSSIAN", fwhm=0.15, pixel_size=pixel_size)
model = ImageModel(
    data,
    psf,
    lens_model_class=LensModel(lens_model_list=["SIE"]),
    source_model_class=LightModel(light_model_list=["SERSIC_ELLIPSE"]),
    kwargs_numerics={"supersampling_factor": 1},
)
image = model.image(
    kwargs_lens=[
        {"theta_E": 1.0, "e1": 0.1, "e2": 0.0, "center_x": 0.0, "center_y": 0.0}
    ],
    kwargs_source=[
        {
            "amp": 12.0,
            "R_sersic": 0.3,
            "n_sersic": 1.5,
            "e1": 0.1,
            "e2": 0.0,
            "center_x": 0.05,
            "center_y": 0.05,
        }
    ],
)
image = np.ascontiguousarray(image)
print(
    json.dumps(
        {
            "shape": image.shape,
            "dtype": str(image.dtype),
            "sha256": hashlib.sha256(image.view(np.uint8)).hexdigest(),
            "sum": float(image.sum()),
        }
    )
)
