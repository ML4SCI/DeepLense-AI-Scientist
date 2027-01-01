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

RECORDED_SHA256 = "f8cdd17c901e45c38e88e9f3d7de56d9c5bab9ee35a6f66817452315e9d49dc0"
RECORDED_SUM = 161.80520726185625
SUM_RTOL = 1e-6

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
if image.shape != (num_pix, num_pix):
    raise SystemExit(f"unexpected render shape: {image.shape}")
if not np.isfinite(image).all():
    raise SystemExit("render contains non-finite values")
if not np.any(image):
    raise SystemExit("render is empty")

image_sum = float(image.sum())
matches_recorded_sum = bool(
    np.isclose(image_sum, RECORDED_SUM, rtol=SUM_RTOL, atol=0.0)
)
if not matches_recorded_sum:
    raise SystemExit(
        f"unexpected render sum: {image_sum!r} "
        f"(expected {RECORDED_SUM!r} within rtol={SUM_RTOL})"
    )

sha256 = hashlib.sha256(image.view(np.uint8)).hexdigest()
result = {
    "shape": image.shape,
    "dtype": str(image.dtype),
    "sha256": sha256,
    "sum": image_sum,
    "matches_recorded_sum": matches_recorded_sum,
    "matches_recorded_sha256": sha256 == RECORDED_SHA256,
}
print(json.dumps(result))
