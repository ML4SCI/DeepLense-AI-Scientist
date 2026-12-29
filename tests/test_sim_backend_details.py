import io
import re
from types import SimpleNamespace

import numpy as np
import pytest

from dlens.schemas import SimConfig
from dlens.tools._sandbox import ExecResult
from dlens.tools._sim_backends import DeepLensDockerBackend, MockBackend

def test_failed_render_rejects_valid_images():
    buf = io.BytesIO()
    np.save(buf, np.ones((2, 64, 64)), allow_pickle=False)

    result = ExecResult(ok=False, output=buf.getvalue(), error="exit code 1")
    sandbox = SimpleNamespace(run_script=lambda *args, **kwargs: result)
    config = SimConfig(
        substructure_type="cdm", num_images=2, model_config_name="Model_II"
    )

    with pytest.raises(
        RuntimeError, match="^deeplense-docker render failed: exit code 1$"
    ):
        DeepLensDockerBackend(sandbox=sandbox).generate(config)


def test_success_without_output_is_rejected():
    result = ExecResult(ok=True, output=None, error="missing image")
    sandbox = SimpleNamespace(run_script=lambda *args, **kwargs: result)
    config = SimConfig(
        substructure_type="cdm", num_images=2, model_config_name="Model_II"
    )

    with pytest.raises(
        RuntimeError, match="^deeplense-docker render failed: missing image$"
    ):
        DeepLensDockerBackend(sandbox=sandbox).generate(config)


def test_missing_output_without_error_uses_default_message():
    result = ExecResult(ok=True, output=None, error=None)
    sandbox = SimpleNamespace(run_script=lambda *args, **kwargs: result)
    config = SimConfig(
        substructure_type="cdm", num_images=2, model_config_name="Model_II"
    )

    with pytest.raises(
        RuntimeError, match="^deeplense-docker render failed: no output produced$"
    ):
        DeepLensDockerBackend(sandbox=sandbox).generate(config)

def test_wrong_spatial_shape_is_rejected():
    buf = io.BytesIO()
    np.save(buf, np.ones((2, 32, 32)), allow_pickle=False)

    result = ExecResult(ok=True, output=buf.getvalue())
    sandbox = SimpleNamespace(run_script=lambda *args, **kwargs: result)
    config = SimConfig(
        substructure_type="cdm", num_images=2, model_config_name="Model_II"
    )
    message = (
        "deeplense-docker output shape mismatch: "
        "expected (2, 64, 64), got (2, 32, 32)"
    )

    with pytest.raises(ValueError, match=rf"^{re.escape(message)}$"):
        DeepLensDockerBackend(sandbox=sandbox).generate(config)


def test_fractional_seed_is_rejected():
    buf = io.BytesIO()
    np.save(buf, np.ones((2, 64, 64)), allow_pickle=False)

    result = ExecResult(ok=True, output=buf.getvalue())
    sandbox = SimpleNamespace(run_script=lambda *args, **kwargs: result)
    config = SimConfig(
        substructure_type="cdm", num_images=2, model_config_name="Model_II"
    )
    message = "seed must be a non-negative integer, got 1.5"

    with pytest.raises(ValueError, match=rf"^{re.escape(message)}$"):
        DeepLensDockerBackend(sandbox=sandbox).generate(config, seed=1.5)

def _mock_image(kind):
    config = SimConfig(
        substructure_type=kind,
        num_images=1,
        model_config_name="Model_II",
        axion_mass=1e-23,
    )
    return MockBackend(seed=0).generate(config)[0]


def test_cdm_differs_from_no_sub_with_same_seed():
    assert not np.array_equal(_mock_image("cdm"), _mock_image("no_sub"))


def test_vortex_differs_from_no_sub_with_same_seed():
    assert not np.array_equal(_mock_image("vortex"), _mock_image("no_sub"))