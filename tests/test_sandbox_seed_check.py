"""The sandbox seed check (#422, milestone 3) follows dlens's seeding.

``sandbox/seed_check.py`` runs in the sandbox image, which has no ``dlens``, so
it carries its own copy of the seed rule, the ``SimConfig`` defaults and the
DeepLenseSim call sequence. These tests check that the copies match ``dlens``.
The call-sequence test compares both renders against a fake ``DeepLens``, so it
runs offline. The last one renders with the real DeepLenseSim and is skipped when
it is not installed, so offline CI never imports it.
"""

from __future__ import annotations

import importlib.util
import sys
import types
from pathlib import Path

import numpy as np
import pytest

from dlens.schemas import SimConfig, SimModelConfig, SubstructureType
from dlens.tools._sim_backends import DeepLensBackend, image_seed

_SCRIPT = Path(__file__).resolve().parents[1] / "sandbox" / "seed_check.py"
_spec = importlib.util.spec_from_file_location("sandbox_seed_check", _SCRIPT)
seed_check = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(seed_check)


def _cfg(model: SimModelConfig, substructure: SubstructureType, **kw) -> SimConfig:
    vortex = substructure == SubstructureType.VORTEX
    return SimConfig(
        substructure_type=substructure,
        model_config_name=model,
        axion_mass=seed_check.AXION_MASS if vortex else None,
        **kw,
    )


@pytest.mark.parametrize("base, index", [(0, 0), (422, 1), (2**64 + 5, 99)])
def test_seed_rule_matches_dlens(base, index):
    assert np.array_equal(seed_check.image_seed(base, index), image_seed(base, index))


def test_defaults_match_simconfig():
    cfg = _cfg(SimModelConfig.MODEL_I, SubstructureType.VORTEX)
    assert seed_check.COSMOLOGY == cfg.cosmology.model_dump()
    assert (seed_check.Z_HALO, seed_check.Z_SOURCE) == (cfg.z_halo, cfg.z_source)
    assert (seed_check.HALO_MASS, seed_check.VORTEX_MASS) == (
        cfg.halo_mass,
        cfg.vortex_mass,
    )


def test_names_match_enums():
    assert seed_check.MODELS == tuple(m.value for m in SimModelConfig)
    assert seed_check.SUBSTRUCTURES == tuple(s.value for s in SubstructureType)


def test_exits_with_2_without_deeplense(monkeypatch):
    monkeypatch.setattr(seed_check, "deeplense_available", lambda: False)
    assert seed_check.main() == 2


@pytest.mark.parametrize("model", list(SimModelConfig))
@pytest.mark.parametrize("substructure", list(SubstructureType))
def test_matches_deeplens_backend(model, substructure):
    pytest.importorskip("deeplense.lens")
    images = DeepLensBackend().generate(
        _cfg(model, substructure, num_images=2), seed=seed_check.SEED
    )
    for index, image in enumerate(images):
        expected = seed_check.seeded_render(
            seed_check.SEED, index, model.value, substructure.value
        )
        assert np.array_equal(image, expected)


# --- Render call-sequence parity (offline, fake deeplense) -------------------


def _install_recording_deeplense(monkeypatch, calls):
    """Install a fake ``deeplense`` and lenstronomy ``HST`` that log every call.

    Each entry is ``(name, args, kwargs)``; assigning ``kwargs_single_band``
    (Model_III) is logged too. ``image_real`` is drawn from the global NumPy
    state, so the returned array also reflects the seeding.
    """

    class RecordingDeepLens:
        def __init__(self, *args, **kwargs):
            calls.append(("DeepLens", args, kwargs))

        def __getattr__(self, name):
            # Any method the render calls is recorded with its arguments.
            def method(*args, **kwargs):
                calls.append((name, args, kwargs))

            return method

        def __setattr__(self, name, value):
            calls.append((f"{name} =", (value,), {}))

        @property
        def image_real(self):
            return np.random.random((4, 4))

    class RecordingHST:
        def __init__(self, *args, **kwargs):
            calls.append(("HST", args, kwargs))

        def kwargs_single_band(self):
            calls.append(("kwargs_single_band()", (), {}))
            return {"fake": "hst-band"}

    deeplense = types.ModuleType("deeplense")
    lens_mod = types.ModuleType("deeplense.lens")
    lens_mod.DeepLens = RecordingDeepLens
    deeplense.lens = lens_mod
    monkeypatch.setitem(sys.modules, "deeplense", deeplense)
    monkeypatch.setitem(sys.modules, "deeplense.lens", lens_mod)

    hst_name = "lenstronomy.SimulationAPI.ObservationConfig.HST"
    parts = hst_name.split(".")
    for i in range(1, len(parts) + 1):
        name = ".".join(parts[:i])
        module = types.ModuleType(name)
        module.__path__ = []  # mark it as a package
        monkeypatch.setitem(sys.modules, name, module)
        if i > 1:
            setattr(sys.modules[".".join(parts[: i - 1])], parts[i - 1], module)
    sys.modules[hst_name].HST = RecordingHST


def _recorded(calls, run):
    """Run ``run`` from a fixed global state; return its calls and image."""
    calls.clear()
    np.random.seed(image_seed(seed_check.SEED, 0))
    image = run()
    return list(calls), image


@pytest.mark.parametrize("model", list(SimModelConfig))
@pytest.mark.parametrize("substructure", list(SubstructureType))
def test_render_call_sequence_matches_deeplens_backend(
    monkeypatch, model, substructure
):
    calls = []
    _install_recording_deeplense(monkeypatch, calls)

    backend_calls, backend_image = _recorded(
        calls,
        lambda: DeepLensBackend._render_one(
            _cfg(model, substructure), sys.modules["deeplense.lens"].DeepLens
        ),
    )
    script_calls, script_image = _recorded(
        calls, lambda: seed_check.render(model.value, substructure.value)
    )

    assert backend_calls[0][0] == "DeepLens"
    assert backend_calls == script_calls
    assert np.array_equal(backend_image, script_image)
