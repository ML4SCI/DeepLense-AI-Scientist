"""The sandbox seed check (#422, milestone 3) follows dlens's seeding.

``sandbox/seed_check.py`` runs in the sandbox image, which has no ``dlens``, so
it carries its own copy of the seed rule, the ``SimConfig`` defaults and the
DeepLenseSim call sequence. These tests check that the copies match ``dlens``.
The last one renders with the real DeepLenseSim and is skipped when it is not
installed, so offline CI never imports it.
"""

from __future__ import annotations

import importlib.util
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
