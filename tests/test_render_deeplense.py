"""Offline unit tests for ``sandbox/render_deeplense.py`` (#425 M1)."""

from __future__ import annotations

import importlib.util
import json
import math
import sys
import types
from pathlib import Path

import numpy as np
import pytest

from dlens.schemas import SimConfig, SimModelConfig, SubstructureType
from dlens.tools import _sim_backends

_SCRIPT_PATH = Path(__file__).resolve().parents[1] / "sandbox" / "render_deeplense.py"
_SPEC = importlib.util.spec_from_file_location("render_deeplense", _SCRIPT_PATH)
assert _SPEC is not None and _SPEC.loader is not None
render_deeplense = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(render_deeplense)


def _install_fake_deeplense(monkeypatch, *, calls: list[tuple[str, object]]):
    """Install lightweight fake ``deeplense.lens`` and ``lenstronomy`` modules."""

    class FakeDeepLens:
        def __init__(self, **kwargs):
            calls.append(("init", kwargs))
            self.kwargs_single_band = None
            self.image_real = None

        def make_single_halo(self, halo_mass):
            calls.append(("halo", halo_mass))

        def make_no_sub(self):
            calls.append(("sub", "no_sub"))

        def make_old_cdm(self):
            calls.append(("sub", "cdm"))

        def make_vortex(self, vortex_mass):
            calls.append(("sub", ("vortex", vortex_mass)))

        def make_source_light(self):
            calls.append(("source", "model_i"))

        def simple_sim(self):
            calls.append(("sim", "simple_sim"))
            # Consume global numpy RNG just like DeepLenseSim does so seeding tests see it.
            self.image_real = np.random.uniform(0.0, 1.0, size=(150, 150))

        def set_instrument(self, name):
            calls.append(("instrument", name))

        def make_source_light_mag(self):
            calls.append(("source", "mag"))

        def simple_sim_2(self):
            calls.append(("sim", "simple_sim_2"))
            self.image_real = np.random.uniform(0.0, 1.0, size=(64, 64))

    class FakeHST:
        def __init__(self, **kwargs):
            calls.append(("hst_init", kwargs))

        def kwargs_single_band(self):
            return {"band": "WFC3_F160W", "psf_type": "GAUSSIAN"}

    deeplense_pkg = types.ModuleType("deeplense")
    deeplense_lens_mod = types.ModuleType("deeplense.lens")
    deeplense_lens_mod.DeepLens = FakeDeepLens
    deeplense_pkg.lens = deeplense_lens_mod

    lenstronomy_pkg = types.ModuleType("lenstronomy")
    sim_api_mod = types.ModuleType("lenstronomy.SimulationAPI")
    obs_cfg_mod = types.ModuleType("lenstronomy.SimulationAPI.ObservationConfig")
    hst_mod = types.ModuleType("lenstronomy.SimulationAPI.ObservationConfig.HST")
    hst_mod.HST = FakeHST

    for name, mod in (
        ("deeplense", deeplense_pkg),
        ("deeplense.lens", deeplense_lens_mod),
        ("lenstronomy", lenstronomy_pkg),
        ("lenstronomy.SimulationAPI", sim_api_mod),
        ("lenstronomy.SimulationAPI.ObservationConfig", obs_cfg_mod),
        ("lenstronomy.SimulationAPI.ObservationConfig.HST", hst_mod),
    ):
        monkeypatch.setitem(sys.modules, name, mod)


def _base_payload(**overrides):
    payload = {
        "substructure_type": "no_sub",
        "model_config_name": "Model_I",
        "num_images": 2,
        "halo_mass": 1e12,
        "z_halo": 0.5,
        "z_source": 1.0,
        "axion_mass": None,
        "vortex_mass": 3e10,
        "cosmology": {"H0": 70.0, "Om0": 0.3, "Ob0": 0.05},
        "seed": None,
    }
    payload.update(overrides)
    return payload


def test_image_seed_matches_sim_backends():
    for base in (0, 7, 42, 2**31 + 9):
        for index in (0, 1, 15):
            assert np.array_equal(
                render_deeplense.image_seed(base, index),
                _sim_backends.image_seed(base, index),
            )


@pytest.mark.parametrize(
    ("model", "sub", "expected_shape", "expected_sim"),
    [
        ("Model_I", "no_sub", (2, 150, 150), "simple_sim"),
        ("Model_II", "cdm", (2, 64, 64), "simple_sim_2"),
        ("Model_III", "vortex", (2, 64, 64), "simple_sim_2"),
    ],
)
def test_render_stack_models_and_substructures(
    monkeypatch, model, sub, expected_shape, expected_sim
):
    calls: list[tuple[str, object]] = []
    _install_fake_deeplense(monkeypatch, calls=calls)
    extra = {"axion_mass": 1e-23} if sub == "vortex" else {}

    stack = render_deeplense.render_stack(
        _base_payload(model_config_name=model, substructure_type=sub, **extra)
    )

    assert stack.shape == expected_shape
    assert any(c == ("sim", expected_sim) for c in calls)
    if model == "Model_II":
        assert ("instrument", "Euclid") in calls
    if model == "Model_III":
        assert ("hst_init", {"band": "WFC3_F160W", "psf_type": "GAUSSIAN"}) in calls
    if sub == "vortex":
        assert calls[0][1]["axion_mass"] == 1e-23
        assert ("sub", ("vortex", 3e10)) in calls


def test_seeded_batch_matches_single_image_and_restores_global_rng(monkeypatch):
    calls: list[tuple[str, object]] = []
    _install_fake_deeplense(monkeypatch, calls=calls)

    np.random.seed(999)
    sentinel_before = np.random.get_state()
    expected_next = np.random.random()
    np.random.set_state(sentinel_before)

    batch = render_deeplense.render_stack(_base_payload(num_images=3, seed=42))
    assert np.random.random() == expected_next

    assert not np.array_equal(batch[0], batch[1])
    with render_deeplense._seeded_global_state(render_deeplense.image_seed(42, 0)):
        from deeplense.lens import DeepLens

        img0 = render_deeplense._render_one(_base_payload(num_images=1), DeepLens)
    assert np.array_equal(batch[0], img0)


def test_global_rng_restored_even_when_render_raises(monkeypatch):
    calls: list[tuple[str, object]] = []
    _install_fake_deeplense(monkeypatch, calls=calls)

    np.random.seed(1234)
    state_before = np.random.get_state()
    expected_next = np.random.random()
    np.random.set_state(state_before)

    with pytest.raises(ValueError, match="Unsupported model_config_name"):
        render_deeplense.render_stack(
            _base_payload(model_config_name="Model_IV", seed=5)
        )

    assert np.random.random() == expected_next


def test_main_writes_atomic_npy_stack_without_leaving_tmp(monkeypatch, tmp_path):
    calls: list[tuple[str, object]] = []
    _install_fake_deeplense(monkeypatch, calls=calls)

    cfg_path = tmp_path / "config.json"
    out_path = tmp_path / "output.npy"
    cfg_path.write_text(json.dumps(_base_payload(num_images=1, seed=11)), encoding="utf-8")

    monkeypatch.setenv("DLENS_INPUT", str(cfg_path))
    monkeypatch.setenv("DLENS_OUTPUT", str(out_path))

    assert render_deeplense.main() == 0
    loaded = np.load(out_path, allow_pickle=False)
    assert loaded.shape == (1, 150, 150)
    assert sorted(p.name for p in tmp_path.iterdir()) == ["config.json", "output.npy"]


@pytest.mark.parametrize("bad_seed", [-1, True, "42", 1.5])
def test_render_stack_rejects_invalid_seed(monkeypatch, bad_seed):
    _install_fake_deeplense(monkeypatch, calls=[])
    with pytest.raises(ValueError, match="seed must be a non-negative integer"):
        render_deeplense.render_stack(_base_payload(seed=bad_seed))


@pytest.mark.parametrize("model", list(SimModelConfig))
@pytest.mark.parametrize("sub", list(SubstructureType))
def test_render_one_matches_deeplens_backend_call_sequence(monkeypatch, model, sub):
    cfg = SimConfig(
        substructure_type=sub,
        model_config_name=model,
        num_images=1,
        halo_mass=2.5e12,
        z_halo=0.4,
        z_source=1.7,
        vortex_mass=4e10,
        axion_mass=2e-23 if sub == SubstructureType.VORTEX else None,
        cosmology={"H0": 68.0, "Om0": 0.31, "Ob0": 0.049},
    )
    in_process, container = [], []
    _install_fake_deeplense(monkeypatch, calls=in_process)
    _sim_backends.DeepLensBackend._render_one(cfg, sys.modules["deeplense.lens"].DeepLens)
    _install_fake_deeplense(monkeypatch, calls=container)
    payload = json.loads(json.dumps(cfg.model_dump(mode="json")))
    render_deeplense._render_one(payload, sys.modules["deeplense.lens"].DeepLens)
    assert container == in_process


def test_main_writes_into_precreated_output(monkeypatch, tmp_path):
    _install_fake_deeplense(monkeypatch, calls=[])
    cfg_path = tmp_path / "config.json"
    out_path = tmp_path / "output.npy"
    cfg_path.write_text(json.dumps(_base_payload(num_images=2, seed=11)), encoding="utf-8")
    out_path.touch()  # DockerSandbox creates an empty output.npy (0o666) before the run
    monkeypatch.setenv("DLENS_INPUT", str(cfg_path))
    monkeypatch.setenv("DLENS_OUTPUT", str(out_path))
    assert render_deeplense.main() == 0
    assert np.load(out_path, allow_pickle=False).shape == (2, 150, 150)
    assert sorted(p.name for p in tmp_path.iterdir()) == ["config.json", "output.npy"]


@pytest.mark.parametrize(
    ("model", "z_source"),
    [("Model_II", 1.5), ("Model_III", 1.5), ("Model_II", math.nextafter(1.0, 2.0))],
)
def test_render_stack_rejects_z_source_above_1_same_message(model, z_source):
    # No fake deeplense installed: rejection must happen before its import.
    with pytest.raises(ValueError) as exc_info:
        render_deeplense.render_stack(
            _base_payload(model_config_name=model, z_source=z_source)
        )
    expected = (
        f"{model} supports z_source <= 1.0 only "
        "(DeepLenseSim's simple_sim_2 fixes the lens model's source redshift "
        f"at 1.0); got z_source={z_source}"
    )
    assert str(exc_info.value) == expected


@pytest.mark.parametrize(
    ("model", "z_source"),
    [("Model_II", 1.5), ("Model_III", 1.5), ("Model_II", math.nextafter(1.0, 2.0))],
)
def test_host_and_container_reject_z_source_above_1_identical_message(model, z_source):
    """Host and container validators raise the identical message (#558, #740)."""
    host_config = SimConfig(
        substructure_type=SubstructureType.NO_SUBSTRUCTURE,
        model_config_name=SimModelConfig(model),
        z_source=z_source,
    )
    with pytest.raises(ValueError) as host_exc:
        _sim_backends._validate_source_redshift(host_config)

    with pytest.raises(ValueError) as container_exc:
        render_deeplense.render_stack(
            _base_payload(model_config_name=model, z_source=z_source)
        )

    assert str(container_exc.value) == str(host_exc.value)


_OM0_1_2 = {"H0": 70.0, "Om0": 1.2, "Ob0": 0.05}


@pytest.mark.parametrize(
    "overrides",
    [
        {"z_source": 4.03},
        {"z_source": 6.0},
        {"z_source": math.nextafter(4.0, 5.0)},
        {"cosmology": _OM0_1_2},
        {"cosmology": {"H0": 70.0, "Om0": math.nextafter(1.0, 2.0), "Ob0": 0.05}},
        {"model_config_name": "Model_III", "cosmology": _OM0_1_2},
    ],
)
def test_host_and_container_reject_z_source_above_4_and_om0_above_1_identically(overrides):
    """Both backends refuse these before rendering, with the same message (#1291)."""
    host_config = SimConfig(substructure_type=SubstructureType.NO_SUBSTRUCTURE, **overrides)
    with pytest.raises(ValueError) as host_exc:
        _sim_backends._validate_render_limits(host_config)

    # No fake deeplense installed: rejection must happen before its import.
    with pytest.raises(ValueError) as container_exc:
        render_deeplense.render_stack(_base_payload(**overrides))

    assert str(container_exc.value) == str(host_exc.value)
    assert str(host_exc.value).startswith(("z_source must be <= 4.0", "cosmology.Om0 must be <= 1.0"))


def test_render_stack_model_ii_source_above_4_keeps_the_model_ii_message():
    with pytest.raises(ValueError, match="Model_II supports z_source <= 1.0 only"):
        render_deeplense.render_stack(_base_payload(model_config_name="Model_II", z_source=6.0))


@pytest.mark.parametrize(
    "overrides",
    [{"z_source": 4.0}, {"cosmology": {"H0": 70.0, "Om0": 1.0, "Ob0": 0.05}}],
)
def test_render_stack_z_source_4_and_om0_1_reach_the_simulator(monkeypatch, overrides):
    calls: list[tuple[str, object]] = []
    _install_fake_deeplense(monkeypatch, calls=calls)
    payload = _base_payload(num_images=1, **overrides)
    assert render_deeplense.render_stack(payload).shape == (1, 150, 150)
    init_kwargs = calls[0][1]
    assert init_kwargs["z_gal"] == payload["z_source"]
    assert init_kwargs["Om0"] == payload["cosmology"]["Om0"]
