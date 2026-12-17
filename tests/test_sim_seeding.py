"""Seeded simulation runs (#422, milestone 1): fully offline.

The real DeepLenseSim is never imported here. ``DeepLensBackend`` is driven
through a small fake ``deeplense.lens`` module that, like the real one, draws
from NumPy's global random state.
"""

from __future__ import annotations

import json
import sys
import types
from pathlib import Path

import numpy as np
import pytest

from dlens.schemas import SimConfig, SimModelConfig, SubstructureType
from dlens.tools._sim_backends import (
    _SHAPE_BY_MODEL,
    DeepLensBackend,
    MockBackend,
    image_seed,
)
from dlens.tools._sim_runner import execute_simulation


def _cfg(**kw):
    base = dict(substructure_type=SubstructureType.CDM, num_images=3)
    base.update(kw)
    return SimConfig(**base)


# --- image_seed -------------------------------------------------------------


def test_image_seed_is_deterministic_32_bit_and_depends_on_base_and_index():
    assert image_seed(7, 0) == image_seed(7, 0)
    seeds = {image_seed(base, i) for base in (0, 1, 7) for i in range(4)}
    assert len(seeds) == 12  # no collisions across bases or indices
    assert all(isinstance(s, int) and 0 <= s <= 2**32 - 1 for s in seeds)
    # SeedSequence, not base + index: (base 7, image 1) is not (base 8, image 0).
    assert image_seed(7, 1) != image_seed(8, 0)


# --- MockBackend ------------------------------------------------------------


def test_mock_unseeded_output_is_unchanged():
    # Without a seed, generate() must match the pre-#422 code path exactly:
    # one Generator from the constructor seed shared by all images.
    cfg = _cfg()
    n = _SHAPE_BY_MODEL[cfg.model_config_name]
    mb = MockBackend(seed=3)
    rng = np.random.default_rng(3)
    expected = [mb._one(cfg, n, rng) for _ in range(cfg.num_images)]
    for got in (mb.generate(cfg), mb.generate(cfg, seed=None)):
        for x, y in zip(got, expected, strict=True):
            assert np.array_equal(x, y)


def test_mock_same_seed_gives_identical_arrays():
    cfg = _cfg()
    # The per-call seed decides the output, not the constructor seed.
    a = MockBackend(seed=0).generate(cfg, seed=11)
    b = MockBackend(seed=99).generate(cfg, seed=11)
    for x, y in zip(a, b, strict=True):
        assert np.array_equal(x, y)


def test_mock_seeded_images_differ_by_index_and_regenerate_alone():
    cfg = _cfg()
    imgs = MockBackend().generate(cfg, seed=11)
    assert not np.array_equal(imgs[0], imgs[1])
    assert not np.array_equal(imgs[1], imgs[2])
    # Image 2 can be rebuilt from the base seed and its index alone.
    n = _SHAPE_BY_MODEL[cfg.model_config_name]
    alone = MockBackend()._one(cfg, n, np.random.default_rng(image_seed(11, 2)))
    assert np.array_equal(alone, imgs[2])
    # A shorter run gives the same first images.
    short = MockBackend().generate(_cfg(num_images=1), seed=11)
    assert np.array_equal(short[0], imgs[0])


def test_mock_seeded_does_not_touch_global_state():
    np.random.seed(2024)
    MockBackend().generate(_cfg(), seed=11)
    after = np.random.random(3)
    np.random.seed(2024)
    assert np.array_equal(after, np.random.random(3))


# --- DeepLensBackend (fake deeplense.lens) ----------------------------------


class _FakeDeepLens:
    """Mimics the DeepLens call sequence; every draw uses global np.random."""

    fail_in_simple_sim = False

    def __init__(self, **kwargs):
        self.offset = 0.0

    def make_single_halo(self, halo_mass):
        self.offset += np.random.uniform(0, 1)

    def make_no_sub(self):
        pass

    def make_old_cdm(self):
        self.offset += np.random.poisson(5)

    def make_vortex(self, vortex_mass):
        self.offset += 2 * np.pi * np.random.random()

    def make_source_light(self):
        self.offset += np.random.uniform(-0.35, 0.35)

    def simple_sim(self):
        if self.fail_in_simple_sim:
            raise RuntimeError("render failed")
        self.image_real = np.random.poisson(np.full((8, 8), 50.0 + self.offset))


@pytest.fixture
def fake_deeplense(monkeypatch):
    """Install a fake ``deeplense.lens`` module for the duration of a test."""
    pkg = types.ModuleType("deeplense")
    lens_mod = types.ModuleType("deeplense.lens")
    lens_mod.DeepLens = _FakeDeepLens
    pkg.lens = lens_mod
    monkeypatch.setitem(sys.modules, "deeplense", pkg)
    monkeypatch.setitem(sys.modules, "deeplense.lens", lens_mod)
    monkeypatch.setattr(_FakeDeepLens, "fail_in_simple_sim", False)
    return _FakeDeepLens


def _model_i(**kw):
    return _cfg(model_config_name=SimModelConfig.MODEL_I, **kw)


def test_deeplens_same_seed_gives_identical_arrays(fake_deeplense):
    a = DeepLensBackend().generate(_model_i(), seed=11)
    np.random.seed(999)  # whatever the global state is beforehand must not matter
    b = DeepLensBackend().generate(_model_i(), seed=11)
    for x, y in zip(a, b, strict=True):
        assert np.array_equal(x, y)


def test_deeplens_different_indices_give_different_arrays(fake_deeplense):
    imgs = DeepLensBackend().generate(_model_i(), seed=11)
    assert not np.array_equal(imgs[0], imgs[1])
    assert not np.array_equal(imgs[1], imgs[2])
    # Image 2 can be regenerated alone from image_seed(11, 2).
    np.random.seed(image_seed(11, 2))
    alone = DeepLensBackend._render_one(_model_i(), _FakeDeepLens)
    assert np.array_equal(alone, imgs[2])


def test_deeplens_seeded_run_restores_global_state(fake_deeplense):
    np.random.seed(2024)
    DeepLensBackend().generate(_model_i(), seed=11)
    after = np.random.random(3)
    np.random.seed(2024)
    assert np.array_equal(after, np.random.random(3))


def test_deeplens_global_state_restored_when_render_raises(fake_deeplense, monkeypatch):
    monkeypatch.setattr(_FakeDeepLens, "fail_in_simple_sim", True)
    np.random.seed(2024)
    with pytest.raises(RuntimeError, match="render failed"):
        DeepLensBackend().generate(_model_i(), seed=11)
    after = np.random.random(3)
    np.random.seed(2024)
    assert np.array_equal(after, np.random.random(3))


def test_deeplens_unseeded_never_reseeds_global_state(fake_deeplense, monkeypatch):
    def no_seed(*args, **kwargs):
        raise AssertionError("np.random.seed must not be called without a seed")

    monkeypatch.setattr(np.random, "seed", no_seed)
    imgs = DeepLensBackend().generate(_model_i())
    assert len(imgs) == 3


# --- execute_simulation -----------------------------------------------------


class _RecordingBackend:
    name = "recording"

    def __init__(self):
        self.calls = []

    def generate(self, config, **kwargs):
        self.calls.append(kwargs)
        return [np.zeros((4, 4)) for _ in range(config.num_images)]


def test_runner_passes_seed_only_when_set(tmp_path: Path):
    backend = _RecordingBackend()
    execute_simulation(_cfg(), backend=backend, output_root=tmp_path, make_preview=False)
    execute_simulation(_cfg(), backend=backend, output_root=tmp_path, make_preview=False,
                       seed=5)
    # Unseeded runs call generate(config) exactly as before, so custom backends
    # without a seed parameter keep working.
    assert backend.calls == [{}, {"seed": 5}]


def test_runner_same_seed_writes_identical_images(tmp_path: Path):
    runs = [
        execute_simulation(_cfg(), backend=MockBackend(), output_root=tmp_path / str(k),
                           make_preview=False, seed=5)
        for k in range(2)
    ]
    for name in runs[0].filenames:
        a = np.load(Path(runs[0].output_dir) / name)
        b = np.load(Path(runs[1].output_dir) / name)
        assert np.array_equal(a, b)


def test_runner_seed_does_not_change_metadata_fields(tmp_path: Path):
    # Milestone 1 only passes the seed through; recording it is milestone 2.
    # metadata.json must keep exactly the same keys with or without a seed.
    plain = execute_simulation(_cfg(), backend=MockBackend(), output_root=tmp_path,
                               make_preview=False)
    seeded = execute_simulation(_cfg(), backend=MockBackend(), output_root=tmp_path,
                                make_preview=False, seed=5)
    meta_plain = json.loads((Path(plain.output_dir) / "metadata.json").read_text())
    meta_seeded = json.loads((Path(seeded.output_dir) / "metadata.json").read_text())
    assert meta_plain.keys() == meta_seeded.keys()
    assert meta_plain["config"] == meta_seeded["config"]
    assert "seed" not in meta_plain and "seed" not in meta_plain["config"]
