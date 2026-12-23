"""Seeded simulation runs (#422, milestones 1 and 2): fully offline.

The real DeepLenseSim is never imported here. ``DeepLensBackend`` is driven
through a small fake ``deeplense.lens`` module that, like the real one, draws
from NumPy's global random state.
"""

from __future__ import annotations

import json
import sys
import threading
import time
import types
from pathlib import Path

import numpy as np
import pytest

from dlens.schemas import SimConfig, SimModelConfig, SubstructureType
from dlens.tools._sim_backends import (
    _GLOBAL_STATE_LOCK,
    _SHAPE_BY_MODEL,
    IMAGE_SEED_RULE,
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


def test_image_seed_is_deterministic_128_bit_and_depends_on_base_and_index():
    assert np.array_equal(image_seed(7, 0), image_seed(7, 0))
    seeds = {tuple(image_seed(base, i)) for base in (0, 1, 7) for i in range(4)}
    assert len(seeds) == 12  # no collisions across bases or indices
    s = image_seed(7, 0)
    assert s.dtype == np.uint32 and s.shape == (4,)  # 4 x 32 = 128 bits
    assert np.array_equal(s, np.random.SeedSequence([7, 0]).generate_state(4))
    # SeedSequence, not base + index: (base 7, image 1) is not (base 8, image 0).
    assert not np.array_equal(image_seed(7, 1), image_seed(8, 0))


def test_np_random_seed_uses_every_word_of_the_image_seed():
    # A single int above 2**32 - 1 is rejected, but an array of 32-bit words is
    # accepted, and changing only the last word changes the stream.
    with pytest.raises(ValueError):
        np.random.seed(2**32)
    s = image_seed(7, 0)
    t = s.copy()
    t[-1] ^= 1
    np.random.seed(s)
    a = np.random.random(4)
    np.random.seed(t)
    assert not np.array_equal(a, np.random.random(4))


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
    pause = 0.0  # seconds to sleep between draws, to let threads interleave
    lock_held = []  # whether the global-state lock was held during each render

    def __init__(self, **kwargs):
        self.offset = 0.0

    def make_single_halo(self, halo_mass):
        self.offset += np.random.uniform(0, 1)
        time.sleep(self.pause)

    def make_no_sub(self):
        pass

    def make_old_cdm(self):
        self.offset += np.random.poisson(5)

    def make_vortex(self, vortex_mass):
        self.offset += 2 * np.pi * np.random.random()

    def make_source_light(self):
        self.offset += np.random.uniform(-0.35, 0.35)

    def simple_sim(self):
        _FakeDeepLens.lock_held.append(_GLOBAL_STATE_LOCK.locked())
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
    monkeypatch.setattr(_FakeDeepLens, "pause", 0.0)
    monkeypatch.setattr(_FakeDeepLens, "lock_held", [])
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
    assert not _GLOBAL_STATE_LOCK.locked()  # released even when the render raises


def test_deeplens_seeded_render_holds_the_lock_and_unseeded_does_not(fake_deeplense):
    DeepLensBackend().generate(_model_i(), seed=11)
    DeepLensBackend().generate(_model_i(num_images=1))
    assert fake_deeplense.lock_held == [True, True, True, False]
    assert not _GLOBAL_STATE_LOCK.locked()


def test_deeplens_concurrent_seeded_runs_match_sequential_runs(fake_deeplense, monkeypatch):
    expected = DeepLensBackend().generate(_model_i(), seed=11)
    # The pause lets threads switch mid-render. Without the lock, one thread
    # would reseed the global state while another is still drawing from it.
    monkeypatch.setattr(_FakeDeepLens, "pause", 0.005)
    results = [None] * 4
    start = threading.Barrier(len(results))

    def run(k):
        start.wait()
        results[k] = DeepLensBackend().generate(_model_i(), seed=11)

    threads = [threading.Thread(target=run, args=(k,)) for k in range(len(results))]
    for th in threads:
        th.start()
    for th in threads:
        th.join()
    for got in results:
        for x, y in zip(got, expected, strict=True):
            assert np.array_equal(x, y)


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
    # The seed is recorded in seed.json, never in metadata.json, so
    # metadata.json keeps exactly the same keys with or without a seed.
    plain = execute_simulation(_cfg(), backend=MockBackend(), output_root=tmp_path,
                               make_preview=False)
    seeded = execute_simulation(_cfg(), backend=MockBackend(), output_root=tmp_path,
                                make_preview=False, seed=5)
    meta_plain = json.loads((Path(plain.output_dir) / "metadata.json").read_text())
    meta_seeded = json.loads((Path(seeded.output_dir) / "metadata.json").read_text())
    assert meta_plain.keys() == meta_seeded.keys()
    assert meta_plain["config"] == meta_seeded["config"]
    assert "seed" not in meta_plain and "seed" not in meta_plain["config"]


def test_runner_writes_seed_json_only_when_seeded(tmp_path: Path):
    plain = execute_simulation(_cfg(), backend=MockBackend(), output_root=tmp_path / "a",
                               make_preview=False)
    # seed=0 is a real seed, not "no seed".
    seeded = execute_simulation(_cfg(), backend=MockBackend(), output_root=tmp_path / "b",
                                make_preview=False, seed=0)
    # An unseeded run writes exactly the files it wrote before #422.
    assert sorted(p.name for p in Path(plain.output_dir).iterdir()) == sorted(
        plain.filenames + ["metadata.json"]
    )
    assert sorted(p.name for p in Path(seeded.output_dir).iterdir()) == sorted(
        seeded.filenames + ["metadata.json", "seed.json"]
    )
    record = json.loads((Path(seeded.output_dir) / "seed.json").read_text())
    assert record == {"seed": 0, "image_seed": IMAGE_SEED_RULE}
    assert IMAGE_SEED_RULE == "numpy.random.SeedSequence([seed, index]).generate_state(4)"


def test_runner_seed_json_regenerates_the_run_and_a_single_image(tmp_path: Path):
    cfg = _cfg(num_images=4)
    first = execute_simulation(cfg, backend=MockBackend(), output_root=tmp_path / "a",
                               make_preview=False, seed=5)
    seed = json.loads((Path(first.output_dir) / "seed.json").read_text())["seed"]
    again = execute_simulation(cfg, backend=MockBackend(), output_root=tmp_path / "b",
                               make_preview=False, seed=seed)
    for name in first.filenames:
        assert np.array_equal(np.load(Path(first.output_dir) / name),
                              np.load(Path(again.output_dir) / name))
    # Image 2 alone, as documented in image_seed: a run of i + 1 images, last one.
    i = 2
    one = MockBackend().generate(_cfg(num_images=i + 1), seed=seed)[-1]
    assert np.array_equal(one, np.load(Path(first.output_dir) / first.filenames[i]))


def test_runner_leaves_no_seed_json_when_the_backend_fails(tmp_path: Path):
    class _Failing:
        name = "failing"

        def generate(self, config, **kwargs):
            raise RuntimeError("boom")

    with pytest.raises(RuntimeError, match="boom"):
        execute_simulation(_cfg(), backend=_Failing(), output_root=tmp_path,
                           make_preview=False, seed=5)
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize("seed", [np.int64(5), np.int32(5), np.uint32(5)],
                         ids=["int64", "int32", "uint32"])
def test_runner_keeps_a_run_seeded_with_a_numpy_integer(tmp_path: Path, seed):
    # A seed from np.arange(...) or rng.integers(...) used to render every image,
    # fail writing seed.json, and have the whole run deleted.
    plain = execute_simulation(_cfg(), backend=MockBackend(), output_root=tmp_path / "a",
                               make_preview=False, seed=5)
    run = execute_simulation(_cfg(), backend=MockBackend(), output_root=tmp_path / "b",
                             make_preview=False, seed=seed)
    assert sorted(p.name for p in Path(run.output_dir).iterdir()) == sorted(
        run.filenames + ["metadata.json", "seed.json"]
    )
    record = json.loads((Path(run.output_dir) / "seed.json").read_text())
    assert record == {"seed": 5, "image_seed": IMAGE_SEED_RULE}
    for a, b in zip(plain.filenames, run.filenames):
        assert np.array_equal(np.load(Path(plain.output_dir) / a),
                              np.load(Path(run.output_dir) / b))


def test_runner_passes_a_numpy_seed_to_the_backend_as_an_int(tmp_path: Path):
    backend = _RecordingBackend()
    execute_simulation(_cfg(), backend=backend, output_root=tmp_path, make_preview=False,
                       seed=np.int64(5))
    assert backend.calls == [{"seed": 5}]
    assert type(backend.calls[0]["seed"]) is int


@pytest.mark.parametrize("seed", [True, False, -1, np.int64(-1), 5.0, "5"])
def test_runner_rejects_a_bad_seed_before_rendering(tmp_path: Path, seed):
    # True and "5" used to be rendered and written to seed.json as-is; the others
    # failed with whatever error the backend's seeding raised.
    backend = _RecordingBackend()
    with pytest.raises(ValueError, match="seed must be a non-negative integer"):
        execute_simulation(_cfg(), backend=backend, output_root=tmp_path,
                           make_preview=False, seed=seed)
    assert backend.calls == []
    assert list(tmp_path.iterdir()) == []
