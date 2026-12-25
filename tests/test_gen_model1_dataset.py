"""scripts/gen_model1_dataset.py — offline, with a stub `deeplense` simulator."""

from __future__ import annotations

import importlib.util
import sys
import types
from pathlib import Path

import numpy as np
import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "gen_model1_dataset.py"


class _FakeLens:
    """Stands in for deeplense.lens.DeepLens; `fail` makes every draw raise."""

    fail = False
    draw = None
    init_kwargs: list[dict[str, object]] = []
    sim_calls = 0

    def __init__(self, **kwargs):
        _FakeLens.init_kwargs.append(kwargs)

    def make_single_halo(self, _mass):
        pass

    def make_no_sub(self):
        pass

    def make_old_cdm(self):
        pass

    def make_vortex(self, _val):
        pass

    def make_source_light(self):
        pass

    def simple_sim(self):
        _FakeLens.sim_calls += 1
        if _FakeLens.fail:
            raise ValueError("bad realization")
        if _FakeLens.draw is not None:
            self.image_real = _FakeLens.draw()
        else:
            self.image_real = np.random.rand(4, 4)


@pytest.fixture
def gen(monkeypatch):
    _FakeLens.fail = False
    _FakeLens.draw = None
    _FakeLens.init_kwargs = []
    _FakeLens.sim_calls = 0
    pkg = types.ModuleType("deeplense")
    lens_mod = types.ModuleType("deeplense.lens")
    lens_mod.DeepLens = _FakeLens
    monkeypatch.setitem(sys.modules, "deeplense", pkg)
    monkeypatch.setitem(sys.modules, "deeplense.lens", lens_mod)
    spec = importlib.util.spec_from_file_location("gen_model1_dataset", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    def run(*args):
        monkeypatch.setattr(sys, "argv", ["gen_model1_dataset.py", *map(str, args)])
        module.main()

    run.module = module
    return run


def test_creates_missing_output_dir(gen, tmp_path):
    outdir = tmp_path / "raw" / "nested"
    gen("no_sub", 2, outdir, 0)
    assert sorted(p.name for p in outdir.iterdir()) == [
        "no_sub_00000.npy",
        "no_sub_00001.npy",
    ]


def test_zero_elapsed_time_omits_rate(gen, tmp_path, monkeypatch, capsys):
    def frozen_clock():
        return 100.0

    monkeypatch.setattr(
        gen.module, "time", types.SimpleNamespace(time=frozen_clock, perf_counter=frozen_clock)
    )

    gen("no_sub", 2, tmp_path, 0)

    assert sorted(p.name for p in tmp_path.iterdir()) == [
        "no_sub_00000.npy",
        "no_sub_00001.npy",
    ]
    assert capsys.readouterr().out.splitlines() == [
        "[no_sub] 2/2",
        "[no_sub] DONE 2/2 in 0s (2 attempts)",
    ]


def test_failed_save_is_an_error_not_a_skipped_draw(gen, tmp_path, monkeypatch):
    def broken_save(*_args, **_kwargs):
        raise OSError("disk full")

    monkeypatch.setattr(gen.module.np, "save", broken_save)
    with pytest.raises(OSError, match="disk full"):
        gen("no_sub", 2, tmp_path, 0)


def test_exits_nonzero_when_fewer_images_than_requested(gen, tmp_path, capsys):
    _FakeLens.fail = True
    with pytest.raises(SystemExit) as exc:
        gen("no_sub", 2, tmp_path, 0)
    assert exc.value.code == 1
    out = capsys.readouterr().out
    assert "DONE 0/2" in out
    assert "(6 attempts)" in out
    assert _FakeLens.sim_calls == 6


def test_stops_at_exact_three_times_count_attempt_limit(gen, tmp_path):
    def fail_first_six():
        if _FakeLens.sim_calls <= 6:
            raise ValueError("bad realization")
        return np.ones((4, 4), dtype=np.float32)

    _FakeLens.draw = fail_first_six
    with pytest.raises(SystemExit) as exc:
        gen("no_sub", 2, tmp_path, 0)
    assert exc.value.code == 1
    assert _FakeLens.sim_calls == 6
    assert list(tmp_path.iterdir()) == []


def test_axion_passes_per_image_axion_mass_and_other_classes_do_not(gen, tmp_path):
    gen("axion", 2, tmp_path / "axion", 0)
    assert len(_FakeLens.init_kwargs) == 2
    masses = []
    for kwargs in _FakeLens.init_kwargs:
        assert list(kwargs) == ["axion_mass"]
        mass = kwargs["axion_mass"]
        assert 1e-24 <= mass <= 1e-22
        masses.append(mass)
    assert masses[0] != masses[1]

    _FakeLens.init_kwargs.clear()
    gen("no_sub", 1, tmp_path / "no_sub", 0)
    gen("cdm", 1, tmp_path / "cdm", 0)
    assert _FakeLens.init_kwargs == [{}, {}]


def test_fourth_argument_seeds_numpy_reproducibly(gen, tmp_path):
    np.random.seed(11)
    gen("axion", 2, tmp_path / "run_a", 7)
    masses_a = [kw["axion_mass"] for kw in _FakeLens.init_kwargs]

    _FakeLens.init_kwargs.clear()
    np.random.seed(99)
    gen("axion", 2, tmp_path / "run_b", 7)
    masses_b = [kw["axion_mass"] for kw in _FakeLens.init_kwargs]

    _FakeLens.init_kwargs.clear()
    gen("axion", 2, tmp_path / "run_c", 8)

    assert masses_a == masses_b
    for idx in range(2):
        np.testing.assert_array_equal(
            np.load(tmp_path / "run_a" / f"axion_{idx:05d}.npy"),
            np.load(tmp_path / "run_b" / f"axion_{idx:05d}.npy"),
        )
    assert not np.array_equal(
        np.load(tmp_path / "run_a" / "axion_00000.npy"),
        np.load(tmp_path / "run_c" / "axion_00000.npy"),
    )


def test_seed_argument_is_optional(gen, tmp_path):
    np.random.seed(0)
    gen("no_sub", 1, tmp_path / "first")
    gen("no_sub", 1, tmp_path / "second")

    first = np.load(tmp_path / "first" / "no_sub_00000.npy")
    second = np.load(tmp_path / "second" / "no_sub_00000.npy")
    assert first.shape == (4, 4)
    assert second.shape == (4, 4)
    assert not np.array_equal(first, second)


@pytest.mark.parametrize("shape", [(2, 4, 4), (16,), ()])
def test_skips_non_2d_images(gen, tmp_path, shape):
    _FakeLens.draw = lambda: np.ones(shape, dtype=np.float32)
    with pytest.raises(SystemExit) as exc:
        gen("no_sub", 1, tmp_path, 0)
    assert exc.value.code == 1
    assert _FakeLens.sim_calls == 3
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize(
    "bad_image",
    [
        np.full((4, 4), np.nan, dtype=np.float32),
        np.array([[1.0, np.nan], [2.0, 3.0]], dtype=np.float32),
        np.array([[1.0, np.inf], [2.0, 3.0]], dtype=np.float32),
        np.array([[1.0, -np.inf], [2.0, 3.0]], dtype=np.float32),
    ],
    ids=["all-nan", "single-nan", "pos-inf", "neg-inf"],
)
def test_skips_non_finite_images(gen, tmp_path, bad_image):
    _FakeLens.draw = lambda: bad_image.copy()
    with pytest.raises(SystemExit) as exc:
        gen("no_sub", 1, tmp_path, 0)
    assert exc.value.code == 1
    assert _FakeLens.sim_calls == 3
    assert list(tmp_path.iterdir()) == []

def test_refuses_non_empty_output_folder_for_same_class(gen, tmp_path):
    preexisting_file = tmp_path / "no_sub_00003.npy"
    expected_content = np.full((4, 4), 7.0)
    np.save(preexisting_file, expected_content)
    
    with pytest.raises(SystemExit) as exc:
        gen("no_sub", 2, tmp_path, 1)
    assert exc.value.code != 0
    
    # Assert file bytes are unchanged and no other no_sub_*.npy was written
    loaded = np.load(preexisting_file)
    np.testing.assert_array_equal(loaded, expected_content)
    assert list(tmp_path.glob("no_sub_*.npy")) == [preexisting_file]


def test_allows_different_class_in_same_folder(gen, tmp_path):
    gen("no_sub", 1, tmp_path, 0)
    assert (tmp_path / "no_sub_00000.npy").exists()
    gen("cdm", 1, tmp_path, 0)
    assert (tmp_path / "cdm_00000.npy").exists()

