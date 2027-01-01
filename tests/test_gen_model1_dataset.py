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

    def __init__(self, **_kwargs):
        pass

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
        if _FakeLens.fail:
            raise ValueError("bad realization")
        self.image_real = np.random.rand(4, 4)


@pytest.fixture
def gen(monkeypatch):
    _FakeLens.fail = False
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
    assert "DONE 0/2" in capsys.readouterr().out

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


@pytest.mark.parametrize("count", [0, -5])
def test_rejects_non_positive_count_without_creating_output_dir(
    gen, tmp_path, count
):
    outdir = tmp_path / "invalid_output"

    with pytest.raises(
        SystemExit,
        match=f"count must be at least 1, got {count}",
    ):
        gen("no_sub", count, outdir)

    assert not outdir.exists()
