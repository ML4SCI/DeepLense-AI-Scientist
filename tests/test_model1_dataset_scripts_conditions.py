"""Regression tests for the ten Model I dataset-script conditions."""

from __future__ import annotations

import importlib.util
import subprocess
import sys
import types
from pathlib import Path

import numpy as np
import pytest


GEN_SCRIPT = (
    Path(__file__).resolve().parents[1]
    / "scripts"
    / "gen_model1_dataset.py"
)
PREP_SCRIPT = (
    Path(__file__).resolve().parents[1]
    / "scripts"
    / "prepare_deeplense_dataset.py"
)


class _StopAfterTooManyAttempts(BaseException):
    """Stop a regression test if the generator loses its attempt limit."""


@pytest.fixture
def gen(monkeypatch):
    class FakeLens:
        constructor_kwargs = []
        image = np.ones((4, 4), dtype=np.float32)
        fail = False
        calls = 0
        stop_after = 60
        random_image = False

        def __init__(self, **kwargs):
            type(self).constructor_kwargs.append(kwargs)
            self.image_real = None

        def make_single_halo(self, _mass):
            pass

        def make_no_sub(self):
            pass

        def make_old_cdm(self):
            pass

        def make_vortex(self, _value):
            pass

        def make_source_light(self):
            pass

        def simple_sim(self):
            cls = type(self)
            cls.calls += 1

            if cls.stop_after is not None and cls.calls > cls.stop_after:
                raise _StopAfterTooManyAttempts

            if cls.fail:
                raise ValueError("bad realization")

            if cls.random_image:
                self.image_real = np.random.random((4, 4))
            else:
                self.image_real = cls.image.copy()

    pkg = types.ModuleType("deeplense")
    lens_mod = types.ModuleType("deeplense.lens")
    lens_mod.DeepLens = FakeLens
    monkeypatch.setitem(sys.modules, "deeplense", pkg)
    monkeypatch.setitem(sys.modules, "deeplense.lens", lens_mod)

    spec = importlib.util.spec_from_file_location(
        "gen_model1_dataset_conditions",
        GEN_SCRIPT,
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    def run(*args):
        monkeypatch.setattr(
            sys,
            "argv",
            ["gen_model1_dataset.py", *map(str, args)],
        )
        module.main()

    run.module = module
    run.lens = FakeLens
    return run


def run_prepare(tmp_path, *, frac="0.2", classes="no_sub"):
    src = tmp_path / "raw"
    src.mkdir()
    return subprocess.run(
        [
            sys.executable,
            str(PREP_SCRIPT),
            "--src",
            str(src),
            "--out",
            str(tmp_path / "out"),
            "--classes",
            classes,
            "--val-frac",
            frac,
            "--dry-run",
        ],
        check=False,
        capture_output=True,
        text=True,
    )


def test_axion_lenses_get_per_image_mass_and_other_classes_do_not(gen, tmp_path):
    axion_out = tmp_path / "axion"
    gen("axion", 40, axion_out, 0)
    axion_kwargs = gen.lens.constructor_kwargs
    assert len(axion_kwargs) == 40

    masses = []
    for kwargs in axion_kwargs:
        assert set(kwargs) == {"axion_mass"}
        mass = kwargs["axion_mass"]
        assert 1e-24 <= mass <= 1e-22
        assert -24 <= np.log10(mass) <= -22
        masses.append(mass)

    assert len(set(masses)) == 40
    # Log-uniform puts about half below 1e-23; linear uniform about 9%.
    assert sum(mass < 1e-23 for mass in masses) >= 10

    for cls in ("no_sub", "cdm"):
        gen(cls, 1, tmp_path / cls, 0)
        assert gen.lens.constructor_kwargs[-1] == {}


def test_explicit_seed_reproduces_images_from_different_global_states(
    gen, tmp_path
):
    gen.lens.random_image = True

    np.random.seed(123)
    gen("no_sub", 1, tmp_path / "first", 7)

    np.random.seed(456)
    gen("no_sub", 1, tmp_path / "second", 7)

    first = np.load(tmp_path / "first" / "no_sub_00000.npy")
    second = np.load(tmp_path / "second" / "no_sub_00000.npy")
    np.testing.assert_array_equal(first, second)

    gen("no_sub", 1, tmp_path / "other", 8)
    other = np.load(tmp_path / "other" / "no_sub_00000.npy")
    assert not np.array_equal(first, other)


def test_generator_works_without_optional_seed(gen, tmp_path):
    gen("no_sub", 1, tmp_path)

    assert (tmp_path / "no_sub_00000.npy").is_file()


def test_attempt_limit_stops_after_six_failed_draws(gen, tmp_path, capsys):
    gen.lens.fail = True
    with pytest.raises(SystemExit) as exc:
        gen("no_sub", 2, tmp_path, 0)
    assert exc.value.code == 1
    assert gen.lens.calls == 6
    assert any(
        line.startswith("[no_sub] DONE") and "6 attempts" in line
        for line in capsys.readouterr().out.splitlines()
    )


def test_non_2d_image_is_skipped(gen, tmp_path):
    gen.lens.image = np.ones((2, 4, 4))

    with pytest.raises(SystemExit) as exc:
        gen("no_sub", 1, tmp_path, 0)

    assert exc.value.code == 1
    assert list(tmp_path.glob("no_sub_*.npy")) == []


@pytest.mark.parametrize(
    "bad_value",
    [
        pytest.param(np.nan, id="nan"),
        pytest.param(np.inf, id="infinity"),
    ],
)
def test_non_finite_image_is_skipped(gen, tmp_path, bad_value):
    image = np.ones((4, 4), dtype=np.float32)
    image[0, 0] = bad_value
    gen.lens.image = image

    with pytest.raises(SystemExit) as exc:
        gen("no_sub", 1, tmp_path, 0)

    assert exc.value.code == 1
    assert list(tmp_path.glob("no_sub_*.npy")) == []


@pytest.mark.parametrize("frac", ["1.01", "-0.01"])
def test_val_frac_outside_range_reports_own_error(tmp_path, frac):
    result = run_prepare(tmp_path, frac=frac)
    assert result.returncode == 2
    assert "--val-frac must be between 0 and 1" in result.stderr


def test_duplicate_class_names_report_own_error(tmp_path):
    result = run_prepare(tmp_path, classes="no_sub,no_sub")

    assert result.returncode == 2
    assert "--classes must contain unique, nonempty class names" in result.stderr


def test_empty_class_name_reports_own_error(tmp_path):
    result = run_prepare(tmp_path, classes="no_sub,")

    assert result.returncode == 2
    assert "--classes must contain unique, nonempty class names" in result.stderr


@pytest.mark.parametrize("class_name", ["../no_sub", "sub/no_sub"])
def test_path_like_class_name_reports_own_error(tmp_path, class_name):
    result = run_prepare(tmp_path, classes=class_name)
    assert result.returncode == 2
    assert "--classes must contain unique, nonempty class names" in result.stderr
