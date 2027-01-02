"""Mock backend, runner, output layout, and backend selection (offline)."""

from __future__ import annotations

import hashlib
import json
import math
import os
import stat
import sys
import types
from pathlib import Path

import numpy as np
import pytest

from dlens.schemas import SimConfig, SimModelConfig, SimOutput, SubstructureType
from dlens.tools._sim_backends import (
    DeepLensBackend,
    MockBackend,
    deeplense_available,
    get_backend,
)
from dlens.tools import _sim_runner
from dlens.tools._sim_runner import _write_json_atomic, execute_simulation, validate_images


def _cfg(**kw):
    base = dict(substructure_type=SubstructureType.CDM, num_images=3)
    base.update(kw)
    return SimConfig(**base)


def test_mock_shapes_and_dtypes_match_model_config():
    mb = MockBackend(seed=0)
    imgs_i = mb.generate(_cfg(model_config_name=SimModelConfig.MODEL_I))
    imgs_ii = mb.generate(_cfg(model_config_name=SimModelConfig.MODEL_II))
    imgs_iii = mb.generate(_cfg(model_config_name=SimModelConfig.MODEL_III))
    assert all(im.shape == (150, 150) for im in imgs_i)
    assert all(im.shape == (64, 64) for im in imgs_ii)
    # Model_III (HST) is 64x64 float like Model_II — verified against a real
    # DeepLens run with lenstronomy's HST band config (simple_sim_2 -> 64x64).
    assert all(im.shape == (64, 64) for im in imgs_iii)
    assert np.issubdtype(imgs_i[0].dtype, np.integer)
    assert np.issubdtype(imgs_ii[0].dtype, np.floating)
    assert np.issubdtype(imgs_iii[0].dtype, np.floating)


def test_model_iii_accepted_end_to_end_by_schema_and_mock():
    cfg = SimConfig(
        substructure_type=SubstructureType.VORTEX,
        model_config_name=SimModelConfig.MODEL_III,
        axion_mass=1e-23,
        num_images=2,
    )
    assert cfg.model_config_name.value == "Model_III"
    imgs = MockBackend(seed=0).generate(cfg)
    assert len(imgs) == 2 and imgs[0].shape == (64, 64)


def test_mock_is_deterministic():
    a = MockBackend(seed=42).generate(_cfg(num_images=2))
    b = MockBackend(seed=42).generate(_cfg(num_images=2))
    for x, y in zip(a, b):
        assert np.array_equal(x, y)


def test_get_backend_auto_falls_back_to_mock():
    assert deeplense_available() is False
    assert get_backend("auto").name == "mock"
    assert get_backend("mock").name == "mock"
    with pytest.raises(RuntimeError, match="not importable"):
        get_backend("deeplense")
    with pytest.raises(ValueError):
        get_backend("nonsense")


def test_runner_writes_expected_layout(tmp_path: Path):
    cfg = _cfg(
        substructure_type=SubstructureType.VORTEX,
        axion_mass=1e-23,
        z_source=1.5,
        model_config_name=SimModelConfig.MODEL_I,
        num_images=4,
    )
    out = execute_simulation(cfg, backend=MockBackend(seed=1), output_root=tmp_path, make_preview=False)

    assert out.num_generated == 4
    assert out.file_sha256s is None
    assert out.image_shape == (150, 150)
    assert out.backend == "mock"
    assert out.filenames == [f"vortex_{i:04d}.npy" for i in range(4)]

    run_dir = Path(out.output_dir)
    assert run_dir.parent == tmp_path
    for name in out.filenames:
        assert (run_dir / name).exists()

    raw_meta = (run_dir / "metadata.json").read_text(encoding="utf-8")
    assert raw_meta == json.dumps(out.model_dump(mode="json"), indent=2, default=str)
    meta = json.loads(raw_meta)
    assert meta["run_id"] == out.run_id
    assert meta["image_shape"] == [150, 150]
    assert meta["config"]["substructure_type"] == "vortex"
    assert meta["config"]["axion_mass"] == 1e-23
    assert "file_sha256s" not in meta


def test_runner_hashes_exact_serialized_npy_bytes_when_enabled(tmp_path: Path):
    out = execute_simulation(
        _cfg(num_images=2),
        backend=MockBackend(seed=0),
        output_root=tmp_path,
        make_preview=False,
        hash_files=True,
    )
    run_dir = Path(out.output_dir)
    expected = {
        name: hashlib.sha256((run_dir / name).read_bytes()).hexdigest()
        for name in out.filenames
    }

    assert out.file_sha256s == expected
    metadata = json.loads((run_dir / "metadata.json").read_text())
    assert metadata["file_sha256s"] == expected


def test_runner_hashing_uses_the_shared_helper(tmp_path: Path):
    from dlens.tools._hashing import sha256_file

    out = execute_simulation(
        _cfg(num_images=2),
        backend=MockBackend(seed=0),
        output_root=tmp_path,
        make_preview=False,
        hash_files=True,
    )

    assert out.file_sha256s == {
        filename: sha256_file(Path(out.output_dir) / filename)
        for filename in out.filenames
    }


@pytest.mark.parametrize("bad", [math.nan, math.inf, -math.inf])
def test_write_json_atomic_rejects_non_finite_and_keeps_existing_file(tmp_path: Path, bad):
    path = tmp_path / "metadata.json"
    path.write_text('{"valid": true}')

    with pytest.raises(ValueError):
        _write_json_atomic(path, {"ok": 1, "bad": bad})

    assert path.read_text() == '{"valid": true}'
    assert sorted(p.name for p in tmp_path.iterdir()) == ["metadata.json"]


def test_write_json_atomic_cleans_up_temp_file_on_write_failure(tmp_path: Path, monkeypatch):
    path = tmp_path / "metadata.json"
    path.write_text('{"valid": true}')

    def boom(src, dst):
        raise OSError("replace failed")

    monkeypatch.setattr(_sim_runner.os, "replace", boom)

    with pytest.raises(OSError, match="replace failed"):
        _write_json_atomic(path, {"ok": 1})

    assert path.read_text() == '{"valid": true}'
    assert sorted(p.name for p in tmp_path.iterdir()) == ["metadata.json"]


def test_write_json_atomic_writes_strict_json(tmp_path: Path):
    path = tmp_path / "metadata.json"
    path.write_text("old")

    _write_json_atomic(path, {"ok": 1, "nested": [1.5, "x"]})

    assert json.loads(path.read_text()) == {"ok": 1, "nested": [1.5, "x"]}
    assert sorted(p.name for p in tmp_path.iterdir()) == ["metadata.json"]


def test_runner_rejects_non_finite_metadata_and_removes_run_directory(
    tmp_path: Path, monkeypatch
):
    original = SimOutput.model_dump

    def nan_dump(self, *args, **kwargs):
        data = original(self, *args, **kwargs)
        data["pixel_value_range"] = [math.nan, 1.0]
        return data

    monkeypatch.setattr(SimOutput, "model_dump", nan_dump)

    with pytest.raises(ValueError):
        execute_simulation(_cfg(num_images=2), backend=MockBackend(seed=0),
                           output_root=tmp_path, make_preview=False)

    assert list(tmp_path.iterdir()) == []


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX permission bits")
@pytest.mark.parametrize(
    ("umask", "expected"), [(0o022, 0o644), (0o002, 0o664), (0o077, 0o600)]
)
def test_runner_files_follow_the_umask(tmp_path: Path, umask: int, expected: int):
    previous = os.umask(umask)
    try:
        out = execute_simulation(
            _cfg(num_images=1),
            backend=MockBackend(),
            output_root=tmp_path,
            make_preview=False,
            seed=1,
        )
    finally:
        os.umask(previous)

    run_dir = Path(out.output_dir)
    modes = {p.name: stat.S_IMODE(p.stat().st_mode) for p in run_dir.iterdir()}
    assert modes == {
        "cdm_0000.npy": expected,
        "metadata.json": expected,
        "seed.json": expected,
    }


def test_runner_removes_run_directory_when_backend_fails(tmp_path: Path):
    error = RuntimeError("simulation failed")

    class FailingBackend:
        name = "failing"

        def generate(self, config):
            raise error

    with pytest.raises(RuntimeError, match="simulation failed") as exc_info:
        execute_simulation(_cfg(), backend=FailingBackend(), output_root=tmp_path,
                           make_preview=False)

    assert exc_info.value is error
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize("seed", [None, 7])
@pytest.mark.parametrize("returned", [2, 9])
def test_runner_rejects_wrong_image_count_and_removes_run_directory(
    tmp_path: Path, returned, seed
):
    class WrongCountBackend:
        name = "wrong-count"

        def generate(self, config, seed=None):
            return [np.full((4, 4), i + 1.0, dtype=np.float32) for i in range(returned)]

    with pytest.raises(
        ValueError, match=f"^Backend returned {returned} image\\(s\\); expected 5\\.$"
    ):
        execute_simulation(_cfg(num_images=5), backend=WrongCountBackend(),
                           output_root=tmp_path, make_preview=False, seed=seed)

    assert list(tmp_path.iterdir()) == []
    

def test_runner_removes_run_directory_when_backend_returns_no_images(tmp_path: Path):
    class EmptyBackend:
        name = "empty"

        def generate(self, config):
            return []

    with pytest.raises(RuntimeError, match="^Backend returned no images\\.$"):
        execute_simulation(_cfg(), backend=EmptyBackend(), output_root=tmp_path,
                           make_preview=False)

    assert list(tmp_path.iterdir()) == []


def _images_with_nan_pixel():
    bad = np.ones((64, 64))
    bad[0, 0] = np.nan
    return [np.ones((64, 64)), bad]


@pytest.mark.parametrize(
    ("images", "message"),
    [
        pytest.param(_images_with_nan_pixel(), "image 1 .*non-finite", id="nan-pixel"),
        pytest.param(
            [np.ones((64, 64)), np.full((64, 64), np.inf)],
            "image 1 .*non-finite",
            id="inf-pixels",
        ),
        pytest.param(
            [np.ones((64, 64)), np.ones((150, 150))],
            "image 1 with shape \\(150, 150\\)",
            id="mixed-shapes",
        ),
        pytest.param(
            [np.ones((64, 64, 3))] * 2,
            "image 0 with 3 dimensions",
            id="3d-images",
        ),
        pytest.param(
            [np.ones((4, 4), dtype=np.float32), np.ones((4, 4), dtype=np.complex64)],
            "image 1 .*unsupported dtype complex64",
            id="complex64-image",
        ),
        pytest.param(
            [np.ones((4, 4), dtype=np.float32), np.ones((4, 4), dtype=np.complex128)],
            "image 1 .*unsupported dtype complex128",
            id="complex128-image",
        ),
        pytest.param(
            [np.ones((4, 4), dtype=np.float32), np.empty((0, 4), dtype=np.float32)],
            "image 1 .*empty shape \\(0, 4\\)",
            id="empty-rows",
        ),
        pytest.param(
            [np.ones((4, 4), dtype=np.float32), np.empty((3, 0), dtype=np.float32)],
            "image 1 .*empty shape \\(3, 0\\)",
            id="empty-cols",
        ),
        pytest.param(
            [np.empty((0, 4), dtype=np.float32)] * 2,
            "image 0 .*empty shape \\(0, 4\\)",
            id="all-empty",
        ),
    ],
)
def test_runner_rejects_invalid_images_and_removes_run_directory(
    tmp_path: Path, images, message
):
    class StubBackend:
        name = "stub"

        def generate(self, config):
            return images

    with pytest.raises(ValueError, match=message):
        execute_simulation(_cfg(num_images=2), backend=StubBackend(),
                           output_root=tmp_path, make_preview=False)

    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize("dtype", [np.float32, np.uint8, np.int16])
def test_validate_images_accepts_real_numeric_dtypes(dtype):
    images = [np.ones((4, 6), dtype=dtype), np.zeros((4, 6), dtype=dtype)]
    assert validate_images(images) == (4, 6)


def test_mock_center_jitter_is_independent_in_x_and_y():
    # Regression (PR #8 review): cx/cy used the same normal deviate, so the
    # ring centre only ever moved along the diagonal.
    from dlens.tools import _sim_backends

    captured = {}
    original = np.hypot

    def spy(dx, dy):
        captured["cx"], captured["cy"] = float(dx[0, 0]), float(dy[0, 0])
        return original(dx, dy)

    _sim_backends.np.hypot, hypot = spy, _sim_backends.np.hypot
    try:
        MockBackend(seed=7).generate(_cfg(num_images=1))
    finally:
        _sim_backends.np.hypot = hypot
    # (0,0) pixel offsets equal -cx and -cy; identical jitter would make them equal.
    assert captured["cx"] != captured["cy"]


def test_runner_run_id_collision_is_explicit(tmp_path: Path, monkeypatch):
    from dlens.tools import _sim_runner

    # Every candidate id collides with an existing directory: the runner must
    # raise rather than silently reuse/overwrite the existing run's outputs.
    class _FixedUUID:
        hex = "deadbeefcafe"

    (tmp_path / "deadbeef").mkdir()
    sentinel = tmp_path / "deadbeef" / "existing.npy"
    sentinel.write_bytes(b"do not overwrite")
    monkeypatch.setattr(_sim_runner.uuid, "uuid4", lambda: _FixedUUID())

    with pytest.raises(RuntimeError, match="unique run directory"):
        execute_simulation(_cfg(), backend=MockBackend(seed=0), output_root=tmp_path,
                           make_preview=False)
    assert sentinel.read_bytes() == b"do not overwrite"

    # With real UUIDs a collision simply retries onto a fresh id.
    monkeypatch.undo()
    out = execute_simulation(_cfg(), backend=MockBackend(seed=0), output_root=tmp_path,
                             make_preview=False)
    assert out.run_id != "deadbeef" and (tmp_path / out.run_id).is_dir()


@pytest.fixture
def svg_backend():
    """Switch matplotlib to a non-Agg backend for the test, then restore the original."""
    matplotlib = pytest.importorskip("matplotlib")
    import matplotlib.pyplot as plt

    original = matplotlib.get_backend()
    plt.close("all")
    matplotlib.use("svg")
    try:
        yield matplotlib
    finally:
        plt.close("all")
        matplotlib.use(original)


def test_preview_leaves_matplotlib_backend_unchanged(tmp_path: Path, svg_backend):
    # Regression (#231): _write_preview called matplotlib.use("Agg"), switching the
    # backend for the whole process, so a notebook's later plt.show() showed nothing.
    out = execute_simulation(_cfg(num_images=2), backend=MockBackend(seed=0),
                             output_root=tmp_path, make_preview=True)
    assert svg_backend.get_backend() == "svg"
    assert (Path(out.output_dir) / "preview.png").is_file()


def test_preview_leaves_no_open_pyplot_figures(tmp_path: Path, svg_backend):
    import matplotlib.pyplot as plt

    execute_simulation(_cfg(num_images=2), backend=MockBackend(seed=0),
                       output_root=tmp_path, make_preview=True)
    assert plt.get_fignums() == []


def test_failed_preview_leaves_no_open_pyplot_figures(tmp_path: Path, svg_backend, monkeypatch):
    # Regression (#231): when saving failed, plt.close(fig) was skipped and the
    # figure stayed open in pyplot's figure manager.
    import matplotlib.pyplot as plt
    from matplotlib.figure import Figure

    def fail(self, *args, **kwargs):
        raise RuntimeError("savefig failed")

    monkeypatch.setattr(Figure, "savefig", fail)
    out = execute_simulation(_cfg(num_images=2), backend=MockBackend(seed=0),
                             output_root=tmp_path, make_preview=True)
    assert plt.get_fignums() == []
    # The run itself still succeeds; only the preview is skipped.
    assert (Path(out.output_dir) / "metadata.json").is_file()
    assert not (Path(out.output_dir) / "preview.png").exists()


# --- DeepLensBackend source-redshift limit (#558) ----------------------------


class _SpyDeepLens:
    """Fake ``deeplense.lens.DeepLens`` that records each call made on it."""

    calls: list = []

    def __init__(self, **kwargs):
        self.calls.append(("DeepLens", kwargs))

    def __getattr__(self, name):
        def method(*args):
            self.calls.append((name, args))
            if name in ("simple_sim", "simple_sim_2"):
                self.image_real = np.zeros((2, 2))

        return method


@pytest.fixture
def spy_deeplense(monkeypatch):
    """Install the spy as ``deeplense.lens``, plus a stub HST band for Model_III."""
    monkeypatch.setattr(_SpyDeepLens, "calls", [])
    lens = types.ModuleType("deeplense.lens")
    lens.DeepLens = _SpyDeepLens
    hst = types.ModuleType("lenstronomy.SimulationAPI.ObservationConfig.HST")
    hst.HST = lambda **kw: types.SimpleNamespace(kwargs_single_band=lambda: kw)
    for mod in (lens, hst):
        monkeypatch.setitem(sys.modules, mod.__name__, mod)
    return _SpyDeepLens.calls


@pytest.mark.parametrize("seed", [None, 7])
@pytest.mark.parametrize(
    ("model", "z_source"),
    [
        (SimModelConfig.MODEL_II, 1.5),
        (SimModelConfig.MODEL_III, 1.5),
        (SimModelConfig.MODEL_II, math.nextafter(1.0, 2.0)),
    ],
)
def test_deeplens_rejects_z_source_above_1_for_model_ii_and_iii(
    spy_deeplense, model, z_source, seed
):
    cfg = _cfg(model_config_name=model, z_source=z_source)
    with pytest.raises(ValueError) as exc_info:
        DeepLensBackend().generate(cfg, seed=seed)
    message = str(exc_info.value)
    assert model.value in message
    assert f"z_source={z_source}" in message
    assert "z_source <= 1.0" in message
    assert spy_deeplense == []  # rejected before the simulator is constructed
    assert cfg.z_source == z_source  # not clamped


@pytest.mark.parametrize(
    ("model", "z_source", "model_calls"),
    [
        (SimModelConfig.MODEL_I, 1.5, ["make_source_light", "simple_sim"]),
        (SimModelConfig.MODEL_II, 0.8, ["set_instrument", "make_source_light_mag", "simple_sim_2"]),
        (SimModelConfig.MODEL_II, 1.0, ["set_instrument", "make_source_light_mag", "simple_sim_2"]),
        (SimModelConfig.MODEL_III, 1.0, ["make_source_light_mag", "simple_sim_2"]),
    ],
)
def test_deeplens_still_renders_supported_source_redshifts(
    spy_deeplense, model, z_source, model_calls
):
    cfg = _cfg(model_config_name=model, z_source=z_source, num_images=2)
    images = DeepLensBackend().generate(cfg)
    per_image = ["DeepLens", "make_single_halo", "make_old_cdm", *model_calls]
    assert [name for name, _ in spy_deeplense] == per_image * 2
    assert spy_deeplense[0][1]["z_gal"] == z_source
    assert len(images) == 2


def test_mock_backend_has_no_source_redshift_limit():
    cfg = _cfg(model_config_name=SimModelConfig.MODEL_II, z_source=1.5)
    assert [im.shape for im in MockBackend(seed=0).generate(cfg)] == [(64, 64)] * 3


# --- DeepLensBackend z_source and Om0 limits (#1291) -------------------------


def _cosmology(om0):
    return {"H0": 70.0, "Om0": om0, "Ob0": 0.05}


def _z_source_limit_message(z_source):
    return (
        "z_source must be <= 4.0 (pyHalo, used by DeepLenseSim, has redshift "
        f"tables up to z = 4); got z_source={z_source}"
    )


def _om0_limit_message(om0):
    return (
        "cosmology.Om0 must be <= 1.0 (DeepLenseSim's Einstein radius is "
        f"complex above it); got Om0={om0}"
    )


@pytest.mark.parametrize("seed", [None, 7])
@pytest.mark.parametrize(
    ("overrides", "expected"),
    [
        ({"z_source": 4.03}, _z_source_limit_message(4.03)),
        ({"z_source": 6.0}, _z_source_limit_message(6.0)),
        (
            {"z_source": math.nextafter(4.0, 5.0)},
            _z_source_limit_message(math.nextafter(4.0, 5.0)),
        ),
        ({"cosmology": _cosmology(1.2)}, _om0_limit_message(1.2)),
        (
            {"cosmology": _cosmology(math.nextafter(1.0, 2.0))},
            _om0_limit_message(math.nextafter(1.0, 2.0)),
        ),
        (
            {"model_config_name": SimModelConfig.MODEL_III, "cosmology": _cosmology(1.2)},
            _om0_limit_message(1.2),
        ),
    ],
)
def test_deeplens_rejects_z_source_above_4_and_om0_above_1(
    spy_deeplense, overrides, expected, seed
):
    with pytest.raises(ValueError) as exc_info:
        DeepLensBackend().generate(_cfg(**overrides), seed=seed)
    assert str(exc_info.value) == expected
    assert spy_deeplense == []  # rejected before the simulator is constructed


def test_deeplens_model_ii_source_above_4_keeps_the_model_ii_message(spy_deeplense):
    cfg = _cfg(model_config_name=SimModelConfig.MODEL_II, z_source=6.0)
    with pytest.raises(ValueError, match="Model_II supports z_source <= 1.0 only"):
        DeepLensBackend().generate(cfg)
    assert spy_deeplense == []


@pytest.mark.parametrize(
    ("model", "overrides"),
    [
        (SimModelConfig.MODEL_I, {"z_source": 4.0}),
        (SimModelConfig.MODEL_I, {"cosmology": _cosmology(1.0)}),
        (SimModelConfig.MODEL_II, {"cosmology": _cosmology(1.0)}),
    ],
)
def test_deeplens_still_renders_z_source_4_and_om0_1(spy_deeplense, model, overrides):
    cfg = _cfg(model_config_name=model, num_images=1, **overrides)
    images = DeepLensBackend().generate(cfg)
    assert len(images) == 1
    assert spy_deeplense[0][1]["z_gal"] == cfg.z_source
    assert spy_deeplense[0][1]["Om0"] == cfg.cosmology.Om0


def test_mock_backend_has_no_z_source_or_om0_limit():
    cfg = _cfg(z_source=6.0, cosmology=_cosmology(1.2))
    assert [im.shape for im in MockBackend(seed=0).generate(cfg)] == [(150, 150)] * 3
