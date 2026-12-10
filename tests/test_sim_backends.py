"""Mock backend, runner, output layout, and backend selection (offline)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from dlens.schemas import SimConfig, SimModelConfig, SubstructureType
from dlens.tools._sim_backends import MockBackend, deeplense_available, get_backend
from dlens.tools._sim_runner import execute_simulation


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
    assert out.image_shape == (150, 150)
    assert out.backend == "mock"
    assert out.filenames == [f"vortex_{out.run_id}_{i:04d}.npy" for i in range(4)]

    run_dir = Path(out.output_dir)
    assert run_dir.parent == tmp_path
    for name in out.filenames:
        assert (run_dir / name).exists()

    meta = json.loads((run_dir / "metadata.json").read_text())
    assert meta["run_id"] == out.run_id
    assert meta["image_shape"] == [150, 150]
    assert meta["config"]["substructure_type"] == "vortex"
    assert meta["config"]["axion_mass"] == 1e-23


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


def test_runner_removes_run_directory_when_backend_returns_no_images(tmp_path: Path):
    class EmptyBackend:
        name = "empty"

        def generate(self, config):
            return []

    with pytest.raises(RuntimeError, match="^Backend returned no images\\.$"):
        execute_simulation(_cfg(), backend=EmptyBackend(), output_root=tmp_path,
                           make_preview=False)

    assert list(tmp_path.iterdir()) == []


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


class _FixedBackend:
    """Backend that returns whatever it was constructed with."""

    name = "fixed"

    def __init__(self, images):
        self._images = images

    def generate(self, config):
        return self._images


@pytest.mark.parametrize(
    ("images", "match"),
    [
        ([np.zeros(4), np.zeros(4), np.zeros(4)], "must be 2-D"),
        ([np.zeros((4, 4, 3))] * 3, "must be 2-D"),
        ([np.zeros((4, 4)), np.zeros((4, 4)), np.zeros((5, 5))], "same shape"),
        ([np.zeros((4, 4))] * 2, "returned 2 images; config requested 3"),
        ([np.zeros((4, 4)), np.full((4, 4), np.nan), np.zeros((4, 4))], "NaN or infinite"),
        ([np.zeros((4, 4)), np.zeros((4, 4)), np.full((4, 4), np.inf)], "NaN or infinite"),
        ([np.array([["a"]])] * 3, "dtype"),
        (np.zeros((3, 4)), "single array"),
    ],
)
def test_runner_rejects_invalid_backend_output(tmp_path: Path, images, match):
    # Regression: images were saved without checks, so 1-D images crashed with an
    # IndexError, 3-D or mixed shapes gave wrong metadata, short batches went
    # unnoticed, and NaN pixels produced an invalid metadata.json.
    with pytest.raises(RuntimeError, match=match):
        execute_simulation(_cfg(num_images=3), backend=_FixedBackend(images),
                           output_root=tmp_path, make_preview=False)
    assert list(tmp_path.iterdir()) == []


def test_runner_accepts_stacked_array_from_backend(tmp_path: Path):
    # Regression: a stacked (N, H, W) array made `if not images` raise
    # "truth value of an array is ambiguous".
    stack = np.arange(3 * 4 * 5, dtype=np.float64).reshape(3, 4, 5)
    out = execute_simulation(_cfg(num_images=3), backend=_FixedBackend(stack),
                             output_root=tmp_path, make_preview=False)
    assert out.num_generated == 3
    assert out.image_shape == (4, 5)
    assert out.pixel_value_range == (0.0, float(stack.max()))
    first = np.load(Path(out.output_dir) / out.filenames[0])
    assert np.array_equal(first, stack[0])


def test_runner_metadata_is_strict_json(tmp_path: Path):
    out = execute_simulation(_cfg(), backend=MockBackend(seed=0), output_root=tmp_path,
                             make_preview=False)
    text = (Path(out.output_dir) / "metadata.json").read_text()

    def _reject(token):
        raise ValueError(f"non-standard JSON constant {token}")

    meta = json.loads(text, parse_constant=_reject)
    assert meta["pixel_value_range"] == list(out.pixel_value_range)
    assert not list(Path(out.output_dir).glob(".*.tmp"))


def test_runner_filenames_do_not_collide_across_runs(tmp_path: Path):
    # Regression: every run named its files `<class>_0000.npy`, so copying two
    # runs of the same class into one dataset folder overwrote images.
    a = execute_simulation(_cfg(), backend=MockBackend(seed=0), output_root=tmp_path,
                           make_preview=False)
    b = execute_simulation(_cfg(), backend=MockBackend(seed=1), output_root=tmp_path,
                           make_preview=False)
    assert not set(a.filenames) & set(b.filenames)
    # Names still match the `<class>_*.npy` glob the training loaders use.
    assert all(name.startswith("cdm_") and name.endswith(".npy")
               for name in a.filenames + b.filenames)


def test_preview_does_not_change_global_matplotlib_backend(tmp_path: Path):
    # Regression: the preview called matplotlib.use("Agg"), switching the
    # backend for the whole process (breaking notebook / GUI plotting).
    matplotlib = pytest.importorskip("matplotlib")
    before = matplotlib.get_backend()
    out = execute_simulation(_cfg(), backend=MockBackend(seed=0), output_root=tmp_path,
                             make_preview=True)
    assert matplotlib.get_backend() == before
    assert (Path(out.output_dir) / "preview.png").exists()


def test_preview_failure_does_not_fail_run(tmp_path: Path, monkeypatch):
    pytest.importorskip("matplotlib")
    from matplotlib.figure import Figure

    def boom(self, *args, **kwargs):
        raise RuntimeError("savefig failed")

    monkeypatch.setattr(Figure, "savefig", boom)
    out = execute_simulation(_cfg(), backend=MockBackend(seed=0), output_root=tmp_path,
                             make_preview=True)
    run_dir = Path(out.output_dir)
    assert (run_dir / "metadata.json").exists()
    assert not (run_dir / "preview.png").exists()
