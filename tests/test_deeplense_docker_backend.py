"""Offline unit tests for ``DeepLensDockerBackend`` (#425 M1)."""

from __future__ import annotations

import io
import math
import json
import subprocess
from types import SimpleNamespace

import numpy as np
import pytest

from dlens.schemas import SimConfig, SimModelConfig, SubstructureType
from dlens.tools import _sim_backends
from dlens.tools._sandbox import _MAX_OUTPUT_BYTES, DockerSandbox, ExecResult
from dlens.tools._sim_backends import DeepLensDockerBackend, get_backend
from dlens.tools._sim_runner import execute_simulation


def _cfg(**overrides) -> SimConfig:
    defaults = {
        "substructure_type": SubstructureType.NO_SUBSTRUCTURE,
        "model_config_name": SimModelConfig.MODEL_II,
        "num_images": 2,
    }
    defaults.update(overrides)
    return SimConfig(**defaults)


def _npy_bytes(arr: np.ndarray) -> bytes:
    buf = io.BytesIO()
    np.save(buf, arr, allow_pickle=False)
    return buf.getvalue()


def test_get_backend_registers_deeplense_docker_and_keeps_auto_unchanged(monkeypatch):
    backend = get_backend("deeplense-docker")
    assert isinstance(backend, DeepLensDockerBackend)
    assert backend.name == "deeplense-docker"

    monkeypatch.setattr(_sim_backends, "deeplense_available", lambda: False)
    assert get_backend("auto").name == "mock"


def test_deeplense_docker_backend_round_trip_with_mocked_subprocess(
    monkeypatch, tmp_path
):
    stack = np.stack(
        [
            np.arange(64 * 64, dtype=np.float64).reshape(64, 64),
            np.arange(64 * 64, dtype=np.float64).reshape(64, 64) + 1.0,
        ],
        axis=0,
    )
    expected_bytes = _npy_bytes(stack)
    seen: dict[str, object] = {}

    def fake_run(cmd, **kwargs):
        if cmd[:3] == ["docker", "image", "inspect"]:
            return SimpleNamespace(
                returncode=0,
                stdout=json.dumps([{"Id": "sha256:abc", "Config": {"Labels": {}}}]),
                stderr="",
            )
        vol_idx = cmd.index("-v") + 1
        workdir = cmd[vol_idx].split(":/work")[0]
        from pathlib import Path

        work = Path(workdir)
        seen["payload"] = json.loads((work / "config.json").read_text(encoding="utf-8"))
        seen["cmd"] = cmd
        (work / "output.npy").write_bytes(expected_bytes)
        return SimpleNamespace(returncode=0)

    monkeypatch.setenv("DLENS_SANDBOX_DIR", str(tmp_path))
    monkeypatch.setattr(subprocess, "run", fake_run)

    backend = DeepLensDockerBackend(sandbox=DockerSandbox(image="dlens:test"))
    images = backend.generate(_cfg(num_images=2), seed=42)

    assert len(images) == 2
    assert np.array_equal(images[0], stack[0])
    assert np.array_equal(images[1], stack[1])
    assert seen["payload"]["seed"] == 42
    assert seen["payload"]["num_images"] == 2
    assert seen["cmd"][-2:] == ["python", "/opt/dlens/render_deeplense.py"]


def test_preflight_size_check_rejects_oversized_stack_before_docker(monkeypatch):
    def fail_run(*_args, **_kwargs):
        raise AssertionError("Docker must not be invoked when pre-flight size check fails")

    monkeypatch.setattr(subprocess, "run", fail_run)
    cfg = _cfg(model_config_name=SimModelConfig.MODEL_I, num_images=100).model_copy(
        update={"num_images": 400}
    )
    backend = DeepLensDockerBackend(sandbox=DockerSandbox(image="dlens:test"))

    with pytest.raises(ValueError, match=str(_MAX_OUTPUT_BYTES)):
        backend.generate(cfg)


@pytest.mark.parametrize("bad_seed", [-1, True])
def test_rejects_invalid_seed_before_docker(monkeypatch, bad_seed):
    monkeypatch.setattr(
        subprocess,
        "run",
        lambda *_a, **_kw: (_ for _ in ()).throw(AssertionError("should not run")),
    )
    backend = DeepLensDockerBackend(sandbox=DockerSandbox(image="dlens:test"))
    with pytest.raises(ValueError, match="seed must be a non-negative integer"):
        backend.generate(_cfg(), seed=bad_seed)


def test_rejects_non_finite_wrong_shape_bad_dtype_and_container_error():
    class FakeSandbox:
        def __init__(self, result: ExecResult):
            self._result = result

        def run_script(self, *_args, **_kwargs) -> ExecResult:
            return self._result

    # 1. Container error
    with pytest.raises(RuntimeError, match="deeplense-docker render failed"):
        DeepLensDockerBackend(
            sandbox=FakeSandbox(ExecResult(ok=False, error="timed out after 10s"))
        ).generate(_cfg())

    # 1b. Container error includes stderr tail even when error is set
    with pytest.raises(
        RuntimeError,
        match=r"docker run exited with code 1\nTraceback: boom",
    ):
        DeepLensDockerBackend(
            sandbox=FakeSandbox(
                ExecResult(
                    ok=False,
                    returncode=1,
                    stderr="Traceback: boom\n",
                    error="docker run exited with code 1",
                )
            )
        ).generate(_cfg())

    # 2. Non-finite output
    bad_nan = np.ones((2, 64, 64), dtype=np.float64)
    bad_nan[0, 0, 0] = np.nan
    with pytest.raises(ValueError, match="non-finite"):
        DeepLensDockerBackend(
            sandbox=FakeSandbox(ExecResult(ok=True, output=_npy_bytes(bad_nan)))
        ).generate(_cfg())

    # 3. Wrong shape (e.g. 2-D instead of 3-D stack)
    with pytest.raises(ValueError, match="shape mismatch"):
        DeepLensDockerBackend(
            sandbox=FakeSandbox(
                ExecResult(ok=True, output=_npy_bytes(np.zeros((64, 64), dtype=np.float64)))
            )
        ).generate(_cfg())

    # 4. Unsupported dtype (bool)
    with pytest.raises(ValueError, match="unsupported deeplense-docker output dtype"):
        DeepLensDockerBackend(
            sandbox=FakeSandbox(
                ExecResult(ok=True, output=_npy_bytes(np.zeros((2, 64, 64), dtype=bool)))
            )
        ).generate(_cfg())

    # 5. .npz archive instead of single .npy array
    npz_buf = io.BytesIO()
    np.savez(npz_buf, a=np.zeros((2, 64, 64), dtype=np.float64))
    with pytest.raises(TypeError, match="single .npy array"):
        DeepLensDockerBackend(
            sandbox=FakeSandbox(ExecResult(ok=True, output=npz_buf.getvalue()))
        ).generate(_cfg())


def test_execute_simulation_integration_with_mocked_deeplense_docker(tmp_path):
    from pathlib import Path

    stack = np.stack(
        [
            np.arange(64 * 64, dtype=np.float64).reshape(64, 64),
            np.arange(64 * 64, dtype=np.float64).reshape(64, 64) + 2.0,
        ],
        axis=0,
    )

    class FakeSandbox:
        def run_script(self, *_args, **_kwargs) -> ExecResult:
            return ExecResult(ok=True, output=_npy_bytes(stack))

    backend = DeepLensDockerBackend(sandbox=FakeSandbox())
    out = execute_simulation(
        _cfg(num_images=2),
        backend=backend,
        output_root=tmp_path,
        make_preview=False,
        seed=17,
    )

    run_dir = Path(out.output_dir)
    assert out.backend == "deeplense-docker"
    assert out.num_generated == 2
    assert (run_dir / "metadata.json").is_file()
    assert (run_dir / "seed.json").is_file()
    assert np.array_equal(np.load(run_dir / out.filenames[0]), stack[0])
    assert np.array_equal(np.load(run_dir / out.filenames[1]), stack[1])


@pytest.mark.parametrize(
    ("model", "z_source"),
    [
        (SimModelConfig.MODEL_II, 1.5),
        (SimModelConfig.MODEL_III, 1.5),
        (SimModelConfig.MODEL_II, math.nextafter(1.0, 2.0)),
    ],
)
def test_docker_backend_rejects_z_source_above_1_before_sandbox(model, z_source):
    calls = []

    class StubSandbox:
        def run_script(self, script, *, input_json, timeout):
            calls.append(script)
            return SimpleNamespace(ok=False, output=None, stdout="", stderr="", error="x")

    cfg = _cfg(model_config_name=model, z_source=z_source, num_images=1)
    with pytest.raises(ValueError, match="z_source <= 1.0"):
        DeepLensDockerBackend(sandbox=StubSandbox()).generate(cfg)
    assert calls == []


@pytest.mark.parametrize(
    ("model", "z_source", "size"),
    [
        (SimModelConfig.MODEL_I, 1.5, 150),
        (SimModelConfig.MODEL_II, 1.0, 64),
        (SimModelConfig.MODEL_III, 1.0, 64),
    ],
)
def test_docker_backend_valid_z_source_reaches_sandbox(model, z_source, size):
    calls = []
    stack = np.zeros((1, size, size))

    class StubSandbox:
        def run_script(self, script, *, input_json, timeout):
            calls.append(json.loads(input_json))
            return SimpleNamespace(
                ok=True, output=_npy_bytes(stack), stdout="", stderr="", error=None
            )

    cfg = _cfg(model_config_name=model, z_source=z_source, num_images=1)
    images = DeepLensDockerBackend(sandbox=StubSandbox()).generate(cfg)
    assert len(calls) == 1
    assert images[0].shape == (size, size)


@pytest.mark.parametrize(
    ("overrides", "match"),
    [
        ({"z_source": 4.03}, r"z_source must be <= 4\.0 .*got z_source=4\.03$"),
        ({"z_source": 6.0}, r"z_source must be <= 4\.0 .*got z_source=6\.0$"),
        (
            {"cosmology": {"H0": 70.0, "Om0": 1.2, "Ob0": 0.05}},
            r"cosmology\.Om0 must be <= 1\.0 .*got Om0=1\.2$",
        ),
    ],
)
def test_docker_backend_rejects_z_source_above_4_and_om0_above_1_before_sandbox(
    overrides, match
):
    calls = []

    class StubSandbox:
        def run_script(self, script, *, input_json, timeout):
            calls.append(script)
            return SimpleNamespace(ok=False, output=None, stdout="", stderr="", error="x")

    cfg = _cfg(model_config_name=SimModelConfig.MODEL_I, num_images=1, **overrides)
    with pytest.raises(ValueError, match=match):
        DeepLensDockerBackend(sandbox=StubSandbox()).generate(cfg)
    assert calls == []


@pytest.mark.parametrize(
    "overrides",
    [{"z_source": 4.0}, {"cosmology": {"H0": 70.0, "Om0": 1.0, "Ob0": 0.05}}],
)
def test_docker_backend_z_source_4_and_om0_1_reach_sandbox(overrides):
    calls = []
    stack = np.zeros((1, 150, 150))

    class StubSandbox:
        def run_script(self, script, *, input_json, timeout):
            calls.append(json.loads(input_json))
            return SimpleNamespace(
                ok=True, output=_npy_bytes(stack), stdout="", stderr="", error=None
            )

    cfg = _cfg(model_config_name=SimModelConfig.MODEL_I, num_images=1, **overrides)
    DeepLensDockerBackend(sandbox=StubSandbox()).generate(cfg)
    assert len(calls) == 1
    assert calls[0]["z_source"] == cfg.z_source
    assert calls[0]["cosmology"]["Om0"] == cfg.cosmology.Om0
