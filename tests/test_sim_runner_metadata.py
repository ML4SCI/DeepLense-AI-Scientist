"""metadata.json is written atomically and as strict JSON (#260)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from dlens.schemas import SimConfig, SimOutput, SubstructureType
from dlens.tools import _sim_runner
from dlens.tools._sim_backends import MockBackend
from dlens.tools._sim_runner import execute_simulation


def _cfg(**kw) -> SimConfig:
    base = dict(substructure_type=SubstructureType.CDM, num_images=2)
    base.update(kw)
    return SimConfig(**base)


def _output(tmp_path: Path, **kw) -> SimOutput:
    data = dict(
        run_id="run0001",
        config=_cfg(),
        num_generated=1,
        image_shape=(8, 8),
        pixel_value_range=(0.0, 1.0),
        timestamp="2026-12-14T00:00:00+00:00",
        output_dir=str(tmp_path / "run0001"),
        filenames=["a.npy"],
        backend="mock",
    )
    data.update(kw)
    return SimOutput(**data)


def test_metadata_is_written_as_strict_json(tmp_path: Path) -> None:
    path = tmp_path / "metadata.json"
    _sim_runner._write_metadata(path, _output(tmp_path))

    raw = path.read_text(encoding="utf-8")
    assert "NaN" not in raw and "Infinity" not in raw
    assert json.loads(raw)["run_id"] == "run0001"
    assert not (tmp_path / ".metadata.json.tmp").exists()


def test_non_finite_value_raises_and_writes_nothing(tmp_path: Path) -> None:
    path = tmp_path / "metadata.json"
    output = _output(tmp_path, pixel_value_range=(float("nan"), 1.0))

    with pytest.raises(ValueError):
        _sim_runner._write_metadata(path, output)

    assert not path.exists()
    assert not (tmp_path / ".metadata.json.tmp").exists()


def test_failed_replace_leaves_no_partial_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    path = tmp_path / "metadata.json"

    def boom(src: object, dst: object) -> None:
        raise OSError("no space left on device")

    monkeypatch.setattr(_sim_runner.os, "replace", boom)
    with pytest.raises(OSError):
        _sim_runner._write_metadata(path, _output(tmp_path))

    assert not path.exists()
    assert not (tmp_path / ".metadata.json.tmp").exists()


def test_execute_simulation_writes_readable_metadata(tmp_path: Path) -> None:
    output = execute_simulation(
        _cfg(num_images=2),
        backend=MockBackend(seed=0),
        output_root=tmp_path,
        make_preview=False,
    )

    run_dir = Path(output.output_dir)
    metadata = run_dir / "metadata.json"
    assert metadata.exists()
    assert json.loads(metadata.read_text(encoding="utf-8"))["run_id"] == output.run_id
    assert [p.name for p in run_dir.iterdir() if p.name.endswith(".tmp")] == []
