"""Offline tests pinning the 9 provenance facts recorded in a run manifest (#1271)."""

from __future__ import annotations

import os
import platform
from datetime import datetime, timedelta
from pathlib import Path

import pytest

from dlens.schemas._downstream import TrainResult
from dlens.schemas._experiment import ExperimentRun, ExperimentState
from dlens.schemas._model_design import ArchFamily, ArchitectureSpec, TrainingConfig
from dlens.schemas._run_manifest import RunManifest
from dlens.tools import _provenance, _run_manifest

MODEL = ArchitectureSpec(
    name="tiny",
    family=ArchFamily.CNN,
    input_shape=(64, 64),
    channels=1,
    num_classes=3,
)
CONFIG = TrainingConfig(
    loss="cross_entropy",
    optimizer="adamw",
    learning_rate=1e-3,
    batch_size=8,
    epochs=1,
)

FAKE_PLATFORM = "Linux-6.8-x86_64"
FAKE_MACHINE = "x86_64"
FAKE_PROCESSOR = "Example CPU"
FAKE_CPU_COUNT = 12
FAKE_DEVICE = "cuda"
FAKE_COMMIT = "a" * 40
FAKE_DIRTY = True
FAKE_VERSIONS = {"python": "3.12.1", "torch": "2.5.0"}


def _finished_run(weights_path: Path, device: str) -> ExperimentState:
    """Return a minimal experiment state with one completed run on ``device``."""
    provenance = _provenance.make_provenance(
        backend="torch",
        device=device,
        seed=0,
        architecture=MODEL,
        training_config=CONFIG,
    )
    trained = TrainResult(
        run_id="r0",
        weights_path=str(weights_path),
        backend="torch",
        num_classes=3,
        metrics={"accuracy": 0.9},
        provenance=provenance,
    )
    return ExperimentState(
        hypothesis="example",
        runs=[ExperimentRun(iteration=0, train_result=trained)],
    )


@pytest.fixture
def manifest(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> RunManifest:
    """Build a run manifest on a stubbed machine so every recorded fact is fixed."""
    monkeypatch.setattr(platform, "platform", lambda: FAKE_PLATFORM)
    monkeypatch.setattr(platform, "machine", lambda: FAKE_MACHINE)
    monkeypatch.setattr(platform, "processor", lambda: FAKE_PROCESSOR)
    monkeypatch.setattr(os, "cpu_count", lambda: FAKE_CPU_COUNT)
    monkeypatch.setattr(_run_manifest, "_git_commit", lambda: FAKE_COMMIT)
    monkeypatch.setattr(_run_manifest, "_git_dirty", lambda: FAKE_DIRTY)
    monkeypatch.setattr(
        _run_manifest,
        "_collect_software_versions",
        lambda: dict(FAKE_VERSIONS),
    )

    state = _finished_run(tmp_path / "w.pt", FAKE_DEVICE)
    return _run_manifest.build_run_manifest(
        manifest_path=tmp_path / "run_manifest.json",
        state=state,
    )


@pytest.mark.parametrize(
    ("field", "expected"),
    [
        ("hardware.platform", FAKE_PLATFORM),
        ("hardware.machine", FAKE_MACHINE),
        ("hardware.processor", FAKE_PROCESSOR),
        ("hardware.cpu_count", FAKE_CPU_COUNT),
        ("hardware.device", FAKE_DEVICE),
        ("git_commit", FAKE_COMMIT),
        ("git_dirty", FAKE_DIRTY),
        ("software_versions", FAKE_VERSIONS),
    ],
)
def test_manifest_records_fact(manifest: RunManifest, field: str, expected: object) -> None:
    value: object = manifest
    for part in field.split("."):
        value = getattr(value, part)
    assert value == expected


def test_manifest_created_at_is_utc_timestamp(manifest: RunManifest) -> None:
    parsed = datetime.fromisoformat(manifest.created_at)
    assert parsed.utcoffset() == timedelta(0)
