"""Regression checks for the reproducibility facts captured in a run manifest."""

from __future__ import annotations

import os
import platform
from datetime import datetime, timedelta

import pytest

from dlens.schemas._downstream import TrainResult
from dlens.schemas._experiment import ExperimentRun, ExperimentState
from dlens.schemas._model_design import ArchFamily, ArchitectureSpec, TrainingConfig
from dlens.schemas._run_manifest import RunManifest
from dlens.tools import _provenance, _run_manifest


@pytest.fixture
def manifest(monkeypatch, tmp_path) -> RunManifest:
    """Record a completed training run on a known, simulated machine."""
    monkeypatch.setattr(platform, "platform", lambda: "Linux-test")
    monkeypatch.setattr(platform, "machine", lambda: "aarch64")
    monkeypatch.setattr(platform, "processor", lambda: "Test CPU")
    monkeypatch.setattr(os, "cpu_count", lambda: 8)
    monkeypatch.setattr(_run_manifest, "_git_commit", lambda: "ab" * 20)
    monkeypatch.setattr(_run_manifest, "_git_dirty", lambda: True)
    monkeypatch.setattr(
        _run_manifest,
        "_collect_software_versions",
        lambda: {"python": "3.12.0", "torch": "2.5.1"},
    )

    # Keep provenance creation offline and independent of installed PyTorch
    # and of the state of the checkout running the test.
    monkeypatch.setattr(_provenance, "_git_commit", lambda: "ab" * 20)
    monkeypatch.setattr(_provenance, "_git_dirty", lambda: True)
    monkeypatch.setattr(_provenance, "_torch_version", lambda: "2.5.1")
    provenance = _provenance.make_provenance(
        backend="torch",
        device="cuda",
        seed=1,
        architecture=ArchitectureSpec(
            name="tiny", family=ArchFamily.CNN, input_shape=(64, 64),
            channels=1, num_classes=3,
        ),
        training_config=TrainingConfig(
            loss="cross_entropy", optimizer="adamw", learning_rate=1e-3,
            batch_size=8, epochs=1,
        ),
    )
    result = TrainResult(
        run_id="manifest-test",
        weights_path=str(tmp_path / "weights.pt"),
        backend="torch",
        num_classes=3,
        metrics={"accuracy": 0.9},
        provenance=provenance,
    )
    state = ExperimentState(
        hypothesis="Manifest facts",
        runs=[ExperimentRun(iteration=0, train_result=result)],
    )
    return _run_manifest.build_run_manifest(
        manifest_path=tmp_path / "manifest.json", state=state,
    )


@pytest.mark.parametrize(
    ("field", "expected"),
    [
        ("git_commit", "ab" * 20),
        ("git_dirty", True),
        ("software_versions", {"python": "3.12.0", "torch": "2.5.1"}),
        ("hardware.platform", "Linux-test"),
        ("hardware.machine", "aarch64"),
        ("hardware.processor", "Test CPU"),
        ("hardware.cpu_count", 8),
        ("hardware.device", "cuda"),
    ],
)
def test_manifest_records_fact(manifest, field, expected):
    value = manifest.model_dump()
    for key in field.split("."):
        value = value[key]
    assert value == expected


def test_manifest_created_at_is_utc(manifest):
    created_at = datetime.fromisoformat(manifest.created_at)
    assert created_at.utcoffset() == timedelta(0)
