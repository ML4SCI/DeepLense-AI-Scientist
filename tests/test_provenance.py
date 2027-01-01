"""Tests for defensive training provenance capture."""

from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path

import numpy as np
import pytest
from dlens.schemas._downstream import DatasetRef
from dlens.schemas._model_design import ArchFamily, ArchitectureSpec, TrainingConfig
from dlens.tools import _provenance
from dlens.tools._torch_backends import _device
from dlens.tools._training import CentroidTrainBackend, MockTrainBackend


def _inputs() -> tuple[ArchitectureSpec, TrainingConfig]:
    return (
        ArchitectureSpec(
            name="resnet18",
            family=ArchFamily.RESNET,
            input_shape=(16, 16),
            num_classes=2,
        ),
        TrainingConfig(loss="cross_entropy", epochs=2),
    )


def _inputs_with_stages() -> tuple[ArchitectureSpec, TrainingConfig]:
    """Inputs whose architecture carries mutable per-stage lists."""
    return (
        ArchitectureSpec(
            name="cnn_s2w8",
            family=ArchFamily.CNN,
            input_shape=(16, 16),
            num_classes=2,
            depths=[1, 1],
            widths=[8, 16],
        ),
        TrainingConfig(loss="cross_entropy", epochs=2),
    )


def _edit_inputs(arch: ArchitectureSpec, config: TrainingConfig) -> None:
    """Edit the caller's objects in place, as when reusing them for a next run."""
    config.epochs = 77
    arch.widths[1] = 512
    arch.depths[0] = 3


def _assert_original_inputs_recorded(record) -> None:
    assert record.training_config.epochs == 2
    assert record.architecture.widths == [8, 16]
    assert record.architecture.depths == [1, 1]


def test_provenance_records_git_and_configuration(monkeypatch):
    arch, config = _inputs()

    class Completed:
        stdout = "a" * 40 + "\n"

    seen = {}

    def git_run(*args, **kwargs):
        command = args[0]
        seen.setdefault("commands", []).append(command)
        seen["cwd"] = kwargs["cwd"]
        seen.setdefault("timeouts", []).append(kwargs["timeout"])
        if command == ["git", "rev-parse", "HEAD"]:
            return Completed()
        return type("Status", (), {"stdout": " M src/dlens/tools/_provenance.py\n"})()

    monkeypatch.setattr(_provenance.subprocess, "run", git_run)
    record = _provenance.make_provenance(
        backend="torch",
        device="cpu",
        seed=7,
        architecture=arch,
        training_config=config,
    )

    assert seen["cwd"] == Path(_provenance.__file__).resolve().parent
    assert seen["commands"] == [
        ["git", "rev-parse", "HEAD"],
        ["git", "status", "--porcelain", "--untracked-files=no"],
    ]
    assert seen["timeouts"] == [5, 5]
    assert record.git_commit == "a" * 40
    assert record.git_dirty is True
    assert record.device == "cpu"
    assert record.seed == 7
    assert record.architecture == arch
    assert record.training_config == config


def test_provenance_survives_missing_git(monkeypatch):
    arch, config = _inputs()

    def missing_git(*args, **kwargs):
        raise _provenance.subprocess.SubprocessError("not a checkout")

    monkeypatch.setattr(_provenance.subprocess, "run", missing_git)
    record = _provenance.make_provenance(
        backend="mock",
        device="cpu",
        seed=None,
        architecture=arch,
        training_config=config,
    )

    assert record.git_commit is None
    assert record.git_dirty is None
    assert record.python_version


def test_provenance_survives_git_timeout(monkeypatch):
    arch, config = _inputs()

    def timed_out_git(*args, **kwargs):
        raise _provenance.subprocess.TimeoutExpired(args[0], kwargs["timeout"])

    monkeypatch.setattr(_provenance.subprocess, "run", timed_out_git)
    record = _provenance.make_provenance(
        backend="mock",
        device="cpu",
        seed=None,
        architecture=arch,
        training_config=config,
    )

    assert record.git_commit is None
    assert record.git_dirty is None


def test_provenance_rejects_non_commit_output(monkeypatch):
    arch, config = _inputs()

    class Completed:
        stdout = "TOKEN=do-not-record\n"

    def git_run(*args, **kwargs):
        if args[0] == ["git", "rev-parse", "HEAD"]:
            return Completed()
        return type("Status", (), {"stdout": ""})()

    monkeypatch.setattr(_provenance.subprocess, "run", git_run)
    record = _provenance.make_provenance(
        backend="centroid",
        device="cpu",
        seed=None,
        architecture=arch,
        training_config=config,
    )

    assert record.git_commit is None
    assert record.git_dirty is False
    assert "TOKEN" not in record.model_dump_json()


def _init_git_checkout(
    tmp_path: Path, monkeypatch, *, commit_env: dict[str, str] | None = None
) -> tuple[Path, Path]:
    repo = tmp_path / "repo"
    repo.mkdir()
    subprocess.run(["git", "init", "-q"], cwd=repo, check=True)
    source = repo / "src" / "dlens" / "tools" / "_provenance.py"
    source.parent.mkdir(parents=True)
    source.write_text("tracked provenance test fixture\n")
    subprocess.run(["git", "add", "."], cwd=repo, check=True)
    subprocess.run(
        ["git", "-c", "user.name=Provenance Test",
         "-c", "user.email=provenance@example.invalid",
         "-c", "commit.gpgsign=false",
         "commit", "--no-verify", "-qm", "initial"],
        cwd=repo,
        env=commit_env,
        check=True,
    )
    monkeypatch.setattr(_provenance, "__file__", str(source))
    return repo, source


def test_git_dirty_ignores_untracked_run_outputs(tmp_path, monkeypatch):
    repo, _ = _init_git_checkout(tmp_path, monkeypatch)
    (repo / "models" / "abcd1234").mkdir(parents=True)
    (repo / "models" / "abcd1234" / "centroids.npz").write_bytes(b"run output")
    (repo / "simulations" / "efgh5678").mkdir(parents=True)
    (repo / "simulations" / "efgh5678" / "metadata.json").write_text("{}")

    assert _provenance._git_dirty() is False


def test_git_dirty_detects_modified_tracked_file(tmp_path, monkeypatch):
    _, source = _init_git_checkout(tmp_path, monkeypatch)
    source.write_text("tracked provenance test fixture\nmodified\n")

    assert _provenance._git_dirty() is True


def test_init_git_checkout_ignores_global_commit_signing(tmp_path, monkeypatch):
    # A global config that turns on commit signing, and signing that always
    # fails, must not stop the fixture's commit. gpg.format=openpgp makes
    # gpg.program apply even on machines whose global config signs with SSH.
    # Keep the overrides local to git commit. On Windows, restoring an empty
    # GIT_CONFIG_VALUE_0 via os.environ can remove it from child processes.
    commit_env = {
        **os.environ,
        "GIT_CONFIG_COUNT": "3",
        "GIT_CONFIG_KEY_0": "commit.gpgsign",
        "GIT_CONFIG_VALUE_0": "true",
        "GIT_CONFIG_KEY_1": "gpg.format",
        "GIT_CONFIG_VALUE_1": "openpgp",
        "GIT_CONFIG_KEY_2": "gpg.program",
        "GIT_CONFIG_VALUE_2": "false",
    }
    with monkeypatch.context() as patch:
        repo, _ = _init_git_checkout(tmp_path, patch, commit_env=commit_env)
        assert _provenance._git_commit() is not None

    # A fresh Git process must still be able to parse the caller's config.
    subprocess.run(["git", "rev-parse", "--verify", "HEAD"], cwd=repo, check=True)


def test_automatic_device_selection_uses_mps_when_available():
    class MPS:
        @staticmethod
        def is_available():
            return True

    class Backends:
        mps = MPS()

    class Torch:
        backends = Backends()

        @staticmethod
        def device(name):
            return name

    assert _device(Torch) == "mps"


def test_automatic_device_selection_falls_back_to_cpu():
    class MPS:
        @staticmethod
        def is_available():
            return False

    class Backends:
        mps = MPS()

    class Torch:
        backends = Backends()

        @staticmethod
        def device(name):
            return name

    assert _device(Torch) == "cpu"


def test_mock_backend_records_cpu_provenance():
    arch, config = _inputs()
    dataset = DatasetRef(root="/unused", class_names=["a", "b"], image_shape=(16, 16))

    result = MockTrainBackend().train(dataset, arch, config)

    assert result.provenance is not None
    assert result.provenance.backend == "mock"
    assert result.provenance.device == "cpu"
    assert result.provenance.seed is None


def test_centroid_backend_records_cpu_provenance(tmp_path):
    arch, config = _inputs()
    dataset = DatasetRef(root=str(tmp_path), class_names=["a", "b"], image_shape=(2, 2))
    for label, name in enumerate(dataset.class_names):
        np.save(tmp_path / f"{name}_0.npy", np.full((2, 2), label, dtype=np.float32))

    result = CentroidTrainBackend(output_root=str(tmp_path / "models")).train(
        dataset, arch, config
    )

    assert result.provenance is not None
    assert result.provenance.backend == "centroid"
    assert result.provenance.device == "cpu"
    assert result.provenance.seed is None
    assert result.provenance.rng_isolation is False


def test_provenance_records_rng_isolation_and_loads_legacy_payload():
    from dlens.schemas._downstream import ProvenanceRecord

    arch, config = _inputs()
    isolated = _provenance.make_provenance(
        backend="torch",
        device="cpu",
        seed=3,
        rng_isolation=True,
        architecture=arch,
        training_config=config,
    )
    assert isolated.rng_isolation is True

    legacy_payload = isolated.model_dump(mode="json")
    del legacy_payload["rng_isolation"]
    restored = ProvenanceRecord.model_validate(legacy_payload)
    assert restored.rng_isolation is False
    assert restored.seed == 3
    assert restored.backend == "torch"


def test_provenance_is_a_snapshot_of_caller_inputs():
    arch, config = _inputs_with_stages()
    record = _provenance.make_provenance(
        backend="torch",
        device="cpu",
        seed=0,
        architecture=arch,
        training_config=config,
    )
    _assert_original_inputs_recorded(record)
    snapshot = record.model_dump(mode="json")

    _edit_inputs(arch, config)

    _assert_original_inputs_recorded(record)
    assert record.model_dump(mode="json") == snapshot


def test_mock_result_provenance_survives_caller_mutation():
    arch, config = _inputs_with_stages()
    dataset = DatasetRef(root="/unused", class_names=["a", "b"], image_shape=(16, 16))

    result = MockTrainBackend().train(dataset, arch, config)
    snapshot = result.model_dump(mode="json")
    _edit_inputs(arch, config)

    _assert_original_inputs_recorded(result.provenance)
    assert result.model_dump(mode="json") == snapshot


def test_centroid_result_provenance_survives_caller_mutation(tmp_path):
    arch, config = _inputs_with_stages()
    dataset = DatasetRef(root=str(tmp_path), class_names=["a", "b"], image_shape=(16, 16))
    for label, name in enumerate(dataset.class_names):
        np.save(tmp_path / f"{name}_0.npy", np.full((16, 16), label, dtype=np.float32))

    result = CentroidTrainBackend(output_root=str(tmp_path / "models")).train(
        dataset, arch, config
    )
    snapshot = result.model_dump(mode="json")
    _edit_inputs(arch, config)

    _assert_original_inputs_recorded(result.provenance)
    assert result.model_dump(mode="json") == snapshot


def test_provenance_records_augment_mode_and_loads_legacy_payload():
    from pydantic import ValidationError

    from dlens.schemas._downstream import ProvenanceRecord

    arch, config = _inputs()
    record = _provenance.make_provenance(
        backend="torch",
        device="cpu",
        seed=0,
        augment_mode="sample",
        architecture=arch,
        training_config=config,
    )
    assert record.augment_mode == "sample"

    legacy_payload = record.model_dump(mode="json")
    assert legacy_payload.pop("augment_mode") == "sample"
    assert ProvenanceRecord.model_validate(legacy_payload).augment_mode == "batch"

    with pytest.raises(ValidationError):
        ProvenanceRecord.model_validate({**legacy_payload, "augment_mode": "per_image"})


def test_augment_mode_is_not_in_the_train_agent_output_schema():
    from dlens.agents._train import TrainReport

    assert "augment_mode" not in json.dumps(TrainReport.model_json_schema())
