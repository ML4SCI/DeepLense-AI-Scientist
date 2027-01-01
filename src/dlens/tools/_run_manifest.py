"""Build and write reproducible experiment run manifests (#606)."""

from __future__ import annotations

import json
import os
import platform
from datetime import datetime, timezone
from pathlib import Path
from typing import Mapping

from dlens.schemas._dataset_plan import DatasetManifest
from dlens.schemas._downstream import DatasetRef
from dlens.schemas._experiment import ExperimentState
from dlens.schemas._run_manifest import (
    ArtifactReference,
    DatasetIdentity,
    HardwareInfo,
    RunManifest,
    StageRecordReference,
    TrainingRunProvenance,
)
from dlens.tools._dataset_integrity import DATASET_SHA256_RULE
from dlens.tools._dataset_plan import _collect_software_versions, _write_text_atomic
from dlens.tools._provenance import _git_commit, _git_dirty
from dlens.tools._hashing import sha256_file

def _safe_sha256_file(path: Path) -> str | None:
    """Return a file's SHA-256 digest, or None if it cannot be read."""
    try:
        return sha256_file(path)
    except OSError:
        return None


def _relative_path(path: str | Path, manifest_path: Path) -> str:
    """Return a relative path, or an absolute path when drives differ."""
    resolved_path = Path(path).resolve()
    manifest_dir = manifest_path.parent.resolve()

    try:
        return os.path.relpath(resolved_path, start=manifest_dir)
    except ValueError:
        # Windows cannot calculate a relative path across different drives.
        return str(resolved_path)


def _collect_hardware_info(device: str | None = None) -> HardwareInfo:
    """Capture best-effort hardware information without requiring a GPU."""
    processor = platform.processor().strip() or None

    return HardwareInfo(
        platform=platform.platform() or None,
        machine=platform.machine() or None,
        processor=processor,
        cpu_count=os.cpu_count(),
        device=device,
    )


def build_run_manifest(
    *,
    manifest_path: str | Path,
    state: ExperimentState,
    datasets: Mapping[str, DatasetRef] | None = None,
    dataset_manifests: Mapping[str, DatasetManifest] | None = None,
    dataset_digests: Mapping[str, str] | None = None,
    planner_model: str | None = None,
    planner_seed: int | None = None,
    image_id: str | None = None,
    stage_records: Mapping[str, str | Path] | None = None,
) -> RunManifest:
    """Build a run manifest from explicitly supplied experiment records.

    ``dataset_digests`` maps a name in ``datasets`` to the dataset's
    ``canonical_dataset_sha256``, computed by the caller. Each digest is
    recorded with ``DATASET_SHA256_RULE``; a dataset without one keeps
    ``sha256=None``.
    """
    target = Path(manifest_path)
    digests = dict(dataset_digests or {})
    unknown = sorted(set(digests) - set(datasets or {}))
    if unknown:
        raise ValueError(f"dataset_digests has no matching dataset for {unknown}.")

    training_runs = []
    artifacts = []

    device = None

    for run in state.runs:
        train_result = run.train_result
        # A reused run trained nothing: its checkpoint is listed under the earlier run.
        if train_result is None or run.reused_from_iteration is not None:
            continue

        provenance = train_result.provenance

        training_runs.append(
            TrainingRunProvenance(iteration=run.iteration)
        )

        if device is None and provenance is not None:
            device = provenance.device

        weights_path = train_result.weights_path
        if weights_path:
            weights_file = Path(weights_path)

            artifacts.append(
                ArtifactReference(
                    iteration=run.iteration,
                    kind="checkpoint",
                    path=_relative_path(weights_file, target),
                    weights_sha256=(
                        train_result.weights_sha256
                        or _safe_sha256_file(weights_file)
                    ),
                )
            )

    dataset_identities = {}

    for name, dataset in (datasets or {}).items():
        dataset_manifest = (dataset_manifests or {}).get(name)
        digest = digests.get(name)

        dataset_identities[name] = DatasetIdentity(
            dataset=dataset,
            seed=dataset_manifest.seed if dataset_manifest else None,
            seed_rule=dataset_manifest.seed_rule if dataset_manifest else None,
            sha256=digest,
            sha256_rule=DATASET_SHA256_RULE if digest is not None else None,
        )

    record_references = []

    for stage, record_path in (stage_records or {}).items():
        record_file = Path(record_path)
        digest = _safe_sha256_file(record_file)

        if digest is None:
            continue

        record_references.append(
            StageRecordReference(
                stage=stage,
                path=_relative_path(record_file, target),
                sha256=digest,
            )
        )

    return RunManifest(
        created_at=datetime.now(timezone.utc).isoformat(),
        git_commit=_git_commit(),
        git_dirty=_git_dirty(),
        software_versions=_collect_software_versions(),
        hardware=_collect_hardware_info(device),
        planner_model=planner_model,
        planner_seed=planner_seed,
        image_id=image_id,
        datasets=dataset_identities,
        training_runs=training_runs,
        artifacts=artifacts,
        stage_records=record_references,
    )


def write_run_manifest(
    manifest: RunManifest,
    path: str | Path,
) -> Path:
    """Write a run manifest as UTF-8 JSON and return its path."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)

    text = (
        json.dumps(
            manifest.model_dump(mode="json"),
            indent=2,
            ensure_ascii=False,
        )
        + "\n"
    )
    _write_text_atomic(target, text)

    return target
