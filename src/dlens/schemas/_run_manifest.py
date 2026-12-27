"""Versioned schemas for reproducible experiment run manifests (#606)."""

from __future__ import annotations

from typing import Optional

from pydantic import BaseModel, ConfigDict, Field

from dlens.schemas._downstream import DatasetRef


class RunManifestModel(BaseModel):
    """Base configuration for run manifest models."""

    model_config = ConfigDict(extra="forbid", protected_namespaces=())


class HardwareInfo(RunManifestModel):
    """Best-effort hardware information; unavailable values remain null."""

    platform: Optional[str] = None
    machine: Optional[str] = None
    processor: Optional[str] = None
    cpu_count: Optional[int] = Field(default=None, ge=1)
    accelerator_name: Optional[str] = None
    device: Optional[str] = None


class DatasetIdentity(RunManifestModel):
    """Dataset reference and optional content digest."""

    dataset: DatasetRef
    seed: Optional[int] = None
    seed_rule: Optional[str] = None
    sha256: Optional[str] = Field(
        default=None,
        pattern=r"^[0-9a-f]{64}$",
        description=(
            "Digest of the dataset's loader-visible files, computed with the rule "
            "in sha256_rule; null when no digest was computed."
        ),
    )
    sha256_rule: Optional[str] = Field(
        default=None,
        min_length=1,
        exclude_if=lambda value: value is None,
        description="Rule used to compute sha256, such as DATASET_SHA256_RULE.",
    )


class TrainingRunProvenance(RunManifestModel):
    """Compact reference to one completed training iteration."""

    iteration: int = Field(ge=0)


class ArtifactReference(RunManifestModel):
    """Reference to a produced artifact, such as a model checkpoint."""

    iteration: int = Field(ge=0)
    kind: str = Field(min_length=1)
    path: str = Field(
        min_length=1,
        description="Path relative to the manifest directory when possible; absolute when paths are on different drives.",
    )
    weights_sha256: Optional[str] = Field(
        default=None,
        pattern=r"^[0-9a-f]{64}$",
        description="SHA-256 digest of the model checkpoint.",
    )


class StageRecordReference(RunManifestModel):
    """Reference to an actual stage record file."""

    stage: str = Field(min_length=1)
    path: str = Field(
        min_length=1,
        description="Path relative to the manifest directory when possible; absolute when paths are on different drives.",
    )
    sha256: str = Field(pattern=r"^[0-9a-f]{64}$")


class RunManifest(RunManifestModel):
    """Reproducibility manifest for one completed experiment-loop run."""

    schema_version: int = Field(default=1, ge=1)
    created_at: str = Field(min_length=1)

    git_commit: Optional[str] = None
    git_dirty: Optional[bool] = None

    software_versions: dict[str, Optional[str]] = Field(default_factory=dict)
    hardware: HardwareInfo = Field(default_factory=HardwareInfo)

    planner_model: Optional[str] = None
    planner_seed: Optional[int] = Field(
        default=None,
        ge=0,
        description="Seed used by the random or tree planner strategy.",
    )
    image_id: Optional[str] = Field(
        default=None,
        description="Sandbox image identifier when a code-generation sandbox was used.",
    )

    datasets: dict[str, DatasetIdentity] = Field(default_factory=dict)
    training_runs: list[TrainingRunProvenance] = Field(default_factory=list)

    artifacts: list[ArtifactReference] = Field(default_factory=list)
    stage_records: list[StageRecordReference] = Field(default_factory=list)
