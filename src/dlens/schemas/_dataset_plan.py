# schemas/_dataset_plan.py
"""Domain schemas for multi-class dataset generation plans (``#423``).

Pure domain models (Pydantic + standard library only — no ``agents`` or ``tools``
imports) specifying a multi-class simulation plan, chunk execution ledger, and
on-disk ``manifest.json`` provenance.
"""

from __future__ import annotations

import re
from enum import Enum
from pathlib import Path
from typing import Optional

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    PrivateAttr,
    ValidationInfo,
    field_validator,
    model_validator,
)

from dlens.schemas._downstream import DatasetRef
from dlens.schemas._simulation import (
    AXION_MASS_RANGE_DESCRIPTION,
    AxionMassRange,
    CosmologyParams,
    SimConfig,
    SimModelConfig,
    SubstructureType,
)

# Default on-disk class names matching the published Model I dataset layout
# (scripts/gen_model1_dataset.py and scripts/prepare_deeplense_dataset.py).
DEFAULT_CLASS_NAME_MAP: dict[SubstructureType, str] = {
    SubstructureType.NO_SUBSTRUCTURE: "no_sub",
    SubstructureType.CDM: "cdm",
    SubstructureType.VORTEX: "axion",
}

_DISK_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]*$")

_SHA256_RE = re.compile(r"^[0-9a-fA-F]{64}$")


def _normalize_sha256(value: str, *, context: str) -> str:
    if not isinstance(value, str) or not _SHA256_RE.fullmatch(value):
        raise ValueError(
            f"{context} must be exactly 64 hexadecimal characters."
        )
    return value.lower()


def _validate_disk_name(name: str, *, context: str) -> str:
    if not isinstance(name, str) or not _DISK_NAME_RE.fullmatch(name):
        raise ValueError(
            f"{context} must be a non-empty filesystem-safe identifier "
            f"(letters, digits, '_' or '-', starting with a letter/digit); got {name!r}."
        )
    return name


class DatasetClassSpec(BaseModel):
    """Target count and optional physics overrides for one class in a plan."""

    model_config = ConfigDict(protected_namespaces=(), extra="forbid")

    substructure_type: SubstructureType = Field(
        description="Dark matter substructure class to simulate.",
    )
    num_images: int = Field(
        gt=0,
        description="Total number of images to generate for this class (>= 1).",
    )
    class_name: Optional[str] = Field(
        default=None,
        description=(
            "Optional on-disk class name prefix (e.g. 'axion' or 'vortex'). "
            "Defaults to the plan's class_name_map."
        ),
    )
    halo_mass: Optional[float] = Field(
        default=None,
        gt=0,
        allow_inf_nan=False,
        description="Optional override for main halo mass in solar masses.",
    )
    z_halo: Optional[float] = Field(
        default=None,
        gt=0,
        lt=5,
        description="Optional override for lens halo redshift.",
    )
    z_source: Optional[float] = Field(
        default=None,
        gt=0,
        lt=10,
        description="Optional override for source galaxy redshift.",
    )
    axion_mass: Optional[float] = Field(
        default=None,
        gt=0,
        allow_inf_nan=False,
        description="Optional override for axion mass in eV (required for vortex).",
    )
    axion_mass_range: Optional[AxionMassRange] = Field(
        default=None,
        exclude_if=lambda value: value is None,
        description=(
            "Optional override: " + AXION_MASS_RANGE_DESCRIPTION
            + " Replaces the plan's axion_mass or axion_mass_range for this class."
        ),
    )
    vortex_mass: Optional[float] = Field(
        default=None,
        gt=0,
        allow_inf_nan=False,
        description="Optional override for vortex mass in solar masses.",
    )
    cosmology: Optional[CosmologyParams] = Field(
        default=None,
        description="Optional override for cosmological parameters.",
    )

    @field_validator(
        "num_images", "halo_mass", "z_halo", "z_source", "axion_mass", "vortex_mass",
        mode="before",
    )
    @classmethod
    def _reject_bool_numeric_fields(cls, value: object, info: ValidationInfo) -> object:
        if isinstance(value, bool):
            raise ValueError(f"{info.field_name} must not be a boolean.")
        return value

    @model_validator(mode="after")
    def _check_class_name(self) -> "DatasetClassSpec":
        if self.class_name is not None:
            _validate_disk_name(self.class_name, context="class_name")
        if self.axion_mass is not None and self.axion_mass_range is not None:
            raise ValueError(
                "A class sets either axion_mass or axion_mass_range, not both."
            )
        return self


class DatasetPlan(BaseModel):
    """Multi-class simulation plan targeting a single ``DatasetRef`` directory."""

    model_config = ConfigDict(protected_namespaces=(), extra="forbid")

    classes: list[DatasetClassSpec] = Field(
        min_length=1,
        description="Classes and image counts to generate.",
    )
    model_config_name: SimModelConfig = Field(
        default=SimModelConfig.MODEL_I,
        description="DeepLenseSim configuration shared across the dataset.",
    )
    halo_mass: float = Field(
        default=1e12,
        gt=0,
        allow_inf_nan=False,
        description="Default main halo mass in solar masses.",
    )
    z_halo: float = Field(
        default=0.5,
        gt=0,
        lt=5,
        description="Default lens halo redshift.",
    )
    z_source: float = Field(
        default=1.0,
        gt=0,
        lt=10,
        description="Default source galaxy redshift.",
    )
    axion_mass: Optional[float] = Field(
        default=None,
        gt=0,
        allow_inf_nan=False,
        description="Default axion mass in eV (used by vortex if class spec omits it).",
    )
    axion_mass_range: Optional[AxionMassRange] = Field(
        default=None,
        exclude_if=lambda value: value is None,
        description="Default: " + AXION_MASS_RANGE_DESCRIPTION,
    )
    vortex_mass: float = Field(
        default=3e10,
        gt=0,
        allow_inf_nan=False,
        description="Default vortex mass in solar masses.",
    )
    cosmology: CosmologyParams = Field(
        default_factory=CosmologyParams,
        description="Default cosmological parameters.",
    )
    class_name_map: dict[SubstructureType, str] = Field(
        default_factory=lambda: dict(DEFAULT_CLASS_NAME_MAP),
        description=(
            "Mapping from SubstructureType to on-disk class prefix. Defaults to "
            "the published Model I layout (no_sub, cdm, axion)."
        ),
    )
    max_chunk_size: int = Field(
        default=100,
        ge=1,
        le=100,
        description="Maximum images per SimConfig chunk (capped at 100).",
    )
    seed: Optional[int] = Field(
        default=None,
        ge=0,
        description=(
            "Optional base seed for reproducible dataset generation (#422). "
            "When set, each chunk receives a deterministic derived seed. Plans "
            "with the same seed use the same random numbers, so give each split "
            "(training, validation, test) its own seed."
        ),
    )

    @field_validator("seed", mode="before")
    @classmethod
    def _reject_bool_seed(cls, value: object) -> object:
        if isinstance(value, bool):
            raise ValueError("seed must be a non-negative integer, not bool.")
        return value

    @field_validator(
        "halo_mass", "z_halo", "z_source", "axion_mass", "vortex_mass", "max_chunk_size",
        mode="before",
    )
    @classmethod
    def _reject_bool_numeric_fields(cls, value: object, info: ValidationInfo) -> object:
        if isinstance(value, bool):
            raise ValueError(f"{info.field_name} must not be a boolean.")
        return value

    def disk_name_for(self, spec: DatasetClassSpec) -> str:
        """Return the validated on-disk class prefix for ``spec``."""
        if spec.class_name is not None:
            return spec.class_name
        return self.class_name_map.get(spec.substructure_type, spec.substructure_type.value)

    def resolved_class_names(self) -> list[str]:
        """Return the ordered list of on-disk class names for this plan."""
        return [self.disk_name_for(spec) for spec in self.classes]

    def resolved_class_mapping(self) -> dict[str, str]:
        """Return ``{disk_class_name: substructure_value}`` for classes in this plan."""
        return {
            self.disk_name_for(spec): spec.substructure_type.value
            for spec in self.classes
        }

    def resolve_axion_mass(
        self, spec: DatasetClassSpec
    ) -> tuple[Optional[float], Optional[tuple[float, float]]]:
        """Return the ``(axion_mass, axion_mass_range)`` that ``spec`` uses.

        A class that sets either field uses its own setting, whichever kind it
        is; otherwise the plan's applies.
        """
        if spec.axion_mass is not None or spec.axion_mass_range is not None:
            return spec.axion_mass, spec.axion_mass_range
        return self.axion_mass, self.axion_mass_range

    def to_sim_config(self, spec: DatasetClassSpec, *, num_images: int) -> SimConfig:
        """Build and validate a ``SimConfig`` chunk for ``spec``."""
        axion_mass, axion_mass_range = self.resolve_axion_mass(spec)
        return SimConfig(
            substructure_type=spec.substructure_type,
            model_config_name=self.model_config_name,
            num_images=num_images,
            halo_mass=self.halo_mass if spec.halo_mass is None else spec.halo_mass,
            z_halo=self.z_halo if spec.z_halo is None else spec.z_halo,
            z_source=self.z_source if spec.z_source is None else spec.z_source,
            axion_mass=axion_mass,
            axion_mass_range=axion_mass_range,
            vortex_mass=self.vortex_mass if spec.vortex_mass is None else spec.vortex_mass,
            cosmology=self.cosmology if spec.cosmology is None else spec.cosmology,
        )

    @model_validator(mode="after")
    def _validate_plan(self) -> "DatasetPlan":
        if self.axion_mass is not None and self.axion_mass_range is not None:
            raise ValueError(
                "A plan sets either axion_mass or axion_mass_range, not both."
            )
        for sub, name in self.class_name_map.items():
            _validate_disk_name(name, context=f"class_name_map[{sub.value!r}]")

        seen: dict[str, str] = {}
        for spec in self.classes:
            disk_name = self.disk_name_for(spec)
            _validate_disk_name(disk_name, context="resolved class name")
            folded = disk_name.casefold()
            if folded in seen:
                raise ValueError(
                    f"Resolved on-disk class names must be unique (case-insensitive); "
                    f"{disk_name!r} collides with {seen[folded]!r}."
                )
            seen[folded] = disk_name
            # Enforce all SimConfig physics constraints (redshifts, axion_mass, etc.).
            self.to_sim_config(spec, num_images=1)

        return self


class ChunkStatus(str, Enum):
    """Execution status of a single chunk inside a dataset plan."""

    PENDING = "pending"
    COMPLETED = "completed"
    FAILED = "failed"


class ChunkRecord(BaseModel):
    """Metadata for one <=100-image chunk executed for a dataset plan."""

    chunk_index: int
    substructure_type: SubstructureType
    class_name: str
    start_index: int
    requested_count: int
    generated_count: int = 0
    seed: Optional[int] = None
    status: ChunkStatus = ChunkStatus.PENDING
    filenames: list[str] = Field(default_factory=list)
    file_sha256s: Optional[dict[str, str]] = Field(
        default=None, exclude_if=lambda value: value is None
    )
    # Axion mass in eV of each image, by filename (axion_mass_range vortex chunks only).
    axion_masses: Optional[dict[str, float]] = Field(
        default=None, exclude_if=lambda value: value is None
    )
    @field_validator("file_sha256s")
    @classmethod
    def normalize_file_sha256s(
        cls, value: Optional[dict[str, str]]
    ) -> Optional[dict[str, str]]:
        if value is None:
            return None
        return {
            filename: _normalize_sha256(
                digest, context=f"SHA-256 for {filename!r}"
            )
            for filename, digest in value.items()
        }
    pixel_value_range: Optional[tuple[float, float]] = None
    timestamp: Optional[str] = None
    error: Optional[str] = None
    software_versions: Optional[dict[str, Optional[str]]] = Field(
        default=None, exclude_if=lambda value: value is None
    )


class DatasetPlanStatus(str, Enum):
    """Overall execution status of a dataset plan manifest."""

    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"


class DatasetManifest(BaseModel):
    """On-disk ``manifest.json`` written alongside a dataset plan's images."""

    schema_version: int = 1
    plan_id: str
    status: DatasetPlanStatus
    created_at: str
    updated_at: str
    output_dir: str
    plan: DatasetPlan
    class_names: list[str]
    class_mapping: dict[str, str]
    image_shape: Optional[tuple[int, int]] = None
    total_requested: int
    total_generated: int = 0
    per_class_requested: dict[str, int]
    per_class_generated: dict[str, int]
    backend: str
    seed: Optional[int] = None
    seed_rule: Optional[str] = None
    axion_mass_seed_rule: Optional[str] = Field(
        default=None, exclude_if=lambda value: value is None
    )
    hash_files: bool = Field(default=False, exclude_if=lambda v: v is False)
    software_versions: dict[str, Optional[str]] = Field(default_factory=dict)
    chunks: list[ChunkRecord] = Field(default_factory=list)
    dataset_sha256: Optional[str] = Field(
        default=None, exclude_if=lambda value: value is None
    )

    @field_validator("dataset_sha256")
    @classmethod
    def normalize_dataset_sha256(cls, value: Optional[str]) -> Optional[str]:
        if value is None:
            return None
        return _normalize_sha256(value, context="dataset_sha256")

    dataset_sha256_rule: Optional[str] = Field(
        default=None, exclude_if=lambda value: value is None
    )

    _manifest_dir: Path | None = PrivateAttr(default=None)

    def to_dataset_ref(
        self, *, verify: bool = False, manifest_dir: str | Path | None = None
    ) -> DatasetRef:
        """Build a DatasetRef, verifying explicitly, for hash_files=True, or when hashes exist.

        Hashless manifests retain their original ``output_dir`` path behavior
        unless ``verify=True`` is requested.
        """
        if self.status != DatasetPlanStatus.COMPLETED:
            raise ValueError(
                f"Dataset plan {self.plan_id!r} is not completed; "
                f"current status: {self.status.value}."
            )

        if self.image_shape is None or self.total_generated <= 0:
            raise ValueError(
                f"Dataset plan {self.plan_id!r} has no generated images yet."
            )
        has_recorded_hashes = self.dataset_sha256 is not None or any(
            chunk.file_sha256s for chunk in self.chunks
        )
        should_verify = verify or self.hash_files or has_recorded_hashes
        dataset_directory = self.output_dir
        if should_verify:
            dataset_directory = (
                manifest_dir
                if manifest_dir is not None
                else self._manifest_dir
                if self._manifest_dir is not None
                else self.output_dir
            )
            resolved_manifest_dir = Path(dataset_directory).resolve()

            from dlens.tools._dataset_integrity import verify_dataset_manifest

            verify_dataset_manifest(self, resolved_manifest_dir)
            dataset_directory = str(resolved_manifest_dir)

        return DatasetRef(
            root=str(dataset_directory),
            class_names=list(self.class_names),
            image_shape=self.image_shape,
            num_samples=self.total_generated,
        )
