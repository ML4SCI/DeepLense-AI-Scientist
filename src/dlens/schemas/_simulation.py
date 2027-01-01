# schemas/_simulation.py
"""Domain schemas for the gravitational-lensing simulation stage.

These map onto the ``sim_config`` / ``sim_output`` slots of the ``ExperimentRun``
described in docs/WORKFLOW_DESIGN.md: ``SimConfig`` is the validated specification
the Simulation Agent populates; ``SimOutput`` is the generation metadata returned
to downstream agents.

Pure domain models — they depend only on Pydantic (no ``agents`` import), so the
schemas package stays free of import cycles.
"""

from __future__ import annotations

from enum import Enum
from typing import Annotated, Optional

from pydantic import (
    AfterValidator,
    BaseModel,
    BeforeValidator,
    ConfigDict,
    Field,
    ValidationInfo,
    WithJsonSchema,
    field_validator,
    model_validator,
)


class SubstructureType(str, Enum):
    """Types of dark matter substructure available in DeepLenseSim."""

    NO_SUBSTRUCTURE = "no_sub"
    CDM = "cdm"
    VORTEX = "vortex"


class SimModelConfig(str, Enum):
    """DeepLenseSim model configurations (named ``SimModelConfig`` to avoid
    confusion with the downstream neural-network *model design* stage).

    Model_I:   150x150 px, 0.05 arcsec/px, Gaussian PSF (``simple_sim``)
    Model_II:  64x64 px, Euclid-realistic instrument (``simple_sim_2``)
    Model_III: 64x64 px, HST-realistic instrument (``simple_sim_2``)

    Model_IV is deliberately NOT supported: upstream generates it with raw
    lenstronomy ``SimAPI`` + real galaxy images (Galaxy10 DECals, external
    ~2.7 GB dataset) rather than the ``DeepLens`` wrapper this stage uses.
    """

    MODEL_I = "Model_I"
    MODEL_II = "Model_II"
    MODEL_III = "Model_III"


def _reject_bool_bounds(value: object) -> object:
    if isinstance(value, (list, tuple)) and any(isinstance(v, bool) for v in value):
        raise ValueError("axion_mass_range bounds must be numbers, not booleans.")
    return value


def _check_range_order(value: tuple[float, float]) -> tuple[float, float]:
    lo, hi = value
    if not lo < hi:
        raise ValueError(
            f"axion_mass_range needs lo < hi; got ({lo:g}, {hi:g}). "
            "Use axion_mass for a single mass."
        )
    return value


_PositiveFiniteFloat = Annotated[float, Field(gt=0, allow_inf_nan=False)]

# ``(lo, hi)`` in eV. The JSON schema is a plain two-number array rather than
# ``prefixItems``, which some local-model tool-call decoders don't support.
AxionMassRange = Annotated[
    tuple[_PositiveFiniteFloat, _PositiveFiniteFloat],
    BeforeValidator(_reject_bool_bounds),
    AfterValidator(_check_range_order),
    WithJsonSchema(
        {
            "type": "array",
            "items": {"type": "number", "exclusiveMinimum": 0},
            "minItems": 2,
            "maxItems": 2,
        }
    ),
]

AXION_MASS_RANGE_DESCRIPTION = (
    "Optional (lo, hi) range in eV: each vortex image gets its own axion mass, "
    "drawn log-uniformly from it, as DeepLenseSim's Model I/II/III recipe does "
    "with (1e-24, 1e-22). Only for requests that ask for a range of axion "
    "masses; leave axion_mass empty then."
)


class CosmologyParams(BaseModel):
    """Cosmological parameters for the simulation."""

    # Reject unknown keys so a typo like ``h0`` fails instead of being dropped.
    model_config = ConfigDict(extra="forbid")

    H0: float = Field(
        default=70.0, gt=0, allow_inf_nan=False, description="Hubble constant in km/s/Mpc"
    )
    Om0: float = Field(
        default=0.3, gt=0, allow_inf_nan=False, description="Matter density parameter"
    )
    Ob0: float = Field(
        default=0.05, gt=0, allow_inf_nan=False, description="Baryon density parameter"
    )

    @field_validator("H0", "Om0", "Ob0", mode="before")
    @classmethod
    def _reject_bool_values(cls, value: object, info: ValidationInfo) -> object:
        if isinstance(value, bool):
            raise ValueError(f"{info.field_name} must be a number, not bool.")
        return value

    @model_validator(mode="after")
    def _check_baryon_density(self) -> "CosmologyParams":
        # Baryons are part of the total matter budget, so a standalone
        # CosmologyParams must obey the same ordering as one nested in SimConfig.
        if self.Ob0 > self.Om0:
            raise ValueError(
                f"Baryon density ({self.Ob0}) cannot exceed "
                f"matter density ({self.Om0})"
            )
        return self


class SimConfig(BaseModel):
    """Complete specification for a DeepLenseSim run (the ``sim_config``).

    All fields have sensible defaults so partial specifications work; the
    validator enforces the physics constraints (source behind the lens; axion
    mass present for vortices).
    """

    # ``model_config_name`` starts with ``model_`` — opt out of Pydantic's
    # protected namespace so the field name is kept. ``extra="forbid"`` makes a
    # misspelled field (e.g. ``num_image``) an error instead of a silent default.
    model_config = ConfigDict(protected_namespaces=(), extra="forbid")

    substructure_type: SubstructureType = Field(
        description="Type of dark matter substructure to simulate",
    )
    model_config_name: SimModelConfig = Field(
        default=SimModelConfig.MODEL_I,
        description="Which DeepLenseSim configuration to use (Model_I, Model_II, or Model_III)",
    )
    num_images: int = Field(
        default=5, ge=1, le=100, description="Number of images to generate (1-100)"
    )
    halo_mass: float = Field(
        default=1e12,
        gt=0,
        allow_inf_nan=False,
        description="Main halo mass in solar masses",
    )
    z_halo: float = Field(
        default=0.5, gt=0, lt=5, description="Redshift of the dark matter halo (lens)"
    )
    z_source: float = Field(
        default=1.0, gt=0, lt=10, description="Redshift of the source galaxy"
    )
    axion_mass: Optional[float] = Field(
        default=None,
        gt=0,
        allow_inf_nan=False,
        description="Axion mass in eV (required for vortex substructure, typically 1e-24 to 1e-22)",
    )
    axion_mass_range: Optional[AxionMassRange] = Field(
        default=None,
        exclude_if=lambda value: value is None,
        description=AXION_MASS_RANGE_DESCRIPTION,
    )
    vortex_mass: float = Field(
        default=3e10,
        gt=0,
        allow_inf_nan=False,
        description="Vortex mass in solar masses (for vortex substructure)",
    )
    cosmology: CosmologyParams = Field(
        default_factory=CosmologyParams, description="Cosmological parameters"
    )

    @field_validator(
        "num_images",
        "halo_mass",
        "z_halo",
        "z_source",
        "axion_mass",
        "vortex_mass",
        mode="before",
    )
    @classmethod
    def _reject_bool_values(cls, value: object, info: ValidationInfo) -> object:
        if isinstance(value, bool):
            raise ValueError(f"{info.field_name} must be a number, not bool.")
        return value

    @model_validator(mode="after")
    def _check_physics(self) -> "SimConfig":
        # Cross-field constraints at model level so they fire even when a
        # constrained field is left at its default.
        if self.z_source <= self.z_halo:
            raise ValueError(
                f"Source redshift ({self.z_source}) must be greater than "
                f"halo redshift ({self.z_halo})"
            )
        if self.axion_mass is not None and self.axion_mass_range is not None:
            raise ValueError("Set either axion_mass or axion_mass_range, not both.")
        if (
            self.substructure_type == SubstructureType.VORTEX
            and self.axion_mass is None
            and self.axion_mass_range is None
        ):
            raise ValueError(
                "axion_mass is required when substructure_type is vortex "
                "(or axion_mass_range, for one mass per image)"
            )
        return self


class SimOutput(BaseModel):
    """Generation metadata returned with each simulation batch (the ``sim_output``).

    Serialized to ``metadata.json`` alongside the generated arrays.
    """

    run_id: str = Field(description="Unique identifier for this simulation run")
    config: SimConfig = Field(description="The configuration used")
    num_generated: int = Field(description="Number of images successfully generated")
    image_shape: tuple[int, int] = Field(description="Shape of each generated image")
    pixel_value_range: tuple[float, float] = Field(
        description="(min, max) pixel values across all images"
    )
    timestamp: str = Field(description="When the simulation was executed (ISO 8601)")
    output_dir: str = Field(description="Directory where images are saved")
    filenames: list[str] = Field(description="List of saved .npy filenames")
    file_sha256s: Optional[dict[str, str]] = Field(
        default=None,
        exclude_if=lambda value: value is None,
        description="Optional SHA-256 digests of the serialized .npy files.",
    )
    axion_masses: Optional[dict[str, float]] = Field(
        default=None,
        exclude_if=lambda value: value is None,
        description="Axion mass in eV of each vortex image, by filename (axion_mass_range runs only).",
    )
    backend: str = Field(
        default="unknown",
        description="Which simulation backend produced the images (deeplense | mock)",
    )

    @property
    def image_paths(self) -> list[str]:
        """Full (relative) paths to the saved .npy images."""
        return [f"{self.output_dir}/{name}" for name in self.filenames]
