# schemas/_downstream.py
"""Domain schemas for the downstream stages: train -> infer -> analysis.

These are the typed contracts that link the three agents (each stage's output is
the next stage's input) and that populate the train/infer/analysis slots of an
``ExperimentRun`` (see ``schemas/_experiment.py``).
"""

from __future__ import annotations

from pathlib import Path
from typing import Literal, Optional

from pydantic import BaseModel, Field, field_validator
from pydantic.json_schema import SkipJsonSchema

from dlens.schemas._model_design import ArchitectureSpec, TrainingConfig


class DatasetRef(BaseModel):
    """A reference to an on-disk classification dataset.

    Files are ``<class>_*.npy`` arrays under ``root`` (one label per class name),
    matching the layout produced by the Simulation Agent. Both classification
    loaders reject images whose dimensions differ from ``image_shape``.
    """

    root: str = Field(description="Directory containing <class>_*.npy image arrays.")
    class_names: list[str] = Field(min_length=1, description="Class names, in label order.")
    image_shape: tuple[int, int] = Field(description="(H, W) of each image.")
    num_samples: Optional[int] = Field(default=None, description="Total samples, if known.")

    @field_validator("image_shape")
    @classmethod
    def validate_image_shape(cls, image_shape: tuple[int, int]) -> tuple[int, int]:
        if any(side < 1 for side in image_shape):
            raise ValueError(f"image_shape sides must be >= 1; got {image_shape}")
        return image_shape

    @field_validator("class_names")
    @classmethod
    def validate_unique_class_names(cls, class_names: list[str]) -> list[str]:
        
        blank_names = [name for name in class_names if name.strip() == ""]
        if blank_names:
            raise ValueError(
                f"class_names must not contain blank names; "
                f"blank: {blank_names}"
         )
        
        invalid_names = [name for name in class_names if Path(name).name != name]
        if invalid_names:
            raise ValueError(
                f"class_names must contain single path component names; "
                f"invalid: {invalid_names}"
            )

        duplicates = sorted(
            {name for name in class_names if class_names.count(name) > 1}
        )
        if duplicates:
            raise ValueError(
                f"class_names must contain unique names; duplicates: {duplicates}"
            )
        return class_names

    @property
    def num_classes(self) -> int:
        return len(self.class_names)


class ProvenanceRecord(BaseModel):
    """Reproducibility metadata captured for a training run."""

    git_commit: Optional[str] = Field(
        default=None, description="Git commit hash, when the run was inside a Git checkout."
    )
    git_dirty: Optional[bool] = Field(
        default=None,
        description=(
            "Whether tracked files in the Git checkout have uncommitted changes "
            "(untracked files are excluded), when status was available."
        ),
    )
    python_version: str = Field(description="Python runtime version.")
    pytorch_version: Optional[str] = Field(
        default=None, description="PyTorch version, when PyTorch was available."
    )
    device: str = Field(description="Effective device used for training.")
    seed: Optional[int] = Field(default=None, description="Random seed used by training.")
    rng_isolation: bool = Field(
        default=False,
        description="Whether RNG streams were isolated across training components.",
    )
    # Hidden from the JSON schema so the train agent's output schema stays the same.
    # The default isn't written, so default payloads stay the same too.
    augment_mode: SkipJsonSchema[Literal["batch", "sample"]] = Field(
        default="batch",
        exclude_if=lambda v: v == "batch",
        description=(
            "How augmentation draws its flips and rotations when augment is on: "
            "'batch' uses one transform for the whole batch, 'sample' one per image."
        ),
    )
    backend: str = Field(description="Training backend used.")
    architecture: ArchitectureSpec = Field(description="Architecture configuration.")
    training_config: TrainingConfig = Field(description="Training configuration.")


class TrainResult(BaseModel):
    """Output of the Train stage: a trained model and its training metrics."""

    run_id: str = Field(description="Unique id for this training run.")
    weights_path: str = Field(description="Path to the saved model weights.")
    backend: str = Field(description="Training backend used (centroid | mock).")
    num_classes: int = Field(description="Number of classes the model was trained on.")
    metrics: dict[str, float] = Field(
        default_factory=dict, description="Training metrics (e.g. train_accuracy)."
    )
    epochs_run: int = Field(default=1, description="Number of epochs/passes run.")
    provenance: Optional[ProvenanceRecord] = Field(
        default=None, description="Reproducibility metadata captured for this result."
    )
    # Hidden from the JSON schema so the train agent's output schema stays the same.
    weights_sha256: SkipJsonSchema[Optional[str]] = Field(
        default=None,
        description=(
            "Lowercase-hex SHA-256 of the file at weights_path, recorded when it was "
            "saved. None when no file was written or the result predates the field; "
            "then nothing is checked."
        ),
    )


class InferResult(BaseModel):
    """Output of the Inference stage: predictions on a dataset."""

    run_id: str = Field(description="Unique id for this inference run.")
    num_samples: int = Field(description="Number of samples scored.")
    num_classes: int = Field(description="Number of classes.")
    predictions: list[int] = Field(description="Predicted class index per sample.")
    probabilities: Optional[list[list[float]]] = Field(
        default=None, description="Per-class probabilities per sample, if available."
    )
    true_labels: Optional[list[int]] = Field(
        default=None, description="Ground-truth labels, if the data was labeled."
    )
    accuracy: Optional[float] = Field(
        default=None,
        ge=0.0,
        le=1.0,
        allow_inf_nan=False,
        description="Accuracy in [0, 1], if labels present.",
    )
    backend: str = Field(default="unknown", description="Inference backend used.")

    @field_validator("accuracy", mode="before")
    @classmethod
    def _reject_bool_accuracy(cls, value: object) -> object:
        if isinstance(value, bool):
            raise ValueError("accuracy must be a number in [0, 1], not bool.")
        return value


class AnalysisResult(BaseModel):
    """Output of the Analysis stage: evaluation summary for the planner to consume."""

    accuracy: float = Field(
        ge=0.0,
        le=1.0,
        allow_inf_nan=False,
        description="Overall accuracy in [0, 1].",
    )
    macro_auc: Optional[float] = Field(default=None, description="Macro one-vs-rest ROC AUC.")
    confusion_matrix: list[list[int]] = Field(description="Rows = true, cols = predicted.")
    per_class: dict[str, dict[str, float]] = Field(
        description="class_name -> {precision, recall, f1, support}."
    )
    summary: str = Field(description="Short human-readable summary of performance.")

    @field_validator("accuracy", mode="before")
    @classmethod
    def _reject_bool_accuracy(cls, value: object) -> object:
        if isinstance(value, bool):
            raise ValueError("accuracy must be a number in [0, 1], not bool.")
        return value
