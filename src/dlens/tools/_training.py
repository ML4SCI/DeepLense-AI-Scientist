# tools/_training.py
"""Training tool for the Train Agent: real (numpy) backend + deterministic mock.

The real backend is a dependency-free nearest-centroid classifier (standardized
features) — a genuine, fast, deterministic baseline that needs no deep-learning
stack. The proposed architecture/config are recorded on the result; swapping in a
heavier architecture-specific trainer is left as future work. The mock backend
returns fixed metrics for fully-offline agent tests.
"""

from __future__ import annotations

import os
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol, Sequence, runtime_checkable

import numpy as np
from pydantic_ai import Agent, RunContext

from dlens.schemas._downstream import DatasetRef, TrainResult
from dlens.schemas._model_design import ArchitectureSpec, TrainingConfig
from dlens.tools._hashing import sha256_file
from dlens.tools._npy import load_npy
from dlens.tools._provenance import make_provenance
from dlens.tools._dataset_discovery import iter_class_files


def _iter_class_files(root: str, class_names: Sequence[str]) -> list[tuple[str, list[str]]]:
    """Return files visible to both training backends for each class."""
    return iter_class_files(root, class_names)


def _load_image(fp: str) -> np.ndarray:
    item = load_npy(fp)
    if item.dtype == object:  # official axion files store [image, axion_mass]
        if item.ndim != 1 or item.shape[0] == 0:
            raise ValueError(f"{fp}: object array has no image (shape {item.shape})")
        item = np.asarray(item[0])
    return item


def build_dataset_ref(root: str, class_names: Sequence[str]) -> DatasetRef:
    """Discover ``<class>_*.npy`` files under ``root`` and build a :class:`DatasetRef`."""
    classes = list(class_names)
    if not classes:
        raise ValueError(f"class_names must not be empty for dataset root {root!r}.")
    per_class = _iter_class_files(root, classes)
    missing = [name for name, files in per_class if not files]
    if missing:
        raise ValueError(
            f"No .npy samples found under {root!r} for class(es) {missing} "
            f"(requested classes={classes})."
        )
    first_file = per_class[0][1][0]
    sample = load_npy(first_file)
    if 0 in sample.shape:
        raise ValueError(f"{first_file}: image has zero size (shape {sample.shape})")
    if sample.dtype == object:  # official axion files store [image, axion_mass]
        if sample.ndim != 1:
            raise ValueError(f"{first_file}: object array has no image (shape {sample.shape})")
        sample = np.asarray(sample[0])
        if 0 in sample.shape:
            raise ValueError(f"{first_file}: image has zero size (shape {sample.shape})")
    if sample.ndim != 2:
        raise ValueError(f"{first_file}: expected a 2-D image, got shape {sample.shape}")
    total = sum(len(files) for _, files in per_class)
    return DatasetRef(
        root=root,
        class_names=classes,
        image_shape=tuple(sample.shape),
        num_samples=total,
    )


def require_distinct_dirs(parser, flag_a: str, path_a: str, flag_b: str, path_b: str) -> None:
    """Exit with a parser error when two dataset flags point to the same directory."""
    if os.path.isdir(path_a) and os.path.isdir(path_b) and os.path.samefile(path_a, path_b):
        parser.error(
            f"{flag_a} ({path_a}) and {flag_b} ({path_b}) must point to different directories."
        )


def _check_class_coverage(ref: DatasetRef, counts: list[int]) -> None:
    """Fail before returning partial data when a declared class has no files.

    Training already refuses this after loading; loaders must too, so inference
    cannot silently score a subset of the declared classes. A declared
    ``num_samples`` must also match the files actually found.
    """
    missing = [name for name, count in zip(ref.class_names, counts) if count == 0]
    if len(missing) == len(counts):
        return  # every class is empty: the loader raises its own message
    if missing:
        raise RuntimeError(f"No samples found under {ref.root!r} for class(es) {missing}.")
    loaded = sum(counts)
    if ref.num_samples is not None and ref.num_samples != loaded:
        raise ValueError(
            f"DatasetRef declares num_samples={ref.num_samples} but loaded {loaded} file(s) "
            f"under {ref.root!r}."
        )


def load_dataset(ref: DatasetRef) -> tuple[np.ndarray, np.ndarray]:
    """Load ``<class>_*.npy`` arrays under ``ref.root`` into (X[N, D], y[N])."""
    discovered = _iter_class_files(ref.root, ref.class_names)
    _check_class_coverage(ref, [len(files) for _, files in discovered])
    xs: list[np.ndarray] = []
    ys: list[int] = []
    for label, (_, files) in enumerate(discovered):
        for fp in files:
            item = _load_image(fp)
            if item.dtype.kind not in ("i", "u", "f"):
                raise ValueError(f"{fp}: expected a real numeric image, got {item.dtype}")
            if item.shape != ref.image_shape:
                raise ValueError(f"{fp}: expected shape {ref.image_shape}, got {item.shape}")
            image = item.astype(np.float64)
            if not np.isfinite(image).all():
                raise ValueError(f"{fp}: image contains non-finite pixels")
            xs.append(image.ravel())
            ys.append(label)
    if not xs:
        raise RuntimeError(f"No .npy samples found under {ref.root!r} for {ref.class_names}.")
    return np.asarray(xs), np.asarray(ys)


# Reuse the centered buffer so normalization allocates only one output matrix.
def _normalize_centroid_images(x: np.ndarray, mu: np.ndarray, sd: np.ndarray) -> np.ndarray:
    xn = x - mu
    xn /= sd
    return xn


def _standardize(x: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    mu = x.mean(axis=0)
    sd = x.std(axis=0)
    # Rounding can give a constant pixel a tiny non-zero std, so also compare its values.
    sd[(sd == 0) | (x.max(axis=0) == x.min(axis=0))] = 1.0
    return _normalize_centroid_images(x, mu, sd), mu, sd


# Bound the broadcast temporary while keeping the same Euclidean calculation.
_CENTROID_BATCH_SIZE = 128


def _centroid_distances(xn: np.ndarray, centroids: np.ndarray) -> np.ndarray:
    distances = np.empty(
        (len(xn), len(centroids)), dtype=np.result_type(xn.real, centroids.real)
    )
    for start in range(0, len(xn), _CENTROID_BATCH_SIZE):
        stop = start + _CENTROID_BATCH_SIZE
        distances[start:stop] = np.linalg.norm(
            xn[start:stop, None, :] - centroids[None, :, :], axis=2
        )
    return distances


class TrainingDivergedError(RuntimeError):
    """Training produced a non-finite loss or non-finite weights.

    Raised instead of returning a :class:`TrainResult`, so a diverged run cannot be
    recorded or saved. Defined here rather than in a backend module so callers can
    catch it without importing torch.
    """


@runtime_checkable
class TrainBackend(Protocol):
    name: str

    def train(
        self, dataset: DatasetRef, architecture: ArchitectureSpec, config: TrainingConfig
    ) -> TrainResult:
        ...


class CentroidTrainBackend:
    """Real, dependency-free nearest-centroid classifier (numpy)."""

    name = "centroid"

    def __init__(self, output_root: str = "models") -> None:
        self._output_root = output_root

    def train(
        self, dataset: DatasetRef, architecture: ArchitectureSpec, config: TrainingConfig
    ) -> TrainResult:
        if dataset.num_classes < 2:
            raise ValueError(
                "Classification training requires at least two classes; "
                f"got {dataset.num_classes}."
            )
        x, y = load_dataset(dataset)
        k = dataset.num_classes
        counts = np.bincount(y, minlength=k)
        missing = [name for name, count in zip(dataset.class_names, counts) if count == 0]
        if missing:
            # An empty class would get a NaN centroid, which silently wins every argmin.
            raise RuntimeError(f"No samples found under {dataset.root!r} for class(es) {missing}.")
        xn, mu, sd = _standardize(x)
        if not np.isfinite(mu).all():
            raise ValueError("Standardization mean overflowed; non-finite mean values.")
        if not np.isfinite(sd).all():
            raise ValueError("Standardization std overflowed; non-finite std values.")
        centroids = np.stack([xn[y == c].mean(axis=0) for c in range(k)])
        # nearest-centroid train accuracy
        # Share the same memory bound as centroid inference.
        dists = _centroid_distances(xn, centroids)
        acc = float((dists.argmin(axis=1) == y).mean())

        run_id = str(uuid.uuid4())[:8]
        out_dir = Path(self._output_root) / run_id
        out_dir.mkdir(parents=True, exist_ok=True)
        weights_path = str(out_dir / "centroids.npz")
        np.savez(
            weights_path,
            centroids=centroids,
            mean=mu,
            std=sd,
            class_names=np.array(dataset.class_names),
            image_shape=np.array(dataset.image_shape),
        )

        return TrainResult(
            run_id=run_id,
            weights_path=weights_path,
            weights_sha256=sha256_file(weights_path),
            backend=self.name,
            num_classes=k,
            metrics={"train_accuracy": acc},
            epochs_run=config.epochs,
            provenance=make_provenance(
                backend=self.name,
                device="cpu",
                seed=None,
                architecture=architecture,
                training_config=config,
            ),
        )


class MockTrainBackend:
    """Deterministic synthetic training (no data, no disk) for offline agent tests."""

    name = "mock"

    def train(
        self, dataset: DatasetRef, architecture: ArchitectureSpec, config: TrainingConfig
    ) -> TrainResult:
        return TrainResult(
            run_id="mocktrain",
            weights_path="<mock>/weights.npz",
            backend=self.name,
            num_classes=dataset.num_classes,
            metrics={"train_accuracy": 0.9, "val_accuracy": 0.85},
            epochs_run=config.epochs,
            provenance=make_provenance(
                backend=self.name,
                device="cpu",
                seed=None,
                architecture=architecture,
                training_config=config,
            ),
        )


def get_train_backend(name: str = "auto", *, output_root: str = "models") -> TrainBackend:
    name = (name or "auto").lower()
    if name == "mock":
        return MockTrainBackend()
    if name in ("auto", "centroid"):
        return CentroidTrainBackend(output_root=output_root)
    if name == "torch":
        from dlens.tools._torch_backends import TorchTrainBackend  # lazy: needs torch

        return TorchTrainBackend(output_root=output_root)
    raise ValueError(f"Unknown train backend: {name!r} (expected auto | centroid | torch | mock)")


@dataclass
class TrainDeps:
    backend: TrainBackend
    last_result: TrainResult | None = None
    dataset: DatasetRef | None = None
    architecture: ArchitectureSpec | None = None
    training_config: TrainingConfig | None = None


def register_train_tool(agent: Agent) -> None:
    """Register the ``train_model`` tool onto ``agent``."""

    @agent.tool
    def train_model(
        ctx: RunContext[TrainDeps],
        dataset: DatasetRef | None = None,
        architecture: ArchitectureSpec | None = None,
        training_config: TrainingConfig | None = None,
    ) -> dict:
        """Train using caller-pinned inputs; optional legacy arguments are ignored."""
        if (
            ctx.deps.dataset is None
            or ctx.deps.architecture is None
            or ctx.deps.training_config is None
        ):
            raise RuntimeError("Training inputs are not configured for this run.")
        result = ctx.deps.backend.train(
            ctx.deps.dataset, ctx.deps.architecture, ctx.deps.training_config
        )
        ctx.deps.last_result = result
        # The digest stays on deps; leaving it out keeps the agent's tool output unchanged.
        return result.model_dump(mode="json", exclude={"weights_sha256"})
