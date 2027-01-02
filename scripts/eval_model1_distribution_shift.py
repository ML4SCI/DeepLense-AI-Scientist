"""Evaluate Model I CNN and radial baseline across paired distribution shifts (#360)."""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import math
import os
import platform
import shutil
import subprocess
import tempfile
import time
import uuid
import warnings
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any

import numpy as np

from dlens.schemas._downstream import DatasetRef, InferResult
from dlens.schemas._model_design import MAX_EPOCHS, ArchFamily, ArchitectureSpec, TrainingConfig
from dlens.tools._analysis import compute_analysis
from dlens.tools._seed_intervals import seed_interval
from dlens.tools._torch_backends import (
    TorchInferBackend,
    TorchTrainBackend,
    _normalization_stats,
    check_device,
)
from dlens.tools._training import _iter_class_files, build_dataset_ref

CLASSES = ("no_sub", "cdm", "axion")
CONDITIONS = (
    "nominal",
    "mass_095",
    "mass_0975",
    "mass_1025",
    "mass_105",
    "ring_matched",
    "noise_redraw",
)
OBSERVATIONAL_CONDITIONS = (
    "bkg_002",
    "bkg_003",
    "psf_012",
    "psf_016",
)
EXTENDED_CONDITIONS = (*CONDITIONS, *OBSERVATIONAL_CONDITIONS)
SUPPORTED_CONDITION_SETS = {
    CONDITIONS: CONDITIONS,
    EXTENDED_CONDITIONS: EXTENDED_CONDITIONS,
}
OBSERVATIONAL_PARAMS = {
    "bkg_002": (0.02, 0.087),
    "bkg_003": (0.03, 0.087),
    "psf_012": (0.01, 0.12),
    "psf_016": (0.01, 0.16),
}
NOMINAL_BACKGROUND_RMS = 0.01
NOMINAL_PSF_FWHM = 0.087
SALIENCY_GROUPS = (0, 50, 99)
DEFAULT_SEEDS = (0, 1, 2, 3, 4)
DEFAULT_N_BOOT = 2000
DEFAULT_BOOTSTRAP_SEED = 0
BENCHMARK_CAMPAIGN = "benchmark"
BENCHMARK_NAMESPACE = [360, 2]
HOLDOUT_CAMPAIGN = "holdout"
DEVELOPMENT_CAMPAIGN = "development"
DEVELOPMENT_NAMESPACE = [360, 1]
IMAGE_SHAPE = (150, 150)
RADIAL_BIN_WIDTH = 3.0
RADIAL_RIDGE_ALPHA = 10.0
SATURATION_SHARE_THRESHOLD = 0.90
ROOT = Path(__file__).resolve().parents[1]

PROTECTED_DIR_NAMES = frozenset(
    {
        "docs",
        "model1_test",
        "test",
        "_artifacts",
        "agent_reliability",
        "deeplense_data",
        "results",
        "experiments",
    }
)


DEFAULT_ARCHITECTURE = "cnn_medium_s4"
ARCHITECTURES: dict[str, dict[str, Any]] = {
    "cnn_medium_s4": {
        "family": ArchFamily.CNN,
        "depths": (2, 3, 3, 4),
        "widths": (32, 64, 128, 256),
        "physics_informed": False,
        "role": "frozen_reference",
    },
    "resnet_small_s4": {
        "family": ArchFamily.RESNET,
        "depths": (2, 2, 2, 2),
        "widths": (32, 64, 128, 256),
        "physics_informed": False,
        "role": "primary",
    },
    "c4_equiv_matched": {
        "family": ArchFamily.EQUIVARIANT,
        "depths": (2, 3, 3, 4),
        "widths": (16, 32, 64, 128),
        "physics_informed": True,
        "role": "primary",
    },
    "c4_equiv_small": {
        "family": ArchFamily.EQUIVARIANT,
        "depths": (2, 2, 2, 2),
        "widths": (16, 32, 64, 128),
        "physics_informed": True,
        "role": "descriptive_extra",
    },
    "hybrid_matched_256": {
        "family": ArchFamily.HYBRID,
        "depths": (2, 2, 2, 3),
        "widths": (32, 64, 128, 256),
        "physics_informed": False,
        "role": "timing_gated_optional",
    },
}
DESCRIPTIVE_EXTRA_ARCHITECTURES = ("c4_equiv_small",)
TIMING_GATED_ARCHITECTURES = ("hybrid_matched_256",)


def build_architecture(
    name: str = DEFAULT_ARCHITECTURE,
    image_shape: tuple[int, int] = IMAGE_SHAPE,
    num_classes: int = len(CLASSES),
) -> ArchitectureSpec:
    """Return an approved Model I ArchitectureSpec by name (#731)."""
    if name not in ARCHITECTURES:
        raise ValueError(
            f"Unsupported architecture {name!r}; expected one of {sorted(ARCHITECTURES)}"
        )
    spec = ARCHITECTURES[name]
    return ArchitectureSpec(
        name=name,
        family=spec["family"],
        input_shape=image_shape,
        channels=1,
        num_classes=num_classes,
        depths=list(spec["depths"]),
        widths=list(spec["widths"]),
        physics_informed=bool(spec["physics_informed"]),
    )


def default_cnn_architecture(
    image_shape: tuple[int, int] = IMAGE_SHAPE,
    num_classes: int = len(CLASSES),
) -> ArchitectureSpec:
    """Return the fixed cnn_medium_s4 specification used in Model I runs."""
    return build_architecture(
        DEFAULT_ARCHITECTURE,
        image_shape=image_shape,
        num_classes=num_classes,
    )


def default_training_config(epochs: int = 25) -> TrainingConfig:
    """Return the fixed Model I training configuration (final epoch, no early stop)."""
    return TrainingConfig(
        loss="cross_entropy",
        optimizer="adamw",
        learning_rate=3e-4,
        batch_size=32,
        epochs=epochs,
        weight_decay=1e-4,
        lr_scheduler="cosine",
        dropout=0.0,
        augment=True,
        early_stop_patience=0,
    )


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _check_safe_path_parts(resolved: Path) -> None:
    if PROTECTED_DIR_NAMES.intersection(s.casefold() for s in resolved.parts):
        raise ValueError(
            "Use a dedicated directory outside the repository and protected data"
        )
    if resolved.is_relative_to(ROOT):
        raise ValueError(
            "Use a dedicated directory outside the repository and protected data"
        )


def destination(path: str | Path, *, allow_existing: bool = False) -> Path:
    """Validate an output directory outside the repo and protected data folders."""
    path = Path(path).expanduser()
    if path.is_symlink():
        raise ValueError(f"Refusing symlinked output path: {path}")
    resolved = path.resolve()
    _check_safe_path_parts(resolved)
    if not allow_existing:
        if path.exists() or resolved.exists():
            raise FileExistsError(resolved)
        if any(
            (p / name).exists()
            for p in resolved.parents
            for name in ("manifest.json", "INCOMPLETE")
        ):
            raise ValueError("Cannot nest evaluation runs inside an existing run")
    return resolved


def parse_seeds(raw: str) -> list[int]:
    """Parse a comma-separated list of distinct non-negative integer seeds."""
    parts = [p.strip() for p in raw.split(",") if p.strip()]
    if not parts:
        raise ValueError("--seeds must contain at least one integer")
    seeds: list[int] = []
    for part in parts:
        try:
            seed = int(part)
        except ValueError as exc:
            raise ValueError(f"Invalid seed {part!r}: expected integer") from exc
        if seed < 0:
            raise ValueError(f"Seed must be non-negative, got {seed}")
        if seed in seeds:
            raise ValueError(f"Duplicate seed {seed} in --seeds")
        seeds.append(seed)
    return seeds


def _resolve_manifest_conditions(manifest: dict[str, Any]) -> tuple[str, ...]:
    """Return validated benchmark condition tuple (7 Phase 1 or 11 extended conditions)."""
    if "conditions" not in manifest:
        return CONDITIONS
    raw = manifest["conditions"]
    if not isinstance(raw, list) or not raw:
        raise ValueError(f"Invalid manifest 'conditions' list: {raw!r}")
    conds = tuple(str(c) for c in raw)
    if conds not in SUPPORTED_CONDITION_SETS:
        raise ValueError(f"Unsupported manifest condition set: {conds!r}")
    return SUPPORTED_CONDITION_SETS[conds]


def _load_npy_checked(path: Path | str) -> np.ndarray:
    try:
        return np.load(path, allow_pickle=False)
    except (ValueError, EOFError) as exc:
        raise ValueError(f"{path}: {exc}") from exc


def load_and_verify_benchmark(
    benchmark_dir: str | Path,
    *,
    expected_groups: int | None = 100,
    verify_pixels: bool = True,
    allow_development: bool = False,
) -> dict[str, Any]:
    """Validate the benchmark directory, manifest, hashes, and pairing (7 or 11 conditions)."""
    root = Path(benchmark_dir).resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"Benchmark directory not found: {root}")
    if (root / "INCOMPLETE").exists():
        raise ValueError(f"Benchmark directory contains INCOMPLETE marker: {root}")
    manifest_path = root / "manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Missing generator manifest: {manifest_path}")

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("version") != 2:
        raise ValueError(f"Unsupported manifest version: {manifest.get('version')!r}")
    campaign = manifest.get("campaign")
    namespace = manifest.get("namespace")
    valid_campaigns = {
        BENCHMARK_CAMPAIGN: BENCHMARK_NAMESPACE,
        DEVELOPMENT_CAMPAIGN: DEVELOPMENT_NAMESPACE,
    }
    if campaign == HOLDOUT_CAMPAIGN:
        valid_ns = (
            isinstance(namespace, list)
            and len(namespace) == 2
            and all(
                isinstance(v, int) and not isinstance(v, bool) and 0 <= v < 2**32
                for v in namespace
            )
            and namespace not in (BENCHMARK_NAMESPACE, DEVELOPMENT_NAMESPACE)
        )
        if not valid_ns:
            raise ValueError(
                f"Unexpected benchmark campaign/namespace: campaign={campaign!r}, namespace={namespace!r}"
            )
    elif campaign not in valid_campaigns or namespace != valid_campaigns[campaign]:
        raise ValueError(
            f"Unexpected benchmark campaign/namespace: campaign={campaign!r}, namespace={namespace!r}"
        )
    if campaign == DEVELOPMENT_CAMPAIGN:
        if not allow_development:
            raise ValueError(
                "Refusing non-benchmark manifest "
                f"(campaign={campaign!r}, namespace={namespace!r}); "
                "pass --allow-development only for smoke or pilot runs"
            )
        warnings.warn(
            f"Evaluating a {campaign!r} manifest (namespace={namespace!r}); "
            "do not report as the final benchmark.",
            RuntimeWarning,
            stacklevel=2,
        )
    if tuple(manifest.get("shape", ())) != IMAGE_SHAPE:
        raise ValueError(f"Unexpected image shape in manifest: {manifest.get('shape')!r}")
    if manifest.get("dtype") != "float32":
        raise ValueError(f"Unexpected dtype in manifest: {manifest.get('dtype')!r}")

    rows = manifest.get("images")
    streams = manifest.get("streams")
    if not isinstance(rows, list) or not rows:
        raise ValueError("Manifest 'images' must be a non-empty list")
    if not isinstance(streams, list) or not streams:
        raise ValueError("Manifest 'streams' must be a non-empty list")

    groups_present = {int(r["group"]) for r in rows}
    n_groups = len(groups_present)
    if expected_groups is not None and n_groups != expected_groups:
        raise ValueError(
            f"Expected {expected_groups} source groups, found {n_groups}"
        )
    if groups_present != set(range(n_groups)):
        raise ValueError("Source groups must be contiguous 0..n_groups-1")
    if len(streams) != n_groups:
        raise ValueError(
            f"Manifest streams count ({len(streams)}) != group count ({n_groups})"
        )

    conditions = _resolve_manifest_conditions(manifest)
    expected_keys = set(itertools.product(range(n_groups), CLASSES, conditions))
    if len(rows) != len(expected_keys):
        raise ValueError(
            f"Expected {len(expected_keys)} image rows, found {len(rows)}"
        )

    seen_paths: set[str] = set()
    by_key: dict[tuple[int, str, str], dict[str, Any]] = {}
    nominal_host = float(manifest.get("nominal_host", 1e12))

    for row in rows:
        key = (int(row["group"]), str(row["label"]), str(row["condition"]))
        if key not in expected_keys or key in by_key:
            raise ValueError(f"Invalid or duplicate manifest key: {key}")
        rel_path = str(row["path"])
        if rel_path in seen_paths:
            raise ValueError(f"Duplicate relative path in manifest: {rel_path}")
        if Path(rel_path).is_absolute() or ".." in Path(rel_path).parts:
            raise ValueError(f"Unsafe relative path in manifest: {rel_path}")
        img_path = (root / rel_path).resolve()
        if not img_path.is_relative_to(root) or not img_path.is_file():
            raise FileNotFoundError(f"Missing benchmark image: {img_path}")

        actual_sha = _sha256_file(img_path)
        if actual_sha != row["sha256"]:
            raise ValueError(
                f"SHA-256 mismatch for {rel_path}: expected {row['sha256']}, got {actual_sha}"
            )
        if not math.isclose(
            float(row["host_mass"]),
            nominal_host * float(row["factor"]),
            rel_tol=1e-9,
            abs_tol=0.0,
        ):
            raise ValueError(f"Inconsistent host_mass/factor for {rel_path}")
        expected_bkg, expected_fwhm = OBSERVATIONAL_PARAMS.get(
            key[2], (NOMINAL_BACKGROUND_RMS, NOMINAL_PSF_FWHM)
        )
        if key[2] in OBSERVATIONAL_PARAMS and not math.isclose(
            float(row["factor"]), 1.0, rel_tol=1e-9, abs_tol=0.0
        ):
            raise ValueError(f"Observational shift {key[2]} must preserve nominal host factor: {rel_path}")
        if conditions == EXTENDED_CONDITIONS:
            if "background_rms" not in row or "psf_fwhm" not in row:
                missing_obs = [k for k in ("background_rms", "psf_fwhm") if k not in row]
                raise ValueError(
                    f"Observational manifest row missing required metadata {missing_obs} for {rel_path}"
                )
        if "background_rms" in row and not math.isclose(
            float(row["background_rms"]), expected_bkg, rel_tol=1e-9, abs_tol=0.0
        ):
            raise ValueError(
                f"Unexpected background_rms for {rel_path}: {row['background_rms']} != {expected_bkg}"
            )
        if "psf_fwhm" in row and not math.isclose(
            float(row["psf_fwhm"]), expected_fwhm, rel_tol=1e-9, abs_tol=0.0
        ):
            raise ValueError(
                f"Unexpected psf_fwhm for {rel_path}: {row['psf_fwhm']} != {expected_fwhm}"
            )
        if key[2] == "ring_matched" and key[1] != "no_sub":
            residual = abs(float(row["achieved"]) - float(row["target"]))
            if not math.isfinite(residual) or residual >= 1e-6:
                raise ValueError(
                    f"Ring-matching residual out of tolerance for {rel_path}: {residual}"
                )

        if verify_pixels:
            arr = _load_npy_checked(img_path)
            if arr.shape != IMAGE_SHAPE or arr.dtype != np.float32:
                raise ValueError(
                    f"{rel_path}: expected float32 {IMAGE_SHAPE}, got {arr.dtype} {arr.shape}"
                )
            if not np.isfinite(arr).all():
                raise ValueError(f"{rel_path}: contains non-finite pixels")

        seen_paths.add(rel_path)
        by_key[key] = row

    # Verify pairing invariants across conditions:
    # - no_sub ring_matched must be byte-identical to no_sub nominal
    # - no_sub/cdm/axion noise_redraw must differ from nominal
    # - all other images within/across groups must have distinct digests
    unique_digests: dict[str, tuple[int, str, str]] = {}
    for key, row in by_key.items():
        group, label, condition = key
        digest = row["sha256"]
        if label == "no_sub" and condition == "ring_matched":
            nom_digest = by_key[(group, "no_sub", "nominal")]["sha256"]
            if digest != nom_digest:
                raise ValueError(
                    f"Pairing identity mismatch for group {group:03d} no_sub ring_matched"
                )
        else:
            if digest in unique_digests:
                raise ValueError(
                    f"Unexpected duplicate image digest between {unique_digests[digest]} and {key}"
                )
            unique_digests[digest] = key

    for group in range(n_groups):
        for label in CLASSES:
            if (
                by_key[(group, label, "noise_redraw")]["sha256"]
                == by_key[(group, label, "nominal")]["sha256"]
            ):
                raise ValueError(
                    f"noise_redraw matches nominal digest for group {group:03d} {label}"
                )

    return {
        "root": root,
        "manifest_path": manifest_path,
        "manifest_sha256": _sha256_file(manifest_path),
        "manifest": manifest,
        "conditions": conditions,
        "n_groups": n_groups,
        "by_key": by_key,
        "all_hashes": set(unique_digests.keys()),
    }


def load_and_verify_train_dir(
    train_dir: str | Path,
    eval_hashes: set[str],
    *,
    expected_per_class: int | None = 600,
) -> dict[str, Any]:
    """Validate class balance, pixel validity, and zero leakage against eval hashes."""
    root = Path(train_dir).resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"Training directory not found: {root}")
    ref = build_dataset_ref(str(root), list(CLASSES))
    if tuple(ref.image_shape) != IMAGE_SHAPE:
        raise ValueError(
            f"Training image shape {ref.image_shape} does not match {IMAGE_SHAPE}"
        )

    per_class = _iter_class_files(str(root), CLASSES)
    counts = {cls: len(files) for cls, files in per_class}
    if len(set(counts.values())) != 1:
        raise ValueError(f"Unbalanced training classes: {counts}")
    n_per_class = next(iter(counts.values()))
    if expected_per_class is not None and n_per_class != expected_per_class:
        raise ValueError(
            f"Expected {expected_per_class} training images per class, got {counts}"
        )

    train_records: list[dict[str, Any]] = []
    train_hashes: set[str] = set()
    for label_idx, (cls, files) in enumerate(per_class):
        for fp in files:
            path = Path(fp)
            arr = _load_npy_checked(path)
            if arr.shape != IMAGE_SHAPE or arr.dtype != np.float32:
                raise ValueError(
                    f"Training file {path}: expected float32 {IMAGE_SHAPE}, "
                    f"got {arr.dtype} {arr.shape}"
                )
            if not np.isfinite(arr).all():
                raise ValueError(f"Training file {path}: contains non-finite pixels")
            digest = _sha256_file(path)
            if digest in eval_hashes:
                raise ValueError(
                    f"Train/evaluation leakage detected: {path.name} matches evaluation hash {digest}"
                )
            if digest in train_hashes:
                raise ValueError(f"Duplicate training image content hash: {path.name} ({digest})")
            train_hashes.add(digest)
            train_records.append(
                {
                    "filename": path.name,
                    "class": cls,
                    "label_index": label_idx,
                    "sha256": digest,
                }
            )

    return {
        "root": root,
        "dataset_ref": ref,
        "counts": counts,
        "num_samples": ref.num_samples,
        "hashes": train_hashes,
        "records": train_records,
    }


def select_saliency_samples(
    manifest: dict[str, Any],
    *,
    groups: tuple[int, ...] = SALIENCY_GROUPS,
    manifest_sha256: str | None = None,
) -> dict[str, Any]:
    """Select the #426 saliency subset exclusively from the generator manifest."""
    rows = manifest.get("images")
    streams = manifest.get("streams")
    if not isinstance(rows, list) or not isinstance(streams, list):
        raise ValueError("Manifest must contain 'images' and 'streams' lists")

    group_set = set(groups)
    available_groups = {int(r["group"]) for r in rows}
    missing_groups = sorted(group_set - available_groups)
    if missing_groups:
        raise ValueError(
            f"Requested saliency groups missing from manifest: {missing_groups}"
        )

    conditions = _resolve_manifest_conditions(manifest)
    class_to_index = {cls: idx for idx, cls in enumerate(CLASSES)}
    cond_to_index = {cond: idx for idx, cond in enumerate(conditions)}
    selected_rows = [r for r in rows if int(r["group"]) in group_set]
    selected_rows.sort(
        key=lambda r: (
            int(r["group"]),
            class_to_index[str(r["label"])],
            cond_to_index[str(r["condition"])],
        )
    )

    samples: list[dict[str, Any]] = []
    for row in selected_rows:
        group = int(row["group"])
        label = str(row["label"])
        condition = str(row["condition"])
        entry: dict[str, Any] = {
            "sample_id": f"{group:03d}_{label}_{condition}",
            "group": group,
            "label": label,
            "class_index": class_to_index[label],
            "condition": condition,
            "is_nominal": condition == "nominal",
            "factor": float(row["factor"]),
            "host_mass": float(row["host_mass"]),
            "path": str(row["path"]),
            "sha256": str(row["sha256"]),
            "exposure": float(streams[group]["exposure"]),
        }
        for key in ("background_rms", "psf_fwhm", "target", "achieved", "residual"):
            if key in row:
                entry[key] = float(row[key])
        samples.append(entry)

    expected_total = len(groups) * len(CLASSES) * len(conditions)
    expected_nominal = len(groups) * len(CLASSES)
    n_nominal = sum(1 for s in samples if s["is_nominal"])
    if len(samples) != expected_total or n_nominal != expected_nominal:
        raise ValueError(
            f"Unexpected saliency selection counts: total={len(samples)} "
            f"(expected {expected_total}), nominal={n_nominal} (expected {expected_nominal})"
        )

    return {
        "schema_version": 1,
        "coordination_issue": 426,
        "benchmark_issue": 360,
        "selection_policy": "manifest_only_deterministic_group_selection",
        "prediction_independent": True,
        "groups": [f"{g:03d}" for g in groups],
        "classes": list(CLASSES),
        "conditions": list(conditions),
        "total_images": len(samples),
        "nominal_images": n_nominal,
        "source_manifest": {
            "version": manifest.get("version"),
            "campaign": manifest.get("campaign"),
            "namespace": manifest.get("namespace"),
            "commit": manifest.get("commit"),
            "script_sha256": manifest.get("script_sha256"),
            "manifest_sha256": manifest_sha256,
        },
        "samples": samples,
    }


def _radial_bin_map(
    shape: tuple[int, int] = IMAGE_SHAPE,
    bin_width: float = RADIAL_BIN_WIDTH,
) -> tuple[np.ndarray, np.ndarray, int]:
    """Precompute radial annulus bin indices and pixel counts around image center."""
    h, w = shape
    cy, cx = (h - 1) / 2.0, (w - 1) / 2.0
    yy, xx = np.indices(shape, dtype=np.float64)
    radius = np.hypot(yy - cy, xx - cx)
    bins = (radius // bin_width).astype(np.int64).ravel()
    n_bins = int(bins.max()) + 1
    counts = np.bincount(bins, minlength=n_bins).astype(np.float64)
    return bins, counts, n_bins


def radial_brightness_features(
    images: np.ndarray,
    *,
    bin_width: float = RADIAL_BIN_WIDTH,
) -> np.ndarray:
    """Compute circularly averaged radial brightness profiles for ``images[N, H, W]``."""
    arr = np.asarray(images, dtype=np.float64)
    if arr.ndim != 3:
        raise ValueError(f"Expected images of shape (N, H, W), got {arr.shape}")
    _, h, w = arr.shape
    bins, counts, n_bins = _radial_bin_map((h, w), bin_width=bin_width)
    feats = np.empty((arr.shape[0], n_bins), dtype=np.float64)
    for i in range(arr.shape[0]):
        feats[i] = np.bincount(bins, weights=arr[i].ravel(), minlength=n_bins) / counts
    return feats


def fit_radial_ridge(
    train_images: np.ndarray,
    train_labels: np.ndarray,
    *,
    num_classes: int = len(CLASSES),
    alpha: float = RADIAL_RIDGE_ALPHA,
    bin_width: float = RADIAL_BIN_WIDTH,
) -> dict[str, Any]:
    """Fit a closed-form ridge classifier on radial-brightness-only features."""
    x_feat = radial_brightness_features(train_images, bin_width=bin_width)
    y = np.asarray(train_labels, dtype=np.int64)
    if len(x_feat) != len(y) or len(x_feat) == 0:
        raise ValueError("Training features and labels must be non-empty and aligned")

    mean = x_feat.mean(axis=0)
    raw_std = x_feat.std(axis=0)
    std = np.where(raw_std > 0.0, raw_std, 1.0)
    z = np.column_stack([(x_feat - mean) / std, np.ones(len(x_feat), dtype=np.float64)])

    n_bins = x_feat.shape[1]
    penalty = np.diag([alpha] * n_bins + [0.0])
    targets = np.eye(num_classes, dtype=np.float64)[y]
    weights = np.linalg.solve(z.T @ z + penalty, z.T @ targets)
    return {
        "weights": weights,
        "mean": mean,
        "std": std,
        "alpha": float(alpha),
        "bin_width": float(bin_width),
        "num_classes": int(num_classes),
        "n_bins": int(n_bins),
    }


def predict_radial_ridge(
    model: dict[str, Any],
    images: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Predict classes, softmax scores, and linear ridge outputs for ``images``."""
    x_feat = radial_brightness_features(images, bin_width=float(model["bin_width"]))
    z = np.column_stack(
        [
            (x_feat - model["mean"]) / model["std"],
            np.ones(len(x_feat), dtype=np.float64),
        ]
    )
    scores = z @ model["weights"]
    preds = scores.argmax(axis=1).astype(np.int64)
    shifted = scores - scores.max(axis=1, keepdims=True)
    exp_s = np.exp(shifted)
    probs = exp_s / exp_s.sum(axis=1, keepdims=True)
    return preds, probs, scores


def _load_images_from_dir(dataset_ref: DatasetRef) -> tuple[np.ndarray, np.ndarray]:
    """Load ordered images matching ``build_dataset_ref`` / ``TorchInferBackend`` order."""
    xs: list[np.ndarray] = []
    ys: list[int] = []
    for label_idx, (_, files) in enumerate(
        _iter_class_files(dataset_ref.root, dataset_ref.class_names)
    ):
        for fp in files:
            xs.append(_load_npy_checked(fp).astype(np.float32))
            ys.append(label_idx)
    return np.stack(xs), np.asarray(ys, dtype=np.int64)


def _condition_ordered_rows(
    by_key: dict[tuple[int, str, str], dict[str, Any]],
    n_groups: int,
    condition: str,
) -> list[dict[str, Any]]:
    """Return manifest rows in exact ``_iter_class_files`` order for a condition."""
    ordered: list[dict[str, Any]] = []
    for label in CLASSES:
        for group in range(n_groups):
            ordered.append(by_key[(group, label, condition)])
    return ordered


def _stage_condition_dir(
    stage_root: Path,
    benchmark_root: Path,
    ordered_rows: list[dict[str, Any]],
    condition: str,
) -> tuple[Path, DatasetRef]:
    """Stage ``<class>_<group:03d>.npy`` files for ``TorchInferBackend``.

    Each staged file is a symlink to the benchmark image. Where symlinks cannot
    be created (e.g. Windows without the symlink privilege), it is a copy of
    the image instead, so the evaluated bytes are the same either way.
    """
    cond_dir = stage_root / condition
    cond_dir.mkdir(parents=True, exist_ok=True)
    expected_names: list[str] = []
    for row in ordered_rows:
        group = int(row["group"])
        label = str(row["label"])
        staged_name = f"{label}_{group:03d}.npy"
        expected_names.append(staged_name)
        source = benchmark_root / str(row["path"])
        staged = cond_dir / staged_name
        try:
            staged.symlink_to(source)
        except OSError:
            # Never copy over an existing entry: copy2 would follow a link and
            # overwrite the benchmark image it points to.
            if os.path.lexists(staged):
                raise
            shutil.copy2(source, staged)

    actual_names = [
        Path(fp).name
        for _, files in _iter_class_files(str(cond_dir), CLASSES)
        for fp in files
    ]
    if actual_names != expected_names:
        raise RuntimeError(
            f"Staged filename order mismatch for {condition}: {actual_names[:5]} != {expected_names[:5]}"
        )
    return cond_dir, build_dataset_ref(str(cond_dir), list(CLASSES))


def _condition_eval_payload(
    ordered_rows: list[dict[str, Any]],
    infer_result: InferResult,
) -> dict[str, Any]:
    """Validate label order and package per-condition predictions with sample IDs."""
    class_to_index = {cls: idx for idx, cls in enumerate(CLASSES)}
    expected_true = [class_to_index[str(r["label"])] for r in ordered_rows]
    if infer_result.true_labels != expected_true:
        raise RuntimeError("Inference true_labels order mismatch against manifest")
    if len(infer_result.predictions) != len(ordered_rows):
        raise RuntimeError("Inference predictions length mismatch against manifest")

    sample_ids = [
        f"{int(r['group']):03d}_{r['label']}_{r['condition']}" for r in ordered_rows
    ]
    return {
        "sample_ids": sample_ids,
        "groups": [int(r["group"]) for r in ordered_rows],
        "labels": [str(r["label"]) for r in ordered_rows],
        "conditions": [str(r["condition"]) for r in ordered_rows],
        "paths": [str(r["path"]) for r in ordered_rows],
        "image_sha256s": [str(r["sha256"]) for r in ordered_rows],
        "true_labels": [int(t) for t in expected_true],
        "predictions": [int(p) for p in infer_result.predictions],
        "probabilities": (
            [[float(v) for v in row] for row in infer_result.probabilities]
            if infer_result.probabilities is not None
            else None
        ),
    }


def _group_accuracy_matrix(
    payload: dict[str, Any],
    n_groups: int,
) -> np.ndarray:
    """Return boolean/float array of shape ``(n_classes, n_groups)`` of correctness."""
    mat = np.empty((len(CLASSES), n_groups), dtype=np.float64)
    seen = np.zeros((len(CLASSES), n_groups), dtype=bool)
    for g, t, p in zip(
        payload["groups"], payload["true_labels"], payload["predictions"]
    ):
        if seen[t, g]:
            raise ValueError(f"Duplicate (class={t}, group={g}) in prediction payload")
        seen[t, g] = True
        mat[t, g] = float(int(p == t))
    if not seen.all():
        raise ValueError("Missing (class, group) entries in prediction payload")
    return mat


def _group_confusion_tensor(
    payload: dict[str, Any],
    n_groups: int,
) -> np.ndarray:
    """Return per-group confusion counts of shape ``(n_groups, n_classes, n_classes)``."""
    k = len(CLASSES)
    cm_g = np.zeros((n_groups, k, k), dtype=np.int64)
    seen = np.zeros((k, n_groups), dtype=bool)
    for g, t, p in zip(
        payload["groups"], payload["true_labels"], payload["predictions"]
    ):
        if seen[t, g]:
            raise ValueError(f"Duplicate (class={t}, group={g}) in prediction payload")
        seen[t, g] = True
        cm_g[g, t, p] += 1
    if not seen.all():
        raise ValueError("Missing (class, group) entries in prediction payload")
    return cm_g


def _per_class_f1_from_cm_batch(cm_batch: np.ndarray) -> np.ndarray:
    """Compute unrounded per-class F1 for confusion matrices ``(..., K, K)``."""
    tp = np.diagonal(cm_batch, axis1=-2, axis2=-1).astype(np.float64)
    fp = cm_batch.sum(axis=-2).astype(np.float64) - tp
    fn = cm_batch.sum(axis=-1).astype(np.float64) - tp
    denom = 2.0 * tp + fp + fn
    return np.where(denom > 0.0, 2.0 * tp / np.where(denom > 0.0, denom, 1.0), 0.0)


def _macro_f1_from_cm_batch(cm_batch: np.ndarray) -> np.ndarray:
    """Compute macro-F1 for a batch of confusion matrices ``(B, K, K)``."""
    return _per_class_f1_from_cm_batch(cm_batch).mean(axis=-1)


def _per_class_recall_and_f1_from_cm(
    cm_total: np.ndarray,
) -> tuple[dict[str, float], dict[str, float]]:
    """Compute unrounded per-class recall and F1 from integer confusion counts."""
    tp = np.diagonal(cm_total).astype(np.float64)
    row_totals = cm_total.sum(axis=1).astype(np.float64)
    recall = np.where(
        row_totals > 0.0, tp / np.where(row_totals > 0.0, row_totals, 1.0), 0.0
    )
    f1 = _per_class_f1_from_cm_batch(cm_total)
    return (
        {cls: float(recall[idx]) for idx, cls in enumerate(CLASSES)},
        {cls: float(f1[idx]) for idx, cls in enumerate(CLASSES)},
    )


def _bootstrap_group_ci(
    group_values: np.ndarray,
    boot_indices: np.ndarray,
) -> list[float]:
    """Compute 2.5th and 97.5th percentiles across pre-sampled group indices."""
    means = group_values[boot_indices].mean(axis=1)
    lo, hi = np.quantile(means, [0.025, 0.975])
    return [float(lo), float(hi)]


def _single_model_condition_metrics(
    cond_payload: dict[str, Any],
    nominal_payload: dict[str, Any],
    *,
    n_groups: int,
    boot_indices: np.ndarray,
) -> dict[str, Any]:
    """Compute all condition metrics for one model (one seed or radial baseline)."""
    if cond_payload["groups"] != nominal_payload["groups"] or (
        cond_payload["true_labels"] != nominal_payload["true_labels"]
    ):
        raise ValueError("Condition and nominal prediction payloads are not aligned")

    y_true = np.asarray(cond_payload["true_labels"], dtype=np.int64)
    preds = np.asarray(cond_payload["predictions"], dtype=np.int64)
    nom_preds = np.asarray(nominal_payload["predictions"], dtype=np.int64)
    probs = cond_payload.get("probabilities")

    ir = InferResult(
        run_id="recalc",
        num_samples=int(len(y_true)),
        num_classes=len(CLASSES),
        predictions=preds.tolist(),
        probabilities=probs,
        true_labels=y_true.tolist(),
        accuracy=float((preds == y_true).mean()),
        backend="saved",
    )
    ar = compute_analysis(ir, list(CLASSES))

    shares = {
        cls: float((preds == idx).mean()) for idx, cls in enumerate(CLASSES)
    }
    saturated = max(shares.values()) >= SATURATION_SHARE_THRESHOLD
    flip_rate = float((preds != nom_preds).mean())

    acc_mat = _group_accuracy_matrix(cond_payload, n_groups)
    nom_mat = _group_accuracy_matrix(nominal_payload, n_groups)
    acc_by_group = acc_mat.mean(axis=0)
    delta_pp_by_group = 100.0 * (acc_mat - nom_mat).mean(axis=0)

    cm_by_group = _group_confusion_tensor(cond_payload, n_groups)
    cm_total = cm_by_group.sum(axis=0)
    per_class_recall, per_class_f1 = _per_class_recall_and_f1_from_cm(cm_total)
    macro_f1 = float(_macro_f1_from_cm_batch(cm_total[None, ...])[0])
    boot_cm = cm_by_group[boot_indices].sum(axis=1)
    boot_macro_f1 = _macro_f1_from_cm_batch(boot_cm)
    f1_lo, f1_hi = np.quantile(boot_macro_f1, [0.025, 0.975])

    acc = float(ar.accuracy)
    nom_acc = float((nom_preds == np.asarray(nominal_payload["true_labels"])).mean())
    delta_pp = 100.0 * (acc - nom_acc)

    per_class_recall_ci95 = {
        cls: _bootstrap_group_ci(acc_mat[idx], boot_indices)
        for idx, cls in enumerate(CLASSES)
    }

    return {
        "n_samples": int(len(y_true)),
        "accuracy": acc,
        "nominal_accuracy": nom_acc,
        "delta_pp": float(delta_pp),
        "macro_f1": macro_f1,
        "macro_auc": ar.macro_auc,
        "per_class_recall": per_class_recall,
        "per_class_f1": per_class_f1,
        "per_class": ar.per_class,
        "confusion_matrix": ar.confusion_matrix,
        "predicted_share": shares,
        "saturated": saturated,
        "flip_rate_vs_nominal": flip_rate,
        "group_bootstrap_ci95": {
            "accuracy": _bootstrap_group_ci(acc_by_group, boot_indices),
            "delta_pp": _bootstrap_group_ci(delta_pp_by_group, boot_indices),
            "macro_f1": [float(f1_lo), float(f1_hi)],
            "per_class_recall": per_class_recall_ci95,
        },
        "_group_accuracy": acc_by_group,
        "_group_delta_pp": delta_pp_by_group,
        "_group_class_accuracy": acc_mat,
        "_group_cm": cm_by_group,
    }


def _aggregate_cnn_condition(
    per_seed_metrics: dict[int, dict[str, Any]],
    seeds: list[int],
    boot_indices: np.ndarray,
) -> dict[str, Any]:
    """Aggregate 5-seed metrics while keeping test-sample and seed variation separate."""
    acc_group_stack = np.stack(
        [per_seed_metrics[s]["_group_accuracy"] for s in seeds], axis=0
    )
    delta_group_stack = np.stack(
        [per_seed_metrics[s]["_group_delta_pp"] for s in seeds], axis=0
    )
    class_group_stack = np.stack(
        [per_seed_metrics[s]["_group_class_accuracy"] for s in seeds], axis=0
    )

    mean_group_acc = acc_group_stack.mean(axis=0)
    mean_group_delta_pp = delta_group_stack.mean(axis=0)
    mean_class_group_acc = class_group_stack.mean(axis=0)

    # Seed-level macro-F1 / AUC / recall / flip / accuracy across training seeds.
    seed_acc = [per_seed_metrics[s]["accuracy"] for s in seeds]
    seed_nom_acc = [per_seed_metrics[s]["nominal_accuracy"] for s in seeds]
    seed_delta_pp = [per_seed_metrics[s]["delta_pp"] for s in seeds]
    seed_macro_f1 = [per_seed_metrics[s]["macro_f1"] for s in seeds]
    seed_macro_auc = [per_seed_metrics[s]["macro_auc"] for s in seeds]
    seed_flip = [per_seed_metrics[s]["flip_rate_vs_nominal"] for s in seeds]
    seed_recall = {
        cls: [per_seed_metrics[s]["per_class_recall"][cls] for s in seeds]
        for cls in CLASSES
    }

    cm_total = np.sum(
        [np.asarray(per_seed_metrics[s]["confusion_matrix"]) for s in seeds], axis=0
    ).tolist()
    mean_shares = {
        cls: float(
            np.mean([per_seed_metrics[s]["predicted_share"][cls] for s in seeds])
        )
        for cls in CLASSES
    }
    saturated_seeds = [s for s in seeds if per_seed_metrics[s]["saturated"]]
    delta_signs = {1 if d > 0 else (-1 if d < 0 else 0) for d in seed_delta_pp}

    # Bootstrap mean-across-seeds macro-F1 over resampled source groups.
    cm_group_stack = np.stack(
        [per_seed_metrics[s]["_group_cm"] for s in seeds], axis=0
    )
    boot_cm_per_seed = cm_group_stack[:, boot_indices].sum(axis=2)
    boot_mean_macro_f1 = _macro_f1_from_cm_batch(boot_cm_per_seed).mean(axis=0)
    f1_lo, f1_hi = np.quantile(boot_mean_macro_f1, [0.025, 0.975])

    return {
        "n_seeds": len(seeds),
        "seeds": list(seeds),
        "mean_nominal_accuracy": float(np.mean(seed_nom_acc)),
        "mean_accuracy": float(np.mean(seed_acc)),
        "mean_delta_pp": float(np.mean(seed_delta_pp)),
        "mean_macro_f1": float(np.mean(seed_macro_f1)),
        "mean_macro_auc": (
            float(np.mean([v for v in seed_macro_auc if v is not None]))
            if all(v is not None for v in seed_macro_auc)
            else None
        ),
        "mean_per_class_recall": {
            cls: float(np.mean(vals)) for cls, vals in seed_recall.items()
        },
        "mean_flip_rate_vs_nominal": float(np.mean(seed_flip)),
        "mean_predicted_share": mean_shares,
        "saturated_seeds": saturated_seeds,
        "any_seed_saturated": bool(saturated_seeds),
        "pooled_confusion_matrix": cm_total,
        "test_sample_uncertainty": {
            "method": "paired_group_bootstrap_percentile",
            "resampling_unit": "source_group",
            "n_groups": int(boot_indices.shape[1]),
            "n_boot": int(boot_indices.shape[0]),
            "conditional_on": "fixed trained models",
            "accuracy_ci95": _bootstrap_group_ci(mean_group_acc, boot_indices),
            "delta_pp_ci95": _bootstrap_group_ci(mean_group_delta_pp, boot_indices),
            "macro_f1_ci95": [float(f1_lo), float(f1_hi)],
            "group_delta_pp_sd": (
                float(mean_group_delta_pp.std(ddof=1))
                if len(mean_group_delta_pp) >= 2
                else None
            ),
            "per_class_recall_ci95": {
                cls: _bootstrap_group_ci(mean_class_group_acc[idx], boot_indices)
                for idx, cls in enumerate(CLASSES)
            },
        },
        "training_seed_variation": {
            "method": "student_t_across_seeds",
            "unit": "training_seed",
            "conditional_on": "fixed evaluation dataset and fixed training set",
            "accuracy": seed_interval(seed_acc),
            "delta_pp": seed_interval(seed_delta_pp),
            "macro_f1": seed_interval(seed_macro_f1),
            "macro_auc": seed_interval(seed_macro_auc),
            "per_class_recall": {
                cls: seed_interval(vals) for cls, vals in seed_recall.items()
            },
            "all_seeds_same_delta_sign": (
                len(delta_signs) == 1 and 0 not in delta_signs
            ),
        },
        "per_seed": {
            str(s): {
                k: v for k, v in per_seed_metrics[s].items() if not k.startswith("_")
            }
            for s in seeds
        },
    }


def _resolve_prediction_conditions(
    cnn_predictions: dict[int, dict[str, Any]],
    radial_predictions: dict[str, Any] | None,
    conditions: tuple[str, ...] | None,
) -> tuple[str, ...]:
    if conditions is not None:
        if conditions not in SUPPORTED_CONDITION_SETS:
            raise ValueError(f"Unsupported condition set: {conditions!r}")
        active = SUPPORTED_CONDITION_SETS[conditions]
    else:
        first_keys = set(next(iter(cnn_predictions.values()))["conditions"].keys())
        if first_keys == set(EXTENDED_CONDITIONS):
            active = EXTENDED_CONDITIONS
        elif first_keys == set(CONDITIONS):
            active = CONDITIONS
        else:
            raise ValueError(
                f"Unsupported prediction condition keys: {sorted(first_keys)}"
            )

    expected_keys = set(active)
    for seed, payload in sorted(cnn_predictions.items()):
        conds_map = payload.get("conditions")
        if not isinstance(conds_map, dict):
            raise ValueError(f"Seed {seed} predictions must define a 'conditions' mapping")
        actual_keys = set(conds_map.keys())
        if actual_keys != expected_keys:
            missing = sorted(expected_keys - actual_keys)
            extra = sorted(actual_keys - expected_keys)
            raise ValueError(
                f"Seed {seed} prediction conditions mismatch: missing={missing}, extra={extra}"
            )

    if radial_predictions is not None:
        rad_map = radial_predictions.get("conditions")
        if not isinstance(rad_map, dict):
            raise ValueError("Radial predictions must define a 'conditions' mapping")
        actual_rad = set(rad_map.keys())
        if actual_rad != expected_keys:
            missing = sorted(expected_keys - actual_rad)
            extra = sorted(actual_rad - expected_keys)
            raise ValueError(
                f"Radial baseline prediction conditions mismatch: missing={missing}, extra={extra}"
            )
    return active


def compute_metrics_from_predictions(
    *,
    cnn_predictions: dict[int, dict[str, Any]],
    radial_predictions: dict[str, Any] | None,
    n_groups: int,
    n_boot: int = 2000,
    bootstrap_seed: int = 0,
    conditions: tuple[str, ...] | None = None,
    model_key: str = DEFAULT_ARCHITECTURE,
) -> dict[str, Any]:
    """Compute all benchmark metrics exclusively from saved prediction payloads."""
    if not cnn_predictions:
        raise ValueError("At least one CNN seed prediction payload is required")
    if n_boot < 1:
        raise ValueError(f"n_boot must be >= 1, got {n_boot}")
    if n_groups < 1:
        raise ValueError(f"n_groups must be >= 1, got {n_groups}")

    active_conditions = _resolve_prediction_conditions(
        cnn_predictions, radial_predictions, conditions
    )
    seeds = sorted(cnn_predictions.keys())
    rng = np.random.default_rng(bootstrap_seed)
    boot_indices = rng.integers(0, n_groups, size=(n_boot, n_groups))

    cnn_conditions: dict[str, Any] = {}
    for cond in active_conditions:
        per_seed: dict[int, dict[str, Any]] = {}
        for seed in seeds:
            conds_map = cnn_predictions[seed]["conditions"]
            if cond not in conds_map or "nominal" not in conds_map:
                raise ValueError(
                    f"Seed {seed} predictions missing condition {cond!r} or 'nominal'"
                )
            per_seed[seed] = _single_model_condition_metrics(
                conds_map[cond],
                conds_map["nominal"],
                n_groups=n_groups,
                boot_indices=boot_indices,
            )
        cnn_conditions[cond] = _aggregate_cnn_condition(per_seed, seeds, boot_indices)

    radial_conditions: dict[str, Any] | None = None
    if radial_predictions is not None:
        radial_conditions = {}
        conds_map = radial_predictions["conditions"]
        for cond in active_conditions:
            if cond not in conds_map or "nominal" not in conds_map:
                raise ValueError(
                    f"Radial baseline predictions missing condition {cond!r} or 'nominal'"
                )
            m = _single_model_condition_metrics(
                conds_map[cond],
                conds_map["nominal"],
                n_groups=n_groups,
                boot_indices=boot_indices,
            )
            radial_conditions[cond] = {
                k: v for k, v in m.items() if not k.startswith("_")
            }

    return {
        "schema_version": 1,
        "artifact_type": "distribution_shift_metrics",
        "classes": list(CLASSES),
        "conditions": list(active_conditions),
        "n_groups": n_groups,
        "n_images_per_condition": n_groups * len(CLASSES),
        "total_eval_images": n_groups * len(CLASSES) * len(active_conditions),
        "bootstrap": {
            "n_boot": n_boot,
            "seed": bootstrap_seed,
            "resampling_unit": "source_group",
        },
        "uncertainty_note": (
            "test_sample_uncertainty resamples whole source groups holding trained models fixed; "
            "training_seed_variation summarizes independent training seeds holding the test set fixed. "
            "The two intervals are reported separately and must not be merged."
        ),
        model_key: cnn_conditions,
        "radial_brightness_baseline": radial_conditions,
    }


def _validate_bootstrap_record(
    boot_cfg: Any,
    *,
    source: str,
    seed_key: str,
) -> tuple[int, int]:
    """Validate recorded ``n_boot`` and seed settings from ``manifest.json`` or ``metrics.json``."""
    if not isinstance(boot_cfg, dict):
        raise ValueError(
            f"Malformed {source} bootstrap configuration: expected object, got {type(boot_cfg).__name__}"
        )
    if "n_boot" not in boot_cfg or seed_key not in boot_cfg:
        missing = [k for k in ("n_boot", seed_key) if k not in boot_cfg]
        raise ValueError(
            f"Partial {source} bootstrap configuration missing keys: {missing}"
        )
    rec_n_boot = boot_cfg["n_boot"]
    rec_seed = boot_cfg[seed_key]
    if (
        not isinstance(rec_n_boot, int)
        or isinstance(rec_n_boot, bool)
        or rec_n_boot < 1
    ):
        raise ValueError(f"Invalid {source} bootstrap.n_boot: {rec_n_boot!r}")
    if (
        not isinstance(rec_seed, int)
        or isinstance(rec_seed, bool)
        or rec_seed < 0
    ):
        raise ValueError(f"Invalid {source} bootstrap.{seed_key}: {rec_seed!r}")
    unit = boot_cfg.get("resampling_unit")
    if unit is not None and unit != "source_group":
        raise ValueError(
            f"Invalid {source} bootstrap.resampling_unit: {unit!r}"
        )
    return rec_n_boot, rec_seed


def _check_cli_bootstrap_consistency(
    n_boot: int | None,
    bootstrap_seed: int | None,
    *,
    rec_n_boot: int,
    rec_seed: int,
    source: str,
    seed_key: str,
) -> None:
    if n_boot is not None and n_boot != rec_n_boot:
        raise ValueError(
            f"Inconsistent --n-boot ({n_boot}) vs {source} bootstrap.n_boot ({rec_n_boot})"
        )
    if bootstrap_seed is not None and bootstrap_seed != rec_seed:
        raise ValueError(
            f"Inconsistent --bootstrap-seed ({bootstrap_seed}) vs "
            f"{source} bootstrap.{seed_key} ({rec_seed})"
        )


def _resolve_recalc_bootstrap(
    manifest: dict[str, Any],
    n_boot: int | None,
    bootstrap_seed: int | None,
    *,
    existing_metrics_path: Path | None = None,
) -> tuple[int, int]:
    """Resolve and validate bootstrap parameters from ``manifest.json`` or legacy ``metrics.json``."""
    if n_boot is not None and (
        not isinstance(n_boot, int) or isinstance(n_boot, bool) or n_boot < 1
    ):
        raise ValueError(f"--n-boot must be a positive integer, got {n_boot!r}")
    if bootstrap_seed is not None and (
        not isinstance(bootstrap_seed, int)
        or isinstance(bootstrap_seed, bool)
        or bootstrap_seed < 0
    ):
        raise ValueError(
            f"--bootstrap-seed must be a non-negative integer, got {bootstrap_seed!r}"
        )

    if "bootstrap" in manifest:
        rec_n_boot, rec_seed = _validate_bootstrap_record(
            manifest["bootstrap"],
            source="manifest",
            seed_key="bootstrap_seed",
        )
        _check_cli_bootstrap_consistency(
            n_boot,
            bootstrap_seed,
            rec_n_boot=rec_n_boot,
            rec_seed=rec_seed,
            source="manifest",
            seed_key="bootstrap_seed",
        )
        return rec_n_boot, rec_seed

    # Genuine legacy manifest without a 'bootstrap' key: recover from metrics.json if present.
    if existing_metrics_path is not None and existing_metrics_path.is_file():
        try:
            existing_metrics = json.loads(
                existing_metrics_path.read_text(encoding="utf-8")
            )
        except json.JSONDecodeError as exc:
            raise ValueError(
                f"Malformed existing metrics file: {existing_metrics_path}"
            ) from exc
        if not isinstance(existing_metrics, dict):
            raise ValueError(
                f"Malformed existing metrics file: expected JSON object in {existing_metrics_path}"
            )
        if "bootstrap" in existing_metrics:
            rec_n_boot, rec_seed = _validate_bootstrap_record(
                existing_metrics["bootstrap"],
                source="metrics.json",
                seed_key="seed",
            )
            _check_cli_bootstrap_consistency(
                n_boot,
                bootstrap_seed,
                rec_n_boot=rec_n_boot,
                rec_seed=rec_seed,
                source="metrics.json",
                seed_key="seed",
            )
            return rec_n_boot, rec_seed

    # Legacy manifest with no recorded bootstrap configuration anywhere: never guess defaults.
    if n_boot is None or bootstrap_seed is None:
        raise ValueError(
            "Manifest is missing recorded bootstrap settings "
            "('bootstrap.n_boot' and 'bootstrap.bootstrap_seed'); "
            "legacy manifests require both --n-boot and --bootstrap-seed explicitly."
        )
    warnings.warn(
        "Legacy manifest lacks recorded bootstrap settings; explicit overrides "
        f"(--n-boot={n_boot}, --bootstrap-seed={bootstrap_seed}) cannot be "
        "independently verified against the original run.",
        RuntimeWarning,
        stacklevel=2,
    )
    return n_boot, bootstrap_seed


def _load_validated_cnn_predictions(
    pred_dir: Path,
    manifest: dict[str, Any],
) -> dict[int, dict[str, Any]]:
    """Load ``cnn_seed*.json`` files and enforce exact correspondence with ``manifest['seeds']``."""
    manifest_seeds = manifest.get("seeds")
    if not isinstance(manifest_seeds, list) or not manifest_seeds:
        raise ValueError("Manifest 'seeds' must be a non-empty list")
    expected_seeds: list[int] = []
    for s in manifest_seeds:
        if not isinstance(s, int) or isinstance(s, bool) or s < 0:
            raise ValueError(f"Invalid seed in manifest['seeds']: {s!r}")
        if s in expected_seeds:
            raise ValueError(f"Duplicate seed {s} in manifest['seeds']")
        expected_seeds.append(s)

    pred_files = sorted(pred_dir.glob("cnn_seed*.json"))
    if not pred_files:
        raise ValueError(f"No cnn_seed*.json files found under {pred_dir}")

    cnn_predictions: dict[int, dict[str, Any]] = {}
    for p in pred_files:
        suffix = p.stem.removeprefix("cnn_seed")
        if not suffix.isdigit() or p.name != f"cnn_seed{int(suffix)}.json":
            raise ValueError(f"Malformed CNN prediction filename: {p.name}")
        filename_seed = int(suffix)
        payload = json.loads(p.read_text(encoding="utf-8"))
        payload_seed = payload.get("seed")
        if not isinstance(payload_seed, int) or isinstance(payload_seed, bool):
            raise ValueError(f"Invalid payload 'seed' in {p.name}: {payload_seed!r}")
        if payload_seed != filename_seed:
            raise ValueError(
                f"Filename/payload seed mismatch in {p.name}: "
                f"filename={filename_seed}, payload={payload_seed}"
            )
        if payload_seed in cnn_predictions:
            raise ValueError(
                f"Duplicate CNN prediction seed {payload_seed} in {p.name}"
            )
        cnn_predictions[payload_seed] = payload

    missing = sorted(set(expected_seeds) - set(cnn_predictions.keys()))
    extra = sorted(set(cnn_predictions.keys()) - set(expected_seeds))
    if missing or extra:
        raise ValueError(
            f"CNN prediction files do not match manifest['seeds']: "
            f"missing={missing}, extra={extra}"
        )
    return {s: cnn_predictions[s] for s in expected_seeds}


def _validate_prediction_checkpoint_digests(
    manifest: dict[str, Any],
    cnn_predictions: dict[int, dict[str, Any]],
    *,
    model_key: str,
    radial_predictions: dict[str, Any] | None = None,
) -> None:
    """Reject prediction payloads whose model or checkpoint_sha256 contradicts manifest.json."""
    radial_model = "radial_brightness_baseline"
    if radial_predictions is not None:
        if not isinstance(radial_predictions, dict):
            raise ValueError(
                "Malformed radial_baseline.json payload: expected dict, "
                f"got {type(radial_predictions).__name__}"
            )
        if "model" in radial_predictions and radial_predictions["model"] != radial_model:
            raise ValueError(
                "Prediction model mismatch in radial_baseline.json: "
                f"payload has {radial_predictions['model']!r}, expected {radial_model!r}"
            )

    if "checkpoints" not in manifest:
        return
    raw_ckpts = manifest["checkpoints"]
    if not isinstance(raw_ckpts, list):
        raise ValueError(
            f"Malformed manifest 'checkpoints': expected list, got {type(raw_ckpts).__name__}"
        )

    radial_matches: list[dict[str, Any]] = []
    # Validate manifest checkpoint entries once up front and index by seed for model_key.
    by_seed: dict[int, dict[str, Any]] = {}
    for rec in raw_ckpts:
        if not isinstance(rec, dict):
            raise ValueError(f"Malformed checkpoint entry in manifest: {rec!r}")
        rec_model = rec.get("model")
        if rec_model == radial_model:
            radial_matches.append(rec)
            continue
        if rec_model != model_key:
            continue
        rec_seed = rec.get("seed")
        if isinstance(rec_seed, bool):
            raise ValueError(
                f"Malformed manifest checkpoint seed for model={model_key!r}: {rec_seed!r}"
            )
        if not isinstance(rec_seed, int):
            continue
        if rec_seed in by_seed:
            raise ValueError(
                f"Duplicate manifest checkpoint entries for model={model_key!r}, "
                f"seed={rec_seed} (cnn_seed{rec_seed}.json)"
            )
        by_seed[rec_seed] = rec

    if len(radial_matches) > 1:
        raise ValueError(
            f"Duplicate manifest checkpoint entries for model={radial_model!r} "
            "(radial_baseline.json)"
        )

    for seed, payload in sorted(cnn_predictions.items()):
        filename = f"cnn_seed{seed}.json"
        if "checkpoint_sha256" not in payload:
            continue
        payload_sha = payload["checkpoint_sha256"]
        if not isinstance(payload_sha, str) or not payload_sha.strip():
            raise ValueError(
                f"Malformed checkpoint_sha256 in {filename} (seed={seed}): {payload_sha!r}"
            )

        rec = by_seed.get(seed)
        if rec is None or "sha256" not in rec:
            continue
        manifest_sha = rec["sha256"]
        if not isinstance(manifest_sha, str) or not manifest_sha.strip():
            raise ValueError(
                f"Malformed manifest checkpoint sha256 for model={model_key!r}, "
                f"seed={seed}: {manifest_sha!r}"
            )

        if payload_sha != manifest_sha:
            raise ValueError(
                f"Checkpoint digest mismatch for {filename} "
                f"(model={model_key!r}, seed={seed}): "
                f"payload has {payload_sha!r}, manifest expects {manifest_sha!r}"
            )

    if radial_predictions is None:
        return
    if "checkpoint_sha256" not in radial_predictions:
        return
    radial_payload_sha = radial_predictions["checkpoint_sha256"]
    if not isinstance(radial_payload_sha, str) or not radial_payload_sha.strip():
        raise ValueError(
            f"Malformed checkpoint_sha256 in radial_baseline.json: {radial_payload_sha!r}"
        )
    if not radial_matches or "sha256" not in radial_matches[0]:
        return
    radial_manifest_sha = radial_matches[0]["sha256"]
    if not isinstance(radial_manifest_sha, str) or not radial_manifest_sha.strip():
        raise ValueError(
            f"Malformed manifest checkpoint sha256 for model={radial_model!r}: "
            f"{radial_manifest_sha!r}"
        )
    if radial_payload_sha != radial_manifest_sha:
        raise ValueError(
            f"Checkpoint digest mismatch for radial_baseline.json "
            f"(model={radial_model!r}): "
            f"payload has {radial_payload_sha!r}, manifest expects {radial_manifest_sha!r}"
        )


def recalculate_metrics(
    out_dir: str | Path,
    *,
    n_boot: int | None = None,
    bootstrap_seed: int | None = None,
) -> dict[str, Any]:
    """Recalculate ``metrics.json`` solely from saved ``predictions/`` and ``manifest.json``."""
    out = Path(out_dir).resolve()
    manifest_path = out / "manifest.json"
    pred_dir = out / "predictions"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Missing evaluation manifest: {manifest_path}")
    if not pred_dir.is_dir():
        raise FileNotFoundError(f"Missing predictions directory: {pred_dir}")

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    n_groups = int(manifest["benchmark"]["n_groups"])
    conditions = _resolve_manifest_conditions(manifest)
    resolved_n_boot, resolved_seed = _resolve_recalc_bootstrap(
        manifest,
        n_boot,
        bootstrap_seed,
        existing_metrics_path=out / "metrics.json",
    )
    cnn_predictions = _load_validated_cnn_predictions(pred_dir, manifest)

    radial_path = pred_dir / "radial_baseline.json"
    if radial_path.is_file():
        radial_predictions = json.loads(radial_path.read_text(encoding="utf-8"))
    elif "radial_baseline" in manifest:
        raise FileNotFoundError(
            f"Missing radial baseline predictions expected by manifest: {radial_path}"
        )
    else:
        radial_predictions = None

    manifest_arch = manifest.get("architecture")
    if isinstance(manifest_arch, dict) and isinstance(manifest_arch.get("name"), str) and manifest_arch["name"]:
        model_key = manifest_arch["name"]
    elif manifest_arch is None:
        model_key = DEFAULT_ARCHITECTURE
    else:
        raise ValueError(f"Malformed manifest architecture block: {manifest_arch!r}")
    for seed, payload in cnn_predictions.items():
        rec_model = payload.get("model")
        if rec_model is not None and rec_model != model_key:
            raise ValueError(
                f"Prediction model mismatch for seed {seed}: payload has {rec_model!r}, manifest expects {model_key!r}"
            )
    _validate_prediction_checkpoint_digests(
        manifest,
        cnn_predictions,
        model_key=model_key,
        radial_predictions=radial_predictions,
    )
    metrics = compute_metrics_from_predictions(
        cnn_predictions=cnn_predictions,
        radial_predictions=radial_predictions,
        n_groups=n_groups,
        n_boot=resolved_n_boot,
        bootstrap_seed=resolved_seed,
        conditions=conditions,
        model_key=model_key,
    )
    payload_text = json.dumps(metrics, indent=2, allow_nan=False) + "\n"
    # Not tempfile: it creates files as 0600 whatever the umask, and os.replace keeps that.
    tmp_path = out / f".metrics_{uuid.uuid4().hex[:8]}.json"
    fh = open(tmp_path, "x", encoding="utf-8")  # outside the try: never remove a file we didn't create
    try:
        with fh:
            fh.write(payload_text)
        os.replace(tmp_path, out / "metrics.json")
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise
    return metrics


def _software_versions() -> dict[str, Any]:
    info: dict[str, Any] = {
        "python": platform.python_version(),
        "platform": platform.platform(),
    }
    for pkg in ("torch", "numpy", "pydantic"):
        try:
            info[pkg] = version(pkg)
        except PackageNotFoundError:
            info[pkg] = None
    try:
        import torch

        info["mps_available"] = bool(
            hasattr(torch.backends, "mps") and torch.backends.mps.is_available()
        )
        info["cuda_available"] = bool(
            hasattr(torch, "cuda") and torch.cuda.is_available()
        )
    except Exception:
        pass
    try:
        info["git_commit"] = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
        ).strip()
    except Exception:
        info["git_commit"] = "unknown"
    return info


def _expected_radial_stats(train_images: np.ndarray) -> tuple[np.ndarray, np.ndarray, int]:
    """Compute expected radial standardization statistics and bin count from training images."""
    feats = radial_brightness_features(train_images, bin_width=RADIAL_BIN_WIDTH)
    mean = feats.mean(axis=0)
    raw_std = feats.std(axis=0)
    std = np.where(raw_std > 0.0, raw_std, 1.0)
    return mean, std, int(feats.shape[1])


def _expected_cnn_stats(train_images: np.ndarray) -> tuple[float, float]:
    """Compute exact float32/float64 fallback normalization stats matching TorchTrainBackend."""
    return _normalization_stats(np.asarray(train_images, dtype=np.float32))


def _load_validated_reused_radial_checkpoint(
    src_dir: Path,
    *,
    expected_mean: np.ndarray | None = None,
    expected_std: np.ndarray | None = None,
) -> tuple[Path, dict[str, Any]]:
    """Read-only validate an existing ``radial_baseline.npz`` checkpoint."""
    src_path = (src_dir / "radial_baseline.npz").resolve()
    if not src_path.is_file():
        raise FileNotFoundError(f"Missing reused radial checkpoint: {src_path}")
    with np.load(src_path, allow_pickle=False) as data:
        required = {"weights", "mean", "std", "alpha", "bin_width", "class_names"}
        if not required.issubset(set(data.files)):
            missing = sorted(required - set(data.files))
            raise ValueError(f"Radial checkpoint missing arrays: {missing}")
        weights = np.asarray(data["weights"], dtype=np.float64)
        mean = np.asarray(data["mean"], dtype=np.float64)
        std = np.asarray(data["std"], dtype=np.float64)
        alpha = float(data["alpha"])
        bin_width = float(data["bin_width"])
        class_names = [str(c) for c in data["class_names"].tolist()]
    if class_names != list(CLASSES):
        raise ValueError(
            f"Reused radial checkpoint class_names {class_names} != {list(CLASSES)}"
        )
    if not math.isclose(alpha, RADIAL_RIDGE_ALPHA, rel_tol=1e-9, abs_tol=0.0):
        raise ValueError(f"Reused radial alpha {alpha} != {RADIAL_RIDGE_ALPHA}")
    if not math.isclose(bin_width, RADIAL_BIN_WIDTH, rel_tol=1e-9, abs_tol=0.0):
        raise ValueError(f"Reused radial bin_width {bin_width} != {RADIAL_BIN_WIDTH}")
    if not (
        np.isfinite(weights).all() and np.isfinite(mean).all() and np.isfinite(std).all()
    ):
        raise ValueError("Reused radial checkpoint contains non-finite values")
    if np.any(std <= 0.0):
        raise ValueError("Reused radial checkpoint std must be strictly positive")
    _, _, expected_n_bins = _radial_bin_map(IMAGE_SHAPE, RADIAL_BIN_WIDTH)
    if (
        mean.shape != (expected_n_bins,)
        or std.shape != (expected_n_bins,)
        or weights.shape != (expected_n_bins + 1, len(CLASSES))
    ):
        raise ValueError(
            f"Unexpected radial checkpoint shapes: weights={weights.shape}, "
            f"mean={mean.shape}, std={std.shape} (expected n_bins={expected_n_bins})"
        )
    if expected_mean is not None and not np.allclose(mean, expected_mean, rtol=1e-5, atol=1e-6):
        raise ValueError(
            f"Reused radial checkpoint mean does not match training directory: {src_path}"
        )
    if expected_std is not None and not np.allclose(std, expected_std, rtol=1e-5, atol=1e-6):
        raise ValueError(
            f"Reused radial checkpoint std does not match training directory: {src_path}"
        )
    return src_path, {
        "weights": weights,
        "mean": mean,
        "std": std,
        "alpha": alpha,
        "bin_width": bin_width,
        "num_classes": len(CLASSES),
        "n_bins": int(mean.shape[0]),
    }


def _validate_reused_cnn_checkpoint(
    src_path: Path,
    *,
    arch: ArchitectureSpec,
    cfg: TrainingConfig,
    expected_mean: float | None = None,
    expected_std: float | None = None,
) -> None:
    """Read-only validate trusted ``model.pt`` weights, architecture, class order, dropout, and stats."""
    import torch
    from dlens.tools._torch_backends import build_model

    if not src_path.is_file():
        raise FileNotFoundError(f"Missing reused CNN checkpoint: {src_path}")
    ckpt = torch.load(src_path, map_location="cpu", weights_only=True)
    if not isinstance(ckpt, dict):
        raise ValueError(f"Expected dict checkpoint in {src_path}")
    if ckpt.get("architecture") != arch.model_dump(mode="json"):
        raise ValueError(
            f"Reused checkpoint architecture mismatch in {src_path}: "
            f"{ckpt.get('architecture')} != {arch.model_dump(mode='json')}"
        )
    ckpt_classes = ckpt.get("class_names")
    if list(ckpt_classes or []) != list(CLASSES):
        raise ValueError(
            f"Reused checkpoint class_names {ckpt_classes!r} != {list(CLASSES)!r}"
        )
    if not math.isclose(float(ckpt.get("dropout", 0.0)), float(cfg.dropout), rel_tol=0.0, abs_tol=1e-12):
        raise ValueError(
            f"Reused checkpoint dropout {ckpt.get('dropout')!r} != {cfg.dropout!r}"
        )
    mean = ckpt.get("mean")
    std = ckpt.get("std")
    if mean is None or std is None:
        raise ValueError(f"Reused checkpoint missing training normalization stats: {src_path}")
    mean_arr = np.asarray(mean, dtype=np.float64)
    std_arr = np.asarray(std, dtype=np.float64)
    if not (np.isfinite(mean_arr).all() and np.isfinite(std_arr).all()) or np.any(std_arr <= 0):
        raise ValueError(f"Invalid normalization stats in reused checkpoint: {src_path}")
    if expected_mean is not None and not math.isclose(
        float(mean_arr), expected_mean, rel_tol=1e-5, abs_tol=1e-6
    ):
        raise ValueError(
            f"Reused checkpoint mean ({float(mean_arr)}) does not match training directory ({expected_mean}): {src_path}"
        )
    if expected_std is not None and not math.isclose(
        float(std_arr), expected_std, rel_tol=1e-5, abs_tol=1e-6
    ):
        raise ValueError(
            f"Reused checkpoint std ({float(std_arr)}) does not match training directory ({expected_std}): {src_path}"
        )
    state_dict = ckpt.get("state_dict")
    if not isinstance(state_dict, dict) or not state_dict:
        raise ValueError(f"Reused checkpoint missing non-empty 'state_dict': {src_path}")
    model = build_model(arch, dropout=cfg.dropout)
    model.load_state_dict(state_dict, strict=True)
    for k, v in state_dict.items():
        if torch.is_tensor(v) and v.is_floating_point() and not torch.isfinite(v).all():
            raise ValueError(f"Reused checkpoint tensor {k!r} contains non-finite values: {src_path}")


def _validate_reused_parent_manifest(
    reused_ckpt_root: Path,
    *,
    train_records: list[dict[str, Any]],
    cfg: TrainingConfig,
    seeds: list[int],
    radial_path: Path,
    cnn_paths: dict[int, Path],
    expected_arch: ArchitectureSpec | None = None,
) -> dict[str, Any]:
    """Strictly verify reused checkpoints against their co-located parent eval ``manifest.json``."""
    expected_model_name = expected_arch.name if expected_arch is not None else DEFAULT_ARCHITECTURE
    parent_manifest_path = reused_ckpt_root.parent / "manifest.json"
    if not parent_manifest_path.is_file():
        raise FileNotFoundError(
            f"Reused checkpoints require co-located parent manifest: {parent_manifest_path}"
        )
    try:
        parent_manifest = json.loads(parent_manifest_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(
            f"Malformed JSON in reused parent manifest {parent_manifest_path}: {exc}"
        ) from exc
    if not isinstance(parent_manifest, dict):
        raise ValueError(f"Expected JSON object in parent manifest: {parent_manifest_path}")
    if parent_manifest.get("artifact_type") != "distribution_shift_evaluation":
        raise ValueError(
            f"Unexpected artifact_type {parent_manifest.get('artifact_type')!r} in {parent_manifest_path}"
        )

    train_block = parent_manifest.get("train")
    parent_train = train_block.get("images") if isinstance(train_block, dict) else None
    if not isinstance(parent_train, list) or not parent_train:
        raise ValueError(
            f"Parent manifest missing non-empty train.images list: {parent_manifest_path}"
        )
    try:
        parent_pairs = [(str(r["filename"]), str(r["sha256"])) for r in parent_train]
    except (KeyError, TypeError) as exc:
        raise ValueError(
            f"Malformed train.images entries in parent manifest {parent_manifest_path}"
        ) from exc
    cur_pairs = [(r["filename"], r["sha256"]) for r in train_records]
    if parent_pairs != cur_pairs:
        raise ValueError(
            f"Reused checkpoints parent manifest training set differs from {parent_manifest_path}"
        )

    if expected_arch is not None and "architecture" in parent_manifest:
        if parent_manifest["architecture"] != expected_arch.model_dump(mode="json"):
            raise ValueError(
                f"Reused checkpoints parent architecture mismatch in {parent_manifest_path}: "
                f"{parent_manifest['architecture']} != {expected_arch.model_dump(mode='json')}"
            )

    parent_cfg = parent_manifest.get("training_config")
    if not isinstance(parent_cfg, dict):
        raise ValueError(
            f"Parent manifest missing 'training_config' dictionary: {parent_manifest_path}"
        )
    if parent_cfg != cfg.model_dump(mode="json"):
        raise ValueError(
            f"Reused checkpoints parent training_config mismatch vs --epochs={cfg.epochs}: {parent_manifest_path}"
        )

    parent_seeds = parent_manifest.get("seeds")
    if (
        not isinstance(parent_seeds, list)
        or not parent_seeds
        or any(isinstance(s, bool) or not isinstance(s, int) for s in parent_seeds)
    ):
        raise ValueError(
            f"Parent manifest missing valid integer 'seeds' list: {parent_manifest_path}"
        )
    missing_seeds = [s for s in seeds if s not in parent_seeds]
    if missing_seeds:
        raise ValueError(
            f"Requested seeds {missing_seeds} absent from parent manifest seeds {parent_seeds}"
        )

    parent_ckpts = parent_manifest.get("checkpoints")
    if not isinstance(parent_ckpts, list) or not parent_ckpts:
        raise ValueError(
            f"Parent manifest missing non-empty 'checkpoints' list: {parent_manifest_path}"
        )
    for rec in parent_ckpts:
        if (
            not isinstance(rec, dict)
            or not isinstance(rec.get("model"), str)
            or not rec.get("model")
            or not isinstance(rec.get("file"), str)
            or not rec.get("file")
            or not isinstance(rec.get("sha256"), str)
            or not rec.get("sha256")
        ):
            raise ValueError(
                f"Malformed checkpoint entry in parent manifest {parent_manifest_path}: {rec!r}"
            )

    expected_rad_file = f"checkpoints/{radial_path.name}"
    rad_matches = [
        rec for rec in parent_ckpts
        if rec["model"] == "radial_brightness_baseline"
    ]
    if len(rad_matches) != 1:
        raise ValueError(
            f"Expected unique radial_brightness_baseline checkpoint entry in {parent_manifest_path}, found {len(rad_matches)}"
        )
    if rad_matches[0]["file"] != expected_rad_file:
        raise ValueError(
            f"Radial checkpoint file mismatch in {parent_manifest_path}: {rad_matches[0]['file']!r} != {expected_rad_file!r}"
        )
    actual_rad_sha = _sha256_file(radial_path)
    if actual_rad_sha != rad_matches[0]["sha256"]:
        raise ValueError(
            f"Reused radial checkpoint SHA-256 mismatch vs {parent_manifest_path}: "
            f"{actual_rad_sha} != {rad_matches[0]['sha256']}"
        )

    for seed in seeds:
        src_pt = cnn_paths[seed]
        expected_cnn_file = f"checkpoints/{src_pt.name}"
        cnn_matches = [
            rec for rec in parent_ckpts
            if rec["model"] == expected_model_name
            and not isinstance(rec.get("seed"), bool)
            and rec.get("seed") == seed
        ]
        if len(cnn_matches) != 1:
            raise ValueError(
                f"Expected unique {expected_model_name} entry for seed {seed} in {parent_manifest_path}, found {len(cnn_matches)}"
            )
        if cnn_matches[0]["file"] != expected_cnn_file:
            raise ValueError(
                f"CNN seed {seed} file mismatch in {parent_manifest_path}: "
                f"{cnn_matches[0]['file']!r} != {expected_cnn_file!r}"
            )
        actual_cnn_sha = _sha256_file(src_pt)
        if actual_cnn_sha != cnn_matches[0]["sha256"]:
            raise ValueError(
                f"Reused CNN seed {seed} checkpoint SHA-256 mismatch vs {parent_manifest_path}: "
                f"{actual_cnn_sha} != {cnn_matches[0]['sha256']}"
            )

    return {
        "source_manifest_verified": True,
        "source_manifest_sha256": _sha256_file(parent_manifest_path),
    }


def run_evaluation(
    *,
    train_dir: str | Path,
    benchmark_dir: str | Path,
    out_dir: str | Path,
    seeds: list[int],
    epochs: int = 25,
    n_boot: int = DEFAULT_N_BOOT,
    bootstrap_seed: int = DEFAULT_BOOTSTRAP_SEED,
    expected_groups: int | None = 100,
    expected_train_per_class: int | None = 600,
    device: str | None = None,
    saliency_groups: tuple[int, ...] = SALIENCY_GROUPS,
    allow_development: bool = False,
    checkpoints_dir: str | Path | None = None,
    architecture: str = DEFAULT_ARCHITECTURE,
) -> dict[str, Any]:
    """Train or reuse selected Model I architecture + radial baseline, score active conditions, save artifacts."""
    out = destination(out_dir, allow_existing=False)
    arch = build_architecture(architecture)
    bench = load_and_verify_benchmark(
        benchmark_dir,
        expected_groups=expected_groups,
        verify_pixels=True,
        allow_development=allow_development,
    )
    active_conditions = bench["conditions"]
    train_info = load_and_verify_train_dir(
        train_dir,
        bench["all_hashes"],
        expected_per_class=expected_train_per_class,
    )

    n_groups = bench["n_groups"]
    saliency = select_saliency_samples(
        bench["manifest"],
        groups=saliency_groups,
        manifest_sha256=bench["manifest_sha256"],
    )

    arch = build_architecture(
        architecture,
        image_shape=tuple(train_info["dataset_ref"].image_shape),
        num_classes=len(CLASSES),
    )
    cfg = default_training_config(epochs=epochs)

    reused_ckpt_root: Path | None = None
    reused_radial_src: tuple[Path, dict[str, Any]] | None = None
    reused_cnn_sources: dict[int, Path] = {}
    reused_parent_prov: dict[str, Any] = {}
    train_x_preloaded: np.ndarray | None = None
    train_y_preloaded: np.ndarray | None = None
    if checkpoints_dir is not None:
        reused_ckpt_root = Path(checkpoints_dir).resolve()
        if not reused_ckpt_root.is_dir():
            raise FileNotFoundError(
                f"Reused checkpoints directory not found: {reused_ckpt_root}"
            )
        src_rad_path = (reused_ckpt_root / "radial_baseline.npz").resolve()
        if not src_rad_path.is_file():
            raise FileNotFoundError(f"Missing reused radial checkpoint: {src_rad_path}")
        src_cnn_paths = {
            seed: (reused_ckpt_root / f"{arch.name}_seed{seed}.pt").resolve()
            for seed in seeds
        }
        for seed, src_pt in src_cnn_paths.items():
            if not src_pt.is_file():
                raise FileNotFoundError(
                    f"Missing reused {arch.name} checkpoint for seed {seed}: {src_pt}"
                )
        reused_parent_prov = _validate_reused_parent_manifest(
            reused_ckpt_root,
            train_records=train_info["records"],
            cfg=cfg,
            seeds=seeds,
            radial_path=src_rad_path,
            cnn_paths=src_cnn_paths,
            expected_arch=arch,
        )
        train_x_preloaded, train_y_preloaded = _load_images_from_dir(train_info["dataset_ref"])
        exp_rad_mean, exp_rad_std, _ = _expected_radial_stats(train_x_preloaded)
        exp_cnn_mean, exp_cnn_std = _expected_cnn_stats(train_x_preloaded)
        reused_radial_src = _load_validated_reused_radial_checkpoint(
            reused_ckpt_root,
            expected_mean=exp_rad_mean,
            expected_std=exp_rad_std,
        )
        for seed in seeds:
            src_pt = src_cnn_paths[seed]
            _validate_reused_cnn_checkpoint(
                src_pt,
                arch=arch,
                cfg=cfg,
                expected_mean=exp_cnn_mean,
                expected_std=exp_cnn_std,
            )
            reused_cnn_sources[seed] = src_pt

    out.mkdir(parents=True, exist_ok=False)
    marker = out / "INCOMPLETE"
    marker.touch()

    try:
        ckpt_dir = out / "checkpoints"
        pred_dir = out / "predictions"
        ckpt_dir.mkdir()
        pred_dir.mkdir()

        # 1. Fit or reuse radial-brightness-only baseline strictly on training images.
        radial_ckpt_path = ckpt_dir / "radial_baseline.npz"
        radial_reused_from: str | None = None
        if reused_radial_src is not None:
            src_rad_path, radial_model = reused_radial_src
            shutil.copy2(src_rad_path, radial_ckpt_path)
            radial_reused_from = str(src_rad_path)
            radial_train_s = 0.0
        else:
            t0 = time.monotonic()
            train_x, train_y = _load_images_from_dir(train_info["dataset_ref"])
            radial_model = fit_radial_ridge(train_x, train_y, num_classes=len(CLASSES))
            radial_train_s = time.monotonic() - t0
            np.savez(
                radial_ckpt_path,
                weights=radial_model["weights"],
                mean=radial_model["mean"],
                std=radial_model["std"],
                alpha=np.array(radial_model["alpha"]),
                bin_width=np.array(radial_model["bin_width"]),
                class_names=np.array(CLASSES),
            )
        radial_ckpt_sha = _sha256_file(radial_ckpt_path)

        # Stage per-condition directories once inside a temporary folder so
        # TorchInferBackend evaluates identical ordered files. Symlinks avoid
        # disk bloat; images are copied only where symlinks are not permitted.
        cnn_predictions: dict[int, dict[str, Any]] = {}
        radial_ckpt_record: dict[str, Any] = {
            "model": "radial_brightness_baseline",
            "file": f"checkpoints/{radial_ckpt_path.name}",
            "sha256": radial_ckpt_sha,
            "bytes": radial_ckpt_path.stat().st_size,
            "reused": reused_radial_src is not None,
        }
        if radial_reused_from is not None:
            radial_ckpt_record["reused_from"] = radial_reused_from
        checkpoint_records: list[dict[str, Any]] = [radial_ckpt_record]

        with tempfile.TemporaryDirectory(prefix="dlens_shift_eval_") as tmp:
            stage_root = Path(tmp)
            cond_refs: dict[str, tuple[list[dict[str, Any]], DatasetRef]] = {}
            for cond in active_conditions:
                ordered_rows = _condition_ordered_rows(bench["by_key"], n_groups, cond)
                _, cond_ref = _stage_condition_dir(
                    stage_root, bench["root"], ordered_rows, cond
                )
                cond_refs[cond] = (ordered_rows, cond_ref)

            # Score radial baseline on every condition.
            radial_conds: dict[str, Any] = {}
            t_rad_inf = time.monotonic()
            for cond in active_conditions:
                ordered_rows, cond_ref = cond_refs[cond]
                eval_x, eval_y = _load_images_from_dir(cond_ref)
                preds, probs, scores = predict_radial_ridge(radial_model, eval_x)
                ir = InferResult(
                    run_id="radial",
                    num_samples=int(len(eval_y)),
                    num_classes=len(CLASSES),
                    predictions=preds.tolist(),
                    probabilities=probs.tolist(),
                    true_labels=eval_y.tolist(),
                    accuracy=float((preds == eval_y).mean()),
                    backend="numpy_radial_ridge",
                )
                payload = _condition_eval_payload(ordered_rows, ir)
                payload["scores"] = scores.tolist()
                radial_conds[cond] = payload
            radial_infer_s = time.monotonic() - t_rad_inf
            radial_payload = {
                "schema_version": 1,
                "model": "radial_brightness_baseline",
                "alpha": RADIAL_RIDGE_ALPHA,
                "bin_width": RADIAL_BIN_WIDTH,
                "checkpoint": f"checkpoints/{radial_ckpt_path.name}",
                "checkpoint_sha256": radial_ckpt_sha,
                "train_seconds": round(radial_train_s, 3),
                "infer_seconds": round(radial_infer_s, 3),
                "conditions": radial_conds,
            }
            (pred_dir / "radial_baseline.json").write_text(
                json.dumps(radial_payload, indent=2, allow_nan=False) + "\n",
                encoding="utf-8",
            )

            # 2. Train or reuse selected architecture across all seeds.
            infer_backend = TorchInferBackend(device=device)
            with tempfile.TemporaryDirectory(prefix="dlens_shift_train_") as tr_tmp:
                for seed in seeds:
                    ckpt_dest = ckpt_dir / f"{arch.name}_seed{seed}.pt"
                    if seed in reused_cnn_sources:
                        src_pt = reused_cnn_sources[seed]
                        shutil.copy2(src_pt, ckpt_dest)
                        train_s = 0.0
                        train_meta: dict[str, Any] = {
                            "reused": True,
                            "reused_from": str(src_pt),
                        }
                    else:
                        t_tr = time.monotonic()
                        train_backend = TorchTrainBackend(
                            output_root=str(Path(tr_tmp) / f"seed_{seed}"),
                            device=device,
                            seed=seed,
                        )
                        train_res = train_backend.train(
                            train_info["dataset_ref"], arch, cfg
                        )
                        train_s = time.monotonic() - t_tr
                        shutil.copy2(train_res.weights_path, ckpt_dest)
                        train_meta = {
                            "reused": False,
                            "run_id": train_res.run_id,
                            "epochs_run": train_res.epochs_run,
                            "metrics": train_res.metrics,
                        }

                    ckpt_sha = _sha256_file(ckpt_dest)
                    ckpt_rec: dict[str, Any] = {
                        "model": arch.name,
                        "seed": seed,
                        "file": f"checkpoints/{ckpt_dest.name}",
                        "sha256": ckpt_sha,
                        "bytes": ckpt_dest.stat().st_size,
                        "reused": seed in reused_cnn_sources,
                    }
                    if seed in reused_cnn_sources:
                        ckpt_rec["reused_from"] = str(reused_cnn_sources[seed])
                    checkpoint_records.append(ckpt_rec)

                    t_inf = time.monotonic()
                    cond_payloads: dict[str, Any] = {}
                    for cond in active_conditions:
                        ordered_rows, cond_ref = cond_refs[cond]
                        ir = infer_backend.infer(str(ckpt_dest), cond_ref)
                        cond_payloads[cond] = _condition_eval_payload(ordered_rows, ir)
                    infer_s = time.monotonic() - t_inf

                    seed_payload = {
                        "schema_version": 1,
                        "model": arch.name,
                        "seed": seed,
                        "architecture": arch.model_dump(mode="json"),
                        "training_config": cfg.model_dump(mode="json"),
                        "train_result": train_meta,
                        "checkpoint": f"checkpoints/{ckpt_dest.name}",
                        "checkpoint_sha256": ckpt_sha,
                        "train_seconds": round(train_s, 3),
                        "infer_seconds": round(infer_s, 3),
                        "conditions": cond_payloads,
                    }
                    (pred_dir / f"cnn_seed{seed}.json").write_text(
                        json.dumps(seed_payload, indent=2, allow_nan=False) + "\n",
                        encoding="utf-8",
                    )
                    cnn_predictions[seed] = seed_payload

        eval_manifest = {
            "schema_version": 1,
            "artifact_type": "distribution_shift_evaluation",
            "issue": 360,
            "classes": list(CLASSES),
            "conditions": list(active_conditions),
            "seeds": list(seeds),
            "bootstrap": {
                "n_boot": int(n_boot),
                "bootstrap_seed": int(bootstrap_seed),
                "resampling_unit": "source_group",
            },
            "architecture": arch.model_dump(mode="json"),
            "training_config": cfg.model_dump(mode="json"),
            "radial_baseline": {
                "bin_width": RADIAL_BIN_WIDTH,
                "ridge_alpha": RADIAL_RIDGE_ALPHA,
                "center": [(IMAGE_SHAPE[0] - 1) / 2.0, (IMAGE_SHAPE[1] - 1) / 2.0],
            },
            "software": _software_versions(),
            "script_sha256": _sha256_file(Path(__file__).resolve()),
            "train": {
                "dir": str(train_info["root"]),
                "num_samples": train_info["num_samples"],
                "counts": train_info["counts"],
                "images": train_info["records"],
            },
            "benchmark": {
                "dir": str(bench["root"]),
                "manifest_sha256": bench["manifest_sha256"],
                "n_groups": n_groups,
                "total_images": n_groups * len(CLASSES) * len(active_conditions),
                "campaign": bench["manifest"].get("campaign"),
                "namespace": bench["manifest"].get("namespace"),
                "development_run": bench["manifest"].get("campaign") == DEVELOPMENT_CAMPAIGN,
                "generator_commit": bench["manifest"].get("commit"),
                "generator_script_sha256": bench["manifest"].get("script_sha256"),
                "generator_packages": bench["manifest"].get("packages"),
            },
            "leakage_check": {
                "shared_sha256_count": 0,
                "disjoint": True,
            },
            "saliency_selection": {
                "file": "saliency_sample_selection.json",
                "groups": saliency["groups"],
                "total_images": saliency["total_images"],
                "nominal_images": saliency["nominal_images"],
            },
            "checkpoints": checkpoint_records,
            "checkpoints_reused_from": str(reused_ckpt_root) if reused_ckpt_root else None,
            "checkpoints_provenance": reused_parent_prov if reused_ckpt_root else {"source_manifest_verified": False},
        }
        (out / "saliency_sample_selection.json").write_text(
            json.dumps(saliency, indent=2, allow_nan=False) + "\n",
            encoding="utf-8",
        )
        (out / "manifest.json").write_text(
            json.dumps(eval_manifest, indent=2, allow_nan=False) + "\n",
            encoding="utf-8",
        )
        metrics = recalculate_metrics(out, n_boot=n_boot, bootstrap_seed=bootstrap_seed)
        marker.unlink()
        return metrics
    except Exception:
        raise


def _metrics_model_key(metrics: dict[str, Any]) -> str:
    if DEFAULT_ARCHITECTURE in metrics:
        return DEFAULT_ARCHITECTURE
    for name in ARCHITECTURES:
        if name in metrics:
            return name
    reserved = {
        "schema_version",
        "artifact_type",
        "classes",
        "conditions",
        "n_groups",
        "n_images_per_condition",
        "total_eval_images",
        "bootstrap",
        "uncertainty_note",
        "radial_brightness_baseline",
    }
    candidates = [k for k in metrics if k not in reserved]
    if len(candidates) == 1:
        return candidates[0]
    raise ValueError(f"Could not determine model key in metrics: {candidates!r}")


def _format_summary(metrics: dict[str, Any]) -> str:
    model_key = _metrics_model_key(metrics)
    header_label = "CNN" if model_key == DEFAULT_ARCHITECTURE else model_key
    lines = [
        f"groups={metrics['n_groups']} images/cond={metrics['n_images_per_condition']} "
        f"boot={metrics['bootstrap']['n_boot']}",
        f"condition       | {header_label:>12} | delta (pp) [95% group CI] | macro-F1 | radial acc"
        if model_key != DEFAULT_ARCHITECTURE
        else "condition       | CNN mean acc | delta (pp) [95% group CI] | macro-F1 | radial acc",
        "----------------+--------------+---------------------------+----------+-----------",
    ]
    cnn = metrics[model_key]
    rad = metrics.get("radial_brightness_baseline") or {}
    for cond in metrics["conditions"]:
        c = cnn[cond]
        ci = c["test_sample_uncertainty"]["delta_pp_ci95"]
        r_acc = rad[cond]["accuracy"] if cond in rad else float("nan")
        lines.append(
            f"{cond:<15} | {c['mean_accuracy']:>12.4f} | "
            f"{c['mean_delta_pp']:>+6.2f} [{ci[0]:>+6.2f}, {ci[1]:>+6.2f}] | "
            f"{c['mean_macro_f1']:>8.4f} | {r_acc:>9.4f}"
        )
    return "\n".join(lines)


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=lambda v: Path(v).expanduser(), help="External output directory.")
    parser.add_argument("--train-dir", type=lambda v: Path(v).expanduser(), help="Directory with nominal training images.")
    parser.add_argument("--benchmark-dir", type=lambda v: Path(v).expanduser(), help="Phase 1 generator output directory.")
    parser.add_argument("--seeds", default="0,1,2,3,4", help="Comma-separated training seeds.")
    parser.add_argument("--epochs", type=int, default=25,
                        help="epochs per training, 1 to 1000; with --checkpoints-dir, the number those models were trained with (default: %(default)s)")
    parser.add_argument(
        "--n-boot",
        type=int,
        default=None,
        help="Group-bootstrap replicates (default 2000 for runs; read from manifest on --recalculate-only).",
    )
    parser.add_argument(
        "--bootstrap-seed",
        type=int,
        default=None,
        help="Bootstrap RNG seed (default 0 for runs; read from manifest on --recalculate-only).",
    )
    parser.add_argument("--expected-groups", type=int, default=100,
                        help="only a check: stops if the benchmark does not have this many source groups (default: %(default)s)")
    parser.add_argument("--expected-train-per-class", type=int, default=600,
                        help="only a check: stops if --train-dir does not have this many images per class (default: %(default)s)")
    parser.add_argument(
        "--saliency-groups",
        default="0,50,99",
        help="Comma-separated source group indices for #426 saliency selection.",
    )
    parser.add_argument(
        "--allow-development",
        action="store_true",
        help="Allow development/smoke manifests (namespace=[360, 1]) for pilot checks.",
    )
    parser.add_argument(
        "--checkpoints-dir",
        type=lambda v: Path(v).expanduser(),
        default=None,
        help="Optional existing checkpoints directory for read-only reuse without retraining.",
    )
    parser.add_argument("--device", default=None, help="Optional torch device override (cpu|mps|cuda).")
    parser.add_argument(
        "--architecture",
        default=DEFAULT_ARCHITECTURE,
        choices=tuple(ARCHITECTURES.keys()),
        help=(
            "Model I architecture preset (#731). Default 'cnn_medium_s4' preserves "
            "existing checkpoint names and metrics.json keys identically."
        ),
    )
    parser.add_argument(
        "--recalculate-only",
        action="store_true",
        help="Rebuild metrics.json from saved predictions/ and manifest.json.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    if args.recalculate_only:
        out = destination(args.output, allow_existing=True)
        if not out.is_dir():
            raise FileNotFoundError(f"Output directory not found: {out}")
        if (out / "INCOMPLETE").exists():
            raise ValueError(f"Refusing incomplete run: {out}")
        metrics = recalculate_metrics(
            out, n_boot=args.n_boot, bootstrap_seed=args.bootstrap_seed
        )
        print(_format_summary(metrics))
        return 0

    if args.train_dir is None or args.benchmark_dir is None:
        raise SystemExit("--train-dir and --benchmark-dir are required unless --recalculate-only is set")
    seeds = parse_seeds(args.seeds)
    if any(seed >= 2**64 for seed in seeds):
        raise ValueError("--seeds requires distinct unsigned 64-bit integers")
    saliency_groups = tuple(parse_seeds(args.saliency_groups))
    if args.epochs < 1:
        raise ValueError(f"--epochs must be >= 1, got {args.epochs}")
    if args.epochs > MAX_EPOCHS:
        raise ValueError(
            f"--epochs must be <= {MAX_EPOCHS} (the TrainingConfig limit), got {args.epochs}"
        )
    if args.expected_groups < 1:
        raise ValueError(f"--expected-groups must be >= 1, got {args.expected_groups}")
    if args.expected_train_per_class < 1:
        raise ValueError(
            f"--expected-train-per-class must be >= 1, got {args.expected_train_per_class}"
        )
    check_device(args.device)

    n_boot = DEFAULT_N_BOOT if args.n_boot is None else args.n_boot
    bootstrap_seed = (
        DEFAULT_BOOTSTRAP_SEED if args.bootstrap_seed is None else args.bootstrap_seed
    )
    if n_boot < 1:
        raise ValueError(f"--n-boot must be >= 1, got {n_boot}")
    if bootstrap_seed < 0:
        raise ValueError(f"--bootstrap-seed must be >= 0, got {bootstrap_seed}")

    metrics = run_evaluation(
        train_dir=args.train_dir,
        benchmark_dir=args.benchmark_dir,
        out_dir=args.output,
        seeds=seeds,
        epochs=args.epochs,
        n_boot=n_boot,
        bootstrap_seed=bootstrap_seed,
        expected_groups=args.expected_groups,
        expected_train_per_class=args.expected_train_per_class,
        device=args.device,
        saliency_groups=saliency_groups,
        allow_development=args.allow_development,
        checkpoints_dir=args.checkpoints_dir,
        architecture=args.architecture,
    )
    print(_format_summary(metrics))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
