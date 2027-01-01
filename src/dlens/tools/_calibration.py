"""Offline classification calibration metrics, reliability bins, bootstrap CIs, and temperature scaling.

Pure NumPy + standard library implementation operating on per-sample predicted
probabilities and ground-truth class indices. No SciPy, PyTorch, or LLM calls.

Conventions
-----------
- **ECE:** 10 equal-width bins over ``[0.0, 1.0]`` with the final bin inclusive
  of ``1.0`` (top-label ECE using ``confidence = max_c p_c`` and
  ``predicted = argmax_c p_c``). Empty bins stay in the reliability table with
  ``count=0`` and ``None`` for conditional statistics.
- **Brier score:** Multiclass convention ``(1 / N) * sum_i sum_c (p_ic - y_ic)^2``,
  ranging over ``[0.0, 2.0]``.
- **Bootstrap CIs:** Local paired sample bootstrap resampling ``(probs, labels)``
  pairs with replacement using fixed bin edges. When temperature scaling is
  enabled, scalar temperature is refitted inside every bootstrap replicate.
"""

from __future__ import annotations

import json
import math
import os
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

DEFAULT_NUM_BINS = 10
DEFAULT_LOG_EPS = 1e-12
DEFAULT_BOOTSTRAP_REPLICATES = 1000
DEFAULT_SEED = 0
DEFAULT_CONFIDENCE_LEVEL = 0.95
MIN_BOOTSTRAP_SAMPLES = 10
SMALL_SAMPLE_WARNING_THRESHOLD = 30
# Reported with every bootstrap ECE interval, raw and post-scaling.
ECE_INTERVAL_NOTE = (
    "ECE intervals (raw and post-scaling) are percentile bootstraps of an upward-biased "
    "estimate and do not correct for that bias, so they can sit above the true ECE for "
    "small samples or well-calibrated models."
)
# Minimum validation sample count required to fit post-hoc scalar temperature scaling.
MIN_TEMPERATURE_FIT_SAMPLES = 20
# Tolerance in log(T) space around _LOG_TEMP_BOUNDS for reporting boundary-saturated fits.
TEMPERATURE_BOUND_LOG_TOL = 0.05
TEMPERATURE_FLAT_NLL_TOL = 1e-12
_PROB_SUM_TOL = 1e-3
_LOG_TEMP_BOUNDS = (-5.0, 5.0)
_ALLOWED_TEMPERATURE_SPLITS = frozenset({"val", "validation"})


def _is_int(value: Any) -> bool:
    return isinstance(value, (int, np.integer)) and not isinstance(value, bool)


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float, np.number)) and not isinstance(
        value, (bool, np.complexfloating)
    )


def validate_probabilities_and_labels(
    probabilities: Sequence[Sequence[float]] | np.ndarray,
    true_labels: Sequence[int] | np.ndarray,
    *,
    num_classes: int | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Validate real probabilities ``(N, K)`` and integer ground-truth labels ``(N,)``.

    NumPy probability arrays must have an integer or floating-point dtype.
    """
    try:
        raw_probs = list(probabilities) if not isinstance(probabilities, np.ndarray) else probabilities
    except TypeError as exc:
        raise ValueError("probabilities must be a 2-D sequence of numbers.") from exc

    if isinstance(raw_probs, np.ndarray):
        if raw_probs.dtype == bool or np.issubdtype(raw_probs.dtype, np.bool_):
            raise ValueError("probabilities must contain numeric values, not booleans.")
        if raw_probs.ndim != 2:
            raise ValueError(f"probabilities must be 2-D, got shape {raw_probs.shape}.")
        if raw_probs.dtype.kind not in ("i", "u", "f"):
            raise ValueError(
                f"probabilities must have an integer or floating-point dtype, got {raw_probs.dtype}."
            )
        probs = raw_probs.astype(np.float64, copy=False)
    else:
        if not raw_probs:
            raise ValueError("probabilities must contain at least one sample.")
        rows: list[list[float]] = []
        expected_cols: int | None = num_classes
        for r_idx, row in enumerate(raw_probs):
            try:
                row_seq = list(row)
            except TypeError as exc:
                raise ValueError(f"probabilities row {r_idx} must be a sequence.") from exc
            if expected_cols is None:
                expected_cols = len(row_seq)
            elif len(row_seq) != expected_cols:
                raise ValueError(
                    f"probabilities row {r_idx} has {len(row_seq)} values, expected {expected_cols}."
                )
            parsed_row: list[float] = []
            for c_idx, val in enumerate(row_seq):
                if not _is_number(val):
                    raise ValueError(
                        f"non-numeric probability {val!r} at ({r_idx}, {c_idx})."
                    )
                parsed_row.append(float(val))
            rows.append(parsed_row)
        probs = np.asarray(rows, dtype=np.float64)

    if probs.ndim != 2:
        raise ValueError(f"probabilities must be 2-D, got {probs.ndim}-D array.")
    n_samples, k_classes = probs.shape
    if n_samples < 1:
        raise ValueError(f"probabilities must have at least 1 sample, got {n_samples}.")
    if k_classes < 1:
        raise ValueError(f"probabilities must have at least 1 class column, got {k_classes}.")
    if num_classes is not None and k_classes != num_classes:
        raise ValueError(
            f"probabilities has {k_classes} classes, expected {num_classes}."
        )

    if not np.isfinite(probs).all():
        bad_row = int(np.flatnonzero(~np.isfinite(probs).all(axis=1))[0])
        raise ValueError(f"probabilities contains non-finite values (first bad row: {bad_row}).")
    if (probs < 0.0).any() or (probs > 1.0).any():
        raise ValueError("probabilities must lie within [0.0, 1.0].")

    row_sums = probs.sum(axis=1)
    bad_sum_mask = ~np.isclose(row_sums, 1.0, rtol=0.0, atol=_PROB_SUM_TOL)
    if bad_sum_mask.any():
        bad_row = int(np.flatnonzero(bad_sum_mask)[0])
        raise ValueError(
            f"probabilities row {bad_row} sums to {row_sums[bad_row]:.6f}, expected ~1.0."
        )

    raw_labels = list(true_labels) if not isinstance(true_labels, np.ndarray) else true_labels
    if isinstance(raw_labels, np.ndarray):
        if raw_labels.dtype == bool or np.issubdtype(raw_labels.dtype, np.bool_):
            raise ValueError("true_labels must contain integer indices, not booleans.")
        if raw_labels.ndim != 1:
            raise ValueError(f"true_labels must be 1-D, got shape {raw_labels.shape}.")
        if not np.issubdtype(raw_labels.dtype, np.integer):
            raise ValueError(f"true_labels must have integer dtype, got {raw_labels.dtype}.")
        labels = raw_labels.astype(np.int64, copy=False)
    else:
        parsed_labels: list[int] = []
        for idx, val in enumerate(raw_labels):
            if not _is_int(val):
                raise ValueError(f"true_labels[{idx}] must be an integer, got {val!r}.")
            parsed_labels.append(int(val))
        labels = np.asarray(parsed_labels, dtype=np.int64)

    if labels.shape != (n_samples,):
        raise ValueError(
            f"true_labels length ({labels.shape[0]}) does not match num_samples ({n_samples})."
        )
    invalid_labels = (labels < 0) | (labels >= k_classes)
    if invalid_labels.any():
        raise ValueError(
            f"true_labels contains class indices outside [0, {k_classes}): "
            f"{labels[invalid_labels].tolist()}"
        )

    return probs, labels


def validate_probabilities_payload(payload: Mapping[str, Any]) -> dict[str, Any]:
    """Validate a saved probabilities JSON payload (schema v1 or v2) and extract normalized data."""
    if not isinstance(payload, Mapping):
        raise ValueError("Probability artifact root must be a JSON object.")

    schema_version = payload.get("schema_version")
    if not _is_int(schema_version) or int(schema_version) not in (1, 2):
        raise ValueError(
            f"Unsupported schema_version {schema_version!r}; expected 1 or 2."
        )
    schema_version_int = int(schema_version)

    dataset = payload.get("dataset")
    if not isinstance(dataset, Mapping):
        raise ValueError("Probability artifact missing 'dataset' object.")

    class_names_raw = dataset.get("class_names")
    if not isinstance(class_names_raw, Sequence) or isinstance(class_names_raw, (str, bytes)):
        raise ValueError("dataset.class_names must be a non-empty list of strings.")
    class_names: list[str] = []
    for idx, name in enumerate(class_names_raw):
        if not isinstance(name, str) or not name.strip():
            raise ValueError(f"dataset.class_names[{idx}] must be a non-empty string.")
        class_names.append(name)
    if not class_names:
        raise ValueError("dataset.class_names must not be empty.")
    if len(set(class_names)) != len(class_names):
        raise ValueError(f"dataset.class_names must be distinct: {class_names!r}.")

    declared_k = dataset.get("num_classes")
    if declared_k is not None:
        if not _is_int(declared_k) or int(declared_k) != len(class_names):
            raise ValueError(
                f"dataset.num_classes ({declared_k!r}) does not match "
                f"len(dataset.class_names) ({len(class_names)})."
            )

    class_to_index = dataset.get("class_to_index")
    if class_to_index is not None:
        expected_map = {name: idx for idx, name in enumerate(class_names)}
        if not isinstance(class_to_index, Mapping) or dict(class_to_index) != expected_map:
            raise ValueError(
                "dataset.class_to_index is inconsistent with dataset.class_names."
            )

    split = dataset.get("split")
    if split is not None and (not isinstance(split, str) or not split.strip()):
        raise ValueError("dataset.split must be a non-empty string when provided.")

    raw_probs = payload.get("probabilities")
    if raw_probs is None:
        raise ValueError("Probability artifact missing 'probabilities'.")
    raw_labels = payload.get("true_labels")
    if raw_labels is None:
        raise ValueError("Probability artifact missing 'true_labels'.")

    probs, labels = validate_probabilities_and_labels(
        raw_probs,
        raw_labels,
        num_classes=len(class_names),
    )
    n_samples = probs.shape[0]
    k_classes = probs.shape[1]

    declared_n = dataset.get("num_samples")
    if declared_n is not None:
        if not _is_int(declared_n) or int(declared_n) != n_samples:
            raise ValueError(
                f"dataset.num_samples ({declared_n!r}) does not match "
                f"probability row count ({n_samples})."
            )

    if "predictions" in payload and payload["predictions"] is not None:
        raw_preds = payload["predictions"]
        if not isinstance(raw_preds, Sequence) or isinstance(raw_preds, (str, bytes)):
            raise ValueError("predictions must be a list of class indices when provided.")
        if len(raw_preds) != n_samples:
            raise ValueError(
                f"predictions length ({len(raw_preds)}) does not match num_samples ({n_samples})."
            )
        for idx, pred in enumerate(raw_preds):
            if not _is_int(pred) or int(pred) < 0 or int(pred) >= k_classes:
                raise ValueError(
                    f"predictions[{idx}]={pred!r} is outside [0, {k_classes})."
                )
        # Every writer saves an argmax of the same rows, so a saved class below its
        # row's maximum means the rows got out of order. Ties are a valid prediction.
        for idx, pred in enumerate(raw_preds):
            pred_prob = float(probs[idx, int(pred)])
            max_prob = float(probs[idx].max())
            if pred_prob < max_prob:
                raise ValueError(
                    f"predictions[{idx}]={int(pred)} ({class_names[int(pred)]!r}) has "
                    f"probability {pred_prob!r}, below the row maximum {max_prob!r}; "
                    "predictions must match the probability rows."
                )

    if "sample_indices" in payload and payload["sample_indices"] is not None:
        raw_indices = payload["sample_indices"]
        if not isinstance(raw_indices, Sequence) or isinstance(raw_indices, (str, bytes)):
            raise ValueError("sample_indices must be a list of integers when provided.")
        if len(raw_indices) != n_samples:
            raise ValueError(
                f"sample_indices length ({len(raw_indices)}) does not match num_samples ({n_samples})."
            )
        for idx, val in enumerate(raw_indices):
            if not _is_int(val):
                raise ValueError(f"sample_indices[{idx}] must be an integer, got {val!r}.")

    raw_filenames = payload.get("sample_filenames")
    sample_filenames: list[str] | None = None
    if schema_version_int == 2:
        if raw_filenames is None:
            raise ValueError(
                "Schema v2 probability artifact requires 'sample_filenames'."
            )
    if raw_filenames is not None:
        if not isinstance(raw_filenames, Sequence) or isinstance(raw_filenames, (str, bytes)):
            raise ValueError("sample_filenames must be a list of non-empty strings.")
        if len(raw_filenames) != n_samples:
            raise ValueError(
                f"sample_filenames length ({len(raw_filenames)}) does not match "
                f"num_samples ({n_samples})."
            )
        longer_prefixes = [
            tuple(
                os.path.normcase(f"{other}_")
                for other in class_names
                if os.path.normcase(other).startswith(os.path.normcase(f"{cls_name}_"))
            )
            for cls_name in class_names
        ]
        seen_names: dict[str, int] = {}
        parsed_names: list[str] = []
        for idx, name in enumerate(raw_filenames):
            if (
                not isinstance(name, str)
                or not name.strip()
                or os.path.basename(name) != name
                or "/" in name
                or "\\" in name
            ):
                raise ValueError(
                    f"sample_filenames[{idx}] must be a non-empty basename, got {name!r}."
                )
            if name in seen_names:
                raise ValueError(
                    f"sample_filenames must be distinct: duplicate {name!r} "
                    f"at indices {seen_names[name]} and {idx}."
                )
            seen_names[name] = idx
            label_idx = int(labels[idx])
            expected_prefix = f"{class_names[label_idx]}_"
            if not name.startswith(expected_prefix):
                raise ValueError(
                    f"sample_filenames[{idx}]={name!r} does not match true_labels[{idx}]="
                    f"{label_idx} (expected prefix {expected_prefix!r})."
                )
            if longer_prefixes[label_idx] and os.path.normcase(name).startswith(
                longer_prefixes[label_idx]
            ):
                raise ValueError(
                    f"sample_filenames[{idx}]={name!r} matches a longer class prefix "
                    f"and cannot belong to true_labels[{idx}]={label_idx} "
                    f"({class_names[label_idx]!r})."
                )
            parsed_names.append(name)
        sample_filenames = parsed_names

    run_metadata = payload.get("run_metadata")
    if run_metadata is not None and not isinstance(run_metadata, Mapping):
        raise ValueError("run_metadata must be a JSON object when provided.")

    return {
        "schema_version": schema_version_int,
        "dataset": dict(dataset),
        "run_metadata": dict(run_metadata) if run_metadata is not None else {},
        "class_names": class_names,
        "split": split,
        "probabilities": probs,
        "true_labels": labels,
        "sample_filenames": sample_filenames,
    }


def load_probabilities_artifact(path: str | Path) -> dict[str, Any]:
    """Read and validate a ``*_probabilities.json`` file from disk."""
    file_path = Path(path)
    try:
        raw_text = file_path.read_text(encoding="utf-8")
        payload = json.loads(raw_text)
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid JSON in probability artifact {file_path}: {exc}") from exc
    return validate_probabilities_payload(payload)


def compute_reliability_diagram(
    probabilities: Sequence[Sequence[float]] | np.ndarray,
    true_labels: Sequence[int] | np.ndarray,
    *,
    num_bins: int = DEFAULT_NUM_BINS,
) -> dict[str, Any]:
    """Compute top-label reliability diagram bins and Expected Calibration Error (ECE).

    Always returns all ``num_bins`` equal-width bins over ``[0.0, 1.0]``.
    Values equal to ``1.0`` belong to the final bin. Empty bins have ``count=0``
    and ``None`` for conditional statistics.
    """
    if not _is_int(num_bins) or int(num_bins) < 1:
        raise ValueError(f"num_bins must be a positive integer, got {num_bins!r}.")
    n_bins = int(num_bins)

    probs, labels = validate_probabilities_and_labels(probabilities, true_labels)
    n_samples = probs.shape[0]
    confidences = probs.max(axis=1)
    pred_classes = probs.argmax(axis=1)
    correct = (pred_classes == labels).astype(np.float64)

    edges = [i / n_bins for i in range(n_bins + 1)]
    bins: list[dict[str, Any]] = []
    ece = 0.0

    for b_idx in range(n_bins):
        lower = edges[b_idx]
        upper = edges[b_idx + 1]
        if b_idx < n_bins - 1:
            mask = (confidences >= lower) & (confidences < upper)
        else:
            mask = (confidences >= lower) & (confidences <= upper)

        count = int(mask.sum())
        fraction = float(count / n_samples)
        if count == 0:
            mean_conf: float | None = None
            acc: float | None = None
            abs_gap: float | None = None
        else:
            mean_conf = float(confidences[mask].mean())
            acc = float(correct[mask].mean())
            abs_gap = float(abs(acc - mean_conf))
            ece += fraction * abs_gap

        bins.append(
            {
                "bin_index": b_idx,
                "lower": float(lower),
                "upper": float(upper),
                "count": count,
                "fraction": fraction,
                "mean_confidence": mean_conf,
                "accuracy": acc,
                "abs_gap": abs_gap,
            }
        )

    return {
        "metric_type": "top_label_ece",
        "num_bins": n_bins,
        "binning": "fixed_uniform_0_to_1_inclusive_upper",
        "bin_edges": [float(e) for e in edges],
        "ece": float(ece),
        "accuracy": float(correct.mean()),
        "mean_confidence": float(confidences.mean()),
        "bins": bins,
    }


def compute_ece(
    probabilities: Sequence[Sequence[float]] | np.ndarray,
    true_labels: Sequence[int] | np.ndarray,
    *,
    num_bins: int = DEFAULT_NUM_BINS,
) -> float:
    """Compute top-label 10-bin Expected Calibration Error (ECE)."""
    return float(
        compute_reliability_diagram(probabilities, true_labels, num_bins=num_bins)["ece"]
    )


def compute_multiclass_brier(
    probabilities: Sequence[Sequence[float]] | np.ndarray,
    true_labels: Sequence[int] | np.ndarray,
) -> float:
    """Compute multiclass Brier score: ``mean_i sum_c (p_ic - y_ic)^2``."""
    probs, labels = validate_probabilities_and_labels(probabilities, true_labels)
    n_samples = probs.shape[0]
    one_hot = np.zeros_like(probs, dtype=np.float64)
    one_hot[np.arange(n_samples), labels] = 1.0
    per_sample = np.sum((probs - one_hot) ** 2, axis=1)
    return float(np.mean(per_sample))


def compute_nll(
    probabilities: Sequence[Sequence[float]] | np.ndarray,
    true_labels: Sequence[int] | np.ndarray,
    *,
    log_eps: float = DEFAULT_LOG_EPS,
) -> float:
    """Compute negative log-likelihood with documented probability floor ``log_eps``."""
    if not _is_number(log_eps) or not math.isfinite(float(log_eps)) or not (0.0 < float(log_eps) < 1.0):
        raise ValueError(f"log_eps must lie strictly in (0, 1), got {log_eps!r}.")
    probs, labels = validate_probabilities_and_labels(probabilities, true_labels)
    n_samples = probs.shape[0]
    true_probs = np.clip(probs[np.arange(n_samples), labels], float(log_eps), 1.0)
    return float(-np.mean(np.log(true_probs)))


def _compute_core_metrics(
    probs: np.ndarray,
    labels: np.ndarray,
    *,
    num_bins: int = DEFAULT_NUM_BINS,
    log_eps: float = DEFAULT_LOG_EPS,
) -> dict[str, Any]:
    """Compute deterministic calibration summary on pre-validated arrays."""
    rel = compute_reliability_diagram(probs, labels, num_bins=num_bins)
    brier = compute_multiclass_brier(probs, labels)
    nll = compute_nll(probs, labels, log_eps=log_eps)
    return {
        "ece": rel["ece"],
        "brier": brier,
        "nll": nll,
        "accuracy": rel["accuracy"],
        "mean_confidence": rel["mean_confidence"],
        "reliability": rel,
    }


def _logits_from_probabilities(probs: np.ndarray, log_eps: float) -> np.ndarray:
    """Recover centered log-probabilities using documented floor ``log_eps``."""
    floored = np.clip(probs, log_eps, None)
    logits = np.log(floored)
    return logits - logits.max(axis=1, keepdims=True)


def _softmax_and_nll_from_logits(
    logits: np.ndarray,
    labels: np.ndarray,
    temperature: float,
) -> tuple[np.ndarray, float]:
    """Apply scalar temperature scaling stably and compute scaled NLL."""
    scaled = logits / temperature
    scaled_shifted = scaled - scaled.max(axis=1, keepdims=True)
    log_denom = np.log(np.sum(np.exp(scaled_shifted), axis=1, keepdims=True))
    log_probs = scaled_shifted - log_denom
    n_samples = logits.shape[0]
    nll = float(-np.mean(log_probs[np.arange(n_samples), labels]))
    scaled_probs = np.exp(log_probs)
    # Re-normalize defensively for exact sum-to-1 within float precision.
    scaled_probs = scaled_probs / scaled_probs.sum(axis=1, keepdims=True)
    scaled_probs = np.clip(scaled_probs, 0.0, 1.0)
    return scaled_probs, nll


def _optimize_temperature_from_logits(
    logits: np.ndarray,
    labels: np.ndarray,
    *,
    log_temp_bounds: tuple[float, float] = _LOG_TEMP_BOUNDS,
) -> float:
    """Find scalar ``T > 0`` minimizing NLL over ``log(T)`` via grid + golden-section search."""
    lo_u, hi_u = float(log_temp_bounds[0]), float(log_temp_bounds[1])
    grid_u = np.linspace(lo_u, hi_u, 41, dtype=np.float64)

    def _obj(u: float) -> float:
        t = math.exp(u)
        _, nll = _softmax_and_nll_from_logits(logits, labels, t)
        return nll

    grid_vals = [_obj(float(u)) for u in grid_u]
    best_idx = int(np.argmin(grid_vals))
    a = float(grid_u[max(0, best_idx - 1)])
    b = float(grid_u[min(len(grid_u) - 1, best_idx + 1)])

    inv_phi = (math.sqrt(5.0) - 1.0) / 2.0  # 0.6180339887...
    c = b - inv_phi * (b - a)
    d = a + inv_phi * (b - a)
    fc = _obj(c)
    fd = _obj(d)

    for _ in range(55):
        if abs(b - a) <= 1e-11:
            break
        if fc < fd:
            b, d, fd = d, c, fc
            c = b - inv_phi * (b - a)
            fc = _obj(c)
        else:
            a, c, fc = c, d, fd
            d = a + inv_phi * (b - a)
            fd = _obj(d)

    best_u = 0.5 * (a + b)
    best_nll = _obj(best_u)
    lo_nll = _obj(lo_u)
    if lo_nll <= best_nll:
        best_u, best_nll = lo_u, lo_nll
    hi_nll = _obj(hi_u)
    if hi_nll < best_nll:
        best_u, best_nll = hi_u, hi_nll
    nll_at_one = _obj(0.0)
    if best_nll >= nll_at_one:
        return 1.0
    return float(math.exp(best_u))


def _temperature_boundary_status(
    temperature: float,
    *,
    log_temp_bounds: tuple[float, float] = _LOG_TEMP_BOUNDS,
    log_tol: float = TEMPERATURE_BOUND_LOG_TOL,
) -> tuple[str | None, list[dict[str, Any]]]:
    """Detect if fitted ``temperature`` reached or approached optimization bounds in log-space."""
    lo_u, hi_u = float(log_temp_bounds[0]), float(log_temp_bounds[1])
    log_t = math.log(temperature)
    if log_t - lo_u <= log_tol:
        return "lower", [
            {
                "code": "temperature_lower_bound",
                "bound": "lower",
                "log_temperature": float(log_t),
                "bound_value": lo_u,
                "tolerance": float(log_tol),
                "message": (
                    f"Fitted temperature T={temperature:.6g} (log_T={log_t:.4f}) reached or approached "
                    f"the lower optimization bound log_T={lo_u:.4f}; data may be separable or near-perfectly "
                    "classified, making post-hoc temperature scaling ill-conditioned."
                ),
            }
        ]
    if hi_u - log_t <= log_tol:
        return "upper", [
            {
                "code": "temperature_upper_bound",
                "bound": "upper",
                "log_temperature": float(log_t),
                "bound_value": hi_u,
                "tolerance": float(log_tol),
                "message": (
                    f"Fitted temperature T={temperature:.6g} (log_T={log_t:.4f}) reached or approached "
                    f"the upper optimization bound log_T={hi_u:.4f}; predictions are severely miscalibrated "
                    "toward uniform probabilities."
                ),
            }
        ]
    return None, []


def _temperature_loss_is_flat(logits: np.ndarray, labels: np.ndarray) -> bool:
    # Probe the objective, since equal class probabilities can differ by a rounding bit.
    losses = [
        _softmax_and_nll_from_logits(logits, labels, math.exp(u))[1]
        for u in (*_LOG_TEMP_BOUNDS, 0.0)
    ]
    return max(losses) - min(losses) < TEMPERATURE_FLAT_NLL_TOL


def fit_temperature_scaling(
    probabilities: Sequence[Sequence[float]] | np.ndarray,
    true_labels: Sequence[int] | np.ndarray,
    *,
    split: str | None = None,
    require_validation_split: bool = True,
    log_eps: float = DEFAULT_LOG_EPS,
    num_bins: int = DEFAULT_NUM_BINS,
    _pre_metrics: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Fit post-hoc scalar temperature ``T > 0`` minimizing validation NLL.

    When ``require_validation_split=True``, refuses splits other than
    ``"val"`` / ``"validation"`` to prevent fitting temperature on training or
    test splits. When sample count is below ``MIN_TEMPERATURE_FIT_SAMPLES``,
    returns ``available=False`` with ``temperature=None`` rather than emitting an
    unreliable estimate.
    """
    if require_validation_split:
        normalized_split = split.strip().lower() if isinstance(split, str) else ""
        if normalized_split not in _ALLOWED_TEMPERATURE_SPLITS:
            raise ValueError(
                "Temperature scaling may only be fitted on a validation split "
                f"('validation' or 'val'); got split={split!r}."
            )

    probs, labels = validate_probabilities_and_labels(probabilities, true_labels)
    if not _is_number(log_eps) or not math.isfinite(float(log_eps)) or not (0.0 < float(log_eps) < 1.0):
        raise ValueError(f"log_eps must lie strictly in (0, 1), got {log_eps!r}.")
    eps = float(log_eps)

    pre = (
        _pre_metrics
        if _pre_metrics is not None
        else _compute_core_metrics(probs, labels, num_bins=num_bins, log_eps=eps)
    )
    pre_payload = {
        "nll": pre["nll"],
        "ece": pre["ece"],
        "brier": pre["brier"],
        "accuracy": pre["accuracy"],
        "mean_confidence": pre["mean_confidence"],
        "reliability_diagram": pre["reliability"],
    }

    n_samples = probs.shape[0]
    if n_samples < MIN_TEMPERATURE_FIT_SAMPLES:
        reason = (
            f"Sample count ({n_samples}) is below MIN_TEMPERATURE_FIT_SAMPLES "
            f"({MIN_TEMPERATURE_FIT_SAMPLES}); omitting temperature scaling to avoid "
            "unreliable parameter estimates."
        )
        return {
            "enabled": True,
            "available": False,
            "method": "scalar_temperature_scaling",
            "split_verified": split,
            "log_floor_eps": eps,
            "min_samples": MIN_TEMPERATURE_FIT_SAMPLES,
            "reason": reason,
            "temperature": None,
            "log_temperature": None,
            "log_temperature_bounds": [float(_LOG_TEMP_BOUNDS[0]), float(_LOG_TEMP_BOUNDS[1])],
            "boundary_log_tolerance": float(TEMPERATURE_BOUND_LOG_TOL),
            "boundary_hit": None,
            "warnings": [
                {
                    "code": "insufficient_samples",
                    "bound": None,
                    "sample_count": int(n_samples),
                    "min_samples": MIN_TEMPERATURE_FIT_SAMPLES,
                    "message": reason,
                }
            ],
            "in_sample": True,
            "in_sample_diagnostic_only": True,
            "caveat": (
                "Temperature scaling requires at least MIN_TEMPERATURE_FIT_SAMPLES validation samples "
                "and is evaluated in-sample when fitted."
            ),
            "pre_scaling": pre_payload,
            "post_scaling": None,
            "_scaled_probabilities": None,
        }

    logits = _logits_from_probabilities(probs, eps)
    if _temperature_loss_is_flat(logits, labels):
        temperature = 1.0
        scaled_probs = probs.copy()
        boundary_hit = None
        warnings_list = [{
            "code": "temperature_unidentifiable",
            "bound": None,
            "log_temperature": 0.0,
            "bound_value": None,
            "tolerance": TEMPERATURE_FLAT_NLL_TOL,
            "message": (
                "Temperature is not identifiable because validation NLL is flat "
                "across the search range. Keeping T=1 and the original probabilities."
            ),
        }]
    else:
        temperature = _optimize_temperature_from_logits(logits, labels)
        scaled_probs, scaled_nll = _softmax_and_nll_from_logits(logits, labels, temperature)
        if scaled_nll > pre["nll"]:
            # Clipping exact zeros can make the scaled NLL worse even at T=1.
            temperature = 1.0
            scaled_probs = probs.copy()
        boundary_hit, warnings_list = _temperature_boundary_status(temperature)

    post = _compute_core_metrics(scaled_probs, labels, num_bins=num_bins, log_eps=eps)

    return {
        "enabled": True,
        "available": True,
        "method": "scalar_temperature_scaling",
        "split_verified": split,
        "log_floor_eps": eps,
        "min_samples": MIN_TEMPERATURE_FIT_SAMPLES,
        "temperature": float(temperature),
        "log_temperature": float(math.log(temperature)),
        "log_temperature_bounds": [float(_LOG_TEMP_BOUNDS[0]), float(_LOG_TEMP_BOUNDS[1])],
        "boundary_log_tolerance": float(TEMPERATURE_BOUND_LOG_TOL),
        "boundary_hit": boundary_hit,
        "warnings": warnings_list,
        "in_sample": True,
        "in_sample_diagnostic_only": True,
        "caveat": (
            "Temperature scaling was fitted and evaluated on the same validation split; "
            "post-scaling metrics are in-sample diagnostics and should be verified on a "
            "separate held-out split."
        ),
        "pre_scaling": pre_payload,
        "post_scaling": {
            "nll": post["nll"],
            "ece": post["ece"],
            "brier": post["brier"],
            "accuracy": post["accuracy"],
            "mean_confidence": post["mean_confidence"],
            "reliability_diagram": post["reliability"],
        },
        "_scaled_probabilities": scaled_probs,
    }


def _ci_field_name(confidence_level: float) -> str:
    pct = round(confidence_level * 100.0, 6)
    if abs(pct - round(pct)) < 1e-6:
        return f"ci{int(round(pct))}"
    return f"ci{pct:g}"


def _percentile_ci(values: np.ndarray, confidence_level: float) -> list[float]:
    alpha = 1.0 - confidence_level
    lo = float(np.quantile(values, alpha / 2.0))
    hi = float(np.quantile(values, 1.0 - alpha / 2.0))
    return [lo, hi]


def bootstrap_calibration_intervals(
    probabilities: Sequence[Sequence[float]] | np.ndarray,
    true_labels: Sequence[int] | np.ndarray,
    *,
    n_replicates: int = DEFAULT_BOOTSTRAP_REPLICATES,
    seed: int = DEFAULT_SEED,
    confidence_level: float = DEFAULT_CONFIDENCE_LEVEL,
    num_bins: int = DEFAULT_NUM_BINS,
    log_eps: float = DEFAULT_LOG_EPS,
    refit_temperature: bool = False,
    _base_metrics: dict[str, Any] | None = None,
    _full_temperature_fit: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Compute paired sample bootstrap percentile CIs locally (fixed bin edges).

    Returns ``available=False`` with ``ci95=None`` (or ``ci<level>=None``) when
    ``n_samples < MIN_BOOTSTRAP_SAMPLES`` or ``n_replicates == 0`` instead of
    emitting misleading bounds. When ``refit_temperature=True``, post-scaling
    bootstrap intervals are explicitly marked ``in_sample=True``. A flat full-sample
    NLL leaves the identity estimates in place but disables post-scaling intervals.

    The ECE intervals, raw and post-scaling, are percentile bootstraps of an
    upward-biased estimate and do not correct for that bias, so they can sit above
    the true ECE for small samples or well-calibrated models. Available results say
    so in ``ece_note``.
    """
    if not _is_int(n_replicates) or int(n_replicates) < 0:
        raise ValueError(
            f"n_replicates must be a non-negative integer, got {n_replicates!r}."
        )
    if not _is_int(seed) or int(seed) < 0:
        raise ValueError(f"seed must be a non-negative integer, got {seed!r}.")
    if not _is_number(confidence_level) or not (0.0 < float(confidence_level) < 1.0):
        raise ValueError(
            f"confidence_level must lie strictly in (0, 1), got {confidence_level!r}."
        )

    probs, labels = validate_probabilities_and_labels(probabilities, true_labels)
    n_samples = probs.shape[0]
    reps = int(n_replicates)
    conf_level = float(confidence_level)
    ci_key = _ci_field_name(conf_level)

    base = (
        _base_metrics
        if _base_metrics is not None
        else _compute_core_metrics(probs, labels, num_bins=num_bins, log_eps=log_eps)
    )

    def _get_full_ts() -> Mapping[str, Any]:
        if _full_temperature_fit is not None:
            return _full_temperature_fit
        return fit_temperature_scaling(
            probs,
            labels,
            require_validation_split=False,
            log_eps=log_eps,
            num_bins=num_bins,
            _pre_metrics=base,
        )

    def _unavailable_post_scaling(ts_full: Mapping[str, Any], *, reason: str | None = None) -> dict[str, Any]:
        if not ts_full.get("available", True):
            return {
                "available": False,
                "in_sample": True,
                "in_sample_diagnostic_only": True,
                "refitted_per_replicate": False,
                "reason": reason or ts_full.get("reason"),
                "temperature": {"estimate": None, ci_key: None},
                "ece": {"estimate": None, ci_key: None},
                "brier": {"estimate": None, ci_key: None},
                "nll": {"estimate": None, ci_key: None},
                "accuracy": {"estimate": None, ci_key: None},
            }
        post = ts_full["post_scaling"]
        return {
            "available": False,
            "in_sample": True,
            "in_sample_diagnostic_only": True,
            "refitted_per_replicate": False,
            "reason": reason,
            "temperature": {"estimate": ts_full["temperature"], ci_key: None},
            "ece": {"estimate": post["ece"], ci_key: None},
            "brier": {"estimate": post["brier"], ci_key: None},
            "nll": {"estimate": post["nll"], ci_key: None},
            "accuracy": {"estimate": post["accuracy"], ci_key: None},
        }

    def _unavailable(reason: str) -> dict[str, Any]:
        out: dict[str, Any] = {
            "method": "paired_sample_bootstrap",
            "confidence_level": conf_level,
            "ci_key": ci_key,
            "n_replicates": reps,
            "seed": int(seed),
            "available": False,
            "reason": reason,
            "ece": {"estimate": base["ece"], ci_key: None},
            "brier": {"estimate": base["brier"], ci_key: None},
            "nll": {"estimate": base["nll"], ci_key: None},
            "accuracy": {"estimate": base["accuracy"], ci_key: None},
        }
        if refit_temperature:
            ts_full = _get_full_ts()
            out["post_scaling"] = _unavailable_post_scaling(ts_full, reason=reason)
        return out

    if reps == 0:
        return _unavailable("Bootstrap uncertainty intervals disabled (n_replicates=0).")
    if n_samples < MIN_BOOTSTRAP_SAMPLES:
        return _unavailable(
            f"Sample count ({n_samples}) is below MIN_BOOTSTRAP_SAMPLES ({MIN_BOOTSTRAP_SAMPLES}); "
            "omitting percentile bootstrap intervals to avoid misleading bounds."
        )

    ts_full = _get_full_ts() if refit_temperature else None
    flat_reason = None
    if ts_full is not None:
        flat_reason = next(
            (w["message"] for w in ts_full["warnings"] if w["code"] == "temperature_unidentifiable"),
            None,
        )
    can_refit_temp = ts_full is not None and ts_full["available"] and flat_reason is None

    rng = np.random.default_rng(int(seed))
    ece_reps = np.empty(reps, dtype=np.float64)
    brier_reps = np.empty(reps, dtype=np.float64)
    nll_reps = np.empty(reps, dtype=np.float64)
    acc_reps = np.empty(reps, dtype=np.float64)

    if can_refit_temp:
        post_ece_reps = np.empty(reps, dtype=np.float64)
        post_brier_reps = np.empty(reps, dtype=np.float64)
        post_nll_reps = np.empty(reps, dtype=np.float64)
        post_acc_reps = np.empty(reps, dtype=np.float64)
        temp_reps = np.empty(reps, dtype=np.float64)
        logits = _logits_from_probabilities(probs, float(log_eps))

    for r in range(reps):
        idx = rng.integers(0, n_samples, size=n_samples)
        p_b = probs[idx]
        y_b = labels[idx]
        m = _compute_core_metrics(p_b, y_b, num_bins=num_bins, log_eps=log_eps)
        ece_reps[r] = m["ece"]
        brier_reps[r] = m["brier"]
        nll_reps[r] = m["nll"]
        acc_reps[r] = m["accuracy"]

        if can_refit_temp:
            l_b = logits[idx]
            if _temperature_loss_is_flat(l_b, y_b):
                t_b = 1.0
                scaled_p_b = p_b
            else:
                t_b = _optimize_temperature_from_logits(l_b, y_b)
                scaled_p_b, scaled_nll_b = _softmax_and_nll_from_logits(l_b, y_b, t_b)
                if scaled_nll_b > m["nll"]:
                    t_b = 1.0
                    scaled_p_b = p_b
            post_m = _compute_core_metrics(scaled_p_b, y_b, num_bins=num_bins, log_eps=log_eps)
            temp_reps[r] = t_b
            post_ece_reps[r] = post_m["ece"]
            post_brier_reps[r] = post_m["brier"]
            post_nll_reps[r] = post_m["nll"]
            post_acc_reps[r] = post_m["accuracy"]

    warning: str | None = None
    if n_samples < SMALL_SAMPLE_WARNING_THRESHOLD:
        warning = (
            f"Small sample size (n={n_samples} < {SMALL_SAMPLE_WARNING_THRESHOLD}); "
            "percentile bootstrap intervals may have finite-sample discretization error."
        )

    result: dict[str, Any] = {
        "method": "paired_sample_bootstrap",
        "confidence_level": conf_level,
        "ci_key": ci_key,
        "n_replicates": reps,
        "seed": int(seed),
        "available": True,
        "ece_note": ECE_INTERVAL_NOTE,
        "ece": {
            "estimate": base["ece"],
            ci_key: _percentile_ci(ece_reps, conf_level),
        },
        "brier": {
            "estimate": base["brier"],
            ci_key: _percentile_ci(brier_reps, conf_level),
        },
        "nll": {
            "estimate": base["nll"],
            ci_key: _percentile_ci(nll_reps, conf_level),
        },
        "accuracy": {
            "estimate": base["accuracy"],
            ci_key: _percentile_ci(acc_reps, conf_level),
        },
    }
    if warning is not None:
        result["warning"] = warning

    if ts_full is not None:
        if not can_refit_temp:
            result["post_scaling"] = _unavailable_post_scaling(ts_full, reason=flat_reason)
        else:
            post_full = ts_full["post_scaling"]
            result["post_scaling"] = {
                "available": True,
                "in_sample": True,
                "in_sample_diagnostic_only": True,
                "refitted_per_replicate": True,
                "caveat": ts_full.get("caveat"),
                "temperature": {
                    "estimate": ts_full["temperature"],
                    ci_key: _percentile_ci(temp_reps, conf_level),
                },
                "ece": {
                    "estimate": post_full["ece"],
                    ci_key: _percentile_ci(post_ece_reps, conf_level),
                },
                "brier": {
                    "estimate": post_full["brier"],
                    ci_key: _percentile_ci(post_brier_reps, conf_level),
                },
                "nll": {
                    "estimate": post_full["nll"],
                    ci_key: _percentile_ci(post_nll_reps, conf_level),
                },
                "accuracy": {
                    "estimate": post_full["accuracy"],
                    ci_key: _percentile_ci(post_acc_reps, conf_level),
                },
            }

    return result


def build_calibration_report(
    artifact: Mapping[str, Any],
    *,
    source_path: str | Path | None = None,
    fit_temperature: bool = False,
    bootstrap_replicates: int = DEFAULT_BOOTSTRAP_REPLICATES,
    seed: int = DEFAULT_SEED,
    confidence_level: float = DEFAULT_CONFIDENCE_LEVEL,
    num_bins: int = DEFAULT_NUM_BINS,
    log_eps: float = DEFAULT_LOG_EPS,
) -> dict[str, Any]:
    """Build a complete, JSON-safe calibration report from a validated artifact payload."""
    validated = validate_probabilities_payload(artifact)
    probs = validated["probabilities"]
    labels = validated["true_labels"]
    n_samples, k_classes = probs.shape

    core = _compute_core_metrics(probs, labels, num_bins=num_bins, log_eps=log_eps)

    ts_raw: dict[str, Any] | None = None
    if fit_temperature:
        ts_raw = fit_temperature_scaling(
            probs,
            labels,
            split=validated["split"],
            require_validation_split=True,
            log_eps=log_eps,
            num_bins=num_bins,
            _pre_metrics=core,
        )
        temperature_section = {k: v for k, v in ts_raw.items() if k != "_scaled_probabilities"}
    else:
        temperature_section = {"enabled": False}

    bootstrap_section = bootstrap_calibration_intervals(
        probs,
        labels,
        n_replicates=bootstrap_replicates,
        seed=seed,
        confidence_level=confidence_level,
        num_bins=num_bins,
        log_eps=log_eps,
        refit_temperature=fit_temperature,
        _base_metrics=core,
        _full_temperature_fit=ts_raw,
    )

    provenance: dict[str, Any] = {
        "source_schema_version": validated["schema_version"],
        "run_metadata": validated["run_metadata"],
        "dataset": validated["dataset"],
    }
    if source_path is not None:
        provenance["source_probabilities_json"] = str(source_path)
    if validated["sample_filenames"] is not None:
        provenance["sample_filenames"] = list(validated["sample_filenames"])

    return {
        "report_type": "calibration",
        "schema_version": 1,
        "provenance": provenance,
        "summary": {
            "num_samples": n_samples,
            "num_classes": k_classes,
            "accuracy": core["accuracy"],
            "mean_confidence": core["mean_confidence"],
            "nll": core["nll"],
            "brier_score": core["brier"],
            "brier_formula": "mean_i sum_c (p_ic - y_ic)^2",
            "ece": core["ece"],
            "ece_definition": "top_label_ece",
            "num_bins": core["reliability"]["num_bins"],
            "binning": core["reliability"]["binning"],
            "log_floor_eps": float(log_eps),
        },
        "reliability_diagram": core["reliability"],
        "bootstrap": bootstrap_section,
        "temperature_scaling": temperature_section,
    }
