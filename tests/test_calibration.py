"""Offline synthetic tests for dlens.tools._calibration."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest

from dlens.tools._calibration import (
    DEFAULT_NUM_BINS,
    MIN_BOOTSTRAP_SAMPLES,
    SMALL_SAMPLE_WARNING_THRESHOLD,
    bootstrap_calibration_intervals,
    build_calibration_report,
    compute_ece,
    compute_multiclass_brier,
    compute_nll,
    compute_reliability_diagram,
    fit_temperature_scaling,
    load_probabilities_artifact,
    validate_probabilities_payload,
)


def _make_synthetic_dataset(
    n_samples: int = 80,
    *,
    num_classes: int = 3,
    seed: int = 7,
    temperature_mismatch: float = 1.0,
) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    labels = rng.integers(0, num_classes, size=n_samples)
    logits = rng.normal(0.0, 0.8, size=(n_samples, num_classes))
    logits[np.arange(n_samples), labels] += 1.6
    scaled = logits * temperature_mismatch
    scaled -= scaled.max(axis=1, keepdims=True)
    probs = np.exp(scaled)
    probs /= probs.sum(axis=1, keepdims=True)
    return probs, labels


def _artifact_payload(
    probs: np.ndarray,
    labels: np.ndarray,
    *,
    schema_version: int = 2,
    split: str = "validation",
    class_names: list[str] | None = None,
    include_filenames: bool = True,
) -> dict:
    n_samples, k_classes = probs.shape
    names = class_names or [f"class_{i}" for i in range(k_classes)]
    payload: dict = {
        "schema_version": schema_version,
        "run_metadata": {
            "training_run_id": "train_001",
            "inference_run_id": "infer_001",
            "inference_backend": "torch",
            "model": "stub-model",
        },
        "dataset": {
            "split": split,
            "num_samples": n_samples,
            "num_classes": k_classes,
            "class_names": names,
            "class_to_index": {name: idx for idx, name in enumerate(names)},
            "image_shape": [32, 32],
        },
        "sample_indices": list(range(n_samples)),
        "probabilities": probs.tolist(),
        "predictions": probs.argmax(axis=1).tolist(),
        "true_labels": labels.tolist(),
    }
    if include_filenames:
        payload["sample_filenames"] = [f"sample_{i:03d}.npy" for i in range(n_samples)]
    return payload


def test_reliability_diagram_and_ece_exact_boundaries_and_empty_bins():
    # Sample 0: conf=0.55 (bin 5 [0.5, 0.6)), pred=0 == true=0 (correct=1)
    # Sample 1: conf=0.55 (bin 5 [0.5, 0.6)), pred=0 != true=1 (correct=0)
    # Sample 2: conf=1.00 (bin 9 [0.9, 1.0]), pred=2 == true=2 (correct=1) -> final bin inclusive of 1.0
    # Sample 3: conf=0.40 (bin 4 [0.4, 0.5)), pred=1 == true=1 (correct=1)
    probs = [
        [0.55, 0.30, 0.15],
        [0.55, 0.35, 0.10],
        [0.00, 0.00, 1.00],
        [0.30, 0.40, 0.30],
    ]
    labels = [0, 1, 2, 1]

    rel = compute_reliability_diagram(probs, labels)
    assert rel["metric_type"] == "top_label_ece"
    assert rel["num_bins"] == DEFAULT_NUM_BINS == 10
    assert len(rel["bins"]) == 10
    assert sum(b["count"] for b in rel["bins"]) == 4
    assert math.isclose(sum(b["fraction"] for b in rel["bins"]), 1.0, rel_tol=0.0, abs_tol=1e-12)

    # Empty bins keep count=0 and null statistics
    empty_bin = rel["bins"][0]
    assert empty_bin["count"] == 0
    assert empty_bin["fraction"] == 0.0
    assert empty_bin["mean_confidence"] is None
    assert empty_bin["accuracy"] is None
    assert empty_bin["abs_gap"] is None

    # Bin 4: conf=0.40, acc=1.0, gap=0.60, weight=1/4
    b4 = rel["bins"][4]
    assert b4["lower"] == 0.4 and b4["upper"] == 0.5
    assert b4["count"] == 1
    assert math.isclose(b4["mean_confidence"], 0.40, abs_tol=1e-12)
    assert math.isclose(b4["accuracy"], 1.0, abs_tol=1e-12)
    assert math.isclose(b4["abs_gap"], 0.60, abs_tol=1e-12)

    # Bin 5: conf=0.55, acc=0.5, gap=0.05, weight=2/4
    b5 = rel["bins"][5]
    assert b5["count"] == 2
    assert math.isclose(b5["mean_confidence"], 0.55, abs_tol=1e-12)
    assert math.isclose(b5["accuracy"], 0.50, abs_tol=1e-12)
    assert math.isclose(b5["abs_gap"], 0.05, abs_tol=1e-12)

    # Bin 9: 1.0 included in final bin, gap=0.0
    b9 = rel["bins"][9]
    assert b9["lower"] == 0.9 and b9["upper"] == 1.0
    assert b9["count"] == 1
    assert math.isclose(b9["mean_confidence"], 1.0, abs_tol=1e-12)
    assert math.isclose(b9["accuracy"], 1.0, abs_tol=1e-12)
    assert math.isclose(b9["abs_gap"], 0.0, abs_tol=1e-12)

    expected_ece = (1 / 4) * 0.60 + (2 / 4) * 0.05 + (1 / 4) * 0.0
    assert math.isclose(rel["ece"], expected_ece, abs_tol=1e-12)
    assert math.isclose(compute_ece(probs, labels), expected_ece, abs_tol=1e-12)


@pytest.mark.parametrize("num_classes", [2, 3, 4])
def test_multiclass_brier_matches_sum_over_classes_mean_over_samples(num_classes: int):
    probs, labels = _make_synthetic_dataset(25, num_classes=num_classes, seed=num_classes)
    manual = 0.0
    for i in range(len(labels)):
        row_sq = 0.0
        for c in range(num_classes):
            target = 1.0 if c == labels[i] else 0.0
            row_sq += (probs[i, c] - target) ** 2
        manual += row_sq
    manual /= len(labels)

    brier = compute_multiclass_brier(probs, labels)
    assert math.isclose(brier, manual, abs_tol=1e-12)

    # Completely confident wrong prediction gives Brier = 2.0 (confirms no division by K)
    worst_probs = np.zeros((1, num_classes))
    worst_probs[0, 1] = 1.0
    assert math.isclose(compute_multiclass_brier(worst_probs, [0]), 2.0, abs_tol=1e-12)


def test_compute_nll_matches_manual():
    probs = np.array([[0.8, 0.2], [0.25, 0.75], [0.5, 0.5]])
    labels = np.array([0, 0, 1])
    expected = -(math.log(0.8) + math.log(0.25) + math.log(0.5)) / 3.0
    assert math.isclose(compute_nll(probs, labels), expected, abs_tol=1e-12)


def test_bootstrap_intervals_reproducible_and_small_n_guarded():
    probs, labels = _make_synthetic_dataset(60, seed=19)
    b1 = bootstrap_calibration_intervals(probs, labels, n_replicates=200, seed=0)
    b2 = bootstrap_calibration_intervals(probs, labels, n_replicates=200, seed=0)
    assert b1 == b2
    assert b1["available"] is True
    assert "warning" not in b1
    for metric in ("ece", "brier", "nll", "accuracy"):
        lo, hi = b1[metric]["ci95"]
        assert lo <= hi
        assert math.isfinite(lo) and math.isfinite(hi)

    # Tiny / single-sample / sub-threshold N must return unavailable instead of silent bounds
    for small_n in (1, 4, MIN_BOOTSTRAP_SAMPLES - 1):
        small_res = bootstrap_calibration_intervals(
            probs[:small_n], labels[:small_n], n_replicates=100, seed=0
        )
        assert small_res["available"] is False
        assert "MIN_BOOTSTRAP_SAMPLES" in small_res["reason"]
        for metric in ("ece", "brier", "nll", "accuracy"):
            assert small_res[metric]["ci95"] is None

    # Medium-small N (between MIN_BOOTSTRAP_SAMPLES and SMALL_SAMPLE_WARNING_THRESHOLD) emits explicit warning
    mid_n = SMALL_SAMPLE_WARNING_THRESHOLD - 5
    mid_res = bootstrap_calibration_intervals(
        probs[:mid_n], labels[:mid_n], n_replicates=100, seed=0
    )
    assert mid_res["available"] is True
    assert "warning" in mid_res

    # Disabled bootstrap (n_replicates=0)
    zero_res = bootstrap_calibration_intervals(probs, labels, n_replicates=0, seed=0)
    assert zero_res["available"] is False
    assert zero_res["ece"]["ci95"] is None


@pytest.mark.parametrize("mismatch", [3.0, 0.3])
def test_temperature_scaling_reduces_nll_and_refits_inside_bootstrap(mismatch: float):
    probs, labels = _make_synthetic_dataset(120, seed=11, temperature_mismatch=mismatch)
    ts = fit_temperature_scaling(probs, labels, split="validation")

    assert ts["enabled"] is True
    assert ts["in_sample_diagnostic_only"] is True
    assert "in-sample" in ts["caveat"]
    assert ts["post_scaling"]["nll"] <= ts["pre_scaling"]["nll"] + 1e-12
    assert ts["post_scaling"]["nll"] < ts["pre_scaling"]["nll"]
    if mismatch > 1.0:
        assert ts["temperature"] > 1.0
    else:
        assert ts["temperature"] < 1.0

    scaled = ts["_scaled_probabilities"]
    assert np.allclose(scaled.sum(axis=1), 1.0, atol=1e-9)
    assert np.all((scaled >= 0.0) & (scaled <= 1.0))

    boot = bootstrap_calibration_intervals(
        probs, labels, n_replicates=40, seed=3, refit_temperature=True
    )
    assert boot["available"] is True
    assert boot["post_scaling"]["refitted_per_replicate"] is True
    t_lo, t_hi = boot["post_scaling"]["temperature"]["ci95"]
    assert t_lo < t_hi


@pytest.mark.parametrize("bad_split", ["test", "train", "holdout", "", None])
def test_temperature_scaling_refuses_non_validation_splits(bad_split: str | None):
    probs, labels = _make_synthetic_dataset(40, seed=5)
    with pytest.raises(ValueError, match="validation split"):
        fit_temperature_scaling(probs, labels, split=bad_split)


def _collect_dict_keys(obj: object) -> set[str]:
    keys: set[str] = set()
    if isinstance(obj, dict):
        for k, v in obj.items():
            keys.add(k)
            keys.update(_collect_dict_keys(v))
    elif isinstance(obj, list):
        for item in obj:
            keys.update(_collect_dict_keys(item))
    return keys


def test_schema_v1_and_v2_validation_and_report_excludes_probability_matrix(tmp_path: Path):
    probs, labels = _make_synthetic_dataset(40, seed=2)

    # Schema v1 without sample_filenames -> valid, sample_filenames omitted from provenance
    v1 = _artifact_payload(probs, labels, schema_version=1, include_filenames=False)
    v1_path = tmp_path / "v1_probabilities.json"
    v1_path.write_text(json.dumps(v1), encoding="utf-8")
    loaded_v1 = load_probabilities_artifact(v1_path)
    assert loaded_v1["schema_version"] == 1
    assert loaded_v1["sample_filenames"] is None
    report_v1 = build_calibration_report(v1, source_path=v1_path, bootstrap_replicates=50)
    assert "sample_filenames" not in report_v1["provenance"]
    assert "probabilities" not in _collect_dict_keys(report_v1)
    assert "predictions" not in _collect_dict_keys(report_v1)
    assert "true_labels" not in _collect_dict_keys(report_v1)

    # Schema v2 with sample_filenames -> retained in provenance
    v2 = _artifact_payload(probs, labels, schema_version=2, include_filenames=True)
    report_v2 = build_calibration_report(v2, bootstrap_replicates=50)
    assert report_v2["provenance"]["sample_filenames"] == v2["sample_filenames"]
    # Round-trips cleanly with allow_nan=False
    serialized = json.dumps(report_v2, allow_nan=False)
    assert '"ece"' in serialized

    # Schema v2 missing sample_filenames -> rejected
    v2_missing = _artifact_payload(probs, labels, schema_version=2, include_filenames=False)
    with pytest.raises(ValueError, match="Schema v2.*sample_filenames"):
        validate_probabilities_payload(v2_missing)

    # Schema v2 mismatched sample_filenames length -> rejected
    v2_short = _artifact_payload(probs, labels, schema_version=2, include_filenames=True)
    v2_short["sample_filenames"] = v2_short["sample_filenames"][:-1]
    with pytest.raises(ValueError, match="sample_filenames length"):
        validate_probabilities_payload(v2_short)


@pytest.mark.parametrize(
    ("mutator", "err_match"),
    [
        (lambda p: p.update({"schema_version": 3}), "Unsupported schema_version"),
        (lambda p: p.update({"schema_version": True}), "Unsupported schema_version"),
        (lambda p: p["probabilities"][0].__setitem__(0, float("nan")), "non-finite"),
        (lambda p: p["probabilities"][0].__setitem__(0, -0.2), r"\[0\.0, 1\.0\]"),
        (lambda p: p.__setitem__("probabilities", [[0.6, 0.6, 0.0]] * 10), "sums to"),
        (lambda p: p["probabilities"][0].pop(), "expected 3"),
        (lambda p: p.update({"true_labels": [0, 1]}), "does not match num_samples"),
        (lambda p: p["true_labels"].__setitem__(0, 9), "outside"),
        (lambda p: p.pop("dataset"), "missing 'dataset'"),
    ],
)
def test_validation_rejects_malformed_artifacts(mutator, err_match: str):
    probs, labels = _make_synthetic_dataset(10, num_classes=3, seed=4)
    payload = _artifact_payload(probs, labels, schema_version=2)
    mutator(payload)
    with pytest.raises(ValueError, match=err_match):
        validate_probabilities_payload(payload)
