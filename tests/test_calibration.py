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
    MIN_TEMPERATURE_FIT_SAMPLES,
    SMALL_SAMPLE_WARNING_THRESHOLD,
    TEMPERATURE_BOUND_LOG_TOL,
    _temperature_boundary_status,
    bootstrap_calibration_intervals,
    build_calibration_report,
    compute_ece,
    compute_multiclass_brier,
    compute_nll,
    compute_reliability_diagram,
    fit_temperature_scaling,
    load_probabilities_artifact,
    validate_probabilities_and_labels,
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
        payload["sample_filenames"] = [
            f"{names[int(labels[i])]}_{i:03d}.npy" for i in range(n_samples)
        ]
    return payload


@pytest.mark.parametrize(
    "probs",
    [
        np.array([[0.7 + 0.3j, 0.3 - 0.3j]], dtype=np.complex128),
        np.array([[0.7 + 0.3j, 0.3 - 0.3j]], dtype=np.complex64),
        np.array([[0.7, 0.3]], dtype=np.complex128),
        np.array([["0.7", "0.3"]]),
        np.array([[b"0.7", b"0.3"]]),
        np.array([["0.7", "0.3"]], dtype=object),
        np.array([[True, False]]),
    ],
    ids=["complex128", "complex64", "zero-imaginary", "str", "bytes", "object", "bool"],
)
def test_probability_arrays_reject_non_real_dtypes(probs):
    # Casting first would turn each of these rows into a valid distribution.
    with pytest.raises(ValueError, match="probabilities"):
        validate_probabilities_and_labels(probs, [0])


def test_probability_list_rejects_numpy_complex_scalars():
    probs = [[np.complex128(0.7 + 0.3j), np.complex128(0.3 - 0.3j)]]
    with pytest.raises(ValueError, match="non-numeric probability"):
        validate_probabilities_and_labels(probs, [0])


@pytest.mark.parametrize(
    "probs",
    [
        np.array([[0.7, 0.3]], dtype=np.float32),
        np.array([[0.7, 0.3]], dtype=np.float64),
        np.array([[1, 0]], dtype=np.int64),
    ],
    ids=["float32", "float64", "integer-one-hot"],
)
def test_probability_arrays_preserve_real_values(probs):
    validated, labels = validate_probabilities_and_labels(probs, [0])
    assert validated.dtype == np.float64
    np.testing.assert_array_equal(validated, probs)
    np.testing.assert_array_equal(labels, [0])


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


def test_reliability_diagram_assigns_confidences_around_two_thirds():
    boundary = 2 / 3
    confidences = [math.nextafter(boundary, 0.0), boundary, math.nextafter(boundary, 1.0)]

    reports = [
        compute_reliability_diagram([[confidence, 1 - confidence]], [0], num_bins=3)
        for confidence in confidences
    ]

    assert [[b["count"] for b in rel["bins"]] for rel in reports] == [[0, 1, 0], [0, 0, 1], [0, 0, 1]]
    for rel in reports:
        assert rel["bin_edges"] == [0.0, 1 / 3, boundary, 1.0]
        assert rel["bins"][1]["upper"] == rel["bins"][2]["lower"] == boundary


def test_reliability_diagram_ece_for_samples_on_opposite_sides_of_boundary():
    confidence = math.nextafter(2 / 3, 1.0)
    rel = compute_reliability_diagram([[0.6, 0.4], [confidence, 1 - confidence]], [1, 0], num_bins=3)

    assert [b["count"] for b in rel["bins"]] == [0, 1, 1]
    # The two singleton bins have accuracies of 0 and 1 and equal weights.
    expected_ece = (abs(0 - 0.6) + abs(1 - confidence)) / 2
    assert rel["ece"] == pytest.approx(expected_ece, rel=0.0, abs=1e-12)


@pytest.mark.parametrize("num_bins", [3, 6, 7, 15])
def test_reliability_diagram_assigns_internal_edges_to_their_own_bins(num_bins: int):
    for k in range(1, num_bins):
        confidence = k / num_bins
        # Spread the remainder so the requested confidence is the top probability.
        remainder = (num_bins - k) / (num_bins * (num_bins - 1))
        probabilities = [[confidence] + [remainder] * (num_bins - 1)]
        rel = compute_reliability_diagram(probabilities, [0], num_bins=num_bins)
        assert rel["bins"][k]["count"] == 1, (num_bins, k)


def test_reliability_diagram_preserves_default_bin_edges():
    rel = compute_reliability_diagram([[0.6, 0.4], [0.7, 0.3]], [0, 0])

    assert rel["bin_edges"] == [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
    assert [b["count"] for b in rel["bins"]] == [0, 0, 0, 0, 0, 0, 1, 1, 0, 0]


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
    assert boot["post_scaling"]["in_sample"] is True
    assert boot["post_scaling"]["refitted_per_replicate"] is True
    t_lo, t_hi = boot["post_scaling"]["temperature"]["ci95"]
    assert t_lo < t_hi
    assert ts["boundary_hit"] is None
    assert ts["warnings"] == []


def test_paired_bootstrap_invariant_fails_if_unpaired():
    # Every sample is perfectly correlated with its own label:
    # first 6 are [0.9, 0.1] with label 0; next 6 are [0.1, 0.9] with label 1.
    # Under paired resampling, every replicate preserves accuracy=1.0, ece=0.1, brier=0.02.
    # Under independent resampling of probs and labels, accuracy drops ~0.5 and breaks these bounds.
    probs = np.array([[0.9, 0.1]] * 6 + [[0.1, 0.9]] * 6)
    labels = np.array([0] * 6 + [1] * 6)
    boot = bootstrap_calibration_intervals(probs, labels, n_replicates=80, seed=0)
    assert boot["available"] is True
    assert boot["accuracy"]["ci95"] == pytest.approx([1.0, 1.0], abs=1e-12)
    assert boot["ece"]["ci95"] == pytest.approx([0.1, 0.1], abs=1e-12)
    assert boot["brier"]["ci95"] == pytest.approx([0.02, 0.02], abs=1e-12)
    expected_nll = -math.log(0.9)
    assert boot["nll"]["ci95"] == pytest.approx([expected_nll, expected_nll], abs=1e-12)


def test_paired_bootstrap_known_answer_and_seed_sensitivity():
    # Heterogeneous dataset where sample-level accuracy/loss differs cleanly across the two halves:
    # - Indices 0..5: probs=[0.8, 0.2], label=0 -> acc=1.0, brier=0.08, nll=-log(0.8)
    # - Indices 6..11: probs=[0.7, 0.3], label=1 -> acc=0.0, brier=0.98, nll=-log(0.3)
    probs = np.array([[0.8, 0.2]] * 6 + [[0.7, 0.3]] * 6)
    labels = np.array([0] * 6 + [1] * 6)
    n_samples = len(labels)
    seed = 42
    reps = 15

    # Compute exact reference quantiles independently from np.random.default_rng(seed)
    rng = np.random.default_rng(seed)
    ref_brier = []
    ref_acc = []
    ref_nll = []
    ref_ece = []
    for _ in range(reps):
        idx = rng.integers(0, n_samples, size=n_samples)
        p_b = probs[idx]
        y_b = labels[idx]
        correct = (p_b.argmax(axis=1) == y_b).astype(float)
        ref_acc.append(float(correct.mean()))
        ref_brier.append(float(compute_multiclass_brier(p_b, y_b)))
        ref_nll.append(float(compute_nll(p_b, y_b)))
        ref_ece.append(float(compute_ece(p_b, y_b)))

    boot = bootstrap_calibration_intervals(probs, labels, n_replicates=reps, seed=seed)
    assert boot["accuracy"]["ci95"] == pytest.approx(np.quantile(ref_acc, [0.025, 0.975]).tolist(), abs=1e-12)
    assert boot["brier"]["ci95"] == pytest.approx(np.quantile(ref_brier, [0.025, 0.975]).tolist(), abs=1e-12)
    assert boot["nll"]["ci95"] == pytest.approx(np.quantile(ref_nll, [0.025, 0.975]).tolist(), abs=1e-12)
    assert boot["ece"]["ci95"] == pytest.approx(np.quantile(ref_ece, [0.025, 0.975]).tolist(), abs=1e-12)

    # Distinct seeds must change CI bounds deterministically beyond rounding noise
    boot_s0 = bootstrap_calibration_intervals(probs, labels, n_replicates=40, seed=0)
    boot_s5 = bootstrap_calibration_intervals(probs, labels, n_replicates=40, seed=5)
    assert boot_s0["brier"]["ci95"] != pytest.approx(boot_s5["brier"]["ci95"], abs=1e-4)


def test_bootstrap_confidence_level_derives_ci_key():
    probs, labels = _make_synthetic_dataset(50, seed=21)
    boot90 = bootstrap_calibration_intervals(probs, labels, n_replicates=60, seed=0, confidence_level=0.90)
    assert boot90["confidence_level"] == 0.90
    assert boot90["ci_key"] == "ci90"
    assert "ci90" in boot90["ece"]
    assert "ci95" not in boot90["ece"]


def test_temperature_scaling_minimum_sample_guard():
    probs, labels = _make_synthetic_dataset(MIN_TEMPERATURE_FIT_SAMPLES - 1, seed=8)
    ts = fit_temperature_scaling(probs, labels, split="validation")
    assert ts["enabled"] is True
    assert ts["available"] is False
    assert ts["temperature"] is None
    assert ts["post_scaling"] is None
    assert "MIN_TEMPERATURE_FIT_SAMPLES" in ts["reason"]
    assert ts["warnings"][0]["code"] == "insufficient_samples"

    # Bootstrap with refit_temperature=True must not produce a post-scaling temperature estimate below threshold
    boot = bootstrap_calibration_intervals(probs, labels, n_replicates=20, seed=0, refit_temperature=True)
    assert boot["available"] is True  # MIN_BOOTSTRAP_SAMPLES (10) <= n < MIN_TEMPERATURE_FIT_SAMPLES (20)
    assert boot["post_scaling"]["available"] is False
    assert boot["post_scaling"]["in_sample"] is True
    assert boot["post_scaling"]["temperature"]["estimate"] is None
    assert boot["post_scaling"]["temperature"]["ci95"] is None


def test_temperature_scaling_detects_lower_and_upper_bound_fits():
    # Lower bound: perfectly classified dataset with finite confidence drives T -> lower bound
    n = 36
    labels = np.array([i % 3 for i in range(n)])
    perfect_probs = np.full((n, 3), 0.05)
    perfect_probs[np.arange(n), labels] = 0.90
    payload_low = _artifact_payload(perfect_probs, labels, schema_version=2, split="validation")
    report_low = build_calibration_report(payload_low, fit_temperature=True, bootstrap_replicates=20, seed=1)
    serialized_low = json.loads(json.dumps(report_low, allow_nan=False))

    ts_low = serialized_low["temperature_scaling"]
    assert ts_low["available"] is True
    assert ts_low["boundary_hit"] == "lower"
    assert len(ts_low["warnings"]) == 1
    assert ts_low["warnings"][0]["code"] == "temperature_lower_bound"
    assert ts_low["warnings"][0]["bound"] == "lower"
    assert serialized_low["bootstrap"]["post_scaling"]["in_sample"] is True

    # Upper bound: confidently wrong predictions push T -> upper bound (softening toward uniform)
    wrong_labels = (labels + 1) % 3
    wrong_probs = np.full((n, 3), 0.02)
    wrong_probs[np.arange(n), wrong_labels] = 0.96
    ts_high = fit_temperature_scaling(wrong_probs, labels, split="validation")
    assert ts_high["available"] is True
    assert ts_high["boundary_hit"] == "upper"
    assert len(ts_high["warnings"]) == 1
    assert ts_high["warnings"][0]["code"] == "temperature_upper_bound"
    assert ts_high["warnings"][0]["bound"] == "upper"

    # Proximity detection works near the bound even without exact equality
    near_low_temp = math.exp(-5.0 + TEMPERATURE_BOUND_LOG_TOL * 0.5)
    bound_l, warns_l = _temperature_boundary_status(near_low_temp)
    assert bound_l == "lower"
    assert warns_l[0]["bound"] == "lower"

    near_high_temp = math.exp(5.0 - TEMPERATURE_BOUND_LOG_TOL * 0.5)
    bound_h, warns_h = _temperature_boundary_status(near_high_temp)
    assert bound_h == "upper"
    assert warns_h[0]["bound"] == "upper"


def test_build_calibration_report_fits_full_temperature_once_while_refitting_bootstrap(monkeypatch):
    import dlens.tools._calibration as cal_mod

    probs, labels = _make_synthetic_dataset(50, seed=11, temperature_mismatch=2.5)
    payload = _artifact_payload(probs, labels, schema_version=2, split="validation")
    calls: list[int] = []
    orig_opt = cal_mod._optimize_temperature_from_logits

    def _spy(logits, y, **kwargs):
        calls.append(len(y))
        return orig_opt(logits, y, **kwargs)

    monkeypatch.setattr(cal_mod, "_optimize_temperature_from_logits", _spy)
    reps = 10
    report = cal_mod.build_calibration_report(payload, fit_temperature=True, bootstrap_replicates=reps, seed=0)

    # Exactly 1 full-dataset optimization + reps bootstrap replicate optimizations
    assert len(calls) == 1 + reps
    assert report["bootstrap"]["post_scaling"]["in_sample"] is True
    assert report["bootstrap"]["post_scaling"]["refitted_per_replicate"] is True
    assert report["temperature_scaling"]["in_sample"] is True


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

    # Schema v2 filename prefix mismatched with true_labels -> rejected without reordering
    v2_mismatch = _artifact_payload(
        probs,
        labels,
        schema_version=2,
        class_names=["no_sub", "cdm", "axion"],
        include_filenames=True,
    )
    wrong_cls = "cdm" if labels[0] == 0 else "no_sub"
    v2_mismatch["sample_filenames"][0] = f"{wrong_cls}_000.npy"
    with pytest.raises(ValueError, match="does not match true_labels"):
        validate_probabilities_payload(v2_mismatch)

    # Schema v2 filename with path separator -> rejected
    v2_path = _artifact_payload(probs, labels, schema_version=2, include_filenames=True)
    v2_path["sample_filenames"][0] = f"subdir/{v2_path['sample_filenames'][0]}"
    with pytest.raises(ValueError, match="non-empty basename"):
        validate_probabilities_payload(v2_path)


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


def test_bootstrap_rejects_negative_seed_on_all_paths():
    probs, labels = _make_synthetic_dataset(15, seed=19)
    small_n = MIN_BOOTSTRAP_SAMPLES - 5

    # n_replicates=0, small sample count, and normal path must all raise ValueError.
    with pytest.raises(ValueError, match="non-negative integer"):
        bootstrap_calibration_intervals(probs, labels, n_replicates=0, seed=-7)
    with pytest.raises(ValueError, match="non-negative integer"):
        bootstrap_calibration_intervals(
            probs[:small_n], labels[:small_n], n_replicates=5, seed=-7
        )
    with pytest.raises(ValueError, match="non-negative integer"):
        bootstrap_calibration_intervals(probs, labels, n_replicates=5, seed=-7)


def test_validate_probabilities_payload_rejects_duplicate_sample_filenames():
    probs = np.asarray([[0.8, 0.1, 0.1], [0.1, 0.8, 0.1], [0.1, 0.8, 0.1]], dtype=np.float64)
    labels = np.asarray([0, 1, 1], dtype=np.int64)
    payload = _artifact_payload(
        probs,
        labels,
        schema_version=2,
        class_names=["no_sub", "cdm", "cdm_extra"],
        include_filenames=False,
    )
    payload["sample_filenames"] = ["no_sub_0.npy", "cdm_1.npy", "cdm_1.npy"]
    with pytest.raises(ValueError, match=r"duplicate 'cdm_1\.npy'.*indices 1 and 2"):
        validate_probabilities_payload(payload)


def test_validate_probabilities_payload_longest_prefix_class_matching():
    probs = np.asarray([[0.8, 0.1, 0.1], [0.1, 0.8, 0.1], [0.1, 0.1, 0.8]], dtype=np.float64)
    labels = np.asarray([0, 1, 2], dtype=np.int64)
    classes = ["no_sub", "cdm", "cdm_extra"]

    # Valid distinct names: cdm_extra_2.npy is accepted for cdm_extra.
    valid = _artifact_payload(
        probs, labels, schema_version=2, class_names=classes, include_filenames=False
    )
    valid["sample_filenames"] = ["no_sub_0.npy", "cdm_1.npy", "cdm_extra_2.npy"]
    parsed = validate_probabilities_payload(valid)
    assert parsed["sample_filenames"] == ["no_sub_0.npy", "cdm_1.npy", "cdm_extra_2.npy"]

    # Longer-class prefix collision: cdm_extra_1.npy is rejected for cdm (all names distinct).
    colliding = _artifact_payload(
        probs, labels, schema_version=2, class_names=classes, include_filenames=False
    )
    colliding["sample_filenames"] = ["no_sub_0.npy", "cdm_extra_1.npy", "cdm_extra_2.npy"]
    with pytest.raises(ValueError, match="longer class prefix"):
        validate_probabilities_payload(colliding)

    # Reverse case stays rejected: cdm_2.npy does not match cdm_extra.
    reverse = _artifact_payload(
        probs, labels, schema_version=2, class_names=classes, include_filenames=False
    )
    reverse["sample_filenames"] = ["no_sub_0.npy", "cdm_1.npy", "cdm_2.npy"]
    with pytest.raises(ValueError, match="does not match true_labels"):
        validate_probabilities_payload(reverse)

def _two_row_payload(predictions: list[int] | None) -> dict:
    payload = {
        "schema_version": 2,
        "dataset": {"class_names": ["cdm", "axion"], "split": "val"},
        "sample_filenames": ["cdm_0.npy", "axion_0.npy"],
        "true_labels": [0, 1],
        "probabilities": [[0.9, 0.1], [0.1, 0.9]],
    }
    if predictions is not None:
        payload["predictions"] = predictions
    return payload


def test_validate_probabilities_payload_rejects_predictions_below_row_max():
    with pytest.raises(ValueError, match=r"predictions\[0\]=1 \('axion'\).*0\.1.*0\.9"):
        validate_probabilities_payload(_two_row_payload([1, 0]))


@pytest.mark.parametrize("predictions", [[0, 1], None])
def test_validate_probabilities_payload_accepts_matching_or_missing_predictions(predictions):
    parsed = validate_probabilities_payload(_two_row_payload(predictions))
    assert parsed["true_labels"].tolist() == [0, 1]


@pytest.mark.parametrize("tied_pred", [0, 1])
def test_validate_probabilities_payload_accepts_either_class_on_a_tie(tied_pred: int):
    payload = _two_row_payload([0, 1])
    payload["sample_filenames"].append("cdm_1.npy")
    payload["true_labels"].append(0)
    payload["probabilities"].append([0.5, 0.5])
    payload["predictions"].append(tied_pred)
    validate_probabilities_payload(payload)


def test_validate_probabilities_payload_accepts_argmax_predictions():
    probs, labels = _make_synthetic_dataset(30, seed=11)
    payload = _artifact_payload(probs, labels)
    payload["predictions"] = probs.argmax(axis=1).tolist()
    parsed = validate_probabilities_payload(payload)
    np.testing.assert_array_equal(parsed["probabilities"], probs)


def test_label_equal_to_num_classes_is_rejected():
    """A label of exactly num_classes is out of range, at either end of the batch."""
    probs = np.array([[0.5, 0.5], [0.9, 0.1]], dtype=np.float64)
    with pytest.raises(ValueError, match=r"outside \[0, 2\): \[2\]"):
        validate_probabilities_and_labels(probs, [2, 0])
    with pytest.raises(ValueError, match=r"outside \[0, 2\): \[2\]"):
        validate_probabilities_and_labels(probs, [0, 2])


def test_negative_label_is_rejected():
    """A label of -1 must not reach NumPy's negative indexing, at either position."""
    probs = np.array([[0.9, 0.1], [0.2, 0.8]], dtype=np.float64)
    with pytest.raises(ValueError, match=r"outside \[0, 2\): \[-1\]"):
        validate_probabilities_and_labels(probs, [-1, 1])
    with pytest.raises(ValueError, match=r"outside \[0, 2\): \[-1\]"):
        validate_probabilities_and_labels(probs, [1, -1])


def test_nll_floors_a_zero_true_class_probability():
    """A hard zero on the true class must be floored by log_eps, not become inf."""
    probs = np.array([[0.0, 1.0], [0.5, 0.5]], dtype=np.float64)
    nll = compute_nll(probs, [0, 1])
    assert math.isfinite(nll)
    assert math.isclose(nll, 14.162084148244245, rel_tol=1e-12)


@pytest.mark.parametrize("row", [[0.5, 0.5], [1 / 3] * 3, [1 / 3, 1 / 3, 1 - 2 / 3]])
def test_unidentifiable_temperature_preserves_estimates_and_unscaled_intervals(row):
    probs = np.tile(row, (60, 1))
    labels = np.arange(60) % len(row)
    fit = fit_temperature_scaling(probs, labels, split="val")
    assert fit["available"] and fit["temperature"] == 1.0
    assert fit["boundary_hit"] is None
    assert [w["code"] for w in fit["warnings"]] == ["temperature_unidentifiable"]
    np.testing.assert_array_equal(fit["_scaled_probabilities"], probs)
    assert fit["post_scaling"] == fit["pre_scaling"]

    raw = bootstrap_calibration_intervals(probs, labels, n_replicates=12)
    result = bootstrap_calibration_intervals(probs, labels, n_replicates=12, refit_temperature=True)
    post = result.pop("post_scaling")
    assert result == raw
    assert not post["available"] and not post["refitted_per_replicate"]
    assert "identifiable" in post["reason"]
    assert post["temperature"] == {"estimate": 1.0, "ci95": None}
    for metric in ("ece", "brier", "nll", "accuracy"):
        assert post[metric] == {"estimate": raw[metric]["estimate"], "ci95": None}


def test_temperature_keeps_informative_and_boundary_fits():
    labels = [0, 0, 0, 1, 2] * 6
    probs = [[0.8, 0.1, 0.1]] * 30
    for rows in (probs, probs + [[1 / 3] * 3] * 30):
        fit = fit_temperature_scaling(rows, (labels * 2)[:len(rows)], split="val")
        assert fit["warnings"] == []
        assert fit["temperature"] == pytest.approx(1.89278926)
    result = bootstrap_calibration_intervals(probs, labels, n_replicates=24, seed=0, refit_temperature=True)
    assert result["post_scaling"]["temperature"]["ci95"] == pytest.approx([1.08519481, 3.30423114])

    boundary = fit_temperature_scaling([[0.3333, 0.3333, 0.3334]] * 30, labels, split="val")
    assert boundary["boundary_hit"] == "upper"
    assert boundary["warnings"][0]["code"] == "temperature_upper_bound"


def test_temperature_tolerates_nonzero_nll_roundoff():
    # With balanced labels the probe losses can round to exactly the same value.
    probs = np.tile([1 / 3, 1 / 3, 1 - 2 / 3], (60, 1))
    labels = np.zeros(60, dtype=int)
    fit = fit_temperature_scaling(probs, labels, split="val")
    assert fit["temperature"] == 1.0
    assert [w["code"] for w in fit["warnings"]] == ["temperature_unidentifiable"]

    result = bootstrap_calibration_intervals(probs, labels, n_replicates=12, refit_temperature=True)
    assert result["post_scaling"]["temperature"] == {"estimate": 1.0, "ci95": None}


@pytest.mark.parametrize("mixed", [True, False], ids=["flat-draws", "ordinary"])
def test_bootstrap_refits_match_direct_temperature_fits(mixed):
    if mixed:
        labels = np.arange(60) % 3
        probs = np.full((60, 3), 1 / 3)
        probs[np.arange(60), labels] = 1 - 2 / 3
        probs[0] = [0.8, 0.1, 0.1]
    else:
        probs, labels = _make_synthetic_dataset(60)

    boot = bootstrap_calibration_intervals(
        probs, labels, n_replicates=100, seed=0, refit_temperature=True
    )
    # Replay the paired draws, including those that omit the only informative row.
    draws = np.random.default_rng(0).integers(len(labels), size=(100, len(labels)))
    fits = [fit_temperature_scaling(probs[idx], labels[idx], split="val") for idx in draws]
    temperatures = [fit["temperature"] for fit in fits]
    tail = (1 - boot["confidence_level"]) / 2
    bounds = [tail, 1 - tail]
    post = boot["post_scaling"]
    assert post["temperature"]["ci95"] == np.quantile(temperatures, bounds).tolist()
    for metric in ("ece", "brier", "nll", "accuracy"):
        raw = [fit["pre_scaling"][metric] for fit in fits]
        scaled = [fit["post_scaling"][metric] for fit in fits]
        assert boot[metric]["ci95"] == pytest.approx(np.quantile(raw, bounds))
        assert post[metric]["ci95"] == pytest.approx(np.quantile(scaled, bounds))


def test_ece_note_is_reported_for_raw_and_post_scaling_intervals():
    probs, labels = _make_synthetic_dataset(60, seed=19)
    for refit in (False, True):
        boot = bootstrap_calibration_intervals(
            probs, labels, n_replicates=20, seed=0, refit_temperature=refit
        )
        note = boot["ece_note"]
        assert "raw and post-scaling" in note
        assert "percentile bootstraps" in note
        assert "upward-biased" in note
        assert "above the true ECE" in note

    # It sits next to the small-sample warning, not in place of it
    mid_n = SMALL_SAMPLE_WARNING_THRESHOLD - 5
    small = bootstrap_calibration_intervals(probs[:mid_n], labels[:mid_n], n_replicates=20, seed=0)
    assert "warning" in small and "ece_note" in small

    # No interval, nothing to qualify
    disabled = bootstrap_calibration_intervals(probs, labels, n_replicates=0, seed=0)
    assert "ece_note" not in disabled


def test_ece_note_leaves_every_interval_unchanged():
    # Bounds recorded before the note was added, so the measured run stays reproducible.
    raw = {
        "ece": [0.0458128702311, 0.128269300993],
        "brier": [0.168507622408, 0.339842881315],
        "nll": [0.311610453503, 0.594525808418],
        "accuracy": [0.774375, 0.892083333333],
    }
    post = {
        "temperature": [1.07461887434, 1.69262911095],
        "ece": [0.029519278223, 0.117996549452],
        "brier": [0.169084058224, 0.310883505729],
        "nll": [0.305369827222, 0.520642757803],
        "accuracy": [0.774375, 0.892083333333],
    }
    probs, labels = _make_synthetic_dataset(120, seed=11, temperature_mismatch=3.0)
    boot = bootstrap_calibration_intervals(
        probs, labels, n_replicates=40, seed=0, refit_temperature=True
    )
    for metric, bounds in raw.items():
        assert boot[metric]["ci95"] == pytest.approx(bounds, abs=1e-9)
    # The refitted temperature comes from a numerical search, so allow for its tolerance
    for metric, bounds in post.items():
        assert boot["post_scaling"][metric]["ci95"] == pytest.approx(bounds, abs=1e-6)
