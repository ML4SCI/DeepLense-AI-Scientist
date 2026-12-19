"""Offline tests for the Model I distribution-shift evaluation (#360)."""

from __future__ import annotations

import itertools
import json
import os
from hashlib import sha256
from pathlib import Path

import numpy as np
import pytest

from scripts import eval_model1_distribution_shift as ev


def _write_image(path: Path, arr: np.ndarray) -> str:
    np.save(path, arr.astype(np.float32))
    return sha256(path.read_bytes()).hexdigest()


def _make_synthetic_benchmark(
    root: Path,
    *,
    n_groups: int = 4,
    rng_seed: int = 123,
) -> dict:
    """Create a valid v2 generator directory for offline tests."""
    root.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(rng_seed)
    rows = []
    streams = []
    factors = {
        "nominal": 1.0,
        "mass_095": 0.95,
        "mass_0975": 0.975,
        "mass_1025": 1.025,
        "mass_105": 1.05,
        "ring_matched": 0.98,
        "noise_redraw": 1.0,
    }
    yy, xx = np.indices(ev.IMAGE_SHAPE, dtype=np.float32) - 74.5
    rr = np.hypot(yy, xx)
    for g in range(n_groups):
        streams.append(
            {
                "lens": 100 + g,
                "source": 200 + g,
                "observation": 300 + g,
                "redraw": 400 + g,
                "exposure": 1500.0 + g,
            }
        )
        for c_idx, cls in enumerate(ev.CLASSES):
            nom_arr = (
                np.exp(-((rr - (20.0 + 4.0 * c_idx)) ** 2) / 18.0)
                + 0.05 * rng.normal(size=ev.IMAGE_SHAPE)
            ).astype(np.float32)
            nom_arr = np.clip(nom_arr, 0.0, None)
            for cond in ev.CONDITIONS:
                name = f"{g:03d}_{cls}_{cond}.npy"
                if cls == "no_sub" and cond == "ring_matched":
                    arr = nom_arr.copy()
                elif cond == "nominal":
                    arr = nom_arr
                else:
                    scale = factors[cond] + 0.01 * (ev.CONDITIONS.index(cond) + 1)
                    arr = np.clip(
                        nom_arr * scale + 0.02 * rng.normal(size=ev.IMAGE_SHAPE),
                        0.0,
                        None,
                    ).astype(np.float32)
                digest = _write_image(root / name, arr)
                factor = 1.0 if (cls == "no_sub" and cond == "ring_matched") else factors[cond]
                row = {
                    "group": g,
                    "label": cls,
                    "condition": cond,
                    "factor": factor,
                    "host_mass": 1e12 * factor,
                    "path": name,
                    "sha256": digest,
                }
                if cond == "ring_matched" and cls != "no_sub":
                    row["target"] = 1.0
                    row["achieved"] = 1.0
                    row["residual"] = 0.0
                rows.append(row)

    manifest = {
        "version": 2,
        "campaign": "development",
        "namespace": [360, 1],
        "commit": "test",
        "script_sha256": "test",
        "packages": {},
        "shape": list(ev.IMAGE_SHAPE),
        "dtype": "float32",
        "nominal_host": 1e12,
        "streams": streams,
        "images": rows,
    }
    (root / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def _make_synthetic_train(
    root: Path,
    *,
    per_class: int = 4,
    rng_seed: int = 456,
) -> None:
    root.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(rng_seed)
    yy, xx = np.indices(ev.IMAGE_SHAPE, dtype=np.float32) - 74.5
    rr = np.hypot(yy, xx)
    for c_idx, cls in enumerate(ev.CLASSES):
        for i in range(per_class):
            arr = (
                np.exp(-((rr - (20.0 + 4.0 * c_idx)) ** 2) / 18.0)
                + 0.05 * rng.normal(size=ev.IMAGE_SHAPE)
            ).astype(np.float32)
            arr = np.clip(arr, 0.0, None)
            _write_image(root / f"{cls}_{i:05d}.npy", arr)


@pytest.mark.parametrize(
    "name",
    ["docs", "model1_test", "test", "_artifacts", "agent_reliability", "results"],
)
def test_destination_rejects_protected_and_repo_paths(tmp_path: Path, name: str, symlink_support):
    protected = tmp_path / name
    protected.mkdir()
    alias = tmp_path / "alias"
    alias.symlink_to(protected)
    for candidate in (
        protected / "run",
        alias / "run",
        tmp_path / "sub" / ".." / name / "run",
        ev.ROOT / "tmp_eval_run",
    ):
        with pytest.raises(ValueError, match="outside the repository"):
            ev.destination(candidate)
def test_destination_rejects_existing_symlink_and_nested(tmp_path: Path):
    existing = tmp_path / "existing"
    existing.mkdir()

    with pytest.raises(FileExistsError):
        ev.destination(existing)

    parent = tmp_path / "outer"
    parent.mkdir()
    (parent / "manifest.json").touch()
    with pytest.raises(ValueError, match="nest"):
        ev.destination(parent / "inner")

def test_destination_rejects_existing_symlink(tmp_path: Path, symlink_support):
    link = tmp_path / "link"
    link.symlink_to(tmp_path / "missing_target")
    with pytest.raises(ValueError, match="symlink"):
        ev.destination(link)
        
def test_saliency_selection_manifest_only_63_images(tmp_path: Path):
    bench = tmp_path / "bench"
    manifest = _make_synthetic_benchmark(bench, n_groups=100)
    # Remove image files to prove selection relies exclusively on the manifest.
    for p in bench.glob("*.npy"):
        p.unlink()

    sel = ev.select_saliency_samples(manifest, manifest_sha256="deadbeef")
    assert sel["total_images"] == 63
    assert sel["nominal_images"] == 9
    assert sel["prediction_independent"] is True
    assert sel["groups"] == ["000", "050", "099"]
    assert sel["source_manifest"]["manifest_sha256"] == "deadbeef"
    samples = sel["samples"]
    assert len(samples) == 63
    assert sum(1 for s in samples if s["is_nominal"]) == 9
    keys = {(s["group"], s["label"], s["condition"]) for s in samples}
    assert keys == set(itertools.product((0, 50, 99), ev.CLASSES, ev.CONDITIONS))
    assert len({s["sample_id"] for s in samples}) == 63
    for s in samples:
        assert "confidence" not in s and "correct" not in s


def test_campaign_and_namespace_validation(tmp_path: Path):
    bench = tmp_path / "bench"
    manifest = _make_synthetic_benchmark(bench, n_groups=2)
    # Development manifest is refused unless allow_development=True.
    with pytest.raises(ValueError, match="non-benchmark manifest"):
        ev.load_and_verify_benchmark(bench, expected_groups=2)
    with pytest.warns(RuntimeWarning, match="development"):
        dev = ev.load_and_verify_benchmark(
            bench, expected_groups=2, allow_development=True
        )
    assert dev["manifest"]["campaign"] == "development"

    # Mismatched campaign/namespace is rejected even with allow_development=True.
    manifest["campaign"] = "benchmark"
    manifest["namespace"] = [360, 1]
    (bench / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(ValueError, match="Unexpected benchmark campaign/namespace"):
        ev.load_and_verify_benchmark(bench, expected_groups=2, allow_development=True)

    # Proper benchmark campaign/namespace passes without allow_development.
    manifest["namespace"] = [360, 2]
    (bench / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    ok = ev.load_and_verify_benchmark(bench, expected_groups=2)
    assert ok["manifest"]["campaign"] == "benchmark"


def test_leakage_and_manifest_integrity_checks(tmp_path: Path):
    bench = tmp_path / "bench"
    _make_synthetic_benchmark(bench, n_groups=4)
    verified = ev.load_and_verify_benchmark(
        bench, expected_groups=4, allow_development=True
    )
    assert verified["n_groups"] == 4

    train_dir = tmp_path / "train"
    _make_synthetic_train(train_dir, per_class=4)
    # Copy one exact benchmark image into train_dir to trigger leakage failure.
    leaked = bench / "000_no_sub_nominal.npy"
    (train_dir / "no_sub_00000.npy").write_bytes(leaked.read_bytes())
    with pytest.raises(ValueError, match="leakage"):
        ev.load_and_verify_train_dir(
            train_dir, verified["all_hashes"], expected_per_class=4
        )

    # Corrupt a benchmark file hash.
    target_file = bench / "001_cdm_mass_095.npy"
    target_file.write_bytes(leaked.read_bytes())
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        ev.load_and_verify_benchmark(bench, expected_groups=4, allow_development=True)

    # INCOMPLETE marker is rejected.
    (bench / "INCOMPLETE").touch()
    with pytest.raises(ValueError, match="INCOMPLETE"):
        ev.load_and_verify_benchmark(bench, expected_groups=4, allow_development=True)


def test_pairing_invariant_rejects_broken_no_sub_ring_match(tmp_path: Path):
    bench = tmp_path / "bench"
    manifest = _make_synthetic_benchmark(bench, n_groups=2)
    # Break no_sub ring_matched == nominal identity while keeping manifest sha valid.
    bad_path = bench / "000_no_sub_ring_matched.npy"
    arr = np.load(bad_path).copy()
    arr[0, 0] += 1.0
    new_sha = _write_image(bad_path, arr)
    for row in manifest["images"]:
        if row["path"] == "000_no_sub_ring_matched.npy":
            row["sha256"] = new_sha
    (bench / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(ValueError, match="Pairing identity mismatch"):
        ev.load_and_verify_benchmark(bench, expected_groups=2, allow_development=True)


def test_radial_baseline_rotation_invariance_and_radial_separability(tmp_path: Path):
    train_dir = tmp_path / "train"
    _make_synthetic_train(train_dir, per_class=6)
    ref = ev.build_dataset_ref(str(train_dir), list(ev.CLASSES))
    x_tr, y_tr = ev._load_images_from_dir(ref)
    model = ev.fit_radial_ridge(x_tr, y_tr)
    preds, probs, _ = ev.predict_radial_ridge(model, x_tr)
    assert (preds == y_tr).mean() == pytest.approx(1.0)
    assert probs.shape == (len(y_tr), 3)

    # Rotating by 90/180/270 degrees or flipping leaves radial profile invariant.
    x_rot = np.rot90(x_tr, k=1, axes=(1, 2)).copy()
    x_flip = x_tr[:, :, ::-1].copy()
    f0 = ev.radial_brightness_features(x_tr)
    f_rot = ev.radial_brightness_features(x_rot)
    f_flip = ev.radial_brightness_features(x_flip)
    np.testing.assert_allclose(f0, f_rot, rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(f0, f_flip, rtol=1e-6, atol=1e-6)
    p_rot, _, _ = ev.predict_radial_ridge(model, x_rot)
    np.testing.assert_array_equal(preds, p_rot)


def test_radial_baseline_heldout_training_only_normalization(tmp_path: Path):
    """Held-out evaluation with shifted brightness uses train-only stats and is batch-invariant."""
    train_dir = tmp_path / "train"
    _make_synthetic_train(train_dir, per_class=5, rng_seed=77)
    ref = ev.build_dataset_ref(str(train_dir), list(ev.CLASSES))
    x_tr, y_tr = ev._load_images_from_dir(ref)
    model = ev.fit_radial_ridge(x_tr, y_tr)

    # Build held-out images with a markedly different brightness offset and skewed class mix.
    yy, xx = np.indices(ev.IMAGE_SHAPE, dtype=np.float32) - 74.5
    rr = np.hypot(yy, xx)
    rng = np.random.default_rng(999)
    target_img = np.clip(
        np.exp(-((rr - 20.0) ** 2) / 18.0) + 25.0 + 0.05 * rng.normal(size=ev.IMAGE_SHAPE),
        0.0,
        None,
    ).astype(np.float32)
    skewed_imgs = [target_img]
    for k in range(12):
        skewed_imgs.append(
            np.clip(
                np.exp(-((rr - 28.0) ** 2) / 18.0)
                + 150.0
                + 0.5 * k
                + 0.05 * rng.normal(size=ev.IMAGE_SHAPE),
                0.0,
                None,
            ).astype(np.float32)
        )
    x_eval_skewed = np.stack(skewed_imgs)
    x_eval_single = x_eval_skewed[:1]

    # Independent training-only calculation of expected ridge scores.
    f_tr = ev.radial_brightness_features(x_tr)
    mu_tr = f_tr.mean(axis=0)
    sd_tr = np.where(f_tr.std(axis=0) > 0.0, f_tr.std(axis=0), 1.0)
    z_tr = np.column_stack([(f_tr - mu_tr) / sd_tr, np.ones(len(f_tr))])
    w_expected = np.linalg.solve(
        z_tr.T @ z_tr + np.diag([ev.RADIAL_RIDGE_ALPHA] * f_tr.shape[1] + [0.0]),
        z_tr.T @ np.eye(3)[y_tr],
    )
    f_ev = ev.radial_brightness_features(x_eval_skewed)
    expected_scores = np.column_stack([(f_ev - mu_tr) / sd_tr, np.ones(len(f_ev))]) @ w_expected

    preds_skewed, probs_skewed, scores_skewed = ev.predict_radial_ridge(model, x_eval_skewed)
    preds_single, probs_single, scores_single = ev.predict_radial_ridge(model, x_eval_single)

    np.testing.assert_allclose(scores_skewed, expected_scores, rtol=1e-12, atol=1e-12)
    np.testing.assert_array_equal(preds_skewed, expected_scores.argmax(axis=1))
    # Target image prediction/scores must be invariant to evaluation batch composition.
    np.testing.assert_allclose(scores_single[0], scores_skewed[0], rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(probs_single[0], probs_skewed[0], rtol=1e-12, atol=1e-12)
    assert preds_single[0] == preds_skewed[0]


def _payload_from_preds(preds_by_group_class: np.ndarray, cond: str) -> dict:
    """Build deterministic prediction payload from shape ``(n_classes, n_groups)``."""
    n_classes, n_groups = preds_by_group_class.shape
    sample_ids, groups, labels, conds, trues, preds, probs = [], [], [], [], [], [], []
    for c_idx, cls in enumerate(ev.CLASSES[:n_classes]):
        for g in range(n_groups):
            p = int(preds_by_group_class[c_idx, g])
            sample_ids.append(f"{g:03d}_{cls}_{cond}")
            groups.append(g)
            labels.append(cls)
            conds.append(cond)
            trues.append(c_idx)
            preds.append(p)
            row = [0.05] * n_classes
            row[p] = 0.90
            probs.append(row)
    return {
        "sample_ids": sample_ids,
        "groups": groups,
        "labels": labels,
        "conditions": conds,
        "true_labels": trues,
        "predictions": preds,
        "probabilities": probs,
    }


def test_synthetic_metrics_group_bootstrap_and_recalculation(tmp_path: Path):
    n_groups = 20
    # Nominal: seed 0 gets all right except 2 cdm->axion; seed 1 gets all right.
    nom_0 = np.vstack(
        [np.zeros(n_groups, int), np.ones(n_groups, int), np.full(n_groups, 2, int)]
    )
    nom_0[1, :2] = 2  # 58/60 correct
    nom_1 = np.vstack(
        [np.zeros(n_groups, int), np.ones(n_groups, int), np.full(n_groups, 2, int)]
    )

    # Shifted (ring_matched): both seeds collapse to predicting class 0 on all groups >= 10
    # -> saturated (>=90% in one class? Here 50% class 0 + 17% + 17%, let's test saturation on mass_095).
    rm_0 = nom_0.copy()
    rm_0[:, 10:] = 0  # classes 1 and 2 wrong on groups 10..19
    rm_1 = nom_1.copy()
    rm_1[:, 10:] = 0

    # Saturated condition (mass_095): predict class 0 on 95% of images.
    sat = np.zeros((3, n_groups), int)
    sat[2, 0] = 2  # 59/60 predictions are class 0 -> 98.3% >= 90%

    def build_seed_conds(nom, rm):
        conds = {}
        for c in ev.CONDITIONS:
            if c == "ring_matched":
                conds[c] = _payload_from_preds(rm, c)
            elif c == "mass_095":
                conds[c] = _payload_from_preds(sat, c)
            else:
                conds[c] = _payload_from_preds(nom, c)
        return conds

    cnn_preds = {
        0: {"seed": 0, "conditions": build_seed_conds(nom_0, rm_0)},
        1: {"seed": 1, "conditions": build_seed_conds(nom_1, rm_1)},
    }
    rad_preds = {"conditions": build_seed_conds(nom_1, rm_1)}

    metrics = ev.compute_metrics_from_predictions(
        cnn_predictions=cnn_preds,
        radial_predictions=rad_preds,
        n_groups=n_groups,
        n_boot=1000,
        bootstrap_seed=7,
    )

    # Seed 0 nominal: 58/60; seed 1 nominal: 60/60
    nom_m = metrics["cnn_medium_s4"]["nominal"]
    assert nom_m["per_seed"]["0"]["accuracy"] == pytest.approx(58 / 60)
    assert nom_m["per_seed"]["1"]["accuracy"] == pytest.approx(1.0)
    assert nom_m["per_seed"]["0"]["per_class_recall"]["cdm"] == pytest.approx(18 / 20)
    # Seed 0 unrounded per-class F1 & macro-F1: no_sub=1.0, cdm=36/38, axion=40/42
    expected_cdm_f1_0 = 36.0 / 38.0
    expected_axion_f1_0 = 40.0 / 42.0
    expected_f1_0 = (1.0 + expected_cdm_f1_0 + expected_axion_f1_0) / 3.0
    assert nom_m["per_seed"]["0"]["per_class_f1"]["cdm"] == pytest.approx(
        expected_cdm_f1_0, abs=1e-12
    )
    assert nom_m["per_seed"]["0"]["per_class_f1"]["axion"] == pytest.approx(
        expected_axion_f1_0, abs=1e-12
    )
    assert nom_m["per_seed"]["0"]["macro_f1"] == pytest.approx(expected_f1_0, abs=1e-12)

    # Saturation check on mass_095
    assert metrics["cnn_medium_s4"]["mass_095"]["any_seed_saturated"] is True
    assert metrics["cnn_medium_s4"]["mass_095"]["saturated_seeds"] == [0, 1]

    # Separate uncertainties: 2 seeds -> t-interval is None (MIN_N_FOR_INTERVAL=3),
    # while group-bootstrap CI is computed across the 20 groups.
    rm_m = metrics["cnn_medium_s4"]["ring_matched"]
    assert rm_m["training_seed_variation"]["delta_pp"]["n"] == 2
    assert rm_m["training_seed_variation"]["delta_pp"]["ci95"] is None
    assert rm_m["training_seed_variation"]["all_seeds_same_delta_sign"] is True
    ci = rm_m["test_sample_uncertainty"]["delta_pp_ci95"]
    assert ci[0] < rm_m["mean_delta_pp"] < ci[1]

    # Group bootstrap preserves within-group correlation:
    # For seed 1 on ring_matched, every group has either delta=0 (groups 0..9) or
    # delta=-2/3 (groups 10..19), so group std = (2/3)*0.5 = 1/3 -> ~33.3 pp, wider
    # than naive image-level SE (~5.7 pp).
    seed1_ci = rm_m["per_seed"]["1"]["group_bootstrap_ci95"]["delta_pp"]
    assert (seed1_ci[1] - seed1_ci[0]) > 25.0

    # Verify independent recalculation from saved predictions/ only.
    out = tmp_path / "eval_run"
    (out / "predictions").mkdir(parents=True)
    (out / "manifest.json").write_text(
        json.dumps(
            {
                "seeds": [0, 1],
                "bootstrap": {
                    "n_boot": 1000,
                    "bootstrap_seed": 7,
                    "resampling_unit": "source_group",
                },
                "benchmark": {"n_groups": n_groups},
            }
        ),
        encoding="utf-8",
    )
    for s, payload in cnn_preds.items():
        (out / "predictions" / f"cnn_seed{s}.json").write_text(
            json.dumps(payload), encoding="utf-8"
        )
    (out / "predictions" / "radial_baseline.json").write_text(
        json.dumps(rad_preds), encoding="utf-8"
    )
    recalc = ev.recalculate_metrics(out)
    assert recalc == metrics
    # Delete metrics.json and rebuild identically using recorded manifest settings.
    (out / "metrics.json").unlink()
    rebuilt = ev.recalculate_metrics(out)
    assert rebuilt == metrics


def _preds_from_group_counts(correct_counts: list[int]) -> np.ndarray:
    """Build ``(3, G)`` predictions with exact per-group correctness count in ``0..3``."""
    n_groups = len(correct_counts)
    preds = np.vstack(
        [np.zeros(n_groups, int), np.ones(n_groups, int), np.full(n_groups, 2, int)]
    )
    for g, k in enumerate(correct_counts):
        if k < 3:
            for cls_idx in range(k, 3):
                preds[cls_idx, g] = (cls_idx + 1) % 3
    return preds


def test_paired_delta_and_group_bootstrap_exact_numerical_values():
    """Assert exact hand-computed paired deltas, CIs, and seed variation on varying nominal groups."""
    n_groups = 6
    n_boot = 250
    boot_seed = 11

    # Nominal correctness varies strongly across groups so pairing directly governs CI width.
    nom_counts_0 = [1, 2, 3, 0, 3, 1]  # 10/18
    sh_counts_0 = [0, 1, 3, 0, 2, 1]   # 7/18  -> deltas: [-1/3, -1/3, 0, 0, -1/3, 0]
    nom_counts_1 = [2, 3, 1, 1, 2, 3]  # 12/18
    sh_counts_1 = [1, 2, 1, 1, 1, 2]   # 8/18  -> deltas: [-1/3, -1/3, 0, 0, -1/3, -1/3]

    nom0 = _preds_from_group_counts(nom_counts_0)
    sh0 = _preds_from_group_counts(sh_counts_0)
    nom1 = _preds_from_group_counts(nom_counts_1)
    sh1 = _preds_from_group_counts(sh_counts_1)

    def make_conds(nom, sh):
        return {
            c: _payload_from_preds(sh if c == "mass_095" else nom, c)
            for c in ev.CONDITIONS
        }

    cnn_preds = {
        0: {"seed": 0, "conditions": make_conds(nom0, sh0)},
        1: {"seed": 1, "conditions": make_conds(nom1, sh1)},
    }
    metrics = ev.compute_metrics_from_predictions(
        cnn_predictions=cnn_preds,
        radial_predictions=None,
        n_groups=n_groups,
        n_boot=n_boot,
        bootstrap_seed=boot_seed,
    )

    # Independent hand/reference calculation.
    rng = np.random.default_rng(boot_seed)
    boot = rng.integers(0, n_groups, size=(n_boot, n_groups))

    g_nom0 = np.array(nom_counts_0, dtype=np.float64) / 3.0
    g_sh0 = np.array(sh_counts_0, dtype=np.float64) / 3.0
    g_d0 = 100.0 * (g_sh0 - g_nom0)

    g_nom1 = np.array(nom_counts_1, dtype=np.float64) / 3.0
    g_sh1 = np.array(sh_counts_1, dtype=np.float64) / 3.0
    g_d1 = 100.0 * (g_sh1 - g_nom1)

    mean_g_sh = 0.5 * (g_sh0 + g_sh1)
    mean_g_d = 0.5 * (g_d0 + g_d1)

    expected_delta_0 = 100.0 * (7 / 18 - 10 / 18)  # -16.666666666666668
    expected_delta_1 = 100.0 * (8 / 18 - 12 / 18)  # -22.22222222222222
    expected_mean_delta = 0.5 * (expected_delta_0 + expected_delta_1)  # -19.444444444444443
    expected_ci_0 = np.quantile(g_d0[boot].mean(axis=1), [0.025, 0.975]).tolist()
    expected_ci_1 = np.quantile(g_d1[boot].mean(axis=1), [0.025, 0.975]).tolist()
    expected_agg_delta_ci = np.quantile(mean_g_d[boot].mean(axis=1), [0.025, 0.975]).tolist()
    expected_agg_acc_ci = np.quantile(mean_g_sh[boot].mean(axis=1), [0.025, 0.975]).tolist()

    # Verify unpaired resampling would yield a meaningfully different interval on this fixture.
    rng_unpaired = np.random.default_rng(boot_seed + 99)
    boot_nom_indep = rng_unpaired.integers(0, n_groups, size=(n_boot, n_groups))
    mean_g_nom = 0.5 * (g_nom0 + g_nom1)
    unpaired_delta_ci = np.quantile(
        100.0 * (mean_g_sh[boot].mean(axis=1) - mean_g_nom[boot_nom_indep].mean(axis=1)),
        [0.025, 0.975],
    ).tolist()
    assert (unpaired_delta_ci[1] - unpaired_delta_ci[0]) > 1.5 * (
        expected_agg_delta_ci[1] - expected_agg_delta_ci[0]
    )
    assert unpaired_delta_ci[1] > 0.0 > expected_agg_delta_ci[1]

    m = metrics["cnn_medium_s4"]["mass_095"]
    # Per-seed exact assertions.
    assert m["per_seed"]["0"]["nominal_accuracy"] == pytest.approx(10 / 18, abs=1e-12)
    assert m["per_seed"]["0"]["accuracy"] == pytest.approx(7 / 18, abs=1e-12)
    assert m["per_seed"]["0"]["delta_pp"] == pytest.approx(expected_delta_0, abs=1e-12)
    assert m["per_seed"]["0"]["group_bootstrap_ci95"]["delta_pp"] == pytest.approx(
        expected_ci_0, abs=1e-12
    )
    assert m["per_seed"]["1"]["nominal_accuracy"] == pytest.approx(12 / 18, abs=1e-12)
    assert m["per_seed"]["1"]["accuracy"] == pytest.approx(8 / 18, abs=1e-12)
    assert m["per_seed"]["1"]["delta_pp"] == pytest.approx(expected_delta_1, abs=1e-12)
    assert m["per_seed"]["1"]["group_bootstrap_ci95"]["delta_pp"] == pytest.approx(
        expected_ci_1, abs=1e-12
    )

    # Aggregate exact assertions.
    assert m["mean_nominal_accuracy"] == pytest.approx(11 / 18, abs=1e-12)
    assert m["mean_accuracy"] == pytest.approx(15 / 36, abs=1e-12)
    assert m["mean_delta_pp"] == pytest.approx(expected_mean_delta, abs=1e-12)
    assert m["test_sample_uncertainty"]["delta_pp_ci95"] == pytest.approx(
        expected_agg_delta_ci, abs=1e-12
    )
    assert m["test_sample_uncertainty"]["accuracy_ci95"] == pytest.approx(
        expected_agg_acc_ci, abs=1e-12
    )
    assert m["training_seed_variation"]["delta_pp"]["mean"] == pytest.approx(
        expected_mean_delta, abs=1e-12
    )
    expected_seed_std = float(np.std([expected_delta_0, expected_delta_1], ddof=1))
    assert m["training_seed_variation"]["delta_pp"]["std"] == pytest.approx(
        expected_seed_std, abs=1e-12
    )


def test_unrounded_per_class_recall_and_f1_precision():
    """Verify per_class_recall and per_class_f1 preserve exact rational precision (2/3)."""
    n_groups = 6
    cond_payload = {
        "sample_ids": [
            f"{g:03d}_{ev.CLASSES[k]}_nominal" for k in range(3) for g in range(n_groups)
        ],
        "groups": [g for _ in range(3) for g in range(n_groups)],
        "labels": [ev.CLASSES[k] for k in range(3) for _ in range(n_groups)],
        "conditions": ["nominal"] * (3 * n_groups),
        "true_labels": [k for k in range(3) for _ in range(n_groups)],
        # no_sub: 6/6; cdm: TP=4, FN=2, FP=2 -> recall=2/3, F1=2/3 (not 0.6667); axion: same.
        "predictions": (
            [0, 0, 0, 0, 0, 0] + [1, 1, 1, 1, 2, 2] + [2, 2, 2, 2, 1, 1]
        ),
    }
    cnn_preds = {
        0: {"seed": 0, "conditions": {c: cond_payload for c in ev.CONDITIONS}},
    }
    nom_m = ev.compute_metrics_from_predictions(
        cnn_predictions=cnn_preds,
        radial_predictions=None,
        n_groups=n_groups,
        n_boot=20,
        bootstrap_seed=0,
    )["cnn_medium_s4"]["nominal"]

    assert nom_m["per_seed"]["0"]["per_class_recall"]["cdm"] != 0.6667
    assert nom_m["per_seed"]["0"]["per_class_f1"]["cdm"] != 0.6667
    assert nom_m["per_seed"]["0"]["per_class_recall"]["cdm"] == pytest.approx(
        2.0 / 3.0, abs=1e-12
    )
    assert nom_m["per_seed"]["0"]["per_class_f1"]["cdm"] == pytest.approx(
        2.0 / 3.0, abs=1e-12
    )
    assert nom_m["per_seed"]["0"]["per_class_recall"]["axion"] == pytest.approx(
        2.0 / 3.0, abs=1e-12
    )
    assert nom_m["per_seed"]["0"]["per_class_f1"]["axion"] == pytest.approx(
        2.0 / 3.0, abs=1e-12
    )
    assert nom_m["mean_per_class_recall"]["cdm"] == pytest.approx(2.0 / 3.0, abs=1e-12)
    assert nom_m["per_seed"]["0"]["macro_f1"] == pytest.approx(
        (1.0 + 2.0 / 3.0 + 2.0 / 3.0) / 3.0, abs=1e-12
    )


def _write_minimal_eval_run(
    out: Path, *, seeds: list[int], n_groups: int = 4, n_boot: int = 500, boot_seed: int = 37
) -> None:
    (out / "predictions").mkdir(parents=True, exist_ok=True)
    nom = _preds_from_group_counts([3, 2, 1, 2][:n_groups])
    sh = _preds_from_group_counts([2, 1, 1, 1][:n_groups])
    conds = {
        c: _payload_from_preds(sh if c == "mass_095" else nom, c) for c in ev.CONDITIONS
    }
    for s in seeds:
        (out / "predictions" / f"cnn_seed{s}.json").write_text(
            json.dumps({"seed": s, "conditions": conds}), encoding="utf-8"
        )
    (out / "manifest.json").write_text(
        json.dumps(
            {
                "seeds": seeds,
                "bootstrap": {
                    "n_boot": n_boot,
                    "bootstrap_seed": boot_seed,
                    "resampling_unit": "source_group",
                },
                "benchmark": {"n_groups": n_groups},
            }
        ),
        encoding="utf-8",
    )


def test_recalculate_bootstrap_config_and_legacy_manifests(tmp_path: Path):
    out = tmp_path / "run_500"
    _write_minimal_eval_run(out, seeds=[0, 1], n_boot=500, boot_seed=3)
    orig = ev.recalculate_metrics(out)
    orig_bytes = (out / "metrics.json").read_bytes()
    assert orig["bootstrap"] == {
        "n_boot": 500,
        "seed": 3,
        "resampling_unit": "source_group",
    }

    # Recalculating via CLI without flags preserves 500 replicates and seed 3.
    (out / "metrics.json").unlink()
    assert ev.main(["--recalculate-only", str(out)]) == 0
    assert (out / "metrics.json").read_bytes() == orig_bytes

    # Matching explicit flags succeed.
    assert (
        ev.main(
            ["--recalculate-only", "--n-boot", "500", "--bootstrap-seed", "3", str(out)]
        )
        == 0
    )

    # Inconsistent overrides must fail before touching metrics.json.
    with pytest.raises(ValueError, match="Inconsistent --n-boot"):
        ev.main(["--recalculate-only", "--n-boot", "2000", str(out)])
    assert (out / "metrics.json").read_bytes() == orig_bytes

    with pytest.raises(ValueError, match="Inconsistent --bootstrap-seed"):
        ev.main(["--recalculate-only", "--bootstrap-seed", "0", str(out)])
    assert (out / "metrics.json").read_bytes() == orig_bytes

    # Partial or malformed manifest.json bootstrap configurations must be rejected explicitly
    # even if explicit CLI overrides are provided, without modifying metrics.json.
    manifest_orig = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    for bad_boot in (
        {"n_boot": 500},
        {"bootstrap_seed": 3},
        None,
        "invalid",
        {"n_boot": True, "bootstrap_seed": 3},
        {"n_boot": 0, "bootstrap_seed": 3},
        {"n_boot": 500, "bootstrap_seed": -1},
        {"n_boot": 500, "bootstrap_seed": 3, "resampling_unit": "image"},
    ):
        bad_manifest = dict(manifest_orig)
        bad_manifest["bootstrap"] = bad_boot
        (out / "manifest.json").write_text(json.dumps(bad_manifest), encoding="utf-8")
        with pytest.raises(ValueError, match="(Partial|Malformed|Invalid) manifest bootstrap"):
            ev.main(
                ["--recalculate-only", "--n-boot", "500", "--bootstrap-seed", "3", str(out)]
            )
        assert (out / "metrics.json").read_bytes() == orig_bytes

    # Genuine legacy manifest (no 'bootstrap' key) WITH existing metrics.json:
    # recovers n_boot=500 and seed=3 from metrics.json and refuses mismatches.
    legacy_manifest = dict(manifest_orig)
    legacy_manifest.pop("bootstrap")
    (out / "manifest.json").write_text(json.dumps(legacy_manifest), encoding="utf-8")
    assert ev.main(["--recalculate-only", str(out)]) == 0
    assert (out / "metrics.json").read_bytes() == orig_bytes
    assert (
        ev.main(
            ["--recalculate-only", "--n-boot", "500", "--bootstrap-seed", "3", str(out)]
        )
        == 0
    )
    assert (out / "metrics.json").read_bytes() == orig_bytes

    with pytest.raises(ValueError, match="Inconsistent --n-boot .* metrics\\.json"):
        ev.main(
            ["--recalculate-only", "--n-boot", "2000", "--bootstrap-seed", "0", str(out)]
        )
    assert (out / "metrics.json").read_bytes() == orig_bytes

    with pytest.raises(ValueError, match="Inconsistent --bootstrap-seed .* metrics\\.json"):
        ev.main(["--recalculate-only", "--bootstrap-seed", "0", str(out)])
    assert (out / "metrics.json").read_bytes() == orig_bytes

    # Malformed existing metrics.json bootstrap section must fail without overwriting.
    bad_metrics = dict(orig)
    bad_metrics["bootstrap"] = {"n_boot": 500}
    (out / "metrics.json").write_text(json.dumps(bad_metrics), encoding="utf-8")
    bad_bytes = (out / "metrics.json").read_bytes()
    with pytest.raises(ValueError, match="Partial metrics\\.json bootstrap"):
        ev.main(["--recalculate-only", str(out)])
    assert (out / "metrics.json").read_bytes() == bad_bytes

    # Genuine legacy manifest WITHOUT metrics.json: omitted flags must fail without guessing.
    (out / "metrics.json").unlink()
    with pytest.raises(ValueError, match="legacy manifests require"):
        ev.main(["--recalculate-only", str(out)])
    assert not (out / "metrics.json").exists()

    with pytest.raises(ValueError, match="legacy manifests require"):
        ev.main(["--recalculate-only", "--n-boot", "500", str(out)])
    assert not (out / "metrics.json").exists()

    # Supplying both explicitly works on legacy manifests without mutating manifest.json.
    manifest_bytes_before = (out / "manifest.json").read_bytes()
    with pytest.warns(RuntimeWarning, match="cannot be independently verified"):
        assert (
            ev.main(
                ["--recalculate-only", "--n-boot", "500", "--bootstrap-seed", "3", str(out)]
            )
            == 0
        )
    assert (out / "manifest.json").read_bytes() == manifest_bytes_before
    assert (out / "metrics.json").read_bytes() == orig_bytes


def test_recalculate_validates_complete_seed_list(tmp_path: Path):
    out = tmp_path / "run_seeds"
    _write_minimal_eval_run(out, seeds=[0, 1], n_boot=100, boot_seed=5)
    ev.recalculate_metrics(out)
    orig_bytes = (out / "metrics.json").read_bytes()
    seed1_path = out / "predictions" / "cnn_seed1.json"
    seed1_orig = seed1_path.read_text(encoding="utf-8")

    # Missing seed file.
    seed1_path.unlink()
    with pytest.raises(ValueError, match="missing=\\[1\\]"):
        ev.recalculate_metrics(out)
    assert (out / "metrics.json").read_bytes() == orig_bytes
    seed1_path.write_text(seed1_orig, encoding="utf-8")

    # Extra seed file.
    extra_path = out / "predictions" / "cnn_seed2.json"
    extra_payload = json.loads(seed1_orig)
    extra_payload["seed"] = 2
    extra_path.write_text(json.dumps(extra_payload), encoding="utf-8")
    with pytest.raises(ValueError, match="extra=\\[2\\]"):
        ev.recalculate_metrics(out)
    assert (out / "metrics.json").read_bytes() == orig_bytes
    extra_path.unlink()

    # Filename/payload seed mismatch (and duplicate payload seed).
    bad_payload = json.loads(seed1_orig)
    bad_payload["seed"] = 0
    seed1_path.write_text(json.dumps(bad_payload), encoding="utf-8")
    with pytest.raises(ValueError, match="Filename/payload seed mismatch"):
        ev.recalculate_metrics(out)
    assert (out / "metrics.json").read_bytes() == orig_bytes

    # Duplicate payload seed via zero-padded alias filename.
    seed1_path.write_text(seed1_orig, encoding="utf-8")
    alias_path = out / "predictions" / "cnn_seed00.json"
    alias_path.write_text(
        json.dumps({"seed": 0, "conditions": json.loads(seed1_orig)["conditions"]}),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Malformed CNN prediction filename"):
        ev.recalculate_metrics(out)
    assert (out / "metrics.json").read_bytes() == orig_bytes


def _verified_dev_benchmark(bench: Path, n_groups: int) -> dict:
    _make_synthetic_benchmark(bench, n_groups=n_groups)
    with pytest.warns(RuntimeWarning, match="development"):
        return ev.load_and_verify_benchmark(
            bench, expected_groups=n_groups, allow_development=True
        )


def _block_symlinks(monkeypatch: pytest.MonkeyPatch) -> list[Path]:
    """Make ``Path.symlink_to`` fail like Windows without the symlink privilege."""
    attempts: list[Path] = []

    def refuse(self, target, target_is_directory=False):
        attempts.append(self)
        raise OSError(22, "A required privilege is not held by the client")

    monkeypatch.setattr(Path, "symlink_to", refuse)
    return attempts


def test_stage_condition_dir_copies_when_symlinks_fail(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """Regression for #543: staging must not need symlink privileges."""
    n_groups = 3
    bench = tmp_path / "bench"
    verified = _verified_dev_benchmark(bench, n_groups)
    originals = {p.name: p.read_bytes() for p in bench.iterdir()}
    attempts = _block_symlinks(monkeypatch)
    stage_root = tmp_path / "stage"

    for cond in ev.CONDITIONS:
        rows = ev._condition_ordered_rows(verified["by_key"], n_groups, cond)
        cond_dir, ref = ev._stage_condition_dir(stage_root, verified["root"], rows, cond)

        expected_names = [f"{cls}_{g:03d}.npy" for cls in ev.CLASSES for g in range(n_groups)]
        assert [f"{r['label']}_{int(r['group']):03d}.npy" for r in rows] == expected_names
        assert sorted(p.name for p in cond_dir.iterdir()) == sorted(expected_names)
        for row, name in zip(rows, expected_names):
            staged = cond_dir / name
            assert staged.is_file() and not staged.is_symlink()
            assert staged.read_bytes() == originals[str(row["path"])]

        assert ref.root == str(cond_dir)
        assert ref.class_names == list(ev.CLASSES)
        assert ref.num_samples == len(ev.CLASSES) * n_groups
        assert ref.image_shape == ev.IMAGE_SHAPE

        x, y = ev._load_images_from_dir(ref)
        expected_x = np.stack([np.load(bench / str(r["path"])) for r in rows])
        np.testing.assert_array_equal(x, expected_x)
        assert y.tolist() == [ev.CLASSES.index(str(r["label"])) for r in rows]

    assert len(attempts) == len(ev.CONDITIONS) * len(ev.CLASSES) * n_groups
    assert {p.name: p.read_bytes() for p in bench.iterdir()} == originals


def test_stage_condition_dir_symlink_and_copy_load_identically(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    probe_target = tmp_path / "probe_target"
    probe_target.touch()
    try:
        (tmp_path / "probe").symlink_to(probe_target)
    except OSError as exc:
        pytest.skip(f"symlinks unavailable: {exc}")

    n_groups = 2
    verified = _verified_dev_benchmark(tmp_path / "bench", n_groups)
    rows = ev._condition_ordered_rows(verified["by_key"], n_groups, "ring_matched")
    link_dir, link_ref = ev._stage_condition_dir(
        tmp_path / "links", verified["root"], rows, "ring_matched"
    )
    _block_symlinks(monkeypatch)
    copy_dir, copy_ref = ev._stage_condition_dir(
        tmp_path / "copies", verified["root"], rows, "ring_matched"
    )

    names = [f"{cls}_{g:03d}.npy" for cls in ev.CLASSES for g in range(n_groups)]
    assert sorted(p.name for p in link_dir.iterdir()) == sorted(names)
    assert sorted(p.name for p in copy_dir.iterdir()) == sorted(names)
    for row, name in zip(rows, names):
        assert (link_dir / name).is_symlink()
        assert (link_dir / name).resolve() == verified["root"] / str(row["path"])
        assert (copy_dir / name).is_file() and not (copy_dir / name).is_symlink()
    assert link_ref.model_dump(exclude={"root"}) == copy_ref.model_dump(exclude={"root"})
    x_link, y_link = ev._load_images_from_dir(link_ref)
    x_copy, y_copy = ev._load_images_from_dir(copy_ref)
    np.testing.assert_array_equal(x_link, x_copy)
    np.testing.assert_array_equal(y_link, y_copy)


def test_stage_condition_dir_fallback_keeps_copy_and_order_errors(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    n_groups = 2
    verified = _verified_dev_benchmark(tmp_path / "bench", n_groups)
    rows = ev._condition_ordered_rows(verified["by_key"], n_groups, "nominal")
    _block_symlinks(monkeypatch)

    with pytest.raises(RuntimeError, match="Staged filename order mismatch"):
        ev._stage_condition_dir(
            tmp_path / "reordered", verified["root"], rows[::-1], "nominal"
        )

    def failing_copy(src, dst, **kwargs):
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(ev.shutil, "copy2", failing_copy)
    with pytest.raises(OSError, match="No space left on device"):
        ev._stage_condition_dir(tmp_path / "full_disk", verified["root"], rows, "nominal")


@pytest.mark.parametrize("existing", ["hard_link", "symlink", "dangling_symlink"])
def test_stage_condition_dir_fallback_never_writes_through_existing_entry(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, existing: str
):
    n_groups = 2
    verified = _verified_dev_benchmark(tmp_path / "bench", n_groups)
    bench = verified["root"]
    rows = ev._condition_ordered_rows(verified["by_key"], n_groups, "nominal")
    staged = tmp_path / "stage" / "nominal" / "no_sub_000.npy"
    staged.parent.mkdir(parents=True)
    other_image = bench / str(rows[1]["path"])
    try:
        if existing == "hard_link":
            os.link(other_image, staged)
        elif existing == "symlink":
            staged.symlink_to(other_image)
        else:
            staged.symlink_to(bench / "stray.npy")
    except OSError as exc:
        pytest.skip(f"cannot create {existing}: {exc}")
    originals = {p.name: p.read_bytes() for p in bench.iterdir()}
    _block_symlinks(monkeypatch)

    with pytest.raises(OSError, match="privilege"):
        ev._stage_condition_dir(tmp_path / "stage", bench, rows, "nominal")
    assert {p.name: p.read_bytes() for p in bench.iterdir()} == originals


def test_end_to_end_pilot_reproducibility_and_cli(tmp_path: Path):
    pytest.importorskip("torch")
    bench = tmp_path / "bench"
    train_dir = tmp_path / "train"
    _make_synthetic_benchmark(bench, n_groups=3)
    _make_synthetic_train(train_dir, per_class=4)

    out_a = tmp_path / "run_a"
    out_b = tmp_path / "run_b"

    common_kwargs = dict(
        train_dir=train_dir,
        benchmark_dir=bench,
        seeds=[0, 1],
        epochs=1,
        n_boot=100,
        bootstrap_seed=9,
        expected_groups=3,
        expected_train_per_class=4,
        device="cpu",
        saliency_groups=(0, 1, 2),
        allow_development=True,
    )
    m_a = ev.run_evaluation(out_dir=out_a, **common_kwargs)
    m_b = ev.run_evaluation(out_dir=out_b, **common_kwargs)

    assert not (out_a / "INCOMPLETE").exists()
    assert (out_a / "manifest.json").is_file()
    assert (out_a / "metrics.json").is_file()
    assert (out_a / "saliency_sample_selection.json").is_file()
    assert (out_a / "checkpoints" / "cnn_medium_s4_seed0.pt").is_file()
    assert (out_a / "checkpoints" / "cnn_medium_s4_seed1.pt").is_file()
    assert (out_a / "checkpoints" / "radial_baseline.npz").is_file()
    assert m_a == m_b

    eval_manifest = json.loads((out_a / "manifest.json").read_text(encoding="utf-8"))
    sal_doc = json.loads((out_a / "saliency_sample_selection.json").read_text(encoding="utf-8"))
    assert eval_manifest["bootstrap"] == {
        "n_boot": 100,
        "bootstrap_seed": 9,
        "resampling_unit": "source_group",
    }
    assert (
        sal_doc["source_manifest"]["manifest_sha256"]
        == eval_manifest["benchmark"]["manifest_sha256"]
    )

    # Verify CLI --recalculate-only reproduces metrics.json identically without flags.
    before = (out_a / "metrics.json").read_text(encoding="utf-8")
    (out_a / "metrics.json").unlink()
    rc = ev.main(["--recalculate-only", str(out_a)])
    assert rc == 0
    assert (out_a / "metrics.json").read_text(encoding="utf-8") == before
