"""Offline tests for the Model I distribution-shift evaluation (#360)."""

from __future__ import annotations

import itertools
import json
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
def test_destination_rejects_protected_and_repo_paths(tmp_path: Path, name: str):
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

    link = tmp_path / "link"
    link.symlink_to(tmp_path / "missing_target")
    with pytest.raises(ValueError, match="symlink"):
        ev.destination(link)

    parent = tmp_path / "outer"
    parent.mkdir()
    (parent / "manifest.json").touch()
    with pytest.raises(ValueError, match="nest"):
        ev.destination(parent / "inner")


def test_saliency_selection_manifest_only_63_images(tmp_path: Path):
    bench = tmp_path / "bench"
    manifest = _make_synthetic_benchmark(bench, n_groups=100)
    # Remove image files to prove selection relies exclusively on the manifest.
    for p in bench.glob("*.npy"):
        p.unlink()

    sel = ev.select_saliency_samples(manifest)
    assert sel["total_images"] == 63
    assert sel["nominal_images"] == 9
    assert sel["prediction_independent"] is True
    assert sel["groups"] == ["000", "050", "099"]
    samples = sel["samples"]
    assert len(samples) == 63
    assert sum(1 for s in samples if s["is_nominal"]) == 9
    keys = {(s["group"], s["label"], s["condition"]) for s in samples}
    assert keys == set(itertools.product((0, 50, 99), ev.CLASSES, ev.CONDITIONS))
    assert len({s["sample_id"] for s in samples}) == 63
    for s in samples:
        assert "confidence" not in s and "correct" not in s


def test_leakage_and_manifest_integrity_checks(tmp_path: Path):
    bench = tmp_path / "bench"
    _make_synthetic_benchmark(bench, n_groups=4)
    verified = ev.load_and_verify_benchmark(bench, expected_groups=4)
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
        ev.load_and_verify_benchmark(bench, expected_groups=4)

    # INCOMPLETE marker is rejected.
    (bench / "INCOMPLETE").touch()
    with pytest.raises(ValueError, match="INCOMPLETE"):
        ev.load_and_verify_benchmark(bench, expected_groups=4)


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
        ev.load_and_verify_benchmark(bench, expected_groups=2)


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
    # Seed 0 macro-F1: no_sub=1.0, cdm=2*18/(2*18+0+2)=36/38, axion=2*20/(2*20+2+0)=40/42
    expected_f1_0 = (
        round(1.0, 4) + round(36 / 38, 4) + round(40 / 42, 4)
    ) / 3.0
    assert nom_m["per_seed"]["0"]["macro_f1"] == pytest.approx(expected_f1_0)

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
        json.dumps({"benchmark": {"n_groups": n_groups}}), encoding="utf-8"
    )
    for s, payload in cnn_preds.items():
        (out / "predictions" / f"cnn_seed{s}.json").write_text(
            json.dumps(payload), encoding="utf-8"
        )
    (out / "predictions" / "radial_baseline.json").write_text(
        json.dumps(rad_preds), encoding="utf-8"
    )
    recalc = ev.recalculate_metrics(out, n_boot=1000, bootstrap_seed=7)
    assert recalc == metrics
    # Delete metrics.json and rebuild identically.
    (out / "metrics.json").unlink()
    rebuilt = ev.recalculate_metrics(out, n_boot=1000, bootstrap_seed=7)
    assert rebuilt == metrics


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
        bootstrap_seed=0,
        expected_groups=3,
        expected_train_per_class=4,
        device="cpu",
        saliency_groups=(0, 1, 2),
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

    # Verify CLI --recalculate-only reproduces metrics.json identically.
    before = (out_a / "metrics.json").read_text(encoding="utf-8")
    (out_a / "metrics.json").unlink()
    rc = ev.main(["--recalculate-only", "--n-boot", "100", str(out_a)])
    assert rc == 0
    assert (out_a / "metrics.json").read_text(encoding="utf-8") == before
