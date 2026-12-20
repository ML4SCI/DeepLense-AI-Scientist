"""Offline tests for scripts/run_model1_calibration_seeds.py (#426, milestone 5)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from dlens.tools._calibration import load_probabilities_artifact
from scripts import eval_model1_distribution_shift as shift
from scripts import run_calibration
from scripts import run_model1_calibration_seeds as m5

SHAPE = (150, 150)
RAW, TRAIN, STAGED = 12, 8, 4  # per class; the real run uses 3600 / 2400 / 600


def _raw_root(tmp_path: Path, per_class: int = RAW) -> Path:
    rng = np.random.default_rng(7)
    root = tmp_path / "raw"
    for cls in m5.CLASSES:
        (root / cls).mkdir(parents=True)
        for i in range(per_class):
            np.save(root / cls / f"{cls}_{i:05d}.npy", rng.random(SHAPE).astype(np.float32))
    return root


def _staged(tmp_path: Path, raw: Path) -> tuple[Path, dict]:
    split = m5.select_split(raw, raw_per_class=RAW, train_slice=TRAIN, staged=STAGED)
    train = tmp_path / "train"
    m5.stage_files([p for c in m5.CLASSES for p in split[c]["staged"]], train)
    return train, split


def test_split_is_deterministic_disjoint_and_sized(tmp_path):
    raw = _raw_root(tmp_path)
    a = m5.select_split(raw, raw_per_class=RAW, train_slice=TRAIN, staged=STAGED)
    b = m5.select_split(raw, raw_per_class=RAW, train_slice=TRAIN, staged=STAGED)
    assert a == b
    for cls in m5.CLASSES:
        staged, val = set(a[cls]["staged"]), set(a[cls]["val"])
        assert len(staged) == STAGED and len(val) == RAW - TRAIN
        assert not staged & val
        # the staged files are the first sorted files of the train slice
        assert sorted(staged) == a[cls]["staged"]


def test_split_matches_documented_recipe(tmp_path):
    raw = _raw_root(tmp_path)
    files = sorted((raw / "cdm").glob("*.npy"))
    order = np.random.default_rng(m5.SPLIT_SEED).permutation(len(files))
    train = sorted(files[int(i)] for i in order[:TRAIN])
    got = m5.select_split(raw, raw_per_class=RAW, train_slice=TRAIN, staged=STAGED)["cdm"]
    assert got["staged"] == train[:STAGED]


def test_select_split_rejects_wrong_raw_count(tmp_path):
    raw = _raw_root(tmp_path, per_class=RAW - 1)
    with pytest.raises(ValueError, match="expected"):
        m5.select_split(raw, raw_per_class=RAW, train_slice=TRAIN, staged=STAGED)


def test_verify_train_dir_accepts_matching_set_and_checks_digest(tmp_path):
    raw = _raw_root(tmp_path)
    train, split = _staged(tmp_path, raw)
    digest = m5.verify_train_dir(train, split, None)
    assert digest == m5.canonical_train_digest(train)
    assert m5.verify_train_dir(train, split, digest) == digest
    with pytest.raises(ValueError, match="digest"):
        m5.verify_train_dir(train, split, "0" * 64)


def test_verify_train_dir_rejects_wrong_files_and_changed_bytes(tmp_path):
    raw = _raw_root(tmp_path)
    train, split = _staged(tmp_path, raw)
    victim = sorted(train.glob("*.npy"))[0]
    victim.unlink()
    with pytest.raises(ValueError, match="deterministic split"):
        m5.verify_train_dir(train, split, None)

    train2 = tmp_path / "train2"
    m5.stage_files([p for c in m5.CLASSES for p in split[c]["staged"]], train2)
    target = sorted(train2.glob("*.npy"))[0]
    arr = np.load(target)
    target.unlink()  # may be a symlink: replace by a modified copy
    np.save(target, arr + 1.0)
    with pytest.raises(ValueError, match="differs from the raw"):
        m5.verify_train_dir(train2, split, None)


def test_canonical_digest_is_independent_of_listing_order(tmp_path):
    d = tmp_path / "d"
    d.mkdir()
    for name in ("b.npy", "a.npy"):
        np.save(d / name, np.arange(3, dtype=np.float32))
    expected = m5.sha256(
        "".join(f"{m5.sha256_file(d / n)}  {n}\n" for n in ("a.npy", "b.npy")).encode()
    ).hexdigest()
    assert m5.canonical_train_digest(d) == expected


def _probs(n_per_class=100, k=3, sharp=6.0, seed=0):
    rng = np.random.default_rng(seed)
    labels = np.repeat(np.arange(k), n_per_class)
    logits = rng.normal(size=(len(labels), k))
    logits[np.arange(len(labels)), labels] += 1.5
    z = logits * sharp / 2  # overconfident
    z -= z.max(axis=1, keepdims=True)
    p = np.exp(z)
    return p / p.sum(axis=1, keepdims=True), labels


def test_halves_are_stratified_disjoint_and_deterministic():
    _, labels = _probs()
    a, b = m5.halves(labels, 3)
    assert not set(a) & set(b) and len(a) + len(b) == len(labels)
    for c in range(3):
        assert (labels[a] == c).sum() == (labels[b] == c).sum()
    a2, b2 = m5.halves(labels, 3)
    assert (a == a2).all() and (b == b2).all()
    assert not np.array_equal(a, m5.halves(labels, 4)[0])


def test_split_half_temperature_scores_held_out_and_improves_nll():
    probs, labels = _probs()
    out = m5.split_half_temperature(probs, labels, seed=1)
    assert [f["fold"] for f in out["folds"]] == ["fit_A_score_B", "fit_B_score_A"]
    for f in out["folds"]:
        assert f["available"] and f["n_fit"] == f["n_score"] == 150
        assert f["temperature"] > 1.0  # overconfident model -> cool down
        assert f["after"]["nll"] < f["before"]["nll"]
    # the "before" numbers are the raw scores on the scored half, not on the fit half
    ia, ib = m5.halves(labels, 1)
    assert out["folds"][0]["before"]["nll"] == pytest.approx(
        m5.compute_nll(probs[ib], labels[ib])
    )


def test_pooled_metrics_score_every_image_once_with_the_other_halfs_temperature():
    probs, labels = _probs()
    out = m5.split_half_temperature(probs, labels, seed=1)
    ia, ib = m5.halves(labels, 1)
    cross = np.empty_like(probs)
    cross[ib] = m5._scale(probs[ib], out["folds"][0]["temperature"])
    cross[ia] = m5._scale(probs[ia], out["folds"][1]["temperature"])
    pooled = out["pooled"]
    assert pooled["n"] == len(labels)
    assert pooled["before"]["ece"] == pytest.approx(m5.compute_ece(probs, labels))
    assert pooled["after"]["ece"] == pytest.approx(m5.compute_ece(cross, labels))
    # per-fold values are kept next to the pooled ones
    assert out["mean"]["after_ece"] == pytest.approx(
        np.mean([f["after"]["ece"] for f in out["folds"]])
    )


def test_each_fold_temperature_is_fitted_on_its_own_half_only():
    probs, labels = _probs()
    ia, ib = m5.halves(labels, 1)
    probs = probs.copy()
    probs[ib] = m5._scale(probs[ib], 0.5)  # half B is much more over-confident
    t_a = m5.fit_temperature_scaling(probs[ia], labels[ia], split="val")["temperature"]
    t_b = m5.fit_temperature_scaling(probs[ib], labels[ib], split="val")["temperature"]
    assert t_a != pytest.approx(t_b, rel=0.05)
    out = m5.split_half_temperature(probs, labels, seed=1)
    assert out["folds"][0]["temperature"] == pytest.approx(t_a)  # fitted on A, scores B
    assert out["folds"][1]["temperature"] == pytest.approx(t_b)  # fitted on B, scores A


def test_seed_row_maps_every_field_from_its_own_source():
    report = {"summary": {"accuracy": 0.11, "ece": 0.12, "brier_score": 0.13, "nll": 0.14}}
    split_half = {
        "mean": {
            "temperature": 1.5,
            "before_ece": 0.21, "after_ece": 0.22,
            "before_nll": 0.23, "after_nll": 0.24,
            "before_brier": 0.25, "after_brier": 0.26,
        },
        "pooled": {"before": {"ece": 0.31}, "after": {"ece": 0.32}},
    }
    assert m5.seed_row(7, report, split_half) == {
        "seed": 7,
        "accuracy": 0.11, "ece": 0.12, "brier": 0.13, "nll": 0.14,
        "heldout_ece_before": 0.21, "heldout_ece_after": 0.22,
        "heldout_nll_before": 0.23, "heldout_nll_after": 0.24,
        "heldout_brier_before": 0.25, "heldout_brier_after": 0.26,
        "pooled_ece_before": 0.31, "pooled_ece_after": 0.32,
        "temperature": 1.5,
    }


def test_split_half_temperature_reports_unavailable_when_too_small():
    probs, labels = _probs(n_per_class=6)  # 9 per half < MIN_TEMPERATURE_FIT_SAMPLES
    out = m5.split_half_temperature(probs, labels, seed=0)
    assert all(not f["available"] and f["after"] is None for f in out["folds"])
    assert out["mean"]["temperature"] is None and out["mean"]["after_nll"] is None
    assert out["pooled"] is None


def test_scale_with_unit_temperature_is_identity():
    probs, _ = _probs()
    assert np.allclose(m5._scale(probs, 1.0), probs, atol=1e-9)


def test_probabilities_payload_is_readable_by_run_calibration(tmp_path):
    probs, labels = _probs(n_per_class=10)
    names = [f"{m5.CLASSES[y]}_{i:05d}.npy" for i, y in enumerate(labels)]
    payload = m5.probabilities_payload(
        split="validation", class_names=list(m5.CLASSES), filenames=names, probs=probs,
        labels=labels.tolist(), predictions=probs.argmax(1).tolist(), metadata={"seed": 0},
    )
    assert payload["schema_version"] == 2
    path = tmp_path / "s0_probabilities.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    load_probabilities_artifact(path)
    out = tmp_path / "cal.json"
    assert run_calibration.main(
        ["--probabilities-json", str(path), "--out", str(out), "--fit-temperature",
         "--bootstrap-replicates", "20"]
    ) == 0
    assert json.loads(out.read_text())["summary"]["num_samples"] == len(labels)


def test_probabilities_payload_rejects_label_filename_mismatch():
    probs, labels = _probs(n_per_class=2)
    names = ["cdm_00000.npy"] * len(labels)  # wrong class prefixes
    with pytest.raises(ValueError, match="does not match"):
        m5.probabilities_payload(
            split="validation", class_names=list(m5.CLASSES), filenames=names, probs=probs,
            labels=labels.tolist(), predictions=probs.argmax(1).tolist(), metadata={},
        )


def test_summarize_reports_mean_values_and_t_interval():
    rows = [{"seed": s, **{k: 0.1 * (s + 1) for k in m5.SUMMARY_METRICS}} for s in range(5)]
    out = m5.summarize(rows)["ece"]
    assert out["n"] == 5 and out["values"] == pytest.approx([0.1, 0.2, 0.3, 0.4, 0.5])
    assert out["mean"] == pytest.approx(0.3) and out["ci95"] is not None
    two = m5.summarize(rows[:2])["ece"]
    assert two["ci95"] is None and two["n"] == 2  # no interval below 3 seeds


def test_parse_seeds():
    assert m5.parse_seeds("0,1, 2") == [0, 1, 2]
    for bad in ("", "1,1", "-1", "a"):
        with pytest.raises(Exception):
            m5.parse_seeds(bad)


def test_run_end_to_end_on_tiny_data(tmp_path, monkeypatch):
    raw = _raw_root(tmp_path)
    train, _ = _staged(tmp_path, raw)
    out = tmp_path / "out"
    summary = m5.run(
        raw_root=raw, train_dir=train, out_dir=out, seeds=[0, 1], epochs=1, device="cpu",
        bootstrap_replicates=10, expected_digest=None,
        raw_per_class=RAW, train_slice=TRAIN, staged=STAGED,
    )
    assert not (out / "INCOMPLETE").exists()
    assert summary["across_seeds"]["accuracy"]["n"] == 2
    for seed in (0, 1):
        sdir = out / f"seed{seed}"
        art = load_probabilities_artifact(sdir / "val_probabilities.json")
        assert art["probabilities"].shape == (3 * (RAW - TRAIN), 3)
        names = art["sample_filenames"]
        assert len(set(names)) == len(names)
        # validation never contains a training image
        assert not set(names) & {p.name for p in train.glob("*.npy")}
        assert (sdir / "model.pt").is_file()
        cal = json.loads((sdir / "val_calibration.json").read_text())
        # the report names its source relative to --out-dir, never as a local path
        assert cal["provenance"]["source_probabilities_json"] == f"seed{seed}/val_probabilities.json"
        assert (sdir / "split_half_temperature.json").is_file()
    saved = json.loads((out / "summary.json").read_text())
    assert saved["seeds"] == [0, 1] and saved["epochs"] == 1
    for meta in saved["seed_metadata"]:
        # the #360 training config and architecture, unchanged (augment on, no early stop)
        assert meta["training_config"] == shift.default_training_config(epochs=1).model_dump(mode="json")
        assert meta["architecture"] == shift.default_cnn_architecture().model_dump(mode="json")
        assert {"train_accuracy", "final_loss"} <= set(meta["train_metrics"])
    assert saved["seed_metadata"][0]["training_config"]["early_stop_patience"] == 0
    assert saved["seed_metadata"][0]["training_config"]["epochs"] == 1
    # an existing output directory is never reused
    with pytest.raises(FileExistsError):
        m5.run(raw_root=raw, train_dir=train, out_dir=out, seeds=[0], epochs=1, device="cpu",
               expected_digest=None, raw_per_class=RAW, train_slice=TRAIN, staged=STAGED)


def test_run_refuses_a_wrong_training_set_before_training(tmp_path):
    raw = _raw_root(tmp_path)
    train, _ = _staged(tmp_path, raw)
    out = tmp_path / "out"
    with pytest.raises(ValueError, match="digest"):
        m5.run(raw_root=raw, train_dir=train, out_dir=out, seeds=[0], epochs=1, device="cpu",
               raw_per_class=RAW, train_slice=TRAIN, staged=STAGED)  # default (real) digest
    assert not out.exists()


def test_default_config_is_the_fixed_360_config():
    cfg = m5.default_training_config()
    assert (cfg.epochs, cfg.early_stop_patience, cfg.batch_size) == (25, 0, 32)
    assert m5.default_cnn_architecture().name == "cnn_medium_s4"
