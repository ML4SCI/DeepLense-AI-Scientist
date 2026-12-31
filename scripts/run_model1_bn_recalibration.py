"""Standalone training-free BatchNorm recalibration runner for ML4SCI #783.

Reuses ``scripts/run_model1_calibration_seeds.py`` (#717 / #785) directly for split
selection, ``train_1800`` digest verification, and schema-v2 ``val_probabilities.json``
serialization, keeping all learnable parameters and BN affine weights frozen.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from scripts import recalibrate_bn as rbn  # noqa: E402


def _eval_probs(model: Any, images: np.ndarray, *, batch_size: int = 128, device: str = "cpu") -> np.ndarray:
    import torch

    model.eval()
    probs_out = []
    with torch.no_grad():
        for start in range(0, images.shape[0], batch_size):
            x = torch.as_tensor(images[start : start + batch_size], dtype=torch.float32, device=device)
            p = torch.softmax(model(x), dim=1).detach().cpu().numpy()
            probs_out.append(p)
    return np.concatenate(probs_out, axis=0)


def _compute_metrics(probs: np.ndarray, labels: np.ndarray, calib_mod: Any) -> dict[str, Any]:
    preds = probs.argmax(axis=1)
    n_classes = probs.shape[1]
    recalls = {}
    for c in range(n_classes):
        m = labels == c
        recalls[c] = float((preds[m] == c).mean()) if m.any() else 0.0
    shares = [float((preds == c).mean()) for c in range(n_classes)]
    return {
        "accuracy": float((preds == labels).mean()),
        "ece": float(calib_mod.compute_ece(probs, labels)),
        "brier": float(calib_mod.compute_multiclass_brier(probs, labels)),
        "nll": float(calib_mod.compute_nll(probs, labels)),
        "per_class_recall": recalls,
        "predicted_shares": shares,
    }


def _ensemble_metrics(probs_by_seed: dict[int, np.ndarray], labels: np.ndarray, calib_mod: Any) -> dict[str, Any]:
    stack = np.stack([probs_by_seed[s] for s in sorted(probs_by_seed)], axis=0)
    mean_probs = stack.mean(axis=0)
    preds = stack.argmax(axis=2)  # (S, N)
    n_seeds, n_samples = preds.shape
    pair_disagree = []
    for i in range(n_seeds):
        for j in range(i + 1, n_seeds):
            pair_disagree.append(float((preds[i] != preds[j]).mean()))
    return {
        "ensemble_prob_avg": _compute_metrics(mean_probs, labels, calib_mod),
        "mean_pairwise_disagreement": float(np.mean(pair_disagree)) if pair_disagree else 0.0,
        "n_seeds": n_seeds,
        "n_samples": n_samples,
    }


def run_recalibration_study(
    *,
    repo_root: Path,
    raw_root: Path,
    train_dir: Path,
    checkpoints_dir: Path,
    out_dir: Path,
    seeds: list[int],
    expected_hashes: dict[int, str],
    device: str = "cpu",
    run_sensitivities: bool = True,
) -> dict[str, Any]:
    """Execute fail-closed ORIG + RE-BN-primary (+ optional sensitivities) without mutating inputs."""
    if out_dir.exists():
        raise FileExistsError(f"{out_dir} already exists; choose a fresh output directory.")

    # Fail-closed hash verification BEFORE any imports/loads or mkdir
    verified_hashes: dict[int, str] = {}
    ckpt_paths: dict[int, Path] = {}
    for s in seeds:
        p = checkpoints_dir / f"cnn_medium_s4_seed{s}.pt"
        if s not in expected_hashes:
            raise ValueError(f"Missing expected SHA-256 for seed {s}")
        verified_hashes[s] = rbn.verify_checkpoint_hash(p, expected_hashes[s])
        ckpt_paths[s] = p

    if str(repo_root) not in sys.path:
        sys.path.insert(0, str(repo_root))

    import torch

    from dlens.tools import _calibration as calib_mod
    from dlens.tools._seed_intervals import seed_interval
    from dlens.tools._torch_backends import _normalize_images, build_model
    from scripts import run_model1_calibration_seeds as m1_calib
    from scripts.eval_model1_distribution_shift import CLASSES, default_cnn_architecture

    split = m1_calib.select_split(raw_root)
    train_digest = m1_calib.verify_train_dir(train_dir, split, m1_calib.EXPECTED_TRAIN_DIGEST)

    # Load train_1800 in both:
    # - trainer order (no_sub, cdm, axion — matching _load_images / iter_class_files)
    # - flat filename sorted order (axion, cdm, no_sub — for sorted sensitivity control)
    from dlens.tools._dataset_discovery import iter_class_files

    train_files_trainer = [Path(fp) for _, files in iter_class_files(str(train_dir), CLASSES) for fp in files]
    train_files_alpha = sorted(train_dir.glob("*.npy"), key=lambda p: p.name)
    # Keep each class sorted by filename so order matches _iter_class_files(val_dir, CLASSES)
    val_files = [f for cls in CLASSES for f in sorted(split[cls]["val"], key=lambda p: p.name)]
    val_names = [f.name for f in val_files]
    val_labels = np.array([ci for ci, cls in enumerate(CLASSES) for _ in split[cls]["val"]], dtype=np.int64)

    def _load_stack(paths: list[Path]) -> np.ndarray:
        arrs = []
        for p in paths:
            a = np.load(p, allow_pickle=True)
            if a.dtype == object:
                a = a[0]
            arrs.append(np.asarray(a, dtype=np.float32))
        return np.stack(arrs, axis=0)[:, None, :, :]

    train_raw_trainer = _load_stack(train_files_trainer)
    train_raw_alpha = _load_stack(train_files_alpha)
    val_raw = _load_stack(val_files)
    arch = default_cnn_architecture()

    # Frozen #783 protocol:
    # - RE-BN-primary: single fixed permutation (default_rng(783)) on the 1,800 files sorted
    #   by name (axion, cdm, no_sub), split into 8 equal batches of 225, reset + momentum=None.
    # - Replay controls (#1195): start from saved averages, momentum=0.1, no reset (plus plain
    #   momentum=None average kept alongside for comparison).
    perm_alpha = np.random.default_rng(783).permutation(len(train_files_alpha))
    batch_class_counts = []
    for start in range(0, len(train_files_alpha), 225):
        names_b = [train_files_alpha[int(i)].name for i in perm_alpha[start : start + 225]]
        batch_class_counts.append({
            cls: sum(1 for nm in names_b if nm.startswith(f"{cls}_")) for cls in CLASSES
        })

    recipes = [("RE-BN-primary", "cumulative", {"source": "alpha", "batch_size": 225, "shuffle_seed": 783, "augment": False})]
    if run_sensitivities:
        recipes.extend([
            ("sens-sorted-alpha-bs256", "cumulative", {"source": "alpha", "batch_size": 256, "shuffle_seed": None, "augment": False}),
            ("sens-sorted-alpha-bs225", "cumulative", {"source": "alpha", "batch_size": 225, "shuffle_seed": None, "augment": False}),
            ("sens-bs32-sorted", "cumulative", {"source": "trainer", "batch_size": 32, "shuffle_seed": None, "augment": False}),
            ("sens-shuffle-0-bs225", "cumulative", {"source": "alpha", "batch_size": 225, "shuffle_seed": 0, "augment": False}),
            ("sens-shuffle-1-bs225", "cumulative", {"source": "alpha", "batch_size": 225, "shuffle_seed": 1, "augment": False}),
            ("sens-shuffle-2-bs225", "cumulative", {"source": "alpha", "batch_size": 225, "shuffle_seed": 2, "augment": False}),
            ("sens-exact-pop", "exact", {"source": "alpha", "batch_size": 256, "augment": False}),
            ("sens-d4-bs225", "cumulative", {"source": "alpha", "batch_size": 225, "shuffle_seed": 783, "augment": True}),
            ("replay-turns-mom01", "replay", {"source": "trainer", "epochs": 25, "batch_size": 32, "apply_turns": True, "reset_stats": False, "momentum": 0.1}),
            ("replay-upright-mom01", "replay", {"source": "trainer", "epochs": 25, "batch_size": 32, "apply_turns": False, "reset_stats": False, "momentum": 0.1}),
            ("replay-turns-plain", "replay", {"source": "trainer", "epochs": 25, "batch_size": 32, "apply_turns": True, "reset_stats": True, "momentum": None}),
            ("replay-upright-plain", "replay", {"source": "trainer", "epochs": 25, "batch_size": 32, "apply_turns": False, "reset_stats": True, "momentum": None}),
        ])

    results: dict[str, Any] = {
        "train_digest": train_digest,
        "primary_protocol": {
            "source_order": "filename_sorted_alpha (axion, cdm, no_sub)",
            "batch_size": 225,
            "n_batches": 8,
            "shuffle_seed": 783,
            "augment": False,
            "reset_stats": True,
            "momentum": None,
            "batch_class_counts": batch_class_counts,
        },
        "replay_thresholds": {"close_tol": 0.03, "better_tol": 0.05},
        "seeds": seeds,
        "verified_checkpoints": verified_hashes,
        "recipes": {},
        "train_mode_diagnostic": {},
    }
    probs_by_recipe: dict[str, dict[int, np.ndarray]] = {"ORIG": {}}
    for rname, _, _ in recipes:
        probs_by_recipe[rname] = {}

    for s in seeds:
        print(f"[{checkpoints_dir.name}] seed {s} ...", flush=True)
        ckpt = torch.load(ckpt_paths[s], map_location=device, weights_only=True)
        model = build_model(arch, dropout=float(ckpt["dropout"])).to(device)
        model.load_state_dict(ckpt["state_dict"])
        model.eval()
        mean, std = float(ckpt["mean"]), float(ckpt["std"])
        x_train_trainer = _normalize_images(train_raw_trainer, mean, std)
        x_train_alpha = _normalize_images(train_raw_alpha, mean, std)
        x_val = _normalize_images(val_raw, mean, std)

        p_orig = _eval_probs(model, x_val, device=device)
        probs_by_recipe["ORIG"][s] = p_orig

        # Diagnostic only (track_running_stats=False on clone)
        logits_diag = rbn.train_mode_diagnostic(model, x_val, batch_size=32, device=device)
        diag_probs = np.exp(logits_diag - logits_diag.max(axis=1, keepdims=True))
        diag_probs /= diag_probs.sum(axis=1, keepdims=True)
        results["train_mode_diagnostic"][str(s)] = {
            "warning": "DIAGNOSTIC ONLY — uses eval-batch moments; never report as held-out accuracy",
            "metrics": _compute_metrics(diag_probs, val_labels, calib_mod),
        }

        before_sd = rbn.snapshot_state(model)
        for rname, kind, kw in recipes:
            x_base = x_train_alpha if kw["source"] == "alpha" else x_train_trainer
            if kind == "cumulative":
                x_cal = rbn.d4_augment_array(x_base) if kw["augment"] else x_base
                recal = rbn.recalibrate_bn_cumulative(
                    model, x_cal, batch_size=kw["batch_size"], shuffle_seed=kw["shuffle_seed"], device=device
                )
            elif kind == "exact":
                x_cal = rbn.d4_augment_array(x_base) if kw["augment"] else x_base
                recal = rbn.recalibrate_bn_exact_population(
                    model, x_cal, batch_size=kw["batch_size"], device=device
                )
            else:
                recal, _ = rbn.replay_last_epoch_bn(
                    model,
                    x_base,
                    base_seed=s,
                    epochs=kw["epochs"],
                    batch_size=kw["batch_size"],
                    apply_turns=kw["apply_turns"],
                    reset_stats=kw["reset_stats"],
                    momentum=kw["momentum"],
                    device=device,
                )
            probs_by_recipe[rname][s] = _eval_probs(recal, x_val, device=device)
            if rname == "RE-BN-primary":
                results.setdefault("primary_buffer_drift", {})[str(s)] = rbn.bn_buffer_drift(
                    before_sd, rbn.snapshot_state(recal)
                )

        # Re-verify original checkpoint bytes were never touched
        rbn.verify_checkpoint_hash(ckpt_paths[s], expected_hashes[s])

    # Summarize ORIG + each recipe + paired deltas vs ORIG
    for rname in probs_by_recipe:
        per_seed = {str(s): _compute_metrics(probs_by_recipe[rname][s], val_labels, calib_mod) for s in seeds}
        accs = [per_seed[str(s)]["accuracy"] for s in seeds]
        entry: dict[str, Any] = {
            "per_seed": per_seed,
            "accuracy_interval": seed_interval(accs),
            "ensemble": _ensemble_metrics(probs_by_recipe[rname], val_labels, calib_mod),
        }
        if rname != "ORIG":
            deltas = [
                per_seed[str(s)]["accuracy"] - results["recipes"]["ORIG"]["per_seed"][str(s)]["accuracy"]
                for s in seeds
            ]
            entry["delta_acc_vs_orig"] = {str(s): d for s, d in zip(seeds, deltas)}
            entry["delta_acc_interval"] = seed_interval(deltas)
        results["recipes"][rname] = entry

    if "replay-turns-mom01" in results["recipes"] and "replay-upright-mom01" in results["recipes"]:
        readings = {}
        for s in seeds:
            o = results["recipes"]["ORIG"]["per_seed"][str(s)]["accuracy"]
            t = results["recipes"]["replay-turns-mom01"]["per_seed"][str(s)]["accuracy"]
            u = results["recipes"]["replay-upright-mom01"]["per_seed"][str(s)]["accuracy"]
            readings[str(s)] = {
                "orig": o,
                "turns_mom01": t,
                "upright_mom01": u,
                "outcome": rbn.classify_replay_outcome(o, t, u),
            }
        results["replay_reading_mom01"] = readings

    preds_orig = {f"seed{s}": probs_by_recipe["ORIG"][s].argmax(axis=1) for s in seeds}
    results["orig_misclassification_overlap"] = rbn.misclassification_overlap_matrix(
        preds_orig, val_labels, list(CLASSES)
    )

    out_dir.mkdir(parents=True, exist_ok=False)
    for s in seeds:
        sdir = out_dir / f"seed{s}"
        sdir.mkdir()
        p_rebn = probs_by_recipe["RE-BN-primary"][s]
        payload = m1_calib.probabilities_payload(
            split="validation",
            class_names=list(CLASSES),
            filenames=val_names,
            probs=p_rebn,
            labels=val_labels.tolist(),
            predictions=p_rebn.argmax(axis=1).tolist(),
            metadata={
                "model": "cnn_medium_s4",
                "seed": s,
                "recipe": "RE-BN-primary",
                "source_checkpoint_sha256": verified_hashes[s],
                "train_dir_digest": train_digest,
                "recal_batch_size": 225,
                "recal_shuffle_seed": 783,
                "recal_augment": False,
                "device": device,
            },
        )
        (sdir / "val_probabilities.json").write_text(json.dumps(payload, indent=2) + "\n")
    (out_dir / "bn_recalibration_summary.json").write_text(json.dumps(results, indent=2) + "\n")
    return results


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Training-free BN recalibration runner (#783)")
    p.add_argument("--repo-root", type=Path, required=True)
    p.add_argument("--raw-root", type=Path, required=True)
    p.add_argument("--train-dir", type=Path, required=True)
    p.add_argument("--checkpoints-dir", type=Path, required=True)
    p.add_argument("--hashes-json", type=Path, required=True, help="JSON mapping seed int/str -> expected sha256")
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--seeds", default="0,1,2,3,4")
    p.add_argument("--device", default="cpu")
    p.add_argument("--no-sensitivities", action="store_true")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    raw_hashes = json.loads(args.hashes_json.read_text())
    expected_hashes = {int(k): v for k, v in raw_hashes.items()}
    run_recalibration_study(
        repo_root=args.repo_root,
        raw_root=args.raw_root,
        train_dir=args.train_dir,
        checkpoints_dir=args.checkpoints_dir,
        out_dir=args.out_dir,
        seeds=seeds,
        expected_hashes=expected_hashes,
        device=args.device,
        run_sensitivities=not args.no_sensitivities,
    )
    print(f"Wrote {args.out_dir / 'bn_recalibration_summary.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
