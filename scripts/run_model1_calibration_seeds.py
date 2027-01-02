"""Train ``cnn_medium_s4`` over several seeds and write calibration-ready predictions (#426).

``run_multi_seed.py`` saves predictions without ``schema_version``, so
``run_calibration.py`` stops on them, and ``run_classification.py`` (the only writer of
the supported format) needs an LLM. This script closes that gap without LLM calls:
for every seed it trains the fixed Model I configuration from
``eval_model1_distribution_shift.py`` (25 epochs, no early stopping) on the staged
1,800-image nominal set, scores the held-out validation images, and writes

* ``seed<N>/val_probabilities.json``: schema v2, readable by ``run_calibration.py``;
* ``seed<N>/val_calibration.json``: the existing calibration report (ECE with 10 bins,
  Brier, NLL, reliability data, paired bootstrap intervals; the temperature fit in it is
  in-sample, as ``run_calibration.py`` states);
* the same report's split-half temperature scaling, fitted on one half of validation and
  scored on the other (both directions), stored in ``seed<N>/split_half_temperature.json``;
* ``seed<N>/model.pt``: the checkpoint, for ``run_saliency.py``;
* ``summary.json``: mean, all values and the Student-t interval across seeds
  (``dlens.tools._seed_intervals``), plus the settings, versions and hashes.

Existing scripts and outputs are not changed.

``--checkpoints-dir`` (opt-in, #717) scores existing checkpoints instead of training. It
takes the layout of the evaluator's ``--checkpoints-dir`` (#624): a ``checkpoints/``
folder with ``cnn_medium_s4_seed<N>.pt`` and ``radial_baseline.npz``, next to the parent
evaluation ``manifest.json``. The evaluator's own checks run before anything is written:
every file must match the parent manifest by SHA-256 (so a folder that mixes
checkpoints from different runs is refused), the manifest's training set and config must
match ``--train-dir`` and ``--epochs``, and each checkpoint must have the same
architecture, class order, dropout and training-set normalisation. The outputs are the
same files as a trained run; only each seed's metadata differs, naming the reused
checkpoint in place of the training details.

Data (see ``docs/model1_distribution_shift.md``): ``--raw-root`` holds ``no_sub/``,
``cdm/`` and ``axion/`` with 3,600 generated images each; ``--train-dir`` is the staged
1,800-image set (first 600 sorted files of the 2,400-image ``train`` slice of
``default_rng(20261213).permutation``). Validation is the remaining 1,200 images per
class. The staged set is checked against its documented SHA-256 digest and against the
raw files before anything is trained. Byte-identical overlap with the selected
validation files is rejected before creating outputs, for both training and reuse.

    uv run python scripts/run_model1_calibration_seeds.py \\
        --raw-root ~/model1-raw --train-dir ~/model1-nominal-train-1800 \\
        --out-dir ~/model1-measured-run

    uv run python scripts/run_model1_calibration_seeds.py \\
        --raw-root ~/model1-raw --train-dir ~/model1-nominal-train-1800 \\
        --checkpoints-dir ~/shift360_model1_checkpoints/checkpoints \\
        --out-dir ~/model1-reused-checkpoints
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import shutil
import sys
import tempfile
import time
from hashlib import sha256
from pathlib import Path
from typing import Any

import numpy as np

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:  # allow `python scripts/...` as well as `-m`/pytest
    sys.path.insert(0, str(_ROOT))

from dlens.schemas._model_design import MAX_EPOCHS  # noqa: E402
from dlens.tools._calibration import (  # noqa: E402
    DEFAULT_LOG_EPS,
    build_calibration_report,
    compute_ece,
    compute_multiclass_brier,
    compute_nll,
    fit_temperature_scaling,
    validate_probabilities_payload,
)
from dlens.tools._seed_intervals import seed_interval  # noqa: E402
from dlens.tools._torch_backends import (  # noqa: E402
    TorchInferBackend,
    TorchTrainBackend,
    check_device,
)
from dlens.tools._training import _iter_class_files, build_dataset_ref  # noqa: E402
from scripts.eval_model1_distribution_shift import (  # noqa: E402
    CLASSES,
    IMAGE_SHAPE,
    _expected_cnn_stats,
    _load_images_from_dir,
    _validate_reused_cnn_checkpoint,
    _validate_reused_parent_manifest,
    default_cnn_architecture,
    default_training_config,
    load_and_verify_train_dir,
)

SPLIT_SEED = 20261213
RAW_PER_CLASS = 3600
TRAIN_SLICE_PER_CLASS = 2400
STAGED_PER_CLASS = 600
EXPECTED_TRAIN_DIGEST = "88738158b813e36cb2699b7d1c0e1520a69aa75a4bde90146ec7319e96c80c35"
DEFAULT_SEEDS = (0, 1, 2, 3, 4)
DEFAULT_BOOTSTRAP_REPLICATES = 1000
SUMMARY_METRICS = (
    "accuracy", "ece", "brier", "nll",
    "heldout_ece_before", "heldout_ece_after",
    "heldout_nll_before", "heldout_nll_after",
    "heldout_brier_before", "heldout_brier_after",
    "pooled_ece_before", "pooled_ece_after",
    "temperature",
)


def sha256_file(path: Path) -> str:
    return sha256(path.read_bytes()).hexdigest()


def canonical_train_digest(train_dir: Path) -> str:
    """Digest of ``<sha256>  <name>\\n`` lines over the sorted ``*.npy`` files."""
    files = sorted((p for p in train_dir.glob("*.npy") if p.is_file()), key=lambda p: p.name)
    lines = [f"{sha256_file(p)}  {p.name}\n" for p in files]
    return sha256("".join(lines).encode("utf-8")).hexdigest()


def select_split(
    raw_root: Path,
    *,
    raw_per_class: int = RAW_PER_CLASS,
    train_slice: int = TRAIN_SLICE_PER_CLASS,
    staged: int = STAGED_PER_CLASS,
    split_seed: int = SPLIT_SEED,
) -> dict[str, dict[str, list[Path]]]:
    """Per class: ``staged`` (first sorted files of the train slice) and ``val`` (the rest)."""
    out: dict[str, dict[str, list[Path]]] = {}
    for cls in CLASSES:
        files = sorted((raw_root / cls).glob("*.npy"))
        if len(files) != raw_per_class:
            raise ValueError(f"{raw_root / cls}: expected {raw_per_class} files, got {len(files)}")
        order = np.random.default_rng(split_seed).permutation(len(files))
        train = sorted(files[int(i)] for i in order[:train_slice])
        train_set = set(train)
        val = [f for f in files if f not in train_set]
        if len(val) != raw_per_class - train_slice:
            raise AssertionError("validation size mismatch")
        out[cls] = {"staged": train[:staged], "val": val}
    return out


def verify_train_dir(train_dir: Path, split: dict[str, dict[str, list[Path]]], expected_digest: str | None) -> str:
    """Check the staged set matches the split, the raw bytes, and the documented digest."""
    digest = canonical_train_digest(train_dir)
    if expected_digest is not None and digest != expected_digest:
        raise ValueError(f"Training set digest {digest} != expected {expected_digest}")
    want = {p.name: p for cls in CLASSES for p in split[cls]["staged"]}
    have = {p.name for p in train_dir.glob("*.npy")}
    if have != set(want):
        raise ValueError(
            f"Training directory does not match the deterministic split: "
            f"{len(have - set(want))} unexpected, {len(set(want) - have)} missing files."
        )
    for name, raw in want.items():
        if sha256_file(train_dir / name) != sha256_file(raw):
            raise ValueError(f"{name}: staged file differs from the raw file")
    return digest


def verify_reused_checkpoints(
    checkpoints_dir: Path, *, train_dir: Path, val_files: list[Path], arch: Any, cfg: Any,
    seeds: list[int], staged: int,
) -> dict[int, dict[str, Any]]:
    """Run the evaluator's reuse checks (#624) on ``checkpoints_dir``; return one record per seed."""
    root = checkpoints_dir.resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"Reused checkpoints directory not found: {root}")
    radial = root / "radial_baseline.npz"
    if not radial.is_file():
        raise FileNotFoundError(f"Missing reused radial checkpoint: {radial}")
    cnn = {seed: root / f"cnn_medium_s4_seed{seed}.pt" for seed in seeds}
    for seed, path in cnn.items():
        if not path.is_file():
            raise FileNotFoundError(f"Missing reused CNN checkpoint for seed {seed}: {path}")
    # the evaluator's own reader, so the training records come in the order its manifest uses
    train_info = load_and_verify_train_dir(
        train_dir, {sha256_file(p) for p in val_files}, expected_per_class=staged)
    parent = _validate_reused_parent_manifest(
        root, train_records=train_info["records"], cfg=cfg, seeds=list(seeds),
        radial_path=radial, cnn_paths=cnn,
    )
    train_x, _ = _load_images_from_dir(train_info["dataset_ref"])
    mean, std = _expected_cnn_stats(train_x)
    out: dict[int, dict[str, Any]] = {}
    for seed, path in cnn.items():
        _validate_reused_cnn_checkpoint(path, arch=arch, cfg=cfg, expected_mean=mean, expected_std=std)
        out[seed] = {
            "path": path,
            "file": f"checkpoints/{path.name}",
            "sha256": sha256_file(path),
            "parent_manifest_sha256": parent["source_manifest_sha256"],
        }
    return out


def stage_files(files: list[Path], dest: Path) -> None:
    """Symlink (or copy where links are not allowed) ``files`` into ``dest``."""
    dest.mkdir(parents=True, exist_ok=False)
    for src in files:
        staged = dest / src.name
        if os.path.lexists(staged):
            raise FileExistsError(f"Refusing to overwrite {staged} with {src}")
        try:
            staged.symlink_to(src.resolve())
        except OSError:
            shutil.copy2(src, staged)


def probabilities_payload(
    *, split: str, class_names: list[str], filenames: list[str], probs: np.ndarray,
    labels: list[int], predictions: list[int], metadata: dict[str, Any],
) -> dict[str, Any]:
    """Schema-v2 artifact, validated through the same loader ``run_calibration.py`` uses."""
    p = np.asarray(probs, dtype=np.float64)
    p = p / p.sum(axis=1, keepdims=True)
    payload = {
        "schema_version": 2,
        "run_metadata": metadata,
        "dataset": {
            "split": split,
            "num_samples": int(p.shape[0]),
            "num_classes": len(class_names),
            "class_names": list(class_names),
            "class_to_index": {n: i for i, n in enumerate(class_names)},
            "image_shape": list(IMAGE_SHAPE),
        },
        "sample_indices": list(range(int(p.shape[0]))),
        "sample_filenames": list(filenames),
        "probabilities": p.tolist(),
        "predictions": [int(x) for x in predictions],
        "true_labels": [int(x) for x in labels],
    }
    validate_probabilities_payload(payload)
    return payload


def _scale(probs: np.ndarray, temperature: float, eps: float = DEFAULT_LOG_EPS) -> np.ndarray:
    logits = np.log(np.clip(probs, eps, 1.0)) / temperature
    logits -= logits.max(axis=1, keepdims=True)
    e = np.exp(logits)
    return e / e.sum(axis=1, keepdims=True)


def _metrics(probs: np.ndarray, labels: np.ndarray) -> dict[str, float]:
    return {
        "ece": compute_ece(probs, labels),
        "brier": compute_multiclass_brier(probs, labels),
        "nll": compute_nll(probs, labels),
        "accuracy": float((probs.argmax(axis=1) == labels).mean()),
    }


def halves(labels: np.ndarray, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Deterministic class-stratified split of indices into two equal-size halves."""
    rng = np.random.default_rng(seed)
    a: list[int] = []
    b: list[int] = []
    for c in np.unique(labels):
        idx = rng.permutation(np.flatnonzero(labels == c))
        mid = len(idx) // 2
        a.extend(idx[:mid].tolist())
        b.extend(idx[mid:].tolist())
    return np.array(sorted(a)), np.array(sorted(b))


def split_half_temperature(probs: np.ndarray, labels: np.ndarray, seed: int) -> dict[str, Any]:
    """Fit T on one half of validation, score on the other, both directions."""
    ia, ib = halves(labels, seed)
    folds = []
    for name, fit, test in (("fit_A_score_B", ia, ib), ("fit_B_score_A", ib, ia)):
        fit_res = fit_temperature_scaling(probs[fit], labels[fit], split="val")
        before = _metrics(probs[test], labels[test])
        if not fit_res.get("available"):
            folds.append({"fold": name, "available": False, "before": before, "after": None,
                          "temperature": None, "n_fit": int(len(fit)), "n_score": int(len(test))})
            continue
        t = float(fit_res["temperature"])
        after = _metrics(_scale(probs[test], t), labels[test])
        folds.append({"fold": name, "available": True, "temperature": t, "before": before,
                      "after": after, "n_fit": int(len(fit)), "n_score": int(len(test))})
    ok = [f for f in folds if f["available"]]

    # ECE is biased upward on fewer samples, so also score every image once, with the
    # temperature fitted on the other half, and compute the metrics on all of them.
    pooled: dict[str, Any] | None = None
    if len(ok) == len(folds):
        crossfit = np.empty_like(probs, dtype=np.float64)
        for f, test in zip(folds, (ib, ia)):
            crossfit[test] = _scale(probs[test], f["temperature"])
        pooled = {"n": int(len(labels)), "before": _metrics(probs, labels),
                  "after": _metrics(crossfit, labels)}

    def mean(group: str, key: str) -> float | None:
        return float(np.mean([f[group][key] for f in ok])) if ok else None

    return {
        "method": "scalar_temperature_scaling",
        "halving_seed": int(seed),
        "folds": folds,
        "pooled": pooled,
        "mean": {
            "temperature": float(np.mean([f["temperature"] for f in ok])) if ok else None,
            **{f"{g}_{k}": mean(g, k) for g in ("before", "after") for k in ("ece", "brier", "nll")},
        },
        "note": "T is fitted on one half and scored on the other; scores are held out from the fit.",
    }


def seed_row(seed: int, report: dict[str, Any], split_half: dict[str, Any]) -> dict[str, Any]:
    s = report["summary"]
    m = split_half["mean"]
    pooled = split_half.get("pooled") or {}
    return {
        "seed": seed,
        "accuracy": s["accuracy"],
        "ece": s["ece"],
        "brier": s["brier_score"],
        "nll": s["nll"],
        "heldout_ece_before": m.get("before_ece"), "heldout_ece_after": m.get("after_ece"),
        "heldout_nll_before": m.get("before_nll"), "heldout_nll_after": m.get("after_nll"),
        "heldout_brier_before": m.get("before_brier"), "heldout_brier_after": m.get("after_brier"),
        "pooled_ece_before": (pooled.get("before") or {}).get("ece"),
        "pooled_ece_after": (pooled.get("after") or {}).get("ece"),
        "temperature": m.get("temperature"),
    }


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    return {m: seed_interval([r.get(m) for r in rows]) for m in SUMMARY_METRICS}


def _write_json(path: Path, obj: Any) -> None:
    text = json.dumps(obj, indent=2, allow_nan=False) + "\n"
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(path)


def _versions() -> dict[str, Any]:
    import numpy
    import torch
    return {"python": platform.python_version(), "numpy": numpy.__version__,
            "torch": torch.__version__, "platform": platform.platform(), "machine": platform.machine()}


def run(
    *, raw_root: Path, train_dir: Path, out_dir: Path, seeds: list[int], epochs: int = 25,
    device: str | None = None, bootstrap_replicates: int = DEFAULT_BOOTSTRAP_REPLICATES,
    expected_digest: str | None = EXPECTED_TRAIN_DIGEST, raw_per_class: int = RAW_PER_CLASS,
    train_slice: int = TRAIN_SLICE_PER_CLASS, staged: int = STAGED_PER_CLASS,
    checkpoints_dir: Path | None = None,
) -> dict[str, Any]:
    if out_dir.exists():
        raise FileExistsError(f"{out_dir} already exists; choose a new output directory.")
    split = select_split(raw_root, raw_per_class=raw_per_class, train_slice=train_slice, staged=staged)
    digest = verify_train_dir(train_dir, split, expected_digest)
    train_files = [train_dir / p.name for cls in CLASSES for p in split[cls]["staged"]]
    train_by_hash = {sha256_file(p): p for p in train_files}
    val_files = [p for cls in CLASSES for p in split[cls]["val"]]
    for path in val_files:
        file_digest = sha256_file(path)
        if file_digest in train_by_hash:
            raise ValueError(
                f"Validation file {path} has the same content as training file "
                f"{train_by_hash[file_digest]} (sha256 {file_digest})."
            )
    arch = default_cnn_architecture()
    cfg = default_training_config(epochs=epochs)
    reused: dict[int, dict[str, Any]] | None = None
    if checkpoints_dir is not None:  # all checks run before anything is written
        reused = verify_reused_checkpoints(
            checkpoints_dir, train_dir=train_dir,
            val_files=val_files,
            arch=arch, cfg=cfg, seeds=seeds, staged=staged,
        )
    train_ref = build_dataset_ref(str(train_dir), list(CLASSES))
    out_dir.mkdir(parents=True)
    (out_dir / "INCOMPLETE").touch()
    rows: list[dict[str, Any]] = []
    seeds_meta: list[dict[str, Any]] = []
    infer = TorchInferBackend(device=device)
    with tempfile.TemporaryDirectory(prefix="dlens_m5_") as tmp:
        val_dir = Path(tmp) / "val"
        stage_files(val_files, val_dir)
        val_ref = build_dataset_ref(str(val_dir), list(CLASSES))
        val_names = [Path(fp).name for _, fs in _iter_class_files(str(val_dir), list(CLASSES)) for fp in fs]
        for seed in seeds:
            sdir = out_dir / f"seed{seed}"
            sdir.mkdir()
            ckpt = sdir / "model.pt"
            if reused is None:
                t0 = time.monotonic()
                res = TorchTrainBackend(
                    output_root=str(Path(tmp) / f"train{seed}"), device=device, seed=seed,
                ).train(train_ref, arch, cfg)
                train_s = time.monotonic() - t0
                shutil.copy2(res.weights_path, ckpt)
            else:
                shutil.copy2(reused[seed]["path"], ckpt)
            ckpt_sha = sha256_file(ckpt)
            if reused is not None and ckpt_sha != reused[seed]["sha256"]:
                raise ValueError(f"Reused checkpoint for seed {seed} changed after it was checked")
            t1 = time.monotonic()
            ir = infer.infer(str(ckpt), val_ref)
            infer_s = time.monotonic() - t1
            if reused is None:
                meta = {
                    "model": "cnn_medium_s4", "seed": seed, "training_run_id": res.run_id,
                    "inference_backend": ir.backend, "architecture": arch.model_dump(mode="json"),
                    "training_config": cfg.model_dump(mode="json"), "checkpoint_sha256": ckpt_sha,
                    "train_dir_digest": digest, "train_seconds": round(train_s, 3),
                    "infer_seconds": round(infer_s, 3), "epochs_run": res.epochs_run,
                    "train_metrics": dict(res.metrics),
                }
            else:
                meta = {
                    "model": "cnn_medium_s4", "seed": seed,
                    "reused_checkpoint": {k: reused[seed][k] for k in ("file", "sha256", "parent_manifest_sha256")},
                    "inference_backend": ir.backend, "architecture": arch.model_dump(mode="json"),
                    "training_config": cfg.model_dump(mode="json"), "checkpoint_sha256": ckpt_sha,
                    "train_dir_digest": digest, "infer_seconds": round(infer_s, 3),
                }
            payload = probabilities_payload(
                split="validation", class_names=list(CLASSES), filenames=val_names,
                probs=np.asarray(ir.probabilities), labels=list(ir.true_labels),
                predictions=list(ir.predictions), metadata=meta,
            )
            _write_json(sdir / "val_probabilities.json", payload)
            # relative to --out-dir, so the report holds no local path and can be committed as is
            report = build_calibration_report(
                payload, source_path=f"{sdir.name}/val_probabilities.json", fit_temperature=True,
                bootstrap_replicates=bootstrap_replicates, seed=0,
            )
            _write_json(sdir / "val_calibration.json", report)
            probs = np.asarray(payload["probabilities"], dtype=np.float64)
            labels = np.asarray(payload["true_labels"], dtype=np.int64)
            sh = split_half_temperature(probs, labels, seed=seed)
            _write_json(sdir / "split_half_temperature.json", sh)
            rows.append(seed_row(seed, report, sh))
            seeds_meta.append(meta)
            how = "reused checkpoint" if reused is not None else f"train {train_s:.0f}s"
            print(f"seed {seed}: {how} infer {infer_s:.0f}s acc={rows[-1]['accuracy']}", flush=True)
    summary = {
        "schema_version": 1, "model": "cnn_medium_s4", "seeds": list(seeds), "epochs": epochs,
        "validation": {"per_class": raw_per_class - train_slice, "source": "raw images outside the train slice"},
        "bootstrap_replicates": bootstrap_replicates, "train_dir_digest": digest,
        "device": device or "auto", "versions": _versions(),
        "rows": rows, "across_seeds": summarize(rows), "seed_metadata": seeds_meta,
    }
    _write_json(out_dir / "summary.json", summary)
    (out_dir / "INCOMPLETE").unlink()
    return summary


def parse_seeds(raw: str) -> list[int]:
    seeds = [int(s) for s in raw.split(",") if s.strip()]
    if not seeds or len(set(seeds)) != len(seeds) or any(s < 0 for s in seeds):
        raise argparse.ArgumentTypeError(f"invalid seed list {raw!r}")
    if any(seed >= 2**64 for seed in seeds):
        raise argparse.ArgumentTypeError("--seeds requires distinct unsigned 64-bit integers")
    return seeds


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--raw-root", required=True, type=Path,
                   help="folder with no_sub/, cdm/ and axion/, 3,600 generated images in each")
    p.add_argument("--train-dir", required=True, type=Path,
                   help="folder with the 1,800 documented training images, checked before anything else")
    p.add_argument("--out-dir", required=True, type=Path,
                   help="new folder for the results")
    p.add_argument("--seeds", type=parse_seeds, default=list(DEFAULT_SEEDS),
                   help="training seeds separated by commas, one model per seed (default: 0,1,2,3,4)")
    p.add_argument("--epochs", type=int, default=25,
                   help="epochs per training, 1 to 1000; with --checkpoints-dir, the number those models were trained with (default: %(default)s)")
    p.add_argument("--device", default=None, help="cpu, cuda or mps (default: auto)")
    p.add_argument("--bootstrap-replicates", type=int, default=DEFAULT_BOOTSTRAP_REPLICATES,
                   help="number of resamples for the uncertainty intervals, 0 means no intervals (default: %(default)s)")
    p.add_argument(
        "--checkpoints-dir", type=Path, default=None,
        help="score existing checkpoints instead of training: an evaluator checkpoints/ folder "
             "with its parent manifest.json next to it (checked before anything is written)",
    )
    a = p.parse_args(argv)
    if a.epochs < 1 or a.bootstrap_replicates < 0:
        p.error("--epochs must be >= 1 and --bootstrap-replicates >= 0")
    if a.epochs > MAX_EPOCHS:
        p.error(f"--epochs must be <= {MAX_EPOCHS} (the TrainingConfig limit), got {a.epochs}")
    try:
        check_device(a.device)
    except ValueError as exc:
        p.error(str(exc))
    summary = run(
        raw_root=a.raw_root.expanduser(), train_dir=a.train_dir.expanduser(),
        out_dir=a.out_dir.expanduser(), seeds=a.seeds, epochs=a.epochs, device=a.device,
        bootstrap_replicates=a.bootstrap_replicates,
        checkpoints_dir=a.checkpoints_dir.expanduser() if a.checkpoints_dir else None,
    )
    acc = summary["across_seeds"]["accuracy"]
    print(f"accuracy mean {acc['mean']} over seeds {summary['seeds']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
