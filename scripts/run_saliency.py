"""Saliency maps for a trained checkpoint on a fixed image set (#426, milestone 4).

For each image: Integrated Gradients (every family), Grad-CAM (cnn and resnet only,
as a cross-check) and the randomised-weights sanity check. One number per image,
summarised per class: the share of absolute attribution inside an annulus around
the Einstein ring. See ``dlens.tools._saliency`` for the methods.

Image sets:

* ``--manifest``: a manifest.json (v2) written by
  ``scripts/gen_model1_distribution_shift.py`` (#360). Images are chosen by group
  (default 0, 50 and 99, the set agreed on #360) and condition (default all), never
  by model output, and each file's SHA-256 is checked against the manifest. The
  ring radius of a group is the ``target`` of its ring_matched rows.
* ``--image-dir``: any directory of ``<class>_*.npy`` files, as the training data is
  laid out (``--files`` picks named files). Give the ring radius with
  ``--ring-radius-arcsec``.

The label of each image is its true class, and attributions are taken for that
class. The IG baseline is a blank (zero-count) image, normalised like the inputs.

Outputs in ``--output`` (the directory must not already hold a saliency.json):

* ``saliency.json``: settings, one row per image and ``per_class`` (and
  ``per_condition``) means of the annulus share.
* ``maps.npz``: float32 maps per row, ``ig_<i>``, ``ig_random_<i>`` and, for
  cnn/resnet, ``gradcam_<i>``.

    uv run python scripts/run_saliency.py --checkpoint run/model.pt \\
        --manifest ~/model1-benchmark/manifest.json --output saliency_out
"""

from __future__ import annotations

import argparse
import glob
import hashlib
import json
import os
import statistics
import sys
import time
from pathlib import Path
from typing import Any, Optional

import numpy as np

from dlens.tools._npy import load_npy
from dlens.tools._saliency import (
    GRADCAM_FAMILIES,
    annulus_mask,
    annulus_share,
    grad_cam,
    gradcam_layer,
    integrated_gradients,
    load_checkpoint,
    map_similarity,
    randomized_model,
)
from dlens.tools._torch_backends import build_model

AGREED_GROUPS = (0, 50, 99)
PIXEL_SCALE = 0.05  # arcsec per pixel in the Model I simulations


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def images_from_manifest(
    manifest_path: Path,
    groups: list[int],
    conditions: Optional[list[str]],
    ring_radius_arcsec: Optional[float],
) -> list[dict[str, Any]]:
    """Select manifest rows by group and condition, in manifest order."""
    manifest = json.loads(manifest_path.read_text())
    if manifest.get("version") != 2:
        raise ValueError(f"{manifest_path}: expected manifest version 2")
    rows = manifest["images"]
    known = {r["group"] for r in rows}
    missing = sorted(set(groups) - known)
    if missing:
        raise ValueError(f"groups {missing} are not in {manifest_path}")
    radius = {
        r["group"]: r["target"] for r in rows
        if r["condition"] == "ring_matched" and r.get("target") is not None
    }
    out = []
    for r in rows:
        if r["group"] not in groups or (conditions and r["condition"] not in conditions):
            continue
        path = manifest_path.parent / r["path"]
        if _sha256(path) != r["sha256"]:
            raise ValueError(f"{path}: SHA-256 does not match the manifest")
        ring = radius.get(r["group"], ring_radius_arcsec)
        if ring is None:
            raise ValueError(
                f"group {r['group']} has no ring_matched target; pass --ring-radius-arcsec"
            )
        out.append({"path": r["path"], "file": path, "label": r["label"],
                    "group": r["group"], "condition": r["condition"],
                    "ring_radius_arcsec": ring})
    if not out:
        raise ValueError("no images match the selected groups and conditions")
    return out


def images_from_dir(
    image_dir: Path, class_names: list[str], files: Optional[list[str]],
    ring_radius_arcsec: Optional[float],
) -> list[dict[str, Any]]:
    """``<class>_*.npy`` files under ``image_dir`` (sorted), or the named ``files``."""
    if ring_radius_arcsec is None:
        raise ValueError("--image-dir needs --ring-radius-arcsec")
    by_name = sorted(class_names, key=len, reverse=True)  # longest prefix first

    def label_of(name: str) -> str:
        for c in by_name:
            if name.startswith(f"{c}_"):
                return c
        raise ValueError(f"{name}: does not start with a class name {class_names}")

    if files:
        names = list(files)
    else:
        pattern = os.path.join(glob.escape(str(image_dir)), "*.npy")
        names = sorted(
            n for n in map(os.path.basename, glob.glob(pattern))
            if any(n.startswith(f"{c}_") for c in class_names)
        )
    if not names:
        raise ValueError(f"no <class>_*.npy files under {image_dir}")
    return [{"path": n, "file": image_dir / n, "label": label_of(n), "group": None,
             "condition": None, "ring_radius_arcsec": ring_radius_arcsec} for n in names]


def _mean(values: list[Optional[float]]) -> Optional[float]:
    kept = [v for v in values if v is not None]
    return statistics.fmean(kept) if kept else None


def summarize(rows: list[dict[str, Any]], key: str) -> dict[str, Any]:
    """Mean annulus share and enrichment of ``rows[*][key]`` per class."""
    out: dict[str, Any] = {}
    for label in dict.fromkeys(r["label"] for r in rows):
        members = [r[key] for r in rows if r["label"] == label]
        out[label] = {
            "n": len(members),
            "mean_share": _mean([m["share"] for m in members]),
            "mean_enrichment": _mean([m["enrichment"] for m in members]),
        }
    return out


def run(args) -> dict[str, Any]:
    import torch

    model, arch, info = load_checkpoint(str(args.checkpoint), device=args.device)
    classes = info["class_names"]
    if not classes:
        raise ValueError("checkpoint has no class_names")
    family = arch.family.value

    if args.manifest:
        images = images_from_manifest(args.manifest, args.groups, args.conditions,
                                      args.ring_radius_arcsec)
    else:
        images = images_from_dir(args.image_dir, classes, args.files,
                                 args.ring_radius_arcsec)

    shape = tuple(arch.input_shape)
    mean, std = info["mean"], info["std"]
    baseline = (np.zeros(shape, dtype=np.float32) - mean) / std
    layer = gradcam_layer(model, family) if family in GRADCAM_FAMILIES else None
    random_model = None
    if not args.no_sanity:
        random_model = randomized_model(
            lambda: build_model(arch, dropout=info["dropout"]), seed=args.sanity_seed
        ).to(args.device)
        random_layer = gradcam_layer(random_model, family) if layer is not None else None

    rows, maps = [], {}
    t0 = time.monotonic()
    for i, img in enumerate(images):
        if img["label"] not in classes:
            raise ValueError(f"{img['path']}: label {img['label']!r} not in {classes}")
        target = classes.index(img["label"])
        raw = np.asarray(load_npy(str(img["file"])), dtype=np.float32)
        if raw.shape != shape:
            raise ValueError(f"{img['path']}: expected shape {shape}, got {raw.shape}")
        x = (raw - mean) / std
        radius_px = img["ring_radius_arcsec"] / args.pixel_scale
        mask = annulus_mask(shape, radius_px, args.annulus_halfwidth_arcsec / args.pixel_scale)

        ig, ig_info = integrated_gradients(model, x, target, baseline=baseline,
                                           steps=args.steps, batch_size=args.batch_size)
        with torch.no_grad():
            probs = torch.softmax(model(torch.as_tensor(x[None, None], device=args.device)), 1)
        row: dict[str, Any] = {
            "index": i,
            "path": img["path"],
            "group": img["group"],
            "condition": img["condition"],
            "label": img["label"],
            "predicted": classes[int(probs.argmax())],
            "probabilities": [float(p) for p in probs[0]],
            "ring_radius_arcsec": img["ring_radius_arcsec"],
            "ring_radius_px": radius_px,
            "ig": annulus_share(ig, mask) | ig_info,
        }
        maps[f"ig_{i}"] = ig.astype(np.float32)
        if layer is not None:
            cam = grad_cam(model, x, target, layer)
            maps[f"gradcam_{i}"] = cam.astype(np.float32)
            row["gradcam"] = annulus_share(cam, mask) | {
                "spearman_with_ig": _finite_or_none(map_similarity(ig, cam))
            }
        if random_model is not None:
            ig_r, _ = integrated_gradients(random_model, x, target, baseline=baseline,
                                           steps=args.steps, batch_size=args.batch_size)
            maps[f"ig_random_{i}"] = ig_r.astype(np.float32)
            sanity = annulus_share(ig_r, mask) | {
                "spearman_with_trained": _finite_or_none(map_similarity(ig, ig_r))
            }
            if random_layer is not None:
                sanity["gradcam_spearman_with_trained"] = _finite_or_none(
                    map_similarity(cam, grad_cam(random_model, x, target, random_layer))
                )
            row["sanity"] = sanity
        rows.append(row)
        print(f"  [{i + 1}/{len(images)}] {img['path']}: IG annulus share "
              f"{_fmt(row['ig']['share'])}", flush=True)

    result: dict[str, Any] = {
        "checkpoint": str(args.checkpoint),
        "architecture": arch.model_dump(mode="json"),
        "class_names": classes,
        "image_set": ({"manifest": str(args.manifest), "groups": args.groups,
                       "conditions": args.conditions} if args.manifest
                      else {"image_dir": str(args.image_dir), "files": args.files}),
        "settings": {
            "ig_steps": args.steps,
            "ig_baseline": "blank image (zero counts), normalised",
            "ig_target": "true-class logit",
            "pixel_scale_arcsec": args.pixel_scale,
            "annulus_halfwidth_arcsec": args.annulus_halfwidth_arcsec,
            "annulus_center": "image centre",
            "gradcam": layer is not None,
            "sanity_seed": None if args.no_sanity else args.sanity_seed,
        },
        "seconds": round(time.monotonic() - t0, 1),
        "per_class": summarize(rows, "ig"),
        "per_condition": {
            cond: summarize([r for r in rows if r["condition"] == cond], "ig")
            for cond in dict.fromkeys(r["condition"] for r in rows)
            if cond is not None
        },
        "images": rows,
    }
    if layer is not None:
        result["per_class_gradcam"] = summarize(rows, "gradcam")
    if random_model is not None:
        result["per_class_random"] = summarize(rows, "sanity")

    args.output.mkdir(parents=True, exist_ok=True)
    with open(args.output / "saliency.json", "w", encoding="utf-8") as fh:
        json.dump(result, fh, indent=2, allow_nan=False)
        fh.write("\n")
    np.savez_compressed(args.output / "maps.npz", **maps)
    return result


def _finite_or_none(v: float) -> Optional[float]:
    return v if v == v else None  # nan -> None for strict JSON


def _fmt(v: Optional[float]) -> str:
    return "n/a" if v is None else f"{v:.3f}"


def _ints(text: str) -> list[int]:
    return [int(s) for s in text.split(",") if s.strip()]


def _names(text: str) -> list[str]:
    return [s.strip() for s in text.split(",") if s.strip()]


def parse_args(argv: Optional[list[str]] = None):
    p = argparse.ArgumentParser(description="Saliency maps for a trained checkpoint")
    p.add_argument("--checkpoint", type=Path, required=True)
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--manifest", type=Path, help="#360 manifest.json (v2)")
    src.add_argument("--image-dir", type=Path, help="directory of <class>_*.npy files")
    p.add_argument("--groups", type=_ints, default=list(AGREED_GROUPS),
                   help="manifest groups (default 0,50,99)")
    p.add_argument("--conditions", type=_names, default=None,
                   help="manifest conditions (default all)")
    p.add_argument("--files", type=_names, default=None, help="files in --image-dir")
    p.add_argument("--ring-radius-arcsec", type=float, default=None,
                   help="ring radius when the image set does not give one")
    p.add_argument("--annulus-halfwidth-arcsec", type=float, default=0.25)
    p.add_argument("--pixel-scale", type=float, default=PIXEL_SCALE)
    p.add_argument("--steps", type=int, default=64, help="Integrated Gradients steps")
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--no-sanity", action="store_true",
                   help="skip the randomised-weights check")
    p.add_argument("--sanity-seed", type=int, default=0)
    p.add_argument("--device", default="cpu")
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args(argv)
    if args.steps < 1 or args.batch_size < 1:
        p.error("--steps and --batch-size must be >= 1")
    if not args.pixel_scale > 0 or not args.annulus_halfwidth_arcsec > 0:
        p.error("--pixel-scale and --annulus-halfwidth-arcsec must be > 0")
    if args.ring_radius_arcsec is not None and not args.ring_radius_arcsec >= 0:
        p.error("--ring-radius-arcsec must be >= 0")
    if (args.output / "saliency.json").exists():
        p.error(f"{args.output / 'saliency.json'} already exists")
    return args


def main(argv: Optional[list[str]] = None) -> int:
    args = parse_args(argv)
    result = run(args)
    print(json.dumps(result["per_class"], indent=2))
    print(f"wrote {args.output / 'saliency.json'} and maps.npz", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
