"""Saliency maps for a trained checkpoint on a fixed image set (#426, milestone 4).

For each image: Integrated Gradients (every family), Grad-CAM (cnn and resnet only,
as a cross-check) and the randomised-weights sanity check. One number per image,
summarised per class: the share of absolute attribution inside an annulus around
the Einstein ring. See ``dlens.tools._saliency`` for the methods.

Reading the annulus share. IG is zero wherever the raw pixel equals the blank
baseline (zero counts), so a map follows the light even for a random model. The
null is ``input_share``, the share of ``|x - baseline|`` in the same annulus, and
``ig_over_input`` is the IG share divided by it. ``random_ig_share`` and
``random_ig_over_input`` are the same numbers for the randomised model. Compare
``ig_over_input`` with ``random_ig_over_input``, not with 1: a model that learned
nothing does not give exactly 1 (a randomised ResNet-34 gave 0.98 to 1.26 on real
Model I images). Two annulus widths are reported (±0.25″ and ±0.5″ by default):
the narrow one sits on the ring, the wide one also holds the arc light of sources
offset from the caustic centre.

Reading the sign. The shares use absolute values, so they say how much attribution
sits in the annulus, not which way it points. ``ig_signed_sum`` is the plain sum of
the IG map there, in logit units: above zero means net positive attribution to the
true-class logit in the annulus along the straight-line path from the blank image
to this image; below zero means net negative attribution. It does not measure the
effect of masking or isolating the annulus. The blank image is not
neutral: the classifier puts it in one of the classes too, often with high
confidence, and ``blank_image`` in the report shows which. A whole map adds up to
``score - baseline_score`` (plus the ``completeness_gap``), so a map of an image that
scores below the blank one adds up to a drop.

Image sets:

* ``--manifest``: a manifest.json (v2) written by
  ``scripts/gen_model1_distribution_shift.py`` (#360). Images are chosen by group
  (default 0, 50 and 99, the set agreed on #360) and condition (default all), never
  by model output, and each file's SHA-256 is checked against the manifest. The
  ring radius of a group is the ``target`` of its ring_matched rows.
* ``--image-dir``: any directory of ``<class>_*.npy`` files, as the training data is
  laid out (``--files`` picks named files). Give the ring radius with
  ``--ring-radius-arcsec``.

Images are read and normalised exactly as ``TorchInferBackend`` does (axion object
arrays give element 0; non-finite pixels are rejected). Attributions are taken for
the true class. The IG baseline is a blank (zero-count) image, normalised like the
inputs.

The randomised model's seed defaults to one derived from the checkpoint's SHA-256,
a 60-bit number, so it practically never coincides with the small integer seed the
checkpoint was trained from (``TorchTrainBackend`` seeds torch and then builds the
model, so seed ``s`` would reproduce run ``s``'s initial weights). The seed used is
recorded.

Outputs in ``--output`` (neither file may exist yet). Both are serialised before
anything is written; each is written to a temporary file and renamed, maps first,
and if the JSON write fails the maps are removed again, so a failed run leaves
nothing behind:

* ``saliency.json``: settings, the SHA-256 of the checkpoint (and manifest), what the
  model makes of the blank image (``blank_image``), one row per image keyed by
  ``sample_id`` (the file stem, as in #360's evaluation), and ``per_class`` /
  ``per_condition`` means for each annulus width.
* ``maps.npz``: float32 maps ``ig_<sample_id>``, ``ig_random_<sample_id>`` and, for
  cnn/resnet, ``gradcam_<sample_id>``.

    uv run python scripts/run_saliency.py --checkpoint run/model.pt \\
        --manifest ~/model1-benchmark/manifest.json --output saliency_out
"""

from __future__ import annotations

import argparse
import glob
import json
import math
import os
import statistics
import sys
import time
import uuid
from pathlib import Path
from typing import Any, Optional

import numpy as np

from dlens.tools._saliency import (
    GRADCAM_FAMILIES,
    annulus_mask,
    annulus_share,
    file_sha256,
    grad_cam,
    gradcam_layer,
    integrated_gradients,
    load_checkpoint,
    load_image,
    map_similarity,
    randomized_model,
    seed_from_digest,
)
from dlens.tools._torch_backends import _normalize_images, build_model, check_device

AGREED_GROUPS = (0, 50, 99)
PIXEL_SCALE = 0.05  # arcsec per pixel in the Model I simulations
HALFWIDTHS = (0.25, 0.5)  # annulus half-widths in arcsec
OUTPUTS = ("saliency.json", "maps.npz")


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
    if conditions is not None:
        known_conditions = {r["condition"] for r in rows}
        missing_conditions = sorted(set(conditions) - known_conditions)
        if missing_conditions:
            raise ValueError(
                f"conditions {missing_conditions} are not in {manifest_path}"
            )
    radius = {
        r["group"]: r["target"] for r in rows
        if r["condition"] == "ring_matched" and r.get("target") is not None
    }
    out = []
    for r in rows:
        if r["group"] not in groups or (conditions and r["condition"] not in conditions):
            continue
        path = manifest_path.parent / r["path"]
        if file_sha256(path) != r["sha256"]:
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


def _ratio(a: Optional[float], b: Optional[float]) -> Optional[float]:
    return a / b if a is not None and b else None


def _finite_or_none(v: float) -> Optional[float]:
    return v if v == v else None  # nan -> None for strict JSON


def _summarize_members(
    members: list[dict[str, Any]], keys: list[str]
) -> dict[str, Any]:
    out: dict[str, Any] = {"n": len(members)}
    for key in keys:
        values = [m[key] for m in members]
        out[f"mean_{key}"] = _mean(values)
        out[f"n_{key}"] = sum(v is not None for v in values)
    return out


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Per annulus width and class: ``n`` and the mean of each annulus number."""
    out: dict[str, Any] = {}
    widths = list(rows[0]["annuli"]) if rows else []
    for width in widths:
        out[width] = {}
        for label in dict.fromkeys(r["label"] for r in rows):
            members = [r["annuli"][width] for r in rows if r["label"] == label]
            keys = [key for key in members[0] if key != "area_fraction"]
            out[width][label] = _summarize_members(members, keys)
    return out


def summarize_sanity(rows: list[dict[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for label in dict.fromkeys(r["label"] for r in rows):
        members = [r["sanity"] for r in rows if r["label"] == label]
        out[label] = _summarize_members(members, list(members[0]))
    return out


def _write_atomic(path: Path, write) -> None:
    # Not tempfile: it creates files as 0600 whatever the umask, and os.replace keeps that.
    tmp = path.with_name(f".{path.name}.{uuid.uuid4().hex[:8]}.tmp")
    fh = open(tmp, "xb")  # outside the try: never remove a file we didn't create
    try:
        with fh:
            write(fh)
        os.replace(tmp, path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def run(args) -> dict[str, Any]:
    import torch

    model, arch, info = load_checkpoint(str(args.checkpoint), device=args.device)
    classes = info["class_names"]
    if not classes:
        raise ValueError("checkpoint has no class_names")
    family = arch.family.value
    ckpt_sha = file_sha256(args.checkpoint)

    if args.manifest:
        images = images_from_manifest(args.manifest, args.groups, args.conditions,
                                      args.ring_radius_arcsec)
    else:
        images = images_from_dir(args.image_dir, classes, args.files,
                                 args.ring_radius_arcsec)
    ids = [Path(img["path"]).stem for img in images]
    if len(set(ids)) != len(ids):
        raise ValueError("sample ids (file stems) must be unique")

    shape = tuple(arch.input_shape)
    mean, std = info["mean"], info["std"]
    blank = _normalize_images(np.zeros((1, 1, *shape), dtype=np.float32), mean, std)[0, 0]
    with torch.no_grad():
        blank_logits = model(torch.as_tensor(blank[None, None], device=args.device))[0]
    layer = gradcam_layer(model, family) if family in GRADCAM_FAMILIES else None
    random_model = random_layer = None
    sanity_seed = None
    if not args.no_sanity:
        sanity_seed = (args.sanity_seed if args.sanity_seed is not None
                       else seed_from_digest(ckpt_sha))
        random_model = randomized_model(
            lambda: build_model(arch, dropout=info["dropout"]), seed=sanity_seed
        ).to(args.device)
        random_layer = gradcam_layer(random_model, family) if layer is not None else None

    rows, maps = [], {}
    t0 = time.monotonic()
    for i, (sample_id, img) in enumerate(zip(ids, images)):
        if img["label"] not in classes:
            raise ValueError(f"{img['path']}: label {img['label']!r} not in {classes}")
        target = classes.index(img["label"])
        raw = load_image(img["file"], shape)
        x = _normalize_images(raw[None, None], mean, std)[0, 0]
        signal = x != blank  # IG is exactly zero elsewhere
        radius_px = img["ring_radius_arcsec"] / args.pixel_scale
        masks = {f"{w:g}": annulus_mask(shape, radius_px, w / args.pixel_scale)
                 for w in args.annulus_halfwidths}

        ig, ig_info = integrated_gradients(model, x, target, baseline=blank,
                                           steps=args.steps, batch_size=args.batch_size)
        maps[f"ig_{sample_id}"] = ig.astype(np.float32)
        with torch.no_grad():
            probs = torch.softmax(model(torch.as_tensor(x[None, None], device=args.device)), 1)
        row: dict[str, Any] = {
            "sample_id": sample_id,
            "path": img["path"],
            "group": img["group"],
            "condition": img["condition"],
            "label": img["label"],
            "predicted": classes[int(probs.argmax())],
            "probabilities": [float(p) for p in probs[0]],
            "ring_radius_arcsec": img["ring_radius_arcsec"],
            "ring_radius_px": radius_px,
            "signal_pixel_fraction": float(signal.mean()),
            "ig": ig_info,
        }
        annuli = {}
        for width, mask in masks.items():
            input_share = annulus_share(x - blank, mask)["share"]
            ig_share = annulus_share(ig, mask)["share"]
            annuli[width] = {
                "area_fraction": float(mask.mean()),
                "input_share": input_share,
                "ig_share": ig_share,
                "ig_over_input": _ratio(ig_share, input_share),
                "ig_signed_sum": float(ig[mask].sum(dtype=np.float64)),
            }

        if layer is not None:
            cam = grad_cam(model, x, target, layer)
            maps[f"gradcam_{sample_id}"] = cam.astype(np.float32)
            row["gradcam"] = {
                "spearman_with_ig_signal_pixels": _finite_or_none(
                    map_similarity(ig, cam, where=signal)),
            }
            for width, mask in masks.items():
                annuli[width]["gradcam_share"] = annulus_share(cam, mask)["share"]

        if random_model is not None:
            ig_r, _ = integrated_gradients(random_model, x, target, baseline=blank,
                                           steps=args.steps, batch_size=args.batch_size)
            maps[f"ig_random_{sample_id}"] = ig_r.astype(np.float32)
            sanity = {
                "spearman_signal_pixels": _finite_or_none(
                    map_similarity(ig, ig_r, where=signal)),
                "spearman_all_pixels": _finite_or_none(map_similarity(ig, ig_r)),
            }
            if random_layer is not None:
                sanity["gradcam_spearman_all_pixels"] = _finite_or_none(
                    map_similarity(cam, grad_cam(random_model, x, target, random_layer)))
            row["sanity"] = sanity
            for width, mask in masks.items():
                random_share = annulus_share(ig_r, mask)["share"]
                annuli[width]["random_ig_share"] = random_share
                annuli[width]["random_ig_over_input"] = _ratio(
                    random_share, annuli[width]["input_share"])

        row["annuli"] = annuli
        rows.append(row)
        first = annuli[next(iter(annuli))]
        print(f"  [{i + 1}/{len(images)}] {sample_id}: IG/input annulus share "
              f"{_fmt(first['ig_over_input'])}", flush=True)

    result: dict[str, Any] = {
        "checkpoint": str(args.checkpoint),
        "checkpoint_sha256": ckpt_sha,
        "architecture": arch.model_dump(mode="json"),
        "class_names": classes,
        "image_set": ({"manifest": str(args.manifest),
                       "manifest_sha256": file_sha256(args.manifest),
                       "groups": args.groups, "conditions": args.conditions}
                      if args.manifest
                      else {"image_dir": str(args.image_dir), "files": args.files}),
        "settings": {
            "ig_steps": args.steps,
            "ig_baseline": "blank image (zero counts), normalised",
            "ig_target": "true-class logit",
            "pixel_scale_arcsec": args.pixel_scale,
            "annulus_halfwidths_arcsec": list(args.annulus_halfwidths),
            "annulus_center_px": [(shape[0] - 1) / 2, (shape[1] - 1) / 2],
            "annulus_null": "input_share: share of |x - baseline| in the annulus",
            "gradcam": layer is not None,
            "sanity_seed": sanity_seed,
            "sanity_seed_source": (None if sanity_seed is None
                                   else "--sanity-seed" if args.sanity_seed is not None
                                   else "checkpoint SHA-256"),
        },
        "blank_image": {
            "logits": [float(v) for v in blank_logits],
            "probabilities": [float(p) for p in torch.softmax(blank_logits, 0)],
            "predicted": classes[int(blank_logits.argmax())],
        },
        "seconds": round(time.monotonic() - t0, 1),
        "per_class": summarize(rows),
        "per_condition": {
            cond: summarize([r for r in rows if r["condition"] == cond])
            for cond in dict.fromkeys(r["condition"] for r in rows)
            if cond is not None
        },
        "images": rows,
    }
    if random_model is not None:
        result["per_class_sanity"] = summarize_sanity(rows)

    args.output.mkdir(parents=True, exist_ok=True)
    text = json.dumps(result, indent=2, allow_nan=False) + "\n"  # fails before writing
    maps_path = args.output / "maps.npz"
    _write_atomic(maps_path, lambda fh: np.savez_compressed(fh, **maps))
    try:
        _write_atomic(args.output / "saliency.json",
                      lambda fh: fh.write(text.encode("utf-8")))
    except BaseException:
        maps_path.unlink(missing_ok=True)
        raise
    return result


def _fmt(v: Optional[float]) -> str:
    return "n/a" if v is None else f"{v:.3f}"


def _ints(text: str) -> list[int]:
    return [int(s) for s in text.split(",") if s.strip()]


def _floats(text: str) -> list[float]:
    return [float(s) for s in text.split(",") if s.strip()]


def _names(text: str) -> list[str]:
    return [s.strip() for s in text.split(",") if s.strip()]


def _is_valid_output_dir(path: Path) -> bool:
    """Return True if path is a directory or can be created as one."""
    for candidate in (path, *path.parents):
        if os.path.lexists(candidate):
            return candidate.is_dir()
    return True


def parse_args(argv: Optional[list[str]] = None):
    p = argparse.ArgumentParser(description="Saliency maps for a trained checkpoint")
    p.add_argument("--checkpoint", type=lambda v: Path(v).expanduser(), required=True)
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--manifest", type=lambda v: Path(v).expanduser(), help="#360 manifest.json (v2)")
    src.add_argument("--image-dir", type=lambda v: Path(v).expanduser(), help="directory of <class>_*.npy files")
    p.add_argument("--groups", type=_ints, default=None,
                   help="manifest groups (default 0,50,99)")
    p.add_argument("--conditions", type=_names, default=None,
                   help="manifest conditions (default all)")
    p.add_argument("--files", type=_names, default=None, help="files in --image-dir")
    p.add_argument("--ring-radius-arcsec", type=float, default=None,
                   help="ring radius when the image set does not give one")
    p.add_argument("--annulus-halfwidths", type=_floats, default=list(HALFWIDTHS),
                   help="annulus half-widths in arcsec (default 0.25,0.5)")
    p.add_argument("--pixel-scale", type=float, default=PIXEL_SCALE)
    p.add_argument("--steps", type=int, default=256, help="Integrated Gradients steps")
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--no-sanity", action="store_true",
                   help="skip the randomised-weights check")
    p.add_argument("--sanity-seed", type=int, default=None,
                   help="seed of the randomised model (default: from the checkpoint's "
                        "SHA-256, so it never equals a training seed)")
    p.add_argument("--device", default="cpu")
    p.add_argument("--output", type=lambda v: Path(v).expanduser(), required=True)
    args = p.parse_args(argv)
    try:
        check_device(args.device)
    except ValueError as exc:
        p.error(str(exc))
    if args.manifest is not None:
        if args.files is not None:
            p.error("--files can only be used with --image-dir")
        if args.groups is None:
            args.groups = list(AGREED_GROUPS)
        elif not args.groups:
            p.error("--groups must not be empty")
        if args.conditions is not None and not args.conditions:
            p.error("--conditions must not be empty")
    else:
        if args.groups is not None:
            p.error("--groups can only be used with --manifest")
        if args.conditions is not None:
            p.error("--conditions can only be used with --manifest")
        if args.files is not None and not args.files:
            p.error("--files must not be empty")
        if args.ring_radius_arcsec is None:
            p.error("--image-dir needs --ring-radius-arcsec")
    if args.steps < 1 or args.batch_size < 1:
        p.error("--steps and --batch-size must be >= 1")
    if not math.isfinite(args.pixel_scale) or not args.pixel_scale > 0:
        p.error("--pixel-scale must be a finite number > 0")
    widths = args.annulus_halfwidths
    if (
        not widths
        or not all(math.isfinite(w) and w > 0 for w in widths)
        or len({f"{w:g}" for w in widths}) != len(widths)
    ):
        p.error("--annulus-halfwidths must be distinct finite numbers > 0")
    if args.ring_radius_arcsec is not None and (
        not math.isfinite(args.ring_radius_arcsec) or not args.ring_radius_arcsec >= 0
    ):
        p.error("--ring-radius-arcsec must be a finite number >= 0")
    if args.sanity_seed is not None and args.sanity_seed < 0:
        p.error("--sanity-seed must be >= 0")
    if args.sanity_seed is not None and args.sanity_seed >= 2**64:
        p.error("--sanity-seed requires an unsigned 64-bit integer")
    if not _is_valid_output_dir(args.output):
        p.error(f"--output must be a directory: {args.output}")
    existing = [name for name in OUTPUTS if (args.output / name).exists()]
    if existing:
        p.error(f"{args.output} already holds {', '.join(existing)}")
    return args


def main(argv: Optional[list[str]] = None) -> int:
    args = parse_args(argv)
    result = run(args)
    print(json.dumps(result["per_class"], indent=2))
    print(f"wrote {args.output / 'saliency.json'} and maps.npz", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
