"""Split a directory of ``<class>_*.npy`` DeepLense images into train/ and val/.

Files are hard-linked (no extra disk) into ``<out>/train`` and ``<out>/val`` with a
seeded shuffle, preserving the ``<class>_NNNNN.npy`` naming the DatasetRef loaders
expect. Choose a new output directory for each split; existing directories are refused.

Usage:
    uv run python scripts/prepare_deeplense_dataset.py \
        --src ~/data/raw --out ~/data/model1 --classes no_sub,cdm,axion --val-frac 0.2
"""

from __future__ import annotations

import argparse
import glob
import os
import random
from pathlib import Path


def main() -> None:
    p = argparse.ArgumentParser(
        description="Split DeepLense .npy images into train/val"
    )
    p.add_argument("--src", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--classes", required=True, help="Comma-separated class names.")
    p.add_argument("--val-frac", type=float, default=0.2)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    rng = random.Random(args.seed)
    out = Path(args.out)
    if not 0 <= args.val_frac <= 1:
        p.error("--val-frac must be between 0 and 1")
    classes = [c.strip() for c in args.classes.split(",")]
    if len(set(classes)) != len(classes) or any(
        not c or Path(c).name != c for c in classes
    ):
        p.error("--classes must contain unique, nonempty class names")
    links = []
    membership = {}
    counts = []

    for cls in classes:
        cls_prefix = os.path.normcase(f"{cls}_")
        longer_prefixes = tuple(
            os.path.normcase(f"{other}_")
            for other in classes
            if os.path.normcase(other).startswith(cls_prefix)
        )
        files = sorted(
            fp
            for fp in glob.glob(
                os.path.join(glob.escape(args.src), f"{glob.escape(cls)}_*.npy")
            )
            if not os.path.normcase(os.path.basename(fp)).startswith(longer_prefixes)
        )
        if not files:
            raise SystemExit(f"No files for class {cls!r} under {args.src}")
        rng.shuffle(files)
        n_val = int(len(files) * args.val_frac)
        for split, chunk in (("val", files[:n_val]), ("train", files[n_val:])):
            for i, fp in enumerate(chunk):
                stat = os.stat(fp)
                identity = (stat.st_dev, stat.st_ino)
                if membership.setdefault(identity, split) != split:
                    p.error(f"{fp} would appear in both train and val")
                links.append((fp, out / split / f"{cls}_{i:05d}.npy"))
        counts.append((cls, len(files) - n_val, n_val))

    # Reserve the directory before creating either split, including on concurrent runs.
    try:
        out.mkdir(parents=True)
    except FileExistsError:
        p.error(f"{out} already exists; choose a fresh output directory")
    for split in ("train", "val"):
        (out / split).mkdir()
    for source, destination in links:
        os.link(source, destination)
    for cls, train, val in counts:
        print(f"{cls}: {train} train / {val} val")
    print(f"done -> {args.out}/train  {args.out}/val")


if __name__ == "__main__":
    main()
