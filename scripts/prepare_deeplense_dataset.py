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
import errno
import glob
import os
import random
import shutil
from fractions import Fraction
from pathlib import Path


def main() -> None:
    p = argparse.ArgumentParser(
        description="Split DeepLense .npy images into train/val"
    )
    p.add_argument("--src", required=True, type=os.path.expanduser,
                   help="folder with the .npy pictures to split, subfolders are skipped")
    p.add_argument("--out", required=True, type=os.path.expanduser,
                   help="new folder where train/ and val/ are made, on the same disk as --src")
    p.add_argument("--classes", required=True, help="Comma-separated class names.")
    p.add_argument("--val-frac", type=float, default=0.2,
                   help="share of each class that goes to val/, 0 and 1 not allowed (default: %(default)s)")
    p.add_argument("--seed", type=int, default=0,
                   help="number that sets the shuffle, the same seed gives the same split (default: %(default)s)")
    p.add_argument("--dry-run", action="store_true",
                   help="Preview split counts and output path status without creating files.")
    args = p.parse_args()

    # random.Random ignores the sign, so -1 would silently repeat seed 1's split.
    if args.seed < 0:
        p.error(f"argument --seed: must be nonnegative (got {args.seed})")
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
    planned = []
    invalid = []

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
            if os.path.basename(fp).startswith(f"{cls}_")
            and not os.path.normcase(os.path.basename(fp)).startswith(longer_prefixes)
        )
        if not files:
            invalid.append(f"No files for class {cls!r} under {args.src}")
            continue
        rng.shuffle(files)
        # Exact decimal maths: 100 * 0.29 is 28.999999999999996 as a float.
        n_val = int(len(files) * Fraction(str(args.val_frac)))
        n_train = len(files) - n_val
        planned.append((cls, files, n_val))
        counts.append((cls, n_train, n_val))
        if n_train == 0 or n_val == 0:
            invalid.append(f"{cls!r}: {n_train} train / {n_val} val")

    if invalid:
        p.error("cannot create train/validation split: " + "; ".join(invalid))

    for cls, files, n_val in planned:
        for split, chunk in (("val", files[:n_val]), ("train", files[n_val:])):
            for i, fp in enumerate(chunk):
                # On Linux os.link can hard-link the symlink itself, even with follow_symlinks=True.
                try:
                    source = os.path.realpath(fp, strict=True)
                    stat = os.stat(source)
                except OSError as exc:
                    p.error(f"cannot resolve input {fp}: {exc.strerror or exc}")
                if not os.path.isfile(source):
                    p.error(f"input {fp} is not a regular file")
                identity = (stat.st_dev, stat.st_ino)
                previous = membership.setdefault(identity, (split, fp))
                if previous != (split, fp):
                    previous_split, previous_fp = previous
                    if previous_split != split:
                        p.error(f"{fp} would appear in both train and val "
                                f"(same file as {previous_fp})")
                    p.error(
                        f"{fp} is the same file as {previous_fp}; "
                        "one file cannot be used under two names"
                    )
                links.append((source, out / split / f"{cls}_{i:05d}.npy"))

    if not args.dry_run:
        # Reserve the directory before creating either split, including on concurrent runs.
        try:
            out.mkdir(parents=True)
        except FileExistsError:
            p.error(f"{out} already exists; choose a fresh output directory")
        step = ""
        try:
            for split in ("train", "val"):
                step = f"creating {out / split}"
                (out / split).mkdir()
            for source, destination in links:
                step = f"linking {source} to {destination}"
                os.link(source, destination)
        except OSError as exc:
            # Remove only the directory this run created, never its parents.
            message = f"failed while {step}: {exc.strerror or exc}"
            if exc.errno == errno.EXDEV:
                message += (
                    "; hard links cannot cross filesystems, "
                    "so choose an --out on the same filesystem as --src"
                )
            try:
                shutil.rmtree(out)
            except OSError as cleanup_exc:
                message += (
                    f"; could not remove {out} ({cleanup_exc.strerror or cleanup_exc}),"
                    " remove it before rerunning"
                )
            else:
                message += f"; removed {out}"
            p.error(message)

    for cls, train, val in counts:
        print(f"{cls}: {train} train / {val} val")

    if args.dry_run:
        out_status = "already exists" if os.path.lexists(out) else "does not exist"
        print(f"dry run: output path {out} {out_status}")
    else:
        print(f"done -> {args.out}/train  {args.out}/val")


if __name__ == "__main__":
    main()
    