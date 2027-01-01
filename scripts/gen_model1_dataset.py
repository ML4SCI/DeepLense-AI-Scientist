"""Generate real DeepLense Model_I images (runs INSIDE the dlens-lenstronomy container).

Mirrors DeepLenseSim/Model_I/sim_{no_sub,cdm,axion}.py exactly:
  no_sub: DeepLens(); make_single_halo(1e12); make_no_sub();  make_source_light(); simple_sim()
  cdm   : ...          make_single_halo(1e12); make_old_cdm(); make_source_light(); simple_sim()
  axion : ...          make_single_halo(1e12); make_vortex(3e10); make_source_light(); simple_sim()

Usage (in container): python gen_model1_dataset.py <class> <count> <outdir> [seed]
"""

import glob
import os
import sys
import time

import numpy as np
from deeplense.lens import DeepLens

CLASS_SETUP = {
    "no_sub": lambda lens: lens.make_no_sub(),
    "cdm": lambda lens: lens.make_old_cdm(),
    "axion": lambda lens: lens.make_vortex(3e10),
}


def make_lens(cls: str) -> DeepLens:
    # sim_axion.py samples a per-image axion mass: 10**U(-24, -22), passed to the ctor.
    if cls == "axion":
        return DeepLens(axion_mass=10 ** np.random.uniform(-24, -22))
    return DeepLens()


def main() -> None:
    cls, count, outdir = sys.argv[1], int(sys.argv[2]), sys.argv[3]

    if count < 1:
        raise SystemExit(f"count must be at least 1, got {count}")
    # Optional explicit seed (4th arg) for a documented, distinct generation
    # lineage (e.g. held-out test sets). Default: fresh per-process entropy.
    if len(sys.argv) > 4:
        np.random.seed(int(sys.argv[4]))
    setup = CLASS_SETUP[cls]
    os.makedirs(outdir, exist_ok=True)
    # The workflow in docs/CLASSIFICATION_RESULTS.md writes all classes into the same
    # raw/ folder, so check for existing files belonging to this specific class ({cls}_*.npy).
    existing_files = sorted(glob.glob(os.path.join(glob.escape(outdir), f"{glob.escape(cls)}_*.npy")))
    if existing_files:
        raise SystemExit(f"Output folder {outdir} already contains files for class {cls!r} (e.g. {os.path.basename(existing_files[0])}). Remove them or choose a new folder.")
    t0 = time.perf_counter()
    done = 0
    attempts = 0
    while done < count and attempts < count * 3:
        attempts += 1
        try:
            lens = make_lens(cls)
            lens.make_single_halo(1e12)
            setup(lens)
            lens.make_source_light()
            lens.simple_sim()
            img = np.asarray(lens.image_real, dtype=np.float32)
        except Exception as exc:  # rare bad realizations: skip, keep going
            print(f"[{cls}] skip ({type(exc).__name__}: {exc})", flush=True)
            continue
        if img.ndim != 2 or not np.isfinite(img).all():
            continue
        # Outside the try: a failed save is a real error, not a bad draw.
        np.save(f"{outdir}/{cls}_{done:05d}.npy", img)
        done += 1
        if done % 50 == 0 or done == count:
            elapsed = time.perf_counter() - t0
            progress = f"[{cls}] {done}/{count}"
            if elapsed > 0:
                progress += f"  ({done / elapsed:.2f} img/s)"
            print(progress, flush=True)
    elapsed = time.perf_counter() - t0
    print(f"[{cls}] DONE {done}/{count} in {elapsed:.0f}s ({attempts} attempts)", flush=True)
    if done < count:
        sys.exit(1)


if __name__ == "__main__":
    main()
