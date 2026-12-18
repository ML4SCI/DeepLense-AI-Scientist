"""Check that seeded DeepLenseSim renders are reproducible (#422, milestone 3).

Run it inside the sandbox image, which has DeepLenseSim and its pinned stack::

    docker build -t dlens-lenstronomy:latest sandbox/
    docker run --rm --network=none -v "$PWD/sandbox":/check:ro \\
        dlens-lenstronomy:latest python /check/seed_check.py

For every model and substructure combination it renders image ``index`` of a
run seeded with ``seed`` the way ``DeepLensBackend`` does: it seeds NumPy's
global random state with ``image_seed(seed, index)`` and runs the DeepLenseSim
call sequence once. It checks that the same seed and index give identical
arrays, and that a different index or a different seed gives a different
array. It prints one JSON line per combination and exits with 1 if a check
fails, or 2 if DeepLenseSim is not installed.

The image has no ``dlens`` (that needs Python 3.12 and Pydantic), so the seed
rule and the call sequence are copied from ``src/dlens/tools/_sim_backends.py``.
``tests/test_sandbox_seed_check.py`` checks that the copies still match it.
"""

from __future__ import annotations

import importlib.util
import json
import sys

import numpy as np

# SimConfig defaults; AXION_MASS is only used for vortices, which require one.
COSMOLOGY = {"H0": 70.0, "Om0": 0.3, "Ob0": 0.05}
Z_HALO = 0.5
Z_SOURCE = 1.0
HALO_MASS = 1e12
VORTEX_MASS = 3e10
AXION_MASS = 1e-23

MODELS = ("Model_I", "Model_II", "Model_III")
SUBSTRUCTURES = ("no_sub", "cdm", "vortex")
SEED = 422


def image_seed(base_seed: int, index: int) -> np.ndarray:
    """Seed for image ``index``: the same rule as ``dlens``'s ``image_seed``."""
    return np.random.SeedSequence([base_seed, index]).generate_state(4)


def deeplense_available() -> bool:
    return importlib.util.find_spec("deeplense") is not None


def render(model: str, substructure: str) -> np.ndarray:
    """One render with ``DeepLensBackend._render_one``'s call sequence."""
    from deeplense.lens import DeepLens

    kwargs = dict(COSMOLOGY, z_halo=Z_HALO, z_gal=Z_SOURCE)
    if substructure == "vortex":
        kwargs["axion_mass"] = AXION_MASS
    lens = DeepLens(**kwargs)
    lens.make_single_halo(HALO_MASS)

    if substructure == "no_sub":
        lens.make_no_sub()
    elif substructure == "cdm":
        lens.make_old_cdm()
    elif substructure == "vortex":
        lens.make_vortex(VORTEX_MASS)

    if model == "Model_I":
        lens.make_source_light()
        lens.simple_sim()
    elif model == "Model_II":
        lens.set_instrument("Euclid")
        lens.make_source_light_mag()
        lens.simple_sim_2()
    elif model == "Model_III":
        from lenstronomy.SimulationAPI.ObservationConfig.HST import HST

        lens.kwargs_single_band = HST(
            band="WFC3_F160W", psf_type="GAUSSIAN"
        ).kwargs_single_band()
        lens.make_source_light_mag()
        lens.simple_sim_2()

    return np.asarray(lens.image_real)


def seeded_render(seed: int, index: int, model: str, substructure: str) -> np.ndarray:
    """Render image ``index`` of a run seeded with ``seed``, then restore the state."""
    saved = np.random.get_state()
    np.random.seed(image_seed(seed, index))
    try:
        return render(model, substructure)
    finally:
        np.random.set_state(saved)


def check(model: str, substructure: str) -> dict:
    """Render one combination four times and compare the arrays."""
    first = seeded_render(SEED, 0, model, substructure)
    np.random.random(100)  # move the global state on; the seeded render must not care
    again = seeded_render(SEED, 0, model, substructure)
    next_index = seeded_render(SEED, 1, model, substructure)
    next_seed = seeded_render(SEED + 1, 0, model, substructure)
    return {
        "model": model,
        "substructure": substructure,
        "shape": list(first.shape),
        "dtype": str(first.dtype),
        "finite": bool(np.isfinite(first).all()),
        "same_seed_identical": np.array_equal(first, again),
        "other_index_differs": not np.array_equal(first, next_index),
        "other_seed_differs": not np.array_equal(first, next_seed),
    }


def main() -> int:
    if not deeplense_available():
        print(
            "deeplense is not installed; run this in the sandbox image.",
            file=sys.stderr,
        )
        return 2
    failed = False
    for model in MODELS:
        for substructure in SUBSTRUCTURES:
            result = check(model, substructure)
            result["ok"] = all(
                result[key]
                for key in (
                    "finite",
                    "same_seed_identical",
                    "other_index_differs",
                    "other_seed_differs",
                )
            )
            failed = failed or not result["ok"]
            print(json.dumps(result), flush=True)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
