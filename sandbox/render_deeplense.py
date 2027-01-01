"""Fixed, standalone DeepLenseSim batch renderer for the Docker sandbox.

Runs inside the Python 3.10 container image (no ``dlens`` package installed).
Reads a validated ``SimConfig`` + optional ``seed`` and ``axion_masses`` JSON file from
``DLENS_INPUT`` and writes a single ``(N, H, W)`` NumPy stack atomically to
``DLENS_OUTPUT``.

Keep the model, substructure, and seeding logic aligned with
``DeepLensBackend``, ``image_seed``, and ``_seeded_global_state`` in
``src/dlens/tools/_sim_backends.py``.
"""

from __future__ import annotations

import json
import math
import os
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import numpy as np

# Must match _IMAGE_SEED_WORDS in src/dlens/tools/_sim_backends.py (#486).
_IMAGE_SEED_WORDS = 4

_VALID_MODELS = ("Model_I", "Model_II", "Model_III")
_VALID_SUBSTRUCTURES = ("no_sub", "cdm", "vortex")


def image_seed(base_seed: int, index: int) -> np.ndarray:
    """Derive the 4-word uint32 seed matching ``_sim_backends.image_seed``."""
    return np.random.SeedSequence([base_seed, index]).generate_state(_IMAGE_SEED_WORDS)


@contextmanager
def _seeded_global_state(seed: np.ndarray) -> Iterator[None]:
    """Seed NumPy's global random state for one render, then restore it."""
    saved = np.random.get_state()
    np.random.seed(seed)
    try:
        yield
    finally:
        np.random.set_state(saved)


def _validate_seed(seed: Any) -> int | None:
    if seed is None:
        return None
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise ValueError(f"seed must be a non-negative integer, got {seed!r}")
    return seed


def _validate_axion_masses(config: dict[str, Any], num_images: int) -> list[float] | None:
    """Check the per-image ``axion_masses`` the host drew (#1109).

    Mirrors ``_check_axion_masses`` in src/dlens/tools/_sim_backends.py. The
    host draws the masses, so a range without them is refused here.
    """
    masses = config.get("axion_masses")
    if masses is None:
        if config.get("substructure_type") == "vortex" and config.get("axion_mass_range") is not None:
            raise ValueError(
                "axion_mass_range is set but axion_masses is missing: "
                "the host draws one mass per image."
            )
        return None
    if config.get("axion_mass") is not None:
        raise ValueError("axion_masses can't be combined with a fixed axion_mass.")
    if not isinstance(masses, list) or len(masses) != num_images:
        raise ValueError(
            f"axion_masses must be a list of {num_images} values, got {masses!r}"
        )
    for mass in masses:
        if (
            isinstance(mass, bool)
            or not isinstance(mass, (int, float))
            or not math.isfinite(mass)
            or mass <= 0
        ):
            raise ValueError(f"axion_masses must be finite and > 0, got {mass!r}")
    return [float(mass) for mass in masses]


def _validate_source_redshift(config: dict[str, Any]) -> None:
    """Reject Model_II/III sources behind z=1.0 before rendering (#558, #740).

    Duplicate of _validate_source_redshift in src/dlens/tools/_sim_backends.py
    (no dlens package in the container); keep the message in sync.
    """
    model = config.get("model_config_name")
    z_source = config.get("z_source")
    if (
        model in ("Model_II", "Model_III")
        and isinstance(z_source, (int, float))
        and not isinstance(z_source, bool)
        and z_source > 1.0
    ):
        raise ValueError(
            f"{model} supports z_source <= 1.0 only "
            "(DeepLenseSim's simple_sim_2 fixes the lens model's source redshift "
            f"at 1.0); got z_source={z_source}"
        )


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _validate_render_limits(config: dict[str, Any]) -> None:
    """Reject a source behind z=4.0 or an Om0 above 1.0 before rendering (#1291).

    Duplicate of _validate_render_limits in src/dlens/tools/_sim_backends.py
    (no dlens package in the container); keep the messages in sync.
    """
    z_source = config.get("z_source")
    if _is_number(z_source) and z_source > 4.0:
        raise ValueError(
            "z_source must be <= 4.0 (pyHalo, used by DeepLenseSim, has redshift "
            f"tables up to z = 4); got z_source={z_source}"
        )
    cosmology = config.get("cosmology")
    om0 = cosmology.get("Om0") if isinstance(cosmology, dict) else None
    if _is_number(om0) and om0 > 1.0:
        raise ValueError(
            "cosmology.Om0 must be <= 1.0 (DeepLenseSim's Einstein radius is "
            f"complex above it); got Om0={om0}"
        )


def _render_one(
    config: dict[str, Any], DeepLens: type, *, axion_mass: float | None = None
) -> np.ndarray:
    """Render one 2-D image with the verified DeepLenseBackend call sequence.

    ``axion_mass`` is this image's mass in ``axion_mass_range`` mode (#1109);
    otherwise ``config["axion_mass"]`` is used.
    """
    cosmo = config["cosmology"]
    kwargs: dict[str, Any] = {
        "H0": cosmo["H0"],
        "Om0": cosmo["Om0"],
        "Ob0": cosmo["Ob0"],
        "z_halo": config["z_halo"],
        "z_gal": config["z_source"],
    }
    if axion_mass is None:
        axion_mass = config.get("axion_mass")
    if axion_mass is not None:
        kwargs["axion_mass"] = axion_mass

    lens = DeepLens(**kwargs)
    lens.make_single_halo(config["halo_mass"])

    sub = config["substructure_type"]
    if sub == "no_sub":
        lens.make_no_sub()
    elif sub == "cdm":
        lens.make_old_cdm()
    elif sub == "vortex":
        lens.make_vortex(config["vortex_mass"])
    else:
        raise ValueError(
            f"Unsupported substructure_type {sub!r} (expected {_VALID_SUBSTRUCTURES})"
        )

    model = config["model_config_name"]
    if model == "Model_I":
        lens.make_source_light()
        lens.simple_sim()
    elif model == "Model_II":
        lens.set_instrument("Euclid")
        lens.make_source_light_mag()
        lens.simple_sim_2()
    elif model == "Model_III":
        # Keep aligned with DeepLensBackend: set_instrument('hst') no-ops upstream.
        from lenstronomy.SimulationAPI.ObservationConfig.HST import HST

        lens.kwargs_single_band = HST(
            band="WFC3_F160W", psf_type="GAUSSIAN"
        ).kwargs_single_band()
        lens.make_source_light_mag()
        lens.simple_sim_2()
    else:
        raise ValueError(
            f"Unsupported model_config_name {model!r} (expected {_VALID_MODELS})"
        )

    arr = np.asarray(lens.image_real)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2-D rendered image, got shape {arr.shape}")
    return arr


def render_stack(config: dict[str, Any]) -> np.ndarray:
    """Render ``num_images`` frames and stack them into shape ``(N, H, W)``."""
    num_images = config.get("num_images")
    if isinstance(num_images, bool) or not isinstance(num_images, int) or num_images < 1:
        raise ValueError(f"num_images must be a positive integer, got {num_images!r}")

    seed = _validate_seed(config.get("seed"))
    _validate_source_redshift(config)
    _validate_render_limits(config)
    masses = _validate_axion_masses(config, num_images)

    from deeplense.lens import DeepLens

    images: list[np.ndarray] = []
    for index in range(num_images):
        mass = None if masses is None else masses[index]
        if seed is None:
            images.append(_render_one(config, DeepLens, axion_mass=mass))
        else:
            with _seeded_global_state(image_seed(seed, index)):
                images.append(_render_one(config, DeepLens, axion_mass=mass))

    return np.stack(images, axis=0)


def _write_npy_atomic(output_path: Path, array: np.ndarray) -> None:
    """Write an ``.npy`` array safely to ``output_path``.

    Under ``DockerSandbox`` (#420), ``/work`` is ``0o711`` (non-writable by the
    non-root ``sandbox`` user) with ``output.npy`` pre-created at ``0o666``.
    In that mode we write directly into the pre-created file; otherwise we use a
    sibling temp file + ``os.replace`` so partial files never appear.
    """
    if output_path.exists():
        with open(output_path, "wb") as fh:
            np.save(fh, array, allow_pickle=False)
        return

    output_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = output_path.with_name(f".{output_path.name}.{os.getpid()}.tmp")
    try:
        # Open in binary mode so np.save does not auto-append ".npy" to tmp_path.
        with open(tmp_path, "wb") as fh:
            np.save(fh, array, allow_pickle=False)
        os.replace(tmp_path, output_path)
    except BaseException:
        try:
            tmp_path.unlink()
        except OSError:
            pass
        raise


def main() -> int:
    input_env = os.environ.get("DLENS_INPUT")
    output_env = os.environ.get("DLENS_OUTPUT")
    if not input_env:
        raise SystemExit("DLENS_INPUT environment variable is required")
    if not output_env:
        raise SystemExit("DLENS_OUTPUT environment variable is required")

    with open(input_env, encoding="utf-8") as fh:
        config = json.load(fh)
    if not isinstance(config, dict):
        raise TypeError("DLENS_INPUT JSON root must be an object")

    stack = render_stack(config)
    _write_npy_atomic(Path(output_env), stack)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
