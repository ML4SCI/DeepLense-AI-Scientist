# tools/_sim_runner.py
"""The pure simulation runner: config in, files + structured output out.

LLM-agnostic. ``execute_simulation`` is what the agent's ``run_simulation`` tool
calls, but it can be used directly too. Output layout per run:

    <output_root>/<run_id>/
        <substructure>_0000.npy ... _NNNN.npy
        metadata.json
        seed.json              (only when a seed is set; see ``image_seed``)
        preview.png            (best-effort; skipped if matplotlib is unavailable)
"""

from __future__ import annotations

import json
import os
import shutil
import uuid
from collections.abc import Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from dlens.schemas import SimConfig, SimOutput
from dlens.tools._hashing import sha256_file
from dlens.tools._sim_backends import (
    AXION_MASS_SEED_RULE,
    IMAGE_SEED_RULE,
    SimBackend,
    axion_masses_for,
    get_backend,
)

# 8-hex-char run ids are convenient to type but not collision-proof; a handful
# of fresh draws is plenty (collisions are ~1-in-4e9 per draw).
_RUN_ID_ATTEMPTS = 5


def execute_simulation(
    config: SimConfig,
    *,
    backend: SimBackend | None = None,
    output_root: str | os.PathLike[str] = "simulations",
    make_preview: bool = True,
    seed: int | None = None,
    hash_files: bool = False,
) -> SimOutput:
    """Run ``config`` through ``backend`` and persist images + metadata.

    Args:
        config: A validated :class:`SimConfig`.
        backend: Simulation backend; defaults to ``get_backend("auto")``.
        output_root: Base directory under which a per-run folder is created.
        make_preview: If True, write a ``preview.png`` grid (best-effort).
        seed: Optional base seed (#422). When set, it is passed to
            ``backend.generate``, image ``i`` is drawn from
            ``image_seed(seed, i)``, and the seed is recorded in ``seed.json``.
            When ``None``, the backend is called exactly as before and no
            ``seed.json`` is written, so unseeded runs, and custom backends
            that take no seed, are unchanged.
        hash_files: If True, record SHA-256 digests of serialized ``.npy`` files.
            Defaults to False; hashes cover the saved file bytes, including the
            NumPy header.

    For a vortex with ``axion_mass_range`` (#1109), one mass per image is drawn
    before rendering (see ``draw_axion_masses``), passed to the backend as
    ``axion_masses`` and recorded in ``metadata.json``.

    Returns:
        A :class:`SimOutput` (also serialized to ``metadata.json``).

    Raises:
        ValueError: If the metadata contains a non-finite float (``NaN`` or
            ``±Infinity``); ``metadata.json`` is written as strict JSON and
            atomically (see :func:`_write_json_atomic`), and the run directory
            is removed.
    """
    # Before anything is rendered: an unusable seed used to surface only when
    # seed.json was written, and the cleanup below then deleted the whole run.
    if seed is not None:
        seed = validate_seed(seed)
    backend = backend or get_backend("auto")

    # Short run_ids are convenient but can collide; exist_ok=False makes a
    # collision explicit and we retry with a fresh id rather than silently
    # mixing two runs' outputs in one directory.
    for _ in range(_RUN_ID_ATTEMPTS):
        run_id = uuid.uuid4().hex[:8]
        output_dir = Path(output_root) / run_id
        try:
            output_dir.mkdir(parents=True, exist_ok=False)
            break
        except FileExistsError:
            continue
    else:
        raise RuntimeError(
            f"Could not allocate a unique run directory under {output_root!s} "
            f"after {_RUN_ID_ATTEMPTS} attempts."
        )

    try:
        axion_masses = axion_masses_for(config, seed)
        # Passed only in range mode, so backends without the keyword still work.
        mass_kwargs = {} if axion_masses is None else {"axion_masses": axion_masses}
        if seed is None:
            images = backend.generate(config, **mass_kwargs)
        else:
            images = backend.generate(config, seed=seed, **mass_kwargs)
        if not images:
            raise RuntimeError("Backend returned no images.")

        validate_images(images, expected_count=config.num_images)

        filenames: list[str] = []
        file_sha256s: dict[str, str] | None = {} if hash_files else None
        for i, img in enumerate(images):
            fname = f"{config.substructure_type.value}_{i:04d}.npy"
            image_path = output_dir / fname
            np.save(image_path, img)
            filenames.append(fname)
            if file_sha256s is not None:
                file_sha256s[fname] = sha256_file(image_path)

        all_pixels = np.concatenate([np.asarray(img).ravel() for img in images])
        shape = tuple(int(s) for s in np.asarray(images[0]).shape)

        output = SimOutput(
            run_id=run_id,
            config=config,
            num_generated=len(images),
            image_shape=(shape[0], shape[1]),
            pixel_value_range=(float(all_pixels.min()), float(all_pixels.max())),
            timestamp=datetime.now(timezone.utc).isoformat(),
            output_dir=str(output_dir),
            filenames=filenames,
            file_sha256s=file_sha256s,
            axion_masses=(
                None if axion_masses is None else dict(zip(filenames, axion_masses, strict=True))
            ),
            backend=backend.name,
        )

        metadata = output.model_dump(mode="json")
        _write_json_atomic(output_dir / "metadata.json", metadata)
        if seed is not None:
            # Kept out of metadata.json, so unseeded runs write the same files
            # as before #422.
            seed_info = {"seed": seed, "image_seed": IMAGE_SEED_RULE}
            if axion_masses is not None:
                seed_info["axion_mass_seed"] = AXION_MASS_SEED_RULE
            _write_json_atomic(output_dir / "seed.json", seed_info)
    except BaseException:
        try:
            shutil.rmtree(output_dir)
        except BaseException:
            pass
        raise

    if make_preview:
        _write_preview(images, output, output_dir / "preview.png")

    return output


def _write_json_atomic(path: Path, data: Any) -> None:
    """Write ``data`` to ``path`` as strict JSON, atomically (#260).

    Serialization uses ``allow_nan=False`` so ``NaN``/``Infinity`` raise
    ``ValueError`` instead of producing non-standard JSON. The payload is fully
    serialized before touching disk, written to a temporary file in the same
    directory, then moved into place with :func:`os.replace`. On any failure the
    temporary file is removed and an existing ``path`` is left untouched.
    """
    text = json.dumps(data, indent=2, default=str, allow_nan=False)

    tmp_path = path.with_name(f".{path.name}.{uuid.uuid4().hex[:8]}.tmp")
    # Open outside the try block so a name clash does not delete an existing file.
    fh = open(tmp_path, "x", encoding="utf-8")
    try:
        with fh:
            fh.write(text)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_path, path)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise


def validate_seed(seed: Any) -> int:
    """Return ``seed`` as a plain ``int``, or raise ``ValueError``.

    NumPy integers are accepted, as ``DatasetPlan.seed`` accepts them, so a seed
    from ``np.arange(...)`` or ``rng.integers(...)`` works; it is returned as an
    ``int`` so ``seed.json`` and manifests hold a JSON integer. Booleans,
    negative numbers and anything that isn't an integer are rejected.
    """
    if (
        isinstance(seed, bool)
        or not isinstance(seed, (int, np.integer))
        or seed < 0
    ):
        raise ValueError(f"seed must be a non-negative integer; got {seed!r}.")
    return int(seed)


def validate_images(
    images: Sequence[np.ndarray],
    *,
    expected_shape: tuple[int, int] | None = None,
    expected_count: int | None = None,
) -> tuple[int, int]:
    """Verify generated images are non-empty, 2-D numeric, matching shape, and finite.

    Returns the validated ``(height, width)`` tuple.
    """
    if not images:
        raise RuntimeError("Backend returned no images.")
    if expected_count is not None and len(images) != expected_count:
        raise ValueError(
            f"Backend returned {len(images)} image(s); expected {expected_count}."
        )

    target_shape = expected_shape
    for i, img in enumerate(images):
        arr = np.asarray(img)
        if arr.ndim != 2:
            raise ValueError(
                f"Backend returned image {i} with {arr.ndim} dimensions "
                f"(shape {arr.shape}); expected a 2-D array."
            )
        if arr.size == 0:
            raise ValueError(
                f"Backend returned image {i} with empty shape {arr.shape}."
            )
        if arr.dtype.kind not in ("i", "u", "f"):
            raise ValueError(
                f"Backend returned image {i} with unsupported dtype {arr.dtype}; "
                "expected a real numeric array."
            )
        shape_i = (int(arr.shape[0]), int(arr.shape[1]))
        if target_shape is None:
            target_shape = shape_i
        elif shape_i != target_shape:
            raise ValueError(
                f"Backend returned image {i} with shape {shape_i}; "
                f"expected {target_shape}."
            )
        if not np.isfinite(arr).all():
            bad = int(arr.size - np.count_nonzero(np.isfinite(arr)))
            raise ValueError(
                f"Backend returned image {i} with {bad} non-finite "
                f"(NaN or inf) pixel(s)."
            )

    assert target_shape is not None
    return target_shape


def _write_preview(images: list[np.ndarray], output: SimOutput, path: Path) -> None:
    """Write a sqrt-scaled grid preview. Best-effort: never fails the run.

    Builds a ``matplotlib.figure.Figure`` directly instead of using ``pyplot``.
    Such a figure renders with its own Agg canvas, so the process-wide backend
    (which a notebook or GUI session may rely on) is left untouched, and it is
    never registered with pyplot's figure manager, so nothing is left open if
    drawing or saving fails.
    """
    try:
        from matplotlib.figure import Figure
    except Exception:
        return

    try:
        n = min(len(images), 8)
        cols = min(n, 4)
        rows = (n + cols - 1) // cols
        fig = Figure(figsize=(4 * cols, 4 * rows))
        axes = fig.subplots(rows, cols, squeeze=False)
        for idx in range(rows * cols):
            r, c = divmod(idx, cols)
            ax = axes[r, c]
            ax.axis("off")
            if idx < n:
                ax.imshow(np.sqrt(np.abs(images[idx])), cmap="viridis")
                ax.set_title(f"Image {idx + 1}", fontsize=10)

        cfg = output.config
        sub = cfg.substructure_type.value.replace("_", " ").title()
        fig.suptitle(
            f"{sub} | {cfg.model_config_name.value} | "
            f"z_halo={cfg.z_halo}, z_source={cfg.z_source}\n"
            f"Run {output.run_id} | {output.num_generated} images | "
            f"shape {output.image_shape} | backend={output.backend}",
            fontsize=12,
            fontweight="bold",
        )
        fig.tight_layout()
        fig.savefig(path, dpi=120, bbox_inches="tight")
    except Exception:
        return
