# tools/_sim_runner.py
"""The pure simulation runner: config in, files + structured output out.

LLM-agnostic. ``execute_simulation`` is what the agent's ``run_simulation`` tool
calls, but it can be used directly too. Output layout per run:

    <output_root>/<run_id>/
        <substructure>_<run_id>_0000.npy ... _NNNN.npy
        metadata.json
        preview.png            (best-effort; skipped if matplotlib is unavailable)

The run id is part of each image filename so that images from several runs can be
copied into one dataset folder without overwriting each other. The names still
match the ``<class>_*.npy`` pattern the training and inference loaders glob for.
"""

from __future__ import annotations

import json
import os
import shutil
import uuid
from collections.abc import Sequence
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from loguru import logger

from dlens.schemas import SimConfig, SimOutput
from dlens.tools._sim_backends import SimBackend, get_backend

# 8-hex-char run ids are convenient to type but not collision-proof; a handful
# of fresh draws is plenty (collisions are ~1-in-4e9 per draw).
_RUN_ID_ATTEMPTS = 5

# Maximum number of images drawn in preview.png.
_PREVIEW_MAX_IMAGES = 8

# Log the "matplotlib is not installed" notice once per process, not once per run.
_warned_no_matplotlib = False


def execute_simulation(
    config: SimConfig,
    *,
    backend: SimBackend | None = None,
    output_root: str | os.PathLike[str] = "simulations",
    make_preview: bool = True,
) -> SimOutput:
    """Run ``config`` through ``backend`` and persist images + metadata.

    Args:
        config: A validated :class:`SimConfig`.
        backend: Simulation backend; defaults to ``get_backend("auto")``.
        output_root: Base directory under which a per-run folder is created.
        make_preview: If True, write a ``preview.png`` grid (best-effort).

    Returns:
        A :class:`SimOutput` (also serialized to ``metadata.json``).

    Raises:
        RuntimeError: If no unique run directory can be allocated, or if the
            backend returns no images, the wrong number of images, images that
            are not 2-D, images of different shapes, non-numeric images, or
            images containing NaN or infinite values. The run directory is
            removed before the error propagates.
    """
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
        images = _validate_images(backend.generate(config), config)

        # Save each image and track the pixel range as we go, instead of
        # concatenating every image into one large array just to find two numbers.
        filenames: list[str] = []
        pixel_min, pixel_max = np.inf, -np.inf
        for i, img in enumerate(images):
            fname = f"{config.substructure_type.value}_{run_id}_{i:04d}.npy"
            np.save(output_dir / fname, img)
            filenames.append(fname)
            pixel_min = min(pixel_min, float(img.min()))
            pixel_max = max(pixel_max, float(img.max()))

        height, width = images[0].shape
        output = SimOutput(
            run_id=run_id,
            config=config,
            num_generated=len(images),
            image_shape=(int(height), int(width)),
            pixel_value_range=(pixel_min, pixel_max),
            timestamp=datetime.now(timezone.utc).isoformat(),
            output_dir=str(output_dir),
            filenames=filenames,
            backend=backend.name,
        )

        _write_text_atomic(
            output_dir / "metadata.json",
            json.dumps(output.model_dump(mode="json"), indent=2, default=str, allow_nan=False),
        )
    except BaseException:
        shutil.rmtree(output_dir, ignore_errors=True)
        raise

    if make_preview:
        _write_preview(images, output, output_dir / "preview.png")

    return output


def _validate_images(raw: object, config: SimConfig) -> list[np.ndarray]:
    """Check the backend's output and return it as a list of 2-D arrays.

    Accepts either a sequence of 2-D arrays or a single stacked ``(N, H, W)``
    array. Raises :class:`RuntimeError` with a specific message when the output
    cannot be saved as a valid dataset.
    """
    # A stacked array would make ``if not images`` ambiguous; split it first.
    if isinstance(raw, np.ndarray):
        if raw.ndim != 3:
            raise RuntimeError(
                f"Backend returned a single array with shape {raw.shape}; "
                "expected a list of 2-D images or an (N, H, W) array."
            )
        images = list(raw)
    elif isinstance(raw, Sequence) and not isinstance(raw, (str, bytes)):
        images = [np.asarray(img) for img in raw]
    else:
        raise RuntimeError(
            f"Backend returned {type(raw).__name__}; expected a list of 2-D images."
        )

    if not images:
        raise RuntimeError("Backend returned no images.")

    if len(images) != config.num_images:
        raise RuntimeError(
            f"Backend returned {len(images)} images; config requested {config.num_images}."
        )

    expected_shape = images[0].shape
    for i, img in enumerate(images):
        if img.ndim != 2:
            raise RuntimeError(
                f"Image {i} has shape {img.shape}; every image must be 2-D."
            )
        if img.shape != expected_shape:
            raise RuntimeError(
                f"Image {i} has shape {img.shape}; image 0 has shape {expected_shape}. "
                "All images in a run must have the same shape."
            )
        if not (np.issubdtype(img.dtype, np.integer) or np.issubdtype(img.dtype, np.floating)):
            raise RuntimeError(
                f"Image {i} has dtype {img.dtype}; expected integer or floating-point pixels."
            )
        if np.issubdtype(img.dtype, np.floating) and not np.isfinite(img).all():
            raise RuntimeError(f"Image {i} contains NaN or infinite pixel values.")

    return images


def _write_text_atomic(path: Path, text: str) -> None:
    """Write ``text`` to ``path`` via a temporary file, so a crash never leaves a partial file."""
    tmp = path.with_name(f".{path.name}.tmp")
    tmp.write_text(text)
    os.replace(tmp, path)


def _write_preview(images: list[np.ndarray], output: SimOutput, path: Path) -> None:
    """Write a sqrt-scaled grid preview. Best-effort: never fails the run.

    Uses ``matplotlib.figure.Figure`` directly rather than ``pyplot``, so it does
    not change the process-wide matplotlib backend (which would break plots in a
    notebook or GUI session) and leaves no open figures behind if drawing fails.
    """
    global _warned_no_matplotlib
    try:
        from matplotlib.figure import Figure
    except ImportError:
        if not _warned_no_matplotlib:
            logger.warning(
                "Skipping preview.png: matplotlib is not installed "
                "(pip install matplotlib to enable previews)."
            )
            _warned_no_matplotlib = True
        return

    try:
        n = min(len(images), _PREVIEW_MAX_IMAGES)
        cols = min(n, 4)
        rows = (n + cols - 1) // cols
        fig = Figure(figsize=(4 * cols, 4 * rows))
        axes = np.atleast_2d(fig.subplots(rows, cols, squeeze=False))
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
    except Exception as exc:
        logger.warning(f"Could not write preview for run {output.run_id}: {exc}")
