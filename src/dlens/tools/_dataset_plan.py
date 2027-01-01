# tools/_dataset_plan.py
"""Offline-first runner for multi-class :class:`DatasetPlan` generation (``#423``).

Splits classes exceeding ``SimConfig.num_images`` (100) into validated chunks,
writes uniquely named ``<class>_NNNNN.npy`` files into a single ``DatasetRef``
directory, and records progress + software provenance in ``manifest.json``.
"""

from __future__ import annotations

import importlib.metadata
import os
import platform
import re
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from dlens.schemas._dataset_plan import (
    ChunkRecord,
    ChunkStatus,
    DatasetClassSpec,
    DatasetManifest,
    DatasetPlan,
    DatasetPlanStatus,
)
from dlens.schemas._simulation import SubstructureType
from dlens.tools._sim_backends import (
    _SHAPE_BY_MODEL,
    AXION_MASS_SEED_RULE,
    IMAGE_SEED_RULE,
    MockBackend,
    SimBackend,
    axion_masses_for,
    deeplense_available,
    get_backend,
)
from dlens.tools._sim_runner import validate_images, validate_seed
from dlens.tools._dataset_integrity import (
    DATASET_SHA256_RULE,
    dataset_sha256_from_hashes,
)
from dlens.tools._hashing import sha256_file

_PLAN_ID_ATTEMPTS = 5
_PLAN_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]*$")
CHUNK_SEED_RULE = (
    "chunk_seed = (w[0] << 32) | w[1] with "
    "w = numpy.random.SeedSequence([seed, chunk_index]).generate_state(2); "
    "image k of a chunk (k = file index - start_index) uses "
    f"{IMAGE_SEED_RULE} with seed=chunk_seed, index=k"
)
# Per-image axion masses of a range-mode vortex chunk (#1109).
CHUNK_AXION_MASS_SEED_RULE = (
    f"image k of a chunk uses {AXION_MASS_SEED_RULE} with seed=chunk_seed, index=k"
)
_TRACKED_PACKAGES = (
    "dlens",
    "numpy",
    "pydantic",
    "torch",
    "deeplense",
    "lenstronomy",
    "pyHalo",
    "colossus",
)
# importlib.metadata looks up the installed distribution, which is not always
# named after the package it ships: DeepLenseSim is imported as ``deeplense``.
_DISTRIBUTION_NAMES = {"deeplense": "DeepLenseSim"}


@dataclass(frozen=True)
class _ChunkTask:
    chunk_index: int
    spec: DatasetClassSpec
    disk_name: str
    start_index: int
    count: int


@dataclass(frozen=True)
class DatasetPlanEstimate:
    """Estimated image, chunk, disk, and runtime footprint for a ``DatasetPlan``."""

    total_images: int
    total_chunks: int
    image_shape: tuple[int, int]
    estimated_disk_bytes: int
    estimated_disk_human: str
    estimated_time_seconds: tuple[float, float]
    estimated_time_human: str


def _format_bytes(num_bytes: int) -> str:
    value = float(num_bytes)
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if round(value, 1) < 1024.0 or unit == "TB":
            if unit == "B":
                return f"{int(value)} B"
            return f"{value:.1f} {unit}"
        value /= 1024.0
    return f"{num_bytes} B"


def _format_duration(seconds: float) -> str:
    if seconds < 1.0:
        return "< 1s"
    if round(seconds) < 60:
        return f"~{round(seconds)}s"
    minutes = seconds / 60.0
    if round(minutes) < 60:
        return f"~{minutes:.1f} min" if round(minutes, 1) < 10.0 else f"~{round(minutes)} min"
    return f"~{seconds / 3600.0:.1f} hr"


def estimate_dataset_plan_resources(
    plan: DatasetPlan, *, backend_name: str = "auto"
) -> DatasetPlanEstimate:
    """Estimate chunk count, disk space, and runtime before executing ``plan``."""
    tasks = _plan_chunks(plan)
    total_images = sum(task.count for task in tasks)
    total_chunks = len(tasks)
    dim = _SHAPE_BY_MODEL[plan.model_config_name]
    image_shape = (dim, dim)

    # Conservative 8 bytes/pixel (float64/int64) + 128 B .npy header + manifest ledger.
    estimated_disk_bytes = (
        total_images * (dim * dim * 8 + 128)
        + 512
        + total_chunks * 320
        + total_images * 28
    )

    resolved = (backend_name or "auto").lower()
    if resolved == "auto":
        resolved = "deeplense" if deeplense_available() else "mock"

    if resolved == "mock":
        lo_s = total_images * 0.001
        hi_s = max(0.01, total_images * 0.005)
        time_label = (
            f"{_format_duration(hi_s)} (mock backend estimate)"
            if hi_s >= 1.0
            else "< 1s (mock backend estimate)"
        )
    else:
        # Measured in sandbox container on 1 CPU (~0.35-0.50 s/img across Model_I/II/III).
        per_img = (0.1, 0.6)
        lo_s = total_images * per_img[0]
        hi_s = total_images * per_img[1]
        time_label = (
            f"{_format_duration(lo_s)} to {_format_duration(hi_s)} "
            f"({resolved} backend approx.)"
        )

    return DatasetPlanEstimate(
        total_images=total_images,
        total_chunks=total_chunks,
        image_shape=image_shape,
        estimated_disk_bytes=estimated_disk_bytes,
        estimated_disk_human=f"~{_format_bytes(estimated_disk_bytes)}",
        estimated_time_seconds=(lo_s, hi_s),
        estimated_time_human=time_label,
    )


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _collect_software_versions() -> dict[str, str | None]:
    versions: dict[str, str | None] = {"python": platform.python_version()}
    for pkg in _TRACKED_PACKAGES:
        try:
            versions[pkg] = importlib.metadata.version(_DISTRIBUTION_NAMES.get(pkg, pkg))
        except importlib.metadata.PackageNotFoundError:
            versions[pkg] = None
    return versions


def _plan_chunks(plan: DatasetPlan) -> list[_ChunkTask]:
    tasks: list[_ChunkTask] = []
    chunk_idx = 0
    for spec in plan.classes:
        disk_name = plan.disk_name_for(spec)
        offset = 0
        remaining = spec.num_images
        while remaining > 0:
            count = min(plan.max_chunk_size, remaining)
            tasks.append(
                _ChunkTask(
                    chunk_index=chunk_idx,
                    spec=spec,
                    disk_name=disk_name,
                    start_index=offset,
                    count=count,
                )
            )
            offset += count
            remaining -= count
            chunk_idx += 1
    return tasks


def chunk_seed(base_seed: int, chunk_index: int) -> int:
    """Derive a deterministic 64-bit seed for ``chunk_index`` from ``base_seed``."""
    base_seed = validate_seed(base_seed)
    words = np.random.SeedSequence([base_seed, chunk_index]).generate_state(2)
    return int((int(words[0]) << 32) | int(words[1]))


def _resolve_plan_seed(plan: DatasetPlan, seed: int | None) -> int | None:
    if seed is not None:
        seed = validate_seed(seed)
    if plan.seed is not None and seed is not None and plan.seed != seed:
        raise ValueError(
            f"Conflicting seeds: plan.seed={plan.seed} does not match seed={seed}."
        )
    return seed if seed is not None else plan.seed


def _backend_for_chunk(backend: SimBackend, chunk_index: int) -> SimBackend:
    """Private stopgap for unseeded ``MockBackend`` chunks (#423).

    When ``seed is None``, ``MockBackend.generate()`` resets
    ``np.random.default_rng(self._seed)`` on every call, which would clone chunk 0
    across later chunks. Stepping ``_seed`` per chunk keeps unseeded chunks
    distinct while leaving seeded runs and custom backends untouched.
    """
    if isinstance(backend, MockBackend):
        return MockBackend(seed=backend._seed + chunk_index)
    return backend


def _temp_path(path: Path) -> Path:
    """A hidden sibling of ``path`` to write before ``os.replace``.

    Not ``tempfile``: it creates files as 0600 whatever the umask, and
    ``os.replace`` keeps that mode, so other users couldn't read the dataset.
    """
    return path.with_name(f".{path.stem}.{uuid.uuid4().hex[:8]}.tmp")


def _save_npy_atomic(path: Path, array: np.ndarray) -> None:
    tmp_path = _temp_path(path)
    tmp = open(tmp_path, "xb")  # outside the try: never remove a file we didn't create
    try:
        with tmp:
            np.save(tmp, np.asarray(array), allow_pickle=False)
        os.replace(tmp_path, path)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise


def _write_text_atomic(path: Path, text: str) -> None:
    tmp_path = _temp_path(path)
    tmp = open(tmp_path, "x", encoding="utf-8")  # outside the try, as above
    try:
        with tmp:
            tmp.write(text)
        os.replace(tmp_path, path)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise


def _write_manifest(output_dir: Path, manifest: DatasetManifest) -> None:
    _write_text_atomic(
        output_dir / "manifest.json",
        manifest.model_dump_json(indent=2),
    )


def _allocate_output_dir(
    output_root: str | os.PathLike[str], plan_id: str | None
) -> tuple[str, Path]:
    base = Path(output_root)
    base.mkdir(parents=True, exist_ok=True)

    if plan_id is not None:
        if not _PLAN_ID_RE.fullmatch(plan_id):
            raise ValueError(
                f"plan_id must match {_PLAN_ID_RE.pattern!r}; got {plan_id!r}."
            )
        output_dir = base / plan_id
        output_dir.mkdir(parents=False, exist_ok=False)
        return plan_id, output_dir

    for _ in range(_PLAN_ID_ATTEMPTS):
        candidate = uuid.uuid4().hex[:8]
        output_dir = base / candidate
        try:
            output_dir.mkdir(parents=False, exist_ok=False)
            return candidate, output_dir
        except FileExistsError:
            continue

    raise RuntimeError(
        f"Could not allocate a unique dataset directory under {output_root!s} "
        f"after {_PLAN_ID_ATTEMPTS} attempts."
    )


def _uses_axion_mass_range(plan: DatasetPlan, spec: DatasetClassSpec) -> bool:
    """True when ``spec`` is a vortex class drawing one mass per image (#1109)."""
    return (
        spec.substructure_type == SubstructureType.VORTEX
        and plan.resolve_axion_mass(spec)[1] is not None
    )


def _index_width(plan: DatasetPlan) -> int:
    return max(5, max(len(str(spec.num_images - 1)) for spec in plan.classes))


def _expected_chunk_filenames(task: _ChunkTask, index_width: int) -> list[str]:
    return [
        f"{task.disk_name}_{task.start_index + offset_i:0{index_width}d}.npy"
        for offset_i in range(task.count)
    ]


def _run_pending_chunks(
    manifest: DatasetManifest,
    *,
    tasks: list[_ChunkTask],
    output_dir: Path,
    backend: SimBackend,
    index_width: int,
    dataset_shape: tuple[int, int] | None,
) -> DatasetManifest:
    plan = manifest.plan
    hash_files = manifest.hash_files
    if hash_files:
        manifest.dataset_sha256 = None
        manifest.dataset_sha256_rule = None
    current_versions = _collect_software_versions()
    chunk_versions = (
        current_versions if current_versions != manifest.software_versions else None
    )
    for task in tasks:
        chunk_rec = manifest.chunks[task.chunk_index]
        if chunk_rec.status == ChunkStatus.COMPLETED:
            continue

        chunk_cfg = plan.to_sim_config(task.spec, num_images=task.count)
        chunk_rec.error = None
        chunk_rec.generated_count = 0
        chunk_rec.filenames = []
        chunk_rec.file_sha256s = None
        chunk_rec.axion_masses = None
        chunk_rec.software_versions = None

        try:
            axion_masses = axion_masses_for(chunk_cfg, chunk_rec.seed)
            # Passed only in range mode, so backends without the keyword still work.
            mass_kwargs = {} if axion_masses is None else {"axion_masses": axion_masses}
            if chunk_rec.seed is None:
                images = _backend_for_chunk(backend, task.chunk_index).generate(
                    chunk_cfg, **mass_kwargs
                )
            else:
                images = backend.generate(chunk_cfg, seed=chunk_rec.seed, **mass_kwargs)
            dataset_shape = validate_images(
                images,
                expected_shape=dataset_shape,
                expected_count=task.count,
            )

            filenames: list[str] = []
            file_sha256s: dict[str, str] | None = {} if hash_files else None
            for fname, img in zip(
                _expected_chunk_filenames(task, index_width), images, strict=True
            ):
                image_path = output_dir / fname
                _save_npy_atomic(image_path, img)
                filenames.append(fname)
                if file_sha256s is not None:
                    file_sha256s[fname] = sha256_file(image_path)

            all_pixels = np.concatenate([np.asarray(img).ravel() for img in images])
            chunk_ts = _utc_now()
            chunk_rec.generated_count = len(filenames)
            chunk_rec.status = ChunkStatus.COMPLETED
            chunk_rec.filenames = filenames
            chunk_rec.file_sha256s = file_sha256s
            chunk_rec.axion_masses = (
                None if axion_masses is None else dict(zip(filenames, axion_masses, strict=True))
            )
            chunk_rec.software_versions = (
                dict(chunk_versions) if chunk_versions is not None else None
            )
            chunk_rec.pixel_value_range = (
                float(all_pixels.min()),
                float(all_pixels.max()),
            )
            chunk_rec.timestamp = chunk_ts

            manifest.image_shape = dataset_shape
            manifest.total_generated += len(filenames)
            manifest.per_class_generated[task.disk_name] += len(filenames)
            manifest.updated_at = chunk_ts
            _write_manifest(output_dir, manifest)
        except BaseException as exc:
            chunk_rec.status = ChunkStatus.FAILED
            chunk_rec.error = f"{type(exc).__name__}: {exc}"
            chunk_rec.timestamp = _utc_now()
            manifest.status = DatasetPlanStatus.FAILED
            manifest.updated_at = chunk_rec.timestamp
            _write_manifest(output_dir, manifest)
            raise

    if any(chunk.status != ChunkStatus.COMPLETED for chunk in manifest.chunks):
        raise RuntimeError("Cannot complete dataset plan while chunks remain unfinished.")
    if hash_files:
        all_hashes = {
            filename: digest.lower()
            for chunk in manifest.chunks
            for filename, digest in (chunk.file_sha256s or {}).items()
        }
        expected_files = {
            filename for chunk in manifest.chunks for filename in chunk.filenames
        }
        if set(all_hashes) != expected_files:
            raise RuntimeError("Cannot calculate dataset digest: chunk file hashes are incomplete.")
        manifest.dataset_sha256 = dataset_sha256_from_hashes(all_hashes)
        manifest.dataset_sha256_rule = DATASET_SHA256_RULE
    else:
        manifest.dataset_sha256 = None
        manifest.dataset_sha256_rule = None
    manifest.status = DatasetPlanStatus.COMPLETED
    manifest.updated_at = _utc_now()
    _write_manifest(output_dir, manifest)
    return manifest


def execute_dataset_plan(
    plan: DatasetPlan,
    *,
    backend: SimBackend | None = None,
    output_root: str | os.PathLike[str] = "datasets",
    plan_id: str | None = None,
    seed: int | None = None,
    hash_files: bool = False,
) -> DatasetManifest:
    """Execute ``plan`` into one directory with unique filenames and a manifest.

    With ``hash_files=True``, record SHA-256 for each serialized ``.npy`` file
    and a canonical dataset digest after every chunk completes successfully.
    """
    resolved_seed = _resolve_plan_seed(plan, seed)
    backend = backend or get_backend("auto")
    resolved_id, output_dir = _allocate_output_dir(output_root, plan_id)

    tasks = _plan_chunks(plan)
    index_width = _index_width(plan)
    now = _utc_now()
    class_names = plan.resolved_class_names()

    manifest = DatasetManifest(
        plan_id=resolved_id,
        status=DatasetPlanStatus.RUNNING,
        created_at=now,
        updated_at=now,
        output_dir=str(output_dir),
        plan=plan,
        class_names=class_names,
        class_mapping=plan.resolved_class_mapping(),
        image_shape=None,
        total_requested=sum(spec.num_images for spec in plan.classes),
        total_generated=0,
        per_class_requested={
            plan.disk_name_for(spec): spec.num_images for spec in plan.classes
        },
        per_class_generated={name: 0 for name in class_names},
        backend=backend.name,
        hash_files=hash_files,
        seed=resolved_seed,
        seed_rule=CHUNK_SEED_RULE if resolved_seed is not None else None,
        axion_mass_seed_rule=(
            CHUNK_AXION_MASS_SEED_RULE
            if resolved_seed is not None
            and any(_uses_axion_mass_range(plan, spec) for spec in plan.classes)
            else None
        ),
        software_versions=_collect_software_versions(),
        chunks=[
            ChunkRecord(
                chunk_index=task.chunk_index,
                substructure_type=task.spec.substructure_type,
                class_name=task.disk_name,
                start_index=task.start_index,
                requested_count=task.count,
                seed=(
                    chunk_seed(resolved_seed, task.chunk_index)
                    if resolved_seed is not None
                    else None
                ),
            )
            for task in tasks
        ],
    )
    manifest._manifest_dir = output_dir.resolve()
    _write_manifest(output_dir, manifest)

    return _run_pending_chunks(
        manifest,
        tasks=tasks,
        output_dir=output_dir,
        backend=backend,
        index_width=index_width,
        dataset_shape=None,
    )


def _resolve_resume_backend(
    manifest: DatasetManifest, backend: SimBackend | None
) -> SimBackend:
    if backend is None:
        try:
            return get_backend(manifest.backend)
        except ValueError as exc:
            raise ValueError(
                f"Cannot infer backend {manifest.backend!r} on resume; pass backend= explicitly."
            ) from exc
    if backend.name != manifest.backend:
        raise ValueError(
            f"Cannot resume dataset plan generated by backend {manifest.backend!r} "
            f"using {backend.name!r}."
        )
    return backend


def _is_valid_chunk_file(path: Path, expected_shape: tuple[int, int] | None) -> bool:
    """Verify ``path`` is a readable, untruncated 2-D real numeric ``.npy`` file."""
    readers = {
        (1, 0): np.lib.format.read_array_header_1_0,
        (2, 0): np.lib.format.read_array_header_2_0,
    }
    try:
        with open(path, "rb") as f:
            reader = readers.get(np.lib.format.read_magic(f))
            if reader is None:
                return False
            shape, _, dtype = reader(f)
            data_offset = f.tell()
        if (
            dtype.hasobject
            or dtype.kind not in ("i", "u", "f")
            or len(shape) != 2
        ):
            return False
        if (
            expected_shape is not None
            and (int(shape[0]), int(shape[1])) != expected_shape
        ):
            return False
        if int(shape[0]) <= 0 or int(shape[1]) <= 0:
            return False
        expected_bytes = int(shape[0]) * int(shape[1]) * int(dtype.itemsize)
        return (path.stat().st_size - data_offset) == expected_bytes
    except Exception:
        return False


def _validate_resume_layout(
    manifest: DatasetManifest, tasks: list[_ChunkTask]
) -> None:
    """Validate the whole manifest layout against ``tasks`` before mutating disk."""
    if manifest.class_names != manifest.plan.resolved_class_names():
        raise ValueError(
            f"Manifest class_names ({manifest.class_names}) do not match "
            f"plan class names ({manifest.plan.resolved_class_names()})."
        )
    if len(manifest.chunks) != len(tasks):
        raise ValueError(
            f"Manifest chunk count ({len(manifest.chunks)}) does not match plan "
            f"chunk count ({len(tasks)})."
        )
    for task, chunk_rec in zip(tasks, manifest.chunks, strict=True):
        if (
            chunk_rec.chunk_index != task.chunk_index
            or chunk_rec.substructure_type != task.spec.substructure_type
            or chunk_rec.class_name != task.disk_name
            or chunk_rec.start_index != task.start_index
            or chunk_rec.requested_count != task.count
        ):
            raise ValueError(
                f"Manifest chunk {chunk_rec.chunk_index} does not match expected plan layout."
            )
    if manifest.image_shape is None and any(
        chunk_rec.status == ChunkStatus.COMPLETED for chunk_rec in manifest.chunks
    ):
        raise ValueError(
            "Manifest image_shape is missing while at least one chunk is marked "
            "completed."
        )

def resume_dataset_plan(
    path: str | os.PathLike[str],
    *,
    backend: SimBackend | None = None,
) -> DatasetManifest:
    """Resume an interrupted dataset plan from its ``manifest.json`` on disk.

    Completed chunks whose ``.npy`` files pass a header/shape check against
    ``manifest.image_shape`` are kept without re-running. For hashed manifests,
    each file's contents are also checked against its recorded SHA-256. Any
    incomplete or corrupted chunk (including partial files left behind when a
    write failed mid-chunk) and stray temp files are cleaned and re-executed.
    If all chunks are intact, resume saves corrected generation counts without
    regenerating images. A healthy completed manifest is left untouched.
    If the installed versions differ from the manifest's ``software_versions``,
    each chunk rendered by the resume records them in its own ``software_versions``.

    When ``backend`` is ``None``, the backend is reconstructed from
    ``manifest.backend`` with default settings (``get_backend(manifest.backend)``),
    so constructor options such as an unseeded ``MockBackend`` seed or a custom
    Docker image are not carried over—pass an identically configured
    ``backend`` explicitly when resuming if those settings must match. Call this
    only after the prior run has stopped: there is no directory lock, and cleanup
    deletes ``.*.tmp`` files that a concurrent live run could still be writing.
    """
    target = Path(path)
    output_dir = target if target.is_dir() else target.parent
    manifest = load_manifest(target)
    resolved_backend = _resolve_resume_backend(manifest, backend)

    tasks = _plan_chunks(manifest.plan)
    _validate_resume_layout(manifest, tasks)

    index_width = _index_width(manifest.plan)
    per_class_done = {name: 0 for name in manifest.class_names}
    verified_completed = 0
    to_reset: list[tuple[ChunkRecord, list[str]]] = []

    for task, chunk_rec in zip(tasks, manifest.chunks, strict=True):
        expected_names = _expected_chunk_filenames(task, index_width)
        metadata_valid = (
            chunk_rec.status == ChunkStatus.COMPLETED
            and chunk_rec.generated_count == task.count
            and chunk_rec.filenames == expected_names
            # A range-mode chunk must say which mass each image was rendered with.
            and (
                not _uses_axion_mass_range(manifest.plan, task.spec)
                or set(chunk_rec.axion_masses or {}) == set(expected_names)
            )
        )
        if not metadata_valid:
            to_reset.append((chunk_rec, expected_names))
            continue

        files_valid = all(
            _is_valid_chunk_file(output_dir / fname, manifest.image_shape)
            for fname in expected_names
        )
        hashes_valid = not manifest.hash_files or (
            files_valid
            and set(chunk_rec.file_sha256s or {}) == set(expected_names)
            and all(
                sha256_file(output_dir / fname)
                == (chunk_rec.file_sha256s or {})[fname].lower()
                for fname in expected_names
            )
        )
        intact = files_valid and hashes_valid
        if intact:
            per_class_done[task.disk_name] += task.count
            verified_completed += 1
        else:
            to_reset.append((chunk_rec, expected_names))

    for chunk_rec, expected_names in to_reset:
        chunk_rec.status = ChunkStatus.PENDING
        chunk_rec.generated_count = 0
        chunk_rec.filenames = []
        chunk_rec.file_sha256s = None
        chunk_rec.axion_masses = None
        chunk_rec.pixel_value_range = None
        chunk_rec.timestamp = None
        chunk_rec.error = None
        for fname in expected_names:
            (output_dir / fname).unlink(missing_ok=True)

    for tmp_file in output_dir.glob(".*.tmp"):
        tmp_file.unlink(missing_ok=True)

    total_done = sum(per_class_done.values())
    counts_changed = (
        manifest.total_generated != total_done
        or manifest.per_class_generated != per_class_done
    )
    manifest.output_dir = str(output_dir)
    manifest.total_generated = total_done
    manifest.per_class_generated = per_class_done

    expected_dataset_sha256 = None
    if manifest.hash_files and verified_completed == len(tasks):
        all_hashes = {
            filename: digest.lower()
            for chunk in manifest.chunks
            for filename, digest in (chunk.file_sha256s or {}).items()
        }
        expected_dataset_sha256 = dataset_sha256_from_hashes(all_hashes)

    if (
        manifest.status == DatasetPlanStatus.COMPLETED
        and verified_completed == len(tasks)
        and manifest.image_shape is not None
        and (
            not manifest.hash_files
            or (
                manifest.dataset_sha256 == expected_dataset_sha256
                and manifest.dataset_sha256_rule == DATASET_SHA256_RULE
            )
        )
    ):
        if counts_changed:
            manifest.updated_at = _utc_now()
            _write_manifest(output_dir, manifest)
        return manifest

    dataset_shape = manifest.image_shape if verified_completed > 0 else None
    if manifest.hash_files:
        manifest.dataset_sha256 = None
        manifest.dataset_sha256_rule = None
    manifest.status = DatasetPlanStatus.RUNNING
    manifest.image_shape = dataset_shape
    manifest.updated_at = _utc_now()
    _write_manifest(output_dir, manifest)

    return _run_pending_chunks(
        manifest,
        tasks=tasks,
        output_dir=output_dir,
        backend=resolved_backend,
        index_width=index_width,
        dataset_shape=dataset_shape,
    )


def load_manifest(path: str | os.PathLike[str]) -> DatasetManifest:
    """Load and validate ``manifest.json`` from a dataset directory or file path."""
    target = Path(path)
    manifest_path = target / "manifest.json" if target.is_dir() else target
    manifest = DatasetManifest.model_validate_json(
        manifest_path.read_text(encoding="utf-8")
    )
    manifest._manifest_dir = manifest_path.resolve().parent
    return manifest
