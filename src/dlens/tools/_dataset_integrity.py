"""Dataset SHA-256 calculation and manifest integrity checks."""

from __future__ import annotations

import hashlib
import os
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING

from dlens.tools._dataset_discovery import iter_class_files
from dlens.tools._hashing import ChecksumMismatchError, sha256_file, verify_sha256
from dlens.schemas._dataset_plan import ChunkStatus

if TYPE_CHECKING:
    from dlens.schemas._dataset_plan import DatasetManifest

DATASET_SHA256_RULE = (
    "SHA-256 of UTF-8 filename-sorted '<file_sha256>  <filename>\\n' lines."
)


def dataset_sha256_from_hashes(file_hashes: Mapping[str, str]) -> str:
    """Hash filename-sorted ``<sha256>  <filename>\\n`` records."""
    lines = "".join(
        f"{file_hashes[name]}  {name}\n" for name in sorted(file_hashes)
    )
    return hashlib.sha256(lines.encode("utf-8")).hexdigest()


def loader_file_sha256s(
    dataset_directory: str | os.PathLike[str], class_names: Sequence[str]
) -> dict[str, str]:
    """Return ``{filename: sha256}`` for every loader-visible class ``.npy`` file.

    These are the files the training loaders read, so callers can compare two
    splits file by file and build the dataset digest from one read of each file.
    """
    if not class_names:
        raise ValueError("class_names must not be empty.")
    root = Path(dataset_directory)
    class_files = iter_class_files(str(root), class_names)
    missing = [name for name, files in class_files if not files]
    if missing:
        raise ValueError(
            f"No .npy samples found under {str(root)!r} for class(es) {missing}."
        )
    return {
        Path(path).name: sha256_file(path)
        for _, paths in class_files
        for path in paths
    }


def canonical_dataset_sha256(
    dataset_directory: str | os.PathLike[str], class_names: Sequence[str]
) -> str:
    """Hash loader-visible class ``.npy`` files in canonical filename order.

    A published dataset recipe may instead hash every ``*.npy`` in the
    directory. Both use filename-sorted ``<sha256>  <filename>\\n`` records, so
    the digests match when no unrelated ``.npy`` files are present; otherwise
    the recipe may include files this loader-focused digest excludes.
    """
    return dataset_sha256_from_hashes(
        loader_file_sha256s(dataset_directory, class_names)
    )


def verify_dataset_manifest(
    manifest: DatasetManifest, dataset_directory: str | os.PathLike[str]
) -> None:
    """Verify class ordering, loader-visible inventory, and any recorded hashes."""
    if manifest.class_names != manifest.plan.resolved_class_names():
        raise ValueError(
            "Manifest class_names do not match the dataset plan's class order: "
            f"{manifest.class_names!r} != {manifest.plan.resolved_class_names()!r}."
        )

    root = Path(dataset_directory)
    listed_by_class: dict[str, list[str]] = {
        name: [] for name in manifest.class_names
    }
    recorded_hashes: dict[str, str] = {}
    for chunk in manifest.chunks:
        if chunk.status != ChunkStatus.COMPLETED:
            raise ValueError(
                f"Manifest chunk {chunk.chunk_index} is not completed "
                f"(status: {chunk.status.value})."
            )
        if chunk.class_name not in listed_by_class:
            raise ValueError(
                f"Manifest chunk {chunk.chunk_index} has undeclared class "
                f"{chunk.class_name!r}."
            )
        if len(chunk.filenames) != chunk.generated_count:
            raise ValueError(
                f"Manifest chunk {chunk.chunk_index} records {len(chunk.filenames)} "
                f"filename(s), but generated_count is {chunk.generated_count}."
            )
        for filename in chunk.filenames:
            if Path(filename).name != filename or filename in listed_by_class[chunk.class_name]:
                raise ValueError(
                    f"Manifest contains an invalid or duplicate filename: {filename!r}."
                )
            listed_by_class[chunk.class_name].append(filename)
        for filename, digest in (chunk.file_sha256s or {}).items():
            if filename not in chunk.filenames:
                raise ValueError(
                    f"Manifest hash for {filename!r} is not in chunk "
                    f"{chunk.chunk_index}'s filename inventory."
                )
            if filename in recorded_hashes:
                raise ValueError(f"Manifest records duplicate filename {filename!r}.")
            recorded_hashes[filename] = digest

    actual_by_class = {
        name: [Path(path).name for path in paths]
        for name, paths in iter_class_files(str(root), manifest.class_names)
    }
    missing = sorted(
        (name, filename)
        for name, filenames in listed_by_class.items()
        for filename in filenames
        if (
            filename not in actual_by_class[name]
            or not (root / filename).is_file()
        )
    )
    unexpected = sorted(
        (name, filename)
        for name, filenames in actual_by_class.items()
        for filename in filenames
        if filename not in listed_by_class[name]
    )
    if missing or unexpected:
        details = []
        if missing:
            details.append(f"missing manifest-listed files: {missing!r}")
        if unexpected:
            details.append(f"unexpected loader-visible files: {unexpected!r}")
        raise ValueError("Dataset manifest inventory mismatch: " + "; ".join(details))

    actual_counts = {name: len(files) for name, files in actual_by_class.items()}
    if actual_counts != manifest.per_class_generated:
        raise ValueError(
            "Manifest per_class_generated does not match the loader-visible file "
            f"counts: {manifest.per_class_generated!r} != {actual_counts!r}."
        )
    if sum(actual_counts.values()) != manifest.total_generated:
        raise ValueError(
            "Manifest total_generated does not match the loader-visible file count: "
            f"{manifest.total_generated} != {sum(actual_counts.values())}."
        )

    digest_present = manifest.dataset_sha256 is not None
    if digest_present != (manifest.dataset_sha256_rule is not None):
        raise ValueError(
            "Manifest dataset_sha256 and dataset_sha256_rule must be present together."
        )
    if manifest.dataset_sha256_rule not in (None, DATASET_SHA256_RULE):
        raise ValueError(
            f"Unsupported dataset SHA-256 rule: {manifest.dataset_sha256_rule!r}."
        )
    if manifest.hash_files:
        missing_hashes = sorted(
            filename
            for filenames in listed_by_class.values()
            for filename in filenames
            if filename not in recorded_hashes
        )
        if missing_hashes:
            raise ValueError(
                "Manifest has hash_files=True, but per-file SHA-256 hash(es) are "
                f"missing for: {missing_hashes!r}."
            )
        if not digest_present:
            raise ValueError(
                "Manifest has hash_files=True, but dataset_sha256 and "
                "dataset_sha256_rule are missing."
            )

    if recorded_hashes or digest_present:
        if digest_present:
            actual_hashes = {
                filename: sha256_file(root / filename)
                for filenames in actual_by_class.values()
                for filename in filenames
            }
            for filename, expected in recorded_hashes.items():
                actual = actual_hashes[filename]
                if actual != expected:
                    raise ChecksumMismatchError(root / filename, expected, actual)
            actual_digest = dataset_sha256_from_hashes(actual_hashes)
            if actual_digest != manifest.dataset_sha256:
                raise ValueError(
                    "Dataset SHA-256 mismatch: expected "
                    f"{manifest.dataset_sha256}, got {actual_digest}."
                )
        else:
            for filename, expected in recorded_hashes.items():
                verify_sha256(root / filename, expected)
