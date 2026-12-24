"""Audit dataset splits for byte-identical NumPy image files."""

from __future__ import annotations

import hashlib
import os
from collections import defaultdict
from pathlib import Path


def _raise_walk_error(error: OSError) -> None:
    raise error


def _sha256_file(path: Path) -> str:
    """Calculate SHA-256 using chunked reads."""
    digest = hashlib.sha256()

    with path.open("rb") as file:
        while chunk := file.read(1024 * 1024):
            digest.update(chunk)

    return digest.hexdigest()


def _check_cross_split_path(
    path: Path,
    split_name: str,
    split_root: Path,
    other_splits: dict[str, Path],
) -> None:
    """Raise ValueError if ``path`` resolves into or encloses another split."""
    resolved = path.resolve()
    rel = path.relative_to(split_root).as_posix()

    for other_name, other_dir in other_splits.items():
        if resolved.is_relative_to(other_dir) or other_dir.is_relative_to(resolved):
            raise ValueError(
                f"split '{split_name}' reaches into split '{other_name}' "
                f"through {split_name}/{rel}"
            )


def _iter_npy_files(
    directory: Path,
    *,
    split_name: str | None = None,
    other_splits: dict[str, Path] | None = None,
):
    """Yield .npy files recursively, following directory symlinks safely."""
    visited_directories = set()
    check_other = split_name is not None and other_splits is not None

    for root, dirnames, filenames in os.walk(
        directory,
        topdown=True,
        followlinks=True,
        onerror=_raise_walk_error,
    ):
        current_directory = Path(root).resolve()

        if current_directory in visited_directories:
            dirnames[:] = []
            continue

        visited_directories.add(current_directory)

        # Keep traversal deterministic and avoid revisiting directories.
        dirnames.sort()

        safe_directories = []

        for dirname in dirnames:
            child = Path(root) / dirname

            if check_other:
                _check_cross_split_path(child, split_name, directory, other_splits)

            if child.resolve() not in visited_directories:
                safe_directories.append(dirname)

        dirnames[:] = safe_directories

        for filename in sorted(filenames):
            if not filename.endswith(".npy"):
                continue

            path = Path(root) / filename

            if path.is_symlink() and not path.exists():
                raise ValueError(f"Dangling .npy symlink found: {path}")

            if check_other:
                _check_cross_split_path(path, split_name, directory, other_splits)

            if path.is_file():
                yield path


def audit_dataset_splits(splits: dict[str, str | Path]) -> dict:
    """Find within-split and cross-split duplicate .npy files."""

    if len(splits) < 2:
        raise ValueError("At least two named splits are required.")

    resolved_splits = {}

    # Validate every directory before scanning any split.
    for split_name, directory in sorted(splits.items()):
        if not split_name or not split_name.strip():
            raise ValueError("Split names must be nonempty.")

        directory = Path(directory)

        if not directory.is_dir():
            if directory.exists():
                raise ValueError(f"Split path is not a directory: {directory}")

            raise ValueError(f"Split directory does not exist: {directory}")

        resolved_splits[split_name] = directory

    # Reject identical or nested split directories.
    split_items = list(resolved_splits.items())

    for index, (name, directory) in enumerate(split_items):
        resolved_directory = directory.resolve()

        for other_name, other_directory in split_items[index + 1 :]:
            resolved_other = other_directory.resolve()

            if (
                resolved_directory == resolved_other
                or resolved_directory.is_relative_to(resolved_other)
                or resolved_other.is_relative_to(resolved_directory)
            ):
                raise ValueError(
                    f"Split directories '{name}' and '{other_name}' "
                    "must not be identical or nested."
                )

    files_by_hash = defaultdict(list)
    scanned_files = {}
    resolved_roots = {name: directory.resolve() for name, directory in resolved_splits.items()}

    for split_name, directory in resolved_splits.items():
        file_count = 0
        other_splits = {
            name: root for name, root in resolved_roots.items() if name != split_name
        }
        for path in _iter_npy_files(
            directory,
            split_name=split_name,
            other_splits=other_splits,
        ):
            digest = _sha256_file(path)

            files_by_hash[digest].append(
                {
                    "split": split_name,
                    "path": path.relative_to(directory).as_posix(),
                }
            )

            file_count += 1

        if file_count == 0:
            raise ValueError(
                f"No .npy files found in split '{split_name}': {directory}"
            )

        scanned_files[split_name] = file_count

    within_split = []
    cross_split = []

    for digest, files in sorted(files_by_hash.items()):
        by_split = defaultdict(list)

        for file_info in files:
            by_split[file_info["split"]].append(file_info["path"])

        for split_name, paths in sorted(by_split.items()):
            if len(paths) > 1:
                within_split.append(
                    {
                        "sha256": digest,
                        "split": split_name,
                        "paths": sorted(paths),
                    }
                )

        if len(by_split) > 1:
            cross_split.append(
                {
                    "sha256": digest,
                    "files": sorted(
                        files,
                        key=lambda item: (item["split"], item["path"]),
                    ),
                }
            )

    return {
        "scanned_files": scanned_files,
        "within_split_duplicates": within_split,
        "cross_split_duplicates": cross_split,
    }
