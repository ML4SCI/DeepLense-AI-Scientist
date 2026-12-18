

"""Audit dataset splits for byte-identical NumPy image files."""

from __future__ import annotations

import hashlib
from collections import defaultdict
from pathlib import Path


def _sha256_file(path: Path) -> str:
    """Calculate SHA-256 using chunked reads."""
    digest = hashlib.sha256()

    with path.open("rb") as file:
        while chunk := file.read(1024 * 1024):
            digest.update(chunk)

    return digest.hexdigest()


def audit_dataset_splits(splits: dict[str, str | Path]) -> dict:
    """Find within-split and cross-split duplicate .npy files."""

    if len(splits) < 2:
        raise ValueError("At least two named splits are required.")

    files_by_hash = defaultdict(list)

    for split_name, directory in sorted(splits.items()):
        if not split_name or not split_name.strip():
            raise ValueError("Split names must be nonempty.")

        directory = Path(directory)

        if not directory.is_dir():
            raise ValueError(
                f"Split directory does not exist: {directory}"
            )

        for path in sorted(directory.rglob("*.npy")):
            if path.is_file():
                digest = _sha256_file(path)

                files_by_hash[digest].append({
                    "split": split_name,
                    "path": path.relative_to(directory).as_posix(),
                })

    within_split = []
    cross_split = []

    for digest, files in sorted(files_by_hash.items()):
        by_split = defaultdict(list)

        for file_info in files:
            by_split[file_info["split"]].append(file_info["path"])

        for split_name, paths in sorted(by_split.items()):
            if len(paths) > 1:
                within_split.append({
                    "sha256": digest,
                    "split": split_name,
                    "paths": sorted(paths),
                })

        if len(by_split) > 1:
            cross_split.append({
                "sha256": digest,
                "files": sorted(
                    files,
                    key=lambda item: (item["split"], item["path"]),
                ),
            })

    return {
        "within_split_duplicates": within_split,
        "cross_split_duplicates": cross_split,
    }