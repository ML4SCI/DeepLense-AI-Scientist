# tools/_hashing.py
"""File hashing shared by the pipeline (stdlib only).

``sha256_file`` streams a file in 1 MiB chunks and returns its SHA-256 as lowercase
hex. ``verify_sha256`` compares a file with a recorded digest and raises
``ChecksumMismatchError`` when they differ; with no recorded digest it does nothing,
so results written before a digest was recorded load as before.
"""

from __future__ import annotations

import hashlib
import os
from typing import Optional, Union

PathLike = Union[str, "os.PathLike[str]"]

_CHUNK = 1 << 20


class ChecksumMismatchError(ValueError):
    """A file's SHA-256 differs from the digest recorded for it."""

    def __init__(self, path: PathLike, expected: str, actual: str) -> None:
        self.path = os.fspath(path)
        self.expected = expected
        self.actual = actual
        super().__init__(
            f"SHA-256 mismatch for {self.path}: expected {expected}, got {actual}"
        )


def sha256_file(path: PathLike) -> str:
    """SHA-256 of a file as lowercase hex, read in 1 MiB chunks."""
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(_CHUNK), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_sha256(path: PathLike, expected: Optional[str]) -> None:
    """Raise ``ChecksumMismatchError`` if ``path`` does not hash to ``expected``.

    ``expected=None`` means no digest was recorded, so there is nothing to check.
    """
    if expected is None:
        return
    actual = sha256_file(path)
    if actual != expected.lower():
        raise ChecksumMismatchError(path, expected, actual)
