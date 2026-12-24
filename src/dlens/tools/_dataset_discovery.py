"""Dataset file discovery shared by training loaders and manifest verification."""

from __future__ import annotations

import glob
import os
from collections.abc import Sequence


def iter_class_files(root: str, class_names: Sequence[str]) -> list[tuple[str, list[str]]]:
    """Return sorted files for each exact class prefix, excluding longer class prefixes."""
    results: list[tuple[str, list[str]]] = []
    escaped_root = glob.escape(root)
    for name in class_names:
        name_prefix = f"{name}_"
        normalized_prefix = os.path.normcase(name_prefix)
        longer_prefixes = tuple(
            os.path.normcase(f"{other}_")
            for other in class_names
            if os.path.normcase(other).startswith(normalized_prefix)
        )
        files = [
            fp
            for fp in sorted(
                glob.glob(
                    os.path.join(escaped_root, f"{glob.escape(name)}_*.npy")
                )
            )
            if os.path.basename(fp).startswith(name_prefix)
            and not os.path.normcase(os.path.basename(fp)).startswith(longer_prefixes)
        ]
        results.append((name, files))
    return results
