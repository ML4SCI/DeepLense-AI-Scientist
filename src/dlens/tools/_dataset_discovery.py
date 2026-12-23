"""Dataset file discovery shared by training loaders and manifest verification."""

from __future__ import annotations

import glob
import os
from collections.abc import Sequence


def iter_class_files(root: str, class_names: Sequence[str]) -> list[tuple[str, list[str]]]:
    """Return each class's sorted loader-visible files with longer-prefix exclusion."""
    results: list[tuple[str, list[str]]] = []
    escaped_root = glob.escape(root)
    for name in class_names:
        name_prefix = os.path.normcase(f"{name}_")
        longer_prefixes = tuple(
            os.path.normcase(f"{other}_")
            for other in class_names
            if os.path.normcase(other).startswith(name_prefix)
        )
        files = [
            fp
            for fp in sorted(
                glob.glob(
                    os.path.join(escaped_root, f"{glob.escape(name)}_*.npy")
                )
            )
            if not os.path.normcase(os.path.basename(fp)).startswith(longer_prefixes)
        ]
        results.append((name, files))
    return results
