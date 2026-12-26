"""Load ``.npy`` files without letting a crafted file run code."""

from __future__ import annotations

import pickle
from typing import Any

import numpy as np

# The only globals an object-array pickle may reference: NumPy's own array and scalar
# reconstructors. NumPy 2 renamed ``numpy.core`` to ``numpy._core``, and a file written by
# either version has to load under both, so both spellings are listed.
_ALLOWED = frozenset(
    (module, name)
    for module in ("numpy.core.multiarray", "numpy._core.multiarray")
    for name in ("_reconstruct", "scalar")
) | {("numpy", "ndarray"), ("numpy", "dtype")}


class _NumpyOnlyUnpickler(pickle.Unpickler):
    def find_class(self, module: str, name: str) -> Any:
        if (module, name) not in _ALLOWED:
            raise pickle.UnpicklingError(f"refusing to load {module}.{name} from a .npy file")
        return super().find_class(module, name)


def load_npy(path: str) -> np.ndarray:
    """Read a ``.npy`` file; an object array may hold NumPy arrays and scalars only.

    The official axion files store ``[image, axion_mass]`` as an object array, which NumPy
    can only read by unpickling. Unpickling can call any function the file names, so the
    object case is read with an allowlist instead of ``allow_pickle=True``. Every other
    file is read with ``allow_pickle=False``.
    """
    readers = {
        (1, 0): np.lib.format.read_array_header_1_0,
        (2, 0): np.lib.format.read_array_header_2_0,
    }
    with open(path, "rb") as f:
        try:
            reader = readers.get(np.lib.format.read_magic(f))
            dtype = reader(f)[2] if reader else None
            if dtype is None or not dtype.hasobject:
                f.seek(0)  # a rare header version is left to NumPy, which still refuses pickles
                return np.load(f, allow_pickle=False)
        except (ValueError, EOFError) as exc:
            raise ValueError(f"{path}: {exc}") from exc
        try:
            array = _NumpyOnlyUnpickler(f).load()
        except (pickle.UnpicklingError, EOFError) as exc:
            raise ValueError(f"{path}: {exc}") from exc
    if not isinstance(array, np.ndarray):
        raise TypeError(f"{path}: not a NumPy array")
    return array
