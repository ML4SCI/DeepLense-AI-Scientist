
"""Safe loading of numeric and legacy Axion NumPy dataset files."""

from __future__ import annotations

import io
import pickle
import pickletools
from pathlib import Path

import numpy as np

try:
    from numpy._core.multiarray import _reconstruct as _numpy_reconstruct
except ImportError:
    from numpy.core.multiarray import _reconstruct as _numpy_reconstruct

_ALLOWED_GLOBALS = {
    ("numpy", "ndarray"): np.ndarray,
    ("numpy", "dtype"): np.dtype,
    ("numpy.core.multiarray", "_reconstruct"): _numpy_reconstruct,
    ("numpy._core.multiarray", "_reconstruct"): _numpy_reconstruct,
}

_ALLOWED_OPCODES = {
    "PROTO", "FRAME", "SHORT_BINUNICODE", "MEMOIZE", "STACK_GLOBAL",
    "BININT1", "BININT", "TUPLE1", "TUPLE2", "TUPLE3", "TUPLE",
    "SHORT_BINBYTES", "BINBYTES", "REDUCE", "MARK", "BINGET", "NEWFALSE",
    "NEWTRUE", "BUILD", "NONE", "EMPTY_LIST", "BINFLOAT",
    "APPENDS", "STOP",
}


class _RestrictedNumpyUnpickler(pickle.Unpickler):
    """Unpickler restricted to the globals needed by NumPy arrays."""

    def find_class(self, module: str, name: str):
        try:
            return _ALLOWED_GLOBALS[(module, name)]
        except KeyError as exc:
            raise pickle.UnpicklingError(
                f"Unsupported pickle global: {module}.{name}"
            ) from exc


def _load_axion_object_array(fp: Path, payload: bytes) -> np.ndarray:
    """Load the legacy [image, axion_mass] object-array representation."""
    try:
        operations = list(pickletools.genops(payload))
        if not operations or operations[-1][0].name != "STOP":
            raise ValueError("Invalid pickle stream")

        if operations[-1][2] + 1 != len(payload):
            raise ValueError("Unexpected trailing data in pickle stream")

        if any(op.name not in _ALLOWED_OPCODES for op, _, _ in operations):
            raise ValueError("Unsupported pickle opcode")

        stream = io.BytesIO(payload)
        result = _RestrictedNumpyUnpickler(stream).load()

        if stream.read(1):
            raise ValueError("Unexpected trailing data in pickle stream")

        if type(result) is not np.ndarray or result.dtype != object:
            raise ValueError("Expected a NumPy object array")

        if result.shape != (2,):
            raise ValueError("Expected [image, axion_mass]")

        image, axion_mass = result.tolist()

        if type(image) is not np.ndarray or image.dtype.hasobject:
            raise ValueError("Axion image must be a numeric NumPy array")

        if image.dtype.kind not in "biuf":
            raise ValueError("Axion image must contain real numeric values")

        if not isinstance(axion_mass, (int, float, np.number)):
            raise ValueError("Axion mass must be numeric")

        return image

    except Exception as exc:
        raise ValueError(
            f"{fp}: invalid or unsafe Axion object-array dataset"
        ) from exc



def load_npy_image(path: str | Path) -> np.ndarray:
    """Load a numeric .npy image or a validated legacy Axion object array."""
    fp = Path(path)

    with fp.open("rb") as stream:
        version = np.lib.format.read_magic(stream)

        if version == (1, 0):
            shape, fortran_order, dtype = (
                np.lib.format.read_array_header_1_0(stream)
            )
        elif version == (2, 0):
            shape, fortran_order, dtype = (
                np.lib.format.read_array_header_2_0(stream)
            )
        else:
            raise ValueError(
                f"{fp}: unsupported NPY format version {version}"
            )

        if dtype.hasobject:
            if shape != (2,) or fortran_order:
                raise ValueError(
                    f"{fp}: invalid Axion object-array header"
                )
            return _load_axion_object_array(fp, stream.read())

        # Numeric arrays are always loaded with pickle disabled.
        stream.seek(0)
        return np.load(stream, allow_pickle=False)
