# Test data

`axion_python_float_numpy126.npy` and `axion_np_float64_numpy126.npy` are axion files in the
official `[image, axion_mass]` object-array layout, written with NumPy 1.26.4: one with the mass as
a Python float, one as `np.float64`. NumPy 1.x pickles arrays under `numpy.core.multiarray`, which
NumPy 2 renamed `numpy._core.multiarray`, so `tests/test_npy_loader.py` loads these to check that
files from either version still load. Each holds a 16x16 `np.arange(256)` image and the mass `1e-23`.

To rewrite them (needs NumPy 1.26.x):

```python
import numpy as np

image = np.arange(256, dtype=np.float64).reshape(16, 16)
for name, mass in (("axion_python_float_numpy126.npy", 1e-23), ("axion_np_float64_numpy126.npy", np.float64(1e-23))):
    packed = np.empty(2, dtype=object)
    packed[:] = [image, mass]
    np.save(f"tests/data/{name}", packed, allow_pickle=True)
```
