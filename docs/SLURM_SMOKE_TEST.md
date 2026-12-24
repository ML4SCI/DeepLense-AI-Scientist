# Single-Node Slurm + Apptainer Smoke Test (WSL 2)

This page records a single-node smoke test of `#425` milestones 1 to 3
(`#594`, `#673`, `#702`) run under Slurm and unprivileged Apptainer in WSL 2.

It is **not** a real-cluster run. Milestone 4's real-cluster verification
remains open under `#425`, and the "still untested on a real cluster" note in
[PARAMETER_EXTRACTION.md](PARAMETER_EXTRACTION.md) remains true.

## Summary

- Converted the pinned `#424` image (`sandbox/Dockerfile`) to an Apptainer
  `.sif` file as a non-root user (`12.3s`, `188M`) with all `org.dlens.*`
  labels preserved.
- Both Docker and unprivileged Apptainer (`--containall`) passed
  `/opt/dlens/smoke_test.py` with the recorded SHA-256.
- Called the unmodified `write_job()` and `check_sbatch()` helpers from
  `src/dlens/tools/_slurm.py`, then submitted the generated 8-task array
  script (`--array=0-7`, `seed=425`, read-only `--bind`) by hand with `sbatch`.
- All 8 tasks finished and wrote finite `(150, 150)` `int64` images that are
  pairwise distinct.
- Stacking the 8 task images matched a single 8-image `render_deeplense.py`
  call with the same seed and config byte-for-byte (`np.array_equal == True`,
  `0 / 180000` differing elements) against both Apptainer and Docker.
- No changes to `src/dlens/tools/_slurm.py`, `src/dlens/tools/_sandbox.py`, or
  `sandbox/` were required.

## Environment

| Field | Value |
|---|---|
| Repository commit | `052ca36` (`main`) |
| Windows | Windows 11 build `10.0.26300.10251` (`Get-ComputerInfo` reports `Windows 10 Home Single Language`, version `2009`, build `26300`) |
| WSL 2 | `3.0.5.0`, kernel `6.18.58.1-microsoft-standard-WSL2`, WSLg `1.0.79` |
| Distro | `Ubuntu 24.04.5 LTS` (Noble Numbat) |
| Host resources | 12 CPUs, 7.6 GiB RAM, 2.0 GiB swap; single Slurm node `<node>` (`CPUs=12`, `RealMemory=6229`, default partition `debug`) |
| `slurm-wlm` | `23.11.4` (`munge`, `slurmctld`, `slurmd` active) |
| Apptainer | `1.6.1` (`ppa:apptainer/ppa`) |
| Apptainer mode | Unprivileged (user namespaces). `unshare -r true` succeeded as non-root user `dlens`; `/usr/bin/apptainer` and `/usr/libexec/apptainer/bin/starter` are `-rwxr-xr-x` `root:root`, and `starter-suid` is not present. |
| Docker Engine (in WSL) | `29.1.3` (`29.1.3-0ubuntu3~24.04.2`) |
| Python (host / container) | `3.12.3` (WSL venv with `pydantic>=2.12.5`, `numpy>=1.26`) / `3.10.22` (container) |
| `#424` base image digest | `python:3.10-slim@sha256:6ff506466f8b1e981719b468cc0023b8ef000b983cdec0eafe119d01f379e31d` |
| Built Docker image ID (`dlens-lenstronomy:latest`) | `sha256:0142659877bb862755e64a218c55b17edbf9ee2e3f3dc8bb2e63bbcf6c490c4f` (build time `2m26.7s`) |
| Converted `.sif` file | `/home/dlens/dlens-lenstronomy.sif` (`188M`, converted from `195M` `docker-archive://` tar in `12.3s`) |
| `.sif` SHA-256 | `d9e9e4526a8f190091c004b0844b94b856e697be7a173de3be7794bd776a374b` |

### Container provenance labels

`docker image inspect` and `apptainer inspect` reported the same pinned stack
labels after conversion:

- `org.dlens.lenstronomy.version`: `1.9.2`
- `org.dlens.numpy.version`: `1.26.4`
- `org.dlens.scipy.version`: `1.13.1`
- `org.dlens.astropy.version`: `5.3.4`
- `org.dlens.colossus.version`: `1.4.2`
- `org.dlens.pyhalo.commit`: `64582dbd2342c31f6f40c5b4657955ad483e78e7`
- `org.dlens.deeplensesim.commit`: `a0c01910820a1c30593c56e728c7fdb3ac3701b4`

## Image Conversion and Baseline Check

Built the image from `sandbox/`, saved it to a tar archive (running `chown
dlens:dlens dlens-lenstronomy.tar` first if Docker ran as root), and converted
it as the non-root user `dlens`:

```bash
docker build -t dlens-lenstronomy:latest sandbox/
docker save -o dlens-lenstronomy.tar dlens-lenstronomy:latest
apptainer build dlens-lenstronomy.sif docker-archive://dlens-lenstronomy.tar
```

Both runtimes passed `/opt/dlens/smoke_test.py` (Apptainer run as non-root
`dlens` with `--containall`):

```json
{"shape": [64, 64], "dtype": "float64", "sha256": "f8cdd17c901e45c38e88e9f3d7de56d9c5bab9ee35a6f66817452315e9d49dc0", "sum": 161.80520726185625, "matches_recorded_sum": true, "matches_recorded_sha256": true}
```

## Input Files and Driver

For readability, `config.json` and `prog.py` are shown separately from the
driver below (in the recorded run they were defined as constants inside the
driver script and written out before calling `write_job()`).

### `/home/dlens/slurm_smoke_config/config.json`

```json
{
  "model_config_name": "Model_I",
  "substructure_type": "no_sub",
  "cosmology": {
    "H0": 70.0,
    "Om0": 0.3,
    "Ob0": 0.05
  },
  "z_halo": 0.5,
  "z_source": 1.0,
  "halo_mass": 1000000000000.0,
  "num_images": 8,
  "seed": 425
}
```

### `prog.py`

Each array task reads `DLENS_SEED` and `DLENS_INDEX` from the environment,
derives its per-image seed with `image_seed(seed, index)` from
`/opt/dlens/render_deeplense.py` (which computes
`np.random.SeedSequence([seed, index]).generate_state(4)`, matching
`SeedSequence([DLENS_SEED, DLENS_INDEX + i])` with `i = 0`), renders one image,
and writes it to `DLENS_OUTPUT`.

```python
"""Render one DeepLenseSim image per Slurm array task using /opt/dlens/render_deeplense.py."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

sys.path.insert(0, "/opt/dlens")
from deeplense.lens import DeepLens
from render_deeplense import _render_one, _seeded_global_state, _write_npy_atomic, image_seed


def main() -> int:
    seed = int(os.environ["DLENS_SEED"])
    index = int(os.environ["DLENS_INDEX"])
    output_path = Path(os.environ["DLENS_OUTPUT"])

    with open("/config/config.json", encoding="utf-8") as fh:
        config = json.load(fh)

    with _seeded_global_state(image_seed(seed, index)):
        image = _render_one(config, DeepLens)

    _write_npy_atomic(output_path, image)
    print(
        json.dumps(
            {
                "task_index": index,
                "seed": seed,
                "output": str(output_path),
                "shape": list(image.shape),
                "dtype": str(image.dtype),
                "sum": float(image.sum()),
            }
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
```

### Driver (`write_job()` and `check_sbatch()`)

Run as `dlens` from a minimal Python 3.12 venv with `pydantic>=2.12.5` and
`numpy>=1.26`, with `prog.py` in the current working directory and `<repo>`
replaced by the checkout path:

```python
"""Generate the Slurm smoke-test job via the untouched dlens.tools._slurm helper."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

# Load the untouched repo module directly without triggering dlens/__init__.py
# (which eagerly imports pydantic_ai/torch for the full agent package).
_SLURM_PATH = "<repo>/src/dlens/tools/_slurm.py"
_spec = importlib.util.spec_from_file_location("dlens_slurm_smoke", _SLURM_PATH)
assert _spec and _spec.loader
_slurm = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = _slurm
_spec.loader.exec_module(_slurm)

SlurmJobConfig = _slurm.SlurmJobConfig
check_sbatch = _slurm.check_sbatch
write_job = _slurm.write_job

JOB_DIR = "/home/dlens/slurm_smoke_job"
CONFIG_DIR = "/home/dlens/slurm_smoke_config"
SIF_PATH = "/home/dlens/dlens-lenstronomy.sif"
SEED = 425
ARRAY_SIZE = 8


def main() -> int:
    prog_code = Path("prog.py").read_text(encoding="utf-8")
    cfg = SlurmJobConfig(
        job_name="dlens_smoke",
        partition="debug",
        time="00:10:00",
        cpus_per_task=1,
        mem="512M",
        array_size=ARRAY_SIZE,
        output_dir="dlens_out",
        container_image=SIF_PATH,
        container_binds=[f"{CONFIG_DIR}:/config:ro"],
        seed=SEED,
    )

    prog_path, script_path = write_job(JOB_DIR, prog_code, cfg)
    print(f"WROTE prog_path={prog_path}")
    print(f"WROTE script_path={script_path}")

    ok, messages = check_sbatch(script_path)
    print(f"check_sbatch ok={ok} messages={messages!r}")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
```

## Slurm Array Job

Generated `job.sbatch` emitted by `write_job()`:

```bash
#!/bin/bash
#SBATCH --job-name=dlens_smoke
#SBATCH --time=00:10:00
#SBATCH --cpus-per-task=1
#SBATCH --mem=512M
#SBATCH --output=dlens_out/%x_%A_%a.out
#SBATCH --error=dlens_out/%x_%A_%a.err
#SBATCH --chdir=/home/dlens/slurm_smoke_job
#SBATCH --partition=debug
#SBATCH --array=0-7


mkdir -p dlens_out
export DLENS_OUTPUT=dlens_out/image_${SLURM_ARRAY_TASK_ID}.npy
export DLENS_SEED=425
export DLENS_INDEX="${SLURM_ARRAY_TASK_ID}"
apptainer exec --bind /home/dlens/slurm_smoke_config:/config:ro /home/dlens/dlens-lenstronomy.sif python prog.py
```

Dry-run check via `check_sbatch()` (which called `sbatch --test-only`):

```text
ok=True
sbatch: Job 2 to start at 2026-12-23T06:59:22 using 1 processors on nodes <node> in partition debug
```

Submitted by hand as `dlens` (`sbatch /home/dlens/slurm_smoke_job/job.sbatch`):

```text
Submitted batch job 3
```

All 8 tasks completed and exited cleanly. Each task's stderr contained only
the existing upstream `SyntaxWarning` at `/opt/pyHalo/pyHalo/defaults.py:156`
(`if 'log_mc' is not None:`).

## Output Verification

Every task wrote `dlens_out/image_<index>.npy` (`176K`, shape `(150, 150)`,
dtype `int64`, all values finite):

| Task (`DLENS_INDEX`) | Shape | Dtype | Finite | Sum | SHA-256 (array bytes) |
|---:|---|---|---|---:|---|
| 0 | `(150, 150)` | `int64` | yes | `249282.0` | `892f25c0b190a11643c9eecf8c41db95566208e04fe96b97b1d2c60e7e734392` |
| 1 | `(150, 150)` | `int64` | yes | `218927.0` | `a459ef8f794033211077c5dcc09352a05050e3ce31f3da0fdf9a465d594bee84` |
| 2 | `(150, 150)` | `int64` | yes | `230701.0` | `b96993f5f829105e60faaf87c4dbee171a1aedded69e439a59aa3b807072961e` |
| 3 | `(150, 150)` | `int64` | yes | `372165.0` | `1a056fbcd278e2d7d1b11eda0449e904070096b148ef1b58a1170eff39fc7c23` |
| 4 | `(150, 150)` | `int64` | yes | `505276.0` | `28b142558a0b6124a7e9aed1132dba1af0750e64dfaa2df10f668495d45c24b3` |
| 5 | `(150, 150)` | `int64` | yes | `256309.0` | `33a496c59e75d33852e185cbf4a92f0a4448657b569d11498bb511791c116086` |
| 6 | `(150, 150)` | `int64` | yes | `218629.0` | `f7e0b67688f9262aea2a9c55738d2673d0524fe7ad926d640f4f4fcb700b3b2e` |
| 7 | `(150, 150)` | `int64` | yes | `505200.0` | `b13744c2d252d207fa506eb8d4c970c2c0eb19c3ea3cd142908640a50b5f7572` |

Pairwise uniqueness: all 28 pairs `(i, j)` with `0 <= i < j < 8` differed
(`identical_pairs: []`).

### Seed-convention comparison

Reference 8-image stacks were rendered from the same `config.json`
(`num_images=8`, `seed=425`) via `/opt/dlens/render_deeplense.py`:

```bash
CONFIG_DIR=/home/dlens/slurm_smoke_config
REF_DIR=/home/dlens/slurm_smoke_ref
SIF_PATH=/home/dlens/dlens-lenstronomy.sif
mkdir -p "$REF_DIR"

# Apptainer (run as non-root user dlens)
apptainer exec \
    --bind "${CONFIG_DIR}:/config:ro" \
    --bind "${REF_DIR}:/ref" \
    --env DLENS_INPUT=/config/config.json \
    --env DLENS_OUTPUT=/ref/apptainer_stack.npy \
    "$SIF_PATH" \
    python /opt/dlens/render_deeplense.py

# Docker (pre-create output file so non-root sandbox uid 10001 can write it)
chmod 0711 "$REF_DIR"
touch "${REF_DIR}/docker_stack.npy"
chmod 0666 "${REF_DIR}/docker_stack.npy"
docker run --rm --network=none \
    -v "${CONFIG_DIR}:/config:ro" \
    -v "${REF_DIR}:/ref" \
    -e DLENS_INPUT=/config/config.json \
    -e DLENS_OUTPUT=/ref/docker_stack.npy \
    dlens-lenstronomy:latest \
    python /opt/dlens/render_deeplense.py
```

Verification script run as `dlens` to check presence, finiteness, pairwise
uniqueness, and `np.array_equal` against both reference stacks (it exits `0`
after printing JSON even if arrays differ, so any measured differences are
reported):

```python
"""Verify Slurm array outputs against single N-image reference stacks."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

OUT_DIR = Path("/home/dlens/slurm_smoke_job/dlens_out")
REF_DIR = Path("/home/dlens/slurm_smoke_ref")
ARRAY_SIZE = 8


def diff_stats(a: np.ndarray, b: np.ndarray) -> dict:
    equal = bool(np.array_equal(a, b))
    if a.shape != b.shape or a.dtype != b.dtype:
        return {
            "array_equal": equal,
            "shape_match": a.shape == b.shape,
            "dtype_match": a.dtype == b.dtype,
            "shape_a": list(a.shape),
            "shape_b": list(b.shape),
            "dtype_a": str(a.dtype),
            "dtype_b": str(b.dtype),
        }
    abs_diff = np.abs(a.astype(np.float64) - b.astype(np.float64))
    max_abs = float(abs_diff.max())
    denom = np.maximum(np.abs(b.astype(np.float64)), 1e-30)
    max_rel = float((abs_diff / denom).max())
    n_diff = int(np.count_nonzero(a != b))
    return {
        "array_equal": equal,
        "num_diff_elements": n_diff,
        "total_elements": int(a.size),
        "max_abs_diff": max_abs,
        "max_rel_diff": max_rel,
    }


def sha256_array(arr: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(arr).view(np.uint8)).hexdigest()


def main() -> int:
    images = []
    per_task = []
    for i in range(ARRAY_SIZE):
        path = OUT_DIR / f"image_{i}.npy"
        if not path.is_file():
            raise SystemExit(f"Missing task output: {path}")
        arr = np.load(path, allow_pickle=False)
        if arr.ndim != 2 or not np.isfinite(arr).all():
            raise SystemExit(
                f"Invalid image at index {i}: shape={arr.shape}, finite={np.isfinite(arr).all()}"
            )
        images.append(arr)
        per_task.append(
            {
                "index": i,
                "path": str(path),
                "shape": list(arr.shape),
                "dtype": str(arr.dtype),
                "finite": bool(np.isfinite(arr).all()),
                "sum": float(arr.sum()),
                "sha256": sha256_array(arr),
            }
        )

    array_stack = np.stack(images, axis=0)
    identical_pairs = [
        (i, j)
        for i in range(ARRAY_SIZE)
        for j in range(i + 1, ARRAY_SIZE)
        if np.array_equal(images[i], images[j])
    ]

    report: dict = {
        "array_size": ARRAY_SIZE,
        "stack_shape": list(array_stack.shape),
        "stack_dtype": str(array_stack.dtype),
        "all_present_and_finite": True,
        "all_pairwise_different": len(identical_pairs) == 0,
        "identical_pairs": identical_pairs,
        "per_task": per_task,
        "comparisons": {},
    }

    apptainer_ref_path = REF_DIR / "apptainer_stack.npy"
    if apptainer_ref_path.is_file():
        appt_ref = np.load(apptainer_ref_path, allow_pickle=False)
        report["comparisons"]["array_vs_apptainer_stack"] = diff_stats(array_stack, appt_ref)

    docker_ref_path = REF_DIR / "docker_stack.npy"
    if docker_ref_path.is_file():
        dock_ref = np.load(docker_ref_path, allow_pickle=False)
        report["comparisons"]["array_vs_docker_stack"] = diff_stats(array_stack, dock_ref)
        if apptainer_ref_path.is_file():
            report["comparisons"]["apptainer_stack_vs_docker_stack"] = diff_stats(
                appt_ref, dock_ref
            )

    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
```

Results comparing the stacked 8 task images (shape `(8, 150, 150)`) against the
two single-call reference stacks:

| Comparison | `np.array_equal` | Differing elements | Max abs diff | Max rel diff |
|---|---|---:|---:|---:|
| Slurm array vs Apptainer 8-image stack | `True` | `0 / 180000` | `0.0` | `0.0` |
| Slurm array vs Docker 8-image stack | `True` | `0 / 180000` | `0.0` | `0.0` |
| Apptainer 8-image stack vs Docker 8-image stack | `True` | `0 / 180000` | `0.0` | `0.0` |

Note that both containers ran on the same WSL 2 host and CPU, and `Model_I`
produces `int64` Poisson counts. Exact equality here confirms the seed
convention and `.sif` conversion on one host; it does not rule out
floating-point differences across different CPUs, compilers, or `Model_II` /
`Model_III` `float64` renders.

## What This Smoke Test Cannot Show

The real-cluster run under `#425` stays open to verify:

- A shared filesystem across multiple nodes (locking, caching, and metadata
  visibility across submission and compute nodes).
- A site's own Apptainer or Singularity configuration (unprivileged vs setuid,
  fixed site bind paths, scratch mounts, or default `--contain` / `--cleanenv`
  behavior).
- Site partitions, accounts, QoS, wall-time limits, GPU/memory requests, and
  `module load` / `env_setup` lines.
- Compute nodes without outbound network access.
- Contention from large arrays writing simultaneously across multiple nodes.
- Reproducibility across heterogeneous node hardware, as well as `Model_II`,
  `Model_III`, `cdm`, and `vortex` runs.
- `singularity` runtime execution (only the default `apptainer` runtime was
  executed here).

## Notes and Caveats

- **No helper code changed.** `src/dlens/tools/_slurm.py` worked unmodified and
  remains dry-run only.
- **Loading `_slurm.py` in a minimal venv.** Importing `dlens.tools._slurm`
  triggers `dlens/__init__.py`, which eagerly imports `pydantic_ai` and other
  agent dependencies. To keep the WSL test venv minimal (`pydantic>=2.12.5` and
  `numpy>=1.26`), the driver script loaded `src/dlens/tools/_slurm.py` directly
  via `importlib.util.spec_from_file_location`.
- **Single-node Slurm bootstrap.** During initial configuration,
  `scontrol update NodeName=<node> State=RESUME` returned
  `Invalid node state specified` because the node had already entered `idle`;
  no manual recovery was needed.
- **Reference Docker output permissions.** The Docker reference-stack run
  needed a pre-created `docker_stack.npy` with mode `0666` (matching
  `DockerSandbox._open_job_dir_to_container`) because the image runs as
  non-root `sandbox` (uid `10001`). Unprivileged Apptainer runs as the invoking
  user (`dlens`), so the Slurm array tasks wrote into `dlens_out/` directly.
- **Coverage boundary.** This run did not exercise `modules`, `env_setup`,
  `extra_directives`, `container_runtime="singularity"`, or unusual/quoted
  paths; those remain covered by `tests/test_slurm.py`.
