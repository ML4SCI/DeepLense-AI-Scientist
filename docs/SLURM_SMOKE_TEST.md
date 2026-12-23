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
| Distro | `Ubuntu 24.04.5 LTS` (Noble Numbat), stored at `D:\WSL\Ubuntu-24.04` |
| Host resources | 12 CPUs, 7.6 GiB RAM, 2.0 GiB swap; single Slurm node `DESKTOP-NI62QK1` (`CPUs=12`, `RealMemory=6229`, default partition `debug`) |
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

Built the image from `sandbox/`, saved it to a tar archive, and converted it as
the non-root user `dlens`:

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

## Slurm Array Job

The smoke test used `SlurmJobConfig` with:

- `job_name="dlens_smoke"`, `partition="debug"`, `time="00:10:00"`,
  `cpus_per_task=1`, `mem="512M"`
- `array_size=8`, `output_dir="dlens_out"`
- `container_image="/home/dlens/dlens-lenstronomy.sif"`
- `container_runtime=None` (testing the default `apptainer` runtime)
- `container_binds=["/home/dlens/slurm_smoke_config:/config:ro"]`
- `seed=425`

The task program (`prog.py`) read `/config/config.json` (verifying that the
rendered read-only bind mount works under `apptainer exec`), read `DLENS_SEED`,
`DLENS_INDEX`, and `DLENS_OUTPUT`, imported `/opt/dlens/render_deeplense.py`,
and rendered one `Model_I` / `no_sub` image (`H0=70.0`, `Om0=0.3`, `Ob0=0.05`,
`z_halo=0.5`, `z_source=1.0`, `halo_mass=1e12`).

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
sbatch: Job 2 to start at 2026-12-23T06:59:22 using 1 processors on nodes DESKTOP-NI62QK1 in partition debug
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

The 8 task images were stacked along axis 0 to shape `(8, 150, 150)` and
compared with single 8-image stacks rendered by `/opt/dlens/render_deeplense.py`
using the same `config.json` (`num_images=8`, `seed=425`):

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
  `scontrol update NodeName=DESKTOP-NI62QK1 State=RESUME` returned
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
