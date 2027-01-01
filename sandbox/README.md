# Simulation sandbox (V2 code-generation agent)

Isolated real-CPython environment with **lenstronomy** pre-installed, used to run and
validate the code produced by `SimulationCodegenAgent`. Chosen (2026-07-11) because
Pydantic's Monty / code mode cannot import native libraries (numpy/scipy/lenstronomy).

## Build
```bash
docker build -t dlens-lenstronomy:latest sandbox/
```

The Dockerfile pins the `python:3.10-slim` multi-platform manifest by digest,
DeepLenseSim and pyHalo by full commit, and colossus by version. It installs
only git and does not run `apt-get upgrade`; system updates therefore come from
an intentional base-image digest update. It pins the verified scientific stack:
lenstronomy 1.9.2, numpy 1.26.4, scipy 1.13.1, astropy 5.3.4, pyerfa 2.0.1.5,
colossus 1.4.2, pyHalo commit `64582dbd2342c31f6f40c5b4657955ad483e78e7`, and
DeepLenseSim commit `a0c01910820a1c30593c56e728c7fdb3ac3701b4`.

## How the agent uses it
`DockerSandbox` (in `src/dlens/tools/_sandbox.py`) writes the generated script to a fresh
job dir under `~/.cache/dlens/sandbox/` (override with `DLENS_SANDBOX_DIR`), then runs it
isolated:
```bash
docker run --rm --network=none --memory=2g --cpus=1 --pids-limit=256 \
  -v "$JOB_DIR":/work -w /work -e DLENS_OUTPUT=/work/output.npy \
  dlens-lenstronomy:latest timeout 120 python /work/prog.py
```
The generated script saves its final image to `$DLENS_OUTPUT`; the agent reads it back
and validates it (runs cleanly, produces a finite, non-trivial 2-D array).

`smoke_test.py` renders a fixed SIE/Sersic lens and checks that the result is a
non-empty, finite 64×64 array. It also checks that the image sum matches the
recorded value `161.80520726185625` within `rtol=1e-6`, and prints the shape,
dtype, sum, SHA-256 and the match results. The baseline and pinned images produced
SHA-256 `f8cdd17c901e45c38e88e9f3d7de56d9c5bab9ee35a6f66817452315e9d49dc0` during
the initial comparison. CI reports the hash for drift diagnostics but does not
require byte-for-byte equality: the same pinned numerical stack can produce
different raw floating-point bytes across CPU/runtime environments.

The `deeplense-docker` simulation backend runs `/opt/dlens/render_deeplense.py`
inside this image; rebuild the image after pulling #425 Milestone 1 so that
script is present.

## Configuration and provenance

`DockerSandbox` accepts `image`, `memory`, `cpus`, `pids_limit` and `hardening`
constructor arguments. The first four can also be set with `DLENS_SANDBOX_IMAGE`,
`DLENS_SANDBOX_MEMORY`, `DLENS_SANDBOX_CPUS` and `DLENS_SANDBOX_PIDS_LIMIT`.
An explicit constructor value takes precedence over the corresponding environment
variable; otherwise the existing defaults remain `dlens-lenstronomy:latest`,
`2g`, `1` CPU, `256` processes and hardening off. A blank `DLENS_SANDBOX_*`
variable means the default, and `~` is expanded in `DLENS_SANDBOX_DIR`.

Hardening is opt-in. Pass `hardening=True` to `DockerSandbox` or
`get_sandbox("docker", hardening=True)`. When enabled, the run adds `--read-only`,
tmpfs mounts for `/tmp` and `/home/sandbox` (for astropy, colossus and matplotlib
caches; `/home/sandbox` is owned by the image's `sandbox` user, uid/gid 10001),
`--cap-drop=ALL`, `--security-opt=no-new-privileges`, and
`--memory-swap` set to the same value as `--memory` so the container cannot use
swap. The `/work` bind mount stays writable for `output.npy`. With hardening off,
the Docker command and limits are unchanged.

Each Docker-backed `ExecResult` includes an optional `provenance` record. The
sandbox resolves the configured image to its immutable image ID before starting
the container and reads version labels from that same image. The Dockerfile uses
the `org.dlens.*` labels for lenstronomy, numpy, scipy, astropy, pyHalo,
DeepLenseSim and colossus; an
older or externally built image without those labels still records its image ID,
with the individual version fields left empty.

## Notes
- The job dir is bind-mounted, so it must be on a path the Docker daemon can see. On
  macOS, Python's default temp dir (`/var/folders`) is not shared with the Colima VM,
  which is why job dirs live under `$HOME`: Colima and Docker Desktop both share it by
  default. If yours doesn't, point `DLENS_SANDBOX_DIR` at a path that is shared.
- `LocalSandbox` exists only for **offline tests with trusted code** — it runs on the
  host and is **not** an isolation boundary. Never point it at untrusted LLM output.
- lenstronomy's pinned, dependency-heavy stack is exactly why we isolate it in a
  container rather than the host; the version pins in the Dockerfile are a starting
  point and may need tuning.
- The on-disk capture file size cap uses `RLIMIT_FSIZE` and applies on macOS and Linux only.
- Reference approach: https://medium.com/@kacperwlodarczyk/ai-agents-in-a-sandbox-docker-execution-ci-cd-integration-with-pydantic-deep-acc6e5647148

## Seed check (#422)
`seed_check.py` checks that seeded DeepLenseSim renders are reproducible. For each
model (Model_I, Model_II, Model_III) and substructure (no_sub, cdm, vortex), it
renders an image with a fixed seed twice and checks the arrays are identical, and
checks that a different image index or seed gives a different array. Run it in the
built image:
```bash
docker run --rm --network=none -v "$PWD/sandbox":/check:ro \
  dlens-lenstronomy:latest python /check/seed_check.py
```
It prints one JSON line per combination and exits non-zero if any check fails.
The image has no `dlens`, so the script copies the seed rule and the call sequence
from `src/dlens/tools/_sim_backends.py`; `tests/test_sandbox_seed_check.py` checks
that the copies still match.
