# tools/_sandbox.py
"""Sandbox execution backends for the V2 simulation code-generation agent.

Agreed 2026-07-11: generated lenstronomy code runs in a self-hosted Docker image
(lenstronomy pre-installed) — Pydantic's Monty / code mode can't import native libs.

Convention: the generated script writes its final image as a numpy ``.npy`` file to
the path in the ``DLENS_OUTPUT`` environment variable; the sandbox reads it back into
memory for validation and deletes the job dir, so runs leave nothing on disk.
When ``seed`` or ``index`` is passed to ``run()``, the sandbox also exports
``DLENS_SEED`` and/or ``DLENS_INDEX``; programs generating a stack of images
should seed image ``i`` with ``SeedSequence([DLENS_SEED, DLENS_INDEX + i])``
(using ``DLENS_INDEX`` as the starting index, defaulting to ``0`` when unset).
Slurm array jobs follow this convention by writing one image per task
(``image_${SLURM_ARRAY_TASK_ID}.npy`` with ``DLENS_INDEX=$SLURM_ARRAY_TASK_ID``),
so ``N`` array tasks reproduce the exact ``N``-image stack of a single call;
a task that instead writes a stack of ``K > 1`` images must use
``SeedSequence([DLENS_SEED, DLENS_INDEX * K + i])`` so consecutive tasks do
not share indices.

Two backends:
* ``DockerSandbox`` — the real, isolated backend (see ../../sandbox/Dockerfile).
* ``LocalSandbox`` — runs the script in a subprocess on the host. **Insecure — for
  OFFLINE TESTS with trusted code only**, never for untrusted LLM output.
"""

from __future__ import annotations

import json
import math
import os
import stat
import subprocess
import sys
import tempfile
import uuid
from dataclasses import dataclass
from numbers import Number
from typing import Optional, Protocol, runtime_checkable

_OUTPUT_NAME = "output.npy"
# Upper bound on sandbox output bytes read back onto the host. Legitimate
# outputs are 2-D lensing images: the param validator allows numPix up to
# 1024 (a 1024x1024 float64 array is 8 MiB), and the pinned eval grids top
# out at 200x200. 64 MiB sits well above both while bounding host memory
# for untrusted generated code.
_MAX_OUTPUT_BYTES = 64 * 1024 * 1024
# Per-stream budget for sandbox stdout/stderr read back onto the host. Streams
# over the budget keep their head and tail (half each) around this marker, so
# consumers of both ends keep working: retry feedback uses the first 2000
# chars of stderr, and two scripts read its last line.
_MAX_STREAM_BYTES = 1024 * 1024
_TRUNCATED_OUTPUT_MARKER = "\n... [truncated: middle omitted] ...\n"
# Per-file on-disk bound for each capture file, applied on POSIX only in the
# child via RLIMIT_FSIZE (see _capture_file_size_limit_preexec). It equals the
# existing output-file bound so legitimate output.npy writes up to that bound
# are not newly broken, and it stays separate from the 1 MiB read-back stream
# budget above. In LocalSandbox the child process writes all three files, so
# two capture files plus output.npy are bounded on disk (three times this
# limit) and confined to the job dir. In DockerSandbox the limit is set on the
# host docker CLI: it bounds the two capture files the CLI writes, but not
# output.npy, which the container writes itself (not a child of the CLI;
# _read_output still bounds what is read back).
_MAX_CAPTURE_FILE_BYTES = _MAX_OUTPUT_BYTES
# GNU `timeout` returns 124 on timeout; 137 means SIGKILL (e.g. OOM). The `-k`
# grace is how long a timed-out program gets between SIGTERM and SIGKILL, so a
# program ignoring SIGTERM cannot hang the container past its timeout. The
# host-side allowance (timeout + 30) covers the grace.
_TIMEOUT_RETURN_CODES = (124,)
_TIMEOUT_KILL_GRACE_SECONDS = 5
_DOCKER_CLEANUP_TIMEOUT_SECONDS = 10


def _sandbox_env(name: str) -> Optional[str]:
    """Read a sandbox setting, treating a missing or blank value as unset.

    Same rule as ``dlens.config._env``, without that module's model imports.
    A value that isn't blank is returned as written.
    """
    value = os.getenv(name)
    return value if value and value.strip() else None


def _docker_job_root() -> str:
    """Parent dir for DockerSandbox job dirs. Override with DLENS_SANDBOX_DIR.

    The job dir is bind-mounted into the container, so the Docker daemon must be
    able to see it. On macOS, ``tempfile`` puts it under /var/folders, which Colima
    does not share with its VM: the container then sees an empty /work and every
    run fails with "can't open file '/work/prog.py'". $HOME is shared by default
    by both Colima and Docker Desktop.
    """
    root = os.path.expanduser(
        _sandbox_env("DLENS_SANDBOX_DIR") or os.path.join("~", ".cache", "dlens", "sandbox")
    )
    os.makedirs(root, exist_ok=True)
    return root


def _validate_hardening(hardening: bool) -> None:
    """Only real booleans enable or disable the opt-in hardening flags."""
    if not isinstance(hardening, bool):
        raise ValueError(f"hardening must be a bool, got {hardening!r}")


def _validate_timeout(timeout: float) -> None:
    """Reject timeouts the subprocess and in-container `timeout` mishandle.

    NaN would otherwise fail obscurely inside ``math.ceil``, infinity would
    overflow there, and zero or negative values would silently become a floor
    in the Docker path while misbehaving in subprocess timeouts.
    """
    if (
        isinstance(timeout, bool)
        or not isinstance(timeout, (int, float))
        or not math.isfinite(timeout)
        or timeout <= 0
    ):
        raise ValueError(f"timeout must be a positive finite number of seconds, got {timeout!r}")


def _capture_file_size_limit_preexec():
    """Return a preexec hook capping any file the child writes, or None.

    On POSIX the hook applies RLIMIT_FSIZE in the forked child before exec.
    Exceeding it fails writes and delivers SIGXFSZ under the default signal
    disposition, so the run surfaces as a failed/signal exit through the
    existing returncode mapping; no signal handler is installed in the child.
    Non-POSIX platforms, or a missing `resource` module or limit, get no hook
    (preexec_fn=None). The limit global is read inside the hook so tests can
    monkeypatch _MAX_CAPTURE_FILE_BYTES. The hook body is a single setrlimit
    call, keeping post-fork work minimal.
    """
    if os.name != "posix":
        return None
    try:
        import resource
    except ImportError:
        return None
    if getattr(resource, "RLIMIT_FSIZE", None) is None:
        return None

    def _apply_capture_file_limit() -> None:
        resource.setrlimit(
            resource.RLIMIT_FSIZE,
            (_MAX_CAPTURE_FILE_BYTES, _MAX_CAPTURE_FILE_BYTES),
        )

    return _apply_capture_file_limit


def _remove_docker_container(name: str) -> None:
    """Best-effort ``docker rm -f`` for a timed-out container; failures ignored.

    Cleanup runs on a fresh docker CLI invocation, so it still works after the
    host timeout killed the original CLI. Its own output goes to DEVNULL under
    a short timeout, and any failure is swallowed so cleanup can never mask
    the timeout result that triggered it.
    """
    try:
        subprocess.run(
            ["docker", "rm", "-f", name],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=_DOCKER_CLEANUP_TIMEOUT_SECONDS,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        pass


def _job_dir(prefix: str, root: Optional[str] = None) -> tempfile.TemporaryDirectory:
    """A per-run dir, deleted on exit. Cleanup errors are ignored so that a file the
    script left behind (e.g. one owned by the container's user) never fails a run."""
    return tempfile.TemporaryDirectory(prefix=prefix, dir=root, ignore_cleanup_errors=True)


def _read_output(path: str) -> Optional[bytes]:
    """Read regular output bytes without following symlinks or reading special files."""
    try:
        lstat_info = os.lstat(path)
    except OSError:
        return None
    if not stat.S_ISREG(lstat_info.st_mode):
        return None

    # Combine O_NOFOLLOW (prevent symlink race after lstat) and O_NONBLOCK (never hang on a FIFO).
    flags = (
        os.O_RDONLY
        | getattr(os, "O_NOFOLLOW", 0)
        | getattr(os, "O_NONBLOCK", 0)
        | getattr(os, "O_BINARY", 0)
    )
    try:
        fd = os.open(path, flags)
    except OSError:
        return None

    try:
        fstat_info = os.fstat(fd)
        if not stat.S_ISREG(fstat_info.st_mode):
            return None
        if fstat_info.st_size > _MAX_OUTPUT_BYTES:
            return None
        fh = os.fdopen(fd, "rb")
        fd = -1
    except OSError:
        return None
    finally:
        if fd != -1:
            os.close(fd)

    with fh:
        # Bounded read as well as the size pre-check: a file that grows after
        # the fstat check still loads at most cap+1 bytes into host memory.
        data = fh.read(_MAX_OUTPUT_BYTES + 1)
        return data if len(data) <= _MAX_OUTPUT_BYTES else None


def _normalize_newlines(text: str) -> str:
    """Map CRLF to LF, as universal-newline pipe capture did."""
    return text.replace("\r\n", "\n")


def _read_capped_stream(path: str) -> str:
    """Read a captured stdout/stderr file, keeping head and tail when oversized.

    Returns "" for a missing, non-regular, or unreadable capture. The file is
    seeked rather than read whole, so host memory stays bounded by about 1.5x the cap
    (read here, at call time, so tests can monkeypatch it) no matter how much
    the run wrote. Captures decode as pipe capture did, with CRLF turned into LF.
    """
    try:
        lstat_info = os.lstat(path)
    except OSError:
        return ""
    if not stat.S_ISREG(lstat_info.st_mode):
        return ""

    # Same hardening as _read_output: O_NOFOLLOW closes the lstat/open race and
    # O_NONBLOCK means a FIFO swapped in for the capture can never hang the host.
    flags = (
        os.O_RDONLY
        | getattr(os, "O_NOFOLLOW", 0)
        | getattr(os, "O_NONBLOCK", 0)
        | getattr(os, "O_BINARY", 0)
    )
    try:
        fd = os.open(path, flags)
    except OSError:
        return ""

    try:
        fstat_info = os.fstat(fd)
        if not stat.S_ISREG(fstat_info.st_mode):
            return ""
        size = fstat_info.st_size
        fh = os.fdopen(fd, "rb")
        fd = -1
    except OSError:
        return ""
    finally:
        if fd != -1:
            os.close(fd)

    cap = _MAX_STREAM_BYTES
    with fh:
        try:
            if size <= cap:
                data = fh.read(cap + 1)
                if len(data) <= cap:
                    return _normalize_newlines(data.decode("utf-8", errors="replace"))
                # The file grew past the cap after fstat; size it for the tail.
                fh.seek(0, os.SEEK_END)
                size = fh.tell()
            half = cap // 2
            fh.seek(0)
            head = fh.read(half)
            # Up to 2*half raw bytes still leave half bytes after CRLF -> LF;
            # never start before the head ends, so no byte is shown twice.
            start = max(size - half * 2, half)
            fh.seek(start)
            tail = fh.read(size - start)
        except OSError:
            return ""
    tail = tail.replace(b"\r\n", b"\n")[-half:]
    return (
        _normalize_newlines(head.decode("utf-8", errors="replace"))
        + _TRUNCATED_OUTPUT_MARKER
        + tail.decode("utf-8", errors="replace")
    )


def _output_over_limit(path: str) -> bool:
    """True when a regular output file exceeds the cap (for the error message)."""
    try:
        st = os.lstat(path)
    except OSError:
        return False
    return stat.S_ISREG(st.st_mode) and st.st_size > _MAX_OUTPUT_BYTES


def _open_job_dir_to_container(workdir: str, prog: str, out: str) -> None:
    """Let the image's non-root ``sandbox`` user run ``prog`` and fill in ``out``.

    ``tempfile`` creates the job dir as 0700, owned by the host user, and the
    container runs as uid 10001. On native Linux that user could not even read
    prog.py (#420). The dir stays private: others may pass through it but not list
    it or create files in it. prog.py becomes readable and the output file is made
    here, writable, so the program only writes into it. Nothing else can be written
    to /work, which matches the codegen contract (no writes besides DLENS_OUTPUT),
    and the host user can always delete everything afterwards.
    """
    os.chmod(workdir, 0o711)
    os.chmod(prog, 0o644)
    fd = os.open(out, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o666)
    os.close(fd)
    os.chmod(out, 0o666)  # the umask strips the group and other write bits


@dataclass
class SandboxProvenance:
    """Identity and build metadata for the Docker image used by a run."""

    image_id: str
    lenstronomy_version: Optional[str] = None
    numpy_version: Optional[str] = None
    scipy_version: Optional[str] = None
    astropy_version: Optional[str] = None
    pyhalo_commit: Optional[str] = None
    deeplensesim_commit: Optional[str] = None
    colossus_version: Optional[str] = None


@dataclass
class ExecResult:
    """Result of running a generated script in a sandbox."""

    ok: bool
    # -1 = sentinel: no process return code exists (docker missing, timeout, never ran)
    returncode: int = -1
    stdout: str = ""
    stderr: str = ""
    output: Optional[bytes] = None  # the produced .npy file's bytes, if any
    error: Optional[str] = None
    provenance: Optional[SandboxProvenance] = None


def _seed_env_vars(
    seed: int | None, index: int | None
) -> tuple[str, ...]:
    """Validate optional seed/index and return ``KEY=VALUE`` pairs only when set."""
    entries: list[str] = []
    for name, value in (("DLENS_SEED", seed), ("DLENS_INDEX", index)):
        if value is None:
            continue
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            raise ValueError(f"{name} must be a non-negative integer, got {value!r}")
        entries.append(f"{name}={value}")
    return tuple(entries)


@runtime_checkable
class Sandbox(Protocol):
    name: str

    def run(
        self,
        code: str,
        *,
        timeout: float = 120.0,
        seed: int | None = None,
        index: int | None = None,
    ) -> ExecResult:
        ...


class LocalSandbox:
    """Run code in a host subprocess. INSECURE — offline tests / trusted code only."""

    name = "local"

    def run(
        self,
        code: str,
        *,
        timeout: float = 120.0,
        seed: int | None = None,
        index: int | None = None,
    ) -> ExecResult:
        _validate_timeout(timeout)
        seed_env = _seed_env_vars(seed, index)
        with _job_dir("dlens_local_sandbox_") as workdir:
            prog = os.path.join(workdir, "prog.py")
            out = os.path.join(workdir, _OUTPUT_NAME)
            # UTF-8, not the locale default: Python reads source files as UTF-8
            # (PEP 3120), and the locale default on Windows is a code page such as
            # cp1252, which can't encode e.g. "θ" and mis-encodes e.g. "—".
            with open(prog, "w", encoding="utf-8") as fh:
                fh.write(code)
            # Pass only the environment variables needed to launch Python
            # and preserve basic platform functionality. Never expose host
            # credentials or unrelated environment variables to generated code.
            allowed_env = (
                "PATH",
                "HOME",
                "USERPROFILE",
                "TMPDIR",
                "TEMP",
                "TMP",
                "LANG",
                "LC_ALL",
                "SYSTEMROOT",
            )
            env = {key: os.environ[key] for key in allowed_env if key in os.environ}
            for item in seed_env:
                key, value = item.split("=", 1)
                env[key] = value
            env["DLENS_OUTPUT"] = out
            # _read_capped_stream reads the output as UTF-8; Windows defaults to cp1252.
            env["PYTHONIOENCODING"] = "utf-8"
            stdout_path = os.path.join(workdir, "stdout.txt")
            stderr_path = os.path.join(workdir, "stderr.txt")
            # Redirect to files in the job dir instead of capturing pipes: a run
            # writing unbounded output then grows a disk file rather than host
            # memory, capped on disk on POSIX by RLIMIT_FSIZE (preexec below)
            # and by the timeout kill; on Windows only the timeout bounds the
            # capture files. _read_capped_stream below keeps only the head and
            # tail when reading it back.
            with open(stdout_path, "wb") as stdout_fh, open(stderr_path, "wb") as stderr_fh:
                try:
                    proc = subprocess.run(
                        [sys.executable, prog],
                        stdout=stdout_fh, stderr=stderr_fh, timeout=timeout, env=env, cwd=workdir,
                        preexec_fn=_capture_file_size_limit_preexec(),
                    )
                except subprocess.TimeoutExpired:
                    return ExecResult(ok=False, error=f"timed out after {timeout}s")
            stdout = _read_capped_stream(stdout_path)
            stderr = _read_capped_stream(stderr_path)
            output = _read_output(out)
            over_limit = _output_over_limit(out)
        # `ok` means the process exited successfully; whether it produced output is
        # reported separately via `output` (validation checks both).
        ok = proc.returncode == 0
        if ok and output is None and over_limit:
            error = f"sandbox output exceeds {_MAX_OUTPUT_BYTES}-byte limit"
        elif ok:
            error = None
        else:
            error = f"process exited with code {proc.returncode}"
        return ExecResult(
            ok=ok, returncode=proc.returncode, stdout=stdout, stderr=stderr,
            output=output,
            error=error,
        )


class DockerSandbox:
    """Run code in an isolated lenstronomy container (see sandbox/Dockerfile)."""

    name = "docker"

    def __init__(
        self,
        image: Optional[str] = None,
        *,
        memory: Optional[str] = None,
        cpus: Optional[float] = None,
        pids_limit: Optional[int] = None,
        hardening: bool = False,
    ) -> None:
        """Configure the container, preferring explicit values over environment variables.

        Hardening is off by default. When enabled, the container gets a read-only
        root filesystem with tmpfs cache mounts, no Linux capabilities,
        no-new-privileges, and swap disabled.
        """
        _validate_hardening(hardening)
        self.image = (
            image if image is not None else _sandbox_env("DLENS_SANDBOX_IMAGE") or "dlens-lenstronomy:latest"
        )
        self.memory = memory if memory is not None else _sandbox_env("DLENS_SANDBOX_MEMORY") or "2g"
        if cpus is not None:
            if isinstance(cpus, bool):
                raise ValueError(f"cpus must be a number, got {cpus!r}")
            self.cpus = float(cpus)
        else:
            cpu_value = _sandbox_env("DLENS_SANDBOX_CPUS") or "1"
            try:
                self.cpus = float(cpu_value)
            except ValueError as exc:
                raise ValueError(
                    f"DLENS_SANDBOX_CPUS must be a number greater than zero, got {cpu_value!r}"
                ) from exc
        if pids_limit is not None:
            if isinstance(pids_limit, Number):
                # int() turns True into 1 and 2.9 into 2, and can't convert inf or nan.
                try:
                    whole = not isinstance(pids_limit, bool) and int(pids_limit) == pids_limit
                except (OverflowError, ValueError):
                    whole = False
                if not whole:
                    raise ValueError(f"pids_limit must be a whole number, got {pids_limit!r}")
            self.pids_limit = int(pids_limit)
        else:
            pid_value = _sandbox_env("DLENS_SANDBOX_PIDS_LIMIT") or "256"
            try:
                self.pids_limit = int(pid_value)
            except ValueError as exc:
                raise ValueError(
                    f"DLENS_SANDBOX_PIDS_LIMIT must be a positive integer, got {pid_value!r}"
                ) from exc
        self.hardening = hardening
        if not math.isfinite(self.cpus) or self.cpus <= 0:
            raise ValueError("cpus must be greater than zero")
        if self.pids_limit <= 0:
            raise ValueError("pids_limit must be greater than zero")
        if not self.image.strip():
            raise ValueError("image must not be empty")
        if not self.memory.strip():
            raise ValueError("memory must not be empty")

    def _inspect_image(
        self, *, pull_retry: bool = True
    ) -> tuple[Optional[SandboxProvenance], Optional[str]]:
        """Resolve the requested tag once and run by immutable image ID."""
        try:
            proc = subprocess.run(
                ["docker", "image", "inspect", self.image],
                capture_output=True,
                encoding="utf-8",
                errors="replace",
                timeout=30,
            )
        except FileNotFoundError:
            return None, "docker not found on PATH"
        except subprocess.TimeoutExpired:
            return None, "timed out inspecting Docker image"
        if proc.returncode:
            detail = proc.stderr.strip()
            # `docker run` pulls a missing remote image implicitly. Preserve that
            # behavior while resolving a stable ID for provenance and execution.
            if "No such image" in detail:
                if not pull_retry:
                    return None, detail or f"docker image inspect exited with code {proc.returncode}"
                try:
                    pull = subprocess.run(
                        ["docker", "pull", self.image],
                        capture_output=True,
                        encoding="utf-8",
                        errors="replace",
                        timeout=300,
                    )
                except FileNotFoundError:
                    return None, "docker not found on PATH"
                except subprocess.TimeoutExpired:
                    return None, "timed out pulling Docker image"
                if pull.returncode:
                    pull_detail = pull.stderr.strip()
                    return None, pull_detail or f"docker pull exited with code {pull.returncode}"
                return self._inspect_image(pull_retry=False)
            return None, detail or f"docker image inspect exited with code {proc.returncode}"
        try:
            image_info = json.loads(proc.stdout)[0]
            image_id = image_info["Id"]
            config = image_info.get("Config") or {}
            labels = config.get("Labels") or {}
        except (IndexError, KeyError, TypeError, ValueError, json.JSONDecodeError):
            return None, "docker image inspect returned invalid metadata"
        return SandboxProvenance(
            image_id=image_id,
            lenstronomy_version=labels.get("org.dlens.lenstronomy.version"),
            numpy_version=labels.get("org.dlens.numpy.version"),
            scipy_version=labels.get("org.dlens.scipy.version"),
            astropy_version=labels.get("org.dlens.astropy.version"),
            pyhalo_commit=labels.get("org.dlens.pyhalo.commit"),
            deeplensesim_commit=labels.get("org.dlens.deeplensesim.commit"),
            colossus_version=labels.get("org.dlens.colossus.version"),
        ), None

    def run(
        self,
        code: str,
        *,
        timeout: float = 120.0,
        seed: int | None = None,
        index: int | None = None,
    ) -> ExecResult:
        extra_env = _seed_env_vars(seed, index)
        return self._run_container(
            input_name="prog.py",
            input_text=code,
            container_cmd=("python", "/work/prog.py"),
            extra_env=extra_env,
            timeout=timeout,
        )

    def run_script(
        self,
        script_path: str,
        *,
        input_json: str,
        timeout: float = 120.0,
    ) -> ExecResult:
        """Run a fixed script inside the container with ``DLENS_INPUT`` JSON."""
        return self._run_container(
            input_name="config.json",
            input_text=input_json,
            container_cmd=("python", script_path),
            extra_env=("DLENS_INPUT=/work/config.json",),
            timeout=timeout,
        )

    def _run_container(
        self,
        *,
        input_name: str,
        input_text: str,
        container_cmd: tuple[str, ...],
        extra_env: tuple[str, ...] = (),
        timeout: float = 120.0,
    ) -> ExecResult:
        _validate_timeout(timeout)
        provenance, inspect_error = self._inspect_image()
        if provenance is None:
            return ExecResult(ok=False, error=inspect_error)
        container_timeout = max(1, math.ceil(timeout))
        with _job_dir("dlens_docker_sandbox_", _docker_job_root()) as workdir:
            # UTF-8 for the container's Python; see LocalSandbox.run.
            input_path = os.path.join(workdir, input_name)
            with open(input_path, "w", encoding="utf-8") as fh:
                fh.write(input_text)
            host_out = os.path.join(workdir, _OUTPUT_NAME)
            # A unique name lets the host timeout path address this container
            # after its CLI is killed. A name is used rather than a cidfile in
            # the bind-mounted job dir, which container code could overwrite
            # to aim a later `docker rm -f` at another container.
            container_name = f"dlens-sandbox-{uuid.uuid4().hex}"
            _open_job_dir_to_container(workdir, input_path, host_out)
            env_flags: list[str] = []
            for item in extra_env:
                env_flags.extend(("-e", item))
            cmd = [
                "docker", "run", "--rm", "--name", container_name,
                "--network=none", f"--memory={self.memory}", f"--cpus={self.cpus:g}",
                f"--pids-limit={self.pids_limit}",
            ]
            if self.hardening:
                cmd += [
                    "--read-only",
                    "--tmpfs", "/tmp:rw,nosuid,nodev,size=64m",
                    # Match `useradd -m -u 10001 sandbox` in sandbox/Dockerfile so
                    # colossus can write its cache under ~/.colossus.
                    "--tmpfs", "/home/sandbox:rw,nosuid,nodev,size=64m,uid=10001,gid=10001",
                    "--cap-drop=ALL",
                    "--security-opt=no-new-privileges",
                    f"--memory-swap={self.memory}",
                ]
            cmd += [
                "-v", f"{workdir}:/work", "-w", "/work",
                *env_flags,
                "-e", "DLENS_OUTPUT=/work/" + _OUTPUT_NAME,
                provenance.image_id, "timeout", "-k", str(_TIMEOUT_KILL_GRACE_SECONDS),
                str(container_timeout), *container_cmd,
            ]
            stdout_path = os.path.join(workdir, "stdout.txt")
            stderr_path = os.path.join(workdir, "stderr.txt")
            # As in LocalSandbox: the host docker client's stdout/stderr go to
            # capture files in the bind-mounted job dir, not host pipes, so an
            # oversized stream grows disk instead of host memory, and only head
            # plus tail are read back. On POSIX, the same RLIMIT_FSIZE hook
            # bounds the Docker CLI's writes to those host files (if the CLI
            # dies by SIGXFSZ the signal cleanup below removes the daemon
            # container); on Windows only the timeout bounds the capture files.
            with open(stdout_path, "wb") as stdout_fh, open(stderr_path, "wb") as stderr_fh:
                try:
                    proc = subprocess.run(
                        cmd, stdout=stdout_fh, stderr=stderr_fh, timeout=timeout + 30,
                        preexec_fn=_capture_file_size_limit_preexec(),
                    )
                except FileNotFoundError:
                    return ExecResult(ok=False, error="docker not found on PATH", provenance=provenance)
                except subprocess.TimeoutExpired:
                    # The host timeout killed the docker CLI, not the daemon
                    # container, which would otherwise run on as an orphan.
                    _remove_docker_container(container_name)
                    return ExecResult(ok=False, error=f"timed out after {timeout}s", provenance=provenance)
            stdout = _read_capped_stream(stdout_path)
            stderr = _read_capped_stream(stderr_path)
            # The output file exists from the start, so an empty one means no output.
            output = _read_output(host_out) or None
            over_limit = _output_over_limit(host_out)
        # Timed-out or killed containers should already be gone via `--rm`;
        # remove by name anyway in case one lingered. A negative returncode
        # means the host Docker CLI itself died by signal (for example
        # SIGXFSZ from the capture-file limit), in which case the daemon-side
        # container may still be running. This cannot change the returncode
        # mapping below: cleanup failures are ignored inside.
        if proc.returncode in _TIMEOUT_RETURN_CODES or proc.returncode == 137 or proc.returncode < 0:
            _remove_docker_container(container_name)
        # `ok` means the container process exited successfully; output existence is
        # reported separately via `output` (validation checks both).
        ok = proc.returncode == 0
        if ok and output is None and over_limit:
            error = f"sandbox output exceeds {_MAX_OUTPUT_BYTES}-byte limit"
        elif ok:
            error = None
        elif proc.returncode in _TIMEOUT_RETURN_CODES:
            error = f"timed out after {container_timeout}s"
        elif proc.returncode == 137:
            error = (
                "killed (exit code 137, possibly out of memory; "
                f"the container is limited to {self.memory})"
            )
        else:
            error = f"docker run exited with code {proc.returncode}"
        return ExecResult(
            ok=ok, returncode=proc.returncode, stdout=stdout, stderr=stderr,
            output=output,
            error=error,
            provenance=provenance,
        )


def get_sandbox(
    name: str = "docker",
    *,
    image: Optional[str] = None,
    memory: Optional[str] = None,
    cpus: Optional[float] = None,
    pids_limit: Optional[int] = None,
    hardening: bool = False,
) -> Sandbox:
    """Return a sandbox backend. Default 'docker' (the real one); 'local' for tests."""
    _validate_hardening(hardening)
    name = (name or "docker").lower()
    if name == "local":
        return LocalSandbox()
    if name == "docker":
        return DockerSandbox(
            image=image,
            memory=memory,
            cpus=cpus,
            pids_limit=pids_limit,
            hardening=hardening,
        )
    raise ValueError(f"Unknown sandbox: {name!r} (expected docker | local)")
