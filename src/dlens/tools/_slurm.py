# tools/_slurm.py
"""Slurm job-script generation for validated simulation programs.

Scope item from Michael (he currently hand-holds cluster submission): given a
validated parameter set + generated program, emit a ready-to-submit sbatch
script. Cluster specifics (partition, modules, env activation) live in
``SlurmJobConfig`` — nothing site-specific is hardcoded.

DELIBERATELY NEVER SUBMITS. There is no submit function in this module: the
workflow is generate-and-show (``write_job``), plus a dry-run check
(``check_sbatch`` — ``sbatch --test-only`` where sbatch exists, otherwise a
structural check). Actual submission is a human's decision on the cluster.
"""

from __future__ import annotations

import os
import re
import shlex
import shutil
import subprocess
from typing import Literal, Optional

from pydantic import BaseModel, Field, field_validator, model_validator

_PROGRAM_NAME = "prog.py"
_SCRIPT_NAME = "job.sbatch"
_CONTAINER_RUNTIMES = ("apptainer", "singularity")

# Slurm time limits: minutes, MM:SS, HH:MM:SS, D-HH, D-HH:MM or D-HH:MM:SS.
# Sub-hour components are exactly two digits; the leading component is one or
# more digits and the hours after a day prefix are one or two, as in "1:10:30".
_TIME_RE = re.compile(r"(?:\d+(?::\d{2}(?::\d{2})?)?|\d+-\d{1,2}(?::\d{2}(?::\d{2})?)?)")
# Slurm memory: an integer count with an optional K/M/G/T suffix (any case).
# Fractional values such as "1.5G" are not accepted.
_MEM_RE = re.compile(r"\d+[KMGTkmgt]?")
# Slurm module names: letters, digits, dot, underscore, hyphen, slash, plus.
_MODULE_RE = re.compile(r"[A-Za-z0-9._\-/+]+")


def _validate_single_line(field_name: str, value: str) -> str:
    """Reject characters that would put a value on more than one script line.

    A newline, carriage return or NUL in a field rendered onto one line would
    let the value add its own #SBATCH directives or shell commands to the
    generated script.
    """
    if any(char in value for char in ("\n", "\r", "\x00")):
        raise ValueError(
            f"{field_name} must be a single line without newline, "
            "carriage return, or NUL characters"
        )
    return value


def _validate_no_whitespace_quotes_or_control(
    field_name: str, value: str
) -> str:
    """Reject characters that make a value unsafe on a raw #SBATCH line.

    Values rendered unquoted into directives such as --job-name=...,
    --partition=... or --output=... cannot contain whitespace, quotes or
    control characters. Characters that are only unsafe in shell lines, such
    as ";" or "$", are handled separately (for example by shlex.quote).
    """
    _validate_single_line(field_name, value)
    if not value:
        raise ValueError(f"{field_name} must not be empty")
    if any(
        char.isspace() or char in "'\"" or ord(char) < 32 or ord(char) == 127
        for char in value
    ):
        raise ValueError(
            f"{field_name} must not contain whitespace, quotes, or control "
            f"characters, got {value!r}"
        )
    return value


def _validate_time(value: str) -> str:
    _validate_single_line("time", value)
    if not _TIME_RE.fullmatch(value):
        raise ValueError(
            "time must be a Slurm time limit in minutes, MM:SS, HH:MM:SS, "
            f"D-HH, D-HH:MM or D-HH:MM:SS format, got {value!r}"
        )
    return value


def _validate_mem(value: str) -> str:
    _validate_single_line("mem", value)
    if not _MEM_RE.fullmatch(value):
        raise ValueError(
            f"mem must be a number with an optional K/M/G/T suffix, got {value!r}"
        )
    return value


def _validate_output_dir(value: str) -> str:
    value = _validate_no_whitespace_quotes_or_control("output_dir", value)
    if value.startswith("-"):
        raise ValueError(
            "output_dir must not start with '-' "
            f"(would be parsed as a mkdir option), got {value!r}"
        )
    return value


def _validate_partition(value: Optional[str]) -> Optional[str]:
    return (
        None
        if value is None
        else _validate_no_whitespace_quotes_or_control("partition", value)
    )


def _validate_job_name(value: str) -> str:
    return _validate_no_whitespace_quotes_or_control("job_name", value)


def _validate_module(value: str) -> str:
    _validate_single_line("modules", value)
    if not _MODULE_RE.fullmatch(value):
        raise ValueError(
            "modules entries must be valid module names containing only "
            f"letters, digits, '.', '_', '-', '/', or '+', got {value!r}"
        )
    return value


def _validate_positive_int(field_name: str, value: object) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{field_name} must be an integer >= 1, got {value!r}")


def _validate_non_negative_int(field_name: str, value: object) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{field_name} must be an integer >= 0, got {value!r}")


def _validate_container_arg(field_name: str, value: str) -> str:
    """Validate a container image path or bind spec rendered on a shell line."""
    _validate_single_line(field_name, value)
    if not value.strip():
        raise ValueError(f"{field_name} must not be empty or whitespace-only")
    if any(ord(char) < 32 or ord(char) == 127 for char in value):
        raise ValueError(f"{field_name} must not contain control characters, got {value!r}")
    if value.startswith("-"):
        raise ValueError(
            f"{field_name} must not start with '-' (would be parsed as a container option), "
            f"got {value!r}"
        )
    return value


def _validate_container_image(value: str | None) -> str | None:
    return None if value is None else _validate_container_arg("container_image", value)


def _validate_container_bind(value: str) -> str:
    return _validate_container_arg("container_binds", value)


def _validate_container_runtime(value: str | None) -> str | None:
    if value is None:
        return None
    if value not in _CONTAINER_RUNTIMES:
        raise ValueError(
            f"container_runtime must be one of {_CONTAINER_RUNTIMES}, got {value!r}"
        )
    return value


def _validate_workdir(value: str) -> str:
    return _validate_no_whitespace_quotes_or_control(
        "workdir (used for #SBATCH --chdir)", value
    )


def _validate_program(value: str) -> str:
    _validate_single_line("program", value)
    if not value.strip():
        raise ValueError("program must not be empty or whitespace-only")
    if value.startswith("-"):
        raise ValueError(
            "program must not start with '-' (would be parsed as a Python option), "
            f"got {value!r}"
        )
    return value


class SlurmJobConfig(BaseModel):
    """Cluster-specific knobs. Defaults are deliberately generic — configure
    per site rather than editing the template."""

    job_name: str = Field(default="dlens_sim", description="Slurm job name.")
    partition: Optional[str] = Field(
        default=None, description="Partition/queue; omitted from the script when None."
    )
    time: str = Field(
        default="01:00:00",
        description="Wall time in a Slurm format: minutes, MM:SS, HH:MM:SS, "
        "D-HH, D-HH:MM or D-HH:MM:SS.",
    )
    cpus_per_task: int = Field(default=1, ge=1, description="CPUs per task.")
    mem: str = Field(
        default="4G",
        description="Memory per node: a number with an optional K/M/G/T "
        "suffix, Slurm syntax (e.g. 4G).",
    )
    array_size: Optional[int] = Field(
        default=None, ge=1,
        description="N > 1 emits --array=0-(N-1) for multi-image runs; each task "
        "writes its own DLENS_OUTPUT file.",
    )
    modules: list[str] = Field(
        default_factory=list,
        description="`module load` lines (e.g. ['python/3.10']). A module that fails "
        "to load stops the job.",
    )
    env_setup: str = Field(
        default="",
        description="Environment activation line(s), e.g. 'source ~/venvs/lens/bin/activate'. "
        "A failure in the last command stops the job. Only the last command is checked; "
        "add `|| exit 1` to an earlier command that must not fail.",
    )
    output_dir: str = Field(
        default="dlens_out",
        description="Directory for images and Slurm logs. Must not contain "
        "whitespace, quotes or control characters.",
    )
    extra_directives: list[str] = Field(
        default_factory=list,
        description="Raw additional #SBATCH directives (e.g. '--gres=gpu:1').",
    )
    container_image: str | None = Field(
        default=None,
        description="Optional Apptainer/Singularity image path (e.g. 'dlens.sif').",
    )
    container_runtime: Literal["apptainer", "singularity"] | None = Field(
        default=None,
        description="Container runtime for container_image; defaults to 'apptainer' when unset.",
    )
    container_binds: list[str] = Field(
        default_factory=list,
        description="Optional --bind mounts for container_image (e.g. ['/data:/data:ro']).",
    )
    seed: int | None = Field(
        default=None,
        ge=0,
        description="Optional base seed; exports DLENS_SEED and DLENS_INDEX "
        "(SLURM_ARRAY_TASK_ID for arrays, 0 for single jobs). Under the "
        "SeedSequence([DLENS_SEED, DLENS_INDEX + i]) convention, array tasks "
        "write one image each so N tasks match a single N-image stack; "
        "tasks writing K > 1 images must use DLENS_INDEX * K + i instead.",
    )

    # Every field above is rendered onto a single script line, so a newline
    # or carriage return in it would inject whole new directives or shell
    # commands. Reject those characters (and NUL) at construction, naming
    # the field. env_setup is deliberately exempt: it is trusted raw shell
    # inserted as-is and may span lines.
    @field_validator("job_name")
    @classmethod
    def _validate_job_name_field(cls, value: str) -> str:
        return _validate_job_name(value)

    @field_validator("partition")
    @classmethod
    def _validate_partition_field(cls, value: Optional[str]) -> Optional[str]:
        return _validate_partition(value)

    @field_validator("time")
    @classmethod
    def _validate_time_field(cls, value: str) -> str:
        return _validate_time(value)

    @field_validator("mem")
    @classmethod
    def _validate_mem_field(cls, value: str) -> str:
        return _validate_mem(value)

    @field_validator("output_dir")
    @classmethod
    def _validate_output_dir_field(cls, value: str) -> str:
        return _validate_output_dir(value)

    @field_validator("modules")
    @classmethod
    def _validate_modules(cls, value: list[str]) -> list[str]:
        for module in value:
            _validate_module(module)
        return value

    @field_validator("extra_directives")
    @classmethod
    def _validate_extra_directives(cls, value: list[str]) -> list[str]:
        for directive in value:
            _validate_single_line("extra_directives", directive)
        return value

    @field_validator("container_image")
    @classmethod
    def _validate_container_image_field(cls, value: str | None) -> str | None:
        return _validate_container_image(value)

    @field_validator("container_runtime")
    @classmethod
    def _validate_container_runtime_field(cls, value: str | None) -> str | None:
        return _validate_container_runtime(value)

    @field_validator("container_binds")
    @classmethod
    def _validate_container_binds_field(cls, value: list[str]) -> list[str]:
        for bind in value:
            _validate_container_bind(bind)
        return value

    @field_validator("seed", mode="before")
    @classmethod
    def _validate_seed_field(cls, value: object) -> object:
        if value is not None:
            _validate_non_negative_int("seed", value)
        return value

    @model_validator(mode="after")
    def _validate_container_consistency(self) -> SlurmJobConfig:
        if self.container_image is None:
            if self.container_runtime is not None:
                raise ValueError("container_runtime requires container_image")
            if self.container_binds:
                raise ValueError("container_binds requires container_image")
        return self


def _validate_config(config: SlurmJobConfig) -> None:
    """Re-run the field checks before rendering.

    Attribute assignment on a model bypasses field validators by default, so
    a config mutated after construction must be checked again at the point
    its values reach script lines.
    """
    _validate_job_name(config.job_name)
    _validate_partition(config.partition)
    _validate_time(config.time)
    _validate_mem(config.mem)
    _validate_output_dir(config.output_dir)
    for module in config.modules:
        _validate_module(module)
    for directive in config.extra_directives:
        _validate_single_line("extra_directives", directive)
    _validate_positive_int("cpus_per_task", config.cpus_per_task)
    if config.array_size is not None:
        _validate_positive_int("array_size", config.array_size)
    _validate_container_image(config.container_image)
    _validate_container_runtime(config.container_runtime)
    for bind in config.container_binds:
        _validate_container_bind(bind)
    if config.container_image is None:
        if config.container_runtime is not None:
            raise ValueError("container_runtime requires container_image")
        if config.container_binds:
            raise ValueError("container_binds requires container_image")
    if config.seed is not None:
        _validate_non_negative_int("seed", config.seed)


def render_sbatch(
    config: SlurmJobConfig,
    *,
    program: str = _PROGRAM_NAME,
    chdir: Optional[str] = None,
) -> str:
    """Render the sbatch script text for a generated program file."""
    _validate_config(config)
    _validate_program(program)
    if chdir is not None:
        _validate_workdir(chdir)
    is_array = config.array_size is not None and config.array_size > 1
    log_stem = f"{config.output_dir}/%x_%A_%a" if is_array else f"{config.output_dir}/%x_%j"

    lines = [
        "#!/bin/bash",
        f"#SBATCH --job-name={config.job_name}",
        f"#SBATCH --time={config.time}",
        f"#SBATCH --cpus-per-task={config.cpus_per_task}",
        f"#SBATCH --mem={config.mem}",
        f"#SBATCH --output={log_stem}.out",
        f"#SBATCH --error={log_stem}.err",
    ]
    if chdir:
        lines.append(f"#SBATCH --chdir={chdir}")
    if config.partition:
        lines.append(f"#SBATCH --partition={config.partition}")
    if is_array:
        lines.append(f"#SBATCH --array=0-{config.array_size - 1}")
    for directive in config.extra_directives:
        lines.append(f"#SBATCH {directive}")

    lines.append("")
    # Without these checks the program would run in the wrong environment.
    for m in config.modules:
        lines.append(f"module load {m}")
        lines.append(f"if [ $? -ne 0 ]; then echo 'module load {m} failed' >&2; exit 1; fi")
    if config.env_setup:
        # The blank line keeps a trailing backslash in env_setup from swallowing the check.
        lines.extend([config.env_setup, ""])
        lines.append("if [ $? -ne 0 ]; then echo 'env_setup failed' >&2; exit 1; fi")
    lines.append("")
    # output_dir reaches shell lines, so quote it for the shell. A plain safe
    # path is left unchanged by shlex.quote; unsafe characters (which the
    # SBATCH-carried field check already limited) become single-quoted.
    lines.append(f"mkdir -p {shlex.quote(config.output_dir)}")
    if is_array:
        # Keep ${SLURM_ARRAY_TASK_ID} outside the quoting so it still expands.
        lines.append(
            f"export DLENS_OUTPUT={shlex.quote(config.output_dir)}/image_${{SLURM_ARRAY_TASK_ID}}.npy"
        )
    else:
        lines.append(f"export DLENS_OUTPUT={shlex.quote(config.output_dir + '/image.npy')}")
    if config.seed is not None:
        lines.append(f"export DLENS_SEED={config.seed}")
        if is_array:
            lines.append('export DLENS_INDEX="${SLURM_ARRAY_TASK_ID}"')
        else:
            lines.append("export DLENS_INDEX=0")
    python_cmd = f"python {shlex.quote(program)}"
    if config.container_image is not None:
        runtime = config.container_runtime or "apptainer"
        parts = [runtime, "exec"]
        for bind in config.container_binds:
            parts.extend(("--bind", shlex.quote(bind)))
        parts.append(shlex.quote(config.container_image))
        lines.append(f"{' '.join(parts)} {python_cmd}")
    else:
        lines.append(python_cmd)
    return "\n".join(lines) + "\n"


def write_job(workdir: str, code: str, config: SlurmJobConfig) -> tuple[str, str]:
    """Write the generated program + its sbatch script into ``workdir``.

    Generate-and-show only: returns (program_path, script_path); nothing is
    submitted.
    """
    abs_workdir = os.path.abspath(workdir)
    _validate_workdir(abs_workdir)
    log_dir = (
        config.output_dir
        if os.path.isabs(config.output_dir)
        else os.path.join(abs_workdir, config.output_dir)
    )
    # Render before creating any directories or files, so a rejected folder
    # or config leaves nothing behind.
    script_text = render_sbatch(config, chdir=abs_workdir)
    os.makedirs(abs_workdir, exist_ok=True)
    os.makedirs(log_dir, exist_ok=True)
    program_path = os.path.join(abs_workdir, _PROGRAM_NAME)
    script_path = os.path.join(abs_workdir, _SCRIPT_NAME)
    with open(program_path, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(code)
    with open(script_path, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(script_text)
    return program_path, script_path


def check_sbatch(script_path: str, *, timeout: float = 30.0) -> tuple[bool, list[str]]:
    """Dry-run validation of an sbatch script — never submits.

    Uses ``sbatch --test-only`` when sbatch is on PATH (validates against the
    real cluster config without queueing); otherwise falls back to a structural
    check of the script text.
    """
    if shutil.which("sbatch"):
        try:
            proc = subprocess.run(
                ["sbatch", "--test-only", script_path],
                capture_output=True,
                text=True,
                timeout=timeout,
            )
        except subprocess.TimeoutExpired:
            return False, [f"sbatch --test-only timed out after {timeout}s"]
        # --test-only reports the would-be schedule on stderr and exits 0.
        detail = (proc.stderr or proc.stdout).strip()
        return proc.returncode == 0, [detail] if detail else []

    problems: list[str] = []
    with open(script_path, "r", encoding="utf-8") as fh:
        text = fh.read()
    lines = text.splitlines()
    if not lines or not lines[0].startswith("#!"):
        problems.append("missing shebang on line 1")
    directives = [ln for ln in lines if ln.startswith("#SBATCH ")]
    if not directives:
        problems.append("no #SBATCH directives found")
    for required in ("--job-name=", "--time=", "--output="):
        if not any(required in d for d in directives):
            problems.append(f"missing #SBATCH {required.rstrip('=')} directive")
    first_command = next(
        (i for i, ln in enumerate(lines)
         if ln.strip() and not ln.startswith("#")), None
    )
    if first_command is not None and any(
        ln.startswith("#SBATCH ") for ln in lines[first_command:]
    ):
        problems.append("#SBATCH directives after the first command are ignored by Slurm")
    if "DLENS_OUTPUT" not in text:
        problems.append("script does not set DLENS_OUTPUT (the program's output convention)")
    return not problems, problems
