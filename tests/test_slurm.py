"""Slurm sbatch generation — offline; nothing is ever submitted."""

from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path
import builtins

import pytest

from dlens.tools import _slurm
from dlens.tools._slurm import SlurmJobConfig, check_sbatch, render_sbatch, write_job


def test_render_contains_config_not_hardcoded_defaults():
    cfg = SlurmJobConfig(
        job_name="lens_batch", partition="physics", time="02:30:00",
        cpus_per_task=4, mem="16G",
        modules=["python/3.10", "cuda/12.1"],
        env_setup="source ~/venvs/lens/bin/activate",
        output_dir="results/run1",
        extra_directives=["--gres=gpu:1"],
    )
    script = render_sbatch(cfg)
    assert script.startswith("#!/bin/bash\n")
    for expected in (
        "#SBATCH --job-name=lens_batch", "#SBATCH --partition=physics",
        "#SBATCH --time=02:30:00", "#SBATCH --cpus-per-task=4",
        "#SBATCH --mem=16G", "#SBATCH --gres=gpu:1",
        "module load python/3.10", "module load cuda/12.1",
        "source ~/venvs/lens/bin/activate",
        # output_dir is shlex-quoted in shell lines; a safe path needs no quotes.
        "export DLENS_OUTPUT=results/run1/image.npy",
    ):
        assert expected in script, expected
    # No partition directive appears when unset (config-driven, not hardcoded).
    assert "--partition" not in render_sbatch(SlurmJobConfig())


def test_render_array_mode_gives_per_task_outputs():
    script = render_sbatch(SlurmJobConfig(array_size=50))
    assert "#SBATCH --array=0-49" in script
    assert "image_${SLURM_ARRAY_TASK_ID}.npy" in script
    # Single-job mode has neither.
    single = render_sbatch(SlurmJobConfig())
    assert "--array" not in single and "SLURM_ARRAY_TASK_ID" not in single


def test_write_job_generates_and_never_submits(tmp_path: Path, monkeypatch):
    # Force the structural-check path even if a real sbatch exists somewhere.
    monkeypatch.setattr(_slurm.shutil, "which", lambda _: None)

    prog, script = write_job(str(tmp_path), "print('hi')\n", SlurmJobConfig())
    assert Path(prog).read_text() == "print('hi')\n"
    ok, problems = check_sbatch(script)
    assert ok, problems
    # The module exposes no submission entry point at all.
    assert not hasattr(_slurm, "submit")
    assert "sbatch " not in Path(script).read_text()  # script doesn't self-submit


def test_check_sbatch_structural_failures(tmp_path: Path, monkeypatch):
    monkeypatch.setattr(_slurm.shutil, "which", lambda _: None)
    bad = tmp_path / "bad.sbatch"
    bad.write_text("echo no directives\n")
    ok, problems = check_sbatch(str(bad))
    assert not ok
    assert any("shebang" in p for p in problems)
    assert any("#SBATCH" in p for p in problems)


def test_write_job_creates_log_dir_and_sets_chdir(tmp_path: Path):
    work = tmp_path / "job"
    _, script = write_job(str(work), "print('hi')\n", SlurmJobConfig(output_dir="logs/run1"))
    assert (work / "logs" / "run1").is_dir()
    text = Path(script).read_text()
    assert f"#SBATCH --chdir={os.path.abspath(work)}" in text


def test_check_sbatch_passes_timeout(tmp_path: Path, monkeypatch):
    import subprocess

    monkeypatch.setattr(_slurm.shutil, "which", lambda _: "/usr/bin/sbatch")
    seen = {}

    def fake_run(cmd, **kwargs):
        seen["cmd"] = cmd
        seen["timeout"] = kwargs.get("timeout")
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="ok")

    monkeypatch.setattr(_slurm.subprocess, "run", fake_run)
    ok, detail = check_sbatch(str(tmp_path / "job.sbatch"), timeout=12.5)
    assert ok and detail == ["ok"]
    assert seen["timeout"] == 12.5


def test_write_job_uses_lf_and_utf8_for_script(tmp_path: Path):
    _, script = write_job(str(tmp_path), "print('hi')\n", SlurmJobConfig(job_name="αβ"))
    raw = Path(script).read_bytes()
    assert b"\r\n" not in raw
    assert "αβ".encode() in raw


def test_write_job_uses_lf_and_utf8_for_program(tmp_path: Path):
    prog, _ = write_job(str(tmp_path), "print('αβ')\nprint('ok')\n", SlurmJobConfig())
    raw = Path(prog).read_bytes()
    assert b"\r\n" not in raw
    assert "αβ".encode() in raw



def test_check_sbatch_handles_non_utf8(tmp_path: Path, monkeypatch):

    def cp1252_open(file, mode="r", *args, encoding=None, **kwargs):
        if "b" not in mode and encoding is None:
            encoding = "cp1252"

        return builtins.open(file, mode, *args, encoding=encoding, **kwargs)
    
    monkeypatch.setattr(_slurm, "open", cp1252_open, raising=False)
    monkeypatch.setattr(_slurm.shutil, "which", lambda _: None)
    _, script = write_job(str(tmp_path / "Łukasz" / "jobs"), "print('hello')\n", SlurmJobConfig())
    assert check_sbatch(script) == (True, [])


def test_default_config_still_renders():
    script = render_sbatch(SlurmJobConfig())
    for expected in (
        "#SBATCH --job-name=dlens_sim",
        "#SBATCH --time=01:00:00",
        "#SBATCH --mem=4G",
        "mkdir -p dlens_out",
        "export DLENS_OUTPUT=dlens_out/image.npy",
    ):
        assert expected in script, expected


def test_single_line_fields_reject_newline_cr_and_nul_naming_the_field():
    # Every field rendered onto one script line must reject characters that
    # would start a new line (extra #SBATCH directives or shell commands).
    bad_values = ("bad\nvalue", "bad\rvalue", "bad\x00value")
    field_kwargs = (
        ("job_name", lambda bad: {"job_name": bad}),
        ("partition", lambda bad: {"partition": bad}),
        ("time", lambda bad: {"time": bad}),
        ("mem", lambda bad: {"mem": bad}),
        ("output_dir", lambda bad: {"output_dir": bad}),
        ("modules", lambda bad: {"modules": [bad]}),
        ("extra_directives", lambda bad: {"extra_directives": [bad]}),
    )
    for field, make_kwargs in field_kwargs:
        for bad in bad_values:
            with pytest.raises(ValueError, match=field):
                SlurmJobConfig(**make_kwargs(bad))


def test_newline_injection_attempt_produces_no_script():
    with pytest.raises(ValueError, match="job_name"):
        render_sbatch(
            SlurmJobConfig(job_name="good\n#SBATCH --output=/tmp/evil.out\ntouch /tmp/pwned")
        )
    with pytest.raises(ValueError, match="modules"):
        render_sbatch(SlurmJobConfig(modules=["python/3.10\ntouch /tmp/pwned"]))


def test_render_revalidates_fields_changed_after_construction():
    # Attribute assignment bypasses construction-time validation on a mutable
    # model, so rendering must re-check before a value reaches a script line.
    cfg = SlurmJobConfig()
    cfg.job_name = "good\ntouch /tmp/pwned"
    with pytest.raises(ValueError, match="job_name"):
        render_sbatch(cfg)

    cfg = SlurmJobConfig()
    cfg.time = "not-a-time"
    with pytest.raises(ValueError, match="time"):
        render_sbatch(cfg)

    cfg = SlurmJobConfig()
    cfg.output_dir = "my dir"
    with pytest.raises(ValueError, match="output_dir"):
        render_sbatch(cfg)

    cfg = SlurmJobConfig()
    cfg.modules = ["python/3.10\ntouch /tmp/pwned"]
    with pytest.raises(ValueError, match="modules"):
        render_sbatch(cfg)


def test_time_accepts_slurm_formats():
    # Minutes, MM:SS, HH:MM:SS, D-HH, D-HH:MM and D-HH:MM:SS. Sub-hour
    # components are two digits; the leading component may be any width.
    for value in ("10", "10:30", "1:10:30", "01:00:00", "2-04", "2-04:00", "2-04:00:00"):
        script = render_sbatch(SlurmJobConfig(time=value))
        assert f"#SBATCH --time={value}" in script, value


def test_time_rejects_non_slurm_formats():
    for value in (
        "abc",
        "",
        "1.5",
        "-10",
        "10:",
        ":10",
        "10:3",
        "1:1:30",
        "10:30:00:00",
        "2-04:00:00:00",
        " 10",
        "10 ",
        # Not one of the listed formats, so rejected even though Slurm
        # itself would accept it as a keyword.
        "UNLIMITED",
    ):
        with pytest.raises(ValueError, match="time"):
            SlurmJobConfig(time=value)


def test_mem_accepts_number_with_optional_kmgt_suffix():
    # A plain integer (megabytes in Slurm) or an integer with a K/M/G/T
    # suffix; the suffix is case-insensitive. Fractional values such as
    # "1.5G" are not accepted.
    for value in ("4", "4096", "512K", "4000M", "4G", "2T", "4g", "4096m"):
        script = render_sbatch(SlurmJobConfig(mem=value))
        assert f"#SBATCH --mem={value}" in script, value


def test_mem_rejects_non_slurm_values():
    for value in ("abc", "", "1.5G", "4.0G", "-4G", "4GB", "4X", "G", "4 G", " 4G", "4G "):
        with pytest.raises(ValueError, match="mem"):
            SlurmJobConfig(mem=value)


def test_output_dir_rejects_whitespace_quotes_and_control_characters():
    # output_dir also appears on #SBATCH --output/--error lines, which cannot
    # carry whitespace or quotes, so those are rejected outright rather than
    # quoted. Shell-only unsafe characters are handled by quoting instead.
    for value in ("my dir", "out\tdir", 'out"dir', "out'dir", "out\x00dir", "out\x01dir", " out"):
        with pytest.raises(ValueError, match="output_dir"):
            SlurmJobConfig(output_dir=value)


def test_output_dir_is_shell_quoted_in_shell_lines():
    script = render_sbatch(SlurmJobConfig(output_dir="out;evil"))
    assert "mkdir -p 'out;evil'" in script
    assert "export DLENS_OUTPUT='out;evil/image.npy'" in script

    script = render_sbatch(SlurmJobConfig(output_dir="a$b"))
    assert "mkdir -p 'a$b'" in script
    assert "export DLENS_OUTPUT='a$b/image.npy'" in script


def test_output_dir_quoting_keeps_array_task_expansion():
    # The ${SLURM_ARRAY_TASK_ID} expansion must stay outside any quoting,
    # or the shell would never expand it.
    script = render_sbatch(SlurmJobConfig(output_dir="out;evil", array_size=3))
    assert "export DLENS_OUTPUT='out;evil'/image_${SLURM_ARRAY_TASK_ID}.npy" in script


def test_env_setup_stays_raw_multiline_shell_by_design():
    # env_setup is trusted shell inserted as-is and may span lines; unlike the
    # single-line fields above it is not validated or quoted.
    script = render_sbatch(SlurmJobConfig(env_setup="source ~/a/bin/activate\nsource ~/b/bin/activate"))
    assert "source ~/a/bin/activate\nsource ~/b/bin/activate" in script


def test_job_name_and_partition_reject_whitespace_quotes_and_controls():
    bad_job_names = (
        "sim --output=/tmp/steal.log --mail-user=a@b.c",
        "sim\tjob",
        'sim"job',
        "sim'job",
        "sim\x01job",
    )
    for bad in bad_job_names:
        with pytest.raises(ValueError, match="job_name"):
            SlurmJobConfig(job_name=bad)
    for bad in ("gpu --exclusive", "gpu\tjobs", 'gpu"jobs', "gpu'jobs", "gpu\x01"):
        with pytest.raises(ValueError, match="partition"):
            SlurmJobConfig(partition=bad)


def test_modules_reject_unsafe_or_invalid_names():
    for bad in (
        "python/3.10; touch /tmp/pwned",
        "$(id)",
        "python 3.10",
        "",
        "cuda/12.1'x",
        'cuda/12.1"x',
        "m\x01od",
    ):
        with pytest.raises(ValueError, match="modules"):
            SlurmJobConfig(modules=[bad])


def test_valid_module_names_render_exactly_as_before():
    names = ["python/3.10", "cuda/12.1", "gcc/9.3.0-GCCcore", "custom_mod/1.0+local"]
    script = render_sbatch(SlurmJobConfig(modules=names))
    for name in names:
        assert f"module load {name}\n" in script


def test_render_revalidates_newly_checked_fields_changed_after_construction():
    cfg = SlurmJobConfig()
    cfg.job_name = "sim --output=/tmp/steal.log"
    with pytest.raises(ValueError, match="job_name"):
        render_sbatch(cfg)

    cfg = SlurmJobConfig()
    cfg.partition = "gpu --exclusive"
    with pytest.raises(ValueError, match="partition"):
        render_sbatch(cfg)

    cfg = SlurmJobConfig()
    cfg.modules = ["$(id)"]
    with pytest.raises(ValueError, match="modules"):
        render_sbatch(cfg)

    for bad_cpus_per_task in (0, -2, 1.5, True, "4"):
        cfg = SlurmJobConfig()
        cfg.cpus_per_task = bad_cpus_per_task
        with pytest.raises(ValueError, match="cpus_per_task"):
            render_sbatch(cfg)

    for bad_array_size in (0, -2, 2.5, True, "4"):
        cfg = SlurmJobConfig()
        cfg.array_size = bad_array_size
        with pytest.raises(ValueError, match="array_size"):
            render_sbatch(cfg)


def test_render_rejects_unsafe_chdir():
    for bad in ("/tmp/bad dir", "/tmp/bad'dir", '/tmp/bad"dir', "/tmp/bad\ndir"):
        with pytest.raises(ValueError, match="chdir"):
            render_sbatch(SlurmJobConfig(), chdir=bad)


def test_write_job_rejects_unsafe_workdir_before_creating_anything(tmp_path: Path):
    for name in ("bad dir", "bad'dir", 'bad"dir', "bad\ndir"):
        work = tmp_path / name
        with pytest.raises(ValueError, match="workdir"):
            write_job(str(work), "print('hi')\n", SlurmJobConfig())
        assert not work.exists()


def test_write_job_rejects_invalid_config_before_creating_workdir(tmp_path: Path):
    work = tmp_path / "job"
    cfg = SlurmJobConfig()
    cfg.cpus_per_task = 0
    with pytest.raises(ValueError, match="cpus_per_task"):
        write_job(str(work), "print('hi')\n", cfg)
    assert not work.exists()

    cfg = SlurmJobConfig()
    cfg.output_dir = "bad dir"
    with pytest.raises(ValueError, match="output_dir"):
        write_job(str(work), "print('hi')\n", cfg)
    assert not work.exists()


def test_render_rejects_unsafe_program():
    for bad in (
        "prog.py\necho X",
        "prog.py\recho X",
        "prog.py\x00echo X",
        "",
        "   ",
        "\t",
        "-",
        "-c",
        "-c print(1)",
        "--version",
    ):
        with pytest.raises(ValueError, match="program"):
            render_sbatch(SlurmJobConfig(), program=bad)


def test_render_quotes_program_with_shell_metacharacters_and_spaces():
    for prog, expected_line in (
        ("prog.py; echo X", "python 'prog.py; echo X'"),
        ("$(echo X).py", "python '$(echo X).py'"),
        ("my dir/prog.py", "python 'my dir/prog.py'"),
    ):
        script = render_sbatch(SlurmJobConfig(), program=prog)
        assert script.splitlines()[-1] == expected_line


def test_render_default_output_is_byte_identical():
    expected = (
        "#!/bin/bash\n"
        "#SBATCH --job-name=dlens_sim\n"
        "#SBATCH --time=01:00:00\n"
        "#SBATCH --cpus-per-task=1\n"
        "#SBATCH --mem=4G\n"
        "#SBATCH --output=dlens_out/%x_%j.out\n"
        "#SBATCH --error=dlens_out/%x_%j.err\n"
        "\n"
        "\n"
        "mkdir -p dlens_out\n"
        "export DLENS_OUTPUT=dlens_out/image.npy\n"
        "python prog.py\n"
    )
    assert render_sbatch(SlurmJobConfig()) == expected


def test_render_container_defaults_to_apptainer_and_supports_singularity_and_binds(
    tmp_path: Path, monkeypatch
):
    default_rt = render_sbatch(SlurmJobConfig(container_image="/images/dlens.sif"))
    assert default_rt.splitlines()[-1] == "apptainer exec /images/dlens.sif python prog.py"
    assert "DLENS_SEED" not in default_rt
    assert "DLENS_INDEX" not in default_rt

    sing = render_sbatch(
        SlurmJobConfig(
            container_image="/images/dlens.sif",
            container_runtime="singularity",
            container_binds=["/data:/data:ro", "/scratch:/work/scratch"],
        )
    )
    assert sing.splitlines()[-1] == (
        "singularity exec --bind /data:/data:ro --bind /scratch:/work/scratch "
        "/images/dlens.sif python prog.py"
    )

    monkeypatch.setattr(_slurm.shutil, "which", lambda _: None)
    _, script_path = write_job(
        str(tmp_path),
        "print('hi')\n",
        SlurmJobConfig(container_image="/images/dlens.sif", array_size=4, seed=7),
    )
    assert check_sbatch(script_path) == (True, [])
    assert not hasattr(_slurm, "submit")


def test_render_quotes_container_image_binds_and_program():
    script = render_sbatch(
        SlurmJobConfig(
            container_image="/my images/dlens;echo.sif",
            container_binds=["/my data:/data:ro", "$(id):/x"],
        ),
        program="my dir/prog.py; echo X",
    )
    assert script.splitlines()[-1] == (
        "apptainer exec --bind '/my data:/data:ro' --bind '$(id):/x' "
        "'/my images/dlens;echo.sif' python 'my dir/prog.py; echo X'"
    )


def test_render_seed_exports_for_single_and_array_jobs():
    single = render_sbatch(SlurmJobConfig(seed=0))
    assert "export DLENS_SEED=0" in single
    assert "export DLENS_INDEX=0" in single
    assert "SLURM_ARRAY_TASK_ID" not in single

    single_one = render_sbatch(SlurmJobConfig(array_size=1, seed=9))
    assert "export DLENS_SEED=9" in single_one
    assert "export DLENS_INDEX=0" in single_one

    array = render_sbatch(
        SlurmJobConfig(array_size=4, seed=42, container_image="dlens.sif")
    )
    lines = array.splitlines()
    assert "#SBATCH --array=0-3" in lines
    seed_idx = lines.index("export DLENS_SEED=42")
    index_idx = lines.index('export DLENS_INDEX="${SLURM_ARRAY_TASK_ID}"')
    cmd_idx = lines.index("apptainer exec dlens.sif python prog.py")
    assert seed_idx < cmd_idx
    assert index_idx < cmd_idx
    assert cmd_idx == len(lines) - 1


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"container_image": ""}, "container_image"),
        ({"container_image": "   "}, "container_image"),
        ({"container_image": "--evil"}, "container_image"),
        ({"container_image": "a\nb.sif"}, "container_image"),
        ({"container_image": "a\rb.sif"}, "container_image"),
        ({"container_image": "a\x00b.sif"}, "container_image"),
        ({"container_image": "a\x1bb.sif"}, "container_image"),
        ({"container_image": "dlens.sif", "container_binds": [""]}, "container_binds"),
        ({"container_image": "dlens.sif", "container_binds": ["   "]}, "container_binds"),
        ({"container_image": "dlens.sif", "container_binds": ["--bind"]}, "container_binds"),
        ({"container_image": "dlens.sif", "container_binds": ["/a\n/b"]}, "container_binds"),
        ({"container_image": "dlens.sif", "container_binds": ["/a\x7f/b"]}, "container_binds"),
        ({"container_image": "dlens.sif", "container_runtime": "docker"}, "container_runtime"),
        ({"container_runtime": "singularity"}, "container_runtime requires container_image"),
        ({"container_binds": ["/a:/b"]}, "container_binds requires container_image"),
        ({"seed": -1}, "seed"),
        ({"seed": True}, "seed"),
        ({"seed": False}, "seed"),
        ({"seed": "42"}, "seed"),
        ({"seed": 1.5}, "seed"),
    ],
)
def test_container_and_seed_validation_at_construction(kwargs, match):
    with pytest.raises(ValueError, match=match):
        SlurmJobConfig(**kwargs)


def test_render_and_write_job_revalidate_mutated_container_and_seed(tmp_path: Path):
    work = tmp_path / "job"

    cfg = SlurmJobConfig(container_image="dlens.sif")
    cfg.container_image = "bad\ntouch /tmp/pwned"
    with pytest.raises(ValueError, match="container_image"):
        write_job(str(work), "print('hi')\n", cfg)
    assert not work.exists()

    cfg = SlurmJobConfig(container_image="dlens.sif")
    cfg.container_binds = ["--evil"]
    with pytest.raises(ValueError, match="container_binds"):
        render_sbatch(cfg)

    cfg = SlurmJobConfig(container_image="dlens.sif")
    cfg.container_runtime = "podman"
    with pytest.raises(ValueError, match="container_runtime"):
        render_sbatch(cfg)

    cfg = SlurmJobConfig()
    cfg.container_binds = ["/data:/data"]
    with pytest.raises(ValueError, match="container_binds requires container_image"):
        render_sbatch(cfg)

    cfg = SlurmJobConfig()
    cfg.container_runtime = "apptainer"
    with pytest.raises(ValueError, match="container_runtime requires container_image"):
        render_sbatch(cfg)

    cfg = SlurmJobConfig()
    cfg.seed = True
    with pytest.raises(ValueError, match="seed"):
        render_sbatch(cfg)

    cfg = SlurmJobConfig()
    cfg.seed = -5
    with pytest.raises(ValueError, match="seed"):
        render_sbatch(cfg)


@pytest.mark.parametrize("field", ["job_name", "partition", "output_dir"])
def test_empty_single_line_sbatch_fields_are_rejected(field: str):
    with pytest.raises(ValueError, match=field):
        SlurmJobConfig(**{field: ""})


def test_empty_chdir_is_rejected_while_none_omits_optional_directives():
    with pytest.raises(ValueError, match="chdir"):
        render_sbatch(SlurmJobConfig(), chdir="")

    script = render_sbatch(SlurmJobConfig(partition=None), chdir=None)
    assert "--partition" not in script
    assert "--chdir" not in script


@pytest.mark.parametrize("bad", ["-", "-v", "--parents"])
def test_output_dir_rejects_leading_dash(bad: str):
    with pytest.raises(ValueError, match="output_dir"):
        SlurmJobConfig(output_dir=bad)


def test_render_and_write_job_revalidate_mutated_empty_and_dash_fields(tmp_path: Path):
    work = tmp_path / "job"
    for field, bad in (
        ("job_name", ""),
        ("partition", ""),
        ("output_dir", ""),
        ("output_dir", "-v"),
    ):
        cfg = SlurmJobConfig()
        setattr(cfg, field, bad)
        with pytest.raises(ValueError, match=field):
            render_sbatch(cfg)
        with pytest.raises(ValueError, match=field):
            write_job(str(work), "print('hi')\n", cfg)
        assert not work.exists()


# --- a failed setup step stops the job --------------------------------------


def _bash() -> str | None:
    # On Windows, "bash" can be the WSL launcher without a distribution, so try it.
    path = shutil.which("bash")
    try:
        ok = path and subprocess.run([path, "-c", "exit 0"], capture_output=True, timeout=30).returncode == 0
    except (OSError, subprocess.TimeoutExpired):
        ok = False
    return path if ok else None


BASH = _bash()


def _run_rendered(tmp_path, config: SlurmJobConfig) -> tuple[subprocess.CompletedProcess, bool]:
    """Run the rendered script with stubs. Returns the process and whether python was reached."""
    stubs = (
        'module() { [ "$2" != missing/1.0 ]; }\n'
        "python() { echo reached > python_ran; }\n"
    )
    # Use a script file because the WSL launcher can expand shell variables
    # before Bash evaluates them with -c.
    script = tmp_path / "job.sh"
    script.write_text(stubs + render_sbatch(config), encoding="utf-8", newline="\n")
    done = subprocess.run(
        [BASH, "job.sh"],
        cwd=tmp_path, capture_output=True, text=True, timeout=30,
    )
    return done, (tmp_path / "python_ran").exists()


needs_bash = pytest.mark.skipif(BASH is None, reason="needs a working bash")


@needs_bash
@pytest.mark.parametrize("modules", [["missing/1.0", "good/1.0"], ["good/1.0", "missing/1.0"]])
def test_failed_module_load_stops_the_job(tmp_path, modules):
    done, python_ran = _run_rendered(tmp_path, SlurmJobConfig(modules=modules, env_setup="true"))
    assert done.returncode == 1
    assert not python_ran
    assert "missing/1.0" in done.stderr
    assert "good/1.0" not in done.stderr


@needs_bash
@pytest.mark.parametrize("env_setup", [
    "source ./no-such-venv/bin/activate",
    "true\nsource ./no-such-venv/bin/activate",
    "source ./no-such-venv/bin/activate \\",  # must not swallow the check
])
def test_failed_env_setup_stops_the_job(tmp_path, env_setup):
    done, python_ran = _run_rendered(tmp_path, SlurmJobConfig(env_setup=env_setup))
    assert done.returncode == 1
    assert not python_ran
    assert "env_setup" in done.stderr


@needs_bash
@pytest.mark.parametrize("env_setup", ["", "source ./activate", "false\nsource ./activate", "# only a comment"])
def test_successful_setup_reaches_the_program(tmp_path, env_setup):
    (tmp_path / "activate").write_text("true\n", newline="\n")
    done, python_ran = _run_rendered(
        tmp_path, SlurmJobConfig(modules=["good/1.0", "good/2.0"], env_setup=env_setup)
    )
    assert done.returncode == 0, done.stderr
    assert python_ran


@needs_bash
def test_failing_command_inside_activation_script_is_harmless(tmp_path):
    # Real activation scripts can contain commands that fail harmlessly, so no `set -e`.
    (tmp_path / "activate").write_text('false\necho "false returned $?"\n', newline="\n")
    done, python_ran = _run_rendered(tmp_path, SlurmJobConfig(env_setup="source ./activate"))
    assert done.returncode == 0, done.stderr
    assert "false returned 1" in done.stdout
    assert python_ran


def test_script_without_setup_has_no_checks():
    assert "$?" not in render_sbatch(SlurmJobConfig())
