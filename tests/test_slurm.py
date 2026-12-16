"""Slurm sbatch generation — offline; nothing is ever submitted."""

from __future__ import annotations

import os
from pathlib import Path
import builtins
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
        'export DLENS_OUTPUT="results/run1/image.npy"',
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
