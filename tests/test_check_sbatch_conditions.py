"""Mutation-sensitive tests for check_sbatch()."""

from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

from dlens.tools import _slurm

GOOD_SCRIPT = """#!/bin/bash
#SBATCH --job-name=lens
#SBATCH --time=01:00:00
#SBATCH --output=logs/%j.out

export DLENS_OUTPUT=out/image.npy
python prog.py
"""


@pytest.mark.parametrize(
    ("returncode", "stdout", "stderr", "hangs", "expected"),
    [
        # L468 (command check below) + L477 (no message gives an empty list)
        (0, "", "", False, (True, [])),
        # L476 (a message on stdout is reported too)
        (0, "Job 12 to start at 10:00", "", False, (True, ["Job 12 to start at 10:00"])),
        # L477 (a script that sbatch refuses isn't fine)
        (1, "", "sbatch: error: invalid partition", False, (False, ["sbatch: error: invalid partition"])),
        # L473 (an sbatch that hangs is reported)
        (0, "", "", True, (False, ["sbatch --test-only timed out after 30.0s"])),
    ],
    ids=[
        "exit-zero-without-message",
        "stdout-message",
        "sbatch-refuses-script",
        "sbatch-times-out",
    ],
)
def test_check_sbatch_sbatch_cases(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    returncode: int,
    stdout: str,
    stderr: str,
    hangs: bool,
    expected: tuple[bool, list[str]],
) -> None:
    script = tmp_path / "job.sbatch"
    script.write_text(GOOD_SCRIPT)

    seen: dict[str, object] = {}

    def fake_run(cmd: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
        seen["cmd"] = cmd
        seen["timeout"] = kwargs["timeout"]
        if hangs:
            raise subprocess.TimeoutExpired(cmd, kwargs["timeout"])  # type: ignore[arg-type]
        return subprocess.CompletedProcess(
            cmd,
            returncode,
            stdout=stdout,
            stderr=stderr,
        )

    monkeypatch.setattr(_slurm.shutil, "which", lambda _: "/usr/bin/sbatch")
    monkeypatch.setattr(_slurm.subprocess, "run", fake_run)

    assert _slurm.check_sbatch(str(script)) == expected
    assert seen["cmd"] == ["sbatch", "--test-only", str(script)]
    assert seen["timeout"] == 30.0


@pytest.mark.parametrize(
    ("script_text", "expected"),
    [
        # L483 (an empty script has no first line)
        (
            "",
            (
                False,
                [
                    "missing shebang on line 1",
                    "no #SBATCH directives found",
                    "missing #SBATCH --job-name directive",
                    "missing #SBATCH --time directive",
                    "missing #SBATCH --output directive",
                    "script does not set DLENS_OUTPUT (the program's output convention)",
                ],
            ),
        ),
        # L485 (only #SBATCH lines are directives)
        (
            GOOD_SCRIPT.replace("#SBATCH --time", "# --time"),
            (False, ["missing #SBATCH --time directive"]),
        ),
        # L486 (a script without directives is told so)
        (
            "#!/bin/bash\nexport DLENS_OUTPUT=out/image.npy\n",
            (
                False,
                [
                    "no #SBATCH directives found",
                    "missing #SBATCH --job-name directive",
                    "missing #SBATCH --time directive",
                    "missing #SBATCH --output directive",
                ],
            ),
        ),
        # L488 (every script needs a job name, time limit, and output file)
        (
            GOOD_SCRIPT.replace("#SBATCH --job-name=lens\n", ""),
            (False, ["missing #SBATCH --job-name directive"]),
        ),
        (
            GOOD_SCRIPT.replace("#SBATCH --time=01:00:00\n", ""),
            (False, ["missing #SBATCH --time directive"]),
        ),
        (
            GOOD_SCRIPT.replace("#SBATCH --output=logs/%j.out\n", ""),
            (False, ["missing #SBATCH --output directive"]),
        ),
        # L493 (a blank line isn't a command)
        (
            GOOD_SCRIPT.replace("bash\n", "bash\n\n", 1),
            (True, []),
        ),
        # L495 (a script may have no command yet)
        (
            GOOD_SCRIPT.split("export", 1)[0],
            (False, ["script does not set DLENS_OUTPUT (the program's output convention)"]),
        ),
        # L495 (a directive after the first command is reported)
        (
            GOOD_SCRIPT + "#SBATCH --mem=16G\n",
            (False, ["#SBATCH directives after the first command are ignored by Slurm"]),
        ),
        # L499 (the script must set DLENS_OUTPUT)
        (
            GOOD_SCRIPT.replace("export DLENS_OUTPUT=out/image.npy\n", ""),
            (False, ["script does not set DLENS_OUTPUT (the program's output convention)"]),
        ),
    ],
    ids=[
        "empty-script",
        "comment-is-not-directive",
        "no-directives",
        "missing-job-name",
        "missing-time",
        "missing-output",
        "blank-line-after-shebang",
        "no-command",
        "directive-after-command",
        "missing-dlens-output",
    ],
)
def test_check_sbatch_structural_cases(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    script_text: str,
    expected: tuple[bool, list[str]],
) -> None:
    script = tmp_path / "job.sbatch"
    script.write_text(script_text)

    monkeypatch.setattr(_slurm.shutil, "which", lambda _: None)

    assert _slurm.check_sbatch(str(script)) == expected