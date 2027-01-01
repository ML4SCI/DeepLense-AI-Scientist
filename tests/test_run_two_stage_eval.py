"""Regression tests for the program artifacts ``run_two_stage_eval.py`` saves.

The generated program is written with an explicit UTF-8 encoding and LF newlines, so a
non-ASCII comment does not depend on the platform's code page and the saved ``.py`` matches
the copy inside ``two_stage_eval.json`` byte for byte. See #370; the same fix landed for the
sandboxes in #222 and for ``write_job`` in #215.
"""

from __future__ import annotations

import asyncio
import json
import subprocess
import sys
from pathlib import Path

import pytest

import dlens.agents._scripted_param_extraction as scripted
from scripts import run_two_stage_eval as script

# "θ" is not in cp1252, so writing it raises there; "—" is, as byte 0x97, which is then
# invalid UTF-8 when the file is read back as source. Mirrors _NON_ASCII_PROGRAMS in
# tests/test_simulation_codegen.py.
NON_ASCII_COMMENTS = [
    pytest.param("# Einstein radius θ_E = 1.0 arcsec\n", id="theta-not-in-cp1252"),
    pytest.param("# SIE lens — main deflector\n", id="em-dash-in-cp1252"),
]


def _cp1252_default_open(monkeypatch):
    """Make ``open()`` in the script default to cp1252, as it does on Windows.

    Linux and macOS default to UTF-8, which would hide the bug; patching only the module's
    name keeps pytest and every other module unaffected.
    """
    import builtins

    def cp1252_open(file, mode="r", *args, encoding=None, **kwargs):
        if "b" not in mode and encoding is None:
            encoding = "cp1252"
        return builtins.open(file, mode, *args, encoding=encoding, **kwargs)

    monkeypatch.setattr(script, "open", cp1252_open, raising=False)


def _run(monkeypatch, out_dir: Path, *options: str, prompts: str = "Model_I_no_sub") -> None:
    monkeypatch.setattr(sys, "argv", [
        "run_two_stage_eval.py", "--offline", "--out-dir", str(out_dir),
        "--prompts", prompts, *options,
    ])
    assert asyncio.run(script.main()) == 0


def _prepend_comment(monkeypatch, comment: str) -> None:
    render = scripted.render_offline_program
    monkeypatch.setattr(
        scripted, "render_offline_program", lambda params: comment + render(params)
    )


@pytest.mark.parametrize("comment", NON_ASCII_COMMENTS)
def test_generated_program_is_written_as_utf8(monkeypatch, tmp_path, comment):
    """A non-ASCII comment survives a cp1252 default, as UTF-8 bytes."""
    _prepend_comment(monkeypatch, comment)
    _cp1252_default_open(monkeypatch)
    _run(monkeypatch, tmp_path)

    saved = (tmp_path / "Model_I_no_sub.generated.py").read_bytes()
    assert comment.encode("utf-8") in saved
    assert saved.decode("utf-8").startswith(comment)


def test_generated_program_uses_lf_and_matches_the_json_copy(monkeypatch, tmp_path):
    """The saved ``.py`` is byte-identical to the copy recorded in the run artifact."""
    _cp1252_default_open(monkeypatch)
    _run(monkeypatch, tmp_path)

    saved = (tmp_path / "Model_I_no_sub.generated.py").read_bytes()
    assert b"\r\n" not in saved

    record = json.loads((tmp_path / "two_stage_eval.json").read_text(encoding="utf-8"))
    in_json = record["runs"]["Model_I_no_sub"]["raw_two_stage_result"]["codegen"]["code"]
    assert saved.decode("utf-8") == in_json


def _results(printed: str, name: str) -> tuple[str, str]:
    """What the script prints for a prompt: its result line and its summary line."""
    run, summary = printed.split("=== summary ===")
    block = run.split(f"--- {name} (")[1].split("\n--- ")[0]
    result = next(line for line in block.splitlines() if "RESULT" in line)
    return result, next(line for line in summary.splitlines() if line.split()[:1] == [name])


def test_request_for_substructure_is_not_supported_instead_of_failed(monkeypatch, tmp_path, capsys):
    """It isn't a model failure, and its reason is printed and saved (#1262)."""
    make_model = scripted.make_scripted_extraction_model
    kinds = iter(["cdm", "no_sub"])
    monkeypatch.setattr(
        scripted, "make_scripted_extraction_model", lambda: make_model(substructure=next(kinds))
    )
    _run(monkeypatch, tmp_path, prompts="Model_I_cdm,Model_I_no_sub")

    printed = capsys.readouterr().out
    assert all("NOT SUPPORTED" in line for line in _results(printed, "Model_I_cdm"))
    assert all("PASSED" in line for line in _results(printed, "Model_I_no_sub"))
    assert "FAILED" not in printed

    runs = json.loads((tmp_path / "two_stage_eval.json").read_text(encoding="utf-8"))["runs"]
    reason = runs["Model_I_cdm"]["unsupported_reason"]
    assert "asks for 'cdm' substructure" in reason
    assert reason in printed
    assert runs["Model_I_cdm"]["ok"] is False
    assert runs["Model_I_no_sub"]["unsupported_reason"] is None
    assert sorted(p.name for p in tmp_path.glob("*.py")) == ["Model_I_no_sub.generated.py"]


def test_failed_run_is_still_reported_as_failed(monkeypatch, tmp_path, capsys):
    _run(monkeypatch, tmp_path, "--max-extraction-retries", "0")

    printed = capsys.readouterr().out
    assert all("FAILED" in line for line in _results(printed, "Model_I_no_sub"))
    assert "NOT SUPPORTED" not in printed


@pytest.mark.parametrize("prompts, message", [
    (",", "--prompts must contain at least one prompt name"),
    ("Model_I_no_sub,Model_I_no_sub", "duplicate prompt name(s): ['Model_I_no_sub']"),
])
def test_invalid_prompt_lists_fail_before_output(monkeypatch, tmp_path, capsys, prompts, message):
    """Empty and repeated prompt lists do not start agents or create artifacts."""
    out_dir = tmp_path / "output"
    monkeypatch.setattr(sys, "argv", [
        "run_two_stage_eval.py", "--offline", "--out-dir", str(out_dir),
        "--prompts", prompts,
    ])

    assert asyncio.run(script.main()) == 2
    assert not out_dir.exists()
    assert message in capsys.readouterr().err


def _folder_contents(folder: Path) -> dict[str, bytes]:
    return {p.name: p.read_bytes() for p in folder.iterdir()}


@pytest.mark.parametrize("previous", [
    "two_stage_eval.json",
    "var_redshifts_1.generated.py",
    "var_redshifts_1.pass1.REJECTED.py",
])
def test_out_dir_with_a_previous_run_is_refused(monkeypatch, tmp_path, capsys, previous):
    """A folder holding an earlier run's files is refused and left as it was (#1031)."""
    (tmp_path / previous).write_text("from an earlier run\n", encoding="utf-8")
    before = _folder_contents(tmp_path)
    monkeypatch.setattr(sys, "argv", [
        "run_two_stage_eval.py", "--offline", "--out-dir", str(tmp_path),
        "--prompts", "Model_I_no_sub",
    ])

    with pytest.raises(SystemExit) as exc_info:
        asyncio.run(script.main())

    assert exc_info.value.code == 2
    err = capsys.readouterr().err
    assert "--out-dir" in err
    assert previous in err
    assert _folder_contents(tmp_path) == before


def test_out_dir_with_only_other_files_still_works(monkeypatch, tmp_path):
    """Files the script doesn't write don't block a run, and are kept."""
    (tmp_path / "notes.txt").write_text("my notes\n", encoding="utf-8")

    _run(monkeypatch, tmp_path)

    assert (tmp_path / "notes.txt").read_text(encoding="utf-8") == "my notes\n"
    assert (tmp_path / "two_stage_eval.json").exists()
    assert (tmp_path / "Model_I_no_sub.generated.py").exists()


@pytest.mark.parametrize(
    "flag, value, message",
    [
        (
            "--max-extraction-retries",
            "-1",
            "--max-extraction-retries: must be at least 0",
        ),
        (
            "--max-codegen-retries",
            "0",
            "--max-codegen-retries: must be at least 1",
        ),
        (
            "--max-codegen-retries",
            "-1",
            "--max-codegen-retries: must be at least 1",
        ),
        (
            "--timeout",
            "0",
            "--timeout: must be a finite positive number",
        ),
        (
            "--timeout",
            "-1",
            "--timeout: must be a finite positive number",
        ),
        (
            "--timeout",
            "nan",
            "--timeout: must be a finite positive number",
        ),
        (
            "--timeout",
            "inf",
            "--timeout: must be a finite positive number",
        ),
    ],
)
def test_invalid_codegen_settings_fail_before_output(
    monkeypatch, tmp_path, capsys, flag, value, message
):
    """Invalid retry and timeout values do not start agents or create artifacts."""

    class PromptTableReached(Exception):
        pass

    def stop_at_prompt_table():
        raise PromptTableReached

    monkeypatch.setattr(script, "_prompt_table", stop_at_prompt_table)

    out_dir = tmp_path / "output"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "run_two_stage_eval.py",
            "--offline",
            "--out-dir",
            str(out_dir),
            "--prompts",
            "Model_I_no_sub",
            flag,
            value,
        ],
    )

    with pytest.raises(SystemExit) as exc_info:
        asyncio.run(script.main())

    assert exc_info.value.code == 2
    assert not out_dir.exists()
    assert message in capsys.readouterr().err


@pytest.mark.parametrize(
    "flag, value",
    [
        ("--max-extraction-retries", "0"),
        ("--max-codegen-retries", "1"),
        ("--timeout", "0.001"),
    ],
)
def test_valid_codegen_settings_pass_validation(
    monkeypatch, tmp_path, flag, value
):
    """Valid retry and timeout values pass CLI validation."""

    class PromptTableReached(Exception):
        pass

    def stop_after_validation():
        raise PromptTableReached

    monkeypatch.setattr(script, "_prompt_table", stop_after_validation)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "run_two_stage_eval.py",
            "--offline",
            "--out-dir",
            str(tmp_path / "output"),
            "--prompts",
            "Model_I_no_sub",
            flag,
            value,
        ],
    )

    with pytest.raises(PromptTableReached):
        asyncio.run(script.main())

    assert not (tmp_path / "output").exists()


@pytest.mark.parametrize("in_other_repo", [True, False], ids=["other-repo", "no-repo"])
def test_git_rev_is_the_dlens_commit_from_any_folder(monkeypatch, tmp_path, in_other_repo):
    """The saved commit is DLens's, not that of the folder the script starts in (#964)."""
    def git(folder, *args):
        return subprocess.run(["git", "-C", str(folder), *args], capture_output=True,
                              text=True, check=True).stdout.strip()

    if in_other_repo:
        git(tmp_path, "init", "-q")
        git(tmp_path, "-c", "user.name=t", "-c", "user.email=t@t", "-c",
            "commit.gpgsign=false", "commit", "-q", "--allow-empty", "-m", "x")
    monkeypatch.chdir(tmp_path)

    assert script._git_rev() == git(Path(__file__).parent, "rev-parse", "HEAD")


def test_git_rev_is_unknown_when_git_fails(monkeypatch, tmp_path):
    monkeypatch.setenv("GIT_DIR", str(tmp_path / "missing"))

    assert script._git_rev() == "unknown"
