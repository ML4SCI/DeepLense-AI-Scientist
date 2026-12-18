"""Regression tests for the program artifacts ``run_two_stage_eval.py`` saves.

The generated program is written with an explicit UTF-8 encoding and LF newlines, so a
non-ASCII comment does not depend on the platform's code page and the saved ``.py`` matches
the copy inside ``two_stage_eval.json`` byte for byte. See #370; the same fix landed for the
sandboxes in #222 and for ``write_job`` in #215.
"""

from __future__ import annotations

import asyncio
import json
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


def _run(monkeypatch, out_dir: Path) -> None:
    monkeypatch.setattr(sys, "argv", [
        "run_two_stage_eval.py", "--offline", "--out-dir", str(out_dir),
        "--prompts", "Model_I_no_sub",
    ])
    assert asyncio.run(script.main()) == 0


def _prepend_comment(monkeypatch, comment: str) -> None:
    render = scripted.render_offline_program
    monkeypatch.setattr(
        scripted, "render_offline_program", lambda params: comment + render(params)
    )


def _run_with_prompts(monkeypatch, out_dir: Path, prompts: str) -> int:
    monkeypatch.setattr(sys, "argv", [
        "run_two_stage_eval.py", "--offline", "--out-dir", str(out_dir),
        "--prompts", prompts,
    ])
    return asyncio.run(script.main())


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


@pytest.mark.parametrize(
    ("prompts", "needle"),
    [
        pytest.param(",", "at least one", id="empty-list"),
        pytest.param("Model_I_no_sub,Model_I_no_sub", "Model_I_no_sub",
                     id="repeated-name"),
    ],
)
def test_bad_prompts_list_is_rejected_before_out_dir(monkeypatch, tmp_path, capsys,
                                                     prompts, needle):
    """An empty or repeated --prompts list exits 2 and creates no out-dir."""
    out_dir = tmp_path / "out"
    assert _run_with_prompts(monkeypatch, out_dir, prompts) == 2
    assert not out_dir.exists()
    assert needle in capsys.readouterr().err
