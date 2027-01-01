"""Every flag of the three search and tuning scripts explains itself in --help.

#1404: `--help` printed the names of 20 flags with no word about what they do, so
the only way to find out was to read the code, and a wrong guess costs a real run.
These tests fail if a help text is taken out again, if a default stops being shown,
or if `--help` stops working.
"""

from __future__ import annotations

import argparse
import asyncio
import importlib.util
import subprocess
import sys
from pathlib import Path

import pytest

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
SEARCH_SCRIPTS = ("run_ai_scientist.py", "run_experiment_loop.py", "compare_planners.py")

#: The flags whose default the help text has to show. `--refine-variants` has a
#: default too, but nothing reads it, so its help deliberately leaves it out.
DEFAULTS_SHOWN = {
    "run_ai_scientist.py": (
        "--train-dir", "--val-dir", "--classes", "--num-candidates", "--top-k",
        "--candidate-epochs", "--tune-iterations",
    ),
    "run_experiment_loop.py": ("--val-dir", "--classes", "--strategy", "--max-iterations"),
    "compare_planners.py": ("--train-dir", "--val-dir", "--classes", "--seeds"),
}


def _load(script: str):
    """Import one script by path; ``scripts/`` is not a package."""
    path = SCRIPTS / script
    spec = importlib.util.spec_from_file_location(f"_help_texts_{path.stem}", path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def parser_of(script: str) -> argparse.ArgumentParser:
    """The parser the script builds in ``main()``, captured before it parses argv."""
    module = _load(script)
    captured: dict[str, argparse.ArgumentParser] = {}
    original = argparse.ArgumentParser.parse_args

    def capture(self, *_args, **_kwargs):
        captured["parser"] = self
        raise SystemExit(0)

    argparse.ArgumentParser.parse_args = capture
    try:
        sys.argv = [script]
        with pytest.raises(SystemExit):
            asyncio.run(module.main())
    finally:
        argparse.ArgumentParser.parse_args = original
    return captured["parser"]


def _help_texts(script: str) -> dict[str, str]:
    return {
        action.option_strings[0]: action.help or ""
        for action in parser_of(script)._actions
        if action.option_strings
    }


@pytest.mark.parametrize("script", SEARCH_SCRIPTS)
def test_every_flag_has_a_help_text(script):
    missing = [flag for flag, text in _help_texts(script).items() if not text.strip()]
    assert missing == []


@pytest.mark.parametrize("script", SEARCH_SCRIPTS)
def test_the_flags_with_a_default_show_it(script):
    texts = _help_texts(script)
    missing = [flag for flag in DEFAULTS_SHOWN[script] if "(default:" not in texts[flag]]
    assert missing == []


def test_the_unused_flag_does_not_advertise_its_default():
    assert "(default:" not in _help_texts("run_ai_scientist.py")["--refine-variants"]


@pytest.mark.parametrize("script", SEARCH_SCRIPTS)
def test_help_ends_without_an_error(script):
    result = subprocess.run(
        [sys.executable, str(SCRIPTS / script), "--help"],
        capture_output=True, text=True, timeout=300, check=False,
    )
    assert result.returncode == 0, result.stderr
    assert "usage:" in result.stdout
