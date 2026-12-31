import argparse
import asyncio
import importlib
import inspect
import subprocess
import sys
from unittest.mock import patch

import pytest

SCRIPTS = ["run_budget_validity", "paper2_eval", "model_comparison_eval"]


class Stop(Exception):
    """The script has set up its flags: stop here, before it does any work."""


def parser_of(script):
    """Start the script's main(), and return the parser with all its flags."""
    found = []

    def stop(parser, *args, **kwargs):
        found.append(parser)
        raise Stop

    module = importlib.import_module(f"scripts.{script}")
    with patch.object(argparse.ArgumentParser, "parse_args", stop):
        try:
            result = module.main()
            if inspect.iscoroutine(result):
                asyncio.run(result)
        except Stop:
            pass
    return found[0]


@pytest.mark.parametrize("script", SCRIPTS)
def test_every_flag_has_help_text(script):
    parser = parser_of(script)
    flags = [a for a in parser._actions if a.dest != "help"]
    missing = [a.option_strings[0] for a in flags if not a.help]
    assert not missing, f"{script}.py: flags without help text: {missing}"


@pytest.mark.parametrize("script", SCRIPTS)
def test_every_parser_has_description(script):
    parser = parser_of(script)
    assert parser.description, f"{script}.py: parser has no description"


@pytest.mark.parametrize("script", SCRIPTS)
def test_help_runs_without_error(script):
    result = subprocess.run(
        [sys.executable, f"scripts/{script}.py", "--help"],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr