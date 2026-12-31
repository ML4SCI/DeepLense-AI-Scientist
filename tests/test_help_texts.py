"""Offline tests ensuring evaluation scripts document all CLI flags (#1269)."""

from __future__ import annotations

import argparse
import asyncio
import importlib
import inspect
from unittest.mock import patch

import pytest

SCRIPTS = ["run_budget_validity", "paper2_eval", "model_comparison_eval"]


class _Stop(Exception):
    """Raised right after a script configures its ArgumentParser."""


def _parser_of(script: str) -> argparse.ArgumentParser:
    """Invoke ``script.main()`` and return the configured parser before work runs."""
    found: list[argparse.ArgumentParser] = []

    def stop(parser: argparse.ArgumentParser, *args: object, **kwargs: object) -> None:
        found.append(parser)
        raise _Stop

    module = importlib.import_module(f"scripts.{script}")
    with patch.object(argparse.ArgumentParser, "parse_args", stop):
        try:
            result = module.main()
            if inspect.iscoroutine(result):
                asyncio.run(result)
        except _Stop:
            pass
    return found[0]


@pytest.mark.parametrize("script", SCRIPTS)
def test_parser_has_description(script: str) -> None:
    parser = _parser_of(script)
    assert parser.description and parser.description.strip()


@pytest.mark.parametrize("script", SCRIPTS)
def test_every_flag_has_help_text(script: str) -> None:
    parser = _parser_of(script)
    flags = [action for action in parser._actions if action.dest != "help"]
    missing = [
        action.option_strings[0]
        for action in flags
        if not action.help or not action.help.strip()
    ]
    assert not missing, f"{script}.py is missing help text for: {', '.join(missing)}"


@pytest.mark.parametrize("script", SCRIPTS)
def test_help_renders_and_shows_defaults(script: str, capsys: pytest.CaptureFixture[str]) -> None:
    parser = _parser_of(script)
    with pytest.raises(SystemExit) as exc_info:
        parser.parse_args(["--help"])
    assert exc_info.value.code == 0

    output = capsys.readouterr().out
    assert parser.description in output
    for action in parser._actions:
        if action.dest == "help":
            continue
        assert action.option_strings[0] in output
        if not action.required and action.default is not None:
            assert str(action.default) in output, (
                f"{script}.py --help does not show default {action.default!r} "
                f"for {action.option_strings[0]}"
            )
