from __future__ import annotations

import argparse
import asyncio
import importlib.util
from pathlib import Path
from types import SimpleNamespace

import pytest

from scripts import model_comparison_eval, paper2_eval


_SCRIPT = (
    Path(__file__).resolve().parent.parent
    / "scripts"
    / "run_budget_validity.py"
)


def _load_budget_script():
    spec = importlib.util.spec_from_file_location(
        "run_budget_validity", _SCRIPT
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize(
    ("module", "script_name", "is_async"),
    [
        (model_comparison_eval, "model_comparison_eval.py", True),
        (paper2_eval, "paper2_eval.py", True),
        (_load_budget_script(), "run_budget_validity.py", False),
    ],
)
def test_all_cli_options_have_help_text(
    module, script_name, is_async, monkeypatch, capsys
):
    parsers = []
    original_parser = argparse.ArgumentParser

    class CapturingArgumentParser(original_parser):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            parsers.append(self)

    monkeypatch.setattr(
        module,
        "argparse",
        SimpleNamespace(ArgumentParser=CapturingArgumentParser),
    )
    monkeypatch.setattr("sys.argv", [script_name, "--help"])

    with pytest.raises(SystemExit) as exc:
        if is_async:
            asyncio.run(module.main())
        else:
            module.main()

    assert exc.value.code == 0
    assert len(parsers) == 1

    parser = parsers[0]

    assert parser.description and parser.description.strip()

    options = [
        action
        for action in parser._actions
        if action.option_strings and action.dest != "help"
    ]

    assert options
    assert all(action.help and action.help.strip() for action in options)

    help_output = capsys.readouterr().out

    for action in options:
        for option in action.option_strings:
            assert option in help_output
