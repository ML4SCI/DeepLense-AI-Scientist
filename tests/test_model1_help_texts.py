"""Every flag of the three Model I scripts has a help text (#1337)."""

import argparse
import importlib

import pytest

SCRIPTS = ["prepare_deeplense_dataset", "run_model1_calibration_seeds", "eval_model1_distribution_shift"]


def check_help(parser):
    parser.format_help()
    missing = [flag.dest for flag in parser._actions if not flag.help]
    assert missing == []


@pytest.mark.parametrize("script", SCRIPTS)
def test_help(script, monkeypatch):
    monkeypatch.setattr(argparse.ArgumentParser, "print_help", check_help)
    monkeypatch.setattr("sys.argv", [script, "--help"])
    with pytest.raises(SystemExit) as stopped:
        importlib.import_module(f"scripts.{script}").main()
    assert stopped.value.code == 0
