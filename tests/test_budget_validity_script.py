"""run_budget_validity reports Kendall's tau-b, not the tie-blind local version."""

from __future__ import annotations

import importlib.util
import math
from pathlib import Path

import pytest

from dlens.tools._rank_validity import kendall_tau_b

_SCRIPT = Path(__file__).resolve().parent.parent / "scripts" / "run_budget_validity.py"


def _load_script():
    spec = importlib.util.spec_from_file_location("run_budget_validity", _SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_script_uses_the_library_tau_b():
    module = _load_script()
    assert module.kendall_tau_b is kendall_tau_b
    assert not hasattr(module, "kendall_tau")  # the tie-blind local copy is gone


def test_tied_accuracies_give_tau_b_not_tau_a():
    # Two candidates tie on short-budget accuracy; the old local function gave 0.8333.
    short = [0.9, 0.9, 0.8, 0.7]
    full = [0.95, 0.90, 0.85, 0.70]
    module = _load_script()
    assert round(module.kendall_tau_b(short, full), 4) == pytest.approx(0.9129, abs=1e-4)


def test_without_ties_the_value_is_unchanged():
    module = _load_script()
    assert module.kendall_tau_b([0.9, 0.8, 0.7], [0.1, 0.2, 0.3]) == -1.0


def test_length_mismatch_raises_value_error():
    module = _load_script()
    with pytest.raises(ValueError):
        module.kendall_tau_b([0.9, 0.8, 0.7], [0.1, 0.2])  # was IndexError
    with pytest.raises(ValueError):
        module.kendall_tau_b([0.9, 0.8], [0.1, 0.2, 0.3])  # was silently truncated


def test_constant_input_is_nan():
    module = _load_script()
    assert math.isnan(module.kendall_tau_b([0.5, 0.5, 0.5], [0.1, 0.2, 0.3]))