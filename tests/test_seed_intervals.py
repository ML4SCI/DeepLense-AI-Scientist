"""Tests for the seed-level intervals (``dlens.tools._seed_intervals``) and the
``seed_summary.json`` output of ``scripts/run_multi_seed.py`` (#426, milestone 3).

The hand-computed cases use ``m +/- t * s / sqrt(n)`` with ``t(0.975, 2) = 4.302653``
and ``t(0.975, 4) = 2.776445``. The critical values are checked against a numerical
integration of the Student-t density, so the table needs no SciPy.
"""

from __future__ import annotations

import importlib.util
import json
import math
from pathlib import Path

import pytest

from dlens.tools._seed_intervals import (
    _T975,
    MIN_N_FOR_INTERVAL,
    seed_interval,
    summarize_seeds,
    t_critical_95,
)

NAN = float("nan")
REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPT_PATH = REPO_ROOT / "scripts" / "run_multi_seed.py"


def _t_cdf_upper_half(t: float, df: int, steps: int = 4000) -> float:
    """P(0 < T < t) for Student's t with ``df`` degrees of freedom (Simpson's rule)."""
    log_c = math.lgamma((df + 1) / 2) - math.lgamma(df / 2) - 0.5 * math.log(df * math.pi)

    def pdf(x: float) -> float:
        return math.exp(log_c - (df + 1) / 2 * math.log1p(x * x / df))

    h = t / steps
    total = pdf(0.0) + pdf(t)
    for i in range(1, steps):
        total += (4 if i % 2 else 2) * pdf(i * h)
    return total * h / 3


# --------------------------------------------------------------------------- #
# Critical values
# --------------------------------------------------------------------------- #


def test_table_covers_df_2_to_30():
    assert sorted(_T975) == list(range(2, 31))


@pytest.mark.parametrize("df", list(range(2, 31)) + [31, 40, 60, 120, 1000])
def test_critical_value_matches_t_distribution(df):
    # The upper half of a 95% two-sided interval holds probability 0.475.
    assert _t_cdf_upper_half(t_critical_95(df), df) == pytest.approx(0.475, abs=2e-6)


def test_critical_values_decrease_towards_normal():
    values = [t_critical_95(df) for df in range(2, 200)]
    assert all(a > b for a, b in zip(values, values[1:]))
    assert t_critical_95(10**6) == pytest.approx(1.959964, abs=1e-5)


@pytest.mark.parametrize("df", [0, 1, -3, 2.0, True, None])
def test_critical_value_rejects_bad_df(df):
    with pytest.raises(ValueError, match="df must be"):
        t_critical_95(df)


# --------------------------------------------------------------------------- #
# seed_interval
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("values", [[], [0.8], [0.8, 0.84]])
def test_fewer_than_three_values_give_no_interval(values):
    out = seed_interval(values)
    assert out["n"] == len(values)
    assert out["values"] == values
    assert out["ci95"] is None
    assert out["half_width"] is None
    assert out["t_critical"] is None
    assert MIN_N_FOR_INTERVAL == 3


def test_n1_and_n2_still_report_mean_and_std():
    assert seed_interval([0.8])["mean"] == pytest.approx(0.8)
    assert seed_interval([0.8])["std"] is None
    two = seed_interval([0.8, 0.84])
    assert two["mean"] == pytest.approx(0.82)
    assert two["std"] == pytest.approx(0.02 * math.sqrt(2))


def test_n3_matches_hand_computation():
    # mean 0.82, s = 0.02, half = 4.302653 * 0.02 / sqrt(3) = 0.0496828
    out = seed_interval([0.80, 0.82, 0.84])
    assert out["n"] == 3
    assert out["mean"] == pytest.approx(0.82)
    assert out["std"] == pytest.approx(0.02)
    assert out["t_critical"] == pytest.approx(4.302653)
    assert out["half_width"] == pytest.approx(0.0496828, abs=1e-7)
    assert out["ci95"] == pytest.approx([0.7703172, 0.8696828], abs=1e-7)
    assert out["confidence"] == 0.95


def test_n5_matches_hand_computation():
    # mean 0.74, s = sqrt(0.001) = 0.0316228, half = 2.776445 * 0.0316228 / sqrt(5)
    #   = 0.0392649
    out = seed_interval([0.78, 0.70, 0.74, 0.76, 0.72])
    assert out["n"] == 5
    assert out["mean"] == pytest.approx(0.74)
    assert out["std"] == pytest.approx(math.sqrt(0.001))
    assert out["half_width"] == pytest.approx(0.0392649, abs=1e-7)
    assert out["ci95"] == pytest.approx([0.7007351, 0.7792649], abs=1e-7)
    assert out["values"] == [0.78, 0.70, 0.74, 0.76, 0.72]  # input order kept


def test_constant_values_give_zero_width_interval():
    out = seed_interval([0.9, 0.9, 0.9, 0.9])
    assert out["std"] == 0
    assert out["half_width"] == 0
    assert out["ci95"] == [0.9, 0.9]


def test_missing_values_are_counted_and_excluded():
    out = seed_interval([0.80, None, 0.82, NAN, 0.84, float("inf")])
    assert out["n"] == 3
    assert out["n_missing"] == 3
    assert out["values"] == [0.80, None, 0.82, None, 0.84, None]
    assert out["mean"] == pytest.approx(0.82)
    assert out["ci95"] == pytest.approx([0.7703172, 0.8696828], abs=1e-7)


def test_missing_values_can_drop_below_three():
    out = seed_interval([0.8, None, 0.84])
    assert (out["n"], out["n_missing"], out["ci95"]) == (2, 1, None)


def test_all_missing():
    out = seed_interval([None, NAN])
    assert (out["n"], out["mean"], out["std"], out["ci95"]) == (0, None, None, None)


@pytest.mark.parametrize("bad", ["0.8", True, [0.8]])
def test_non_numbers_are_rejected(bad):
    with pytest.raises(ValueError, match="numbers or None"):
        seed_interval([0.8, bad, 0.9])


def test_result_serialises_as_strict_json():
    json.dumps(seed_interval([0.8, NAN, 0.9, 0.85]), allow_nan=False)


# --------------------------------------------------------------------------- #
# summarize_seeds and the script output
# --------------------------------------------------------------------------- #


def _row(arch, seed, acc, auc=0.9):
    return {"run_id": f"expA_{arch}_seed{seed}", "architecture": arch, "seed": seed,
            "test_accuracy": acc, "test_macro_auc": auc}


def test_summarize_seeds_groups_and_keeps_run_order():
    rows = [_row("cnn", 0, 0.80), _row("cnn", 1, 0.82), _row("cnn", 2, 0.84),
            _row("resnet", 0, 0.70), _row("resnet", 1, 0.72)]
    out = summarize_seeds(rows, ["test_accuracy", "val_accuracy"], group_by="architecture")
    assert list(out) == ["cnn", "resnet"]
    cnn = out["cnn"]["test_accuracy"]
    assert cnn["seeds"] == [0, 1, 2]
    assert cnn["run_ids"] == ["expA_cnn_seed0", "expA_cnn_seed1", "expA_cnn_seed2"]
    assert cnn["ci95"] == pytest.approx([0.7703172, 0.8696828], abs=1e-7)
    assert out["resnet"]["test_accuracy"]["ci95"] is None  # n = 2
    # A key that is absent from every row is all missing, not an error.
    assert out["cnn"]["val_accuracy"]["n_missing"] == 3


def _load_script():
    spec = importlib.util.spec_from_file_location(SCRIPT_PATH.stem, SCRIPT_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_script_seed_summary_from_manifest(tmp_path):
    module = _load_script()
    manifest = {
        "experiment_a": [_row("cnn_medium_s4", s, a) for s, a in [(0, .80), (1, .82), (2, .84)]]
        + [_row("resnet34", s, a) for s, a in [(0, .70), (1, .72), (2, .74)]],
        "experiment_b": [
            {"run_id": "expB_run0_seed0", "architecture": "x", "seed": 0,
             "test_accuracy": 0.81, "test_macro_auc": None},
            {"run_id": "expB_run1_seed1", "architecture": "y", "seed": 1,
             "test_accuracy": 0.83, "test_macro_auc": 0.9},
        ],
    }
    out = module.seed_summary(manifest)
    assert out["method"] == "student_t"
    assert out["min_n_for_interval"] == 3
    assert out["metrics"] == ["test_accuracy", "test_macro_auc", "val_accuracy",
                              "val_macro_auc", "gap"]
    assert list(out["experiment_a"]) == ["cnn_medium_s4", "resnet34"]
    assert out["experiment_a"]["resnet34"]["test_accuracy"]["mean"] == pytest.approx(0.72)
    assert out["experiment_b"]["test_accuracy"]["n"] == 2
    assert out["experiment_b"]["test_accuracy"]["ci95"] is None
    assert out["experiment_b"]["test_macro_auc"]["n_missing"] == 1

    path = tmp_path / "seed_summary.json"
    module.write_json(str(path), out)
    json.loads(path.read_text(), parse_constant=pytest.fail)  # no NaN/Infinity


def test_script_seed_summary_with_skipped_experiments():
    out = _load_script().seed_summary({"experiment_a": [], "experiment_b": []})
    assert out["experiment_a"] == {}
    assert out["experiment_b"]["test_accuracy"]["n"] == 0


def test_experiment_b_counts_pipeline_runs_and_distinct_seeds_without_changing_stats():
    script = _load_script()
    rows = [
        {"run_id": f"expB_run{i}_seed{seed}", "seed": seed,
         "test_accuracy": accuracy, "test_macro_auc": auc}
        for i, (seed, accuracy, auc) in enumerate([
            (1, 0.80, None), (2, 0.84, 0.90), (3, 0.82, 0.91), (1, 0.80, 0.92),
        ])
    ]
    before = summarize_seeds(rows)
    after = script.seed_summary({"experiment_a": [], "experiment_b": rows})["experiment_b"]
    new_fields = {"unit", "n_runs", "n_distinct_seeds"}
    for metric, old in before.items():
        current = after[metric]
        assert {k: v for k, v in current.items() if k not in new_fields} == old
        assert current["unit"] == "pipeline_run"
        assert current["n_runs"] == old["n"]
    assert after["test_accuracy"]["n_runs"] == 4
    assert after["test_accuracy"]["n_distinct_seeds"] == 3
    assert after["test_accuracy"]["mean"] == pytest.approx(0.815)
    assert after["test_macro_auc"]["n_runs"] == 3
    assert after["test_macro_auc"]["n_distinct_seeds"] == 3


def test_experiment_b_duplicate_pipeline_runs_are_individual_observations():
    rows = [
        {"run_id": f"expB_run{i}_seed{seed}", "seed": seed,
         "test_accuracy": value}
        for i, (seed, value) in enumerate([
            (1, 0.80), (2, 0.82), (3, 0.84),
            (1, 0.80), (2, 0.82), (3, 0.84),
        ])
    ]
    result = _load_script().seed_summary(
        {"experiment_a": [], "experiment_b": rows})["experiment_b"]["test_accuracy"]
    old = summarize_seeds(rows)["test_accuracy"]
    assert result["n_runs"] == result["n"] == 6
    assert result["n_distinct_seeds"] == 3
    assert {key: value for key, value in result.items()
            if key not in {"unit", "n_runs", "n_distinct_seeds"}} == old


def test_experiment_b_metadata_is_metric_specific_for_missing_values():
    rows = [
        {"run_id": f"run-{index}", "seed": seed,
         "test_accuracy": accuracy, "test_macro_auc": auc}
        for index, (seed, accuracy, auc) in enumerate([
            (1, 0.80, None), (1, 0.81, 0.90), (1, 0.82, 0.91),
            (2, None, 0.92), (3, NAN, 0.93),
        ])
    ]
    result = _load_script().seed_summary(
        {"experiment_a": [], "experiment_b": rows})["experiment_b"]
    assert result["test_accuracy"]["n_runs"] == 3
    assert result["test_accuracy"]["n_distinct_seeds"] == 1
    assert result["test_macro_auc"]["n_runs"] == 4
    assert result["test_macro_auc"]["n_distinct_seeds"] == 3


def test_experiment_a_summary_remains_unchanged():
    rows = [_row("cnn", 0, 0.80), _row("cnn", 1, 0.82), _row("cnn", 2, 0.84)]
    actual = _load_script().seed_summary(
        {"experiment_a": rows, "experiment_b": []})["experiment_a"]
    assert actual == summarize_seeds(rows, group_by="architecture")


@pytest.mark.parametrize(
    "rows,expected_note",
    [
        ([{"seed": 7}, {"seed": 7}], True),
        ([{"seed": 7}, {"seed": 8}], False),
        ([], False),
    ],
    ids=["repeated", "distinct", "empty"],
)
def test_experiment_b_note_only_mentions_repeated_seeds(rows, expected_note, capsys):
    _load_script()._note_repeated_experiment_b_seeds(rows)
    output = capsys.readouterr().out
    assert ("repeats training seeds" in output) is expected_note
