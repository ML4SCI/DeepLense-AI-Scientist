import json
import math

import numpy as np
import pytest

from dlens.tools._seed_intervals import SEED_METRICS, seed_interval, summarize_seeds
from scripts import run_multi_seed


def _row(architecture, seed, metric_values):
    row = {
        "run_id": f"expA_{architecture}_seed{seed}",
        "architecture": architecture,
        "seed": seed,
    }
    row.update(metric_values)
    return row


def _summary(rows, experiment_b=None):
    return run_multi_seed.seed_summary(
        {
            "experiment_a": rows,
            "experiment_b": experiment_b or [],
        }
    )


def test_correct_paired_differences_and_seed_interval():
    candidate = [
        _row("cnn_medium_s4", 33, {"test_accuracy": 0.88}),
        _row("cnn_medium_s4", 11, {"test_accuracy": 0.90}),
        _row("cnn_medium_s4", 22, {"test_accuracy": 0.85}),
    ]
    baseline = [
        _row("resnet34", 22, {"test_accuracy": 0.75}),
        _row("resnet34", 33, {"test_accuracy": 0.83}),
        _row("resnet34", 11, {"test_accuracy": 0.80}),
    ]

    paired = _summary(candidate + baseline)["experiment_a_paired"]
    metric = paired["metrics"]["test_accuracy"]
    expected_differences = [0.10, 0.10, 0.05]

    assert paired["candidate"] == "cnn_medium_s4"
    assert paired["baseline"] == "resnet34"
    assert paired["difference"] == "cnn_medium_s4 - resnet34"
    assert metric["included_seeds"] == [11, 22, 33]
    assert list(metric["differences"]) == ["11", "22", "33"]
    assert metric["differences"] == pytest.approx(
        {
            "11": expected_differences[0],
            "22": expected_differences[1],
            "33": expected_differences[2],
        }
    )
    assert metric["n"] == 3
    assert metric["mean"] == pytest.approx(0.08333333333333333)
    assert metric["ci95"] == pytest.approx(seed_interval(expected_differences)["ci95"])
    assert paired["missing_arm_seeds"] == []


def test_missing_candidate_arm_is_reported():
    rows = [
        _row("resnet34", 44, {"test_accuracy": 0.80}),
    ]

    paired = _summary(rows)["experiment_a_paired"]

    assert paired["missing_arm_seeds"] == [
        {
            "seed": 44,
            "missing_architecture": "cnn_medium_s4",
            "reason": "cnn_medium_s4 missing or unsuccessful",
        }
    ]
    assert paired["metrics"]["test_accuracy"]["included_seeds"] == []


def test_missing_baseline_arm_is_reported():
    rows = [
        _row("cnn_medium_s4", 55, {"test_accuracy": 0.90}),
    ]

    paired = _summary(rows)["experiment_a_paired"]

    assert paired["missing_arm_seeds"] == [
        {
            "seed": 55,
            "missing_architecture": "resnet34",
            "reason": "resnet34 missing or unsuccessful",
        }
    ]
    assert paired["metrics"]["test_accuracy"]["included_seeds"] == []


def test_invalid_metric_values_are_excluded_and_json_is_strict():
    rows = [
        _row("cnn_medium_s4", 1, {"test_accuracy": None}),
        _row("resnet34", 1, {"test_accuracy": 0.80}),
        _row("cnn_medium_s4", 2, {"test_accuracy": 0.90}),
        _row("resnet34", 2, {"test_accuracy": math.nan}),
        _row("cnn_medium_s4", 3, {"test_accuracy": math.inf}),
        _row("resnet34", 3, {"test_accuracy": 0.80}),
        _row("cnn_medium_s4", 4, {"test_accuracy": 0.88}),
        _row("resnet34", 4, {"test_accuracy": 0.83}),
        _row("cnn_medium_s4", 5, {"test_accuracy": 0.88}),
        _row("resnet34", 5, {"test_accuracy": -math.inf}),
    ]

    paired = _summary(rows)["experiment_a_paired"]
    metric = paired["metrics"]["test_accuracy"]

    assert metric["included_seeds"] == [4]
    assert metric["differences"] == {"4": pytest.approx(0.05)}
    assert metric["excluded_seeds"] == [
        {"seed": 1, "reason": "candidate metric missing or non-finite"},
        {"seed": 2, "reason": "baseline metric missing or non-finite"},
        {"seed": 3, "reason": "candidate metric missing or non-finite"},
        {"seed": 5, "reason": "baseline metric missing or non-finite"},
    ]
    json.dumps(paired, allow_nan=False)


@pytest.mark.parametrize("pair_count", [0, 1, 2])
def test_fewer_than_three_pairs_report_available_data_without_interval(pair_count):
    rows = []
    for seed in range(pair_count):
        rows.extend(
            [
                _row("cnn_medium_s4", seed, {"test_accuracy": 0.90}),
                _row("resnet34", seed, {"test_accuracy": 0.80}),
            ]
        )

    metric = _summary(rows)["experiment_a_paired"]["metrics"]["test_accuracy"]
    expected = seed_interval([0.10] * pair_count)

    assert metric["n"] == pair_count
    assert metric["included_seeds"] == list(range(pair_count))
    assert metric["mean"] == pytest.approx(expected["mean"])
    assert metric["ci95"] is None
    assert len(metric["differences"]) == pair_count


def test_duplicate_architecture_seed_records_are_not_paired():
    rows = [
        _row("cnn_medium_s4", 1, {"test_accuracy": 0.90}),
        _row("cnn_medium_s4", 1, {"test_accuracy": 0.91}),
        _row("resnet34", 1, {"test_accuracy": 0.80}),
        _row("cnn_medium_s4", 2, {"test_accuracy": 0.88}),
        _row("resnet34", 2, {"test_accuracy": 0.83}),
    ]

    paired = _summary(rows)["experiment_a_paired"]
    metric = paired["metrics"]["test_accuracy"]

    assert metric["included_seeds"] == [2]
    assert metric["excluded_seeds"] == [
        {
            "seed": 1,
            "reason": "duplicate candidate records",
        }
    ]
    assert paired["duplicate_arm_seeds"] == [
        {
            "seed": 1,
            "architectures": ["cnn_medium_s4"],
            "reason": "duplicate architecture/seed records; excluded",
        }
    ]


def test_malformed_records_are_counted_and_do_not_crash():
    rows = [
        None,
        "not a record",
        [],
        {},
        {"architecture": None, "seed": None},
        {"architecture": None, "seed": 1},
        {"architecture": "unknown_architecture", "seed": 1},
        {"architecture": "cnn_medium_s4", "seed": None},
        {"architecture": "resnet34", "seed": "11"},
        {"architecture": "cnn_medium_s4", "seed": 11.0},
        {"architecture": "resnet34", "seed": True},
        {"architecture": "cnn_medium_s4", "seed": -1},
        _row("cnn_medium_s4", 1, {"test_accuracy": 0.90}),
        _row("resnet34", 1, {"test_accuracy": 0.80}),
    ]

    paired = run_multi_seed._experiment_a_paired_summary(rows)

    assert paired["malformed_seed_record_count"] == 12
    assert paired["metrics"]["test_accuracy"]["included_seeds"] == [1]
    assert paired["missing_arm_seeds"] == []
    json.dumps(paired, allow_nan=False)


@pytest.mark.parametrize(
    "seed",
    [0, 1, 2**64, np.int64(7)],
)
def test_supported_non_negative_integer_seed_boundaries(seed):
    rows = [
        _row("cnn_medium_s4", seed, {"test_accuracy": 0.90}),
        _row("resnet34", seed, {"test_accuracy": 0.80}),
    ]

    paired = _summary(rows)["experiment_a_paired"]
    metric = paired["metrics"]["test_accuracy"]
    expected_seed = int(seed)

    assert paired["malformed_seed_record_count"] == 0
    assert metric["included_seeds"] == [expected_seed]
    assert metric["differences"] == {str(expected_seed): pytest.approx(0.10)}


@pytest.mark.parametrize("seed", [-1, True, False, 1.0, "1", None])
def test_invalid_seed_types_and_negative_values_are_malformed(seed):
    rows = [
        _row("cnn_medium_s4", seed, {"test_accuracy": 0.90}),
        _row("resnet34", seed, {"test_accuracy": 0.80}),
    ]

    paired = _summary(rows)["experiment_a_paired"]

    assert paired["malformed_seed_record_count"] == 2
    assert paired["metrics"]["test_accuracy"]["included_seeds"] == []


def test_existing_summary_fields_and_architecture_summary_are_preserved():
    rows = [
        _row("cnn_medium_s4", 0, {"test_accuracy": 0.80}),
        _row("cnn_medium_s4", 1, {"test_accuracy": 0.82}),
        _row("resnet34", 0, {"test_accuracy": 0.70}),
        _row("resnet34", 1, {"test_accuracy": 0.72}),
    ]
    experiment_b = [
        {
            "run_id": "expB_run0_seed1",
            "architecture": "x",
            "seed": 1,
            "test_accuracy": 0.81,
            "test_macro_auc": None,
            "val_accuracy": 0.79,
            "val_macro_auc": 0.88,
            "gap": 0.02,
        },
        {
            "run_id": "expB_run1_seed1",
            "architecture": "y",
            "seed": 1,
            "test_accuracy": 0.83,
            "test_macro_auc": 0.91,
            "val_accuracy": 0.80,
            "val_macro_auc": 0.92,
            "gap": 0.03,
        },
    ]

    summary = _summary(rows, experiment_b)
    original_experiment_b = summarize_seeds(experiment_b)

    assert summary["method"] == "student_t"
    assert summary["confidence"] == 0.95
    assert summary["min_n_for_interval"] == 3
    assert summary["metrics"] == list(SEED_METRICS)
    assert summary["experiment_a"] == summarize_seeds(
        rows,
        group_by="architecture",
    )
    for metric, original in original_experiment_b.items():
        actual = summary["experiment_b"][metric]
        expected_unit_fields = {
            "unit": "pipeline_run",
            "n_runs": sum(
                value is not None for value in (row.get(metric) for row in experiment_b)
            ),
            "n_distinct_seeds": len(
                {row["seed"] for row in experiment_b if row.get(metric) is not None}
            ),
        }
        assert {
            key: value
            for key, value in actual.items()
            if key not in expected_unit_fields
        } == original
        assert {
            key: actual[key] for key in expected_unit_fields
        } == expected_unit_fields


def _changed_row(architecture, seed, best_architecture):
    row = _row(architecture, seed, {"test_accuracy": 0.8})
    row["architecture_changed"] = True
    row["best_architecture"] = best_architecture
    return row


def test_switched_run_is_listed_and_other_keys_unchanged():
    rows = [
        _row("cnn_medium_s4", 0, {"test_accuracy": 0.9}),
        _changed_row("resnet34", 0, "resnet18"),
    ]
    summary = _summary(rows)
    assert summary["experiment_a_architecture_changed"] == [
        {
            "run_id": "expA_resnet34_seed0",
            "architecture": "resnet34",
            "seed": 0,
            "best_architecture": "resnet18",
        }
    ]
    without = dict(summary)
    del without["experiment_a_architecture_changed"]
    plain_rows = [
        _row("cnn_medium_s4", 0, {"test_accuracy": 0.9}),
        _row("resnet34", 0, {"test_accuracy": 0.8}),
    ]
    assert without == _summary(plain_rows)


def test_family_only_switch_with_same_name_is_listed():
    rows = [_changed_row("resnet34", 1, "resnet34")]
    summary = _summary(rows)
    assert summary["experiment_a_architecture_changed"] == [
        {
            "run_id": "expA_resnet34_seed1",
            "architecture": "resnet34",
            "seed": 1,
            "best_architecture": "resnet34",
        }
    ]


def test_no_switch_means_no_changed_key():
    rows = [
        _row("cnn_medium_s4", 0, {"test_accuracy": 0.9}),
        _row("resnet34", 0, {"test_accuracy": 0.8}),
    ]
    for row in rows:
        row["architecture_changed"] = False
        row["best_architecture"] = row["architecture"]
    assert "experiment_a_architecture_changed" not in _summary(rows)


def test_old_row_without_architecture_changed_works():
    rows = [_row("resnet34", 0, {"test_accuracy": 0.8})]
    assert "architecture_changed" not in rows[0]
    assert "experiment_a_architecture_changed" not in _summary(rows)
