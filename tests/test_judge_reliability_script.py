"""Offline checks that scripts/run_judge_reliability.py keeps its E2 numbers.

The script's ``kendall_tau`` now delegates to the shared tau-b helper. These tests
read the published E2 artifact without changing it.
"""

from __future__ import annotations

import itertools
import json
import math
import random
import statistics
from pathlib import Path

import pytest

from scripts.run_judge_reliability import kendall_tau

E2_ARTIFACT = Path(__file__).resolve().parents[1] / "docs" / "agent_reliability" / "e2_judge.json"


def _old_tau(a: list[int], b: list[int]) -> float:
    """The hand-written implementation the script used before (tau-a, no tie handling)."""
    items = sorted(set(a) & set(b))
    ra = {v: i for i, v in enumerate(a)}
    rb = {v: i for i, v in enumerate(b)}
    c = d = 0
    for x, y in itertools.combinations(items, 2):
        s = (ra[x] - ra[y]) * (rb[x] - rb[y])
        c += s > 0
        d += s < 0
    n = len(items)
    return (c - d) / (0.5 * n * (n - 1)) if n > 1 else float("nan")


def test_kendall_tau_known_orderings():
    assert kendall_tau([0, 1, 2, 3], [0, 1, 2, 3]) == 1.0
    assert kendall_tau([0, 1, 2, 3], [3, 2, 1, 0]) == -1.0
    assert kendall_tau([0, 1, 2], [0, 2, 1]) == pytest.approx(1 / 3)
    assert math.isnan(kendall_tau([0], [0]))
    assert math.isnan(kendall_tau([], []))


def test_kendall_tau_matches_the_previous_implementation():
    rng = random.Random(0)
    for _ in range(300):
        n = rng.randint(1, 10)
        a, b = list(range(n)), list(range(n))
        rng.shuffle(a)
        rng.shuffle(b)
        assert kendall_tau(a, b) == pytest.approx(_old_tau(a, b), abs=1e-12, nan_ok=True)
    # orderings of overlapping but different item sets compare the shared items only
    assert kendall_tau([0, 1, 2, 3], [9, 3, 1, 8]) == pytest.approx(_old_tau([0, 1, 2, 3], [9, 3, 1, 8]))


def test_published_e2_summary_is_reproduced_from_the_recorded_rankings():
    artifact = json.loads(E2_ARTIFACT.read_text())
    rankings = [r["ranking"] for r in artifact["runs"] if "ranking" in r]
    taus = [kendall_tau(a, b) for a, b in itertools.combinations(rankings, 2)]
    summary = artifact["summary"]
    assert len(rankings) == summary["n_rankings"] == 20
    assert len(taus) == summary["n_pairs"] == 190
    assert round(statistics.mean(taus), 4) == summary["kendall_tau_mean"] == 0.927
    assert round(min(taus), 4) == summary["kendall_tau_min"]
    assert round(max(taus), 4) == summary["kendall_tau_max"]
    assert round(statistics.stdev(taus), 4) == summary["kendall_tau_stdev"]
    old = [_old_tau(a, b) for a, b in itertools.combinations(rankings, 2)]
    assert taus == pytest.approx(old, abs=1e-12)
