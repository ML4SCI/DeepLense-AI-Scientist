"""Offline checks that scripts/run_judge_reliability.py keeps its E2 numbers.

The script's ``kendall_tau`` now delegates to the shared tau-b helper. These tests
read the published E2 artifact without changing it.
"""

from __future__ import annotations

import asyncio
import itertools
import json
import math
import random
import statistics
from pathlib import Path
from types import SimpleNamespace

import pytest

import dlens.agents._architecture_search as search_module
import dlens.agents._models as models_module
import scripts.run_judge_reliability as script
from scripts.run_judge_reliability import clean_ranking, kendall_tau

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


# (raw judge output, the ranking ArchitectureSearch.search() would act on), 10 candidates
CLEANING_CASES = {
    "repeat": ([3, 1, 3, 0, 2, 4, 5, 6, 7, 8, 9], [3, 1, 0, 2, 4, 5, 6, 7, 8, 9]),
    "gap": ([0, 1, 3, 4, 5, 6, 7, 8, 9], [0, 1, 3, 4, 5, 6, 7, 8, 9, 2]),
    "short": ([5, 12, -1, 2], [5, 2, 0, 1, 3, 4, 6, 7, 8, 9]),
}


@pytest.mark.parametrize("raw, expected", CLEANING_CASES.values(), ids=CLEANING_CASES)
def test_clean_ranking_matches_the_search(raw, expected):
    assert clean_ranking(raw, 10) == expected


@pytest.mark.parametrize("raw, expected", CLEANING_CASES.values(), ids=CLEANING_CASES)
def test_summary_uses_the_cleaned_rankings(monkeypatch, tmp_path, raw, expected):
    """Trial 1 is the raw output, trial 2 the same ranking already clean: the search
    would act on the same ranking both times, so the summary must say they agree."""
    outputs = iter([raw, expected])

    class _StubJudge:
        def __init__(self, **kwargs):
            pass

        async def arun(self, prompt):
            return SimpleNamespace(output=SimpleNamespace(ranking=next(outputs), reasoning=""))

    monkeypatch.setattr(search_module, "ArchitectureJudge", _StubJudge)
    monkeypatch.setattr(models_module, "OpenAIModel", lambda **kwargs: None)
    names = [f"cnn_{i}" for i in range(10)]
    source = tmp_path / "metrics.json"
    source.write_text(json.dumps({
        "candidates": [{"name": n, "family": "cnn", "depths": [1, 1], "widths": [8, 8 + i]}
                       for i, n in enumerate(names)],
        "judge_ranking": [],
    }))
    out = tmp_path / "e2.json"
    monkeypatch.setattr("sys.argv", [
        "run_judge_reliability.py", "--out", str(out), "--trials", "2", "--source", str(source),
    ])

    assert asyncio.run(script.main()) == 0
    result = json.loads(out.read_text())
    assert [r["ranking"] for r in result["runs"]] == [expected, expected]
    assert result["runs"][0]["raw_ranking"] == raw
    summary = result["summary"]
    assert summary["kendall_tau_mean"] == 1.0
    assert summary["identical_rankings"] == 1
    assert summary["top_k_frequency"] == {names[i]: "2/2" for i in expected[:4]}
