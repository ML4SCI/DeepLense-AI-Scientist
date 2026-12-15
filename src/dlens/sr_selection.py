"""Predeclared validation policy for super resolution experiments."""

from __future__ import annotations

from math import isfinite

from dlens.sr_metrics import METRICS


def passes_baseline(run: dict, baseline: dict) -> bool:
    return all(isfinite(float(run[key])) and float(run[key]) > float(baseline[key])
               for key in METRICS)


def _ranking(runs: list[dict]) -> tuple[list[dict], list[dict[str, int]]]:
    """Rank runs by position, so two runs that share an ID keep their own ranks."""
    ranks: list[dict[str, int]] = [{} for _ in runs]
    for metric in METRICS:
        previous = None
        rank = 0
        order = sorted(range(len(runs)), key=lambda index: -float(runs[index][metric]))
        for position, index in enumerate(order, start=1):
            value = float(runs[index][metric])
            if value != previous:
                rank = position
                previous = value
            ranks[index][metric] = rank
    order = sorted(range(len(runs)), key=lambda index: (
        sum(ranks[index].values()), int(runs[index]["parameters"]), str(runs[index]["id"]),
    ))
    return [runs[index] for index in order], ranks


def _eligible(runs: list[dict], baseline: dict) -> list[dict]:
    for key in METRICS:
        if not isfinite(float(baseline[key])):
            raise ValueError(f"baseline {key} must be finite")
    return [run for run in runs if passes_baseline(run, baseline)]


def rank_runs(runs: list[dict], baseline: dict) -> list[dict]:
    """Rank models that beat both validation metrics, with size breaking ties."""
    return _ranking(_eligible(runs, baseline))[0]


def rank_with_fallback(runs: list[dict], baseline: dict) -> list[dict]:
    """List eligible models first, then the remaining finite results for exploration."""
    eligible = rank_runs(runs, baseline)
    finite = [run for run in runs if all(isfinite(float(run[key])) for key in METRICS)]
    return eligible + [run for run in _ranking(finite)[0] if not passes_baseline(run, baseline)]


def ranking_details(runs: list[dict], baseline: dict) -> list[dict]:
    """Return auditable metric ranks and baseline checks in input order."""
    _, ranks = _ranking(_eligible(runs, baseline))
    eligible_ranks = iter(ranks)
    details = []
    for run in runs:
        passed = passes_baseline(run, baseline)
        metric_ranks = next(eligible_ranks) if passed else {}
        details.append({"id": run["id"], "passes_baseline": passed,
                        "metric_ranks": metric_ranks,
                        "rank_sum": sum(metric_ranks.values()) if passed else None})
    return details
