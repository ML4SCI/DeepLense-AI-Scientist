"""Seed-level summaries for multi-seed runs: mean, per-seed values, Student-t interval.

Standard library only. For each metric, the values from ``n`` independent seeds give
the sample mean ``m`` and sample standard deviation ``s`` (``n - 1`` in the
denominator). The two-sided 95% interval for the mean is

    m +/- t(0.975, n - 1) * s / sqrt(n)

It assumes the seed values are independent draws from a roughly normal distribution,
and it covers seed-to-seed variation only, not the finite test set. With fewer than
:data:`MIN_N_FOR_INTERVAL` values no interval is given: the mean and the values are
still reported, together with ``n``.

``paired_bootstrap_ci`` in :mod:`dlens.tools._rank_validity` is not used here. It
resamples candidates to put an interval on a rank correlation, and a bootstrap over
two to five seeds is unreliable.

Critical values: SciPy is not a project dependency, so ``t(0.975, df)`` comes from a
table for ``df`` 2 to 30 (SciPy's ``t.ppf(0.975, df)`` rounded to 6 decimals) and,
above 30, from the Cornish-Fisher expansion around the normal quantile, which is
within 1e-5 there. The tests check both against a numerical integration of the t
density.

Missing values: ``None``, ``nan`` and ``inf`` count as missing, as in
:func:`dlens.tools._rank_validity.evaluate_ranking`. They stay in ``values`` (as
``None``), are counted in ``n_missing`` and are left out of ``n`` and the statistics.
"""

from __future__ import annotations

import math
import statistics
from collections.abc import Mapping, Sequence
from typing import Any, Optional

#: Fewer finite values than this give no interval.
MIN_N_FOR_INTERVAL = 3

#: Metrics summarised from the rows of ``manifest.json`` in ``run_multi_seed.py``.
SEED_METRICS = ("test_accuracy", "test_macro_auc", "val_accuracy", "val_macro_auc", "gap")

# t(0.975, df): two-sided 95% critical values of Student's t, df = 2..30.
_T975 = {
    2: 4.302653, 3: 3.182446, 4: 2.776445, 5: 2.570582, 6: 2.446912,
    7: 2.364624, 8: 2.306004, 9: 2.262157, 10: 2.228139, 11: 2.200985,
    12: 2.178813, 13: 2.160369, 14: 2.144787, 15: 2.131450, 16: 2.119905,
    17: 2.109816, 18: 2.100922, 19: 2.093024, 20: 2.085963, 21: 2.079614,
    22: 2.073873, 23: 2.068658, 24: 2.063899, 25: 2.059539, 26: 2.055529,
    27: 2.051831, 28: 2.048407, 29: 2.045230, 30: 2.042272,
}
_Z975 = 1.959963984540054  # standard normal 0.975 quantile


def _finite(v: Any) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


def t_critical_95(df: int) -> float:
    """Two-sided 95% critical value ``t(0.975, df)`` for ``df >= 2``."""
    if not isinstance(df, int) or isinstance(df, bool) or df < 2:
        raise ValueError(f"df must be an integer >= 2, got {df!r}")
    if df in _T975:
        return _T975[df]
    z = _Z975
    g1 = (z**3 + z) / 4
    g2 = (5 * z**5 + 16 * z**3 + 3 * z) / 96
    g3 = (3 * z**7 + 19 * z**5 + 17 * z**3 - 15 * z) / 384
    return z + g1 / df + g2 / df**2 + g3 / df**3


def _normalize_values(values: Sequence[Any]) -> list[float | None]:
    for v in values:
        if v is not None and (not isinstance(v, (int, float)) or isinstance(v, bool)):
            raise ValueError(f"values must be numbers or None, got {v!r}")
    return [float(v) if _finite(v) else None for v in values]


def seed_interval(values: Sequence[Any]) -> dict[str, Any]:
    """Summarise one metric over seeds: mean, values, ``n`` and a 95% t interval.

    Returns a dict with ``n`` (finite values), ``n_missing``, ``values`` (input order,
    missing as ``None``), ``mean``, ``std`` (sample, ``n - 1``), ``t_critical``,
    ``half_width``, ``ci95`` (``[lo, hi]``) and ``confidence`` (0.95). ``mean`` is
    ``None`` when ``n == 0``; ``std`` is ``None`` when ``n < 2``; the interval fields
    are ``None`` when ``n < MIN_N_FOR_INTERVAL``. Constant values give a zero-width
    interval.
    """
    kept = _normalize_values(values)
    finite = [v for v in kept if v is not None]
    n = len(finite)
    mean = statistics.fmean(finite) if n else None
    std = statistics.stdev(finite) if n >= 2 else None
    t_crit = half = ci = None
    if n >= MIN_N_FOR_INTERVAL and mean is not None and std is not None:
        t_crit = t_critical_95(n - 1)
        half = t_crit * std / math.sqrt(n)
        ci = [mean - half, mean + half]
    return {
        "n": n,
        "n_missing": len(kept) - n,
        "values": kept,
        "mean": mean,
        "std": std,
        "t_critical": t_crit,
        "half_width": half,
        "ci95": ci,
        "confidence": 0.95,
    }


def summarize_seeds(
    rows: Sequence[Mapping[str, Any]],
    metrics: Sequence[str] = SEED_METRICS,
    *,
    group_by: Optional[str] = None,
) -> dict[str, Any]:
    """Apply :func:`seed_interval` to each metric of ``rows``, optionally per group.

    ``rows`` are flat run records (the ``experiment_a`` / ``experiment_b`` entries of
    ``manifest.json``). Each metric entry also lists ``run_ids`` and ``seeds`` in the
    same order as ``values``. ``n_runs`` and ``n_missing`` count rows. Statistics use
    one mean per distinct seed with finite observations, so ``n`` counts those
    seeds even when a pipeline cycles through them. Rows without a seed stay
    in the run list but do not contribute to statistics. With
    ``group_by`` the result maps each value of that key (in first-seen order) to its
    own per-metric summary.
    """
    if group_by is None:
        return _summarize(rows, metrics)
    groups: dict[str, list[Mapping[str, Any]]] = {}
    for r in rows:
        groups.setdefault(str(r.get(group_by)), []).append(r)
    return {name: _summarize(members, metrics) for name, members in groups.items()}


def _summarize(rows: Sequence[Mapping[str, Any]], metrics: Sequence[str]) -> dict[str, Any]:
    run_ids = [r.get("run_id") for r in rows]
    seeds = [r.get("seed") for r in rows]
    result = {}
    for metric in metrics:
        values = _normalize_values([r.get(metric) for r in rows])
        by_seed: dict[int, list[float]] = {}
        for seed, value in zip(seeds, values):
            if seed is not None and value is not None:
                by_seed.setdefault(seed, []).append(value)
        stats = seed_interval([statistics.fmean(group) for group in by_seed.values()])
        result[metric] = stats | {
            "run_ids": run_ids, "seeds": seeds, "values": values,
            "n_runs": len(rows), "n_missing": values.count(None),
        }
    return result
