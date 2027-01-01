"""Rank-agreement and selection metrics for checking a ranking against a measurement.

Standard library only. ``scores`` is what is being validated (a judge's score, a
short-budget accuracy); ``objective`` is the measured reference. Higher is better
for both, and the two sequences are paired by position. A ranking given as an
ordering must first be turned into per-item scores, for example each item's position.

What the numbers say:

* Agreement (:func:`kendall_tau_b`, :func:`spearman_rho`) describes the candidates
  that have both values. If a judge chose which candidates were trained, that set is
  range-restricted and the agreement does not estimate the whole pool.
* Selection quality (:func:`regret_at_k`, :func:`precision_at_k`,
  :func:`random_baseline`) needs every candidate of the pool to be measured.
  :func:`evaluate_ranking` reports it as unavailable otherwise.
* The bootstrap interval covers candidate sampling only, not validation-set noise or
  training-seed variation.

:func:`judge_ranks` reads an architecture-search record and gives each candidate the
round-1 judge saw its rank, for scripts that compare those ranks with measurements.
"""

from __future__ import annotations

import math
import random
from collections import Counter
from collections.abc import Mapping, Sequence
from math import comb
from typing import Any, Optional

NAN = float("nan")


def _finite(v: Any) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


def _check_values(*sequences: Sequence[Any]) -> None:
    for v in (v for seq in sequences for v in seq):
        if not _finite(v):
            raise ValueError(f"values must be finite numbers, got {v!r}")


def _check_pair(x: Sequence[float], y: Sequence[float]) -> None:
    if len(x) != len(y):
        raise ValueError(f"inputs must have the same length, got {len(x)} and {len(y)}")
    _check_values(x, y)


def _check_k(n: int, k: int) -> None:
    if not isinstance(k, int) or isinstance(k, bool) or not 1 <= k <= n:
        raise ValueError(f"k must be an integer in [1, {n}], got {k!r}")


# --------------------------------------------------------------------------- #
# Agreement
# --------------------------------------------------------------------------- #


def kendall_tau_b(x: Sequence[float], y: Sequence[float]) -> float:
    """Kendall's tau-b: ``(C - D) / sqrt((C + D + Tx) * (C + D + Ty))``.

    ``C`` and ``D`` count concordant and discordant pairs, ``Tx`` the pairs tied only
    in ``x`` and ``Ty`` the pairs tied only in ``y``. Pairs tied in both are ignored.
    Without ties this equals tau-a, ``(C - D) / (n (n - 1) / 2)``. Returns ``nan``
    for fewer than two items or a constant input.
    """
    _check_pair(x, y)
    concordant = discordant = ties_x = ties_y = 0
    for i in range(len(x)):
        for j in range(i + 1, len(x)):
            dx, dy = x[i] - x[j], y[i] - y[j]
            if dx and dy:
                if (dx > 0) == (dy > 0):
                    concordant += 1
                else:
                    discordant += 1
            elif dy:  # dx == 0: tied only in x
                ties_x += 1
            elif dx:  # dy == 0: tied only in y
                ties_y += 1
    denominator = math.sqrt((concordant + discordant + ties_x) * (concordant + discordant + ties_y))
    return (concordant - discordant) / denominator if denominator else NAN


def _average_ranks(values: Sequence[float]) -> list[float]:
    """1-based ascending ranks; tied values share their mean rank."""
    order = sorted(range(len(values)), key=lambda i: values[i])
    ranks = [0.0] * len(values)
    start = 0
    while start < len(order):
        end = start
        while end + 1 < len(order) and values[order[end + 1]] == values[order[start]]:
            end += 1
        for position in range(start, end + 1):
            ranks[order[position]] = (start + end) / 2 + 1
        start = end + 1
    return ranks


def spearman_rho(x: Sequence[float], y: Sequence[float]) -> float:
    """Spearman's rho: the Pearson correlation of the average ranks.

    Returns ``nan`` for fewer than two items or a constant input.
    """
    _check_pair(x, y)
    if len(x) < 2:
        return NAN
    rx, ry = _average_ranks(x), _average_ranks(y)
    mx, my = sum(rx) / len(rx), sum(ry) / len(ry)
    sxx = sum((a - mx) ** 2 for a in rx)
    syy = sum((b - my) ** 2 for b in ry)
    if not sxx or not syy:
        return NAN
    return sum((a - mx) * (b - my) for a, b in zip(rx, ry)) / math.sqrt(sxx * syy)


def paired_bootstrap_ci(
    x: Sequence[float],
    y: Sequence[float],
    *,
    n_boot: int = 2000,
    alpha: float = 0.05,
    seed: int = 0,
    min_n: int = 5,
    min_valid_frac: float = 0.5,
) -> Optional[dict[str, Any]]:
    """Percentile bootstrap interval for tau-b, resampling candidates.

    Each replicate draws ``n`` positions with replacement, keeping ``x`` and ``y``
    paired, using ``random.Random(seed)``, so the result is deterministic. A resample
    can repeat a candidate, which creates tied pairs; tau-b handles them. A replicate
    whose tau-b is undefined (a constant input after resampling) is discarded and
    counted in ``n_undefined``, so the interval is conditioned on non-degenerate
    resamples. With ``m`` valid values sorted ascending, the bounds are
    ``v[int(alpha / 2 * (m - 1))]`` and ``v[int((1 - alpha / 2) * (m - 1) + 0.5)]``.

    Returns ``None`` when ``n < min_n`` (a safeguard, not a statistical rule) or when
    fewer than ``min_valid_frac`` of the replicates are valid.
    """
    _check_pair(x, y)
    if not isinstance(n_boot, int) or isinstance(n_boot, bool) or n_boot < 1:
        raise ValueError(f"n_boot must be a positive integer, got {n_boot!r}")
    if not isinstance(alpha, float) or not 0 < alpha < 1:
        raise ValueError(f"alpha must be a float in (0, 1), got {alpha!r}")
    if not isinstance(seed, int) or isinstance(seed, bool):
        raise ValueError(f"seed must be an integer, got {seed!r}")
    if not isinstance(min_n, int) or isinstance(min_n, bool) or min_n < 1:
        raise ValueError(f"min_n must be a positive integer, got {min_n!r}")
    if not _finite(min_valid_frac) or not 0 <= min_valid_frac <= 1:
        raise ValueError(f"min_valid_frac must be a finite number in [0, 1], got {min_valid_frac!r}")
    n = len(x)
    if n < min_n:
        return None
    rng = random.Random(seed)
    taus = []
    for _ in range(n_boot):
        idx = [rng.randrange(n) for _ in range(n)]
        tau = kendall_tau_b([x[i] for i in idx], [y[i] for i in idx])
        if not math.isnan(tau):
            taus.append(tau)
    if not taus or len(taus) < min_valid_frac * n_boot:
        return None
    taus.sort()
    m = len(taus)
    return {
        "lo": taus[int(alpha / 2 * (m - 1))],
        "hi": taus[int((1 - alpha / 2) * (m - 1) + 0.5)],
        "alpha": alpha,
        "n_boot": n_boot,
        "n_valid": m,
        "n_undefined": n_boot - m,
        "seed": seed,
    }


# --------------------------------------------------------------------------- #
# Selection quality (complete pool only)
# --------------------------------------------------------------------------- #


def _top_k(scores: Sequence[float], k: int) -> list[int]:
    """Indices of the ``k`` highest scores; ties, also at the cut, go to the lower index."""
    return sorted(range(len(scores)), key=lambda i: (-scores[i], i))[:k]


def _reference_set(objective: Sequence[float], k: int) -> set[int]:
    """Candidates whose objective reaches the ``k``-th best, so ties at the cut all count."""
    cut = sorted(objective, reverse=True)[k - 1]
    return {i for i, value in enumerate(objective) if value >= cut}


def regret_at_k(scores: Sequence[float], objective: Sequence[float], k: int) -> float:
    """Best objective in the pool minus the best objective among the top-``k`` by score.

    ``0`` means the pool's best candidate was kept. The pool must be complete.
    """
    _check_pair(scores, objective)
    _check_k(len(scores), k)
    return max(objective) - max(objective[i] for i in _top_k(scores, k))


def precision_at_k(scores: Sequence[float], objective: Sequence[float], k: int) -> float:
    """Overlap of the top-``k`` by score with the top-``k`` by objective, divided by ``k``.

    Ties in the objective at the cut are all counted as top-``k``, so the result does
    not depend on tie order.
    """
    _check_pair(scores, objective)
    _check_k(len(scores), k)
    return len(set(_top_k(scores, k)) & _reference_set(objective, k)) / k


def random_baseline(objective: Sequence[float], k: int) -> dict[str, float]:
    """Exact expectations when ``k`` of the ``n`` candidates are chosen uniformly at random.

    ``expected_regret``: the best objective minus the expected best of a random
    ``k``-subset. With objectives sorted ascending, item ``i`` (1-based) is the maximum
    of a subset with probability ``C(i - 1, k - 1) / C(n, k)``.
    ``expected_precision``: ``|reference set| / n`` (the set used by :func:`precision_at_k`).
    ``p_best_in_selection``: ``k / n``, the chance that one given candidate is chosen.
    """
    _check_values(objective)
    n = len(objective)
    _check_k(n, k)
    ascending = sorted(objective)
    total = comb(n, k)
    expected_max = sum(ascending[i - 1] * (comb(i - 1, k - 1) / total) for i in range(k, n + 1))
    return {
        "expected_regret": max(objective) - expected_max,
        "expected_precision": len(_reference_set(objective, k)) / n,
        "p_best_in_selection": k / n,
    }


# --------------------------------------------------------------------------- #
# Judge ranks from a search record
# --------------------------------------------------------------------------- #


def judge_ranks(search: Mapping[str, Any]) -> dict[str, Optional[int]]:
    """Map each candidate the round-1 judge saw to its 1-based rank, ``None`` if unranked.

    ``search`` is an ``ArchSearchResult`` dumped to JSON. With ``round_records``
    (multi-round searches) round 1's record is read. Older records use the
    top-level fields when ``proposed`` is round 1's or the record has one round.
    A multi-round ``candidates`` list without records is ambiguous and is rejected.

    The judge ranks indices into the candidates left after the dropped ones are
    removed (``dropped_unbuildable``, and ``dropped_duplicate`` in a round record),
    and after candidates that failed before judging (``failed`` entries with stage
    ``build`` or ``probe`` in a round record) are removed, so ranks are mapped onto
    that list, never onto ``proposed``. Dropped, pre-judge-failed and later-round
    candidates are not in the result; a candidate that failed at the ``evaluate``
    stage was judged and stays ranked. A candidate the judge left out of its
    ranking maps to ``None``. A repeated index keeps its first position, as the
    search does.

    The result keeps the judged order. Raises ``ValueError`` when round 1's names
    are not unique (ranks by name would be ambiguous) or when the ranking holds an
    index outside the judged list.
    """
    records = search.get("round_records")
    if records:
        first = records[0]
        proposed = first["proposed"]
        ranking = first["judge_ranking"]
        dropped = [
            *first.get("dropped_unbuildable", []),
            *first.get("dropped_duplicate", []),
            *(f["name"] for f in first.get("failed", []) if f["stage"] in {"build", "probe"}),
        ]
    else:
        rounds = search.get("rounds") or search.get("shortlist_rounds")
        if (not search.get("proposed") and search.get("candidates")
                and rounds is not None and len(rounds) > 1):
            raise ValueError(
                "search contains multiple shortlist rounds but no round_records; "
                "cannot determine which candidates the round-1 judge saw. "
                "Use the matching search_trajectory.json or include round_records."
            )
        proposed = search.get("proposed") or search.get("candidates") or []
        ranking = search["judge_ranking"]
        dropped = list(search.get("dropped_unbuildable") or [])

    names = [c["name"] for c in proposed]
    if len(set(names)) != len(names):
        raise ValueError(f"round-1 candidate names are not unique: {names}")
    remaining = Counter(dropped)
    judged = []
    for name in names:
        if remaining[name]:
            remaining[name] -= 1
        else:
            judged.append(name)

    ranks: dict[str, Optional[int]] = dict.fromkeys(judged)
    # Check every entry first: True and 1.0 hash like 1, so deduplication would hide them.
    ranking = list(ranking)  # read twice below; a one-shot iterator would be used up
    for index in ranking:
        if (not isinstance(index, int) or isinstance(index, bool)
                or not 0 <= index < len(judged)):
            raise ValueError(
                f"judge_ranking index {index!r} is outside the {len(judged)} judged candidates"
            )
    for position, index in enumerate(dict.fromkeys(ranking), start=1):
        ranks[judged[index]] = position
    return ranks


# --------------------------------------------------------------------------- #
# One-call report
# --------------------------------------------------------------------------- #


def evaluate_ranking(
    scores: Sequence[Optional[float]],
    objective: Sequence[Optional[float]],
    k: int,
    n_candidates_total: int,
    *,
    ids: Optional[Sequence[Any]] = None,
    seed: int = 0,
    n_boot: int = 2000,
) -> dict[str, Any]:
    """Report agreement and selection quality, keeping the two kinds of claim apart.

    ``None``, ``nan`` and ``inf`` count as missing. ``agreement_on_evaluated`` covers
    the candidates with a valid score and objective only. ``full_pool_selection``
    (regret@k, precision@k, random baseline) is computed only when all
    ``n_candidates_total`` candidates have both; otherwise it is
    ``{"available": False, "reason": ...}``. ``not_assessed`` lists what no number
    here covers.
    """
    if len(scores) != len(objective):
        raise ValueError(
            f"scores and objective must have the same length, got {len(scores)} and {len(objective)}"
        )
    if (not isinstance(n_candidates_total, int) or isinstance(n_candidates_total, bool)
            or n_candidates_total < max(len(scores), 1)):
        raise ValueError(
            f"n_candidates_total must be an integer >= the number of scores "
            f"({len(scores)}) and >= 1, got {n_candidates_total!r}"
        )
    _check_k(n_candidates_total, k)
    if ids is not None:
        try:
            unique = len(set(ids)) == len(ids)
        except TypeError:
            raise ValueError("ids must be hashable") from None
        if len(ids) != len(scores) or not unique:
            raise ValueError("ids must be unique and match the length of the inputs")
    for v in (*scores, *objective):
        if v is not None and (not isinstance(v, (int, float)) or isinstance(v, bool)):
            raise ValueError(f"values must be numbers or None, got {v!r}")

    pairs = [(s, o) for s, o in zip(scores, objective) if _finite(s) and _finite(o)]
    x, y = [s for s, _ in pairs], [o for _, o in pairs]
    n = len(pairs)
    warnings: list[str] = []
    report: dict[str, Any] = {
        "n_candidates_total": n_candidates_total,
        "n_evaluated": n,
        "n_invalid_dropped": len(scores) - n,
        "pool_complete": n == n_candidates_total,
        "warnings": warnings,
        "not_assessed": ["generalization across datasets, training seeds and architectures"],
    }

    agreement: dict[str, Any] = {}
    if n >= 2:
        agreement["kendall_tau_b"] = kendall_tau_b(x, y)
        agreement["spearman_rho"] = spearman_rho(x, y)
        agreement["tau_ci95"] = paired_bootstrap_ci(x, y, n_boot=n_boot, seed=seed)
        if agreement["tau_ci95"] is None:
            warnings.append("no bootstrap interval (fewer than 5 candidates, or too many undefined replicates)")
        if math.isnan(agreement["kendall_tau_b"]):
            warnings.append("tau undefined (a constant input)")
    else:
        warnings.append("fewer than 2 evaluated candidates: no agreement statistic")
    report["agreement_on_evaluated"] = agreement

    if n < n_candidates_total:
        report["full_pool_selection"] = {
            "available": False,
            "reason": (
                f"{n} of {n_candidates_total} candidates have a valid score and objective; "
                "regret@k, precision@k and the random baseline need the complete pool, and the "
                "agreement statistics then describe the evaluated candidates only"
            ),
        }
        return report

    if k < n and sorted(x, reverse=True)[k - 1] == sorted(x, reverse=True)[k]:
        warnings.append("scores tie at the top-k cut: resolved by lower input index")
    report["full_pool_selection"] = {
        "available": True,
        "k": k,
        "regret_at_k": regret_at_k(x, y, k),
        "precision_at_k": precision_at_k(x, y, k),
        "random_baseline": random_baseline(y, k),
    }
    return report
