"""Re-check the published E3 and E3b judge-predictiveness numbers offline.

``--check`` rebuilds every value that the committed records determine and compares it
with the stored file. It prints a report to stdout. It makes no LLM call, trains
nothing, needs no dataset and writes no file.

    python scripts/analyze_search_validity.py --check [--docs docs]

``--docs`` is the folder that holds ``paper_run.json``, ``ai_scientist_run.json`` and
``agent_reliability/``. Tests point it at a perturbed copy.

Exit code: 0 all derivable values match, 1 a value differs, 2 an input is missing or
malformed (the check did not complete, so nothing is reported as reproduced).

Sources
    paper_run, ai_scientist_run : docs/{paper_run,ai_scientist_run}.json
    expB_pilot                  : agent_reliability/e2_judge.json + e4_expB_pilot.json
    E3b full correlation        : docs/paper_run.json + agent_reliability/e3b_paper_run.json
    stored values compared with : agent_reliability/e3_judge_predictiveness.json,
                                  agent_reliability/e3b_full_correlation.json

Assumptions (the records do not state them; the check shows they hold)
    1. ``judge_ranking`` holds indexes into the ``proposed`` list after removing
       ``dropped_unbuildable`` names. For expB it holds indexes into the e2
       ``candidates`` list. The original expB metrics.json is outside the repo, so
       expB is rebuilt from e2_judge.json and e4_expB_pilot.json only.
    2. rank = position + 1 and judge_score = len(ranking) - position.
    3. An E3 row exists only for a ranked candidate that was trained in round 0. E3b
       rows follow the order of ``proposed``.
    4. ai_scientist_run ranks 9 of its 10 candidates (cnn_small_deep is the one
       missing), so its scores run 9..1. The pooled E3 value mixes rankings of
       different lengths (10, 9, 10).
    5. The Kendall value is tau-a, as stored: (concordant - discordant) / pairs, with
       a tied pair counted as neither. It is computed here, not by
       dlens.tools._rank_validity, whose Kendall function is tie-corrected. Spearman
       uses average ranks and comes from that helper.
    6. Names, ranks and flags compare exactly. Floats compare with an absolute
       tolerance of 1e-9, and a non-finite value never matches.

Not checked (the records cannot derive it)
    The ``caveat`` text, and why a candidate is missing from a ranking.
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
import sys
from pathlib import Path

try:
    from dlens.tools._rank_validity import spearman_rho
except ImportError as e:  # exit 2 like any other check that cannot complete
    print(f"error: cannot import dlens ({e}); run with `uv run` or PYTHONPATH=src", file=sys.stderr)
    sys.exit(2)

TOL = 1e-9
REL = "agent_reliability"
E3, E3B = "e3_judge_predictiveness.json", "e3b_full_correlation.json"


def kendall_tau_a(x: list[float], y: list[float]) -> float:
    """Kendall tau-a, the convention of the stored values (see assumption 5)."""
    if len(x) < 2:
        raise ValueError("need at least 2 rows for a correlation")
    sign = lambda v: (v > 0) - (v < 0)  # noqa: E731
    s = sum(sign((x[i] - x[j]) * (y[i] - y[j])) for i, j in itertools.combinations(range(len(x)), 2))
    return 2 * s / (len(x) * (len(x) - 1))


def _load(path: Path):
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError) as e:
        raise ValueError(f"cannot read {path}: {e}") from e


def _search(path: Path) -> dict:
    d = _load(path)
    return d.get("search", d)


def _names(search: dict) -> list[str]:
    drop = set(search.get("dropped_unbuildable", []))
    names = [c["name"] for c in search["proposed"]]
    if not drop <= set(names):
        raise ValueError(f"dropped_unbuildable names not in proposed: {sorted(drop - set(names))}")
    return [n for n in names if n not in drop]


def _by_name(entries: list[dict]) -> dict:
    """Index recorded results by candidate name; a repeated name is ambiguous."""
    out = {e["name"]: e for e in entries}
    if len(out) != len(entries):
        raise ValueError("a result name is repeated")
    return out


def _ranked(names: list[str], ranking: list[int]) -> list[str]:
    """Candidate names in judge order. Rejects duplicates and indexes outside the list."""
    if len(set(names)) != len(names):
        raise ValueError("candidate names are not unique")
    if len(set(ranking)) != len(ranking) or any(type(i) is not int or not 0 <= i < len(names) for i in ranking):
        raise ValueError(f"judge_ranking {ranking} has a repeated or out-of-range index (candidates: {len(names)})")
    return [names[i] for i in ranking]


def _e3_rows(names: list[str], ranking: list[int], stats: dict) -> list[dict]:
    """Rows for ranked candidates that have a recorded result."""
    order = _ranked(names, ranking)
    return [{"name": n, "judge_rank": pos + 1, "judge_score": len(order) - pos,
             "val_accuracy": stats[n]["val_accuracy"], "params_m": stats[n]["params_m"]}
            for pos, n in enumerate(order) if n in stats]


def _stats(rows: list[dict], x: str, y: str) -> dict:
    xs, ys = [r[x] for r in rows], [r[y] for r in rows]
    if not all(math.isfinite(v) for v in ys):
        raise ValueError("a recorded accuracy is not finite")
    return {"kendall_tau": kendall_tau_a(xs, ys), "spearman": spearman_rho(xs, ys)}


def _summary(rows: list[dict]) -> dict:
    top = min(rows, key=lambda r: r["judge_rank"])["name"]
    best = max(rows, key=lambda r: r["val_accuracy"])["name"]
    return {"rows": rows, **_stats(rows, "judge_score", "val_accuracy"),
            "judge_top1": top, "empirical_best": best, "judge_top1_is_best": top == best}


def rebuild(docs: Path) -> dict:
    """Return {file name: rebuilt content} for the derivable parts of E3 and E3b."""
    rel = docs / REL
    e3: dict = {}
    for key in ("paper_run", "ai_scientist_run"):
        s = _search(docs / f"{key}.json")
        e3[key] = _summary(_e3_rows(_names(s), s["judge_ranking"], _by_name(s["rounds"][0])))
    e2, e4 = _load(rel / "e2_judge.json"), _load(rel / "e4_expB_pilot.json")
    e3["expB_pilot"] = _summary(_e3_rows([c["name"] for c in e2["candidates"]], e4["judge_ranking"],
                                         _by_name(e4["shortlist_recorded"])))
    pooled = [r for k in ("paper_run", "ai_scientist_run", "expB_pilot") for r in e3[k]["rows"]]
    e3["_pooled"] = {"n": len(pooled), **_stats(pooled, "judge_score", "val_accuracy")}

    s = _search(docs / "paper_run.json")
    names, ranking = _names(s), s["judge_ranking"]
    val = {n: e["val_accuracy"] for n, e in _by_name(s["rounds"][0]).items()}
    extra = {n: e["val_accuracy"] for n, e in _by_name(_load(rel / "e3b_paper_run.json")["results"]).items()}
    if set(extra) & set(val) or not set(extra) <= set(names):
        raise ValueError("e3b results must be new candidates from the proposed list")
    val.update(extra)
    score = {n: len(ranking) - pos for pos, n in enumerate(_ranked(names, ranking))}
    rows = [{"name": n, "judge_score": score[n], "val": val[n]} for n in names]
    s3b = _stats(rows, "judge_score", "val")
    return {E3: e3, E3B: {"rows": rows, "full_kendall_tau": s3b["kendall_tau"], "full_spearman": s3b["spearman"]}}


def compare(stored, rebuilt, path: str = "") -> list[tuple[str, object, object]]:
    """List (field path, stored, rebuilt) for every rebuilt field that differs."""
    if isinstance(rebuilt, dict):
        if not isinstance(stored, dict):
            return [(path, stored, rebuilt)]
        at = lambda k: f"{path}.{k}" if path else k  # noqa: E731
        out = [d for k, v in rebuilt.items() for d in compare(stored.get(k, "<missing>"), v, at(k))]
        # a stored field the check does not rebuild is a mismatch, except the free-text caveat
        return out + [(at(k), v, "<not rebuilt>") for k, v in stored.items() if k not in rebuilt and k != "caveat"]
    if isinstance(rebuilt, list):
        if not isinstance(stored, list) or len(stored) != len(rebuilt):
            return [(path, stored, rebuilt)]
        return [d for i, (a, b) in enumerate(zip(stored, rebuilt)) for d in compare(a, b, f"{path}[{i}]")]
    if isinstance(rebuilt, float) or (isinstance(rebuilt, int) and not isinstance(rebuilt, bool) and isinstance(stored, float)):
        ok = (isinstance(stored, (int, float)) and not isinstance(stored, bool)
              and math.isfinite(stored) and math.isfinite(rebuilt) and abs(stored - rebuilt) <= TOL)
        return [] if ok else [(path, stored, rebuilt)]
    return [] if type(stored) is type(rebuilt) and stored == rebuilt else [(path, stored, rebuilt)]


def check(docs: Path) -> int:
    rebuilt = rebuild(docs)
    stored = {name: _load(docs / REL / name) for name in rebuilt}
    for key in ("paper_run", "ai_scientist_run"):
        s = _search(docs / f"{key}.json")
        order = _ranked(_names(s), s["judge_ranking"])
        left = [n for n in _names(s) if n not in order]
        print(f"info {key}: ranks {len(order)} of {len(_names(s))} candidates" + (f"; unranked: {', '.join(left)}" if left else ""))
    diffs = 0
    for name, new in rebuilt.items():
        found = compare(stored[name], new)
        diffs += len(found)
        print(f"{'FAIL' if found else 'ok  '} {name}")
        for field, old, value in found:
            print(f"     {field}: stored {old!r}, rebuilt {value!r}")
    print(f"\n{diffs} mismatch(es)\n\nAssumptions and unchecked items:\n" + __doc__.partition("Assumptions")[2].partition("\n")[2].rstrip())
    return 1 if diffs else 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--check", action="store_true", required=True)
    p.add_argument("--docs", type=Path, default=Path(__file__).resolve().parents[1] / "docs")
    args = p.parse_args(argv)
    try:
        return check(args.docs)
    except Exception as e:  # any failure means the check did not complete: never exit 0 or 1
        print(f"error: cannot complete the check, nothing is verified: {type(e).__name__}: {e}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
