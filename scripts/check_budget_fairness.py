"""Verify the published Kendall tau, mean gains, hybrid deficits, and training costs offline.

    uv run python scripts/check_budget_fairness.py [--docs docs]

Reads BUDGET_FAIRNESS.md, and the five E4 JSON files and run_partial.log in broader_search/.
Exit codes: 0 if the figures match, 1 if they differ, 2 for unusable inputs.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
from pathlib import Path
from statistics import mean

SHORTLIST = {25: "e4_budget_validity.json", 50: "e4_shortlist_50ep.json"}
BUDGETS = (10, 25, 50)
KENDALL = "Shortlist Kendall tau (10 to 50 epochs)"
GAINS = {
    group: f"Mean gain from 10 to 25 epochs, {group} (percentage points)"
    for group in (
        "convolutional (cnn + resnet)", "attention-based (hybrid + vit)", "all non-convolutional",
    )
}
DEFICITS = {epochs: f"Hybrid deficit at {epochs} epochs (percentage points)" for epochs in BUDGETS}

# Training costs. The search log times the 10-epoch runs of rounds 1 and 2.
SEARCH_LOG = "run_partial.log"
CNN, EQUIVARIANT = "cnn_deeper_s4", ("equivariant_c4_mid", "equivariant_c4_big")
LOWEST = "Lowest seconds per epoch (10-epoch runs)"
HIGHEST = "Highest seconds per epoch (10-epoch runs)"
FACTOR = "Highest / lowest seconds per epoch (10-epoch runs)"
COST_RATIOS = [f"{name} / {CNN} seconds per epoch (10-epoch runs)" for name in EQUIVARIANT]
SHARE = "Equivariant share of the training time in rounds 1 and 2 (%)"


def _seconds_label(name: str, epochs: int) -> str:
    return f"Seconds per epoch of {name} ({epochs}-epoch run)"


def _read_results(path: Path, epochs: int, *, has_short_scores: bool = False):
    report = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(report, dict) or report.get("epochs") != epochs:
        raise ValueError(f"{path.name}: expected a report for {epochs} epochs")
    protocol = tuple(report.get(key) for key in ("seed", "n_train", "n_val"))
    if any(type(value) is not int for value in protocol):
        raise ValueError(f"{path.name}: missing or invalid seed or sample counts")
    rows = report.get("results")
    if not isinstance(rows, list) or not rows:
        raise ValueError(f"{path.name}: expected a nonempty results list")

    results = {}
    fields = ("full_val_accuracy", "short_val_accuracy") if has_short_scores else ("full_val_accuracy",)
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError(f"{path.name}: expected a result object")
        name = row.get("name")
        family = row.get("family")
        if not isinstance(name, str) or not name or not isinstance(family, str) or not family:
            raise ValueError(f"{path.name}: each result needs a candidate name and family")
        if name in results:
            raise ValueError(f"{path.name}: duplicate candidate {name!r}")
        for field in fields:
            value = row.get(field)
            if type(value) not in (int, float) or not 0 <= value <= 1:
                raise ValueError(f"{path.name}: {name}.{field} must be a number between 0 and 1")
        results[name] = row
    return protocol, results


def _families(results: dict) -> dict[str, str]:
    return {name: row["family"] for name, row in results.items()}


def _read_search_log(path: Path) -> tuple[dict[str, str], dict[str, float]]:
    """Return the family of every candidate and the training seconds of the timed ones."""
    log = path.read_text(encoding="utf-8")
    families = dict(re.findall(r"^\s*\[\d+\] (\S+)\s+(\S+)\s+depths=", log, re.MULTILINE))
    timed = re.findall(r"^\s*\[round\d+\] (\S+)\s+val=.*\((\d+(?:\.\d+)?)s\)\s*$", log, re.MULTILINE)
    seconds = {name: float(value) for name, value in timed}
    if not seconds or len(seconds) != len(timed) or not seconds.keys() <= families.keys():
        raise ValueError(f"{path.name}: expected one training time per evaluated candidate")
    if min(seconds.values()) <= 0:
        raise ValueError(f"{path.name}: training times must be positive")
    return families, seconds


def _cost_figures(log_path: Path, e4_reports: dict[int, list[dict]]) -> dict[str, float]:
    families, search_seconds = _read_search_log(log_path)
    candidates = {name for reports in e4_reports.values() for rows in reports for name in rows}
    costs = {
        (name, 10): seconds / 10
        for name, seconds in search_seconds.items()
        if name in candidates or families[name] == "equivariant"
    }
    for epochs, reports in e4_reports.items():
        for name, row in (item for rows in reports for item in rows.items()):
            seconds = row.get("full_train_seconds")
            if type(seconds) not in (int, float) or not 0 < seconds < math.inf:
                raise ValueError(f"{name}: full_train_seconds must be a positive number")
            costs[name, epochs] = seconds / epochs

    short = {name: cost for (name, epochs), cost in costs.items() if epochs == 10}
    untimed = (candidates | {CNN, *EQUIVARIANT}) - short.keys()
    if untimed:
        raise ValueError(f"No recorded 10-epoch training time for {', '.join(sorted(untimed))}")
    equivariant = sum(s for name, s in search_seconds.items() if families[name] == "equivariant")
    return {
        **{_seconds_label(name, epochs): cost for (name, epochs), cost in costs.items()},
        LOWEST: min(short.values()),
        HIGHEST: max(short.values()),
        FACTOR: max(short.values()) / min(short.values()),
        **{label: short[name] / short[CNN] for label, name in zip(COST_RATIOS, EQUIVARIANT, strict=True)},
        SHARE: 100 * equivariant / sum(search_seconds.values()),
    }


def calculate_figures(data_dir: Path) -> dict[str, float]:
    # Import the project's tie-aware implementation only when running the check.
    from dlens.tools._rank_validity import kendall_tau_b

    shortlist = {
        epochs: _read_results(data_dir / name, epochs, has_short_scores=True)
        for epochs, name in SHORTLIST.items()
    }
    rejected = {
        epochs: _read_results(data_dir / f"e4_rejected_{epochs}ep.json", epochs)
        for epochs in BUDGETS
    }
    if len({protocol for protocol, _ in (*shortlist.values(), *rejected.values())}) != 1:
        raise ValueError("E4 reports must agree on the seed and train/validation sample counts")

    _, shortlist25 = shortlist[25]
    _, shortlist50 = shortlist[50]
    _, rejected10 = rejected[10]
    shortlist_families = _families(shortlist25)
    rejected_families = _families(rejected10)
    if shortlist_families != _families(shortlist50) or any(
        _families(rejected[epochs][1]) != rejected_families for epochs in (25, 50)
    ):
        raise ValueError("E4 reports for the same candidate group must agree on names and families")
    if shortlist_families.keys() & rejected_families.keys():
        raise ValueError("A candidate appears in both the shortlisted and rejected reports")

    short_scores = {name: row["short_val_accuracy"] for name, row in shortlist25.items()}
    if short_scores != {name: row["short_val_accuracy"] for name, row in shortlist50.items()}:
        raise ValueError("The shortlist reports disagree on the recorded 10-epoch scores")
    tau = kendall_tau_b(list(short_scores.values()), [
        shortlist50[name]["full_val_accuracy"] for name in short_scores
    ])
    if not math.isfinite(tau):
        raise ValueError("The shortlist scores do not define a Kendall correlation")

    scores = {
        10: short_scores | {name: row["full_val_accuracy"] for name, row in rejected10.items()},
        25: {
            name: row["full_val_accuracy"]
            for name, row in (shortlist25 | rejected[25][1]).items()
        },
        50: {
            name: row["full_val_accuracy"]
            for name, row in (shortlist50 | rejected[50][1]).items()
        },
    }
    families = shortlist_families | rejected_families
    conv = [name for name, family in families.items() if family in {"cnn", "resnet"}]
    attention = [name for name, family in families.items() if family in {"hybrid", "vit"}]
    hybrids = [name for name, family in families.items() if family == "hybrid"]
    if not conv or not attention or len(hybrids) != 1:
        raise ValueError("E4 reports need convolutional and attention-based candidates and one hybrid")
    hybrid = hybrids[0]
    non_conv = [name for name in families if name not in conv]
    figures = {KENDALL: tau}
    for label, names in zip(GAINS.values(), (conv, attention, non_conv), strict=True):
        figures[label] = 100 * mean(scores[25][name] - scores[10][name] for name in names)
    for epochs, label in DEFICITS.items():
        accuracy = scores[epochs]
        figures[label] = 100 * (max(accuracy[name] for name in conv) - accuracy[hybrid])
    return figures | _cost_figures(data_dir / SEARCH_LOG, {
        10: [rejected10],
        25: [shortlist25, rejected[25][1]],
        50: [shortlist50, rejected[50][1]],
    })


def _published_figures(path: Path) -> dict[str, str]:
    doc = path.read_text(encoding="utf-8").replace("**", "")
    number = r"([+-]?\d+(?:\.\d+)?)"

    def extract(pattern: str, label: str) -> tuple[str, ...]:
        match = re.search(pattern, doc, re.MULTILINE)
        if match is None:
            raise ValueError(f"{path.name}: cannot find the published {label}")
        return match.groups()

    (tau,) = extract(
        r"Kendall tau on the round-1 shortlist:\s*\S+ between 10 and 25 epochs,"
        rf"\s*{number} between 10 and 50",
        "10-to-50-epoch Kendall tau",
    )
    gains = {
        label: extract(rf"^\|\s*{re.escape(group)}\s*\|[^|\n]+\|\s*{number}\s*\|$", f"mean gain, {group}")[0]
        for group, label in GAINS.items()
    }
    deficits = extract(
        rf"deficit against the leading convolutional model narrows monotonically:\s*"
        rf"{number}\s+points at 10 epochs,\s*{number}\s+at 25,\s*{number}\s+at 50",
        "hybrid deficits",
    )
    cost_range = extract(
        rf"^Range {number} to {number}\s+s/epoch,\s+a\s+factor\s+of\s+about\s+{number}",
        "range of training costs",
    )
    cost_ratios = extract(
        rf"equivariant\s+model\s+costs\s+{number}x\s+the\s+1\.367\s+M\s+CNN,"
        rf"\s+and\s+the\s+1\.920\s+M\s+one\s+costs\s+{number}x",
        "equivariant training costs",
    )
    (share,) = extract(
        rf"{number}% of rounds 1--2 training time went to\s+two\s+equivariant\s+models",
        "equivariant share of the training time",
    )
    # Only the cost table has six columns. A cell without digits says that no time was recorded.
    seconds = {}
    for name, *cells in re.findall(
        r"^\| `(\S+)` \|[^|\n]+\|[^|\n]+\|([^|\n]+)\|([^|\n]+)\|([^|\n]+)\|$", doc, re.MULTILINE
    ):
        for epochs, cell in zip(BUDGETS, map(str.strip, cells), strict=True):
            if re.search(r"\d", cell):
                if not re.fullmatch(number, cell):
                    raise ValueError(f"{path.name}: {cell!r} is not a number of seconds for {name}")
                seconds[_seconds_label(name, epochs)] = cell
    return {
        KENDALL: tau,
        **gains,
        **dict(zip(DEFICITS.values(), deficits, strict=True)),
        **seconds,
        **dict(zip((LOWEST, HIGHEST, FACTOR), cost_range, strict=True)),
        **dict(zip(COST_RATIOS, cost_ratios, strict=True)),
        SHARE: share,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--docs", type=lambda v: Path(v).expanduser(), default=Path(__file__).resolve().parents[1] / "docs")
    args = parser.parse_args(argv)
    try:
        published = _published_figures(args.docs / "BUDGET_FAIRNESS.md")
        calculated = calculate_figures(args.docs / "broader_search")
        if missing := sorted(calculated.keys() - published.keys()):
            raise ValueError(f"BUDGET_FAIRNESS.md: cannot find the published {missing[0]}")
    except (OSError, ValueError, ImportError) as exc:
        print(f"error: cannot check the published budget figures: {exc}", file=sys.stderr)
        return 2

    mismatches = 0
    for label, expected in published.items():
        if label not in calculated:
            print(f"FAIL {label}: published {expected}, but no time was recorded")
            mismatches += 1
            continue
        digits = len(expected.partition(".")[2])
        sign = "+" if expected.startswith("+") else ""
        actual = f"{calculated[label]:{sign}.{digits}f}"
        if float(actual) == float(expected):
            print(f"OK   {label}: {actual}")
        else:
            print(f"FAIL {label}: published {expected}, recalculated {actual}")
            mismatches += 1

    if mismatches:
        return 1
    print(f"All {len(published)} budget figures match BUDGET_FAIRNESS.md.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
