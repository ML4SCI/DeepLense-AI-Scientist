"""Offline checks of the published E4 budget figures."""

import json
import shutil
from pathlib import Path

import pytest

from scripts import check_budget_fairness as checker

DOCS = Path(__file__).resolve().parents[1] / "docs"


@pytest.fixture()
def docs_copy(tmp_path):
    docs = tmp_path / "docs"
    artifacts = docs / "broader_search"
    artifacts.mkdir(parents=True)
    shutil.copyfile(DOCS / "BUDGET_FAIRNESS.md", docs / "BUDGET_FAIRNESS.md")
    for path in (DOCS / "broader_search").glob("e4_*.json"):
        shutil.copyfile(path, artifacts / path.name)
    return docs


def _snapshot(docs):
    return {path.relative_to(docs): path.read_bytes() for path in docs.rglob("*") if path.is_file()}


def test_published_figures_match_with_reordered_rows(docs_copy, capsys):
    # Both the row order and the precomputed correlation can differ from the source scores.
    path = docs_copy / "broader_search" / "e4_shortlist_50ep.json"
    report = json.loads(path.read_text(encoding="utf-8"))
    report["results"].reverse()
    report["comparison"]["kendall_tau"] = -1.0
    path.write_text(json.dumps(report), encoding="utf-8")
    before = _snapshot(docs_copy)

    assert checker.main(["--docs", str(docs_copy)]) == 0
    output = capsys.readouterr().out
    assert [line.rsplit(": ", 1)[-1] for line in output.splitlines() if line.startswith("OK")] == [
        "+0.667", "702", "44.3", "16.3", "5.0",
    ]
    assert _snapshot(docs_copy) == before


@pytest.mark.parametrize(
    ("original", "changed", "expected"),
    [
        ("+0.667", "+0.666", "published +0.666, recalculated +0.667"),
        ("702x", "701x", "published 701, recalculated 702"),
        ("44.3\n", "44.2\n", "published 44.2, recalculated 44.3"),
        ("16.3 at 25", "16.2 at 25", "published 16.2, recalculated 16.3"),
        ("5.0 at 50", "5.1 at 50", "published 5.1, recalculated 5.0"),
    ],
)
def test_changed_published_figure_reports_mismatch(docs_copy, capsys, original, changed, expected):
    path = docs_copy / "BUDGET_FAIRNESS.md"
    path.write_text(path.read_text(encoding="utf-8").replace(original, changed, 1), encoding="utf-8")

    assert checker.main(["--docs", str(docs_copy)]) == 1
    assert expected in capsys.readouterr().out


def test_changed_raw_hybrid_score_reports_mismatch(docs_copy, capsys):
    path = docs_copy / "broader_search" / "e4_rejected_50ep.json"
    report = json.loads(path.read_text(encoding="utf-8"))
    hybrid = next(row for row in report["results"] if row["family"] == "hybrid")
    hybrid["full_val_accuracy"] += 0.01
    path.write_text(json.dumps(report), encoding="utf-8")

    assert checker.main(["--docs", str(docs_copy)]) == 1
    assert "published 5.0, recalculated 4.0" in capsys.readouterr().out


@pytest.mark.parametrize("problem", ["missing", "nonfinite", "duplicate", "unpaired"])
def test_unusable_artifacts_return_an_error(docs_copy, capsys, problem):
    path = docs_copy / "broader_search" / "e4_rejected_50ep.json"
    report = json.loads(path.read_text(encoding="utf-8"))
    if problem == "missing":
        path.unlink()
        expected = path.name
    else:
        rows = report["results"]
        if problem == "nonfinite":
            rows[0]["full_val_accuracy"] = float("nan")
            expected = "full_val_accuracy must be a number between 0 and 1"
        elif problem == "duplicate":
            rows.append(rows[0])
            expected = "duplicate candidate"
        else:
            rows.pop()
            expected = "must agree on names and families"
        path.write_text(json.dumps(report), encoding="utf-8")

    assert checker.main(["--docs", str(docs_copy)]) == 2
    captured = capsys.readouterr()
    assert expected in captured.err
    assert not captured.out


REJECTED = [f"e4_rejected_{epochs}ep.json" for epochs in (10, 25, 50)]
SHORTLIST = ["e4_budget_validity.json", "e4_shortlist_50ep.json"]


def _edit(docs, names, change):
    for name in names:
        path = docs / "broader_search" / name
        report = json.loads(path.read_text(encoding="utf-8"))
        change(report)
        path.write_text(json.dumps(report), encoding="utf-8")


def _row(report, **where):
    return next(
        row for row in report["results"]
        if all(row[key] == value for key, value in where.items())
    )


def _wrong_epochs(docs):
    _edit(docs, ["e4_rejected_50ep.json"], lambda report: report.update(epochs=25))


def _no_seed(docs):
    _edit(docs, SHORTLIST + REJECTED, lambda report: report.pop("seed"))


def _null_results(docs):
    _edit(docs, ["e4_rejected_50ep.json"], lambda report: report.update(results=None))


def _non_object_result(docs):
    _edit(docs, ["e4_rejected_50ep.json"], lambda report: report["results"].append(1))


def _empty_family(docs):
    _edit(docs, REJECTED, lambda report: _row(report, family="mlpmixer").update(family=""))


def _different_seed(docs):
    _edit(docs, ["e4_rejected_50ep.json"], lambda report: report.update(seed=report["seed"] + 1))


def _candidate_in_both_groups(docs):
    path = docs / "broader_search" / "e4_shortlist_50ep.json"
    row = _row(json.loads(path.read_text(encoding="utf-8")), name="cnn_deeper_s4")
    _edit(docs, REJECTED, lambda report: report["results"].append(row))


def _different_short_score(docs):
    _edit(
        docs,
        ["e4_shortlist_50ep.json"],
        lambda report: _row(report, name="cnn_deeper_s4").update(short_val_accuracy=0.95),
    )


def _constant_short_scores(docs):
    def change(report):
        for row in report["results"]:
            row["short_val_accuracy"] = 0.9

    _edit(docs, SHORTLIST, change)


def _no_hybrid(docs):
    _edit(docs, REJECTED, lambda report: _row(report, family="hybrid").update(family="vit"))


def _zero_conv_gain(docs):
    def change(report):
        for row in report["results"]:
            if row["family"] in ("cnn", "resnet"):
                row["full_val_accuracy"] = row["short_val_accuracy"]

    _edit(docs, ["e4_budget_validity.json"], change)


def _no_published_tau(docs):
    path = docs / "BUDGET_FAIRNESS.md"
    text = path.read_text(encoding="utf-8")
    original = "Kendall tau on the round-1 shortlist"
    assert original in text
    path.write_text(text.replace(original, "Kendall tau on the shortlist"), encoding="utf-8")


@pytest.mark.parametrize(
    ("change", "expected"),
    [
        (_wrong_epochs, "e4_rejected_50ep.json: expected a report for 50 epochs"),
        (_no_seed, "e4_budget_validity.json: missing or invalid seed or sample counts"),
        (_null_results, "e4_rejected_50ep.json: expected a nonempty results list"),
        (_non_object_result, "e4_rejected_50ep.json: expected a result object"),
        (_empty_family, "e4_rejected_10ep.json: each result needs a candidate name and family"),
        (_different_seed, "E4 reports must agree on the seed and train/validation sample counts"),
        (_candidate_in_both_groups, "A candidate appears in both the shortlisted and rejected"),
        (_different_short_score, "The shortlist reports disagree on the recorded 10-epoch scores"),
        (_constant_short_scores, "The shortlist scores do not define a Kendall correlation"),
        (_no_hybrid, "need convolutional and attention-based candidates and one hybrid"),
        (_zero_conv_gain, "The convolutional mean gain is zero, so the gain ratio is undefined"),
        (_no_published_tau, "cannot find the published 10-to-50-epoch Kendall tau"),
    ],
)
def test_each_input_check_returns_an_error(docs_copy, capsys, change, expected):
    change(docs_copy)

    assert checker.main(["--docs", str(docs_copy)]) == 2
    captured = capsys.readouterr()
    assert expected in captured.err
    assert not captured.out
