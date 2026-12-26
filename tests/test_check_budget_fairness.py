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
    for path in [*(DOCS / "broader_search").glob("e4_*.json"), DOCS / "broader_search" / "run_partial.log"]:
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
        # Seconds per epoch in the 10-, 25- and 50-epoch runs, in the order of the cost table.
        "4.8", "4.4", "8.0",
        "9.5", "9.0", "18.3",
        "10.1", "10.7", "19.4",
        "14.6", "40.3", "14.2",
        "21.8", "42.1", "21.3",
        "28.5", "27.6", "41.2",
        "69.5", "68.9", "68.6",
        "316.1",
        # Range and factor, the two equivariant models against the CNN, and their share of the search.
        "4.8", "316", "65", "2.4", "11", "77",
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
        ("| 14.6 | 40.3 |", "| 40.3 | 40.3 |", "(10-epoch run): published 40.3, recalculated 14.6"),
        ("| 14.6 | 40.3 |", "| 14.6 | 14.6 |", "(25-epoch run): published 14.6, recalculated 40.3"),
        ("| 40.3 | 14.2 |", "| 40.3 | 40.3 |", "(50-epoch run): published 40.3, recalculated 14.2"),
        ("Range 4.8 to", "Range 4.4 to", "published 4.4, recalculated 4.8"),
        ("to 316 s/epoch", "to 1080 s/epoch", "published 1080, recalculated 316"),
        ("a factor of about 65", "a factor of about 243", "published 243, recalculated 65"),
        ("costs 2.4x the", "costs 2.5x the", "published 2.5, recalculated 2.4"),
        ("one costs 11x", "one costs 39x", "published 39, recalculated 11"),
        ("77% of rounds 1--2", "88% of rounds 1--2", "published 88, recalculated 77"),
        # A model without a recorded time can't have a published one.
        ("| no recorded time |", "| 1080.0 |", "published 1080.0, but no time was recorded"),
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


def test_log_without_the_last_two_round_2_runs_reports_mismatch(docs_copy, capsys):
    # The published share was 88% until #940, because it left these two candidates out.
    path = docs_copy / "broader_search" / "run_partial.log"
    lines = path.read_text(encoding="utf-8").splitlines(keepends=True)
    timed = [line for line in lines if line.lstrip().startswith("[round")]
    path.write_text("".join(line for line in lines if line not in timed[-2:]), encoding="utf-8")

    assert checker.main(["--docs", str(docs_copy)]) == 1
    output = capsys.readouterr().out
    assert "published 77, recalculated 88" in output
    assert output.count("FAIL") == 1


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


def _replace(path, original, changed):
    text = path.read_text(encoding="utf-8")
    assert original in text
    path.write_text(text.replace(original, changed), encoding="utf-8")


def _no_published_tau(docs):
    _replace(
        docs / "BUDGET_FAIRNESS.md",
        "Kendall tau on the round-1 shortlist",
        "Kendall tau on the shortlist",
    )


def _no_published_share(docs):
    _replace(docs / "BUDGET_FAIRNESS.md", "training time went to two", "training time was for two")


def _no_published_seconds(docs):
    _replace(docs / "BUDGET_FAIRNESS.md", "| 14.6 | 40.3 | 14.2 |", "| 14.6 | — | 14.2 |")


def _approximate_seconds(docs):
    _replace(docs / "BUDGET_FAIRNESS.md", "| 316.1 |", "| ~316 |")


def _no_log(docs):
    (docs / "broader_search" / "run_partial.log").unlink()


def _no_times_in_log(docs):
    _replace(docs / "broader_search" / "run_partial.log", "s)\n", ")\n")


def _two_times_in_log(docs):
    _replace(docs / "broader_search" / "run_partial.log", "[round2] resnet_medium_balanced", "[round2] cnn_deeper_s4")


def _unlisted_candidate_in_log(docs):
    _replace(docs / "broader_search" / "run_partial.log", "[round2] resnet_medium_balanced", "[round2] resnet_unlisted")


def _zero_seconds_in_log(docs):
    _replace(docs / "broader_search" / "run_partial.log", "(48.3s)", "(0.0s)")


def _no_time_for_the_cnn(docs):
    _replace(docs / "broader_search" / "run_partial.log", "(285.4s)", "")


def _infinite_seconds(docs):
    _edit(
        docs,
        ["e4_shortlist_50ep.json"],
        lambda report: _row(report, name="cnn_deeper_s4").update(full_train_seconds=float("inf")),
    )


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
        (_no_published_share, "cannot find the published equivariant share of the training time"),
        (_no_published_seconds, "cannot find the published Seconds per epoch of vit_small_8b_d192 (25"),
        (_approximate_seconds, "'~316' is not a number of seconds for equivariant_c4_big"),
        (_no_log, "run_partial.log"),
        (_no_times_in_log, "run_partial.log: expected one training time per evaluated candidate"),
        (_two_times_in_log, "run_partial.log: expected one training time per evaluated candidate"),
        (_unlisted_candidate_in_log, "run_partial.log: expected one training time per evaluated candidate"),
        (_zero_seconds_in_log, "run_partial.log: training times must be positive"),
        (_no_time_for_the_cnn, "No recorded 10-epoch training time for cnn_deeper_s4"),
        (_infinite_seconds, "cnn_deeper_s4: full_train_seconds must be a positive number"),
    ],
)
def test_each_input_check_returns_an_error(docs_copy, capsys, change, expected):
    change(docs_copy)

    assert checker.main(["--docs", str(docs_copy)]) == 2
    captured = capsys.readouterr()
    assert expected in captured.err
    assert not captured.out
