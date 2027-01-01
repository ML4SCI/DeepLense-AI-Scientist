"""Offline checks for scripts/run_search_validity.py (E3b / E4).

Training and inference are replaced by deterministic stubs, so the script runs end to
end without torch training, a GPU or the real dataset. The ``paper_run`` goldens under
``tests/data/search_validity/`` were written by the script as it was before #188, with
these same stubs: the published E3b/E4 runs must keep selecting, ranking and writing
exactly what they did.
"""

from __future__ import annotations

import json
import os
import types
from pathlib import Path

import numpy as np
import pytest

from dlens.tools._inference import MockInferBackend
from dlens.tools._training import MockTrainBackend
from scripts import run_search_validity as script

REPO = Path(__file__).resolve().parents[1]
GOLDEN = REPO / "tests" / "data" / "search_validity"
CLASSES = ("no_sub", "cdm", "axion")


class _StubTrain:
    """Mock training whose train accuracy depends on the candidate, so rows differ."""

    def __init__(self, output_root=None, seed=0):
        pass

    def train(self, dataset, architecture, config):
        result = MockTrainBackend().train(dataset, architecture, config)
        return result.model_copy(update={
            "weights_path": architecture.name,
            "metrics": {"train_accuracy": round(0.5 + len(architecture.name) / 100, 4)},
        })


class _StubInfer:
    """Mock inference whose accuracy depends on the candidate (its name is the weights path)."""

    def infer(self, weights_path, dataset):
        result = MockInferBackend().infer(weights_path, dataset)
        accuracy = round(0.4 + sum(map(ord, weights_path)) % 37 / 100, 4)
        return result.model_copy(update={"accuracy": accuracy})


def _run(mode, source, tmp_path, monkeypatch, capsys):
    """Run the script's ``main()`` on ``source``; return (exit code, stdout, output JSON text)."""
    import dlens.tools._torch_backends as torch_backends
    from scripts import run_search_validity as script

    for split in ("train_small", "val"):
        (tmp_path / split).mkdir(exist_ok=True)
        for c in CLASSES:
            for i in range(4):
                np.save(tmp_path / split / f"{c}_{i}.npy", np.zeros((150, 150), dtype="float32"))
    monkeypatch.setattr(torch_backends, "TorchTrainBackend", _StubTrain)
    monkeypatch.setattr(torch_backends, "TorchInferBackend", _StubInfer)
    monkeypatch.setattr(script, "time", types.SimpleNamespace(monotonic=lambda: 0.0))
    monkeypatch.chdir(REPO)
    out = tmp_path / f"{mode}.json"
    monkeypatch.setattr("sys.argv", [
        "run_search_validity.py", "--mode", mode, "--source", str(source),
        "--data-root", str(tmp_path), "--epochs", "1", "--out", str(out),
    ])
    code = script.main()
    stdout = capsys.readouterr().out.replace(str(tmp_path), "<tmp>").replace("\\", "/")
    return code, stdout, out.read_text(encoding="utf-8")


def _rows(out):
    return [(r["name"], r["judge_rank"]) for r in json.loads(out)["results"]]


@pytest.mark.parametrize("mode", ["e3b", "e4"])
def test_paper_run_output_is_byte_identical(mode, tmp_path, monkeypatch, capsys):
    """The published E3b/E4 source must give exactly the pre-#188 stdout and JSON."""
    (tmp_path / f"{mode}.json").write_bytes(b"previous report")
    code, stdout, out = _run(mode, "docs/paper_run.json", tmp_path, monkeypatch, capsys)
    assert code == 0
    assert stdout == (GOLDEN / f"{mode}_paper_run.stdout.txt").read_text(encoding="utf-8")
    assert out == (GOLDEN / f"{mode}_paper_run.json").read_text(encoding="utf-8")


@pytest.mark.parametrize("mode", ["e3b", "e4"])
def test_paper_run_selection_matches_published_artifacts(mode, tmp_path, monkeypatch, capsys):
    """Same candidates, order and judge ranks as the committed docs/agent_reliability runs."""
    _, _, out = _run(mode, "docs/paper_run.json", tmp_path, monkeypatch, capsys)
    published = json.loads(
        (REPO / "docs" / "agent_reliability" / f"{mode}_paper_run.json").read_text(encoding="utf-8")
    )
    assert _rows(out) == [(r["name"], r["judge_rank"]) for r in published["results"]]


def test_unranked_candidate_is_labelled_not_skipped(tmp_path, monkeypatch, capsys):
    """ai_scientist_run's judge ranked 9 of 10; the missing one is trained as "unranked"."""
    code, stdout, out = _run("e3b", "docs/ai_scientist_run.json", tmp_path, monkeypatch, capsys)
    assert code == 0
    assert _rows(out) == [
        ("cnn_tiny_balanced", 6), ("cnn_small_deep", None), ("cnn_large_morphology", 7),
        ("resnet_shallow_wide", 5), ("resnet_medium_wide", 8), ("resnet_high_capacity", 9),
    ]
    assert "    unranked cnn_small_deep" in stdout
    assert "left_out" not in json.loads(out)


def _two_round_record(tmp_path):
    """A current-format 2-round search; round 1 holds one structural duplicate (a_dup)."""
    import asyncio

    from dlens.agents._architecture_search import (
        ArchitectureGenerator,
        ArchitectureJudge,
        ArchitectureSearch,
    )
    from dlens.agents._scripted_search import make_scripted_generator, make_scripted_judge
    from dlens.schemas._downstream import DatasetRef

    def spec(name, d, w):
        return {"name": name, "family": "cnn", "input_shape": (150, 150), "channels": 1,
                "num_classes": 3, "depths": d, "widths": w, "rationale": "x"}

    round1 = [spec("a", [1, 1], [8, 16]), spec("a_dup", [1, 1], [8, 16]),
              spec("b", [2, 2], [8, 16]), spec("c", [1, 1], [16, 32]), spec("d", [2, 2], [16, 32])]
    round2 = [spec("e", [3, 3], [8, 16]), spec("f", [3, 3], [16, 32]), spec("g", [1, 2], [8, 16])]
    ref = DatasetRef(root=str(tmp_path), class_names=list(CLASSES), image_shape=(150, 150),
                     num_samples=3)
    result = asyncio.run(ArchitectureSearch(
        generator=ArchitectureGenerator(model=make_scripted_generator([round1, round2])),
        judge=ArchitectureJudge(model=make_scripted_judge([3, 2, 1, 0])),
        train_backend=MockTrainBackend(), infer_backend=MockInferBackend(),
        num_candidates=5, top_k=2, rounds=2, candidate_epochs=1,
    ).search(task_description="t", train_ref=ref, val_ref=ref))
    # Round 1 judged [a, b, c, d] with ranking [3, 2, 1, 0]: d 1st, c 2nd, b 3rd, a 4th.
    assert result.round_records[0].dropped_duplicate == ["a_dup"]
    assert result.round_records[0].shortlist == ["d", "c"]
    source = tmp_path / "search.json"
    source.write_text(json.dumps({"search": result.model_dump(mode="json")}))
    return source


def test_two_round_record_e3b_uses_round_one_judged_candidates(tmp_path, monkeypatch, capsys):
    source = _two_round_record(tmp_path)
    code, stdout, out = _run("e3b", source, tmp_path, monkeypatch, capsys)
    assert code == 0
    assert _rows(out) == [("a", 4), ("b", 3)]
    assert json.loads(out)["left_out"] == {
        "dropped_before_judging": ["a_dup"], "later_rounds": ["e", "f", "g"],
    }
    assert "left out (later rounds): ['e', 'f', 'g']" in stdout


def test_two_round_record_e4_retrains_round_one_shortlist(tmp_path, monkeypatch, capsys):
    source = _two_round_record(tmp_path)
    code, _, out = _run("e4", source, tmp_path, monkeypatch, capsys)
    assert code == 0
    assert _rows(out) == [("c", 2), ("d", 1)]
    comparison = json.loads(out)["comparison"]
    assert sorted(comparison["short_epoch_ranking"]) == ["c", "d"]


def _record_with_failed_picks(tmp_path, fail, explore_k, explored_accuracy=0.9):
    """A current-format 1-round search: the judge picks a and b out of a, b, c, d.

    The picks named in ``fail`` raise in training (#1075), and with ``explore_k=1`` c is
    trained by exploration although the judge did not pick it. Round 1's results score
    0.5, except c, which scores ``explored_accuracy``.
    """
    import asyncio

    from dlens.agents._architecture_search import (
        ArchitectureGenerator,
        ArchitectureJudge,
        ArchitectureSearch,
    )
    from dlens.agents._scripted_search import make_scripted_generator, make_scripted_judge
    from dlens.schemas._downstream import DatasetRef

    class _FailingTrain(MockTrainBackend):
        def train(self, dataset, architecture, config):
            if architecture.name in fail:
                raise RuntimeError("CUDA out of memory")
            return super().train(dataset, architecture, config)

    def spec(name, d, w):
        return {"name": name, "family": "cnn", "input_shape": (150, 150), "channels": 1,
                "num_classes": 3, "depths": d, "widths": w, "rationale": "x"}

    round1 = [spec("a", [1, 1], [8, 16]), spec("b", [2, 2], [8, 16]),
              spec("c", [1, 1], [16, 32]), spec("d", [2, 2], [16, 32])]
    ref = DatasetRef(root=str(tmp_path), class_names=list(CLASSES), image_shape=(150, 150),
                     num_samples=3)
    result = asyncio.run(ArchitectureSearch(
        generator=ArchitectureGenerator(model=make_scripted_generator([round1])),
        judge=ArchitectureJudge(model=make_scripted_judge([0, 1, 2, 3])),
        train_backend=_FailingTrain(), infer_backend=MockInferBackend(),
        num_candidates=4, top_k=2, rounds=1, candidate_epochs=1,
        explore_k=explore_k, explore_seed=1,
    ).search(task_description="t", train_ref=ref, val_ref=ref))
    record = result.round_records[0]
    assert record.shortlist == ["a", "b"]
    explored = record.explored or []  # None when the search did not explore
    assert explored == ["c"][:explore_k]
    assert [(f.name, f.stage) for f in record.failed] == [(n, "evaluate") for n in sorted(fail)]
    assert [e.name for e in result.rounds[0]] == [
        n for n in ["a", "b"] + explored if n not in fail
    ]
    search = result.model_dump(mode="json")
    # Only c scores apart from b, so counting c changes the best or worst shortlisted.
    for e in search["rounds"][0]:
        e["val_accuracy"] = explored_accuracy if e["name"] == "c" else 0.5
    source = tmp_path / "search.json"
    source.write_text(json.dumps({"search": search}))
    return source


@pytest.mark.parametrize(("explore_k", "explored_accuracy", "rejected", "left_out"), [
    (0, 0.9, [("c", 3), ("d", 4)], {"shortlisted_but_failed": ["a"]}),
    (1, 0.9, [("d", 4)], {"shortlisted_but_failed": ["a"], "explored": ["c"]}),
    (1, 0.1, [("d", 4)], {"shortlisted_but_failed": ["a"], "explored": ["c"]}),
])
def test_e3b_does_not_retrain_a_failed_pick_or_an_explored_candidate(
    explore_k, explored_accuracy, rejected, left_out, tmp_path, monkeypatch, capsys
):
    """The judge's picks come from the round record, not from round 1's finished results.

    The explored c scores above b, then below it, so it can be neither the best nor the
    worst shortlisted.
    """
    source = _record_with_failed_picks(tmp_path, {"a"}, explore_k, explored_accuracy)
    code, stdout, out = _run("e3b", source, tmp_path, monkeypatch, capsys)
    assert code == 0
    report = json.loads(out)
    assert _rows(out) == rejected
    assert report["left_out"] == {"dropped_before_judging": [], "later_rounds": [], **left_out}
    assert report["comparison"]["best_shortlisted"] == {"name": "b", "val_accuracy": 0.5}
    assert "WORST shortlisted (b 0.5000)" in stdout
    assert "left out (shortlisted but failed): ['a']" in stdout


@pytest.mark.parametrize("explore_k", [0, 1])
def test_e4_retrains_only_the_picks_that_finished(explore_k, tmp_path, monkeypatch, capsys):
    source = _record_with_failed_picks(tmp_path, {"a"}, explore_k)
    code, _, out = _run("e4", source, tmp_path, monkeypatch, capsys)
    assert code == 0
    report = json.loads(out)
    assert _rows(out) == [("b", 2)]
    assert [e["name"] for e in report["shortlist_recorded"]] == ["b"]
    assert report["left_out"]["shortlisted_but_failed"] == ["a"]
    assert report["comparison"]["short_epoch_ranking"] == ["b"]


@pytest.mark.parametrize("mode", ["e3b", "e4"])
def test_no_finished_pick_stops_before_training(mode, tmp_path, monkeypatch, capsys):
    """Both picks failed; c finished only because it was explored, so nothing is compared."""
    source = _record_with_failed_picks(tmp_path, {"a", "b"}, explore_k=1)
    monkeypatch.setattr(_StubTrain, "train", lambda *a, **k: pytest.fail("trained a candidate"))
    with pytest.raises(SystemExit) as exc:
        _run(mode, source, tmp_path, monkeypatch, capsys)
    assert exc.value.code == 2
    assert "no shortlisted candidate finished round 1 (failed or timed out: a, b)" in capsys.readouterr().err
    assert not (tmp_path / f"{mode}.json").exists()


def _record_with_budgets(tmp_path, accuracies, **search_kwargs):
    """A 1-round search over a to e that shortlists a to d, saved by the search itself.

    ``accuracies[name][epochs]`` is the score after that many epochs. A candidate with a
    score for 1 epoch is stopped there by the time cap.
    """
    import asyncio

    from dlens.agents._architecture_search import (
        ArchitectureGenerator,
        ArchitectureJudge,
        ArchitectureSearch,
    )
    from dlens.agents._scripted_search import make_scripted_generator, make_scripted_judge
    from dlens.schemas._downstream import DatasetRef

    class _Train(MockTrainBackend):
        def train(self, dataset, architecture, config, *, deadline=None):
            result = super().train(dataset, architecture, config)
            capped = deadline is not None and 1 in accuracies[architecture.name]
            epochs = 1 if capped else config.epochs
            return result.model_copy(update={
                "weights_path": f"{architecture.name}@{epochs}",
                "epochs_run": epochs,
                "metrics": {"train_accuracy": 0.9, **({"timed_out": 1.0} if capped else {})},
            })

    class _Infer(MockInferBackend):
        def infer(self, weights_path, dataset):
            name, epochs = weights_path.split("@")
            correct = round(100 * accuracies[name][int(epochs)])
            return super().infer(weights_path, dataset).model_copy(update={
                "num_samples": 100, "true_labels": [0] * 100, "probabilities": None,
                "predictions": [0] * correct + [1] * (100 - correct),
                "accuracy": correct / 100,
            })

    pool = [
        {"name": name, "family": "cnn", "input_shape": (150, 150), "channels": 1,
         "num_classes": 3, "depths": [1, 1], "widths": [8, 8 * (i + 1)], "rationale": "x"}
        for i, name in enumerate("abcde")
    ]
    ref = DatasetRef(root=str(tmp_path), class_names=list(CLASSES), image_shape=(150, 150),
                     num_samples=3)
    result = asyncio.run(ArchitectureSearch(
        generator=ArchitectureGenerator(model=make_scripted_generator([pool])),
        judge=ArchitectureJudge(model=make_scripted_judge([0, 1, 2, 3, 4])),
        train_backend=_Train(), infer_backend=_Infer(),
        num_candidates=5, top_k=4, rounds=1, candidate_epochs=4, **search_kwargs,
    ).search(task_description="t", train_ref=ref, val_ref=ref))
    source = tmp_path / "search.json"
    source.write_text(json.dumps({"search": result.model_dump(mode="json")}), encoding="utf-8")
    return source, result


_CAPPED = {"a": {1: 0.70}, "b": {4: 0.65}, "c": {4: 0.55}, "d": {4: 0.50}}
_HALVED = {"a": {2: 0.55, 4: 0.60}, "b": {2: 0.54, 4: 0.48}, "c": {2: 0.53}, "d": {2: 0.33}}


def test_e4_leaves_out_a_shortlisted_candidate_stopped_by_the_time_cap(
    tmp_path, monkeypatch, capsys
):
    """a scores highest after 1 of 4 epochs, which is not a short-budget result."""
    source, search = _record_with_budgets(tmp_path, _CAPPED, time_cap_s=60.0)
    assert search.round_records[0].round_winner == "b"
    code, stdout, out = _run("e4", source, tmp_path, monkeypatch, capsys)
    assert code == 0
    report = json.loads(out)
    assert report["comparison"]["short_winner"] == "b"
    assert report["comparison"]["short_epoch_ranking"] == ["b", "c", "d"]
    assert [n for n, _ in _rows(out)] == ["b", "c", "d"]
    assert report["left_out"] == {"dropped_before_judging": [], "later_rounds": [],
                                  "shortlisted_but_timed_out": ["a"]}
    assert "left out (shortlisted but timed out): ['a']" in stdout


def test_e3b_does_not_compare_with_a_candidate_stopped_by_the_time_cap(
    tmp_path, monkeypatch, capsys
):
    """The timed-out pick is neither the best shortlisted score nor a rejected candidate."""
    source, _ = _record_with_budgets(tmp_path, _CAPPED, time_cap_s=60.0)
    _, _, out = _run("e3b", source, tmp_path, monkeypatch, capsys)
    report = json.loads(out)
    assert report["comparison"]["best_shortlisted"] == {"name": "b", "val_accuracy": 0.65}
    assert _rows(out) == [("e", 5)]


def test_e4_ranks_a_halving_search_at_its_first_rung(tmp_path, monkeypatch, capsys):
    """b leads c after 2 epochs; its lower 4-epoch score must not put it behind c."""
    source, search = _record_with_budgets(
        tmp_path, _HALVED, strategy="halving", halving_rungs=[2, 4]
    )
    assert {e.epochs_completed for e in search.rounds[0]} == {2, 4}  # the mixed list
    _, _, out = _run("e4", source, tmp_path, monkeypatch, capsys)
    report = json.loads(out)
    assert report["comparison"]["short_epoch_ranking"] == ["a", "b", "c", "d"]
    assert {e["epochs_completed"] for e in report["shortlist_recorded"]} == {2}
    assert {r["name"]: r["recorded_short_val"] for r in report["results"]} == {
        "a": 0.55, "b": 0.54, "c": 0.53, "d": 0.33
    }


def test_e3b_compares_with_the_first_rung_of_a_halving_search(tmp_path, monkeypatch, capsys):
    """The best shortlisted score is a's after 2 epochs, not its 4-epoch one."""
    source, _ = _record_with_budgets(
        tmp_path, _HALVED, strategy="halving", halving_rungs=[2, 4]
    )
    _, _, out = _run("e3b", source, tmp_path, monkeypatch, capsys)
    report = json.loads(out)
    assert report["comparison"]["best_shortlisted"] == {"name": "a", "val_accuracy": 0.55}
    assert {e["epochs_completed"] for e in report["shortlist_recorded"]} == {2}
    assert _rows(out) == [("e", 5)]


@pytest.mark.parametrize("mode", ["e3b", "e4"])
def test_a_pick_stopped_only_in_the_second_rung_stays_in(mode, tmp_path, monkeypatch, capsys):
    """b finished the first rung, so its first score is as good as the others'."""
    source, _ = _record_with_budgets(
        tmp_path, _HALVED, strategy="halving", halving_rungs=[2, 4]
    )
    saved = json.loads(source.read_text(encoding="utf-8"))
    first, second = saved["search"]["round_records"][0]["rung_evals"]
    stopped = [e for evals in (second, saved["search"]["rounds"][0])
               for e in evals if e["name"] == "b"]
    assert len(stopped) == 2
    for e in stopped:
        e["timed_out"] = True
    assert not any(e.get("timed_out") for e in first)
    source.write_text(json.dumps(saved), encoding="utf-8")
    _, _, out = _run(mode, source, tmp_path, monkeypatch, capsys)
    report = json.loads(out)
    assert {e["name"]: e["val_accuracy"] for e in report["shortlist_recorded"]} == {
        "a": 0.55, "b": 0.54, "c": 0.53, "d": 0.33
    }
    assert "shortlisted_but_timed_out" not in report.get("left_out", {})


@pytest.mark.parametrize("mode", ["e3b", "e4"])
def test_every_pick_timed_out_stops_before_training(mode, tmp_path, monkeypatch, capsys):
    source, _ = _record_with_budgets(tmp_path, _CAPPED, time_cap_s=60.0)
    saved = json.loads(source.read_text(encoding="utf-8"))
    for e in saved["search"]["rounds"][0]:
        e["timed_out"] = True
    source.write_text(json.dumps(saved), encoding="utf-8")
    monkeypatch.setattr(_StubTrain, "train", lambda *a, **k: pytest.fail("trained a candidate"))
    with pytest.raises(SystemExit) as exc:
        _run(mode, source, tmp_path, monkeypatch, capsys)
    assert exc.value.code == 2
    assert "(failed or timed out: a, b, c, d)" in capsys.readouterr().err


def _e4_with_accuracies(short, full, tmp_path, monkeypatch, reverse=False):
    """docs/paper_run.json with its short-budget accuracies replaced by ``short``, and the
    stubbed retraining measuring ``full``. ``reverse`` lists the recorded shortlist backwards."""
    record = json.loads((REPO / "docs" / "paper_run.json").read_text(encoding="utf-8"))
    shortlist = record["search"]["rounds"][0]
    for entry in shortlist:
        entry["val_accuracy"] = short[entry["name"]]
    if reverse:
        shortlist.reverse()
    source = tmp_path / "tied.json"
    source.write_text(json.dumps(record), encoding="utf-8")

    def infer(self, weights_path, dataset):
        result = MockInferBackend().infer(weights_path, dataset)
        return result.model_copy(update={"accuracy": full[weights_path]})

    monkeypatch.setattr(_StubInfer, "infer", infer)
    return source


@pytest.mark.parametrize("reverse", [False, True])
def test_e4_short_budget_tie_is_not_broken_by_list_order(reverse, tmp_path, monkeypatch, capsys):
    """#372: two candidates tie at the top of the short budget. Tau-b is computed on the
    accuracies, so it is the same whichever tied row is listed first, and the winner check
    is reported as undetermined instead of following the list order."""
    short = {"cnn_medium_s4": 0.800, "resnet_small_s4": 0.800,
             "cnn_small_deep_s4": 0.695, "resnet_wide_shallow_s3": 0.600}
    full = {"cnn_medium_s4": 0.820, "resnet_small_s4": 0.930,
            "cnn_small_deep_s4": 0.700, "resnet_wide_shallow_s3": 0.650}
    source = _e4_with_accuracies(short, full, tmp_path, monkeypatch, reverse)
    code, stdout, out = _run("e4", source, tmp_path, monkeypatch, capsys)
    assert code == 0
    comparison = json.loads(out)["comparison"]
    assert comparison["kendall_tau"] == 0.9129
    assert comparison["winner_preserved"] is None
    assert list(comparison["tie_at_top"]) == ["short"]
    assert sorted(comparison["tie_at_top"]["short"]) == ["cnn_medium_s4", "resnet_small_s4"]
    assert "  tie at the top: {'short': [" in stdout


def test_e4_full_budget_tie_at_the_top_is_flagged(tmp_path, monkeypatch, capsys):
    """The mirror case: a tie at the top of the full budget is flagged the same way."""
    short = {"cnn_medium_s4": 0.80, "resnet_small_s4": 0.75,
             "cnn_small_deep_s4": 0.70, "resnet_wide_shallow_s3": 0.60}
    full = {"cnn_medium_s4": 0.90, "resnet_small_s4": 0.90,
            "cnn_small_deep_s4": 0.70, "resnet_wide_shallow_s3": 0.60}
    source = _e4_with_accuracies(short, full, tmp_path, monkeypatch)
    _, _, out = _run("e4", source, tmp_path, monkeypatch, capsys)
    comparison = json.loads(out)["comparison"]
    assert comparison["winner_preserved"] is None
    assert list(comparison["tie_at_top"]) == ["full"]
    assert sorted(comparison["tie_at_top"]["full"]) == ["cnn_medium_s4", "resnet_small_s4"]


@pytest.mark.parametrize("first_accuracy", [0.0, None], ids=["zero", "missing"])
def test_e4_validation_accuracy(tmp_path, monkeypatch, capsys, first_accuracy):
    short = {"cnn_medium_s4": 0.80, "resnet_small_s4": 0.75,
             "cnn_small_deep_s4": 0.70, "resnet_wide_shallow_s3": 0.60}
    full = {**short, "cnn_medium_s4": first_accuracy}
    source = _e4_with_accuracies(short, full, tmp_path, monkeypatch)

    if first_accuracy is None:
        with pytest.raises(ValueError, match="Missing validation accuracy for cnn_medium_s4"):
            _run("e4", source, tmp_path, monkeypatch, capsys)
        return

    code, _, raw = _run("e4", source, tmp_path, monkeypatch, capsys)
    assert code == 0
    report = json.loads(raw)
    assert "NaN" not in raw
    assert {row["name"]: row["val_accuracy"] for row in report["results"]} == full
    assert report["comparison"]["full_winner"] == "resnet_small_s4"
    assert report["comparison"]["full_epoch_ranking"][-1] == "cnn_medium_s4"


def _run_rejected(monkeypatch, tmp_path, extra_args, *, out_path=None, source="docs/paper_run.json"):
    """Run main() expecting argparse failure (exit 2) before reading --source."""
    from scripts import run_search_validity as script

    monkeypatch.chdir(REPO)
    monkeypatch.setattr(script, "load_search", lambda path: pytest.fail("load_search called"))
    monkeypatch.setattr(script, "_ref", lambda root, classes: pytest.fail("_ref called"))
    target = str(out_path) if out_path is not None else str(tmp_path / "out.json")
    monkeypatch.setattr(
        "sys.argv",
        [
            "run_search_validity.py",
            "--mode",
            "e3b",
            "--source",
            str(source),
            "--data-root",
            str(tmp_path),
            "--out",
            target,
            *extra_args,
        ],
    )
    with pytest.raises(SystemExit) as exc:
        script.main()
    return exc.value.code


def test_main_refuses_to_overwrite_input(input_and_alias, monkeypatch, tmp_path, capsys):
    source, out = input_and_alias
    before = source.read_bytes()
    code = _run_rejected(monkeypatch, tmp_path, ["--epochs", "1"], out_path=out, source=source)
    assert code == 2
    assert "--out and --source must be different files" in capsys.readouterr().err
    assert source.read_bytes() == before


@pytest.mark.parametrize("artifact_name", [
    "e3b_paper_run.json",
    "e4_paper_run.json",
    "e4_expB_pilot.json",
])
@pytest.mark.parametrize("relative", [False, True], ids=["absolute", "relative"])
def test_main_refuses_to_overwrite_published_artifacts(
    tmp_path, monkeypatch, capsys, artifact_name, relative
):
    published = REPO / "docs" / "agent_reliability" / artifact_name
    before = published.read_bytes()
    target = os.path.relpath(published, REPO) if relative else str(published)

    code = _run_rejected(monkeypatch, tmp_path, ["--epochs", "10"], out_path=target)

    assert code == 2
    assert "refusing to overwrite the published artifact" in capsys.readouterr().err
    assert published.read_bytes() == before


@pytest.mark.parametrize("artifact_name", [
    "e3b_paper_run.json",
    "e4_paper_run.json",
    "e4_expB_pilot.json",
])
def test_main_refuses_symlink_to_published_artifact(
    tmp_path, monkeypatch, capsys, artifact_name
):
    published = REPO / "docs" / "agent_reliability" / artifact_name
    before = published.read_bytes()
    alias = tmp_path / f"{published.stem}_alias.json"
    try:
        alias.symlink_to(published)
    except OSError as exc:
        pytest.skip(f"symlinks not permitted here: {exc}")

    code = _run_rejected(monkeypatch, tmp_path, ["--epochs", "10"], out_path=alias)

    assert code == 2
    assert "refusing to overwrite the published artifact" in capsys.readouterr().err
    assert published.read_bytes() == before


@pytest.mark.parametrize("extra_args, expected_err", [
    (["--epochs", "0"], "must be between 1 and 1000"),
    (["--epochs", "-3"], "must be between 1 and 1000"),
    (["--epochs", "1001"], "must be between 1 and 1000"),
    (["--epochs", "10", "--seed", "-1"], "must be nonnegative"),
    (["--epochs", "10", "--classes", ""], "--classes must contain unique, nonempty class names"),
    (["--epochs", "10", "--classes", "no_sub,,cdm"], "--classes must contain unique, nonempty class names"),
    (["--epochs", "10", "--classes", "no_sub,no_sub,cdm"], "--classes must contain unique, nonempty class names"),
], ids=["epochs-0", "epochs-neg", "epochs-gt1000", "seed-neg", "classes-empty", "classes-blank", "classes-dup"])
def test_main_rejects_invalid_cli_args_before_loading_source(
    tmp_path, monkeypatch, capsys, extra_args, expected_err
):
    code = _run_rejected(monkeypatch, tmp_path, extra_args)

    assert code == 2
    assert expected_err in capsys.readouterr().err
    assert not (tmp_path / "out.json").exists()


@pytest.mark.parametrize("artifact_name", [
    "e3b_paper_run.json",
    "e4_paper_run.json",
    "e4_expB_pilot.json",
])
def test_main_rejects_hard_link_to_published_artifact(
    tmp_path, monkeypatch, capsys, artifact_name
):
    published = tmp_path / artifact_name
    published.write_bytes(b"published artifact")
    alias = tmp_path / f"{published.stem}_hardlink.json"

    try:
        os.link(published, alias)
    except OSError as exc:
        pytest.skip(f"hard links not supported here: {exc}")

    monkeypatch.setattr(script, "PUBLISHED_ARTIFACTS", (published,))
    code = _run_rejected(monkeypatch, tmp_path, ["--epochs", "10"], out_path=alias)

    assert code == 2
    assert "refusing to overwrite the published artifact" in capsys.readouterr().err
    assert published.read_bytes() == b"published artifact"


@pytest.mark.parametrize("artifact_name", [
    "e3b_paper_run.json",
    "e4_paper_run.json",
    "e4_expB_pilot.json",
])
def test_main_refuses_different_case_path_on_case_insensitive_fs(
    tmp_path, monkeypatch, capsys, artifact_name
):
    published = tmp_path / artifact_name
    published.write_bytes(b"published artifact")

    probe = tmp_path / "probe.txt"
    probe.write_text("probe", encoding="utf-8")

    if not (tmp_path / "PROBE.TXT").exists():
        pytest.skip("filesystem is case-sensitive")

    alias = tmp_path / artifact_name.upper()

    monkeypatch.setattr(script, "PUBLISHED_ARTIFACTS", (published,))
    code = _run_rejected(monkeypatch, tmp_path, ["--epochs", "10"], out_path=alias)
    assert code == 2
    assert "refusing to overwrite the published artifact" in capsys.readouterr().err
    assert published.read_bytes() == b"published artifact"


def _run_recording_specs(classes, image_shape, tmp_path, monkeypatch):
    """Run ``e3b`` with stubs that record the ``ArchitectureSpec`` each candidate receives."""
    import dlens.tools._torch_backends as torch_backends

    recorded = []

    class _RecordingTrain(_StubTrain):
        def train(self, dataset, architecture, config):
            recorded.append(architecture)
            return super().train(dataset, architecture, config)

    source = tmp_path / "search.json"
    source.write_text(
        json.dumps({
            "proposed": [
                {"name": "picked", "family": "cnn", "depths": [1, 1], "widths": [8, 16]},
                {"name": "cnn_rej", "family": "cnn", "depths": [1, 1], "widths": [8, 16]},
                {"name": "vit_rej", "family": "vit", "depths": [1, 1], "widths": [8, 16]},
            ],
            "judge_ranking": [0, 1, 2],
            "rounds": [[{"name": "picked", "val_accuracy": 0.5}]],
        }),
        encoding="utf-8",
    )
    for split in ("train_small", "val"):
        (tmp_path / split).mkdir(exist_ok=True)
        for cls in classes:
            for i in range(4):
                np.save(tmp_path / split / f"{cls}_{i}.npy", np.zeros(image_shape, dtype="float32"))

    monkeypatch.setattr(torch_backends, "TorchTrainBackend", _RecordingTrain)
    monkeypatch.setattr(torch_backends, "TorchInferBackend", _StubInfer)
    monkeypatch.setattr(script, "time", types.SimpleNamespace(monotonic=lambda: 0.0))
    monkeypatch.chdir(REPO)
    out = tmp_path / "e3b.json"
    monkeypatch.setattr(
        "sys.argv",
        [
            "run_search_validity.py",
            "--mode",
            "e3b",
            "--source",
            str(source),
            "--data-root",
            str(tmp_path),
            "--classes",
            ",".join(classes),
            "--epochs",
            "1",
            "--out",
            str(out),
        ],
    )
    code = script.main()
    return code, recorded, json.loads(out.read_text(encoding="utf-8"))


def test_e3b_uses_dataset_class_count_for_every_candidate(tmp_path, monkeypatch):
    """A 2-class dataset passes num_classes=2 (not hardcoded 3) to every candidate."""
    code, recorded, report = _run_recording_specs(("no_sub", "cdm"), (150, 150), tmp_path, monkeypatch)
    assert code == 0
    assert [spec.name for spec in recorded] == ["cnn_rej", "vit_rej"]
    assert all(spec.num_classes == 2 for spec in recorded)
    assert [row["name"] for row in report["results"]] == ["cnn_rej", "vit_rej"]


def test_e3b_uses_dataset_image_shape_for_every_candidate(tmp_path, monkeypatch):
    """Non-square 32x40 images pass input_shape=(32, 40) (catching H/W swaps) to every candidate."""
    code, recorded, report = _run_recording_specs(CLASSES, (32, 40), tmp_path, monkeypatch)
    assert code == 0
    assert [spec.name for spec in recorded] == ["cnn_rej", "vit_rej"]
    assert all(tuple(spec.input_shape) == (32, 40) for spec in recorded)
    assert [row["name"] for row in report["results"]] == ["cnn_rej", "vit_rej"]
