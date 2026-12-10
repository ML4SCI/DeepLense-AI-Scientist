"""Offline checks for how scripts/run_search_validity.py maps judge ranks onto candidates.

Regression for issue #188: the script looked up ``ranking.index(names.index(name))``
over the full ``proposed`` list, which gave wrong ranks or crashed when a candidate
was dropped before judging, left unranked by the judge, or proposed in a later round.
"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

import pytest

from dlens.agents._architecture_search import (
    ArchitectureGenerator,
    ArchitectureJudge,
    ArchitectureSearch,
)
from dlens.agents._scripted_search import make_scripted_generator, make_scripted_judge
from dlens.schemas._downstream import DatasetRef
from dlens.tools._inference import MockInferBackend
from dlens.tools._training import MockTrainBackend
from scripts.run_search_validity import SearchRecordError, resolve_round1

DOCS = Path(__file__).resolve().parents[1] / "docs"


def _load(name: str) -> dict:
    d = json.loads((DOCS / name).read_text())
    return d["search"] if "search" in d else d


def _spec(name, depths, widths):
    return {"name": name, "family": "cnn", "input_shape": (150, 150), "channels": 1,
            "num_classes": 3, "depths": depths, "widths": widths, "rationale": "x"}


@pytest.fixture(scope="module")
def two_round_search(tmp_path_factory) -> dict:
    """A real 2-round ArchitectureSearch record; round 1 contains one structural duplicate."""
    round1 = [_spec("a", [1, 1], [8, 16]), _spec("a_dup", [1, 1], [8, 16]),
              _spec("b", [2, 2], [8, 16]), _spec("c", [1, 1], [16, 32]),
              _spec("d", [2, 2], [16, 32])]
    round2 = [_spec("e", [3, 3], [8, 16]), _spec("f", [3, 3], [16, 32]),
              _spec("g", [1, 2], [8, 16])]
    ref = DatasetRef(root=str(tmp_path_factory.mktemp("data")),
                     class_names=["no_sub", "cdm", "axion"], image_shape=(150, 150), num_samples=3)
    result = asyncio.run(ArchitectureSearch(
        generator=ArchitectureGenerator(model=make_scripted_generator([round1, round2])),
        judge=ArchitectureJudge(model=make_scripted_judge([3, 2, 1, 0])),
        train_backend=MockTrainBackend(), infer_backend=MockInferBackend(),
        num_candidates=5, top_k=2, rounds=2, candidate_epochs=1,
    ).search(task_description="t", train_ref=ref, val_ref=ref))
    return json.loads(json.dumps(result.model_dump(mode="json")))


def test_multi_round_record_with_a_dropped_duplicate(two_round_search):
    rec = two_round_search["round_records"][0]
    assert rec["dropped_duplicate"] == ["a_dup"]
    assert rec["judge_ranking"] == [3, 2, 1, 0]

    r1 = resolve_round1(two_round_search)

    # The judge saw [a, b, c, d]; ranking [3, 2, 1, 0] puts d first and a last.
    assert [c["name"] for c in r1["judged"]] == ["a", "b", "c", "d"]
    assert r1["ranks"] == {"d": 1, "c": 2, "b": 3, "a": 4}
    assert "a_dup" not in r1["ranks"]
    assert r1["unranked"] == []
    # Later-round candidates are reported, not treated as rejected by round 1's judge.
    assert r1["other_round_candidates"] == ["e", "f", "g"]
    shortlisted = {e["name"] for e in r1["shortlist"]}
    assert shortlisted == {"d", "c"}
    rejected = [c["name"] for c in r1["judged"] if c["name"] not in shortlisted]
    assert rejected == ["a", "b"]


def test_unranked_candidate_in_the_recorded_ai_scientist_run():
    sec = _load("ai_scientist_run.json")
    assert len(sec["judge_ranking"]) == 9 and len(sec["proposed"]) == 10

    r1 = resolve_round1(sec)

    assert r1["unranked"] == ["cnn_small_deep"]
    assert "cnn_small_deep" not in r1["ranks"]
    assert sorted(r1["ranks"].values()) == list(range(1, 10))
    # Position 0 in the ranking is the judge's first choice.
    first = sec["proposed"][sec["judge_ranking"][0]]["name"]
    assert r1["ranks"][first] == 1
    assert r1["other_round_candidates"] == []


def test_published_paper_run_ranks_are_unchanged():
    sec = _load("paper_run.json")
    names = [c["name"] for c in sec["proposed"]]

    r1 = resolve_round1(sec)

    # With nothing dropped or unranked, the result equals the old direct lookup.
    assert [c["name"] for c in r1["judged"]] == names
    assert r1["unranked"] == []
    assert r1["ranks"] == {n: sec["judge_ranking"].index(i) + 1 for i, n in enumerate(names)}
    shortlist = {e["name"] for e in sec["rounds"][0]}
    assert {e["name"] for e in r1["shortlist"]} == shortlist


def test_unbuildable_candidates_recorded_at_top_level_are_not_ranked():
    sec = {
        "proposed": [_spec("a", [1], [8]), _spec("broken", [1], [8]), _spec("b", [2], [8])],
        "dropped_unbuildable": ["broken"],
        "judge_ranking": [1, 0],
        "rounds": [[{"name": "b", "val_accuracy": 0.5}]],
    }

    r1 = resolve_round1(sec)

    assert r1["ranks"] == {"b": 1, "a": 2}
    assert "broken" not in r1["ranks"]


def test_inconsistent_ranking_gives_a_clear_error_not_a_crash():
    sec = {
        "proposed": [_spec("a", [1], [8]), _spec("b", [2], [8])],
        "judge_ranking": [0, 5],
        "rounds": [[{"name": "a", "val_accuracy": 0.5}]],
    }
    with pytest.raises(SearchRecordError, match="judge_ranking"):
        resolve_round1(sec)
