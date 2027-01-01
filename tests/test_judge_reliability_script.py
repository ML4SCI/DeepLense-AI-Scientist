"""Offline checks that scripts/run_judge_reliability.py keeps its E2 numbers.

The script's ``kendall_tau`` now delegates to the shared tau-b helper. These tests
read the published E2 artifact without changing it.
"""

from __future__ import annotations
import os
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
import scripts.run_multi_seed as multi_seed
from dlens.agents._scripted_search import make_scripted_generator, make_scripted_judge
from dlens.schemas._downstream import DatasetRef
from dlens.tools._inference import MockInferBackend
from dlens.tools._training import MockTrainBackend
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


def _run_e2_with(monkeypatch, tmp_path, outputs):
    """Run E2 for len(outputs) trials; an Exception in ``outputs`` makes that trial fail."""
    trials = list(outputs)
    outputs = iter(trials)

    class _StubJudge:
        def __init__(self, **kwargs):
            pass

        async def arun(self, prompt):
            item = next(outputs)
            if isinstance(item, Exception):
                raise item
            return SimpleNamespace(output=SimpleNamespace(ranking=item, reasoning=""))

    monkeypatch.setattr(search_module, "ArchitectureJudge", _StubJudge)
    monkeypatch.setattr(models_module, "OpenAIModel", lambda **kwargs: None)
    source = tmp_path / "metrics.json"
    source.write_text(json.dumps({
        "candidates": [{"name": f"cnn_{i}", "family": "cnn", "depths": [1, 1],
                        "widths": [8, 8 + i]} for i in range(10)],
        "judge_ranking": [],
    }))
    out = tmp_path / "e2.json"
    monkeypatch.setattr("sys.argv", [
        "run_judge_reliability.py", "--out", str(out), "--trials", str(len(trials)), "--source", str(source),
    ])
    return asyncio.run(script.main()), json.loads(out.read_text())


def test_main_exits_1_when_every_trial_fails(monkeypatch, tmp_path, capsys):
    down = RuntimeError("provider down")
    code, result = _run_e2_with(monkeypatch, tmp_path, [down, down])
    assert code == 1
    assert "no successful trial" in capsys.readouterr().err
    assert all("error" in r for r in result["runs"])
    assert (result["summary"]["n_rankings"], result["summary"]["attempted"]) == (0, 2)
    assert result["summary"]["kendall_tau_mean"] is None


def test_main_exits_0_and_counts_attempts_when_some_trials_fail(monkeypatch, tmp_path):
    (tmp_path / "e2.json").write_bytes(b"previous report")
    code, result = _run_e2_with(monkeypatch, tmp_path, [RuntimeError("down"), list(range(10))])
    assert code == 0
    assert (result["summary"]["n_rankings"], result["summary"]["attempted"]) == (1, 2)


def _cand(name, width, **changes):
    return {"name": name, "family": "cnn", "input_shape": (150, 150), "channels": 1,
            "num_classes": 3, "depths": [1, 1], "widths": [8, width], "rationale": "", **changes}


# The judge sees cnn_a and cnn_b, and ranks cnn_b only. It never sees the default-size
# candidate and the repeat in round 1, or round 2's candidates.
ROUND_1 = [_cand("default_size", 8, depths=None, widths=None), _cand("cnn_a", 16),
           _cand("repeat_of_a", 16), _cand("cnn_b", 24)]
ROUND_2 = [_cand("cnn_c", 32), _cand("cnn_d", 40)]


def _experiment_b(monkeypatch, tmp_path, batches, n_train=600, n_val=200):
    """Run Experiment B offline: its metrics, its search record and the judge's prompts."""
    prompts = []

    class _Judge(search_module.ArchitectureJudge):
        def __init__(self, **kwargs):
            super().__init__(model=make_scripted_judge([1]))

        async def arun(self, prompt):
            prompts.append(prompt)
            return await super().arun(prompt)

    async def tune_and_test(**kwargs):
        return {}

    monkeypatch.setattr(multi_seed, "ArchitectureGenerator", lambda model: (
        search_module.ArchitectureGenerator(model=make_scripted_generator(batches))))
    monkeypatch.setattr(multi_seed, "ArchitectureJudge", _Judge)
    monkeypatch.setattr(multi_seed, "TorchTrainBackend", lambda **kwargs: MockTrainBackend())
    monkeypatch.setattr(multi_seed, "TorchInferBackend", MockInferBackend)
    monkeypatch.setattr(multi_seed, "tune_and_test", tune_and_test)
    classes = ["no_sub", "cdm", "axion"]
    train, val = (DatasetRef(root=str(tmp_path), class_names=classes, image_shape=(150, 150),
                             num_samples=n) for n in (n_train, n_val))
    args = SimpleNamespace(
        pipeline_runs=1, seeds=[0], num_candidates=4, top_k=2, rounds=len(batches),
        refine_variants=2, candidate_epochs=1, tune_epochs=1, tune_iterations=1, test_root="",
    )
    asyncio.run(multi_seed.experiment_b(args, classes, train, val, None, "fake", str(tmp_path)))
    run_dir = tmp_path / "experiment_b" / "expB_run0_seed0"
    return (json.loads((run_dir / "metrics.json").read_text()),
            json.loads((run_dir / "search_trajectory.json").read_text()), prompts)


def _e2(monkeypatch, tmp_path, record, top_k=2):
    """Run one E2 trial on ``record``: its report and the prompt the judge got."""
    prompts = []

    class _StubJudge:
        def __init__(self, **kwargs):
            pass

        async def arun(self, prompt):
            prompts.append(prompt)
            return SimpleNamespace(output=SimpleNamespace(ranking=[0], reasoning=""))

    monkeypatch.setattr(search_module, "ArchitectureJudge", _StubJudge)
    monkeypatch.setattr(models_module, "OpenAIModel", lambda **kwargs: None)
    source, out = tmp_path / "source.json", tmp_path / "e2.json"
    source.write_text(json.dumps(record))
    monkeypatch.setattr("sys.argv", [
        "run_judge_reliability.py", "--out", str(out), "--source", str(source),
        "--trials", "1", "--top-k", str(top_k),
    ])
    assert asyncio.run(script.main()) == 0
    return json.loads(out.read_text()), prompts[0]


def test_e2_gives_the_judge_the_prompt_of_a_one_round_search(monkeypatch, tmp_path):
    metrics, _, search_prompts = _experiment_b(monkeypatch, tmp_path, [ROUND_1[:2] + ROUND_1[3:]])
    report, prompt = _e2(monkeypatch, tmp_path, metrics)
    assert prompt == search_prompts[0]
    assert "600 training / 200 validation" in report["task"]
    assert report["task_source"] == "source file"
    assert [c["name"] for c in report["candidates"]] == ["cnn_a", "cnn_b"]
    assert report["recorded_production_ranking"] == [1]


def test_e2_gives_the_judge_the_round_one_prompt_of_a_two_round_search(
    monkeypatch, tmp_path, capsys
):
    metrics, search, search_prompts = _experiment_b(monkeypatch, tmp_path, [ROUND_1, ROUND_2])
    assert len(search_prompts) == 2 and len(metrics["candidates"]) == 6
    # The top-level ranking is round 1's too; change it to see which one E2 records.
    record = {**metrics, "round_records": search["round_records"], "judge_ranking": [0]}
    report, prompt = _e2(monkeypatch, tmp_path, record)
    assert prompt == search_prompts[0]
    assert [c["name"] for c in report["candidates"]] == ["cnn_a", "cnn_b"]
    assert report["recorded_production_ranking"] == [1]
    with pytest.raises(SystemExit):
        _e2(monkeypatch, tmp_path, record, top_k=3)
    assert "must be between 1 and 2, the number of candidates" in capsys.readouterr().err


def test_e2_uses_the_pilots_task_text_when_the_file_has_none(monkeypatch, tmp_path, capsys):
    _, search, search_prompts = _experiment_b(
        monkeypatch, tmp_path, [ROUND_1, ROUND_2], n_train=7200, n_val=1800)
    report, prompt = _e2(monkeypatch, tmp_path, search)
    assert prompt == search_prompts[0]
    assert report["task"] == script.PILOT_TASK
    assert report["task_source"].startswith("not in the source file")
    assert f"task text: {report['task_source']}" in capsys.readouterr().out


def test_e2_accepts_the_pilots_two_round_file(monkeypatch, tmp_path):
    """It has no round_records, but lists round 1's candidates only, and all are ranked."""
    names = ["cnn_a", "cnn_b", "cnn_c"]
    report, _ = _e2(monkeypatch, tmp_path, {
        "candidates": [_cand(n, 16 + 8 * i) for i, n in enumerate(names)],
        "judge_ranking": [2, 0, 1], "shortlist_rounds": [[], []],
    })
    assert [c["name"] for c in report["candidates"]] == names
    assert report["recorded_production_ranking"] == [2, 0, 1]


@pytest.mark.parametrize("record, message", [
    ({"candidates": ROUND_1[1:2] + ROUND_1[3:] + ROUND_2, "judge_ranking": [1, 0],
      "shortlist_rounds": [[], []]}, "no round_records"),
    ({"proposed": ROUND_1[1:2] + ROUND_1[3:] + ROUND_2, "judge_ranking": [1, 0],
      "rounds": [[], []]}, "no round_records"),
    ({"candidates": [_cand("same", 16), _cand("same", 24)], "judge_ranking": [1, 0]},
     "round-1 candidate names are not unique"),
], ids=["metrics", "search-result", "repeated-name"])
def test_e2_refuses_a_file_that_does_not_show_what_the_judge_saw(
    monkeypatch, tmp_path, capsys, record, message
):
    source, out = tmp_path / "source.json", tmp_path / "e2.json"
    source.write_text(json.dumps(record))
    monkeypatch.setattr(models_module, "OpenAIModel", lambda **kwargs: pytest.fail("built"))
    monkeypatch.setattr("sys.argv", [
        "run_judge_reliability.py", "--out", str(out), "--source", str(source), "--top-k", "2",
    ])
    with pytest.raises(SystemExit) as exc:
        asyncio.run(script.main())
    assert exc.value.code == 2
    err = capsys.readouterr().err
    assert "argument --source: " in err and message in err
    assert not out.exists()


def test_main_refuses_to_overwrite_input(input_and_alias, monkeypatch, capsys):
    source, out = input_and_alias
    before = source.read_bytes()
    monkeypatch.setattr(models_module, "OpenAIModel", lambda **kw: pytest.fail("model built"))
    monkeypatch.setattr("sys.argv", [
        "run_judge_reliability.py", "--source", str(source), "--out", str(out),
    ])
    with pytest.raises(SystemExit) as exc:
        asyncio.run(script.main())
    assert exc.value.code == 2
    assert "--out and --source must be different files" in capsys.readouterr().err
    assert source.read_bytes() == before


def test_main_refuses_to_overwrite_the_published_e2_artifact(monkeypatch, capsys):
    before = E2_ARTIFACT.read_bytes()
    monkeypatch.setattr(models_module, "OpenAIModel", lambda **kwargs: pytest.fail("built"))
    monkeypatch.setattr("sys.argv", ["run_judge_reliability.py", "--out", str(E2_ARTIFACT)])
    with pytest.raises(SystemExit) as exc:
        asyncio.run(script.main())
    assert exc.value.code == 2
    assert "refusing to overwrite the published E2 artifact" in capsys.readouterr().err
    assert E2_ARTIFACT.read_bytes() == before


def test_main_refuses_hard_link_to_published_e2_artifact(
    tmp_path, monkeypatch, capsys
):
    published = tmp_path / "e2_judge.json"
    published.write_bytes(b"published artifact")
    alias = tmp_path / "e2_hardlink.json"

    try:
        os.link(published, alias)
    except OSError as exc:
        pytest.skip(f"hard links not supported here: {exc}")

    monkeypatch.setattr(script, "PUBLISHED_E2_ARTIFACT", published)
    monkeypatch.setattr(
        "sys.argv", ["run_judge_reliability.py", "--out", str(alias)]
    )

    with pytest.raises(SystemExit) as exc:
        asyncio.run(script.main())

    assert exc.value.code == 2
    assert "refusing to overwrite the published E2 artifact" in capsys.readouterr().err
    assert published.read_bytes() == b"published artifact"


def test_main_refuses_different_case_path_on_case_insensitive_fs(
    tmp_path, monkeypatch, capsys
):
    published = tmp_path / "e2_judge.json"
    published.write_bytes(b"published artifact")

    probe = tmp_path / "probe.txt"
    probe.write_text("probe", encoding="utf-8")

    if not (tmp_path / "PROBE.TXT").exists():
        pytest.skip("filesystem is case-sensitive")

    alias = tmp_path / "E2_JUDGE.JSON"

    monkeypatch.setattr(script, "PUBLISHED_E2_ARTIFACT", published)
    monkeypatch.setattr(
        "sys.argv", ["run_judge_reliability.py", "--out", str(alias)]
    )

    with pytest.raises(SystemExit) as exc:
        asyncio.run(script.main())

    assert exc.value.code == 2
    assert "refusing to overwrite the published E2 artifact" in capsys.readouterr().err
    assert published.read_bytes() == b"published artifact"


@pytest.mark.parametrize(
    ("flag", "value", "message"),
    [
        ("--trials", "0", "must be at least 1 (got 0)"),
        ("--trials", "-1", "must be at least 1 (got -1)"),
        ("--top-k", "-1", "must be between 1 and 10, the number of candidates (got -1)"),
        ("--top-k", "0", "must be between 1 and 10, the number of candidates (got 0)"),
        ("--top-k", "11", "must be between 1 and 10, the number of candidates (got 11)"),
    ],
    ids=["zero-trials", "negative-trials", "negative-top-k", "zero-top-k", "top-k-above-count"],
)
def test_main_rejects_invalid_trials_and_top_k(
    tmp_path, monkeypatch, capsys, flag, value, message
):
    source = tmp_path / "metrics.json"
    source.write_text(json.dumps({
        "candidates": [{"name": f"cnn_{i}", "family": "cnn", "depths": [1, 1],
                        "widths": [8, 8 + i]} for i in range(10)],
        "judge_ranking": [],
    }))
    out = tmp_path / "e2.json"
    monkeypatch.setattr(models_module, "OpenAIModel", lambda **kwargs: pytest.fail("built"))
    monkeypatch.setattr("sys.argv", [
        "run_judge_reliability.py", "--out", str(out), "--source", str(source), flag, value,
    ])

    with pytest.raises(SystemExit) as exc:
        asyncio.run(script.main())

    assert exc.value.code == 2
    assert f"argument {flag}: {message}" in capsys.readouterr().err
    assert not out.exists()
