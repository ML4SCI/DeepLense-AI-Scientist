"""Behavioural tests for the rank-validity helpers (``dlens.tools._rank_validity``).

Reference values for tau-b and Spearman come from SciPy 1.18.1
(``kendalltau(variant="b")`` and ``spearmanr``); SciPy is not a project dependency.
Selection metrics are checked against brute-force enumeration.
"""

from __future__ import annotations

import itertools
import math
import random
import statistics

import pytest

from dlens.tools._rank_validity import (
    _average_ranks,
    evaluate_ranking,
    judge_ranks,
    kendall_tau_b,
    paired_bootstrap_ci,
    precision_at_k,
    random_baseline,
    regret_at_k,
    spearman_rho,
)

NAN = float("nan")

# name: (x, y, scipy tau-b, scipy spearman)
SCIPY_CASES = {
    "ties_both": ([1, 2, 2, 3, 3, 3, 4, 5], [1, 1, 2, 2, 3, 4, 4, 4],
                  0.8086937042208113, 0.8789987222126162),
    "ties_x": ([1, 1, 1, 2, 3, 4], [3, 1, 2, 5, 4, 6], 0.7453559924999299, 0.8804062740424288),
    "no_ties": ([0.1, 0.9, 0.4, 0.7, 0.2, 0.8], [0.3, 0.95, 0.5, 0.6, 0.1, 0.7],
                0.8666666666666666, 0.942857142857143),
    "reversed": ([1, 2, 3, 4, 5], [5, 4, 3, 2, 1], -1.0, -1.0),
    "mixed": ([3, 1, 4, 1, 5, 9, 2, 6], [2, 7, 1, 8, 2, 8, 1, 8],
              0.16051447078102563, 0.19885368120992467),
}
X10 = [0.1, 0.9, 0.4, 0.7, 0.2, 0.8, 0.5, 0.3, 0.6, 0.0]
Y10 = [0.2, 0.8, 0.3, 0.9, 0.1, 0.6, 0.7, 0.5, 0.4, 0.0]


def _brute_tau_b(x, y):
    c = d = tx = ty = 0
    for i, j in itertools.combinations(range(len(x)), 2):
        sx = (x[i] > x[j]) - (x[i] < x[j])
        sy = (y[i] > y[j]) - (y[i] < y[j])
        if sx and sy:
            c, d = (c + 1, d) if sx == sy else (c, d + 1)
        elif sx:
            tx += 1
        elif sy:
            ty += 1
    den = math.sqrt((c + d + tx) * (c + d + ty))
    return (c - d) / den if den else NAN


def _same(a, b):
    return (math.isnan(a) and math.isnan(b)) or a == pytest.approx(b, abs=1e-12)


# ------------------------------- agreement ---------------------------------- #


@pytest.mark.parametrize("name", sorted(SCIPY_CASES))
def test_tau_b_and_spearman_match_scipy_reference(name):
    x, y, tau, rho = SCIPY_CASES[name]
    assert kendall_tau_b(x, y) == pytest.approx(tau, abs=1e-12)
    assert kendall_tau_b(y, x) == pytest.approx(tau, abs=1e-12)  # symmetric
    assert spearman_rho(x, y) == pytest.approx(rho, abs=1e-12)


def test_tau_b_matches_a_brute_force_count_on_random_tied_data():
    rng = random.Random(3)
    for _ in range(300):
        n = rng.randint(2, 10)
        x = [rng.randint(0, 3) for _ in range(n)]
        y = [rng.randint(0, 3) for _ in range(n)]
        assert _same(kendall_tau_b(x, y), _brute_tau_b(x, y))


def test_without_ties_tau_b_equals_the_tau_a_formula():
    # The E2 script's previous Kendall tau (no tie handling) is reproduced exactly.
    rng = random.Random(4)
    pairs = list(itertools.combinations(range(8), 2))
    for _ in range(100):
        a, b = list(range(8)), list(range(8))
        rng.shuffle(b)
        c = sum((a[i] - a[j]) * (b[i] - b[j]) > 0 for i, j in pairs)
        d = sum((a[i] - a[j]) * (b[i] - b[j]) < 0 for i, j in pairs)
        assert kendall_tau_b(a, b) == pytest.approx((c - d) / len(pairs), abs=1e-12)


@pytest.mark.parametrize("fn", [kendall_tau_b, spearman_rho])
@pytest.mark.parametrize("x, y", [([1, 2, 3], [5, 5, 5]), ([2, 2, 2], [1, 2, 3]), ([1], [1]), ([], [])])
def test_undefined_cases_return_nan(fn, x, y):
    assert math.isnan(fn(x, y))


@pytest.mark.parametrize("fn", [kendall_tau_b, spearman_rho])
@pytest.mark.parametrize("x, y", [
    ([1, 2, 3], [1, 2]), ([1, 2, NAN], [1, 2, 3]), ([1, 2, math.inf], [1, 2, 3]),
    ([1, 2, None], [1, 2, 3]), ([1, 2, True], [1, 2, 3]), ([1, 2, "3"], [1, 2, 3]),
])
def test_primitives_reject_bad_input(fn, x, y):
    with pytest.raises(ValueError):
        fn(x, y)


def test_average_ranks_share_the_mean_rank_for_ties():
    assert _average_ranks([10, 20, 20, 30]) == [1.0, 2.5, 2.5, 4.0]
    assert _average_ranks([5, 5, 5]) == [2.0, 2.0, 2.0]
    assert _average_ranks([]) == []


# ------------------------------- bootstrap ---------------------------------- #


def test_bootstrap_is_deterministic_and_seed_dependent():
    a = paired_bootstrap_ci(X10, Y10, n_boot=300, seed=7)
    assert a == paired_bootstrap_ci(X10, Y10, n_boot=300, seed=7)
    assert a != paired_bootstrap_ci(X10, Y10, n_boot=300, seed=8)


def test_bootstrap_interval_is_ordered_and_contains_the_estimate():
    ci = paired_bootstrap_ci(X10, Y10, n_boot=500)
    assert -1 <= ci["lo"] <= kendall_tau_b(X10, Y10) <= ci["hi"] <= 1
    assert ci["n_valid"] + ci["n_undefined"] == ci["n_boot"] == 500
    assert ci["seed"] == 0 and ci["alpha"] == 0.05


def test_bootstrap_matches_an_independent_replay_of_the_documented_procedure():
    rng = random.Random(11)
    taus = []
    for _ in range(200):
        idx = [rng.randrange(10) for _ in range(10)]
        tau = _brute_tau_b([X10[i] for i in idx], [Y10[i] for i in idx])
        if not math.isnan(tau):
            taus.append(tau)
    taus.sort()
    m = len(taus)
    ci = paired_bootstrap_ci(X10, Y10, n_boot=200, seed=11)
    assert (ci["lo"], ci["hi"]) == (taus[int(0.025 * (m - 1))], taus[int(0.975 * (m - 1) + 0.5)])


def test_bootstrap_counts_undefined_replicates():
    # One distinct x value among five is common after resampling: many replicates are constant in x.
    ci = paired_bootstrap_ci([0, 0, 0, 0, 1], [1, 2, 3, 4, 5], n_boot=400, min_valid_frac=0.0)
    assert ci["n_undefined"] > 0 and ci["n_valid"] + ci["n_undefined"] == 400


def test_bootstrap_returns_none_when_too_small_or_mostly_undefined():
    assert paired_bootstrap_ci([1, 2, 3, 4], [1, 2, 3, 4]) is None  # n < 5
    assert paired_bootstrap_ci([1, 2, 3, 4], [1, 2, 3, 4], min_n=2) is not None
    assert paired_bootstrap_ci([1] * 6, list(range(6))) is None  # always undefined
    assert paired_bootstrap_ci([1] * 6, list(range(6)), min_valid_frac=0.0) is None
    assert paired_bootstrap_ci([0] * 7 + [1], list(range(8)), n_boot=300, min_valid_frac=0.9) is None
    assert paired_bootstrap_ci(X10, Y10, n_boot=50, min_valid_frac=0) is not None
    assert paired_bootstrap_ci(X10, Y10, n_boot=50, min_valid_frac=1) is not None


@pytest.mark.parametrize(
    "kwargs",
    [
        {"n_boot": 0},
        {"n_boot": 1.5},
        {"alpha": 0.0},
        {"alpha": 1.0},
        {"seed": "a"},
        {"min_n": 0},
        {"min_n": True},
        {"min_valid_frac": -0.1},
        {"min_valid_frac": 1.5},
        {"min_valid_frac": float("nan")},
        {"min_valid_frac": True},
    ],
)
def test_bootstrap_rejects_bad_parameters(kwargs):
    with pytest.raises(ValueError):
        paired_bootstrap_ci(X10, Y10, **kwargs)


# ---------------------------- selection metrics ----------------------------- #


def _top_k(scores, k):
    return sorted(range(len(scores)), key=lambda i: (-scores[i], i))[:k]


def _reference(obj, k):
    cut = sorted(obj, reverse=True)[k - 1]
    return {i for i in range(len(obj)) if obj[i] >= cut}


def test_regret_and_precision_basic_cases():
    obj = [0.5, 0.6, 0.7, 0.8, 0.9]
    worst_first = [5, 4, 3, 2, 1]  # the judge ranks the best item last
    assert regret_at_k(obj, obj, 1) == 0 and precision_at_k(obj, obj, 2) == 1.0
    assert regret_at_k(worst_first, obj, 1) == pytest.approx(0.4)
    assert regret_at_k(worst_first, obj, 4) == pytest.approx(0.1)
    assert regret_at_k(worst_first, obj, 5) == 0
    assert precision_at_k(worst_first, obj, 2) == 0.0


def test_ties_at_the_cut_are_handled_deterministically():
    obj = [0.9, 0.8, 0.8, 0.1]  # k=2: both 0.8 values reach the cut
    assert precision_at_k([3, 2, 1, 0], obj, 2) == precision_at_k([3, 1, 2, 0], obj, 2) == 1.0
    obj = [0.1, 0.9, 0.5]  # tied scores go to the lower index
    assert regret_at_k([1, 1, 1], obj, 1) == pytest.approx(0.8)
    assert regret_at_k([1, 1, 1], obj, 2) == 0


def test_selection_metrics_match_brute_force_on_random_pools():
    rng = random.Random(5)
    for _ in range(200):
        n = rng.randint(1, 8)
        scores = [rng.randint(0, 3) for _ in range(n)]
        obj = [rng.randint(0, 5) / 5 for _ in range(n)]
        for k in range(1, n + 1):
            chosen = _top_k(scores, k)
            assert regret_at_k(scores, obj, k) == pytest.approx(max(obj) - max(obj[i] for i in chosen))
            assert precision_at_k(scores, obj, k) == pytest.approx(len(set(chosen) & _reference(obj, k)) / k)


def test_random_baseline_equals_the_average_over_every_subset():
    rng = random.Random(6)
    for _ in range(60):
        n = rng.randint(1, 8)
        obj = [rng.randint(0, 4) / 4 for _ in range(n)]
        for k in range(1, n + 1):
            subsets = list(itertools.combinations(range(n), k))
            base = random_baseline(obj, k)
            assert base["expected_regret"] == pytest.approx(
                statistics.fmean(max(obj) - max(obj[i] for i in s) for s in subsets), abs=1e-12)
            assert base["expected_precision"] == pytest.approx(
                statistics.fmean(len(set(s) & _reference(obj, k)) / k for s in subsets), abs=1e-12)
            assert base["p_best_in_selection"] == pytest.approx(k / n)


def test_random_baseline_extremes_and_numerical_stability():
    obj = [0.2, 0.4, 0.9]
    assert random_baseline(obj, 3)["expected_regret"] == pytest.approx(0)
    assert random_baseline(obj, 1)["expected_regret"] == pytest.approx(0.9 - statistics.fmean(obj))
    assert random_baseline([0.5, 0.5], 1)["expected_regret"] == 0  # constant objective
    big = random_baseline([i / 2000 for i in range(2000)], 1000)  # C(2000, 1000) overflows a float
    assert 0 <= big["expected_regret"] < 0.001
    assert math.isfinite(random_baseline([1e300] * 3, 2)["expected_regret"])


@pytest.mark.parametrize("k", [0, -1, 4, 2.5, True, "1", None])
def test_selection_metrics_reject_invalid_k(k):
    scores, obj = [1, 2, 3], [0.1, 0.2, 0.3]
    for call in (lambda: regret_at_k(scores, obj, k), lambda: precision_at_k(scores, obj, k),
                 lambda: random_baseline(obj, k)):
        with pytest.raises(ValueError):
            call()


@pytest.mark.parametrize("call", [
    lambda: regret_at_k([1, 2], [0.1], 1),
    lambda: regret_at_k([1, 2], [0.1, NAN], 1),
    lambda: random_baseline([], 1),
    lambda: random_baseline([0.1, None], 1),
])
def test_selection_metrics_reject_bad_pools(call):
    with pytest.raises(ValueError):
        call()


# ----------------------------- evaluate_ranking ----------------------------- #


def test_complete_pool_reports_agreement_and_selection():
    rep = evaluate_ranking(X10, Y10, 4, 10, n_boot=200)
    assert rep["pool_complete"] and rep["n_evaluated"] == 10 and rep["n_invalid_dropped"] == 0
    ag, sel = rep["agreement_on_evaluated"], rep["full_pool_selection"]
    assert ag["kendall_tau_b"] == pytest.approx(kendall_tau_b(X10, Y10))
    assert ag["spearman_rho"] == pytest.approx(spearman_rho(X10, Y10))
    assert ag["tau_ci95"]["n_boot"] == 200
    assert sel["available"] and sel["k"] == 4
    assert sel["regret_at_k"] == pytest.approx(regret_at_k(X10, Y10, 4))
    assert sel["precision_at_k"] == pytest.approx(precision_at_k(X10, Y10, 4))
    assert sel["random_baseline"] == random_baseline(Y10, 4)
    assert rep["not_assessed"] and not rep["warnings"]
    assert "permutation" not in str(rep)


def test_incomplete_pool_withholds_selection_metrics():
    scores = X10[:8] + [None, 0.5]  # one candidate has no score, one has no objective
    obj = Y10[:8] + [0.4, NAN]
    rep = evaluate_ranking(scores, obj, 3, 12, n_boot=100)
    assert not rep["pool_complete"]
    assert rep["n_evaluated"] == 8 and rep["n_invalid_dropped"] == 2
    assert rep["full_pool_selection"]["available"] is False
    assert "8 of 12" in rep["full_pool_selection"]["reason"]
    assert "regret_at_k" not in rep["full_pool_selection"]
    assert rep["agreement_on_evaluated"]["kendall_tau_b"] == pytest.approx(kendall_tau_b(X10[:8], Y10[:8]))


def test_unevaluated_candidates_count_against_completeness():
    # 12 candidates exist but only 10 were measured
    assert evaluate_ranking(X10, Y10, 3, 12)["full_pool_selection"]["available"] is False


def test_small_and_degenerate_pools():
    one = evaluate_ranking([1.0], [0.5], 1, 1)
    assert one["agreement_on_evaluated"] == {} and one["full_pool_selection"]["regret_at_k"] == 0
    assert any("fewer than 2" in w for w in one["warnings"])

    four = evaluate_ranking([4, 3, 2, 1], [0.4, 0.3, 0.2, 0.1], 2, 4)
    assert four["agreement_on_evaluated"]["kendall_tau_b"] == pytest.approx(1.0)
    assert four["agreement_on_evaluated"]["tau_ci95"] is None
    assert any("no bootstrap interval" in w for w in four["warnings"])

    const = evaluate_ranking([1] * 6, [0.1, 0.2, 0.3, 0.4, 0.5, 0.6], 2, 6)
    assert math.isnan(const["agreement_on_evaluated"]["kendall_tau_b"])
    assert any("tau undefined" in w for w in const["warnings"])
    assert any("tie at the top-k cut" in w for w in const["warnings"])

    empty = evaluate_ranking([None, None], [None, None], 1, 2)
    assert empty["n_evaluated"] == 0 and empty["full_pool_selection"]["available"] is False


def test_evaluate_ranking_is_deterministic():
    assert evaluate_ranking(X10, Y10, 3, 10, seed=2, n_boot=150) == \
        evaluate_ranking(X10, Y10, 3, 10, seed=2, n_boot=150)


@pytest.mark.parametrize("args, kwargs", [
    (([1, 2], [1], 1, 2), {}),                                   # length mismatch
    (([1, 2, 3], [1, 2, 3], 1, 2), {}),                          # total below the number given
    (([1, 2, 3], [1, 2, 3], 0, 3), {}),                          # k < 1
    (([1, 2, 3], [1, 2, 3], 4, 3), {}),                          # k > total
    (([1, 2, 3], [1, 2, 3], 1, 3), {"ids": ["a", "a", "b"]}),    # duplicate ids
    (([1, 2, 3], [1, 2, 3], 1, 3), {"ids": ["a", "b"]}),         # ids too short
    (([1, 2], [1, 2], 1, 2), {"ids": [["a"], ["b"]]}),           # unhashable ids
    (([1, "a"], [1, 2], 1, 2), {}),                              # non-numeric value
    (([1, True], [1, 2], 1, 2), {}),                             # bool value
])
def test_evaluate_ranking_rejects_bad_arguments(args, kwargs):
    with pytest.raises(ValueError):
        evaluate_ranking(*args, **kwargs)


def test_evaluate_ranking_accepts_matching_ids():
    assert evaluate_ranking([1, 2, 3], [1, 2, 3], 1, 3, ids=["a", "b", "c"])["pool_complete"]


# --------------------------------------------------------------------------- #
# judge_ranks
# --------------------------------------------------------------------------- #


def _cands(*names):
    return [{"name": n} for n in names]


def test_judge_ranks_legacy_record():
    search = {"proposed": _cands("a", "b", "c"), "judge_ranking": [2, 0, 1]}
    assert judge_ranks(search) == {"a": 2, "b": 3, "c": 1}


def test_judge_ranks_unranked_candidate_maps_to_none():
    search = {"proposed": _cands("a", "b", "c"), "judge_ranking": [2, 0]}
    assert judge_ranks(search) == {"a": 2, "b": None, "c": 1}


def test_judge_ranks_skip_dropped_candidates():
    # The judge saw [a, c, d]; index 1 is c, not b.
    search = {"proposed": _cands("a", "b", "c", "d"), "dropped_unbuildable": ["b"],
              "judge_ranking": [1, 2, 0]}
    assert judge_ranks(search) == {"a": 3, "c": 1, "d": 2}


def test_judge_ranks_read_round_one_record():
    first = {"proposed": _cands("a", "a_dup", "b", "x"), "dropped_unbuildable": ["x"],
             "dropped_duplicate": ["a_dup"], "judge_ranking": [1, 0]}
    later = {"proposed": _cands("e"), "judge_ranking": [0]}
    search = {"proposed": _cands("a", "a_dup", "b", "x", "e"), "judge_ranking": [1, 0],
              "round_records": [first, later]}
    assert judge_ranks(search) == {"a": 2, "b": 1}


@pytest.mark.parametrize("rounds_key", ["rounds", "shortlist_rounds"])
def test_judge_ranks_reject_multiple_rounds_without_round_records(rounds_key):
    search = {
        "candidates": _cands("a", "a_dup", "b", "c", "d", "e", "f", "g"),
        "dropped_unbuildable": [],
        "judge_ranking": [3, 2, 1, 0],
        rounds_key: [[{"name": "d"}, {"name": "c"}], [{"name": "g"}, {"name": "f"}]],
    }
    with pytest.raises(ValueError, match="multiple shortlist rounds.*no round_records"):
        judge_ranks(search)
def test_judge_ranks_skip_build_failure_from_a_real_search(monkeypatch):
    import asyncio

    import dlens.agents._architecture_search as arch
    from dlens.agents._architecture_search import (
        ArchitectureGenerator,
        ArchitectureJudge,
        ArchitectureSearch,
    )
    from dlens.agents._scripted_search import make_scripted_generator, make_scripted_judge
    from dlens.schemas._downstream import DatasetRef
    from dlens.tools._inference import MockInferBackend
    from dlens.tools._training import MockTrainBackend

    def spec(name, depths, widths):
        return {"name": name, "family": "cnn", "input_shape": (16, 16), "channels": 1,
                "num_classes": 2, "depths": depths, "widths": widths, "rationale": "x"}

    batch = [spec("a", [1, 1], [8, 16]), spec("boom", [2, 2], [8, 16]),
             spec("b", [1, 1], [16, 32]), spec("c", [2, 2], [16, 32]),
             spec("d", [1, 2], [8, 16])]

    def params_m(candidate):
        if candidate.name == "boom":
            raise RuntimeError("cannot build boom")
        return 0.1

    monkeypatch.setattr(arch, "_params_m", params_m)
    ref = DatasetRef(root="unused", class_names=["x", "y"], image_shape=(16, 16),
                     num_samples=8)
    search = ArchitectureSearch(
        generator=ArchitectureGenerator(model=make_scripted_generator([batch])),
        judge=ArchitectureJudge(model=make_scripted_judge([3, 2, 1, 0])),
        train_backend=MockTrainBackend(), infer_backend=MockInferBackend(),
        num_candidates=5, top_k=2, rounds=1, candidate_epochs=2,
    )
    result = asyncio.run(search.search(task_description="x", train_ref=ref, val_ref=ref))
    payload = result.model_dump(mode="json")

    assert [(f["name"], f["stage"]) for f in payload["round_records"][0]["failed"]] == [
        ("boom", "build")
    ]
    # The judge saw [a, b, c, d] and ranked d > c > b > a; boom was never judged.
    assert judge_ranks(payload) == {"a": 4, "b": 3, "c": 2, "d": 1}


def test_judge_ranks_skip_probe_failure():
    first = {"proposed": _cands("a", "boom", "b", "c"),
             "failed": [{"name": "boom", "stage": "probe"}],
             "judge_ranking": [2, 1, 0]}
    assert judge_ranks({"round_records": [first]}) == {"a": 3, "b": 2, "c": 1}


def test_judge_ranks_keep_evaluate_failure_ranked():
    first = {"proposed": _cands("a", "boom", "b", "c"),
             "failed": [{"name": "boom", "stage": "evaluate"}],
             "judge_ranking": [3, 2, 1, 0]}
    assert judge_ranks({"round_records": [first]}) == {"a": 4, "boom": 3, "b": 2, "c": 1}


def test_judge_ranks_repeated_index_keeps_first_position():
    search = {"proposed": _cands("a", "b", "c"), "judge_ranking": [1, 1, 0, 2]}
    assert judge_ranks(search) == {"a": 2, "b": 1, "c": 3}


def test_judge_ranks_accept_one_shot_iterator():
    search = {"proposed": _cands("a", "b"), "judge_ranking": iter([1, 0])}
    assert judge_ranks(search) == {"a": 2, "b": 1}


@pytest.mark.parametrize(
    "ranking",
    [[0, 3], [0, -1], [0, True], [0, 1.0],
     [1, 0, True], [1, 0, 1.0], [0, False], [0, 0.0], [0, [1]]],
)
def test_judge_ranks_reject_index_outside_judged_list(ranking):
    with pytest.raises(ValueError, match="outside the 3 judged"):
        judge_ranks({"proposed": _cands("a", "b", "c"), "judge_ranking": ranking})


def test_judge_ranks_reject_duplicate_names():
    with pytest.raises(ValueError, match="not unique"):
        judge_ranks({"proposed": _cands("a", "a"), "judge_ranking": [0, 1]})
