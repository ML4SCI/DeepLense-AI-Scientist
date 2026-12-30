"""Home-directory expansion regressions for analysis script path arguments (#1163)."""

from __future__ import annotations


import pytest

from scripts import analyze_search_validity as asv
from scripts import check_budget_fairness as cbf
from scripts import audit_dataset_splits as ads
from scripts import gen_model1_distribution_shift as gen
from scripts import eval_model1_distribution_shift as ev


@pytest.fixture
def home_and_cwd(tmp_path, monkeypatch):
    home = tmp_path / "home"
    cwd = tmp_path / "work"
    home.mkdir()
    cwd.mkdir()
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("USERPROFILE", str(home))
    monkeypatch.chdir(cwd)
    return home, cwd


def test_analyze_search_validity_docs(home_and_cwd, monkeypatch):
    home, cwd = home_and_cwd
    recorded = {}

    def fake_check(docs):
        recorded["docs"] = docs
        return 0

    monkeypatch.setattr(asv, "check", fake_check)
    assert asv.main(["--check", "--docs=~/docs"]) == 0
    assert recorded["docs"] == home / "docs"


def test_check_budget_fairness_docs(home_and_cwd, monkeypatch):
    home, cwd = home_and_cwd
    recorded = {}

    def fake_published(path):
        recorded["path"] = path
        return {}

    monkeypatch.setattr(cbf, "_published_figures", fake_published)
    monkeypatch.setattr(cbf, "calculate_figures", lambda d: {})
    assert cbf.main(["--docs=~/docs"]) == 0
    assert recorded["path"] == home / "docs" / "BUDGET_FAIRNESS.md"


def test_audit_dataset_splits_split(home_and_cwd):
    home, cwd = home_and_cwd
    name, path = ads.parse_split("train=~/train")
    assert name == "train"
    assert path == home / "train"


def test_gen_model1_output(home_and_cwd):
    home, cwd = home_and_cwd
    args = gen._parse_args(["~/genout"])
    assert args.output == home / "genout"
    # destination should not refuse an expanded path outside the repo.
    gen.destination(str(args.output))
    assert gen.destination("~/genout") == (home / "genout").resolve()


@pytest.mark.parametrize(("argv", "name"), [
    (["~/x"], "output"),
    (["out", "--train-dir=~/x"], "train_dir"),
    (["out", "--benchmark-dir=~/x"], "benchmark_dir"),
    (["out", "--checkpoints-dir=~/x"], "checkpoints_dir"),
])
def test_eval_model1_paths(home_and_cwd, argv, name):
    home, _ = home_and_cwd
    assert getattr(ev._parse_args(argv), name) == home / "x"
