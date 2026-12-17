"""Tests for scripts/analyze_search_validity.py.

Perturbed records live in tmp_path copies. The real docs/ folder is only read, and a
test checks its bytes do not change.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from scripts.analyze_search_validity import REL, compare, kendall_tau_a, main, rebuild

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs"
SCRIPT = ROOT / "scripts" / "analyze_search_validity.py"
E3, E3B = f"{REL}/e3_judge_predictiveness.json", f"{REL}/e3b_full_correlation.json"
FILES = ["paper_run.json", "ai_scientist_run.json", E3, E3B] + [
    f"{REL}/{n}" for n in ("e2_judge.json", "e3b_paper_run.json", "e4_expB_pilot.json")]


@pytest.fixture
def docs(tmp_path):
    for f in FILES:
        (tmp_path / f).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(DOCS / f, tmp_path / f)
    return tmp_path


def edit(docs: Path, name: str, fn) -> None:
    p = docs / name
    d = json.loads(p.read_text())
    fn(d)
    p.write_text(json.dumps(d))


def _child_env(pythonpath: str) -> dict[str, str]:
    """The parent's environment with PYTHONPATH replaced. A bare environment breaks the
    CLI on Windows: without SYSTEMROOT, `import asyncio` fails (WinError 10106), and
    without USERPROFILE, `Path.home()` does."""
    return {**os.environ, "PYTHONPATH": pythonpath}


def run_cli(docs: Path | None = None):
    args = [sys.executable, str(SCRIPT), "--check"] + (["--docs", str(docs)] if docs else [])
    return subprocess.run(args, capture_output=True, text=True, cwd=ROOT,
                          env=_child_env(str(ROOT / "src")))


def test_child_env_keeps_the_environment_and_replaces_pythonpath(monkeypatch):
    monkeypatch.setenv("SYSTEMROOT", r"C:\Windows")
    monkeypatch.setenv("USERPROFILE", r"C:\Users\someone")
    monkeypatch.setenv("PYTHONPATH", "elsewhere")
    env = _child_env("src")
    assert env["PYTHONPATH"] == "src"
    assert env["SYSTEMROOT"] == r"C:\Windows"
    assert env["USERPROFILE"] == r"C:\Users\someone"


def digest() -> dict:
    return {f: hashlib.sha256((DOCS / f).read_bytes()).hexdigest() for f in FILES}


# --- reproduction of the published records -------------------------------------------

def test_cli_reproduces_the_published_records_and_prints_the_assumptions():
    before = digest()
    r = run_cli()
    assert r.returncode == 0, r.stderr
    assert "ok   e3_judge_predictiveness.json" in r.stdout and "ok   e3b_full_correlation.json" in r.stdout
    assert "0 mismatch" in r.stdout and "FAIL" not in r.stdout
    assert "ai_scientist_run: ranks 9 of 10 candidates; unranked: cnn_small_deep" in r.stdout
    assert "Assumptions and unchecked items:" in r.stdout and "tau-a" in r.stdout and "caveat" in r.stdout
    assert "tau-b" not in r.stdout
    assert r.stderr == ""
    assert digest() == before  # published files are byte-for-byte unchanged


def test_rebuilt_values_match_the_stored_ones_field_by_field():
    stored = json.loads((DOCS / E3).read_text())
    e3 = rebuild(DOCS)[Path(E3).name]
    for key in ("paper_run", "ai_scientist_run", "expB_pilot"):
        assert e3[key]["rows"] == stored[key]["rows"]  # names, ranks, scores, accuracies, params
        assert e3[key]["kendall_tau"] == pytest.approx(stored[key]["kendall_tau"], abs=1e-12)
        assert e3[key]["spearman"] == pytest.approx(stored[key]["spearman"], abs=1e-12)
    assert e3["_pooled"]["n"] == 12
    assert e3["_pooled"]["kendall_tau"] == pytest.approx(0.2121212121212, abs=1e-12)  # tau-a, as stored
    assert rebuild(DOCS)[Path(E3B).name]["full_kendall_tau"] == pytest.approx(0.2444444444444)


def test_output_is_deterministic():
    assert run_cli().stdout == run_cli().stdout


def test_tau_a_counts_a_tied_pair_as_neither():
    assert kendall_tau_a([1, 2, 3], [1, 2, 3]) == 1.0
    assert kendall_tau_a([1, 2, 3], [3, 2, 1]) == -1.0
    assert kendall_tau_a([1, 1, 2], [1, 2, 3]) == pytest.approx(2 / 3)
    with pytest.raises(ValueError):
        kendall_tau_a([1], [1])


# --- mismatch detection --------------------------------------------------------------

@pytest.mark.parametrize("name, mutate, field", [
    ("ai_scientist_run.json", lambda d: d["search"]["rounds"][0][0].update(val_accuracy=0.99), "ai_scientist_run.rows"),
    ("paper_run.json", lambda d: d["search"]["judge_ranking"].reverse(), "paper_run.rows[0].name"),
    (E3, lambda d: d["_pooled"].update(kendall_tau=0.2303), "_pooled.kendall_tau"),
    (E3, lambda d: d["paper_run"]["rows"][0].update(name="other"), "paper_run.rows[0].name"),
    (E3, lambda d: d["expB_pilot"].update(judge_top1="x"), "expB_pilot.judge_top1"),
    (E3, lambda d: d["ai_scientist_run"].update(judge_top1_is_best=False), "ai_scientist_run.judge_top1_is_best"),
    (E3, lambda d: d.pop("_pooled"), "_pooled"),  # a stored field that is absent is a mismatch
    (E3B, lambda d: d["rows"].reverse(), "rows[0].name"),
    (E3, lambda d: d["paper_run"]["rows"][0].update(extra=1), "paper_run.rows[0].extra"),  # stored-only field
    (E3B, lambda d: d.update(extra=1), "extra"),
    (E3B, lambda d: d.update(full_kendall_tau=0.0), "full_kendall_tau"),
    (f"{REL}/e4_expB_pilot.json", lambda d: d["judge_ranking"].reverse(), "expB_pilot.rows[0].name"),
])
def test_perturbed_records_fail_with_the_field_named(docs, name, mutate, field):
    edit(docs, name, mutate)
    r = run_cli(docs)
    assert r.returncode == 1
    assert "FAIL" in r.stdout and field in r.stdout and "stored" in r.stdout


def test_a_shorter_ranking_changes_the_scores_and_is_detected(docs, capsys):
    edit(docs, "ai_scientist_run.json", lambda d: d["search"]["judge_ranking"].pop())
    assert main(["--check", "--docs", str(docs)]) == 1
    assert "ai_scientist_run" in capsys.readouterr().out


def test_stored_caveat_text_is_not_compared(docs):
    edit(docs, E3, lambda d: d["_pooled"].update(caveat="edited"))
    assert main(["--check", "--docs", str(docs)]) == 0


def test_missing_dlens_import_does_not_look_like_a_mismatch():
    r = subprocess.run([sys.executable, "-S", str(SCRIPT), "--check"], capture_output=True, text=True, cwd=ROOT,
                       env=_child_env(""))
    assert r.returncode == 2 and "cannot import dlens" in r.stderr and r.stdout == ""


# --- invalid or incomplete inputs: exit 2, never a success report --------------------

@pytest.mark.parametrize("name, mutate", [
    ("paper_run.json", lambda d: d["search"].pop("rounds")),
    ("paper_run.json", lambda d: d["search"]["judge_ranking"].__setitem__(0, 99)),
    ("paper_run.json", lambda d: d["search"]["judge_ranking"].__setitem__(0, -1)),
    ("paper_run.json", lambda d: d["search"]["judge_ranking"].__setitem__(1, d["search"]["judge_ranking"][0])),
    ("paper_run.json", lambda d: d["search"]["proposed"][1].update(name=d["search"]["proposed"][0]["name"])),
    ("paper_run.json", lambda d: d["search"]["rounds"][0][0].update(val_accuracy=float("nan"))),
    ("paper_run.json", lambda d: d["search"]["rounds"][0].append(dict(d["search"]["rounds"][0][0]))),  # repeated name
    ("paper_run.json", lambda d: d.update(search=[1])),  # unexpected shape: still exit 2, not 1
    (f"{REL}/e3b_paper_run.json", lambda d: d["results"][0].update(name="not_a_candidate")),
    (f"{REL}/e3b_paper_run.json", lambda d: d["results"].append({"name": "resnet_wide_shallow_s3", "val_accuracy": 0.1})),
    (f"{REL}/e3b_paper_run.json", lambda d: d["results"].pop()),
    (f"{REL}/e4_expB_pilot.json", lambda d: d["shortlist_recorded"].clear()),
    (f"{REL}/e4_expB_pilot.json", lambda d: d["judge_ranking"].append(10)),
    (f"{REL}/e2_judge.json", lambda d: d.pop("candidates")),
])
def test_unusable_records_exit_2_without_a_success_report(docs, capsys, name, mutate):
    edit(docs, name, mutate)
    assert main(["--check", "--docs", str(docs)]) == 2
    out = capsys.readouterr()
    assert "0 mismatch" not in out.out and "nothing is verified" in out.err


def test_missing_file_and_malformed_json_exit_2(docs, capsys):
    (docs / "paper_run.json").unlink()
    assert main(["--check", "--docs", str(docs)]) == 2
    assert "paper_run.json" in capsys.readouterr().err
    (docs / "paper_run.json").write_text("{not json")
    assert main(["--check", "--docs", str(docs)]) == 2


def test_check_flag_is_required():
    with pytest.raises(SystemExit):
        main([])


# --- numerical comparison ------------------------------------------------------------

@pytest.mark.parametrize("stored, rebuilt, equal", [
    (0.5, 0.5 + 1e-12, True),
    (0.5, 0.5 + 5e-10, True),
    (0.5, 0.5 + 2e-9, False),
    (0.5, 0.5 + 1e-6, False),
    (1.0, 1, True),                   # a whole-number source value against a stored float
    (1, 1.0, True),                   # an int in the JSON file is a valid stored float
    (True, 1.0, False),
    ("0.5", 0.5, False),
    (None, 0.5, False),
    (math.nan, math.nan, False),
    (math.inf, math.inf, False),
    (math.nan, 0.5, False),
    ("a", "a", True),
    ("a", "b", False),
    (3, 3, True),
    (3, 4, False),
    (True, True, True),
    (1, True, False),                 # a flag must stay a flag
    ([1, 2], [1, 2], True),
    ([1, 2], [1], False),
])
def test_compare(stored, rebuilt, equal):
    assert (compare(stored, rebuilt) == []) is equal


def test_compare_names_a_missing_field():
    assert compare({"a": 1}, {"a": 1, "b": 2}) == [("b", "<missing>", 2)]
