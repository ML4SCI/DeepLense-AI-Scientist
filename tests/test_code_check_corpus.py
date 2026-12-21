"""Tests for the code check corpus and scripts/code_check_corpus.py."""

import copy
import json
import re
import sys

import pytest

from scripts import code_check_corpus as corpus_script
from tests.test_code_param_check import GOOD_PARAMS, _IMAGE_MODEL_PROGRAM


@pytest.fixture(scope="module")
def corpus():
    return corpus_script.load_corpus()


def test_corpus_is_well_formed(corpus):
    ids = [case["id"] for case in corpus["cases"]]
    assert len(ids) == len(set(ids))
    assert all(re.fullmatch(r"c\d{4}", cid) for cid in ids)
    for case in corpus["cases"]:
        assert case["kind"] in corpus_script.KINDS, case["id"]
        assert case["expect"] in corpus_script.EXPECTS, case["id"]
        assert case["label"].strip(), case["id"]
        fields = ("old", "new") if case["kind"] == "replace" else ("code",)
        assert all(isinstance(case[f], list) and case[f] for f in fields), case["id"]
        assert corpus_script.build_program(corpus, case)


def test_corpus_program_matches_the_tests(corpus):
    # The corpus keeps its own copy of the program and params. If the test fixture changes,
    # this fails so that someone decides whether the corpus should follow.
    assert "\n".join(corpus["program"]) == _IMAGE_MODEL_PROGRAM
    assert corpus["params"] == json.loads(json.dumps(GOOD_PARAMS))


def test_build_program_kinds():
    corpus = {"program": ["a = 1", "image = image_model.image(x)"], "anchor": "image = image_model.image("}
    insert = {"id": "c0001", "kind": "insert", "code": ["b = 2", "c = 3"]}
    replace = {"id": "c0002", "kind": "replace", "old": ["a = 1"], "new": ["a = 2"]}
    program = {"id": "c0003", "kind": "program", "code": ["print(1)"]}
    assert corpus_script.build_program(corpus, insert) == "a = 1\nb = 2\nc = 3\nimage = image_model.image(x)"
    assert corpus_script.build_program(corpus, replace) == "a = 2\nimage = image_model.image(x)"
    assert corpus_script.build_program(corpus, program) == "print(1)"
    with pytest.raises(ValueError):
        corpus_script.build_program(corpus, {"id": "c0004", "kind": "replace", "old": ["zzz"], "new": ["y"]})


def test_compare_flags_only_new_false_passes():
    corpus = {"cases": [
        {"id": "c0001", "expect": "fail"},  # caught by base, passes in head: new false pass
        {"id": "c0002", "expect": "fail"},  # passes in both: a known gap, not new
        {"id": "c0003", "expect": "fail"},  # passes in base, caught in head: fixed
        {"id": "c0004", "expect": "pass"},  # rejected by base, passes in head: fixed false failure
        {"id": "c0005", "expect": "pass"},  # passes in base, rejected in head: new false failure
        {"id": "c0006", "expect": "fail"},  # crash in head is reported, not a pass
    ]}
    base = {"c0001": "not_pass", "c0002": "pass", "c0003": "pass", "c0004": "not_pass", "c0005": "pass",
            "c0006": "not_pass"}
    head = {"c0001": "pass", "c0002": "pass", "c0003": "not_pass", "c0004": "pass", "c0005": "not_pass",
            "c0006": "crash"}
    changes = corpus_script.compare(corpus, base, head)
    assert changes["new_false_pass"] == ["c0001"]
    assert changes["fixed_false_pass"] == ["c0003"]
    assert changes["fixed_false_failure"] == ["c0004"]
    assert changes["new_false_failure"] == ["c0005"]
    assert changes["new_crash"] == ["c0006"]


def test_compare_command_exit_codes(tmp_path, capsys):
    corpus = {"cases": [{"id": "c0001", "label": "edits theta_E", "kind": "insert", "code": ["x = 1"],
                         "expect": "fail"}]}
    corpus_file = tmp_path / "cases.json"
    corpus_file.write_text(json.dumps(corpus))
    base, same, worse = (tmp_path / name for name in ("base.json", "same.json", "worse.json"))
    base.write_text(json.dumps({"verdicts": {"c0001": "not_pass"}}))
    same.write_text(json.dumps({"verdicts": {"c0001": "not_pass"}}))
    worse.write_text(json.dumps({"verdicts": {"c0001": "pass"}}))
    assert corpus_script.main(["--corpus", str(corpus_file), "compare", str(base), str(same)]) == 0
    assert corpus_script.main(["--corpus", str(corpus_file), "compare", str(base), str(worse)]) == 1
    assert "c0001 [insert] edits theta_E" in capsys.readouterr().out


def test_run_cases_on_a_sample(corpus):
    sample = dict(corpus, cases=[c for c in corpus["cases"] if c["id"] in ("c0001", "c0002", "c0003")])
    verdicts = corpus_script.run_cases(sample)
    assert set(verdicts) == {"c0001", "c0002", "c0003"}
    assert set(verdicts.values()) <= set(corpus_script.VERDICTS)


def test_compare_counts_a_crash_that_becomes_a_pass_and_missing_cases():
    corpus = {"cases": [{"id": "c0001", "expect": "fail"}, {"id": "c0002", "expect": "fail"},
                        {"id": "c0003", "expect": "fail"}]}
    base = {"c0001": "crash", "c0002": "not_pass", "c0003": "not_pass"}
    head = {"c0001": "pass", "c0002": "not_pass"}
    changes = corpus_script.compare(corpus, base, head)
    assert changes["new_false_pass"] == ["c0001"]  # base crashed (did not pass), head passes
    assert changes["missing"] == ["c0003"]
    assert corpus_script.compare(corpus, head, base)["missing"] == ["c0003"]


def test_run_cases_records_a_crash(monkeypatch, corpus):
    class Crashes:
        @staticmethod
        def compare_code_to_params(program, params):
            raise RuntimeError("boom")

    _, schema = corpus_script._import_check(None)
    monkeypatch.setattr(corpus_script, "_import_check", lambda src: (Crashes, schema))
    sample = dict(corpus, cases=corpus["cases"][:2])
    assert set(corpus_script.run_cases(sample).values()) == {"crash"}


def test_corpus_edits_allow_only_added_cases():
    base = {"program": ["p"], "params": {"a": 1}, "anchor": "x", "cases": [
        {"id": "c0001", "expect": "fail", "code": ["a"]},
        {"id": "c0002", "expect": "fail", "code": ["b"]},
        {"id": "c0003", "expect": "pass", "code": ["c"]},
    ]}
    head = copy.deepcopy(base)
    head["cases"].append({"id": "c0004", "expect": "fail", "code": ["d"]})
    assert corpus_script.corpus_edits(base, head) == {"shared": [], "removed": [], "changed": []}
    head["cases"] = [case for case in head["cases"] if case["id"] != "c0001"]
    head["cases"][0]["expect"] = "pass"  # c0002 relabelled
    head["cases"][1]["code"] = ["c = 2"]  # c0003 rewritten
    head["params"] = {"a": 2}
    assert corpus_script.corpus_edits(base, head) == {
        "shared": ["params"], "removed": ["c0001"], "changed": ["c0002", "c0003"]}


def test_compare_command_fails_when_a_base_case_is_edited(tmp_path, capsys):
    case = {"id": "c0001", "label": "edits theta_E", "kind": "insert", "code": ["x = 1"], "expect": "fail"}
    base_corpus = {"program": ["p"], "params": {}, "anchor": "a", "cases": [case]}
    files = {}
    for name, data in {
        "base_cases": base_corpus,
        "relabelled": dict(base_corpus, cases=[dict(case, expect="pass")]),
        "removed": dict(base_corpus, cases=[]),
        "added": dict(base_corpus, cases=[case, dict(case, id="c0002", code=["y = 2"])]),
        "base_run": {"verdicts": {"c0001": "not_pass", "c0002": "not_pass"}},
        "head_run": {"verdicts": {"c0001": "pass", "c0002": "not_pass"}},
        "same_run": {"verdicts": {"c0001": "not_pass", "c0002": "not_pass"}},
    }.items():
        files[name] = tmp_path / f"{name}.json"
        files[name].write_text(json.dumps(data))

    def compare(corpus_name, head_run, *extra):
        argv = ["--corpus", str(files[corpus_name]), "compare", str(files["base_run"]), str(files[head_run])]
        return corpus_script.main(argv + list(extra))

    base_corpus_arg = ["--base-corpus", str(files["base_cases"])]
    # Relabelling or deleting the case the head breaks hides the new false pass...
    assert compare("relabelled", "head_run") == 0
    assert compare("removed", "head_run") == 0
    # ...unless the base branch's corpus is given.
    assert compare("relabelled", "head_run", *base_corpus_arg) == 1
    assert compare("removed", "head_run", *base_corpus_arg) == 1
    out = capsys.readouterr().out
    assert "Base cases changed: 1 (c0001)" in out and "Base cases removed: 1 (c0001)" in out
    # Adding a case is fine.
    assert compare("added", "same_run", *base_corpus_arg) == 0
    # A missing base corpus is an error, not a skipped check.
    capsys.readouterr()
    assert compare("added", "same_run", "--base-corpus", str(tmp_path / "none.json")) == 1
    assert "FAILED: no base corpus at" in capsys.readouterr().out


def test_compare_command_fails_when_a_case_is_missing_from_a_run(tmp_path, capsys):
    corpus = {"cases": [
        {"id": "c0001", "label": "a", "kind": "insert", "code": ["x = 1"], "expect": "fail"},
        {"id": "c0002", "label": "b", "kind": "insert", "code": ["y = 1"], "expect": "fail"},
    ]}
    corpus_file, full, partial = (tmp_path / name for name in ("cases.json", "full.json", "partial.json"))
    corpus_file.write_text(json.dumps(corpus))
    full.write_text(json.dumps({"verdicts": {"c0001": "not_pass", "c0002": "not_pass"}}))
    partial.write_text(json.dumps({"verdicts": {"c0001": "not_pass"}}))  # c0002 was never checked
    for base, head in ((full, full), (full, partial), (partial, full)):
        argv = ["--corpus", str(corpus_file), "compare", str(base), str(head)]
        assert corpus_script.main(argv) == (0 if base == head else 1)
    out = capsys.readouterr().out
    assert "Cases missing from one of the runs: 1" in out
    assert "FAILED: some corpus cases are missing from a run" in out


def test_import_check_stops_when_the_code_check_is_not_from_src(tmp_path, monkeypatch):
    # dlens is already imported from the installed package, so importing "from" an
    # empty directory gets the installed module, and the guard must refuse it.
    monkeypatch.setattr(sys, "path", list(sys.path))
    with pytest.raises(SystemExit, match="not from"):
        corpus_script._import_check(str(tmp_path))


def test_import_check_accepts_the_code_check_from_src(monkeypatch):
    monkeypatch.setattr(sys, "path", list(sys.path))
    module, schema = corpus_script._import_check(str(corpus_script.ROOT / "src"))
    assert hasattr(module, "compare_code_to_params")
    assert hasattr(schema, "LensParameterSet")


def test_compare_command_warns_on_github_about_crashes_and_false_failures(tmp_path, capsys, monkeypatch):
    corpus = {"cases": [
        {"id": "c0001", "label": "a", "kind": "insert", "code": ["x = 1"], "expect": "fail"},
        {"id": "c0002", "label": "b", "kind": "insert", "code": ["y = 1"], "expect": "pass"},
    ]}
    corpus_file, base, head = (tmp_path / name for name in ("cases.json", "base.json", "head.json"))
    corpus_file.write_text(json.dumps(corpus))
    base.write_text(json.dumps({"verdicts": {"c0001": "not_pass", "c0002": "pass"}}))
    head.write_text(json.dumps({"verdicts": {"c0001": "crash", "c0002": "not_pass"}}))
    argv = ["--corpus", str(corpus_file), "compare", str(base), str(head)]
    monkeypatch.delenv("GITHUB_ACTIONS", raising=False)
    assert corpus_script.main(argv) == 0
    assert "::warning::" not in capsys.readouterr().out
    monkeypatch.setenv("GITHUB_ACTIONS", "true")
    assert corpus_script.main(argv) == 0
    out = capsys.readouterr().out
    assert "::warning::New crashes: 1 (c0001)" in out
    assert "::warning::New false failures (ordinary code that no longer passes): 1 (c0002)" in out
