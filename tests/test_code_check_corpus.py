"""Tests for the code check corpus and scripts/code_check_corpus.py."""

import json
import re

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
