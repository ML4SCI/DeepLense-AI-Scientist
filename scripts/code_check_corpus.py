"""Run the code check corpus, and compare two runs to catch new false passes.

    python scripts/code_check_corpus.py run [--src SRC] [--out FILE]
    python scripts/code_check_corpus.py compare BASE.json HEAD.json [--base-corpus FILE]

The corpus (tests/code_check_corpus/cases.json, and the issue_<N>.json files
next to it) holds programs that must not pass ``compare_code_to_params``
("expect": "fail": they change a parameter at run time, or do something the
check can't prove harmless) and ordinary programs that should pass ("expect":
"pass").

``run`` checks every case with ``dlens.tools._code_param_check`` imported from
SRC (a ``src`` directory; by default the installed package) and saves one
verdict per case: "pass", "not_pass" or "crash".

``compare`` fails (exit 1) when a case that must not pass, and that BASE does
not pass, passes in HEAD: a new false pass. It also fails when a corpus case is
missing from either run, since a case that wasn't checked can't be compared.
It reports fixed false passes, new false failures and new crashes, which don't
fail the comparison. With ``--base-corpus`` (the base branch's cases.json, read
with the issue files next to it) it also fails when a base case was removed or
changed, or the shared program, params or anchor changed, so that a change
can't hide a new false pass by editing the corpus, and when that file doesn't
exist. Existing cases can only be added to.
"""

from __future__ import annotations

import argparse
import importlib
import json
import os
import re
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
CORPUS = ROOT / "tests" / "code_check_corpus" / "cases.json"
KINDS = ("insert", "program", "replace")
EXPECTS = ("fail", "pass")
VERDICTS = ("pass", "not_pass", "crash")
ISSUE_FILE = re.compile(r"issue_([1-9]\d*)\.json")


def issue_files(path: Path = CORPUS) -> dict[int, Path]:
    """The extra case files next to the corpus file PATH, by issue number."""
    found = {int(match[1]): file for file in path.parent.iterdir() if (match := ISSUE_FILE.fullmatch(file.name))}
    return dict(sorted(found.items()))


def load_corpus(path: Path = CORPUS) -> dict[str, Any]:
    """The corpus in PATH, with the cases of the issue files next to it added at the end."""
    with open(path, encoding="utf-8") as f:
        corpus = json.load(f)
    for file in issue_files(path).values():
        with open(file, encoding="utf-8") as f:
            corpus["cases"] += json.load(f)["cases"]
    return corpus


def _text(lines: list[str]) -> str:
    return "\n".join(lines)


def build_program(corpus: dict[str, Any], case: dict[str, Any]) -> str:
    """The full program for one case."""
    program = _text(corpus["program"])
    if case["kind"] == "program":
        return _text(case["code"])
    if case["kind"] == "replace":
        old, new = _text(case["old"]), _text(case["new"])
        if old not in program:
            raise ValueError(f"{case['id']}: the text to replace is not in the program")
        return program.replace(old, new, 1)
    anchor = corpus["anchor"]
    if anchor not in program:
        raise ValueError(f"the anchor {anchor!r} is not in the program")
    return program.replace(anchor, f"{_text(case['code'])}\n{anchor}", 1)


def _import_check(src: str | None) -> tuple[Any, Any]:
    """Import the code check and the parameter schema, from SRC if given."""
    if src is not None:
        src_dir = Path(src).resolve()
        sys.path.insert(0, str(src_dir))
    module = importlib.import_module("dlens.tools._code_param_check")
    schema = importlib.import_module("dlens.schemas._lens_params")
    if src is not None and src_dir not in Path(module.__file__).resolve().parents:
        raise SystemExit(f"Imported the code check from {module.__file__}, not from {src_dir}")
    return module, schema


def run_cases(corpus: dict[str, Any], src: str | None = None) -> dict[str, str]:
    """Check every case and return {case id: verdict}."""
    module, schema = _import_check(src)
    params = schema.LensParameterSet.model_validate(corpus["params"])
    verdicts = {}
    for case in corpus["cases"]:
        program = build_program(corpus, case)
        try:
            verdicts[case["id"]] = "pass" if module.compare_code_to_params(program, params).passed else "not_pass"
        except Exception:  # a crash is a verdict, not a reason to stop
            verdicts[case["id"]] = "crash"
    return verdicts


def summarise(corpus: dict[str, Any], verdicts: dict[str, str]) -> dict[str, list[str]]:
    groups: dict[str, list[str]] = {"false_pass": [], "false_failure": [], "crash": []}
    for case in corpus["cases"]:
        verdict = verdicts.get(case["id"])
        if verdict == "crash":
            groups["crash"].append(case["id"])
        elif case["expect"] == "fail" and verdict == "pass":
            groups["false_pass"].append(case["id"])
        elif case["expect"] == "pass" and verdict == "not_pass":
            groups["false_failure"].append(case["id"])
    return groups


def compare(corpus: dict[str, Any], base: dict[str, str], head: dict[str, str]) -> dict[str, list[str]]:
    """Group the cases whose verdict changed between BASE and HEAD."""
    changes: dict[str, list[str]] = {
        "new_false_pass": [], "fixed_false_pass": [], "new_false_failure": [], "fixed_false_failure": [],
        "new_crash": [], "missing": [],
    }
    for case in corpus["cases"]:
        cid = case["id"]
        if cid not in base or cid not in head:
            changes["missing"].append(cid)
            continue
        before, after = base[cid], head[cid]
        if after == "crash" and before != "crash":
            changes["new_crash"].append(cid)
        if case["expect"] == "fail":
            if before != "pass" and after == "pass":
                changes["new_false_pass"].append(cid)
            elif before == "pass" and after != "pass":
                changes["fixed_false_pass"].append(cid)
        else:
            if before == "pass" and after != "pass":
                changes["new_false_failure"].append(cid)
            elif before != "pass" and after == "pass":
                changes["fixed_false_failure"].append(cid)
    return changes


def corpus_edits(base_corpus: dict[str, Any], corpus: dict[str, Any]) -> dict[str, list[str]]:
    """What CORPUS removed or changed from BASE_CORPUS. Added cases are fine."""
    cases = {case["id"]: case for case in corpus["cases"]}
    edits: dict[str, list[str]] = {"shared": [], "removed": [], "changed": []}
    edits["shared"] = [key for key in ("program", "params", "anchor") if base_corpus.get(key) != corpus.get(key)]
    for case in base_corpus["cases"]:
        if case["id"] not in cases:
            edits["removed"].append(case["id"])
        elif cases[case["id"]] != case:
            edits["changed"].append(case["id"])
    return edits


def _describe(corpus: dict[str, Any], ids: list[str], limit: int = 50) -> list[str]:
    by_id = {case["id"]: case for case in corpus["cases"]}
    out = []
    for cid in ids[:limit]:
        case = by_id[cid]
        out.append(f"  {cid} [{case['kind']}] {case['label']}")
        code = case["new"] if case["kind"] == "replace" else case["code"]
        out += [f"      {line}" for line in code[:6]]
        if len(code) > 6:
            out.append("      ...")
    if len(ids) > limit:
        out.append(f"  ... and {len(ids) - limit} more")
    return out


def _load_verdicts(path: str) -> dict[str, str]:
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    verdicts = data.get("verdicts")
    if not isinstance(verdicts, dict) or any(v not in VERDICTS for v in verdicts.values()):
        raise SystemExit(f"{path} is not a results file from 'run'")
    return verdicts


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--corpus", default=str(CORPUS), help="corpus file; the issue_<N>.json files next to it are read too (default: %(default)s)")
    sub = parser.add_subparsers(dest="command", required=True)
    run_p = sub.add_parser("run", help="check every case and save the verdicts")
    run_p.add_argument("--src", help="src directory to import the code check from (default: installed package)")
    run_p.add_argument("--out", help="write the verdicts to this JSON file")
    cmp_p = sub.add_parser("compare", help="fail on a new false pass between two runs")
    cmp_p.add_argument("base")
    cmp_p.add_argument("head")
    cmp_p.add_argument("--base-corpus", help="the base branch's cases.json (its issue files are read too); fail if a "
                       "base case was removed or changed, or if the file is missing")
    args = parser.parse_args(argv)
    corpus = load_corpus(Path(args.corpus))

    if args.command == "run":
        verdicts = run_cases(corpus, args.src)
        groups = summarise(corpus, verdicts)
        must_fail = sum(case["expect"] == "fail" for case in corpus["cases"])
        print(f"{len(verdicts)} cases ({must_fail} must not pass): "
              f"{len(groups['false_pass'])} false passes, {len(groups['false_failure'])} false failures, "
              f"{len(groups['crash'])} crashes")
        if args.out:
            with open(args.out, "w", encoding="utf-8") as f:
                json.dump({"verdicts": verdicts, "summary": groups}, f, indent=1, sort_keys=True)
        return 0

    edited = False
    if args.base_corpus and not Path(args.base_corpus).exists():
        print(f"FAILED: no base corpus at {args.base_corpus}, so edited cases can't be checked.")
        return 1
    if args.base_corpus:
        edits = corpus_edits(load_corpus(Path(args.base_corpus)), corpus)
        if edits["shared"]:
            print(f"Changed from the base corpus: {', '.join(edits['shared'])}")
        print(f"Base cases removed: {len(edits['removed'])}" + (f" ({', '.join(edits['removed'][:50])})" if edits["removed"] else ""))
        print(f"Base cases changed: {len(edits['changed'])}" + (f" ({', '.join(edits['changed'][:50])})" if edits["changed"] else ""))
        edited = any(edits.values())
    changes = compare(corpus, _load_verdicts(args.base), _load_verdicts(args.head))
    titles = {
        "new_false_pass": "New false passes (the base catches these; this change lets them pass)",
        "fixed_false_pass": "Fixed false passes",
        "new_false_failure": "New false failures (ordinary code that no longer passes)",
        "fixed_false_failure": "Fixed false failures",
        "new_crash": "New crashes",
        "missing": "Cases missing from one of the runs",
    }
    for key, title in titles.items():
        print(f"{title}: {len(changes[key])}")
        if changes[key] and key != "fixed_false_pass":
            print("\n".join(_describe(corpus, changes[key])))
    if os.environ.get("GITHUB_ACTIONS") == "true":
        for key in ("new_false_failure", "new_crash"):
            if changes[key]:
                print(f"::warning::{titles[key]}: {len(changes[key])} ({', '.join(changes[key][:20])})")
    failed = False
    if edited:
        print("\nFAILED: existing corpus cases were removed or changed. Cases can only be added; "
              "a maintainer reviews any change to an existing case by hand.")
        failed = True
    if changes["new_false_pass"]:
        print("\nFAILED: this change makes the code check pass programs that the base branch catches.")
        failed = True
    if changes["missing"]:
        print("\nFAILED: some corpus cases are missing from a run. Both runs must check every case, "
              "or a new false pass could go unseen.")
        failed = True
    if failed:
        return 1
    print("\nOK: no new false passes.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
