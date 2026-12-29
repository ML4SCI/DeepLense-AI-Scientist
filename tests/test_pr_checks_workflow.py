"""Regression test for the failed test names in the pr-checks workflow."""

import json
import os
import subprocess
import sys
from pathlib import Path

import yaml


def test_failed_test_names_with_spaces_are_kept_whole(tmp_path):
    workflow = Path(__file__).resolve().parents[1] / ".github/workflows/pr-checks.yml"
    steps = yaml.safe_load(workflow.read_text(encoding="utf-8"))["jobs"]["checks"]["steps"]
    run = next(step["run"] for step in steps if step.get("name") == "Summarise results")
    script = run.split("<<'PY'\n")[1].split("\nPY")[0]

    results = tmp_path / "pr-checks-results"
    results.mkdir()
    (results / "pytest.log").write_text(
        "FAILED tests/test_a.py::test_plain - assert [1] == [2]\n"
        "FAILED tests/test_a.py::test_message[must be finite] - assert x[0] - 1\n"
        "FAILED tests/test_a.py::test_message[must be an integer]\n"
        "FAILED tests/test_a.py::test_message[k[0]['a'] = 1 - b] - assert [1] == [2]\n"
        "ERROR tests/test_a.py::test_message[must be finite] - OSError: teardown\n"
        "ERROR tests/test_b.py - ImportError: no module\n",
        encoding="utf-8",
    )
    env = {
        **os.environ, "RUNNER_TEMP": str(tmp_path), "PR_NUMBER": "1", "HEAD_SHA": "x",
        "SYNC_OUTCOME": "success", "RUFF_OUTCOME": "success", "PYTEST_OUTCOME": "failure",
    }
    subprocess.run([sys.executable, "-c", script], env=env, check=True, capture_output=True)

    summary = json.loads((results / "summary.json").read_text(encoding="utf-8"))["pytest"]
    assert summary["failed"] == [
        "tests/test_a.py::test_plain",
        "tests/test_a.py::test_message[must be finite]",
        "tests/test_a.py::test_message[must be an integer]",
        "tests/test_a.py::test_message[k[0]['a'] = 1 - b]",
        "tests/test_b.py",
    ]
    assert summary["failed_total"] == 5
