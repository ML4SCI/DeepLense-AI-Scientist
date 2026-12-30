"""E1 v1 (scripts/run_planner_reliability.py) must not write over its published artifact."""

from __future__ import annotations

import asyncio
import os
from pathlib import Path

import pytest

import dlens.agents._models as models_module
import scripts.run_planner_reliability as script

E1_ARTIFACT = Path(__file__).resolve().parents[1] / "docs" / "agent_reliability" / "e1_planner.json"


@pytest.mark.parametrize("relative", [False, True], ids=["absolute", "relative"])
def test_main_refuses_to_overwrite_the_published_e1_artifact(monkeypatch, capsys, relative):
    before = E1_ARTIFACT.read_bytes()
    target = os.path.relpath(E1_ARTIFACT) if relative else str(E1_ARTIFACT)
    monkeypatch.setattr(models_module, "OpenAIModel", lambda **kwargs: pytest.fail("built"))
    monkeypatch.setattr("sys.argv", ["run_planner_reliability.py", "--out", target])
    with pytest.raises(SystemExit) as exc:
        asyncio.run(script.main())
    assert exc.value.code == 2
    assert "refusing to overwrite the published E1 artifact" in capsys.readouterr().err
    assert E1_ARTIFACT.read_bytes() == before

def test_build_states_works_outside_repo_root(monkeypatch, tmp_path):
    repo_root = Path(script.__file__).resolve().parents[1]

    monkeypatch.chdir(repo_root)
    expected = script.build_states()

    monkeypatch.chdir(tmp_path)
    actual = script.build_states()

    assert set(actual) == {"overfit", "healthy", "underfit", "collapsed"}
    assert actual == expected


def test_main_refuses_hard_link_to_published_e1_artifact(
    tmp_path, monkeypatch, capsys
):
    published = tmp_path / "e1_planner.json"
    published.write_bytes(b"published artifact")
    alias = tmp_path / "e1_hardlink.json"

    try:
        os.link(published, alias)
    except OSError as exc:
        pytest.skip(f"hard links not supported here: {exc}")

    monkeypatch.setattr(script, "PUBLISHED_E1_ARTIFACT", published)
    monkeypatch.setattr(
        "sys.argv", ["run_planner_reliability.py", "--out", str(alias)]
    )

    with pytest.raises(SystemExit) as exc:
        asyncio.run(script.main())

    assert exc.value.code == 2
    assert "refusing to overwrite the published E1 artifact" in capsys.readouterr().err
    assert published.read_bytes() == b"published artifact"


def test_main_refuses_different_case_path_on_case_insensitive_fs(
    tmp_path, monkeypatch, capsys
):
    published = tmp_path / "e1_planner.json"
    published.write_bytes(b"published artifact")

    probe = tmp_path / "probe.txt"
    probe.write_text("probe", encoding="utf-8")

    if not (tmp_path / "PROBE.TXT").exists():
        pytest.skip("filesystem is case-sensitive")

    alias = tmp_path / "E1_PLANNER.JSON"

    monkeypatch.setattr(script, "PUBLISHED_E1_ARTIFACT", published)
    monkeypatch.setattr(
        "sys.argv", ["run_planner_reliability.py", "--out", str(alias)]
    )

    with pytest.raises(SystemExit) as exc:
        asyncio.run(script.main())

    assert exc.value.code == 2
    assert "refusing to overwrite the published E1 artifact" in capsys.readouterr().err
    assert published.read_bytes() == b"published artifact"


@pytest.mark.parametrize(
    ("flag", "value", "message"),
    [
        ("--trials", "0", "must be at least 1 (got 0)"),
        ("--trials", "-1", "must be at least 1 (got -1)"),
        (
            "--states",
            "overfit,typo",
            "unknown state(s) typo; valid states: overfit, healthy, underfit, collapsed",
        ),
        (
            "--states",
            ",",
            "must name at least one state; valid states: overfit, healthy, underfit, collapsed",
        ),
        (
            "--states",
            "overfit,healthy,overfit,healthy",
            "repeated state(s) overfit, healthy; name each state once",
        ),
    ],
    ids=["zero-trials", "negative-trials", "unknown-state", "empty-states", "repeated-states"],
)
def test_main_rejects_invalid_trials_and_states(
    tmp_path, monkeypatch, capsys, flag, value, message
):
    out = tmp_path / "e1.json"
    monkeypatch.setattr(models_module, "OpenAIModel", lambda **kwargs: pytest.fail("built"))
    monkeypatch.setattr(
        "sys.argv", ["run_planner_reliability.py", "--out", str(out), flag, value]
    )

    with pytest.raises(SystemExit) as exc:
        asyncio.run(script.main())

    assert exc.value.code == 2
    assert f"argument {flag}: {message}" in capsys.readouterr().err
    assert not out.exists()


def test_main_rejects_existing_directory_for_out(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(models_module, "OpenAIModel", lambda **kwargs: pytest.fail("built"))
    monkeypatch.setattr(
        "sys.argv", ["run_planner_reliability.py", "--out", str(tmp_path)]
    )

    with pytest.raises(SystemExit) as exc:
        asyncio.run(script.main())

    assert exc.value.code == 2
    error = capsys.readouterr().err
    assert f"argument --out: {tmp_path} is a directory" in error
    assert f"pass a file path such as {tmp_path / 'results.json'}" in error
    assert not (tmp_path / "results.json").exists()
