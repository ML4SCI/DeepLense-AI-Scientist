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
