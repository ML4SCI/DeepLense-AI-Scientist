from __future__ import annotations

import asyncio

import pytest

from dlens.tools._sandbox import LocalSandbox


def test_local_sandbox_does_not_expose_parent_secrets(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "fake-secret-for-regression-test")

    code = """
import os
from pathlib import Path

secret = os.environ.get("OPENAI_API_KEY", "<missing>")
Path(os.environ["DLENS_OUTPUT"]).write_bytes(secret.encode())
"""

    result = LocalSandbox().run(code, timeout=10)

    assert result.ok, result.stderr
    assert result.output == b"<missing>"


def test_model_comparison_eval_rejects_local_sandbox(monkeypatch):
    from scripts import model_comparison_eval

    monkeypatch.setattr(
        "sys.argv",
        ["model_comparison_eval.py", "--models", "gpt-5.2", "--sandbox", "local"],
    )

    with pytest.raises(SystemExit) as exc_info:
        asyncio.run(model_comparison_eval.main())

    assert exc_info.value.code == 2


def test_docker_sandbox_run_script_uses_fixed_script_and_isolation_flags(monkeypatch, tmp_path):
    import json
    import subprocess
    from pathlib import Path
    from types import SimpleNamespace

    from dlens.tools._sandbox import DockerSandbox

    monkeypatch.setenv("DLENS_SANDBOX_DIR", str(tmp_path))

    recorded: dict[str, object] = {}

    def fake_run(cmd, **kwargs):
        if cmd[:3] == ["docker", "image", "inspect"]:
            return SimpleNamespace(
                returncode=0,
                stdout=json.dumps([{"Id": "sha256:pinned-id", "Config": {"Labels": {}}}]),
                stderr="",
            )
        recorded["cmd"] = cmd
        # Locate the bind-mounted workdir and verify config.json without prog.py.
        vol_idx = cmd.index("-v") + 1
        workdir = Path(cmd[vol_idx].split(":/work")[0])
        recorded["files"] = sorted(p.name for p in workdir.iterdir())
        recorded["config_json"] = json.loads((workdir / "config.json").read_text(encoding="utf-8"))
        (workdir / "output.npy").write_bytes(b"ok-bytes")
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(subprocess, "run", fake_run)

    result = DockerSandbox(image="dlens-lenstronomy:test").run_script(
        "/opt/dlens/render_deeplense.py",
        input_json='{"num_images": 2}',
        timeout=45.0,
    )

    assert result.ok
    assert result.output == b"ok-bytes"
    assert recorded["config_json"] == {"num_images": 2}
    assert "prog.py" not in recorded["files"]
    assert "config.json" in recorded["files"]
    cmd = recorded["cmd"]
    assert "--network=none" in cmd
    assert "-e" in cmd and "DLENS_INPUT=/work/config.json" in cmd
    assert "DLENS_OUTPUT=/work/output.npy" in cmd
    assert cmd[-2:] == ["python", "/opt/dlens/render_deeplense.py"]


def test_local_sandbox_seed_and_index_are_opt_in_and_isolated(monkeypatch):
    import json

    probe = """
import json, os
from pathlib import Path

Path(os.environ["DLENS_OUTPUT"]).write_text(
    json.dumps({"seed": os.environ.get("DLENS_SEED"), "index": os.environ.get("DLENS_INDEX")}),
    encoding="utf-8",
)
"""
    monkeypatch.setenv("DLENS_SEED", "999")
    monkeypatch.setenv("DLENS_INDEX", "888")

    default = LocalSandbox().run(probe, timeout=10)
    assert default.ok, default.stderr
    assert json.loads(default.output) == {"seed": None, "index": None}

    both = LocalSandbox().run(probe, timeout=10, seed=42, index=0)
    assert both.ok, both.stderr
    assert json.loads(both.output) == {"seed": "42", "index": "0"}

    seed_only = LocalSandbox().run(probe, timeout=10, seed=7)
    assert seed_only.ok, seed_only.stderr
    assert json.loads(seed_only.output) == {"seed": "7", "index": None}

    index_only = LocalSandbox().run(probe, timeout=10, index=3)
    assert index_only.ok, index_only.stderr
    assert json.loads(index_only.output) == {"seed": None, "index": "3"}


@pytest.mark.parametrize("bad_value", [-1, True, False, "42", 1.5])
@pytest.mark.parametrize("kwarg", ["seed", "index"])
def test_sandboxes_reject_invalid_seed_and_index_before_running(monkeypatch, kwarg, bad_value):
    import subprocess

    from dlens.tools._sandbox import DockerSandbox

    monkeypatch.setattr(
        subprocess,
        "run",
        lambda *_a, **_kw: (_ for _ in ()).throw(AssertionError("subprocess must not run")),
    )
    with pytest.raises(ValueError, match="non-negative integer"):
        LocalSandbox().run("pass\n", **{kwarg: bad_value})
    with pytest.raises(ValueError, match="non-negative integer"):
        DockerSandbox(image="dlens:test").run("pass\n", **{kwarg: bad_value})


def test_docker_sandbox_passes_seed_and_index_only_when_requested(monkeypatch, tmp_path):
    import json
    import subprocess
    from types import SimpleNamespace

    from dlens.tools._sandbox import DockerSandbox

    monkeypatch.setenv("DLENS_SANDBOX_DIR", str(tmp_path))
    cmds: list[list[str]] = []

    def fake_run(cmd, **kwargs):
        if cmd[:3] == ["docker", "image", "inspect"]:
            return SimpleNamespace(
                returncode=0,
                stdout=json.dumps([{"Id": "sha256:pinned", "Config": {"Labels": {}}}]),
                stderr="",
            )
        cmds.append(cmd)
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(subprocess, "run", fake_run)
    sb = DockerSandbox(image="dlens:test")

    sb.run("pass\n", timeout=10)
    assert not any(arg.startswith(("DLENS_SEED=", "DLENS_INDEX=")) for arg in cmds[-1])

    sb.run("pass\n", timeout=10, seed=42, index=5)
    seed_idx = cmds[-1].index("DLENS_SEED=42")
    index_idx = cmds[-1].index("DLENS_INDEX=5")
    assert cmds[-1][seed_idx - 1] == "-e"
    assert cmds[-1][index_idx - 1] == "-e"

    sb.run("pass\n", timeout=10, seed=0)
    assert cmds[-1][cmds[-1].index("DLENS_SEED=0") - 1] == "-e"
    assert not any(arg.startswith("DLENS_INDEX=") for arg in cmds[-1])




def test_docker_job_root_expands_env_and_home(monkeypatch, tmp_path):
    from dlens.tools._sandbox import _docker_job_root

    monkeypatch.setenv("DLENS_TEST_BASE", str(tmp_path))
    monkeypatch.setenv("DLENS_SANDBOX_DIR", "$DLENS_TEST_BASE/jobs")
    assert _docker_job_root() == str(tmp_path / "jobs")
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("DLENS_SANDBOX_DIR", "~/jobs")
    assert _docker_job_root() == str(tmp_path / "jobs")


def test_sandbox_dir_expands_home(monkeypatch, tmp_path):
    home = tmp_path / "home"; work = tmp_path / "work"; home.mkdir(); work.mkdir()
    monkeypatch.setenv("HOME", str(home)); monkeypatch.setenv("USERPROFILE", str(home))
    monkeypatch.setenv("DLENS_SANDBOX_DIR", "~/jobs"); monkeypatch.chdir(work)
    assert _docker_job_root() == str(home / "jobs")
    assert not (work / "~").exists()


def test_blank_sandbox_env_values_use_defaults(monkeypatch):
    for name in ("DLENS_SANDBOX_DIR", "DLENS_SANDBOX_IMAGE", "DLENS_SANDBOX_MEMORY", "DLENS_SANDBOX_CPUS", "DLENS_SANDBOX_PIDS_LIMIT"):
        monkeypatch.setenv(name, "   ")
    sandbox = DockerSandbox()
    assert sandbox.image == "dlens-lenstronomy:latest"
    assert sandbox.memory == "2g"; assert sandbox.cpus == 1.0; assert sandbox.pids_limit == 256
    assert _docker_job_root().endswith(".cache/dlens/sandbox")


def test_bad_sandbox_numbers_name_the_variable(monkeypatch):
    monkeypatch.setenv("DLENS_SANDBOX_CPUS", "two")
    with pytest.raises(ValueError, match="DLENS_SANDBOX_CPUS"):
        DockerSandbox()
    monkeypatch.delenv("DLENS_SANDBOX_CPUS"); monkeypatch.setenv("DLENS_SANDBOX_PIDS_LIMIT", "256.0")
    with pytest.raises(ValueError, match="DLENS_SANDBOX_PIDS_LIMIT"):
        DockerSandbox()


def test_docker_sandbox_rejects_bool_and_fractional_limits():
    with pytest.raises(ValueError):
        DockerSandbox(cpus=True)
    with pytest.raises(ValueError):
        DockerSandbox(pids_limit=True)
    with pytest.raises(ValueError):
        DockerSandbox(pids_limit=2.9)
