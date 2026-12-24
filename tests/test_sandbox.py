from __future__ import annotations

import asyncio
from decimal import Decimal
from fractions import Fraction
from pathlib import Path

import numpy as np
import pytest

from dlens.tools._sandbox import DockerSandbox, LocalSandbox, _docker_job_root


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


@pytest.fixture
def sandbox_env(monkeypatch):
    """Start from unset sandbox variables, whatever the contributor's shell exports."""
    for name in ("DIR", "IMAGE", "MEMORY", "CPUS", "PIDS_LIMIT"):
        monkeypatch.delenv(f"DLENS_SANDBOX_{name}", raising=False)
    return monkeypatch


@pytest.fixture
def home_and_cwd(sandbox_env, tmp_path):
    """Temporary home and working directories, so nothing touches the real ones."""
    home, cwd = tmp_path / "home", tmp_path / "work"
    home.mkdir()
    cwd.mkdir()
    sandbox_env.setenv("HOME", str(home))
    sandbox_env.setenv("USERPROFILE", str(home))
    sandbox_env.chdir(cwd)
    return home, cwd


def test_docker_job_root_expands_home(sandbox_env, home_and_cwd):
    home, cwd = home_and_cwd
    sandbox_env.setenv("DLENS_SANDBOX_DIR", "~/jobs")

    root = _docker_job_root()

    assert isinstance(root, str)
    assert Path(root) == home / "jobs"
    assert (home / "jobs").is_dir()
    assert list(cwd.iterdir()) == []


@pytest.mark.parametrize("blank", ["", "   ", " \t"])
def test_docker_job_root_blank_value_uses_default(sandbox_env, home_and_cwd, blank):
    home, cwd = home_and_cwd
    sandbox_env.setenv("DLENS_SANDBOX_DIR", blank)

    assert Path(_docker_job_root()) == home / ".cache" / "dlens" / "sandbox"
    assert list(cwd.iterdir()) == []


# Only a leading "~" is special: relative paths stay relative and "$HOME" is literal.
@pytest.mark.parametrize("value", ["jobs", "my jobs", "$HOME"])
def test_docker_job_root_keeps_other_paths_as_written(sandbox_env, home_and_cwd, value):
    _, cwd = home_and_cwd
    sandbox_env.setenv("DLENS_SANDBOX_DIR", value)

    assert _docker_job_root() == value
    assert (cwd / value).is_dir()


@pytest.mark.parametrize("blank", ["   ", " \t"])
@pytest.mark.parametrize("name", ["IMAGE", "MEMORY", "CPUS", "PIDS_LIMIT"])
def test_docker_sandbox_whitespace_env_value_uses_default(sandbox_env, name, blank):
    sandbox_env.setenv(f"DLENS_SANDBOX_{name}", blank)

    sandbox = DockerSandbox()

    assert (sandbox.image, sandbox.memory, sandbox.cpus, sandbox.pids_limit) == (
        "dlens-lenstronomy:latest", "2g", 1, 256
    )


@pytest.mark.parametrize(
    ("name", "value", "message"),
    [
        ("CPUS", "two", "DLENS_SANDBOX_CPUS must be a number greater than zero, got 'two'"),
        ("PIDS_LIMIT", "256.0", "DLENS_SANDBOX_PIDS_LIMIT must be a positive integer, got '256.0'"),
        # Values that parse but are out of range keep the shared range message.
        ("CPUS", "0", "cpus must be greater than zero"),
        ("CPUS", "-1", "cpus must be greater than zero"),
        ("CPUS", "nan", "cpus must be greater than zero"),
        ("CPUS", "inf", "cpus must be greater than zero"),
        ("PIDS_LIMIT", "0", "pids_limit must be greater than zero"),
        ("PIDS_LIMIT", "-1", "pids_limit must be greater than zero"),
    ],
)
def test_docker_sandbox_invalid_env_number_message(sandbox_env, name, value, message):
    sandbox_env.setenv(f"DLENS_SANDBOX_{name}", value)

    with pytest.raises(ValueError) as exc_info:
        DockerSandbox()

    assert str(exc_info.value) == message


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"cpus": True}, "cpus must be a number, got True"),
        ({"cpus": False}, "cpus must be a number, got False"),
        ({"pids_limit": True}, "pids_limit must be a whole number, got True"),
        ({"pids_limit": False}, "pids_limit must be a whole number, got False"),
        ({"pids_limit": 2.9}, "pids_limit must be a whole number, got 2.9"),
        ({"pids_limit": -2.9}, "pids_limit must be a whole number, got -2.9"),
        ({"pids_limit": float("inf")}, "pids_limit must be a whole number, got inf"),
        ({"pids_limit": Decimal("2.9")}, "pids_limit must be a whole number, got Decimal('2.9')"),
        ({"pids_limit": Fraction(29, 10)}, "pids_limit must be a whole number, got Fraction(29, 10)"),
        ({"pids_limit": np.float32(2.9)}, f"pids_limit must be a whole number, got {np.float32(2.9)!r}"),
    ],
)
def test_docker_sandbox_rejects_bool_and_fractional_arguments(sandbox_env, kwargs, message):
    # Valid variables: a rejected argument must not fall back to them.
    sandbox_env.setenv("DLENS_SANDBOX_CPUS", "2")
    sandbox_env.setenv("DLENS_SANDBOX_PIDS_LIMIT", "64")

    with pytest.raises(ValueError) as exc_info:
        DockerSandbox(**kwargs)

    assert str(exc_info.value) == message


def test_docker_sandbox_accepts_large_whole_decimal_pids_limit(sandbox_env):
    # More digits than the default decimal context holds.
    assert DockerSandbox(pids_limit=Decimal("1e30")).pids_limit == 10**30


def test_docker_sandbox_explicit_arguments_override_malformed_env(sandbox_env):
    sandbox_env.setenv("DLENS_SANDBOX_CPUS", "two")
    sandbox_env.setenv("DLENS_SANDBOX_PIDS_LIMIT", "256.0")
    large = 2**53 + 1  # not representable as a float

    sandbox = DockerSandbox(cpus=0.5, pids_limit=large)
    assert (sandbox.cpus, sandbox.pids_limit) == (0.5, large)

    with pytest.raises(ValueError, match="DLENS_SANDBOX_CPUS"):
        DockerSandbox(cpus=None, pids_limit=64)


def test_docker_sandbox_run_uses_expanded_dir_and_unchanged_limit_flags(sandbox_env, home_and_cwd):
    import json
    import subprocess
    from types import SimpleNamespace

    home, _ = home_and_cwd
    sandbox_env.setenv("DLENS_SANDBOX_DIR", "~/jobs")
    sandbox_env.setenv("DLENS_SANDBOX_MEMORY", "3g")
    sandbox_env.setenv("DLENS_SANDBOX_CPUS", "0.5")
    cmds: list[list[str]] = []

    def fake_run(cmd, **kwargs):
        cmds.append(cmd)
        return SimpleNamespace(
            returncode=0,
            stdout=json.dumps([{"Id": "sha256:pinned", "Config": {"Labels": {}}}]),
            stderr="",
        )

    sandbox_env.setattr(subprocess, "run", fake_run)

    DockerSandbox(pids_limit=64.0).run("pass\n", timeout=10)

    cmd = cmds[-1]
    limits = [arg for arg in cmd if arg.startswith(("--memory", "--cpus", "--pids-limit"))]
    assert limits == ["--memory=3g", "--cpus=0.5", "--pids-limit=64"]
    workdir = cmd[cmd.index("-v") + 1].removesuffix(":/work")
    assert Path(workdir).parent == home / "jobs"
