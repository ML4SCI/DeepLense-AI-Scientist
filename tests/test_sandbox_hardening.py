"""Tests for the opt-in Docker sandbox hardening flags."""

from __future__ import annotations

import pytest

from dlens.tools import _sandbox
from dlens.tools._sandbox import DockerSandbox, get_sandbox
from test_simulation_codegen import _GOOD, _fake_docker_run


def test_docker_sandbox_hardening_is_off_by_default(monkeypatch, tmp_path):
    seen = {}
    monkeypatch.setenv("DLENS_SANDBOX_DIR", str(tmp_path))
    base_run = _fake_docker_run(seen)

    def fake_run(cmd, **kwargs):
        if cmd[1:3] == ["image", "inspect"]:
            return base_run(cmd, **kwargs)
        seen["cmd"] = cmd
        return base_run(cmd, **kwargs)

    monkeypatch.setattr(_sandbox.subprocess, "run", fake_run)

    r = DockerSandbox().run(_GOOD)

    assert r.ok
    assert DockerSandbox().hardening is False
    cmd = list(seen["cmd"])
    name_index = cmd.index("--name") + 1
    cmd[name_index] = "<container-name>"
    volume_index = cmd.index("-v") + 1
    job_dir = cmd[volume_index].removesuffix(":/work")
    assert job_dir
    cmd[volume_index] = "<job-dir>:/work"
    assert cmd == [
        "docker", "run", "--rm", "--name", "<container-name>",
        "--network=none", "--memory=2g", "--cpus=1", "--pids-limit=256",
        "-v", "<job-dir>:/work", "-w", "/work",
        "-e", "DLENS_OUTPUT=/work/output.npy",
        "sha256:test-image", "timeout", "-k", "5", "120",
        "python", "/work/prog.py",
    ]


@pytest.mark.parametrize(
    ("init_kwargs", "expected_memory"),
    [
        ({"hardening": True}, "2g"),
        ({"hardening": True, "memory": "8g"}, "8g"),
    ],
    ids=["default-memory", "custom-memory"],
)
def test_docker_sandbox_adds_opt_in_hardening_flags(
    monkeypatch, tmp_path, init_kwargs, expected_memory
):
    seen = {}
    monkeypatch.setenv("DLENS_SANDBOX_DIR", str(tmp_path))
    base_run = _fake_docker_run(seen)

    def fake_run(cmd, **kwargs):
        if cmd[1:3] == ["image", "inspect"]:
            return base_run(cmd, **kwargs)
        seen["cmd"] = cmd
        return base_run(cmd, **kwargs)

    monkeypatch.setattr(_sandbox.subprocess, "run", fake_run)

    r = DockerSandbox(**init_kwargs).run(_GOOD)

    assert r.ok
    cmd = seen["cmd"]
    for flag in (
        "--read-only",
        "--cap-drop=ALL",
        "--security-opt=no-new-privileges",
        f"--memory={expected_memory}",
        f"--memory-swap={expected_memory}",
    ):
        assert flag in cmd
    tmpfs_values = [cmd[i + 1] for i, value in enumerate(cmd) if value == "--tmpfs"]
    assert tmpfs_values == [
        "/tmp:rw,nosuid,nodev,size=64m",
        "/home/sandbox:rw,nosuid,nodev,size=64m,uid=10001,gid=10001",
    ]
    assert cmd[cmd.index("-v") + 1].endswith(":/work")


def test_docker_sandbox_env_memory_applies_to_hardening(monkeypatch, tmp_path):
    seen = {}
    monkeypatch.setenv("DLENS_SANDBOX_DIR", str(tmp_path))
    monkeypatch.setenv("DLENS_SANDBOX_MEMORY", "6g")
    base_run = _fake_docker_run(seen)

    def fake_run(cmd, **kwargs):
        if cmd[1:3] == ["image", "inspect"]:
            return base_run(cmd, **kwargs)
        seen["cmd"] = cmd
        return base_run(cmd, **kwargs)

    monkeypatch.setattr(_sandbox.subprocess, "run", fake_run)

    r = DockerSandbox(hardening=True).run(_GOOD)

    assert r.ok
    cmd = seen["cmd"]
    assert "--memory=6g" in cmd
    assert "--memory-swap=6g" in cmd


def test_docker_sandbox_run_script_gets_hardening_flags(monkeypatch, tmp_path):
    seen = {}
    monkeypatch.setenv("DLENS_SANDBOX_DIR", str(tmp_path))
    base_run = _fake_docker_run(seen)

    def fake_run(cmd, **kwargs):
        if cmd[1:3] == ["image", "inspect"]:
            return base_run(cmd, **kwargs)
        seen["cmd"] = cmd
        return base_run(cmd, **kwargs)

    monkeypatch.setattr(_sandbox.subprocess, "run", fake_run)

    r = DockerSandbox(hardening=True).run_script(
        "/opt/dlens/render_deeplense.py", input_json='{"num_images": 2}'
    )

    assert r.ok
    cmd = seen["cmd"]
    for flag in (
        "--read-only",
        "--cap-drop=ALL",
        "--security-opt=no-new-privileges",
        "--memory=2g",
        "--memory-swap=2g",
        "DLENS_INPUT=/work/config.json",
    ):
        assert flag in cmd
    tmpfs_values = [cmd[i + 1] for i, value in enumerate(cmd) if value == "--tmpfs"]
    assert tmpfs_values == [
        "/tmp:rw,nosuid,nodev,size=64m",
        "/home/sandbox:rw,nosuid,nodev,size=64m,uid=10001,gid=10001",
    ]
    assert cmd[-2:] == ["python", "/opt/dlens/render_deeplense.py"]


@pytest.mark.parametrize("bad", [1, 0, "true", None])
def test_docker_sandbox_rejects_non_bool_hardening(bad):
    with pytest.raises(ValueError, match="hardening must be a bool"):
        DockerSandbox(hardening=bad)


@pytest.mark.parametrize("bad", [1, "true", None])
def test_get_sandbox_rejects_non_bool_hardening(bad):
    with pytest.raises(ValueError, match="hardening must be a bool"):
        get_sandbox("docker", hardening=bad)


def test_get_sandbox_forwards_hardening():
    configured = get_sandbox(
        "docker", image="custom:tag", memory="4g", cpus=2, pids_limit=64, hardening=True
    )

    assert isinstance(configured, DockerSandbox)
    assert (
        configured.image,
        configured.memory,
        configured.cpus,
        configured.pids_limit,
        configured.hardening,
    ) == ("custom:tag", "4g", 2, 64, True)
