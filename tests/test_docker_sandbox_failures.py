"""Failure-path and boundary tests for DockerSandbox with a mocked docker CLI."""

from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

from dlens.tools import _sandbox

FOUND = (0, '[{"Id": "sha256:abc", "Config": {"Labels": {}}}]', "")
MISSING = (1, "", "Error response from daemon: No such image: lens:1")
NOT_RUNNING = (1, "", "Cannot connect to the Docker daemon")
PULLED = (0, "", "")
REFUSED = (1, "", "pull access denied for lens")
HANGS = "hangs"


def _run_sandbox(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    *,
    inspect: tuple[int, str, str] | str,
    pull: tuple[int, str, str] | str = PULLED,
    exit_code: int = 0,
    image: bytes = b"",
    max_output_bytes: int | None = None,
) -> tuple[_sandbox.ExecResult, list[str]]:
    monkeypatch.setenv("DLENS_SANDBOX_DIR", str(tmp_path))
    if max_output_bytes is not None:
        monkeypatch.setattr(_sandbox, "_MAX_OUTPUT_BYTES", max_output_bytes)

    commands: list[str] = []

    def fake_docker(cmd: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
        commands.append("inspect" if cmd[1] == "image" else cmd[1])
        if cmd[1] == "run":
            folder = cmd[cmd.index("-v") + 1].removesuffix(":/work")
            if image:
                (Path(folder) / "output.npy").write_bytes(image)
            return subprocess.CompletedProcess(cmd, exit_code, stdout="", stderr="")
        answer = pull if cmd[1] == "pull" else inspect
        if answer == HANGS:
            raise subprocess.TimeoutExpired(cmd, kwargs["timeout"])
        assert isinstance(answer, tuple)
        return subprocess.CompletedProcess(cmd, *answer)

    monkeypatch.setattr(_sandbox.subprocess, "run", fake_docker)
    result = _sandbox.DockerSandbox("lens:1").run("print('hello')")
    return result, commands


@pytest.mark.parametrize(
    ("inspect", "pull", "expected_commands", "expected_error"),
    [
        pytest.param(
            HANGS,
            PULLED,
            ["inspect"],
            "timed out inspecting Docker image",
            id="inspect-hangs",
        ),
        pytest.param(
            NOT_RUNNING,
            NOT_RUNNING,
            ["inspect"],
            "Cannot connect to the Docker daemon",
            id="inspect-daemon-not-running",
        ),
        pytest.param(
            MISSING,
            HANGS,
            ["inspect", "pull"],
            "timed out pulling Docker image",
            id="pull-hangs",
        ),
        pytest.param(
            MISSING,
            REFUSED,
            ["inspect", "pull"],
            "pull access denied for lens",
            id="pull-refused",
        ),
        pytest.param(
            MISSING,
            (1, "", ""),
            ["inspect", "pull"],
            "docker pull exited with code 1",
            id="pull-fails-no-message",
        ),
        pytest.param(
            (125, "", ""),
            PULLED,
            ["inspect"],
            "docker image inspect exited with code 125",
            id="inspect-fails-no-message",
        ),
    ],
)
def test_inspect_and_pull_failures(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    inspect: tuple[int, str, str] | str,
    pull: tuple[int, str, str] | str,
    expected_commands: list[str],
    expected_error: str,
) -> None:
    result, commands = _run_sandbox(monkeypatch, tmp_path, inspect=inspect, pull=pull)
    assert result.ok is False
    assert result.error == expected_error
    assert commands == expected_commands


def test_image_without_config_still_runs(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    result, commands = _run_sandbox(
        monkeypatch,
        tmp_path,
        inspect=(0, '[{"Id": "sha256:abc", "Config": null}]', ""),
    )
    assert result.ok is True
    assert result.error is None
    assert commands == ["inspect", "run"]
    assert result.provenance is not None
    assert result.provenance.image_id == "sha256:abc"


@pytest.mark.parametrize(
    "stdout",
    [
        pytest.param("[]", id="empty-list"),
        pytest.param("[{}]", id="missing-id"),
        pytest.param("null", id="null"),
        pytest.param("no JSON", id="invalid-json"),
    ],
)
def test_inspect_invalid_metadata(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    stdout: str,
) -> None:
    result, commands = _run_sandbox(
        monkeypatch,
        tmp_path,
        inspect=(0, stdout, ""),
    )
    assert result.ok is False
    assert result.error == "docker image inspect returned invalid metadata"
    assert commands == ["inspect"]


@pytest.mark.parametrize(
    ("exit_code", "image", "expected_ok", "expected_error"),
    [
        pytest.param(
            0,
            b"x" * 11,
            True,
            "sandbox output exceeds 10-byte limit",
            id="over-size-limit",
        ),
        pytest.param(
            0,
            b"",
            True,
            None,
            id="no-output-image",
        ),
        pytest.param(
            1,
            b"x" * 11,
            False,
            "docker run exited with code 1",
            id="crash-with-oversized-output",
        ),
        pytest.param(
            0,
            b"x" * 10,
            True,
            None,
            id="good-run-at-limit",
        ),
    ],
)
def test_run_output_and_exit_conditions(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    exit_code: int,
    image: bytes,
    expected_ok: bool,
    expected_error: str | None,
) -> None:
    result, commands = _run_sandbox(
        monkeypatch,
        tmp_path,
        inspect=FOUND,
        exit_code=exit_code,
        image=image,
        max_output_bytes=10,
    )
    assert result.ok is expected_ok
    assert result.error == expected_error
    assert commands == ["inspect", "run"]
