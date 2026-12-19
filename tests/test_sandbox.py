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
