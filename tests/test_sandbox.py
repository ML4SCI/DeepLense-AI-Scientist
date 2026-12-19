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
