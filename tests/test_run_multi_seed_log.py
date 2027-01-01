"""Regression test for UTF-8 log output in scripts/run_multi_seed.py (#402)."""

from __future__ import annotations

import builtins
import importlib.util
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]


def _load_run_multi_seed():
    path = REPO_ROOT / "scripts" / "run_multi_seed.py"
    spec = importlib.util.spec_from_file_location("run_multi_seed", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_tee_stdout_writes_utf8_under_cp1252_locale(monkeypatch, tmp_path):
    script = _load_run_multi_seed()

    def cp1252_open(file, mode="r", *args, encoding=None, **kwargs):
        if "b" not in mode and encoding is None:
            encoding = "cp1252"
        return builtins.open(file, mode, *args, encoding=encoding, **kwargs)

    monkeypatch.setattr(script, "open", cp1252_open, raising=False)

    log_path = tmp_path / "train_log.txt"
    line = "  reasoning: gap 0.15 → add dropout"
    with script.tee_stdout(str(log_path)):
        print(line)

    assert log_path.read_text(encoding="utf-8").splitlines() == [line]