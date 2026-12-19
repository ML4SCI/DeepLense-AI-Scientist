import os
import pytest


@pytest.fixture
def symlink_support(tmp_path):
    probe_target = tmp_path / "probe_target"
    probe_target.write_text("ok")
    probe_link = tmp_path / "probe_link"

    try:
        os.symlink(probe_target, probe_link)
    except OSError as exc:
        pytest.skip(f"symlinks not permitted here: {exc}")
