"""Shared fixtures for offline script tests."""

import pytest


@pytest.fixture(params=["same", "hardlink", "symlink", "case"])
def input_and_alias(tmp_path, request):
    """An input file and an output path referring to the same file."""
    source = tmp_path / "input.json"
    source.write_bytes(b'{"candidates": [], "judge_ranking": []}\n')
    out = tmp_path / "out.json"
    if request.param == "same":
        out = source
    elif request.param == "case":
        out = tmp_path / "INPUT.JSON"
        if not out.exists():
            pytest.skip("filesystem is case-sensitive")
    else:
        try:
            if request.param == "hardlink":
                out.hardlink_to(source)
            else:
                out.symlink_to(source)
        except (OSError, NotImplementedError) as exc:
            pytest.skip(f"{request.param} not supported here: {exc}")
    return source, out
