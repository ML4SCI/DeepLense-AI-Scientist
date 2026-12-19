"""Captured stdout/stderr text uses LF line endings on every OS (issue #514).

Pipe capture with ``encoding=`` applied universal newlines. The raw capture file
does not, so ``_read_capped_stream`` normalises after decoding.
"""

from __future__ import annotations

from pathlib import Path

import dlens.tools._sandbox as sandbox
from dlens.tools._sandbox import _read_capped_stream

_MARKER = sandbox._TRUNCATED_OUTPUT_MARKER


def _capture(tmp_path: Path, data: bytes) -> str:
    path = tmp_path / "capture.txt"
    path.write_bytes(data)
    return _read_capped_stream(str(path))


def test_crlf_under_the_cap_becomes_lf(tmp_path):
    assert _capture(tmp_path, b"one\r\ntwo\r\n") == "one\ntwo\n"


def test_lone_cr_is_left_alone(tmp_path):
    # Only CRLF is normalised; a lone \r (e.g. progress bars) is kept as written.
    assert _capture(tmp_path, b"10%\r50%\r100%\n") == "10%\r50%\r100%\n"


def test_lf_only_output_is_unchanged(tmp_path):
    assert _capture(tmp_path, b"one\ntwo\n") == "one\ntwo\n"


def test_crlf_over_the_cap_keeps_head_tail_and_marker_without_cr(tmp_path, monkeypatch):
    monkeypatch.setattr(sandbox, "_MAX_STREAM_BYTES", 64)
    data = b"line\r\n" * 100  # 600 bytes, well over the cap
    text = _capture(tmp_path, data)
    half = 32
    # Head = first half bytes decoded and normalized.
    # Tail = last half chars of the fully-normalized content (CRLF-aware).
    full_norm = data.decode().replace("\r\n", "\n")
    expected = (
        data[:half].decode().replace("\r\n", "\n")
        + _MARKER
        + full_norm[-half:]
    )
    assert text == expected
    assert _MARKER in text
    assert "\r" not in text


def test_cr_at_the_end_of_the_head_and_lf_at_the_start_of_the_tail(tmp_path, monkeypatch):
    # A CRLF pair split by the truncation boundary: the \r ends the head bytes
    # and the \n starts the tail bytes. Each half is normalised separately, so
    # the head keeps its \r and the tail keeps its \n (the cut CRLF pair is not rejoined).
    monkeypatch.setattr(sandbox, "_MAX_STREAM_BYTES", 64)
    data = b"x" * 31 + b"\r" + b"y" * 200 + b"\n" + b"z" * 31
    text = _capture(tmp_path, data)
    assert text == "x" * 31 + "\r" + _MARKER + "\n" + "z" * 31
