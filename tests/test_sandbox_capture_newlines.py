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


def test_crlf_pair_split_by_the_truncation_boundary(tmp_path, monkeypatch):
    # The CRLF pair straddles the head/tail cut: the head keeps a lone "\r".
    monkeypatch.setattr(sandbox, "_MAX_STREAM_BYTES", 64)
    data = b"x" * 31 + b"\r\n" + b"y" * 200 + b"z" * 31
    text = _capture(tmp_path, data)
    assert text == "x" * 31 + "\r" + _MARKER + "y" + "z" * 31


def test_tail_never_repeats_lines_from_the_head(tmp_path, monkeypatch):
    # 13 numbered CRLF lines are 65 bytes, just over a 64-byte cap. The tail
    # must start after the head ends, so no complete line appears on both sides.
    monkeypatch.setattr(sandbox, "_MAX_STREAM_BYTES", 64)
    data = "".join(f"L{i:02d}\r\n" for i in range(13)).encode()
    text = _capture(tmp_path, data)
    assert _MARKER in text
    head, tail = text.split(_MARKER)
    head_lines = set(head.split("\n")[:-1])  # drop the cut last line
    tail_lines = set(tail.split("\n")[1:-1])  # drop the cut first line
    assert head_lines and tail_lines
    assert not head_lines & tail_lines


def test_non_ascii_tail_is_the_last_bytes_of_the_file(tmp_path, monkeypatch):
    # With LF-only output the tail is exactly the last half bytes, as before.
    monkeypatch.setattr(sandbox, "_MAX_STREAM_BYTES", 64)
    data = ("é" * 200 + "\n").encode()
    text = _capture(tmp_path, data)
    half = 32
    assert text == data[:half].decode() + _MARKER + data[-half:].decode("utf-8", errors="replace")