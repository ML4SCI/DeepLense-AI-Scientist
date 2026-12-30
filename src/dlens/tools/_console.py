"""Console output that cannot stop a run."""

from __future__ import annotations

import sys

# Python's defaults: redirected output uses "surrogateescape" on Windows and in the
# C locale, and "strict" elsewhere. Neither can write a character the encoding lacks.
_DEFAULT_HANDLERS = ("strict", "surrogateescape")


def escape_unencodable_stdout() -> None:
    """Print characters stdout can't encode as escapes instead of raising.

    On Windows, redirected output uses the locale encoding (often cp1252), so a
    model-written ``→`` would raise UnicodeEncodeError and lose the run. The
    encoding itself is kept, and so is another error handler the user chose.
    """
    reconfigure = getattr(sys.stdout, "reconfigure", None)
    if reconfigure is not None and sys.stdout.errors in _DEFAULT_HANDLERS:
        reconfigure(errors="backslashreplace")
