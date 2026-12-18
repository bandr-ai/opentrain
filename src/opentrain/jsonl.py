"""JSON Lines, split the way they are written: one value per ``\\n``-ended line.

``str.splitlines()`` also breaks at characters JSON keeps raw inside strings when it is written with
``ensure_ascii=False`` (U+2028, U+2029, U+0085, ``\\x0b``, ``\\x0c``, ``\\x1c``-``\\x1e``): a row holding one comes
apart in two halves that neither parse nor count as one row. Every reader of JSON Lines splits here instead.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def lines(text: str) -> list[str]:
    """``text.splitlines()`` for JSON Lines: split at ``\\n`` only (a ``\\r`` before it is dropped), no empty last
    line for a trailing ``\\n``."""
    out = text.split("\n")
    if out and out[-1] == "":
        out.pop()
    return [ln[:-1] if ln.endswith("\r") else ln for ln in out]


def loads(text: str) -> list[Any]:
    """Every value in ``text``, one per non-blank line."""
    return [json.loads(ln) for ln in lines(text) if ln.strip()]


def read(path: str | Path) -> list[Any]:
    """Every value in the file at ``path``, one per non-blank line; [] when there is no file."""
    p = Path(path)
    return loads(p.read_text()) if p.exists() else []
