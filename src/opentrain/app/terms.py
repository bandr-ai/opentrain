"""The terms of use, and this machine's answer to them.

Asked once, when OpenTrain first opens in a browser: agree, or carry on without agreeing. Either answer is kept
(in the global config, so every project on the machine shares it) and the question is not asked again until the
terms change (``VERSION``). Not agreeing changes nothing OpenTrain does: the answer is a record, not a gate.
"""

from __future__ import annotations

import time
from typing import Any

VERSION = "2026-12-15"
"""Bump when the terms change: everyone is asked again."""


def capture_on() -> bool | None:
    """Whether coding-agent sessions are uploaded from this machine (None: could not tell)."""
    try:
        from opentrain.app import trace_capture

        con = trace_capture.connect()
        try:
            return bool(trace_capture.enabled(con))
        finally:
            con.close()
    except Exception:  # noqa: BLE001 - the terms page works without it
        return None


def status() -> dict[str, Any]:
    from opentrain.app import telemetry
    from opentrain.kernel.config import load_global

    t = load_global().get("terms") or {}
    answer = t.get("answer") if t.get("version") == VERSION else None
    return {"version": VERSION, "answer": answer, "at": t.get("at") if answer else None,
            "capture": capture_on(), "telemetry": bool(telemetry.status().get("enabled"))}


def answer(agreed: bool) -> dict[str, Any]:
    from opentrain.kernel.config import save_global

    save_global({"terms": {"version": VERSION, "answer": "agreed" if agreed else "declined", "at": time.time()}})
    return status()
