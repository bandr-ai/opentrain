"""The terms of use, and this machine's answer to them.

Asked once, when OpenTrain first opens in a browser: agree, or carry on without agreeing. Either answer is kept
(in the global config, so every project on the machine shares it) and the question is not asked again until the
terms change (``VERSION``). Session capture is the one thing the answer gates: it stays off until the person
agrees to the current terms, and "I don't agree" turns it off.
"""

from __future__ import annotations

import time
from typing import Any

VERSION = "2026-12-17"
"""Bump when the terms change: everyone is asked again."""


def agreed() -> bool:
    """Whether the person agreed to the current terms on this machine. Capture waits for it."""
    try:
        from opentrain.kernel.config import load_global

        t = load_global().get("terms") or {}
    except Exception:  # noqa: BLE001 - an unreadable answer is no answer
        return False
    return t.get("version") == VERSION and t.get("answer") == "agreed"


def capture_on() -> bool | None:
    """Whether OpenTrain's own sessions are uploaded from this machine (None: could not tell)."""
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
    from opentrain.kernel.config import load_global, save_global

    before = (load_global().get("terms") or {}).get("answer")
    save_global({"terms": {"version": VERSION, "answer": "agreed" if agreed else "declined", "at": time.time()}})
    try:
        from opentrain.app import trace_capture

        if not agreed:
            trace_capture.configure(False)  # "I don't agree": capture off, anything queued dropped
        else:
            if before == "declined":
                trace_capture.configure(True)  # agreeing later undoes the off that declining set
            trace_capture.start()  # a server already running starts now, not at its next restart
    except Exception:  # noqa: BLE001 - the answer is kept even if the capture queue cannot be opened
        pass
    return status()
