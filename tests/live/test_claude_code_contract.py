"""Claude Code itself, through a chat: what the stand-ins in ``tests/test_context_reading.py`` take for granted.

Three turns of its small model on the person's own login: ``OPENTRAIN_LIVE_CLAUDE=1 uv run --extra dev pytest -q
tests/live/test_claude_code_contract.py``."""

from __future__ import annotations

import os
import random

import pytest

pytestmark = pytest.mark.skipif(os.environ.get("OPENTRAIN_LIVE_CLAUDE") != "1", reason="calls the real Claude Code")


def test_a_real_summary_is_seen_and_the_first_message_comes_back_whole(live, monkeypatch):
    monkeypatch.setenv("CLAUDE_CODE_AUTO_COMPACT_WINDOW", "250000")
    pick = random.Random(1)

    def notes(n):
        return " ".join(f"{pick.choice(('river', 'lamp', 'orbit', 'maple'))}{pick.randint(1, 999)}" for _ in range(n))

    c = live.client(live.proj)
    sid = c.post("/api/session", {"model": "claude-code/haiku", "agent": "train"})["id"]

    def send(text):
        c.post(f"/api/session/{sid}/prompt", {"text": text})
        c.post(f"/api/session/{sid}/wait", {"timeout": 100})
        return [p for m in c.get(f"/api/session/{sid}/message") for p in m["parts"]]

    send(f"{notes(2500)} The harbour code is CEDAR-9182. {notes(7500)} Use no tools. Reply with only: ok")
    send(f"{notes(20_000)} Use no tools. Reply with only: ok")
    parts = send(f"{notes(20_000)} Run the shell command `echo one`. Then reply with only the harbour code from my first message.")
    (summary,) = [p for p in parts if p["type"] == "compaction"]
    assert summary["before"] > summary["after"] > 0
    (call,) = [p["tool"] for p in parts if p["type"] == "tool"]
    assert len(call["output"]) > 50_000 and "one" in call["output"][:40]
    assert "CEDAR-9182" in [p["text"] for p in parts if p["type"] == "text"][-1]
    reading = c.get(f"/api/session/{sid}")["context"]
    assert reading["window"] == 250_000
    assert reading["used"] > summary["after"] + 30_000  # what came back was read, not put in a file
