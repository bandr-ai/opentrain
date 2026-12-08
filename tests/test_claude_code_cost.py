"""Claude Code as the engine reports a running total per resumed session; a chat's cost is not the sum of totals."""

from __future__ import annotations

import os
import stat


def _fake_claude(tmp_path, totals):
    """A `claude` that prints one stream-json turn, with the next running total each time it is run."""
    counter = tmp_path / "turns"
    counter.write_text("0")
    script = tmp_path / "bin" / "claude"
    script.parent.mkdir()
    script.write_text(f"""#!/usr/bin/env python3
import json, sys
p = {str(counter)!r}
n = int(open(p).read()); open(p, "w").write(str(n + 1))
totals = {totals!r}
sid = sys.argv[sys.argv.index("--resume") + 1] if "--resume" in sys.argv else sys.argv[sys.argv.index("--session-id") + 1]
print(json.dumps({{"type": "system", "subtype": "init", "session_id": sid, "apiKeySource": "ANTHROPIC_API_KEY"}}))
print(json.dumps({{"type": "result", "subtype": "success", "usage": {{"input_tokens": 10, "output_tokens": 5}},
                  "total_cost_usd": totals[min(n, len(totals) - 1)]}}))
""")
    script.chmod(script.stat().st_mode | stat.S_IEXEC)
    return script.parent


def test_each_turn_records_what_it_added_not_the_running_total(live, tmp_path, monkeypatch):
    bin_dir = _fake_claude(tmp_path, [0.10, 0.30, 0.45])
    monkeypatch.setenv("PATH", f"{bin_dir}{os.pathsep}{os.environ['PATH']}")
    c = live.client(live.proj)
    s = c.post("/api/session", {"model": "claude-code/opus", "agent": "train"})
    for text in ("one", "two", "three"):
        c.post(f"/api/session/{s['id']}/prompt", {"text": text})
        c.post(f"/api/session/{s['id']}/wait", {"timeout": 20})
    costs = [m.get("cost") for m in c.get(f"/api/session/{s['id']}/message") if m["role"] == "assistant"]
    assert [round(x, 2) for x in costs] == [0.10, 0.20, 0.15]
    assert round(c.get(f"/api/session/{s['id']}")["cost"], 2) == 0.45
