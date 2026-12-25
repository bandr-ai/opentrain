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


def test_a_chat_stopped_before_claude_code_saved_it_starts_again(live, tmp_path, monkeypatch):
    """Stopped right after `init`, the real CLI has saved no session: every later turn resumed it and failed with "No
    conversation found with session ID", and the person's message was marked as read."""
    import json
    import time

    log, mode = tmp_path / "args.jsonl", tmp_path / "mode"
    mode.write_text("hang")
    script = tmp_path / "bin" / "claude"
    script.parent.mkdir()
    script.write_text(f"""#!/usr/bin/env python3
import json, sys, time
def say(**ev): print(json.dumps(ev), flush=True)
a = sys.argv
flag = "--resume" if "--resume" in a else "--session-id"
open({str(log)!r}, "a").write(json.dumps({{"flag": flag, "id": a[a.index(flag) + 1], "prompt": a[a.index("-p") + 1] if not a[a.index("-p") + 1].startswith("--") else sys.stdin.read()}}) + "\\n")
if any(x.startswith("- ") for x in a): sys.exit("error: unknown option")  # as the real CLI
say(type="system", subtype="init", session_id=a[a.index(flag) + 1])
mode = open({str(mode)!r}).read()
if mode == "hang": time.sleep(60)
if mode == "gone":
    say(type="result", subtype="error_during_execution", is_error=True, total_cost_usd=0, errors=["No conversation found with session ID: x"])
    sys.exit(1)
say(type="stream_event", event={{"type": "message_start"}})
say(type="stream_event", event={{"type": "content_block_delta", "delta": {{"type": "text_delta", "text": "Noted."}}}})
say(type="result", subtype="success", usage={{}}, total_cost_usd=0.1, result="The log says: No conversation found")
""")
    script.chmod(script.stat().st_mode | stat.S_IEXEC)
    monkeypatch.setenv("PATH", f"{script.parent}{os.pathsep}{os.environ['PATH']}")
    c = live.client(live.proj)
    sid = c.post("/api/session", {"model": "claude-code/opus", "agent": "train"})["id"]
    c.post(f"/api/session/{sid}/prompt", {"text": "train a router"})
    for _ in range(200):
        if log.exists() and log.read_text():
            break
        time.sleep(0.05)
    c.post(f"/api/session/{sid}/interrupt", {})
    mode.write_text("ok")
    for text in ("go", "next"):
        c.post(f"/api/session/{sid}/prompt", {"text": text})
        c.post(f"/api/session/{sid}/wait", {"timeout": 20})
    first, again, after = [json.loads(x) for x in log.read_text().splitlines()]
    assert again["flag"] == "--session-id" and again["id"] != first["id"] and "train a router" in again["prompt"]
    assert after["flag"] == "--resume" and after["id"] == again["id"] and "train a router" not in after["prompt"]
    mode.write_text("gone")  # a chat such a Stop broke before: the session it names was never saved
    c.post(f"/api/session/{sid}/prompt", {"text": "use the small model"})
    c.post(f"/api/session/{sid}/wait", {"timeout": 20})
    mode.write_text("ok")
    c.post(f"/api/session/{sid}/prompt", {"text": "well?"})
    c.post(f"/api/session/{sid}/wait", {"timeout": 20})
    healed = json.loads(log.read_text().splitlines()[-1])
    assert healed["flag"] == "--session-id" and "use the small model" in healed["prompt"]
    assert "train a router" in healed["prompt"]  # the new session has read none of the chat
    from opentrain.kernel.engines.claude_code import EARLIER

    assert EARLIER in healed["prompt"] and EARLIER not in again["prompt"] and EARLIER not in after["prompt"]
    c.post(f"/api/session/{sid}/prompt", {"text": "long," * 40_000})  # over what Linux takes as one argument
    c.post(f"/api/session/{sid}/wait", {"timeout": 20})
    assert json.loads(log.read_text().splitlines()[-1])["prompt"].count("long,") == 40_000
    for text in ("- use the small model\n- 2 epochs", "well?"):  # a list, as an argument, read as a flag
        c.post(f"/api/session/{sid}/prompt", {"text": text})
        c.post(f"/api/session/{sid}/wait", {"timeout": 20})
    said = [json.loads(x)["prompt"] for x in log.read_text().splitlines()][-2:]
    assert said[0].startswith("- use the small model") and said[1].startswith("well?")


def test_an_engine_new_to_the_chat_is_given_the_news_that_came_with_an_earlier_ones_call(live):
    """News handed over inside a call is in no message an engine is given: a new thread never heard the job failed."""
    from opentrain.kernel.engines.claude_code import ClaudeCodeProvider

    c = live.client(live.proj)
    sid = c.post("/api/session", {"model": "scripted/x", "agent": "train"})["id"]
    p = live.hub.project(live.proj)
    runner = p.services["runner"]
    for role, text, more in (("user", "train a router", {}), ("synthetic", "Job j1 failed: OOM", {"answered_in_turn": True})):
        m = p.store.create("message", {"session_id": sid, "role": role, "time": {"created": 1.0}, **more})
        p.store.create("part", {"session_id": sid, "message_id": m["id"], "type": "text", "text": text})
    engine = ClaudeCodeProvider("opus")
    prompt, ids = engine._prompt(runner, sid, set())
    assert "train a router" in prompt and "Job j1 failed: OOM" in prompt and len(ids) == 2
    assert "OOM" not in engine._prompt(runner, sid, {ids[0]})[0]  # the engine whose call carried it had it


def test_an_engine_the_chat_comes_back_to_is_given_the_news_another_one_had(live, monkeypatch):
    """Claude Code, then Codex, whose call brings a job's result, then Claude Code again: it never heard the result."""
    import asyncio

    from opentrain.kernel import engines
    from opentrain.kernel.engines.claude_code import ClaudeCodeProvider
    from opentrain.kernel.engines.codex import CodexProvider

    class Codex:
        kind = "agent"

        async def run_turn(self, runner, turn, agent, ref):
            sid = turn.session_id
            m = runner.store.create("message", {"session_id": sid, "role": "assistant", "agent": agent.name, "model": ref,
                                                "time": {"created": 2.0}})
            turn.message_id = m["id"]
            asyncio.get_running_loop().call_later(0.2, lambda: runner.prompt(
                sid, "Job j1 succeeded. val 0.91", delivery="queue", synthetic=True, job_news=True, in_call=True))
            for i, cmd in enumerate(("sleep 0.6", "echo next")):
                await runner.external_tool_call(sid, "shell", {"command": cmd}, f"c{i}")
            runner.store.update("message", m["id"], {"finish": "stop", "time": {"completed": 3.0}})

    real = engines.get
    monkeypatch.setattr(engines, "get", lambda ref: Codex() if ref == "codex/x" else real(ref))
    c = live.client(live.proj)
    sid = c.post("/api/session", {"model": "codex/x", "agent": "train"})["id"]
    p = live.hub.project(live.proj)
    runner = p.services["runner"]
    first = p.store.create("message", {"session_id": sid, "role": "user", "time": {"created": 1.0}})
    c.post(f"/api/session/{sid}/prompt", {"text": "carry on"})
    c.post(f"/api/session/{sid}/wait", {"timeout": 20})
    back, ids = ClaudeCodeProvider("opus")._prompt(runner, sid, {first["id"]})
    assert "carry on" in back and back.count("Job j1 succeeded. val 0.91") == 1
    assert "Job j1" not in ClaudeCodeProvider("opus")._prompt(runner, sid, {first["id"], *ids})[0]  # told once
    assert "Job j1" not in CodexProvider("x")._prompt(runner, sid, {first["id"]})[0]  # its own call brought it
