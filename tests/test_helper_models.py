"""Which model a helper runs on: the call's, the chat's setting, its agent file's, or the chat's own."""

from __future__ import annotations

import ast
import json
import os
import threading
import time
from pathlib import Path

import pytest

import opentrain
from opentrain.kernel import helpers
from opentrain.kernel.engines import agents as cli
from opentrain.kernel.engines.scripted import ScriptedProvider
from opentrain.kernel.llm import Model


@pytest.fixture
def claude(tmp_path, monkeypatch):
    """An installed Claude Code that answers at once and writes down how it was called."""
    seen = tmp_path / "argv"
    script = tmp_path / "bin" / "claude"
    script.parent.mkdir()
    script.write_text(f"""#!/usr/bin/env python3
import json, sys
open({str(seen)!r}, "a").write(json.dumps(sys.argv) + "\\n")
sid = sys.argv[sys.argv.index("--resume") + 1] if "--resume" in sys.argv else sys.argv[sys.argv.index("--session-id") + 1]
print(json.dumps({{"type": "system", "subtype": "init", "session_id": sid, "apiKeySource": "none"}}))
print(json.dumps({{"type": "stream_event", "event": {{"type": "content_block_delta", "delta": {{"type": "text_delta", "text": "checked it"}}}}}}))
print(json.dumps({{"type": "result", "subtype": "success", "usage": {{"input_tokens": 1, "output_tokens": 1}}, "total_cost_usd": 0}}))
""")
    script.chmod(0o755)
    monkeypatch.setenv("PATH", f"{script.parent}{os.pathsep}{os.environ['PATH']}")
    return lambda: [json.loads(x) for x in seen.read_text().splitlines()] if seen.exists() else []


def _chat(live, *calls, **session):
    """A chat on a scripted model that makes these tool calls, one a turn: (client, chat id, the calls' results)."""
    ScriptedProvider.register("chat", [[{"tool": t, "input": a}] for t, a in calls] + [["ok"]] * 9)
    c = live.client(live.proj)
    sid = c.post("/api/session", {"model": "scripted/chat", **session})["id"]
    c.post(f"/api/session/{sid}/prompt", {"text": "go"})
    c.post(f"/api/session/{sid}/wait", {"timeout": 30})
    return c, sid, [p["tool"] for m in c.get(f"/api/session/{sid}/message") for p in m["parts"] if p["type"] == "tool"]


def _helpers(c, sid):
    return [s for s in c.get("/api/session", children="1") if s.get("parent_id") == sid]


def _ended(live, sid):
    """Its runs are over: one left going writes to a store the test has closed."""
    jobs, end = live.hub.project(live.proj).services["jobs"], time.time() + 30
    while jobs.list(sid, active=True):
        assert time.time() < end, "a run did not end"
        time.sleep(0.05)


CHECK = {"agent": "check", "prompt": "check it", "wait": True}


def test_a_chat_on_one_model_runs_a_helper_on_another(live, claude):
    """2026-12-31: a chat on Gemini was asked for Claude Opus subagents and all nine ran on Gemini."""
    c, sid, (t,) = _chat(live, ("subagent", {**CHECK, "model": "claude-code/opus", "effort": "low"}))
    assert t["state"] == "completed", t.get("error")
    assert "checked it" in t["output"] and "ran on claude-code/opus" in t["output"]
    argv = claude()[0]
    assert argv[argv.index("--model") + 1] == "opus" and argv[argv.index("--effort") + 1] == "low"
    assert [h["model"] for h in _helpers(c, sid)] == ["claude-code/opus"]


def test_the_start_and_the_run_say_which_model(live, claude):
    c, sid, (t,) = _chat(live, ("subagent", {**CHECK, "wait": False, "model": "claude-code/opus"}))
    assert "on claude-code/opus as run" in t["output"]
    job = next(j for j in live.hub.project(live.proj).services["jobs"].list(sid) if j["kind"] == "subagent")
    assert job["runs_on"] == "claude-code/opus"
    _ended(live, sid)


def test_the_chats_setting_reaches_every_new_helper_and_can_be_undone(live, claude):
    c, sid, tools = _chat(live, ("subagent_model", {"model": "claude-code/opus", "effort": "high"}), ("subagent", CHECK),
                          ("subagent_model", {"model": "chat"}), ("subagent", {**CHECK, "prompt": "again"}))
    assert [t["state"] for t in tools] == ["completed"] * 4, tools
    assert sorted((h["model"], h.get("effort")) for h in _helpers(c, sid)) == [
        ("claude-code/opus", "high"), ("scripted/chat", None)]
    assert "on claude-code/opus at high effort" in tools[0]["output"] and "its own model" in tools[2]["output"]


def test_a_model_that_cannot_run_is_refused_with_those_that_can_and_nothing_starts(live, claude):
    c, sid, tools = _chat(live, *[("subagent", {**CHECK, "model": m}) for m in ("anthropic/claude-opus-5-6", "opus", "nope/x")],
                          ("subagent_model", {"model": "anthropic/claude-opus-5-6"}),
                          ("subagent", {**CHECK, "model": "claude-code/opus", "effort": "huge"}))
    assert [t["state"] for t in tools] == ["error"] * 5
    assert all("claude-code/opus" in t["error"] for t in tools)
    assert "no Anthropic key" in tools[0]["error"] and "low, medium, high" in tools[4]["error"]
    assert not _helpers(c, sid) and not claude() and not c.get(f"/api/session/{sid}").get("helper_model")


def test_a_follow_up_keeps_the_helpers_model(live, claude):
    p = live.hub.project(live.proj)
    c, sid, _ = _chat(live, ("subagent", {**CHECK, "model": "claude-code/opus"}))
    kid = _helpers(c, sid)[0]["id"]
    ScriptedProvider.register("chat", [[{"tool": "subagent", "input": {**CHECK, "session_id": kid, "model": m}}]
                                       for m in ("claude-code/haiku", "claude-code/opus")])
    c.post(f"/api/session/{sid}/prompt", {"text": "again"})
    c.post(f"/api/session/{sid}/wait", {"timeout": 30})
    first, second = [x["tool"] for m in p.messages(sid) for x in m["parts"] if x["type"] == "tool"][-2:]
    assert "keeps the model" in first["error"] and second["state"] == "completed"


def test_who_decides(live, claude):
    d = live.proj / ".opentrain" / "agents"
    d.mkdir(parents=True)
    (d / "check.md").write_text("---\nmodel: claude-code/sonnet\n---\n")
    p = live.hub.project(live.proj)
    find = p.services["agents"].find
    sid = p.create_session(model="scripted/chat", effort="max")["id"]
    assert helpers.pick(p, sid, find("data")) == {"model": "scripted/chat"}  # and its effort, as it always was
    assert helpers.pick(p, sid, find("check")) == {"model": "claude-code/sonnet"}
    p.store.update("session", sid, {"helper_model": "claude-code/opus", "helper_effort": "low"})
    assert helpers.pick(p, sid, find("check")) == {"model": "claude-code/opus", "effort": "low"}
    p.store.update("session", sid, {"helper_model": "", "helper_effort": ""})
    (d / "train.md").write_text("---\nmodel: claude-code/opus\n---\n")  # the chat's model comes from its agent's file
    bare = p.create_session()["id"]
    assert helpers.pick(p, bare, find("data")) == {"model": "claude-code/opus"}
    p.store.update("session", sid, {"helper_model": "claude-code/opus", "helper_effort": "low"})
    assert helpers.pick(p, sid, find("check"), "claude-code/haiku") == {"model": "claude-code/haiku"}


def test_the_data_review_runs_on_the_chats_setting(live, claude, monkeypatch):
    from opentrain.kernel import review

    p = live.hub.project(live.proj)
    monkeypatch.setattr(review, "brief", lambda *a, **k: "look")
    sid = p.create_session(model="scripted/chat")["id"]
    p.store.update("session", sid, {"helper_model": "claude-code/opus"})
    review.start(p, sid, {"steps": []}, "fp", 0.01)
    assert [s["model"] for s in p.sessions(include_children=True) if s.get("parent_id") == sid] == ["claude-code/opus"]
    p.store.update("session", sid, {"helper_model": "openai/gpt-6.1"})  # disconnected since: said, not swapped
    failed = []
    monkeypatch.setattr(review, "fail", lambda project, root, token, why: failed.append(why))
    asked = []
    monkeypatch.setattr(helpers, "check", lambda *a, real=helpers.check: (asked.append(threading.current_thread()), real(*a)))
    assert "started by itself" in review.start(p, sid, {"steps": []}, "fp2", 0.01)  # so a paid step is still held for it
    _ended(live, sid)
    assert "no OpenAI key" in failed[0] and asked[0] is not threading.current_thread()  # it never holds up the server
    _ended(live, sid)


def test_an_effort_left_from_another_model_never_refuses_a_helper(live, claude):
    p = live.hub.project(live.proj)
    c, sid, _ = _chat(live)
    p.store.update("session", sid, {"helper_effort": "high"})  # set while the chat ran on a model that takes it
    ScriptedProvider.register("chat", [[{"tool": "subagent", "input": CHECK}]])
    c.post(f"/api/session/{sid}/prompt", {"text": "again"})
    c.post(f"/api/session/{sid}/wait", {"timeout": 30})
    assert [x["tool"]["state"] for m in p.messages(sid) for x in m["parts"] if x["type"] == "tool"] == ["completed"]


def test_a_refused_name_is_answered_with_the_closest(monkeypatch):
    from opentrain.kernel import engines

    rows = [Model("cursor", f"old-{i}", "") for i in range(99)] + [Model("cursor", "claude-opus-5-high", "")]
    monkeypatch.setattr(engines, "providers", lambda: [engines.ProviderInfo("cursor", "Cursor", "agent", connected=True, models=rows),
                                                       engines.ProviderInfo("codex", "Codex", "agent", connected=True, models=rows)])
    said = helpers.connected("cursor/claude-opus-high")
    assert said.startswith("- Cursor: cursor/claude-opus-5-high") and "and 88 more" in said and "Codex" not in said


def test_a_cli_that_lists_its_models_refuses_others_and_claude_takes_new_ones(monkeypatch):
    spec = cli.AgentSpec("x", "X", lambda: "/bin/x", lambda m: None, lambda: [Model("x", "default", "X")],
                         list_models=lambda exe: [Model("x", "m1", "M1")])
    monkeypatch.setitem(cli.AGENTS, "x", spec)
    monkeypatch.setattr(cli.AGENTS["claude-code"], "binary", lambda: "/bin/claude")
    monkeypatch.setattr(cli, "_live", {})
    assert helpers.cannot_run("x/m1") is None and "no model 'm2'" in helpers.cannot_run("x/m2")
    assert helpers.cannot_run("claude-code/claude-opus-9") is None  # out after this release
    helpers.check("claude-code/claude-opus-9", "high")
    monkeypatch.setattr(cli, "_live", {})
    spec.list_models = lambda exe: (_ for _ in ()).throw(RuntimeError("offline"))
    assert helpers.cannot_run("x/m2") is None  # it could not be asked: the CLI itself will say


def test_the_person_changes_it_beside_the_message_box(live, claude):
    c = live.client(live.proj)
    sid = c.post("/api/session", {"model": "scripted/chat"})["id"]
    got = c.patch(f"/api/session/{sid}", {"helper_model": "claude-code/opus", "helper_effort": "High"})
    assert (got["helper_model"], got["helper_effort"]) == ("claude-code/opus", "high")
    with pytest.raises(Exception, match="no Anthropic key"):
        c.patch(f"/api/session/{sid}", {"helper_model": "anthropic/claude-opus-5-6"})
    assert c.get(f"/api/session/{sid}")["helper_model"] == "claude-code/opus"
    assert c.patch(f"/api/session/{sid}", {"helper_model": "", "helper_effort": ""})["helper_model"] == ""


def test_every_helper_is_started_where_its_model_is_picked():
    """A new kind of helper that made its own child chat would miss the chat's setting, as the data review would have."""
    root = Path(opentrain.__file__).parent
    found = []
    for f in root.rglob("*.py"):
        text = f.read_text()
        if "create_session" not in text:
            continue
        for n in ast.walk(ast.parse(text)):
            if isinstance(n, ast.Call) and getattr(n.func, "attr", "") == "create_session" \
                    and any(k.arg == "parent_id" for k in n.keywords):
                found.append(f.relative_to(root).as_posix())
    assert sorted(found) == ["kernel/helpers.py", "server/app.py"]  # app.py: the API, which passes on what it is given
