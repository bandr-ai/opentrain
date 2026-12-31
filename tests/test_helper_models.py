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
print(json.dumps({{"type": "system", "subtype": "init", "session_id": sid, "apiKeySource": "none", "model": "claude-opus-5-6"}}))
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


def test_a_label_that_cannot_be_written_does_not_fail_the_helper(live, claude, monkeypatch):
    p = live.hub.project(live.proj)
    real = p.store.update

    def update(kind, oid, patch, **kw):
        if kind == "job" and set(patch) == {"runs_on"}:
            raise RuntimeError("database is locked")
        return real(kind, oid, patch, **kw)

    monkeypatch.setattr(p.store, "update", update)
    c, sid, _ = _chat(live, ("subagent", {**CHECK, "wait": False, "model": "claude-code/default"}))
    _ended(live, sid)
    (job,) = [j for j in p.services["jobs"].list(sid) if j["kind"] == "subagent"]
    assert job["state"] == "succeeded" and "checked it" in job["result"]
    c.post(f"/api/session/{sid}/wait", {"timeout": 30})


@pytest.mark.parametrize("record", ["directory", "odd line"])
def test_a_codex_record_that_cannot_be_read_costs_only_the_name(tmp_path, monkeypatch, record):
    from opentrain.kernel.engines.codex import CodexProvider

    f = tmp_path / "rollout-x-th1.jsonl"
    f.mkdir() if record == "directory" else f.write_text('{"type": "turn_context", "payload": "x"}\n')
    monkeypatch.setattr(CodexProvider, "_record", lambda self, thread: f)
    assert CodexProvider("default")._ran("th1", 0) is None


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
    p.store.update("session", sid, {"helper_model": "claude-code/default"})
    review.start(p, sid, {"steps": []}, "fp", 0.01)
    assert [s["model"] for s in p.sessions(include_children=True) if s.get("parent_id") == sid] == ["claude-code/default"]
    p.store.update("session", sid, {"helper_model": "openai/gpt-6.1"})  # disconnected since: said, not swapped
    failed = []
    monkeypatch.setattr(review, "fail", lambda project, root, token, why: failed.append(why))
    asked = []
    monkeypatch.setattr(helpers, "check", lambda *a, real=helpers.check: (asked.append(threading.current_thread()), real(*a)))
    assert "started by itself" in review.start(p, sid, {"steps": []}, "fp2", 0.01)  # so a paid step is still held for it
    _ended(live, sid)
    assert {j["runs_on"] for j in p.services["jobs"].list(sid)} == {"claude-code/claude-opus-5-6", "openai/gpt-6.1"}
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


def _offered(c, sid):
    return next(t["description"] for t in c.get(f"/api/session/{sid}/tools") if t["name"] == "subagent")


def _list(monkeypatch, read):
    """The process's list of connected models, read with ``read``."""
    monkeypatch.setattr(helpers, "LISTING", helpers.Listing(read))
    return helpers.LISTING


def _until(done, why):
    end = time.time() + 20
    while not done():
        assert time.time() < end, why
        time.sleep(0.02)


def _listed(monkeypatch, text):
    listing = _list(monkeypatch, lambda: text)
    listing.get()
    _until(lambda: listing.text, "the models were not listed")


def test_a_chat_is_told_the_subagents_and_models_and_a_helper_is_not(live, monkeypatch):
    """2026-12-31: six chats guessed `general` and `antigravity/gemini-neon`, and were refused before they got it right."""
    d = live.proj / ".opentrain" / "agents"
    d.mkdir(parents=True)
    (d / "poet.md").write_text("---\nmode: subagent\ndescription: Writes verse, e.g. odes. Not prose.\n---\nWrite.")
    (d / "quiet.md").write_text("---\nmode: subagent\nhidden: true\n---\nHush.")
    _listed(monkeypatch, "- X: x/one, x/two")
    c, sid, _ = _chat(live)
    said = _offered(c, sid)
    assert "\n- data: Builds" in said and "\n- check: Checks" in said and "- poet: Writes verse, e.g. odes\n" in said
    assert "- recipe, framework, explore, lead, researcher: " in said and said.endswith("- X: x/one, x/two")
    assert "quiet" not in said and "train:" not in said
    p = live.hub.project(live.proj)
    kid = p.create_session(agent="train", model="scripted/chat", parent_id=sid)["id"]
    static = p.services["tools"].tools["subagent"].description
    assert _offered(c, kid) == static and "x/one" not in static
    schema = next(t for t in c.get(f"/api/session/{sid}/tools") if t["name"] == "subagent")["schema"]
    assert not any("enum" in schema["properties"][k] for k in ("agent", "model"))  # one added later is accepted


def test_a_chats_names_never_change_once_told(live, monkeypatch):
    """Another text would lose the chat its prompt cache."""
    _listed(monkeypatch, "- X: x/one")
    c, sid, _ = _chat(live)
    first = _offered(c, sid)
    _listed(monkeypatch, "- X: x/two")
    d = live.proj / ".opentrain" / "agents"
    d.mkdir(parents=True)
    (d / "poet.md").write_text("---\nmode: subagent\ndescription: Writes verse.\n---\nWrite.")
    writes = []
    p = live.hub.project(live.proj)
    monkeypatch.setattr(p.store, "publish", lambda kind, body, real=p.store.publish, **kw: (
        writes.append(kind) if "subagent_names" in body else None, real(kind, body, **kw))[1])
    c.post(f"/api/session/{sid}/prompt", {"text": "again"})
    c.post(f"/api/session/{sid}/wait", {"timeout": 30})
    assert _offered(c, sid) == first and "x/one" in first and not writes
    new = c.post("/api/session", {"model": "scripted/chat"})["id"]
    said = [_offered(c, new) for _ in range(3)]
    assert "x/two" in said[0] and "- poet: " in said[0] and len(set(said)) == 1 and len(writes) == 1


def test_a_cli_that_hangs_on_its_models_holds_up_nothing(live, monkeypatch):
    go = threading.Event()
    spec = cli.AgentSpec("x", "X", lambda: "/bin/x", lambda m: None, lambda: [Model("x", "default", "X")],
                         list_models=lambda exe: (go.wait(30), [Model("x", "m1", "M1")])[1])
    monkeypatch.setattr(cli, "AGENTS", {"x": spec})
    monkeypatch.setattr(cli, "_live", {})
    listing = _list(monkeypatch, helpers.connected)
    try:
        t0 = time.time()
        c, sid, _ = _chat(live)
        said = _offered(c, sid)
        assert time.time() - t0 < 10 and not go.is_set() and not listing.text
        assert "- check: " in said and "Models for" not in said
        assert "subagent_names" not in c.get(f"/api/session/{sid}")  # not kept: the models are still to come
    finally:
        go.set()
    _until(lambda: listing.text, "the models were not listed")
    assert _offered(c, sid).endswith("- X: x/m1")


def test_opening_the_app_lists_the_models(live, monkeypatch):
    monkeypatch.setattr(cli, "AGENTS", {})
    listing = _list(monkeypatch, lambda: "- X: x/one")
    live.client(live.proj).get("/api/model")
    _until(lambda: listing.text, "the models were not listed")


def test_a_list_that_fails_keeps_the_last(monkeypatch):
    reads = iter(["- X: x/one", RuntimeError("offline"), "- X: x/two"])

    def read():
        if isinstance(said := next(reads), Exception):
            raise said
        return said

    listing = helpers.Listing(read)
    listing.WAIT = 10
    assert [listing.get() for _ in range(3)] == ["- X: x/one", "- X: x/one", "- X: x/two"]


def test_a_provider_connected_after_the_app_opened_is_told(live, monkeypatch):
    monkeypatch.setattr(cli, "AGENTS", {})
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    listing = _list(monkeypatch, helpers.connected)
    listing.WAIT = 10
    live.client(live.proj).get("/api/model")
    assert listing.text and "openai/" not in listing.text
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    c, sid, _ = _chat(live)
    assert "openai/gpt" in _offered(c, sid)


def test_two_first_looks_keep_one_text(live, monkeypatch):
    p = live.hub.project(live.proj)
    session = p.create_session(model="scripted/chat")
    _listed(monkeypatch, "- X: x/one")
    p.store.update("session", session["id"], {"subagent_names": "the other look's"})  # after this one read the chat
    assert helpers._names(p, session, 0) == "the other look's"


def test_a_long_list_names_one_of_each_family(monkeypatch):
    from opentrain.kernel import engines

    many = [Model("cursor", m, "") for m in ("default", *(f"gpt-{i}" for i in range(98)), "composer-2.5")]
    few = [Model("codex", m, "") for m in ("default", "gpt-a")]
    monkeypatch.setattr(engines, "providers", lambda: [
        engines.ProviderInfo("cursor", "Cursor", "agent", connected=True, models=many),
        engines.ProviderInfo("codex", "Codex", "agent", connected=True, models=few)])
    cursor, codex = helpers.connected().splitlines()
    assert "99 models, such as cursor/gpt-0, cursor/composer-2.5; a wrong name" in cursor
    assert codex == "- Codex: codex/gpt-a"


def test_many_subagents_leave_room_for_the_models(live, monkeypatch):
    """Claude Code cuts a tool's description at 4,096 characters, and the models are at its end."""
    d = live.proj / ".opentrain" / "agents"
    d.mkdir(parents=True)
    for i in range(30):
        (d / f"poet{i}.md").write_text(f"---\nmode: subagent\ndescription: {'Writes verse ' * 30}\n---\nWrite.")
    _listed(monkeypatch, "- X: x/one")
    c, sid, _ = _chat(live)
    said = _offered(c, sid)
    assert len(said) <= 4096 and "- poet29" in said and said.endswith("- X: x/one")


def test_too_many_names_are_cut_and_both_kinds_stay(live, monkeypatch):
    d = live.proj / ".opentrain" / "agents"
    d.mkdir(parents=True)
    (d / "aa.md").write_text(f"---\nmode: subagent\ndescription: {'写诗并检查每一行的韵律' * 16}\n---\nWrite.")
    for i in range(130):
        (d / f"engineering-specialist-{i}.md").write_text("---\nmode: subagent\n---\nWrite.")
    _listed(monkeypatch, "- X: " + ", ".join(f"x/a-long-model-name-{i}" for i in range(200)))
    c, sid, _ = _chat(live)
    said = _offered(c, sid)
    assert len(said) <= 4096 and "- aa" in said and "x/a-long-model-name-9," in said
    assert helpers._cut("写诗并检查" * 9, 10) == "写诗并检查写诗并检…"  # one long word keeps its start


def test_the_model_behind_claudes_default_is_said(live, claude):
    c, sid, (named, bare) = _chat(live, ("subagent", {**CHECK, "model": "claude-code/claude-opus-5-6"}),
                                  ("subagent", {**CHECK, "model": "claude-code/default"}))
    assert "ran on claude-code/claude-opus-5-6]" in named["output"]
    assert "ran on claude-code/default (claude-opus-5-6)]" in bare["output"]
    ScriptedProvider.register("chat", [[{"tool": "subagent", "input": {**CHECK, "wait": False,
                                                                       "model": "claude-code/default"}}]] + [["ok"]] * 9)
    c.post(f"/api/session/{sid}/prompt", {"text": "again"})
    c.post(f"/api/session/{sid}/wait", {"timeout": 30})
    _ended(live, sid)
    jobs = [j for j in live.hub.project(live.proj).services["jobs"].list(sid) if j["kind"] == "subagent"]
    assert [j["runs_on"] for j in jobs] == ["claude-code/claude-opus-5-6"]
    c.post(f"/api/session/{sid}/wait", {"timeout": 30})


def test_the_model_behind_codexs_default_is_read_from_its_own_record(live, tmp_path, monkeypatch):
    """Codex 0.180 names it only in its session file, a ``turn_context`` line per turn. Never the person's config.toml:
    OpenTrain runs Codex without it."""
    home, script = tmp_path / "codex-home", tmp_path / "bin" / "codex"
    home.mkdir()
    (home / "auth.json").write_text('{"auth_mode": "chatgpt"}')
    (home / "config.toml").write_text('model = "gpt-from-config"')
    script.parent.mkdir()
    script.write_text(f"""#!/usr/bin/env python3
import json, pathlib, sys
f = pathlib.Path({str(home)!r}, "sessions", "2026", "12", "31", "rollout-2026-12-31T00-00-00-th1.jsonl")
f.parent.mkdir(parents=True, exist_ok=True)
turn = f.read_text().count("turn_context") + 1 if f.exists() else 1
rows = [{{"type": "turn_context", "payload": {{"model": f"gpt-real-{{turn}}"}}}}] if turn < 3 else []
rows.append({{"type": "response_item", "payload": {{"role": "assistant", "content": []}}}})
with f.open("a") as out:
    out.writelines(json.dumps({{"timestamp": "t", "ordinal": i, **r}}) + "\\n" for i, r in enumerate(rows))
for ev in ({{"type": "thread.started", "thread_id": "th1"}},
           {{"type": "item.completed", "item": {{"id": "i", "type": "agent_message", "text": "checked it"}}}},
           {{"type": "turn.completed", "usage": {{"input_tokens": 1, "output_tokens": 1}}}}):
    print(json.dumps(ev))
""")
    script.chmod(0o755)
    monkeypatch.setenv("PATH", f"{script.parent}{os.pathsep}{os.environ['PATH']}")
    monkeypatch.setenv("CODEX_HOME", str(home))
    monkeypatch.setattr("opentrain.kernel.sandbox.kind", lambda: "none")
    c, sid, (t,) = _chat(live, ("subagent", {**CHECK, "model": "codex/default"}))
    assert "checked it" in t["output"] and "ran on codex/default (gpt-real-1)]" in t["output"]
    kid = _helpers(c, sid)[0]["id"]
    said = []
    for _ in range(2):  # its next turn has its own line; one without a line says nothing, not the turn before's
        c.post(f"/api/session/{kid}/prompt", {"text": "more"})
        c.post(f"/api/session/{kid}/wait", {"timeout": 30})
        said.append([m for m in c.get(f"/api/session/{kid}/message") if m["role"] == "assistant"][-1].get("ran_model"))
    assert said == ["gpt-real-2", None]
