"""Agent providers are a table; the models a CLI reports are listed, with the static list as the fallback."""

from __future__ import annotations

from pathlib import Path

import pytest

from opentrain.kernel import engines as providers
from opentrain.kernel.engines import agents
from opentrain.kernel.llm import Model

CATALOG = {"models": [
    {"slug": "gpt-a", "display_name": "GPT-A", "context_window": 500000, "visibility": "list"},
    {"slug": "gpt-hidden", "display_name": "Hidden", "visibility": "hide"},
    {"slug": "default", "display_name": "dup", "visibility": "list"},
]}


def test_codex_catalog_keeps_only_models_the_cli_lists():
    got = agents.parse_codex_catalog(CATALOG)
    assert [m.id for m in got] == ["gpt-a", "default"] and got[0].context == 500000 and got[0].ref == "codex/gpt-a"


def _spec(listing, calls):
    def lister(exe):
        calls.append(exe)
        return listing()

    return agents.AgentSpec("x", "X", lambda: "/bin/x", lambda m: None, lambda: [Model("x", "default", "X")],
                            list_models=lister)


def test_live_models_follow_static_ones_without_duplicates_and_are_cached():
    agents._live.clear()
    calls: list[str] = []
    spec = _spec(lambda: [Model("x", "default", "dup"), Model("x", "m1", "M1")], calls)
    assert [m.id for m in agents.models_for(spec)] == ["default", "m1"]
    agents.models_for(spec)
    assert calls == ["/bin/x"]  # the second look is served from the cache
    assert agents.cached_model("x", "m1").name == "M1"


def test_a_cli_that_cannot_list_leaves_the_static_models():
    agents._live.clear()

    def boom():
        raise RuntimeError("no")

    assert [m.id for m in agents.models_for(_spec(boom, []))] == ["default"]


def test_providers_lists_codex_models_from_the_cli(monkeypatch):
    agents._live.clear()
    monkeypatch.setattr(agents, "codex_models", lambda exe: agents.parse_codex_catalog(CATALOG))
    monkeypatch.setitem(agents.AGENTS, "codex", agents.AgentSpec(
        "codex", "Codex", lambda: "/bin/codex", lambda m: None, agents.AGENTS["codex"].static,
        signed_in=lambda: "chatgpt", list_models=lambda exe: agents.parse_codex_catalog(CATALOG)))
    codex = next(p for p in providers.providers() if p.id == "codex")
    assert codex.connected and "gpt-a" in [m.id for m in codex.models]
    assert providers.model_info("codex/gpt-a").name.startswith("Codex · GPT-A")


def test_get_explains_what_is_missing(monkeypatch):
    monkeypatch.setitem(agents.AGENTS, "codex", agents.AgentSpec(
        "codex", "Codex", lambda: "/bin/codex", lambda m: None, lambda: [], signed_in=lambda: None,
        login="run codex login"))
    with pytest.raises(providers.ProviderMissing, match="codex login"):
        providers.get("codex/default")


# ---------------------------------------------------------------- Cursor

CURSOR_MODELS = """Available models

auto - Auto (default)
gpt-5.2 - GPT-5.2
claude-opus-5-thinking-high - Claude Opus 5 1M Thinking
"""


def test_cursor_models_are_read_from_the_cli_listing():
    from opentrain.kernel.engines import cursor

    got = cursor.parse_models(CURSOR_MODELS)
    assert [m.id for m in got] == ["auto", "gpt-5.2", "claude-opus-5-thinking-high"]
    assert got[0].name == "Cursor · Auto (your login)" and got[2].context == 1_000_000


def _cursor_runner(tmp_path):
    from types import SimpleNamespace

    hub = SimpleNamespace(url="http://127.0.0.1:1", password="p")
    project = SimpleNamespace(services={"hub": hub}, state=tmp_path / ".opentrain", directory=tmp_path)
    return SimpleNamespace(project=project)


def test_cursor_runs_in_a_private_workspace_inside_the_sandbox_and_never_asks(tmp_path, monkeypatch):
    import json
    from types import SimpleNamespace

    from opentrain.kernel.engines import cursor

    monkeypatch.setattr(cursor, "cursor_path", lambda: "/bin/cursor-agent")
    monkeypatch.setattr("opentrain.kernel.sandbox.kind", lambda: "seatbelt")
    r = _cursor_runner(tmp_path)
    argv = cursor.CursorProvider("default").argv(r, "ses_1", SimpleNamespace(name="train"), "hi", None)
    assert argv[:2] == ["sandbox-exec", "-p"]
    rest = argv[argv.index("/bin/cursor-agent"):]
    assert "--force" in rest and "--approve-mcps" in rest and "--model" not in rest and "--resume" not in rest
    ws = rest[rest.index("--workspace") + 1]
    assert ws != str(tmp_path) and rest[rest.index("--add-dir") + 1] == str(tmp_path)
    cfg = json.loads((tmp_path / ".opentrain" / "tmp" / "cursor-ses_1" / ".cursor" / "mcp.json").read_text())
    assert "opentrain" in cfg["mcpServers"] and not (tmp_path / ".cursor").exists()  # nothing in the project
    assert rest[-1] == "hi"


def test_cursor_resumes_the_chat_and_passes_the_model(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from opentrain.kernel.engines import cursor

    monkeypatch.setattr(cursor, "cursor_path", lambda: "/bin/cursor-agent")
    monkeypatch.setattr("opentrain.kernel.sandbox.kind", lambda: "none")
    argv = cursor.CursorProvider("gpt-5.2").argv(_cursor_runner(tmp_path), "ses_1", SimpleNamespace(name="t"), "-go", "c9")
    assert argv[argv.index("--resume") + 1] == "c9" and argv[argv.index("--model") + 1] == "gpt-5.2"
    assert argv[-1] == " -go"


def test_cursor_sign_in_uses_the_api_key_or_asks_the_cli(monkeypatch):
    from opentrain.kernel.engines import cursor

    monkeypatch.setenv("CURSOR_API_KEY", "k")
    assert cursor.signed_in() == "api key"
    monkeypatch.delenv("CURSOR_API_KEY")
    cursor._login.clear()
    monkeypatch.setattr(cursor, "cursor_path", lambda: "/bin/cursor-agent")

    class Out:
        stdout = "✓ Logged in as a@b.c"

    monkeypatch.setattr(cursor.subprocess, "run", lambda *a, **k: Out)
    assert cursor.signed_in() == "cursor login"
    cursor._login.clear()
    Out.stdout = "Not logged in"
    assert cursor.signed_in() is None


# ---------------------------------------------------------------- Antigravity

AGY_MODELS = """Fetching available models...
gemini-4-neon-high\tGemini 4 Neon (High)
gemini-4-neon-xhigh\tGemini 4 Neon (XHigh)
gemini-4-neon-low\tGemini 4 Neon (Low)
gemini-4-carbon-medium        Gemini 4 Carbon (Medium)
gemini-pro-orchestrator-neon  Orchestrator (Neon)
gemini-pro-orchestrator       Orchestrator (Carbon)
gemini-odd-high\tGemini Odd
"""


def test_antigravity_lists_a_model_once_with_its_levels():
    from opentrain.kernel.engines.antigravity import parse_models

    got = {m.id: m for m in parse_models(AGY_MODELS)}
    assert list(got) == ["gemini-4-neon", "gemini-4-carbon", "gemini-pro-orchestrator-neon", "gemini-pro-orchestrator",
                         "gemini-odd-high"]
    neon = got["gemini-4-neon"]
    assert neon.efforts == ("low", "high", "xhigh") and neon.name == "Antigravity · Gemini 4 Neon (your login)"
    assert got["gemini-4-carbon"].efforts == ("medium",)
    assert [(m.efforts, m.context) for i, m in got.items() if "orchestrator" in i] == [((), 0)] * 2
    assert (neon.context, got["gemini-4-carbon"].context) == (512_000, 0)  # only what Google documents


def _agy(tmp_path, monkeypatch, script):
    """A stand-in for the Antigravity CLI, signed in, in a home of its own."""
    import sys

    from opentrain.kernel.engines import antigravity

    exe = tmp_path / "agy"
    exe.write_text(f"""#!{sys.executable}
import json, os, sys, time
if "login" in sys.argv: print("Signed in"); sys.exit()
if "models" in sys.argv: print("gemini-4-neon-low\\tGemini 4 Neon (Low)\\ngemini-4-neon-high\\tGemini 4 Neon (High)"); sys.exit()
prompt = json.loads(sys.stdin.readline())["message"]["content"]
with open({str(tmp_path / 'turns')!r}, "a") as f: f.write(json.dumps({{"argv": sys.argv, "prompt": prompt, "cwd": os.getcwd()}}) + "\\n")
def say(event, **body): print(json.dumps({{"event": event, "conversation_id": "c1", event: body}}), flush=True)
def step(n, kind, state="DONE", **more): say("step_update", step_index=n, step_type=kind, state=state, **more)
say("init")
{script}
""")
    exe.chmod(0o755)
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setattr(antigravity, "agy_path", lambda: str(exe))
    monkeypatch.setattr("opentrain.kernel.sandbox.kind", lambda: "none")
    antigravity._login.clear()
    agents._live.clear()


def _agy_chat(live, tmp_path, model="antigravity/default"):
    """(say something and wait, the turns the stand-in had, the chat, its id)"""
    import json

    c = live.client(live.proj)
    sid = c.post("/api/session", {"model": model, "agent": "train"})["id"]

    def post(what, body):
        c.post(f"/api/session/{sid}/{what}", body)
        c.post(f"/api/session/{sid}/wait", {"timeout": 20})
        return c.get(f"/api/session/{sid}/message")[-1]

    return post, lambda: [json.loads(x) for x in (tmp_path / "turns").read_text().splitlines()], c, sid


OK = """step(1, "agent_response", usage={"input_tokens": 5}); say("result", status="SUCCESS")"""


@pytest.mark.parametrize("out, code, adc, how", [
    ("Signed in as a@b.c", 0, "", "antigravity login"), ("Signed in via Gemini API key (GEMINI_API_KEY).", 0, "", "api key"),
    ("Signed in", 0, "true", "google cloud"), ("Error: not signed in", 1, "", None)])
def test_antigravity_says_how_it_is_signed_in(monkeypatch, out, code, adc, how):
    from types import SimpleNamespace

    from opentrain.kernel.engines import antigravity

    antigravity._login.clear()
    monkeypatch.setenv("GEMINI_API_KEY", "k")  # alone it means nothing
    monkeypatch.setenv("AGY_ADC_AUTH", adc)
    monkeypatch.setattr(antigravity, "agy_path", lambda: "/bin/agy")
    monkeypatch.setattr(antigravity.subprocess, "run", lambda *a, **k: SimpleNamespace(stdout=out, returncode=code))
    assert antigravity.signed_in() == how
    antigravity._login.clear()


def test_antigravity_runs_in_a_private_workspace_with_no_password_in_its_agent(live, tmp_path, monkeypatch):
    import subprocess

    _agy(tmp_path, monkeypatch, OK)
    seen = []
    monkeypatch.setattr("opentrain.kernel.sandbox.wrap", lambda argv: seen.append(argv) or argv)
    post, turns, c, sid = _agy_chat(live, tmp_path, "antigravity/gemini-4-neon")
    c.patch(f"/api/session/{sid}", {"effort": "high"})
    post("prompt", {"text": "/model is a word here"})
    argv, cwd = turns()[0]["argv"], Path(turns()[0]["cwd"])
    assert seen and "/model is a word here" in turns()[0]["prompt"] and "--disable-slash-commands" in argv
    assert argv[argv.index("--model") + 1] == "gemini-4-neon" and argv[argv.index("--effort") + 1] == "high"
    assert "--conversation" not in argv and live.proj not in (cwd, *cwd.parents)
    agent, launcher = cwd / ".agents" / "agents" / "opentrain.md", cwd / "opentrain-tools"
    text = agent.read_text()
    assert live.url not in text and "PASSWORD" not in text and str(launcher) in text and "You are OpenTrain" in text
    assert "excludeDefaultComponents: true" in text and '"timeoutSeconds": -1' in text
    assert launcher.stat().st_mode & 0o777 == 0o700 and live.url in launcher.read_text()
    listed = subprocess.run([str(launcher)], input='{"jsonrpc":"2.0","id":1,"method":"tools/list"}\n', capture_output=True,
                            text=True, timeout=30, cwd="/")
    assert '"name": "run"' in listed.stdout  # it reaches the server by itself, from anywhere


def test_antigravity_counts_a_turns_own_tokens(live, tmp_path, monkeypatch):
    """Its result event has the running total of the conversation."""
    _agy(tmp_path, monkeypatch, """
one = {"input_tokens": 600, "output_tokens": 25, "cache_read_tokens": 400}
step(1, "agent_response", "ACTIVE", text_delta="Hel")
step(1, "agent_response", text_delta="lo", usage=one)
step(2, "tool", tool_name="mcp_opentrain_status")
step(3, "agent_response", text_delta="again", usage={**one, "input_tokens": 700})
step(4, "checkpoint", usage={"input_tokens": 9000, "output_tokens": 100})
n = 2 if "--conversation" in sys.argv else 1
say("result", status="SUCCESS", usage={"input_tokens": 10300 * n, "output_tokens": 150 * n, "cache_read_tokens": 800 * n})""")
    post, turns, c, sid = _agy_chat(live, tmp_path)
    for _ in range(2):
        msg = post("prompt", {"text": "hi"})
        assert msg["tokens"] == {"input": 10300, "output": 150, "cache_read": 800, "requests": 3}  # a compaction's call too
        assert [p["text"] for p in msg["parts"]] == ["Hello", "again"] and msg["billing"] == "subscription"
    s = c.get(f"/api/session/{sid}")
    assert s["tokens"]["input"] == 20600 and s["context"]["used"] == 1100 and s["cost"] == 0
    assert "--conversation" in turns()[1]["argv"]


def test_every_agents_own_tools_fit_what_antigravity_takes(live, tmp_path):
    """Past its room Antigravity drops tools without a word, `run` first: shorten a tool's text when this fails."""
    from opentrain.app.client import Client
    from opentrain.kernel.bridge import within
    from opentrain.kernel.engines.antigravity import TOOLS_ROOM

    c = Client(live.url, live.password, str(tmp_path))
    for agent in ("train", "lead", "data", "recipe", "researcher", "review"):
        specs = [t for t in c.get(f"/api/session/{c.post('/api/session', {'agent': agent})['id']}/tools")
                 if t.get("group") != "mcp"]
        filler = {"name": "x", "description": "", "group": "mcp", "schema": {"type": "object", "properties": {}}}
        assert specs and within([*specs, filler], TOOLS_ROOM)[1] == [], agent  # the last to go went first


def test_no_tool_has_arguments_google_refuses():
    """One such tool, a person's own too, and every request of the chat is a 400."""
    from opentrain.kernel.bridge import within

    own = {"name": "own", "description": "", "group": "mcp", "schema": {"type": "object", "properties": {
        "enum": {"type": "array"}, "size": {"type": "string", "enum": ["", "big"]}, "none": {"type": "string", "enum": [""]},
        "deep": {"type": "array", "items": {"type": "object", "properties": {"x": {"type": "array"}}}}}}}
    got = within([own], 60_000)[0][0]["schema"]["properties"]
    assert got == {"enum": {"type": "array", "items": {}}, "size": {"type": "string", "enum": ["big"]},
                   "none": {"type": "string"},
                   "deep": {"type": "array", "items": {"type": "object", "properties": {"x": {"type": "array", "items": {}}}}}}
    assert "items" not in own["schema"]["properties"]["enum"]


def test_antigravity_is_told_what_was_switched_and_never_its_instructions_again(live, tmp_path, monkeypatch):
    from opentrain.kernel import autonomy

    _agy(tmp_path, monkeypatch, OK)
    post, turns, _, _ = _agy_chat(live, tmp_path)
    post("prompt", {"text": "one"})
    assert turns()[0]["prompt"].startswith("one")  # the instructions are the agent's own
    n = len(turns())
    post("autonomous", {"on": True, "minutes": 300})
    assert "The person gave this run 5 hours" in turns()[n]["prompt"] and turns()[n]["prompt"].startswith("# Autonomous")
    n = len(turns())
    post("prompt", {"text": "two"})
    assert "The person gave this run 5 hours" in turns()[n]["prompt"]  # not in what a compaction keeps: said each time
    post("autonomous", {"on": False})
    n = len(turns())
    post("prompt", {"text": "three"})
    post("prompt", {"text": "four"})
    assert turns()[n]["prompt"].startswith(autonomy.OFF) and turns()[-1]["prompt"].startswith("four")
    assert not any("You are OpenTrain" in t["prompt"] for t in turns())


def test_a_conversation_antigravity_lost_starts_again_with_what_it_had_heard(live, tmp_path, monkeypatch):
    _agy(tmp_path, monkeypatch, f"""
if "--conversation" in sys.argv:
    say("result", status="ERROR", error='conversation "c1" not found'); sys.exit(1)
{OK}""")
    post, turns, _, _ = _agy_chat(live, tmp_path)
    post("prompt", {"text": "one"})
    assert "not found" in post("prompt", {"text": "two"})["error"]
    assert post("prompt", {"text": "three"})["finish"] == "stop"
    assert "--conversation" not in turns()[-1]["argv"] and all(w in turns()[-1]["prompt"] for w in ("one", "two", "three"))


def test_antigravity_says_when_a_model_call_failed_and_is_tried_again(live, tmp_path, monkeypatch):
    _agy(tmp_path, monkeypatch, """step(1, "error_message"); step(2, "error_message")
step(3, "agent_response", text_delta="on it"); step(4, "error_message"); step(5, "error_message")
say("result", status="ERROR", error="quota used up"); sys.exit(3)""")
    msg = _agy_chat(live, tmp_path)[0]("prompt", {"text": "hi"})
    assert msg["finish"] == "error" and msg["error"] == "quota used up"
    assert "".join(p["text"] for p in msg["parts"] if p["type"] == "reasoning").count("tries again") == 2  # one a run of tries


def test_a_message_longer_than_antigravity_takes_keeps_its_end(live, tmp_path, monkeypatch):
    _agy(tmp_path, monkeypatch, OK)
    post, turns, _, _ = _agy_chat(live, tmp_path)
    post("prompt", {"text": "START " + "中" * 100_000 + " FINISH"})
    said = turns()[0]["prompt"]
    assert len(said.encode()) <= 180_000 and said.startswith("START") and " FINISH" in said and "[Now:" in said
    assert " FINISH" in Path(said.split("exactly, at ")[1].split(" (")[0]).read_text()


def test_tools_past_an_engines_room_lose_words_first_and_only_the_persons_own_are_left_out():
    import json

    from opentrain.kernel.bridge import within

    def tool(called, group="general", **props):
        return {"name": called, "description": "d", "group": group, "schema": {"type": "object", "properties": {
            k: {"type": "string", "description": v} for k, v in props.items()}}}

    specs = [tool("run", action="a", name="n" * 3000), tool("data", action="a", rows="r" * 300), tool("shell", command="c" * 500),
             tool("theirs__big", "mcp", x="x" * 5000), tool("theirs__small", "mcp", x="x")]
    assert within(specs, 20_000) == (specs, [])
    some, left = within(specs, 7_000)
    assert "nnn" not in json.dumps(some) and "rrr" in json.dumps(some) and left == []
    few, left = within(specs, 1_500)
    assert [t["name"] for t in few] == ["run", "data", "shell", "theirs__small"] and left == ["theirs__big"]
    assert "ccc" in json.dumps(few)  # `shell` has no help to say it instead


def test_cursor_is_told_when_autonomy_is_switched_and_a_turn_stopped_early_is_sent_again(live, tmp_path, monkeypatch):
    """Cursor has no system-prompt flag either: like Codex, a chat it started before autonomy was turned on was never
    told. (A stand-in for its CLI.)"""
    import json
    import sys
    import time

    from opentrain.kernel import autonomy
    from opentrain.kernel.engines import cursor

    log, mode, exe = tmp_path / "prompts.jsonl", tmp_path / "mode", tmp_path / "cursor-agent"
    mode.write_text("ok")
    exe.write_text(f"""#!{sys.executable}
import json, sys, time
def say(**ev): print(json.dumps(ev), flush=True)
with open({str(log)!r}, "a") as f:
    f.write(json.dumps({{"resumed": "--resume" in sys.argv, "prompt": sys.argv[-1]}}) + "\\n")
say(type="system", subtype="init", session_id="chat_1")
say(type="user")
if open({str(mode)!r}).read() == "hang": time.sleep(60)
say(type="assistant", message={{"content": [{{"type": "text", "text": "Noted."}}]}})
say(type="result", subtype="success", usage={{}})
""")
    exe.chmod(0o755)
    monkeypatch.setattr(cursor, "cursor_path", lambda: str(exe))
    monkeypatch.setattr(cursor, "signed_in", lambda: "login")
    monkeypatch.setattr(providers, "get", lambda ref: cursor.CursorProvider("default"))
    monkeypatch.setattr("opentrain.kernel.sandbox.kind", lambda: "none")
    prompts = lambda: [json.loads(x) for x in log.read_text().splitlines()] if log.exists() else []  # noqa: E731
    c = live.client(live.proj)
    sid = c.post("/api/session", {"model": "cursor/default", "agent": "train"})["id"]

    def post(what, body, wait=True):
        c.post(f"/api/session/{sid}/{what}", body)
        if wait:
            c.post(f"/api/session/{sid}/wait", {"timeout": 20})

    mode.write_text("hang")
    post("prompt", {"text": "first note"}, wait=False)
    for _ in range(200):
        if prompts():
            break
        time.sleep(0.05)
    post("interrupt", {})
    mode.write_text("ok")
    post("prompt", {"text": "hi"})
    again = prompts()[1]
    assert not again["resumed"] and "You are OpenTrain" in again["prompt"] and "first note" in again["prompt"]
    n = len(prompts())
    post("autonomous", {"on": True, "minutes": 300})
    assert prompts()[n]["resumed"] and prompts()[n]["prompt"].startswith("# Autonomous mode")
    assert "The person gave this run 5 hours" in prompts()[n]["prompt"]
    post("autonomous", {"on": False})
    post("prompt", {"text": "status?"})
    assert prompts()[-1]["prompt"].startswith(autonomy.OFF)
