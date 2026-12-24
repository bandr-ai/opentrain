"""Agent providers are a table; the models a CLI reports are listed, with the static list as the fallback."""

from __future__ import annotations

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
    import pytest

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
