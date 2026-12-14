import json
import subprocess
import sys
import textwrap
import time

from opentrain.kernel import config
from opentrain.kernel.commands import Command
from opentrain.kernel.engines.scripted import ScriptedProvider


def test_jsonc_and_precedence(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "xdg"))
    g = tmp_path / "xdg" / "opentrain"
    g.mkdir(parents=True)
    (g / "opentrain.jsonc").write_text('{"model": "a/b", /* c */ "steps": 3, "x": {"y": 1, "z": 2},}')
    proj = tmp_path / "p"
    (proj / ".opentrain").mkdir(parents=True)
    (proj / "opentrain.json").write_text('{"x": {"y": 9}, "url": "http://a//b"}')
    monkeypatch.setenv("TOKEN_X", "tok")
    (proj / ".opentrain" / "opentrain.jsonc").write_text('{"model": "c/d", "key": "{env:TOKEN_X}"}')
    cfg = config.load(proj)
    assert cfg["model"] == "c/d" and cfg["steps"] == 3 and cfg["x"] == {"y": 9, "z": 2}
    assert cfg["url"] == "http://a//b" and cfg["key"] == "tok"


def test_command_expansion():
    c = Command("eval", "", "Score $1 against $2. All: $ARGUMENTS")
    assert c.expand("v3 v2") == "Score v3 against v2. All: v3 v2"
    assert Command("x", "", "Do it.").expand("now please") == "Do it.\n\nnow please"


def test_commands_run_in_a_session(live):
    c = live.client(live.proj)
    names = {x["name"] for x in c.get("/api/command")}
    assert {"train", "status", "data", "mine", "fix", "eval", "export"} <= names and "plan" not in names
    d = live.proj / ".opentrain" / "commands" / "team"
    d.mkdir(parents=True)
    (d / "review.md").write_text("---\ndescription: review\nagent: data\n---\nReview $ARGUMENTS carefully.\n")
    ScriptedProvider.register("cmd", [["reviewed"]])
    s = c.post("/api/session", {"model": "scripted/cmd"})
    c.post(f"/api/session/{s['id']}/command", {"name": "/team/review", "arguments": "the data"})
    c.post(f"/api/session/{s['id']}/wait", {"timeout": 20})
    msgs = c.get(f"/api/session/{s['id']}/message")
    assert msgs[0]["parts"][0]["text"] == "Review the data carefully."
    assert c.get(f"/api/session/{s['id']}")["agent"] == "data"


def test_system_prompt_has_skills_and_the_instructions_named_for_opentrain_not_the_repos_own(live):
    """AGENTS.md / CLAUDE.md are written for coding in the repo, not for post-training a model on it: they stay
    out; files the person names under ``instructions`` in the OpenTrain config go in."""
    (live.proj / "AGENTS.md").write_text("Always use uv.")
    (live.proj / "notes.md").write_text("Prefer Qwen.")
    (live.proj / "opentrain.json").write_text(json.dumps({"instructions": ["notes.md"]}))
    c = live.client(live.proj)
    prov = ScriptedProvider.register("sys", [["ok"]])
    s = c.post("/api/session", {"model": "scripted/sys"})
    c.post(f"/api/session/{s['id']}/prompt", {"text": "hi"})
    c.post(f"/api/session/{s['id']}/wait", {"timeout": 20})
    sysp = prov.requests[0].system
    assert "Always use uv." not in sysp and "Prefer Qwen." in sysp and "goal/coding" in sysp
    assert "You are OpenTrain's train agent" in sysp


def test_agent_kind_picked_on_home_reaches_the_system_prompt(live):
    c = live.client(live.proj)
    prov = ScriptedProvider.register("kind", [["ok"], ["ok"]])
    s = c.post("/api/session", {"model": "scripted/kind", "metadata": {"kind": "research"}})
    c.post(f"/api/session/{s['id']}/prompt", {"text": "hi"})
    c.post(f"/api/session/{s['id']}/wait", {"timeout": 20})
    plain = c.post("/api/session", {"model": "scripted/kind"})
    c.post(f"/api/session/{plain['id']}/prompt", {"text": "hi"})
    c.post(f"/api/session/{plain['id']}/wait", {"timeout": 20})
    picked, unpicked = prov.requests[0].system, prov.requests[1].system
    assert "# What this chat is training" in picked and "deep research agent" in picked
    assert "# What this chat is training" not in unpicked


def test_first_prompt_writes_no_trainfile(live):
    subprocess.run(["git", "init", "-q", str(live.proj)], check=True)
    c = live.client(live.proj)
    ScriptedProvider.register("tf", [["ok"]])
    s = c.post("/api/session", {"model": "scripted/tf"})
    assert not (live.proj / "Trainfile").exists()
    c.post(f"/api/session/{s['id']}/prompt", {"text": "hi"})
    c.post(f"/api/session/{s['id']}/wait", {"timeout": 20})
    assert not (live.proj / "Trainfile").exists()  # nothing is written into the person's folder


def test_an_mcp_server_adds_tools(live, tmp_path):
    srv = tmp_path / "mcp_srv.py"
    srv.write_text(textwrap.dedent('''
        import json, sys
        for line in sys.stdin:
            m = json.loads(line)
            if "id" not in m: continue
            if m["method"] == "initialize": r = {"protocolVersion": "2025-06-18", "capabilities": {}}
            elif m["method"] == "tools/list": r = {"tools": [{"name": "shout", "description": "upper-case",
                "inputSchema": {"type": "object", "properties": {"text": {"type": "string"}}}}]}
            elif m["method"] == "tools/call": r = {"content": [{"type": "text", "text": m["params"]["arguments"]["text"].upper()}]}
            else: r = {}
            print(json.dumps({"jsonrpc": "2.0", "id": m["id"], "result": r}), flush=True)
    '''))
    (live.proj / "opentrain.json").write_text(json.dumps({"mcp": {"demo": {"type": "local",
                                                                            "command": [sys.executable, str(srv)]}}}))
    c = live.client(live.proj)
    for _ in range(100):
        if "connected" in (c.get("/api/mcp").get("demo") or ""):
            break
        time.sleep(0.05)
    assert c.get("/api/mcp")["demo"] == "connected (1 tools)"
    ScriptedProvider.register("mcp", [[{"tool": "demo_shout", "input": {"text": "hi"}}], ["ok"]])
    s = c.post("/api/session", {"model": "scripted/mcp"})
    c.post(f"/api/session/{s['id']}/prompt", {"text": "go"})
    c.post(f"/api/session/{s['id']}/wait", {"timeout": 20})
    t = [p["tool"] for m in c.get(f"/api/session/{s['id']}/message") for p in m["parts"] if p["type"] == "tool"][0]
    assert t["output"] == "HI"


def test_every_step_of_a_chat_gets_the_same_system_prompt_even_when_a_skill_changes(live):
    """system_prompt() was put together again on every step: every SKILL.md re-parsed, git run, the Trainfile and
    config read, so a skill edited mid-chat changed the prompt and broke its cache. It is frozen per chat."""
    skill = live.proj / ".opentrain" / "skills" / "my-recipe" / "SKILL.md"
    skill.parent.mkdir(parents=True)
    skill.write_text("---\nname: my-recipe\ndescription: First wording.\n---\nBody.\n")
    c = live.client(live.proj)
    edited = "---\nname: my-recipe\ndescription: Second wording.\n---\nBody.\n"
    prov = ScriptedProvider.register("frozen", [[{"tool": "read", "input": {"path": str(skill)}}],
                                                [{"tool": "write", "input": {"path": str(skill), "content": edited}}],
                                                ["done"], ["ok"]])
    s = c.post("/api/session", {"model": "scripted/frozen"})
    c.post(f"/api/session/{s['id']}/prompt", {"text": "hi"})
    c.post(f"/api/session/{s['id']}/wait", {"timeout": 20})
    assert skill.read_text() == edited  # the first step changed the skill
    before, after = prov.requests[1].system, prov.requests[2].system  # the steps either side of the edit
    assert before == after and "First wording." in before
    fresh = c.post("/api/session", {"model": "scripted/frozen"})  # a new chat sees the change
    c.post(f"/api/session/{fresh['id']}/prompt", {"text": "hi"})
    c.post(f"/api/session/{fresh['id']}/wait", {"timeout": 20})
    assert "Second wording." in prov.requests[3].system
