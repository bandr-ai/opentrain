"""A message written while the agent works, by how it is sent (``interrupt`` on ``POST /api/session/{sid}/prompt``):

- ``true`` (the chat's Send): a reply being written is replaced; a running command goes on, the agent hears the
  person at once, and the command's result reaches it when it ends.
- absent: the same for a running command.
- ``"force"`` (the chat's Stop & send): the running command is killed, then the message is delivered. So does Stop.

On 24-26 Dec 2026 every chat message killed the running command: 20 tool calls in three live runs."""

import json
import subprocess
import threading
import time
from contextlib import suppress

import pytest
from test_asking import _until
from test_codex_provider import _fake_codex

from opentrain.app.client import ClientError
from opentrain.kernel.engines.scripted import ScriptedProvider
from opentrain.kernel.tool import Tool, ToolError, schema


class _Cli:
    """An agent CLI: its first turn makes one tool call, every other turn only ends."""
    kind = "agent"

    def __init__(self, name, args):
        self.call, self.got, self.turns = (name, args), [], 0

    async def run_turn(self, runner, turn, agent, ref):
        msg = runner.store.create("message", {"session_id": turn.session_id, "role": "assistant", "agent": agent.name,
                                              "model": ref, "time": {"created": time.time()},
                                              "tokens": {"input": 0, "output": 0}, "cost": 0.0})
        turn.message_id = msg["id"]
        self.turns += 1
        if self.turns == 1:
            self.got.append((await runner.external_tool_call(turn.session_id, *self.call, "c1")).output)
        runner.store.update("message", msg["id"], {"finish": "stop", "time": {"completed": time.time()}})


class _Chat:
    def __init__(self, live, model):
        self.c = live.client(live.proj)
        self.sid = self.c.post("/api/session", {"model": model, "agent": "train"})["id"]

    def say(self, text, **how):
        return self.c.post(f"/api/session/{self.sid}/prompt", {"text": text, **how})

    def stop(self):
        return self.c.post(f"/api/session/{self.sid}/interrupt", {"stop_subagents": True})

    def status(self):
        return self.c.get(f"/api/session/{self.sid}")["status"]

    def texts(self, role):
        return [p["text"] for m in self.c.get(f"/api/session/{self.sid}/message") if m["role"] == role
                for p in m["parts"] if p["type"] == "text"]

    def tool(self):
        return next((p["tool"] for m in self.c.get(f"/api/session/{self.sid}/message") for p in m["parts"]
                     if p["type"] == "tool"), None)

    def running(self):
        _until(lambda: self.tool() and self.tool()["state"] == "running")


@pytest.fixture
def cli(live, monkeypatch):
    from opentrain.kernel import engines

    def chat(name, args):
        agent, real = _Cli(name, args), engines.get
        monkeypatch.setattr(engines, "get", lambda ref: agent if ref == "fake/cli" else real(ref))
        return _Chat(live, "fake/cli"), agent
    return chat


@pytest.mark.parametrize("how", [{"interrupt": True}, {}])
def test_a_message_leaves_the_running_command_running(cli, tmp_path, how):
    done = tmp_path / "done"
    chat, agent = cli("shell", {"command": f"sleep 2; echo built 42; touch {done}"})
    chat.say("go")
    chat.running()
    t0 = time.time()
    chat.say("is it cooking?", **how)
    _until(lambda: agent.got)
    assert time.time() - t0 < 1.5 and "is it cooking?" in agent.got[0]  # heard while the command runs
    _until(lambda: any("built 42" in t for t in chat.texts("synthetic")))
    assert done.exists() and chat.tool()["state"] == "completed" and "built 42" in chat.tool()["output"]
    _until(lambda: chat.status() == "idle")
    assert sum("built 42" in t for t in chat.texts("synthetic")) == 1  # its result reached the agent, once
    assert chat.texts("user") == ["go", "is it cooking?"]


@pytest.mark.parametrize("how", [{"interrupt": True}, {}])
def test_a_message_leaves_the_command_running_on_an_api_model_too(live, tmp_path, how):
    done = tmp_path / "done"
    model = ScriptedProvider.register(f"mid{len(how)}", [
        [{"tool": "shell", "input": {"command": f"sleep 2; echo built 42; touch {done}"}}], ["cooking"], ["it is built"]])
    chat = _Chat(live, f"scripted/mid{len(how)}")
    chat.say("go")
    chat.running()
    chat.say("is it cooking?", **how)
    _until(lambda: len(model.requests) == 2, 1.5)
    assert "is it cooking?" in json.dumps(model.requests[1].messages[-1])
    _until(lambda: len(model.requests) == 3)
    assert "built 42" in json.dumps(model.requests[2].messages[-1])
    assert done.exists() and chat.tool()["state"] == "completed"


def test_a_second_message_while_a_command_was_left_running_does_not_kill_it(cli, tmp_path):
    done = tmp_path / "done"
    chat, agent = cli("shell", {"command": f"sleep 2; touch {done}"})
    chat.say("go")
    chat.running()
    for text in ("one", "two"):
        chat.say(text, interrupt=True)
        _until(lambda: agent.got)
        time.sleep(0.3)
    _until(lambda: chat.tool()["state"] == "completed")
    assert done.exists() and chat.texts("user") == ["go", "one", "two"]


def test_a_forced_message_kills_the_command_and_is_delivered(cli, tmp_path):
    done = tmp_path / "done"
    chat, agent = cli("shell", {"command": f"sleep 2; touch {done}"})
    chat.say("go")
    chat.running()
    chat.say("stop that, do X", interrupt="force")
    _until(lambda: agent.turns == 2)
    assert chat.tool()["state"] == "error" and chat.texts("user") == ["go", "stop that, do X"]
    time.sleep(2.2)
    assert not done.exists()


@pytest.mark.parametrize("end", ["stop", "force"])
def test_a_command_left_running_can_still_be_ended(cli, tmp_path, end):
    """The chat is at work for as long as the command runs, so Stop is there to press, and the agent, which was
    told to expect a result, hears that none will come."""
    done = tmp_path / "done"
    chat, agent = cli("shell", {"command": f"sleep 3; touch {done}"})
    chat.say("go")
    chat.running()
    chat.say("hm", interrupt=True)
    _until(lambda: agent.got)
    time.sleep(0.5)  # its turn is over
    assert chat.status() == "busy"
    chat.stop() if end == "stop" else chat.say("do X", interrupt="force")
    assert chat.tool()["state"] == "error"
    assert sum("No result will come" in t for t in chat.texts("synthetic")) == 1
    time.sleep(3.2)
    assert not done.exists() and chat.status() == "idle"


def test_an_unknown_way_to_interrupt_is_refused(live):
    with pytest.raises(ClientError, match="interrupt must be"):
        _Chat(live, "scripted/none").say("hi", interrupt="now")


@pytest.mark.parametrize("cut", ["stop", "force"])
def test_a_write_that_finished_is_not_recorded_as_failed(live, cli, tmp_path, cut):
    """2026-12-26 04:45: an ``edit`` cut by a message was stored as an error, and the file had the change. A tool that
    runs in a thread cannot be stopped: the record says what it did."""
    f = tmp_path / "f"

    def slow_write(ctx):
        time.sleep(1)
        f.write_text("changed")
        return "wrote f"

    live.hub.project(live.proj).services["tools"].add(Tool("slow_write", "Writes.", schema(), slow_write))
    chat, _ = cli("slow_write", {})
    chat.say("go")
    chat.running()
    chat.stop() if cut == "stop" else chat.say("wait", interrupt="force")
    _until(f.exists)
    time.sleep(0.3)
    tool = chat.tool()
    assert tool["state"] == "completed" and tool["output"] == "wrote f" and not tool.get("error")


@pytest.mark.parametrize("how, killed", [(True, False), ("force", True)])
def test_a_message_and_the_shell_codex_runs_itself(live, tmp_path, monkeypatch, how, killed):
    """Codex has its own shell, which OpenTrain only hears of: a message does not kill Codex while it runs."""
    prompts, mode = _fake_codex(tmp_path, monkeypatch)
    chat = _Chat(live, "codex/gpt-x")
    mode("shell")
    chat.say("go")
    runner = live.hub.project(live.proj).services["runner"]
    _until(lambda: prompts() and (t := runner.turns.get(chat.sid)) and t.process)
    time.sleep(0.5)  # its shell has started
    mode("ok")
    chat.say("is it cooking?", interrupt=how)
    _until(lambda: len(prompts()) == 2)
    assert "is it cooking?" in prompts()[1]["prompt"]
    assert ("built 42" in json.dumps(chat.c.get(f"/api/session/{chat.sid}/message"))) is not killed


def test_a_message_and_the_shell_cursor_runs_itself(live, monkeypatch):
    """The same for Cursor's own shell (its ``tool_call`` events as cursor-agent 2026.12.15 writes them)."""
    import sys

    from opentrain.kernel.engines import cursor

    script = ("import json, time\n"
              "def say(sub): print(json.dumps({'type': 'tool_call', 'subtype': sub, 'call_id': 'c1',"
              " 'tool_call': {'shellToolCall': {'args': {'command': 'echo built 42'}}}}), flush=True)\n"
              "say('started'); time.sleep(1.5); say('completed')\n"
              "print(json.dumps({'type': 'result', 'subtype': 'success'}))\n")
    monkeypatch.setattr(cursor, "cursor_path", lambda: sys.executable)  # not installed on CI
    monkeypatch.setenv("CURSOR_API_KEY", "x")  # so it is not asked how it is signed in
    monkeypatch.setattr(cursor.CursorProvider, "argv", lambda *a, **k: [sys.executable, "-c", script])
    chat = _Chat(live, "cursor/x")
    chat.say("go")
    runner = live.hub.project(live.proj).services["runner"]
    _until(lambda: (t := runner.turns.get(chat.sid)) and t.own_calls)
    chat.say("is it cooking?", interrupt=True)
    _until(lambda: "built 42" in json.dumps(chat.c.get(f"/api/session/{chat.sid}/message")))


def test_a_costly_call_left_running_still_runs_once(tmp_path):
    """The same call sent again while it runs is not a second launch, and after it ends it gets the real result."""
    import asyncio

    from opentrain.kernel.loop import Repeats
    from opentrain.kernel.store import Store
    from opentrain.kernel.tool import ToolResult

    ran = []

    async def call():
        ran.append(1)
        return ToolResult("Still running", metadata={"left_running": True})

    async def go():
        r = Repeats(Store(tmp_path))
        await r.once("k", call)
        assert "Still running" in (await r.once("k", call)).output
        r.end("k", ToolResult("launched run 7"))
        assert "launched run 7" in (await r.once("k", call)).output

    asyncio.run(go())
    assert ran == [1]


@pytest.mark.parametrize("fails", [False, True])
@pytest.mark.parametrize("end", ["stop", "force"])
def test_a_left_write_that_could_not_be_stopped_tells_the_agent_what_it_did(live, cli, tmp_path, end, fails):
    """A tool in a thread goes on through a Stop: the agent is never told that nothing will come of it."""
    f = tmp_path / "f"

    def slow_write(ctx):
        time.sleep(2)
        if fails:
            raise ToolError("disk full")
        f.write_text("changed")
        return "wrote f"

    live.hub.project(live.proj).services["tools"].add(Tool("slow_write", "Writes.", schema(), slow_write))
    chat, agent = cli("slow_write", {})
    chat.say("go")
    chat.running()
    chat.say("hm", interrupt=True)
    _until(lambda: agent.got)
    time.sleep(0.4)
    chat.stop() if end == "stop" else chat.say("do X", interrupt="force")
    turns = agent.turns
    outcome = "disk full" if fails else "wrote f"
    _until(lambda: any(outcome in t for t in chat.texts("synthetic")))
    assert f.exists() is not fails and chat.tool()["state"] == ("error" if fails else "completed")
    assert not any("No result will come" in t for t in chat.texts("synthetic"))
    time.sleep(0.5)
    assert chat.status() == "idle" and (end == "force" or agent.turns == turns)  # a Stop stays a Stop


@pytest.fixture
def shell_cli(tmp_path, monkeypatch):
    """A stand-in for each agent CLI whose first turn runs two commands of its own: one in its process group, one in a
    group apart (as Codex 2026-12 starts its shell). Its later turns end at once. Returns the files they write."""
    import sys

    from opentrain.kernel.engines import antigravity, codex, cursor

    files = [tmp_path / "same", tmp_path / "apart"]
    for name in ("claude", "codex", "cursor-agent", "agy"):
        exe = tmp_path / "bin" / name
        exe.parent.mkdir(exist_ok=True)
        exe.write_text(f"""#!{sys.executable}
import os, subprocess, time
if not os.path.exists({str(tmp_path / 'began')!r}):
    for path, apart in (({str(files[0])!r}, False), ({str(files[1])!r}, True)):
        subprocess.Popen(["/bin/sh", "-c", f"sleep 2; touch {{path}}"], start_new_session=apart)
    open({str(tmp_path / 'began')!r}, "w").close()
    time.sleep(60)
""")
        exe.chmod(0o755)
    monkeypatch.setenv("PATH", str(tmp_path / "bin"), prepend=":")
    monkeypatch.setenv("CURSOR_API_KEY", "x")  # so it is not asked how it is signed in
    (tmp_path / "auth.json").write_text('{"auth_mode": "chatgpt"}')
    monkeypatch.setenv("CODEX_HOME", str(tmp_path))
    monkeypatch.setattr(codex, "codex_path", lambda: str(tmp_path / "bin" / "codex"))
    monkeypatch.setattr(cursor, "cursor_path", lambda: str(tmp_path / "bin" / "cursor-agent"))
    monkeypatch.setattr(antigravity, "agy_path", lambda: str(tmp_path / "bin" / "agy"))
    monkeypatch.setattr(antigravity, "signed_in", lambda: "antigravity login")
    monkeypatch.setattr("opentrain.kernel.sandbox.kind", lambda: "none")
    return tmp_path / "began", files


@pytest.mark.parametrize("model", ["claude-code/default", "codex/gpt-x", "cursor/x", "antigravity/x"])
@pytest.mark.parametrize("end", ["stop", "force"])
def test_stop_and_force_end_the_commands_an_agent_cli_runs_itself(live, shell_cli, model, end):
    began, files = shell_cli
    chat = _Chat(live, model)
    chat.say("go")
    _until(began.exists)
    chat.stop() if end == "stop" else chat.say("stop that", interrupt="force")
    time.sleep(2.5)
    assert [f.name for f in files if f.exists()] == []


def test_replacing_a_reply_leaves_what_the_cli_started_in_the_background(live, shell_cli):
    began, files = shell_cli
    chat = _Chat(live, "codex/gpt-x")
    chat.say("go")
    _until(began.exists)
    chat.say("and another thing", interrupt=True)  # no command is reported as running
    _until(lambda: all(f.exists() for f in files))


# What becomes of a call left running, whatever ends it


class _SlowChild:
    """A subagent's CLI: it works until it is cut."""
    kind = "agent"

    async def run_turn(self, runner, turn, agent, ref):
        import asyncio

        turn.message_id = runner.store.create("message", {
            "session_id": turn.session_id, "role": "assistant", "agent": agent.name, "model": ref,
            "time": {"created": time.time()}, "tokens": {"input": 0, "output": 0}, "cost": 0.0})["id"]
        await asyncio.sleep(20)


@pytest.mark.parametrize("n, end", [(1, "force"), (3, "stop")])
def test_subagents_left_running_go_on_after_a_forced_message_and_end_with_a_stop(live, monkeypatch, n, end):
    from opentrain.kernel import engines

    model = ScriptedProvider.register(f"kids{n}", [
        [{"tool": "subagent", "input": {"agent": "explore", "prompt": f"look {i}", "wait": True}} for i in range(n)],
        *[["ok"]] * 6])
    runner = live.hub.project(live.proj).services["runner"]
    real, resolve = engines.get, runner.resolve_model
    monkeypatch.setattr(runner, "resolve_model", lambda s, a: "fake/child" if s.get("parent_id") else resolve(s, a))
    monkeypatch.setattr(engines, "get", lambda ref: _SlowChild() if ref == "fake/child" else real(ref))
    chat = _Chat(live, f"scripted/kids{n}")

    def kids():
        return [s["id"] for s in runner.store.find("session", parent_id=chat.sid) if runner.busy(s["id"])]

    chat.say("go")
    _until(lambda: len(kids()) == n)
    chat.say("hm", interrupt=True)
    _until(lambda: len(model.requests) == 2)
    time.sleep(0.5)
    chat.stop() if end == "stop" else chat.say("X", interrupt="force")
    time.sleep(1)
    jobs = [j for j in chat.c.get("/api/job") if j["kind"] == "subagent" and j["state"] == "running"]
    if end == "force":  # as for any message, the subagent works on: the agent is told where
        assert len(kids()) == len(jobs) == 1
        assert any(jobs[0]["id"] in t for t in chat.texts("synthetic"))
        assert not any("No result will come" in t for t in chat.texts("synthetic"))
        live.hub.project(live.proj).services["jobs"].cancel(jobs[0]["id"], quiet=True)
        _until(lambda: not kids())
    else:
        assert (len(model.requests), chat.status(), kids(), jobs) == (2, "idle", [], [])  # nothing woke the chat


@pytest.mark.parametrize("how", ["stopped", "killed"])
def test_a_restart_tells_the_agent_what_became_of_a_command_left_running(live, how):
    """The agent was told to expect the result, so its next turn reads that none will come."""
    from harness import LiveServer

    from opentrain.kernel.loop import Runner

    model = ScriptedProvider.register(f"restart {how}", [
        [{"tool": "shell", "input": {"command": "sleep 20; echo built"}}], ["cooking"], ["on it"]])
    chat = _Chat(live, f"scripted/restart {how}")
    chat.say("go")
    chat.running()
    chat.say("hm", interrupt=True)
    _until(lambda: len(model.requests) == 2)
    time.sleep(0.3)
    if how == "killed":  # nothing was cleaned up: a new runner finds the store as it was
        Runner(live.hub.project(live.proj))
        told = chat.texts("synthetic")
        chat.stop()
    else:
        live.stop()
        again = LiveServer(live.proj)
        try:
            chat.c = again.client(live.proj)
            chat.say("continue")
            _until(lambda: len(model.requests) == 3)
            told = [json.dumps(model.requests[2].messages)]
        finally:
            again.stop()
            live.stop = lambda: None  # stopped above
    assert sum("server restarted" in t and "No result will come" in t for t in told) == 1


@pytest.mark.parametrize("model, answers", [("claude-code/default", "claude"), ("codex/gpt-x", "codex"), ("cursor/x", "cursor"),
                                            ("antigravity/x", "agy")])
def test_what_a_cli_was_cut_before_reading_is_sent_again(live, tmp_path, monkeypatch, model, answers):
    """A command's result starts a turn, and a message lands while its CLI is still starting: the CLI is replaced and
    had not read the result yet."""
    import sys

    from opentrain.kernel.engines import antigravity, codex, cursor

    log, exe = tmp_path / "prompts", tmp_path / "bin" / {"cursor": "cursor-agent"}.get(answers, answers)
    exe.parent.mkdir()
    exe.write_text(f"""#!{sys.executable}
import json, sys, time
print(json.dumps({{"type": "system", "subtype": "init", "session_id": "s1", "event": "init", "conversation_id": "s1"}}), flush=True)
said = sys.argv + [sys.stdin.readline() if "--input-format" in sys.argv else ""]
with open({str(log)!r}, "a") as f: f.write(json.dumps(said) + "\\n")
if "BETA" not in str(said): time.sleep(60)
""")
    exe.chmod(0o755)
    monkeypatch.setenv("PATH", str(exe.parent), prepend=":")
    monkeypatch.setenv("CURSOR_API_KEY", "x")
    (tmp_path / "auth.json").write_text('{"auth_mode": "chatgpt"}')
    monkeypatch.setenv("CODEX_HOME", str(tmp_path))
    monkeypatch.setattr(codex, "codex_path", lambda: str(exe))
    monkeypatch.setattr(cursor, "cursor_path", lambda: str(exe))
    monkeypatch.setattr(antigravity, "agy_path", lambda: str(exe))
    monkeypatch.setattr(antigravity, "signed_in", lambda: "antigravity login")
    monkeypatch.setattr("opentrain.kernel.sandbox.kind", lambda: "none")
    chat = _Chat(live, model)

    def runs():
        return log.read_text().splitlines() if log.exists() else []

    chat.say("ALPHA")
    _until(runs)
    time.sleep(0.3)
    chat.say("BETA", interrupt=True)
    _until(lambda: len(runs()) == 2)
    assert "ALPHA" in runs()[1] and "BETA" in runs()[1]


def test_a_failed_turn_leaves_the_chat_at_work_while_its_command_runs(live, tmp_path, monkeypatch):
    """The person switches to a model whose CLI is not there: the command left running still has its Stop."""
    from opentrain.kernel.engines import codex

    done = tmp_path / "done"
    model = ScriptedProvider.register("switch", [
        [{"tool": "shell", "input": {"command": f"sleep 4; touch {done}"}}], ["cooking"]])
    chat = _Chat(live, "scripted/switch")
    chat.say("go")
    chat.running()
    chat.say("one", interrupt=True)
    _until(lambda: len(model.requests) == 2)
    time.sleep(0.3)
    monkeypatch.setattr(codex, "codex_path", lambda: None)
    chat.c.request("PATCH", f"/api/session/{chat.sid}", {"model": "codex/gpt-x"})
    chat.say("two", interrupt=True)
    time.sleep(0.7)
    assert chat.tool()["state"] == "running" and chat.status() == "busy"
    chat.stop()
    time.sleep(4)
    assert chat.status() == "idle" and not done.exists()


@pytest.mark.parametrize("on_term", ["saves", "hangs"])
def test_a_replaced_claude_code_saves_what_it_read(live, tmp_path, monkeypatch, on_term):
    """Claude Code writes a turn's prompt to its session file about 0.1 s after the model has it (2.1.353): killed
    before that it loses it, told to end (SIGTERM) it saves it first. One that does not end is killed."""
    import sys

    log, exe = tmp_path / "log", tmp_path / "bin" / "claude"
    exe.parent.mkdir()
    exe.write_text(f"""#!{sys.executable}
import json, os, signal, sys, time
def note(what):
    with open({str(log)!r}, "a") as f: f.write(what + "\\n")
def ended(*_):
    note("saved")
    if {on_term == "saves"}: os._exit(143)
signal.signal(signal.SIGTERM, ended)
if "BETA" in str(sys.argv): note("next"); sys.exit()
print(json.dumps({{"type": "stream_event", "event": {{}}}}), flush=True)
note(f"pid {{os.getpid()}}")
while True: time.sleep(1)
""")
    exe.chmod(0o755)
    monkeypatch.setenv("PATH", str(exe.parent), prepend=":")
    monkeypatch.setattr("opentrain.kernel.sandbox.kind", lambda: "none")
    chat = _Chat(live, "claude-code/default")

    def lines():
        return log.read_text().splitlines() if log.exists() else []

    chat.say("ALPHA")
    _until(lines)
    time.sleep(0.3)
    chat.say("BETA", interrupt=True)
    _until(lambda: "next" in lines())
    assert "saved" in lines()
    pid = lines()[0].split()[1]
    _until(lambda: subprocess.run(["ps", "-p", pid], capture_output=True).returncode)


# What a CLI's own record of the chat holds is what the model will see again: it is not sent twice, and nothing else counts

_SAVES = """#!{python}
import json, os, pathlib, signal, sqlite3, sys, time
name, home, saved = {name!r}, pathlib.Path({home!r}), {saved}
if name == "antigravity": sys.argv.append(json.loads(sys.stdin.readline())["message"]["content"])
with open({log!r}, "a") as f: f.write(json.dumps(sys.argv) + "\\n")
def save(prompt):
    if name == "cursor":
        d = home / "chats" / "x" / "s1"; d.mkdir(parents=True, exist_ok=True)
        db = sqlite3.connect(d / "store.db")
        db.execute("create table if not exists meta (key text primary key, value text)")
        meta = json.dumps({{"agentId": "s1", "latestRootBlobId": "r1" if prompt else ""}})
        db.execute("insert or replace into meta values ('0', ?)", (meta.encode().hex(),)); db.commit()
        return
    if name == "claude":
        sid = sys.argv[sys.argv.index("--session-id") + 1]
        f = home / "projects" / "p" / (sid + ".jsonl")
        row = {{"type": "user", "message": {{"role": "user", "content": prompt}}}}
        other = {{"type": "queue-operation", "operation": "enqueue", "content": sys.argv[2]}}
    elif name == "antigravity":
        f = home / ".gemini/antigravity-cli/brain/s1/.system_generated/logs/transcript_full.jsonl"
        row = {{"step_index": 0, "source": "USER_EXPLICIT", "type": "USER_INPUT", "content": f"<USER_REQUEST>\\n{{prompt}}\\n</USER_REQUEST>"}}
        other = {{"step_index": 1, "source": "SYSTEM", "type": "SYSTEM_MESSAGE", "content": "a notice"}}
    else:
        f = home / "sessions" / "2026" / "12" / "26" / "rollout-2026-12-26T00-00-00-s1.jsonl"
        row = {{"type": "response_item", "payload": {{"type": "message", "role": "user",
                                                   "content": [{{"type": "input_text", "text": prompt}}]}}}}
        other = {{"type": "event_msg", "payload": {{"type": "task_started"}}}}
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_text("".join(json.dumps(r) + "\\n" for r in ([other, row] if prompt else [other])))
def say(**ev): print(json.dumps(ev), flush=True)
say(type="system", subtype="init", session_id=sys.argv[-1] if "--session-id" in sys.argv else "s1")
say(type="thread.started", thread_id="s1")
say(event="init", conversation_id="s1")
if "BETA" in str(sys.argv): sys.exit()
save((sys.argv[2] if name == "claude" else sys.argv[-1]) if saved else None)
if not saved:  # the model's first output, before the CLI saved the prompt
    say(type="stream_event", event={{}})
    say(type="thinking", subtype="delta", text="hm")
    say(type="item.completed", item={{"type": "reasoning", "text": "hm"}})
    say(event="step_update", step_update={{"step_index": 1, "state": "ACTIVE", "step_type": "agent_response", "text_delta": "hm"}})
open({log!r} + ".up", "w").close()
time.sleep(60)
"""


@pytest.mark.parametrize("how", [True, "force"])
@pytest.mark.parametrize("saved", [True, False])
@pytest.mark.parametrize("model", ["claude-code/default", "codex/gpt-x", "cursor/x", "antigravity/x"])
def test_a_cli_cut_at_its_first_token_gets_a_message_again_only_if_it_had_not_saved_it(
        live, tmp_path, monkeypatch, model, saved, how):
    """Seen with the real CLIs and a first token after 3 s: Claude Code and Codex save the prompt before it, so sent
    again it was there twice (Antigravity saves it before too). Cursor saves it only some time after its first output: a chat cut there lost it."""
    import sys

    from opentrain.kernel.engines import antigravity, codex, cursor

    name = {"claude-code": "claude"}.get(model.split("/")[0], model.split("/")[0])
    log, home, exe = tmp_path / "prompts", tmp_path / "home", tmp_path / "bin" / name
    exe.parent.mkdir()
    home.mkdir()
    exe.write_text(_SAVES.format(python=sys.executable, name=name, home=str(home), saved=saved, log=str(log)))
    exe.chmod(0o755)
    (home / "auth.json").write_text('{"auth_mode": "chatgpt"}')
    monkeypatch.setenv("PATH", str(exe.parent), prepend=":")
    for var in ("CLAUDE_CONFIG_DIR", "CODEX_HOME", "CURSOR_CONFIG_DIR", "HOME"):
        monkeypatch.setenv(var, str(home))
    monkeypatch.setenv("CURSOR_API_KEY", "x")
    monkeypatch.setattr(codex, "codex_path", lambda: str(exe))
    monkeypatch.setattr(cursor, "cursor_path", lambda: str(exe))
    monkeypatch.setattr(antigravity, "agy_path", lambda: str(exe))
    monkeypatch.setattr(antigravity, "signed_in", lambda: "antigravity login")
    monkeypatch.setattr("opentrain.kernel.sandbox.kind", lambda: "none")
    chat = _Chat(live, model)
    chat.say("ALPHA")
    _until((tmp_path / "prompts.up").exists)
    time.sleep(0.3)
    chat.say("BETA", interrupt=how)
    _until(lambda: len(log.read_text().splitlines()) == 2)
    again = log.read_text().splitlines()[1]
    assert "BETA" in again and ("ALPHA" in again) is not saved


def test_a_replaced_claude_code_that_does_not_end_is_stopped_with_the_server(live, tmp_path, monkeypatch):
    """Nor does the server start the next turn's CLI as it stops: the message waits for the next start."""
    import asyncio
    import sys

    from harness import LiveServer

    log, exe = tmp_path / "pids", tmp_path / "bin" / "claude"
    exe.parent.mkdir()
    exe.write_text(f"""#!{sys.executable}
import os, signal, time
signal.signal(signal.SIGTERM, signal.SIG_IGN)
open({str(log)!r}, "a").write(f"{{os.getpid()}}\\n")
while True: time.sleep(1)
""")
    exe.chmod(0o755)
    monkeypatch.setenv("PATH", str(exe.parent), prepend=":")
    chat = _Chat(live, "claude-code/default")
    chat.say("A")
    _until(log.exists)
    time.sleep(0.3)

    def say():
        with suppress(Exception):  # the server stops under it
            chat.say("B", interrupt=True)

    threading.Thread(target=say, daemon=True).start()
    time.sleep(0.5)  # told to end, and given time to
    live.hub.stop_event = asyncio.Event()
    live.hub.stop_event.set()
    live.stop()
    live.stop = lambda: None
    time.sleep(0.5)

    def pids():
        return log.read_text().split()

    def alive(p):
        return not subprocess.run(["ps", "-p", p], capture_output=True).returncode

    assert [alive(p) for p in pids()] == [False]
    again = LiveServer(live.proj)
    try:
        again.client(live.proj).get("/api/session")
        _until(lambda: len(pids()) == 2)
    finally:
        again.stop()
    assert not alive(pids()[1])


@pytest.mark.parametrize("ends", ["cut", "completes"])
def test_stopping_the_server_ends_a_command_left_running(live, cli, tmp_path, ends):
    """As it ends any other call. One in a thread cannot be cut: the server waits for it, and the next start tells the
    agent what it did, not that it was cut."""
    from harness import LiveServer

    done = tmp_path / "done"

    def slow_write(ctx):
        time.sleep(2)
        done.write_text("changed")
        return "wrote it"

    live.hub.project(live.proj).services["tools"].add(Tool("slow_write", "Writes.", schema(), slow_write))
    chat, agent = cli(*(("shell", {"command": f"sleep 3; touch {done}"}) if ends == "cut" else ("slow_write", {})))
    chat.say("go")
    chat.running()
    chat.say("hm", interrupt=True)
    _until(lambda: agent.got)
    time.sleep(0.4)
    live.stop()
    live.stop = lambda: None
    assert done.exists() is (ends == "completes")
    time.sleep(3)
    assert done.exists() is (ends == "completes")  # nothing ran on without a server
    again = LiveServer(live.proj)
    try:
        chat.c = again.client(live.proj)
        told = chat.texts("synthetic")
    finally:
        again.stop()
    assert len(told) == 1 and ("No result will come" in told[0]) is (ends == "cut")
    assert ("wrote it" in told[0]) is (ends == "completes")


@pytest.fixture
def claude(live, tmp_path, monkeypatch):
    """A stand-in for Claude Code that keeps a session file. Its runs, in order: ``steps`` of "hear" (waits for the
    file ``told``, a call's result, saves it and ends), "hang" and "end". It ends ``exit_s`` after a SIGTERM."""
    import asyncio
    import sys

    home, exe, log = tmp_path / "cc", tmp_path / "bin" / "claude", tmp_path / "runs"

    def chat(steps, exit_s=0.0):
        exe.parent.mkdir()
        exe.write_text(f"""#!{sys.executable}
import json, os, pathlib, signal, sys, time
signal.signal(signal.SIGTERM, lambda *_: (time.sleep({exit_s}), os._exit(143)))
sid = sys.argv[sys.argv.index("--resume" if "--resume" in sys.argv else "--session-id") + 1]
f = pathlib.Path({str(home)!r}, "projects", "p", sid + ".jsonl"); f.parent.mkdir(parents=True, exist_ok=True)
def save(content):
    with f.open("a") as h: h.write(json.dumps({{"type": "user", "message": {{"role": "user", "content": content}}}}) + "\\n")
save(sys.argv[2])
with open({str(log)!r}, "a") as h: h.write(json.dumps(sys.argv) + "\\n")
step = {steps!r}[len(open({str(log)!r}).readlines()) - 1]
told = pathlib.Path({str(tmp_path / 'told')!r})
while step == "hang" or (step == "hear" and not told.exists()): time.sleep(0.02)
if step == "hear": save([{{"type": "tool_result", "content": told.read_text()}}])
print(json.dumps({{"type": "result", "subtype": "success", "total_cost_usd": 0}}), flush=True)
""")
        exe.chmod(0o755)
        monkeypatch.setenv("PATH", str(exe.parent), prepend=":")
        monkeypatch.setenv("CLAUDE_CONFIG_DIR", str(home))
        return _Chat(live, "claude-code/default")

    def call(chat, command):
        runner = live.hub.project(live.proj).services["runner"]
        return asyncio.run_coroutine_threadsafe(
            runner.external_tool_call(chat.sid, "shell", {"command": command}, "c1"), live.loop)

    return chat, call, lambda: log.read_text().splitlines() if log.exists() else []


@pytest.mark.parametrize("how", [True, "force"])
def test_a_message_heard_before_a_reminder_is_not_sent_again(live, claude, tmp_path, monkeypatch, how):
    """A reminder to carry on runs the CLI again in the same turn. Cut there, what an earlier run was told stays told."""
    start, call, runs = claude
    runner = live.hub.project(live.proj).services["runner"]
    reminders = [True]
    monkeypatch.setattr(runner, "_nudge", lambda turn: bool(reminders) and reminders.pop())
    chat = start(["hear", "hang", "end"])
    chat.say("go")
    _until(runs)
    answer = call(chat, "sleep 20")
    chat.running()
    chat.say("ALPHA", interrupt=True)
    (tmp_path / "told").write_text(answer.result(5).output)
    _until(lambda: len(runs()) == 2)
    time.sleep(0.3)
    chat.say("BETA", interrupt=how)
    _until(lambda: len(runs()) == 3)
    chat.stop()
    assert "BETA" in runs()[2] and "ALPHA" not in runs()[2]


@pytest.mark.parametrize("exit_s", [0.4, 60])
@pytest.mark.parametrize("first", ["stop", "force"])
def test_a_message_sent_while_a_stop_is_under_way_does_not_save_the_command(claude, tmp_path, first, exit_s):
    """The CLI takes a moment to end; the command it called still counts as running then."""
    start, call, runs = claude
    done = tmp_path / "done"
    chat = start(["hang", "end", "end", "end"], exit_s)
    chat.say("go")
    _until(runs)
    call(chat, f"sleep 4; touch {done}")
    chat.running()
    stop = threading.Thread(target=chat.stop if first == "stop" else lambda: chat.say("X", interrupt="force"))
    stop.start()
    time.sleep(0.2)
    chat.say("BETA", interrupt=True)
    stop.join()
    _until(lambda: any("BETA" in r for r in runs()))
    assert first == "stop" or any('X' in json.loads(r)[2].splitlines() for r in runs())
    time.sleep(4)
    assert not done.exists() and chat.tool()["state"] == "error" and chat.status() == "idle"


def _apart(*sends, by):
    """Run each in a thread of its own, started ``by`` seconds apart, and wait for all."""
    threads = [threading.Thread(target=f) for f in sends]
    for t in threads:
        t.start()
        time.sleep(by)
    for t in threads:
        t.join()


@pytest.mark.parametrize("second", ["no field", True, "force", "command"])
@pytest.mark.parametrize("first", ["no field", True, "force", "command"])
def test_messages_sent_during_a_stop_keep_their_order(live, claude, first, second):
    """A slash command, a decision's button and a plan's approval post no ``interrupt``."""
    start, call, runs = claude
    folder = live.proj / ".opentrain" / "commands"
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "say.md").write_text("---\ndescription: x\n---\n$ARGUMENTS")
    chat = start(["hang"] + ["end"] * 4, 0.6)

    def send(text, how):
        if how == "command":
            chat.c.post(f"/api/session/{chat.sid}/command", {"name": "say", "arguments": text})
        else:
            chat.say(text, **({} if how == "no field" else {"interrupt": how}))

    chat.say("go")
    _until(runs)
    call(chat, "sleep 20")
    chat.running()
    _apart(chat.stop, lambda: send("ONE", first), lambda: send("TWO", second), by=0.1)
    _until(lambda: any("TWO" in r for r in runs()))
    assert [t.strip() for t in chat.texts("user")] == ["go", "ONE", "TWO"]
    assert any("ONE" in r for r in runs())


def test_a_stop_ends_its_subagents_together(live, claude, monkeypatch):
    """Three whose CLI hangs take the time of one."""
    start, _, runs = claude
    start(["hang"] * 3, 60)
    ScriptedProvider.register("hung kids", [
        [{"tool": "subagent", "input": {"agent": "explore", "prompt": f"look {i}", "wait": True}} for i in range(3)],
        *[["ok"]] * 3])
    runner = live.hub.project(live.proj).services["runner"]
    real = runner.resolve_model
    monkeypatch.setattr(runner, "resolve_model",
                        lambda s, a: "claude-code/default" if s.get("parent_id") else real(s, a))
    chat = _Chat(live, "scripted/hung kids")
    chat.say("go")
    _until(lambda: len(runs()) == 3)
    time.sleep(0.3)
    began = time.time()
    chat.stop()
    assert time.time() - began < 3.5 and chat.status() == "idle"
