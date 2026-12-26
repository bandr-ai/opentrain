"""A message written while the agent works, by how it is sent (``interrupt`` on ``POST /api/session/{sid}/prompt``):

- ``true`` (the chat's Send): a reply being written is replaced; a running command goes on, the agent hears the
  person at once, and the command's result reaches it when it ends.
- absent: the same for a running command.
- ``"force"`` (the chat's Stop & send): the running command is killed, then the message is delivered. So does Stop.

On 24-26 Dec 2026 every chat message killed the running command: 20 tool calls in three live runs."""

import json
import time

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
        r.end("k", ToolResult("launched job 7"))
        assert "launched job 7" in (await r.once("k", call)).output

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

    from opentrain.kernel.engines import codex, cursor

    files = [tmp_path / "same", tmp_path / "apart"]
    for name in ("claude", "codex", "cursor-agent"):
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
    monkeypatch.setattr("opentrain.kernel.sandbox.kind", lambda: "none")
    return tmp_path / "began", files


@pytest.mark.parametrize("model", ["claude-code/default", "codex/gpt-x", "cursor/x"])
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
