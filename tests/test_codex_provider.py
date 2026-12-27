"""Codex as the engine under the user's own login: how it is started, and that it never sees sealed data."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from opentrain.kernel.engines import codex


def _runner(tmp_path, session=None):
    hub = SimpleNamespace(url="http://127.0.0.1:1", password="p")
    project = SimpleNamespace(services={"hub": hub}, state=tmp_path / ".opentrain", directory=tmp_path,
                              session=lambda sid: session or {})
    return SimpleNamespace(project=project)


def test_codex_runs_inside_the_sandbox_with_openTrain_tools_and_never_asks(tmp_path, monkeypatch):
    monkeypatch.setattr(codex, "codex_path", lambda: "/bin/codex")
    monkeypatch.setattr("opentrain.kernel.sandbox.kind", lambda: "seatbelt")
    argv = codex.CodexProvider("default").argv(_runner(tmp_path), "ses_1", SimpleNamespace(name="train"), "hi", None)
    assert argv[:2] == ["sandbox-exec", "-p"]  # the whole Codex process, shell included
    i = argv.index("/bin/codex")
    rest = argv[i:]
    assert rest[1] == "exec" and "--json" in rest and "--ignore-user-config" in rest
    assert "--dangerously-bypass-approvals-and-sandbox" in rest and 'approval_policy="never"' in rest
    assert "tool_output_token_limit=40000" in rest  # its own 10,000 would cut the middle out of a search
    assert any(a.startswith("mcp_servers.opentrain.command=") for a in rest)
    assert "-m" not in rest and rest[-1] == "hi"
    profile = argv[2]
    assert "heldout" in profile and "opentrain" in profile


def test_codex_resumes_the_same_thread_and_passes_the_model(tmp_path, monkeypatch):
    monkeypatch.setattr(codex, "codex_path", lambda: "/bin/codex")
    monkeypatch.setattr("opentrain.kernel.sandbox.kind", lambda: "none")
    argv = codex.CodexProvider("gpt-x").argv(_runner(tmp_path), "ses_1", SimpleNamespace(name="train"), "-go", "th_9")
    assert argv[:4] == ["/bin/codex", "exec", "resume", "th_9"] and argv[argv.index("-m") + 1] == "gpt-x"
    assert argv[-1] == " -go"  # a prompt starting with "-" is not read as a flag


def test_codex_is_asked_for_the_effort_the_chat_picked_and_for_nothing_it_cannot_do(tmp_path, monkeypatch):
    monkeypatch.setattr(codex, "codex_path", lambda: "/bin/codex")
    monkeypatch.setattr("opentrain.kernel.sandbox.kind", lambda: "none")
    monkeypatch.setattr("opentrain.kernel.engines.model_info", lambda ref: SimpleNamespace(efforts=("low", "high")))

    def argv(effort):
        return codex.CodexProvider("gpt-x").argv(_runner(tmp_path, {"effort": effort}), "ses_1",
                                                 SimpleNamespace(name="train"), "hi", None)

    assert 'model_reasoning_effort="high"' in argv("high")
    for effort in ("", "max"):  # nothing picked, or a level picked for another model: Codex keeps its own default
        assert not any("model_reasoning_effort" in a for a in argv(effort))


def test_signed_in_reads_only_the_login_mode(tmp_path, monkeypatch):
    (tmp_path / "auth.json").write_text('{"auth_mode": "chatgpt", "tokens": {"access_token": "secret"}}')
    monkeypatch.setenv("CODEX_HOME", str(tmp_path))
    assert codex.signed_in() == "chatgpt"


def _fake_codex(tmp_path, monkeypatch):
    """A stand-in for the Codex CLI: it records the prompt of each turn and answers in words. Returns the prompts so
    far, and a switch for the next turns: "ok", "fail" (a usage limit), "hang" (no output yet: the real CLI has saved
    nothing in the thread at that point), "shell" (1.5 s in its own shell first) or "work" (output, then still
    working)."""
    import json
    import sys

    log, mode, exe = tmp_path / "prompts.jsonl", tmp_path / "mode", tmp_path / "codex"
    mode.write_text("ok")
    exe.write_text(f"""#!{sys.executable}
import json, sys, time
def say(**ev): print(json.dumps(ev), flush=True)
resumed, mode = sys.argv[2] == "resume", open({str(mode)!r}).read()
prompt = sys.stdin.read() if sys.argv[-1] == "-" else sys.argv[-1]
with open({str(log)!r}, "a") as f:
    f.write(json.dumps({{"resumed": resumed, "mode": mode, "prompt": prompt, "arg": len(sys.argv[-1].encode())}}) + "\\n")
if mode == "gone":
    print("Error: thread/resume failed: no rollout found for thread id th_1", file=sys.stderr)
    sys.exit(1)
say(type="thread.started", thread_id="th_1")
say(type="item.completed", item={{"type": "error", "message": "a warning of the CLI"}})
say(type="turn.started")
if mode == "hang": time.sleep(60)
if mode == "shell":
    ran = {{"id": "item_1", "type": "command_execution", "command": "make"}}
    say(type="item.started", item={{**ran, "exit_code": None, "status": "in_progress"}})
    time.sleep(1.5)
    say(type="item.completed", item={{**ran, "command": "echo built 42", "exit_code": 0, "status": "completed"}})
if mode == "fail":
    say(type="turn.failed", error={{"message": "usage limit"}})
    sys.exit(1)
say(type="item.completed", item={{"type": "agent_message", "text": "Noted."}})
if mode == "work": time.sleep(60)
say(type="turn.completed", usage={{"input_tokens": 1, "output_tokens": 1}})
""")
    exe.chmod(0o755)
    (tmp_path / "codex-home").mkdir()
    (tmp_path / "codex-home" / "auth.json").write_text('{"auth_mode": "chatgpt"}')
    monkeypatch.setenv("CODEX_HOME", str(tmp_path / "codex-home"))
    monkeypatch.setattr(codex, "codex_path", lambda: str(exe))
    monkeypatch.setattr("opentrain.kernel.sandbox.kind", lambda: "none")
    return (lambda: [json.loads(line) for line in log.read_text().splitlines()] if log.exists() else []), mode.write_text


def test_a_codex_chat_with_an_effort_reads_codexs_model_list_when_nothing_has_yet(live, tmp_path, monkeypatch):
    """After a restart nothing has listed Codex's models, so which levels a model takes is not known and the pick
    would be dropped without a word. The turn reads the list first."""
    import dataclasses

    from opentrain.kernel.engines import agents
    from opentrain.kernel.llm import Model

    _fake_codex(tmp_path, monkeypatch)
    agents._live.clear()
    listed = dataclasses.replace(agents.AGENTS["codex"], binary=lambda: "/bin/codex",
                                 list_models=lambda exe: [Model("codex", "gpt-x", "X", efforts=("low", "high"))])
    monkeypatch.setitem(agents.AGENTS, "codex", listed)
    c = live.client(live.proj)
    sid = c.post("/api/session", {"model": "codex/gpt-x", "agent": "train", "effort": "high"})["id"]
    c.post(f"/api/session/{sid}/prompt", {"text": "hi"})
    c.post(f"/api/session/{sid}/wait", {"timeout": 20})
    assert agents.cached_model("codex", "gpt-x").efforts == ("low", "high")
    agents._live.clear()


class _Chat:
    def __init__(self, live):
        self.c = live.client(live.proj)
        self.sid = self.c.post("/api/session", {"model": "codex/gpt-x", "agent": "train"})["id"]

    def post(self, what, body, wait=True):
        self.c.post(f"/api/session/{self.sid}/{what}", body)
        if wait:
            self.c.post(f"/api/session/{self.sid}/wait", {"timeout": 20})

    def replies(self):
        return [p.get("text") for m in self.c.get(f"/api/session/{self.sid}/message") if m["role"] == "assistant"
                for p in m["parts"] if p.get("type") == "text"]


def _until(true):
    import time

    for _ in range(200):
        if true():
            return
        time.sleep(0.05)
    raise AssertionError("it never happened")


def test_a_resumed_codex_thread_is_told_when_autonomy_is_switched(live, tmp_path, monkeypatch):
    """Codex is given OpenTrain's instructions only in its thread's first turn. On 2026-12-24 autonomous mode with
    a 5-hour limit was turned on in a chat whose Codex thread had started without it: Codex never saw the
    autonomous-mode section or the limit, and ended the run six minutes in. What the person switches reaches the
    thread's next turn, once."""
    from opentrain.kernel import autonomy

    prompts, _ = _fake_codex(tmp_path, monkeypatch)
    c = live.client(live.proj)
    sid = c.post("/api/session", {"model": "codex/gpt-x", "agent": "train"})["id"]
    c.post(f"/api/session/{sid}/prompt", {"text": "hi"})
    c.post(f"/api/session/{sid}/wait", {"timeout": 20})
    assert len(prompts()) == 1 and "# Autonomous mode" not in prompts()[0]["prompt"]

    c.post(f"/api/session/{sid}/autonomous", {"on": True, "minutes": 300})
    c.post(f"/api/session/{sid}/wait", {"timeout": 20})
    after_on = prompts()[1:]
    assert after_on and all(p["resumed"] for p in after_on)
    told = [p for p in after_on if "# Autonomous mode" in p["prompt"]]
    assert told and told[0] is after_on[0]  # the first turn after the switch opens with it
    assert "5 hours" in told[0]["prompt"] and "carry the work through" in told[0]["prompt"]
    assert len(told) == 1  # unchanged, it is not sent again

    c.post(f"/api/session/{sid}/autonomous", {"on": False})
    c.post(f"/api/session/{sid}/prompt", {"text": "status?"})
    c.post(f"/api/session/{sid}/wait", {"timeout": 20})
    assert prompts()[-1]["prompt"].startswith(autonomy.OFF)


def test_a_turn_stopped_before_codex_answered_is_sent_again(live, tmp_path, monkeypatch):
    """The real CLI (0.179) stopped at ``turn.started`` had saved nothing in the thread: neither the
    autonomous-mode section nor the person's message may count as told."""
    prompts, mode = _fake_codex(tmp_path, monkeypatch)
    chat = _Chat(live)
    chat.post("prompt", {"text": "hi"})
    mode("hang")
    chat.post("prompt", {"text": "use the small model"}, wait=False)
    _until(lambda: prompts()[-1]["mode"] == "hang")
    chat.post("autonomous", {"on": True, "minutes": 300}, wait=False)  # while busy, as in the chat of 2026-12-24
    chat.post("interrupt", {})
    mode("hang")
    n = len(prompts())
    chat.post("prompt", {"text": "second note"}, wait=False)
    _until(lambda: len(prompts()) > n)
    chat.post("interrupt", {})
    n = len(prompts())
    mode("ok")
    chat.post("prompt", {"text": "well?"})
    first = prompts()[n]["prompt"]
    assert first.startswith("# Autonomous mode") and "5 hours" in first
    assert first.index("use the small model") < first.index("second note") < first.index("well?")
    assert not any("use the small model" in p["prompt"] for p in prompts()[n + 1:])


def test_a_new_chat_stopped_before_codex_answered_starts_again(live, tmp_path, monkeypatch):
    """Resuming a thread whose first turn was stopped early fails for good in the real CLI ("no rollout found") or
    goes on without OpenTrain's instructions: the next turn starts a new thread with them."""
    prompts, mode = _fake_codex(tmp_path, monkeypatch)
    chat = _Chat(live)
    mode("hang")
    chat.post("prompt", {"text": "train a router"}, wait=False)
    _until(lambda: prompts())
    chat.post("interrupt", {})
    mode("ok")
    chat.post("prompt", {"text": "go on"})
    again = prompts()[1]
    assert not again["resumed"] and "You are OpenTrain" in again["prompt"] and "train a router" in again["prompt"]
    chat.post("prompt", {"text": "next"})
    assert prompts()[-1]["resumed"] and "You are OpenTrain" not in prompts()[-1]["prompt"]


def test_a_turn_stopped_while_codex_worked_is_not_sent_again(live, tmp_path, monkeypatch):
    prompts, mode = _fake_codex(tmp_path, monkeypatch)
    chat = _Chat(live)
    chat.post("prompt", {"text": "hi"})
    mode("work")
    chat.post("prompt", {"text": "use the small model"}, wait=False)
    _until(lambda: sum("Noted." in (t or "") for t in chat.replies()) == 2)
    chat.post("interrupt", {})
    mode("ok")
    chat.post("prompt", {"text": "status?"})
    assert prompts()[-1]["prompt"].startswith("status?")


def test_autonomy_off_is_said_when_the_turn_that_said_on_failed(live, tmp_path, monkeypatch):
    from opentrain.kernel import autonomy

    prompts, mode = _fake_codex(tmp_path, monkeypatch)
    chat = _Chat(live)
    chat.post("prompt", {"text": "hi"})
    mode("fail")
    chat.post("autonomous", {"on": True, "minutes": 300})
    assert any(p["mode"] == "fail" and "# Autonomous mode" in p["prompt"] for p in prompts())
    chat.post("autonomous", {"on": False})
    mode("ok")
    chat.post("prompt", {"text": "status?"})
    assert prompts()[-1]["prompt"].startswith(autonomy.OFF)


def test_a_thread_with_no_record_of_what_it_was_told_is_told_the_state(live, tmp_path, monkeypatch):
    """A Codex chat from before the record existed: it may have started with autonomy on."""
    from opentrain.kernel import autonomy

    prompts, _ = _fake_codex(tmp_path, monkeypatch)
    chat = _Chat(live)
    chat.post("prompt", {"text": "hi"})
    from opentrain.kernel.loop import Runner

    real, forgot = Runner._run_turn, []

    async def without_record(self, sid):
        if not forgot:
            forgot.append(self.store.update("session", sid, {"metadata": {"codex_tail": None}}))
        await real(self, sid)

    monkeypatch.setattr(Runner, "_run_turn", without_record)
    chat.post("prompt", {"text": "status?"})
    chat.post("prompt", {"text": "and now?"})
    assert prompts()[1]["prompt"].startswith(autonomy.OFF)
    assert prompts()[2]["prompt"].startswith("and now?")


def _compacted(prompts, budget=80_000):
    """What Codex keeps of a thread's user messages: the newest that fit 20,000 tokens at 4 bytes each, the one that
    does not fit cut in its middle."""
    kept, room = [], budget
    for p in reversed(prompts):
        b = p.encode()
        kept.append(p if len(b) <= room else b[:room // 2].decode(errors="ignore"))
        room -= len(b)
        if room <= 0:
            break
    return kept


@pytest.mark.parametrize("sizes", [[12_000] * 12, [60_000], [30_000, 8_000, 50_000], [200_000, 100], [3_000] * 40],
                         ids=str)
def test_the_instructions_outlive_a_compaction_at_any_point(live, tmp_path, monkeypatch, sizes):
    prompts, _ = _fake_codex(tmp_path, monkeypatch)
    chat = _Chat(live)
    chat.post("prompt", {"text": "hi"})
    for i, n in enumerate(sizes):
        chat.post("prompt", {"text": f"{i} " + "é" * (n // 2)})
    sent = [p["prompt"] for p in prompts()]
    assert all(p["arg"] < 128 * 1024 for p in prompts())  # Linux starts no program with a longer argument
    whole = sent[0].split("\n\n---\n\n")[0]
    assert "You are OpenTrain" in whole and len(sent) == len(sizes) + 1
    for n in range(1, len(sent) + 1):
        assert any(whole in k for k in _compacted(sent[:n])), n
    if max(sizes) < 20_000:
        assert sum(whole in p for p in sent) <= len(sent) / 2  # not with every turn


def test_failed_turns_count_towards_sending_the_instructions_again(live, tmp_path, monkeypatch):
    """A turn a usage limit ended may still be in the thread, where it pushes the instructions out all the same."""
    prompts, mode = _fake_codex(tmp_path, monkeypatch)
    chat = _Chat(live)
    chat.post("prompt", {"text": "hi"})
    mode("fail")
    for i in range(6):
        chat.post("prompt", {"text": f"{i} " + "x" * 9_000})
    sent = [p["prompt"] for p in prompts()]
    whole = sent[0].split("\n\n---\n\n")[0]
    for n in range(1, len(sent) + 1):
        assert any(whole in k for k in _compacted(sent[:n])), n


def test_a_thread_codex_does_not_have_is_replaced(live, tmp_path, monkeypatch):
    """Chats an early Stop broke before this was fixed: every turn failed with "no rollout found"."""
    prompts, mode = _fake_codex(tmp_path, monkeypatch)
    chat = _Chat(live)
    chat.post("prompt", {"text": "hi"})
    mode("gone")
    chat.post("prompt", {"text": "train a router"})
    mode("ok")
    chat.post("prompt", {"text": "go on"})
    new = prompts()[-1]
    assert not new["resumed"] and "You are OpenTrain" in new["prompt"] and "train a router" in new["prompt"]
    assert "hi" in new["prompt"].split("---")[-1].split()  # the new thread has read none of the chat


def test_a_thread_with_no_count_gets_the_instructions_and_that_autonomy_is_off(live, tmp_path, monkeypatch):
    """A long Codex chat from before the count was kept may have lost them already."""
    from opentrain.kernel import autonomy
    from opentrain.kernel.engines import standing

    prompts, _ = _fake_codex(tmp_path, monkeypatch)
    chat = _Chat(live)
    monkeypatch.setattr(standing, "KEPT", 0)  # as good as no count: the instructions are due
    chat.post("prompt", {"text": "hi"})
    chat.post("prompt", {"text": "status?"})
    again = prompts()[1]
    assert again["resumed"] and "You are OpenTrain" in again["prompt"] and autonomy.OFF in again["prompt"]
    assert autonomy.OFF not in prompts()[0]["prompt"]
