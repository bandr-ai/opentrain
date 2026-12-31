"""How full a chat's context is, what its tokens add up to, and what a summary made by the engine leaves out.

The stand-ins below print what the real CLIs did on 2026-12-31 (Claude Code 2.1.358, Codex 0.179 and 0.180)."""

from __future__ import annotations

import asyncio
import json
import sys
import time

import pytest

from opentrain.kernel.engines import codex, cursor
from opentrain.kernel.engines.agents import AGENTS

CLAUDE = """
import json, os, sys, time
def say(**ev): print(json.dumps(ev), flush=True)
def reads(n): say(type="stream_event", event={"type": "message_start", "message": {"usage": {
    "input_tokens": 2, "cache_read_input_tokens": n - 2, "cache_creation_input_tokens": 0}}})
def words(t): say(type="stream_event", event={"type": "content_block_delta", "delta": {"type": "text_delta", "text": t}})
a = sys.argv
sid = a[a.index("--resume" if "--resume" in a else "--session-id") + 1]
turn = json.loads(open(HERE + "/turn").read())
open(HERE + "/prompts", "a").write(json.dumps({"prompt": a[2] if not a[2].startswith("--") else sys.stdin.read(),
                                               "window": os.environ.get("CLAUDE_CODE_AUTO_COMPACT_WINDOW")}) + "\\n")
say(type="system", subtype="init", session_id=sid, apiKeySource="none")
for step in turn:
    if "reads" in step: reads(step["reads"]); words("Working. ")
    if "wait" in step:
        while not os.path.exists(HERE + "/" + step["wait"]): time.sleep(0.02)
    if "compacts" in step:
        say(type="system", subtype="status", status="compacting", compact_output_chars=0)
        ok = step["compacts"] is not None
        say(type="system", subtype="status", status=None, compact_result="success" if ok else "failed")
        if ok:
            say(type="system", subtype="compact_boundary", compact_metadata={"trigger": "auto",
                "pre_tokens": step["compacts"][0], "post_tokens": step["compacts"][1]})
say(type="result", subtype="success", usage={"input_tokens": 2, "output_tokens": 4}, total_cost_usd=0.1,
    modelUsage={"claude-opus-5-6": {"contextWindow": 1000000}})
"""

CODEX = """
import json, os, sys, time
def say(**ev): print(json.dumps(ev), flush=True)
turn = json.loads(open(HERE + "/turn").read())
folder = os.environ["CODEX_HOME"] + "/sessions/2026/12/31"
os.makedirs(folder, exist_ok=True)
path = folder + "/rollout-2026-12-31T10-00-00-th_1.jsonl"
had = [json.loads(x) for x in open(path)] if os.path.exists(path) else []
total = [e["payload"]["info"]["total_token_usage"] for e in had if e["type"] == "event_msg"]
total = total[-1] if total else {"input_tokens": 0, "cached_input_tokens": 0, "output_tokens": 0}
def record(kind, payload): open(path, "a").write(json.dumps({"type": kind, "payload": payload}) + "\\n")
def counted(last): record("event_msg", {"type": "token_count", "info": {
    "total_token_usage": total, "last_token_usage": last, "model_context_window": 258400}})
say(type="thread.started", thread_id="th_1")
for step in turn:
    if "reads" in step:
        last = {"input_tokens": step["reads"], "cached_input_tokens": step["reads"] - 100, "output_tokens": 10}
        total = {k: total[k] + last[k] for k in total}
        counted(last)
    if "after" in step:
        while not os.path.exists(HERE + "/" + step["after"]): time.sleep(0.02)
    if "compacts" in step:
        record("compacted", {"message": ""})
        counted({"input_tokens": 0, "cached_input_tokens": 0, "output_tokens": 0, "total_tokens": step["compacts"][1]})
    if "quiet" not in step: say(type="item.completed", item={"type": "agent_message", "text": "Noted."})
    if "wait" in step: time.sleep(60)
say(type="turn.completed", usage=total)  # the thread's total, not the turn's: `codex exec resume` counts from zero
"""

CURSOR = """
import json, sys
def say(**ev): print(json.dumps(ev), flush=True)
say(type="system", subtype="init", session_id="chat_1")
say(type="assistant", message={"content": [{"type": "text", "text": "Noted."}]})
say(type="result", subtype="success", usage={"inputTokens": 1309, "cacheReadTokens": 89600, "outputTokens": 290})
"""


class Chat:
    def __init__(self, live, tmp_path, monkeypatch):
        self.dir, self.live = tmp_path, live
        for name, body in (("claude", CLAUDE), ("codex", CODEX), ("cursor-agent", CURSOR)):
            exe = tmp_path / "bin" / name
            exe.parent.mkdir(exist_ok=True)
            exe.write_text(f"#!{sys.executable}\nHERE = {str(tmp_path)!r}\n{body}")
            exe.chmod(0o755)
        monkeypatch.setenv("PATH", f"{tmp_path / 'bin'}:/usr/bin:/bin")
        monkeypatch.setenv("CODEX_HOME", str(tmp_path / "codex-home"))
        monkeypatch.delenv("CLAUDE_CODE_AUTO_COMPACT_WINDOW", raising=False)
        monkeypatch.setattr(codex, "codex_path", lambda: str(tmp_path / "bin" / "codex"))
        monkeypatch.setattr(codex, "signed_in", lambda: "chatgpt")
        monkeypatch.setattr(cursor, "cursor_path", lambda: str(tmp_path / "bin" / "cursor-agent"))
        monkeypatch.setattr(cursor, "signed_in", lambda: "login")
        monkeypatch.setattr("opentrain.kernel.sandbox.kind", lambda: "none")
        self.c = live.client(live.proj)
        self.runner = live.hub.project(live.proj).services["runner"]
        self.sid = self.c.post("/api/session", {"model": "claude-code/claude-opus-5-6", "agent": "train"})["id"]

    def send(self, text, *steps, model="claude-code/claude-opus-5-6", wait=True):
        (self.dir / "turn").write_text(json.dumps(steps))
        self.c.post(f"/api/session/{self.sid}/prompt", {"text": text, "model": model})
        if wait:
            self.c.post(f"/api/session/{self.sid}/wait", {"timeout": 20})

    def session(self):
        return self.c.get(f"/api/session/{self.sid}")

    def reading(self):
        got = self.session().get("context") or {}
        return got.get("used"), got.get("window")

    def messages(self):
        return self.c.get(f"/api/session/{self.sid}/message")

    def summaries(self):
        return [p for m in self.messages() for p in m["parts"] if p["type"] == "compaction"]

    def prompts(self):
        return [json.loads(x) for x in (self.dir / "prompts").read_text().splitlines()]


@pytest.fixture
def chat(live, tmp_path, monkeypatch):
    return Chat(live, tmp_path, monkeypatch)


def _call(chat, call_id):
    return asyncio.run_coroutine_threadsafe(chat.runner.external_tool_call(
        chat.sid, "shell", {"command": "echo hi"}, call_id), chat.runner.loop).result(20)


def _until(true):
    for _ in range(300):
        if true():
            return
        time.sleep(0.03)
    raise AssertionError("it never happened")


READINGS = {"claude-code": (322_284, 400_000), "codex": (223_593, 258_400), "cursor": (None, None)}
"""What each engine's chat shows after a turn. Cursor's CLI reports a turn's sum over its calls, never one call's."""


def test_every_engine_has_a_known_reading():
    assert set(READINGS) == set(AGENTS), "a new engine: say here what its chat shows, from what its CLI reports"


@pytest.mark.parametrize("engine", READINGS)
def test_a_chat_moved_to_another_engine_shows_that_engines_reading(chat, engine):
    """2026-12-24: a chat moved from Claude Code to Codex showed Claude's 32% while Codex was at 87%."""
    first = "codex" if engine == "claude-code" else "claude-code"
    chat.send("hi", {"reads": 5_000}, model=f"{first}/claude-opus-5-6")
    assert chat.reading()[0] == 5_000
    used = READINGS[engine][0]
    chat.send("go on", *([{"reads": used}] if used else []), model=f"{engine}/claude-opus-5-6")
    assert chat.reading() == READINGS[engine]


def test_a_long_turn_shows_what_its_latest_call_read(chat):
    """Turns ran up to 2.6 hours; a subagent that reached 367,394 tokens never showed more than 23,465."""
    chat.send("go", {"reads": 23_465}, {"wait": "more"}, {"reads": 367_394}, {"wait": "end"}, wait=False)
    _until(lambda: chat.reading()[0] == 23_465)
    (chat.dir / "more").touch()
    _until(lambda: chat.reading() == (367_394, 400_000))
    chat.c.post(f"/api/session/{chat.sid}/interrupt", {})
    assert chat.reading() == (367_394, 400_000)


def test_claude_code_is_told_the_window_the_chat_is_shown(chat, monkeypatch):
    chat.send("hi", {"reads": 5_000})
    assert (chat.prompts()[-1]["window"], chat.reading()[1]) == ("400000", 400_000)
    monkeypatch.setenv("CLAUDE_CODE_AUTO_COMPACT_WINDOW", "250000")  # the person's own setting stands
    chat.send("again", {"reads": 6_000})
    assert (chat.prompts()[-1]["window"], chat.reading()[1]) == ("250000", 250_000)


def test_a_resumed_codex_thread_counts_each_turn_once(chat):
    """One chat's 162 turns were recorded as 5.17 billion tokens; Codex's own total for its thread was 74.7 million."""
    for n in (18_000, 20_000, 21_000):
        chat.send("go", {"reads": n}, {"reads": n}, model="codex/gpt-6.3-astra")
    turns = [m["tokens"] for m in chat.messages() if m["role"] == "assistant"]
    assert [t["input"] + t["cache_read"] for t in turns] == [36_000, 40_000, 42_000]
    total = chat.session()["tokens"]
    assert (total["input"], total["cache_read"], total["output"]) == (600, 117_400, 60)


def test_a_codex_turn_cut_short_is_counted_with_the_next(chat):
    chat.send("go", {"reads": 18_000}, {"wait": "never"}, model="codex/gpt-6.3-astra", wait=False)
    _until(lambda: chat.reading()[0] == 18_000)
    chat.c.post(f"/api/session/{chat.sid}/interrupt", {})
    chat.send("go", {"reads": 20_000}, model="codex/gpt-6.3-astra")
    total = chat.session()["tokens"]
    assert total["input"] + total["cache_read"] == 38_000


def test_a_codex_total_that_starts_again_is_counted_from_there():
    before = {"input_tokens": 90_000, "cached_input_tokens": 80_000, "output_tokens": 900}
    got = codex.thread_usage({"input_tokens": 5_000, "cached_input_tokens": 4_000, "output_tokens": 10}, before)
    assert (got.input, got.cache_read, got.output) == (1_000, 4_000, 10)


def test_a_codex_thread_from_before_its_total_was_kept_is_not_counted_again(chat):
    chat.send("go", {"reads": 18_000}, model="codex/gpt-6.3-astra")
    chat.runner.store.update("session", chat.sid, {"metadata": {"codex_total": None}})
    chat.send("go", {"reads": 20_000}, model="codex/gpt-6.3-astra")
    last = chat.messages()[-1]["tokens"]
    assert last["input"] + last["cache_read"] == 20_000


@pytest.mark.parametrize("engine,says", [("claude-code", {"before": 369_977, "after": 8_215}),
                                         ("codex", {"before": 245_573})])
def test_a_summary_the_engine_makes_shows_in_the_chat(chat, engine, says):
    """Claude Code summarised 11 chats 15 times and OpenTrain recorded none of it."""
    chat.send("go", {"reads": 245_573}, {"compacts": [369_977, 8_215]}, {"reads": 65_560}, model=f"{engine}/gpt-x")
    (part,) = chat.summaries()
    assert {k: part.get(k) for k in says} == says
    assert chat.reading()[0] == 65_560


def test_a_summary_that_failed_is_not_one(chat):
    chat.send("go", {"compacts": None}, {"reads": 100_148})
    assert chat.summaries() == []


def test_the_persons_first_words_outlive_claude_codes_summary(chat):
    """In a chat summarised four times, the last three summaries no longer held the person's request as they wrote
    it; four subagents' summaries held none of their task. It comes back with the next turn when no call did."""
    asked = "Train a router. Stay inside launch-study/ and never touch the sealed rows. " + "x" * 30_000
    chat.send(asked, {"reads": 300_000}, {"compacts": [369_977, 8_215]}, {"reads": 20_000})
    chat.send("go on", {"reads": 21_000})
    assert asked in chat.prompts()[-1]["prompt"]
    chat.send("and now?", {"reads": 22_000})
    assert asked not in chat.prompts()[-1]["prompt"]  # once


def test_what_comes_back_holds_a_later_change_of_mind_after_the_first_request(chat):
    chat.send("Train on ALPHA.", {"reads": 5_000})
    chat.send("Use BETA, never ALPHA.", {"reads": 300_000}, {"compacts": [369_977, 8_215]})
    chat.send("go on", {"reads": 21_000})
    back = chat.prompts()[-1]["prompt"]
    assert back.index("Train on ALPHA.") < back.index("Use BETA, never ALPHA.")
    assert back.count("go on") == 1  # the new message itself is not among them


def test_what_comes_back_does_not_fill_a_small_window_again(chat, monkeypatch):
    """With a window of 100,000 a real 90,000-character first message came back whole and set off a second summary."""
    monkeypatch.setenv("CLAUDE_CODE_AUTO_COMPACT_WINDOW", "100000")
    chat.send("Stay inside launch-study/. " + "x" * 90_000, {"reads": 60_000}, {"compacts": [67_000, 2_000]},
              {"reads": 20_000})
    chat.send("go on", {"reads": 30_000})
    back = chat.prompts()[-1]["prompt"]
    assert "Stay inside launch-study/." in back and len(back) < 30_000


def test_the_first_words_come_with_the_next_calls_result(chat):
    """A turn goes on for hours after its summary: the words come back in it, with the first call that ends."""
    asked = "Train a router. Stay inside launch-study/ and never touch the sealed rows."
    chat.send(asked, {"reads": 300_000}, {"compacts": [369_977, 8_215]}, {"reads": 20_000}, {"wait": "end"}, wait=False)
    _until(lambda: chat.summaries() and chat.reading()[0] == 20_000)

    def call(n):
        return asyncio.run_coroutine_threadsafe(chat.runner.external_tool_call(
            chat.sid, "shell", {"command": f"echo ran {n}"}, f"c{n}"), chat.runner.loop).result(20).output

    first, second = call(1), call(2)
    assert "ran 1" in first and asked in first
    assert "ran 2" in second and asked not in second
    shown = [p["tool"]["output"] for m in chat.messages() for p in m["parts"] if p["type"] == "tool"]
    assert not any(asked in out for out in shown)  # the chat shows the call's own result
    (chat.dir / "end").touch()
    chat.c.post(f"/api/session/{chat.sid}/wait", {"timeout": 20})
    chat.send("go on", {"reads": 21_000})
    assert asked not in chat.prompts()[-1]["prompt"]


@pytest.mark.parametrize("between", [None, "codex/gpt-6.3-astra"])
def test_first_words_a_stopped_turn_never_read_are_told_again(chat, between):
    asked = "Train a router. Stay inside launch-study/."
    chat.send(asked, {"reads": 300_000}, {"compacts": [369_977, 8_215]}, {"wait": "end"}, wait=False)
    _until(chat.summaries)
    assert asked in _call(chat, "c1").output
    chat.c.post(f"/api/session/{chat.sid}/interrupt", {})
    if between:  # another engine's turn says nothing of what Claude Code read
        chat.send("look at this", {"reads": 9_000}, model=between)
    chat.send("go on", {"reads": 21_000})
    assert asked in chat.prompts()[-1]["prompt"]


def test_first_words_in_a_result_that_never_arrived_come_with_the_next(chat):
    asked = "Train a router. Stay inside launch-study/."
    chat.send(asked, {"reads": 300_000}, {"compacts": [369_977, 8_215]}, {"wait": "end"}, wait=False)
    _until(chat.summaries)
    chat.runner.news_lost(chat.sid, _call(chat, "c1"))
    assert asked in _call(chat, "c2").output
    assert asked not in _call(chat, "c3").output


def test_a_reading_from_before_it_named_its_model_is_not_kept(chat):
    chat.send("hi", {"reads": 320_000})
    chat.runner.store.update("session", chat.sid, {"context": {"model": None}})
    chat.send("go", model="cursor/default")
    assert chat.reading() == (None, None)


def test_a_codex_thread_whose_file_is_not_found_is_counted_once(chat, monkeypatch):
    chat.send("go", {"reads": 18_000}, model="codex/gpt-6.3-astra")
    monkeypatch.setattr(codex.CodexProvider, "_record", lambda self, session: None)
    chat.send("go", {"reads": 20_000}, model="codex/gpt-6.3-astra")
    last = chat.messages()[-1]["tokens"]
    assert last["input"] + last["cache_read"] == 20_000


def test_a_codex_summary_just_before_a_stop_is_recorded(chat):
    chat.send("go", {"reads": 245_573}, {"after": "more", "compacts": [245_573, 63_012], "quiet": True,
                                               "wait": "never"}, model="codex/gpt-6.3-astra", wait=False)
    _until(lambda: chat.reading()[0])
    (chat.dir / "more").touch()
    _until(lambda: "compacted" in next((chat.dir / "codex-home").rglob("rollout-*")).read_text())
    chat.c.post(f"/api/session/{chat.sid}/interrupt", {})
    assert [p["before"] for p in chat.summaries()] == [245_573]


def test_a_codex_line_of_another_shape_does_not_end_the_turn(tmp_path):
    f = tmp_path / "rollout.jsonl"
    f.write_text('{"type": "event_msg", "payload": {"type": "token_count", "info": {"total_token_usage": null}}}\n'
                 '{"type": "event_msg", "payload": {"type": "token_count", "info": null}}\n'
                 '{"type": "compacted", "payload": "x"}\n')
    assert codex.Rollout(f, used=7).read() == [7]


def test_a_codex_chat_is_not_told_again(chat):
    """Codex keeps the person's messages through its own compaction (checked in the one real thread that had one)."""
    asked = "Train a router. Stay inside launch-study/."
    chat.send(asked, {"reads": 245_000}, {"compacts": [245_000, 63_012]}, model="codex/gpt-6.3-astra")
    chat.send("go on", {"reads": 65_000}, model="codex/gpt-6.3-astra")
    assert not (chat.session()["metadata"] or {}).get("retell")
