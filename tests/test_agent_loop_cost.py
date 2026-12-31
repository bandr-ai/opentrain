"""What the agent's own model costs: the cache is kept, cached tokens are priced right, compaction loses nothing
and is paid for, and a chat cannot spend or idle on its own model without end."""

from __future__ import annotations

import asyncio
import json
import os
import stat

import pytest

from opentrain.kernel import idle, llm
from opentrain.kernel.engines import FIREWORKS_AGENT, model_info, scripted
from opentrain.kernel.engines.scripted import ScriptedProvider


def _run(c, sid, text):
    c.post(f"/api/session/{sid}/prompt", {"text": text})
    return c.post(f"/api/session/{sid}/wait", {"timeout": 20})


def _echo(live):
    from opentrain.kernel.tool import Tool, schema

    p = live.hub.project(live.proj)
    p.services["tools"].add(Tool("echo", "Echo text.", schema({"text": {"type": "string"}}, ["text"]),
                                 lambda ctx, text: f"echo: {text}"))
    return p


def _on_loop(runner, coro, timeout=20):
    return asyncio.run_coroutine_threadsafe(coro, runner.loop).result(timeout)


# ---------------------------------------------------------------- caching


def test_anthropic_caches_the_history_not_only_the_system_prompt():
    from opentrain.kernel.engines.anthropic import _params

    native = [{"type": "thinking", "thinking": "t", "signature": "s"},
              {"type": "tool_use", "id": "c1", "name": "echo", "input": {}}]
    req = llm.Request(model="claude-opus-5-5", system="sys", messages=[
        {"role": "user", "content": [{"type": "text", "text": "hi"}]},
        {"role": "assistant", "content": [{"type": "tool_call", "id": "c1", "name": "echo", "input": {}}],
         "native": {"provider": "anthropic", "content": native}},
        {"role": "tool", "content": [{"type": "tool_result", "id": "c1", "output": "ok"}]}])
    params = _params(req)
    assert params["messages"][-1]["content"][-1]["cache_control"] == {"type": "ephemeral"}
    assert params["system"][0]["cache_control"] == {"type": "ephemeral"}
    assert json.dumps(params).count("cache_control") == 2  # of the four the API allows
    assert "cache_control" not in json.dumps(native)  # the stored turn is not changed


def test_cache_reads_and_writes_are_priced_per_model():
    opus = model_info("anthropic/claude-opus-5-5")
    assert opus.price(llm.Usage(cache_read=1_000_000)) == pytest.approx(0.20)  # 0.05x, not 0.1x
    assert opus.price(llm.Usage(cache_write=1_000_000)) == pytest.approx(5.0)
    assert model_info("anthropic/claude-sonnet-5-5").price(llm.Usage(cache_read=1_000_000)) == pytest.approx(0.10)
    fw = model_info(FIREWORKS_AGENT)
    assert fw.price(llm.Usage(cache_read=1_000_000)) == pytest.approx(fw.input_price / 2)
    assert fw.price(llm.Usage(cache_write=1_000_000)) == 0


def test_earlier_turns_keep_their_state_line_so_the_history_is_read_from_cache(live):
    c = live.client(live.proj)
    prov = ScriptedProvider.register("cost_state", [["one"], ["two"]])
    s = c.post("/api/session", {"model": "scripted/cost_state"})
    _run(c, s["id"], "first")
    _run(c, s["id"], "second")
    a, b = prov.requests
    assert b.messages[:len(a.messages)] == a.messages  # the second request starts with the first, byte for byte
    assert a.messages[0]["content"][-1]["text"].startswith("[Now")
    assert b.messages[-1]["content"][-1]["text"].startswith("[Now")  # the new turn has its own line
    assert b.session == s["id"]


def test_openai_compatible_requests_carry_the_chat_for_cache_routing():
    from opentrain.kernel.engines.openai_compat import OpenAICompatProvider, _usage

    req = llm.Request(model="m", system="s", messages=[], session="ses_1")
    body, headers = OpenAICompatProvider("fireworks", "https://x/v1", "k").request(req)
    assert body["user"] == "ses_1" and headers["x-session-affinity"] == "ses_1"
    body, headers = OpenAICompatProvider("openai", "https://x/v1", "k").request(req)
    assert body["user"] == "ses_1" and "x-session-affinity" not in headers
    u = _usage({"prompt_tokens": 1000, "completion_tokens": 10, "prompt_tokens_details": {"cached_tokens": 800}})
    assert (u.input, u.cache_read, u.output) == (200, 800, 10)


# ---------------------------------------------------------------- compaction


def test_the_compaction_trigger_counts_the_system_prompt_and_tools_but_not_replay_data():
    from opentrain.kernel.loop import _estimate

    tools = [llm.ToolSpec("t", "d" * 4000, {"type": "object"})]
    assert _estimate([], "x" * 40_000, tools) >= 11_000
    signed = [{"role": "assistant", "content": [{"type": "text", "text": "ok"}],
               "native": {"content": [{"type": "thinking", "signature": "s" * 400_000}]}}]
    assert _estimate(signed) < 100


def _counts(name, count):
    """A scripted model that reports ``count(request)`` tokens read."""
    class Counted(ScriptedProvider):
        async def stream(self, req):
            async for ev in super().stream(req):
                yield llm.Usage(input=count(req), output=20) if isinstance(ev, llm.Usage) else ev

    scripted._SCRIPTS[name] = Counted(name, [])
    return scripted._SCRIPTS[name]


def test_dense_text_is_not_summarised_again_on_every_step(live):
    """Results of numbers take a token for 2 characters, not 4. What is kept word for word is held to what fits by
    the model's own count, so a summary leaves room for the work that follows it."""
    from opentrain.kernel import loop as runner_mod

    real = lambda req: len(json.dumps([req.system, req.messages], default=str)) // 2  # noqa: E731
    prov = _counts("dense", real)
    prov.turns = [[{"tool": "echo", "input": {"text": f"{i} " * 14_000}}] for i in range(10, 34)]
    c = live.client(live.proj)
    _echo(live)
    s = c.post("/api/session", {"model": "scripted/dense"})
    _run(c, s["id"], "go")
    summaries = [r for r in prov.requests if r.system == runner_mod.SUMMARY_PROMPT]
    work = [r for r in prov.requests if r.system != runner_mod.SUMMARY_PROMPT]
    made = [m for m in c.get(f"/api/session/{s['id']}/message") if m["role"] == "compaction"]
    assert summaries and len(made) <= len(work) // 2
    assert max(map(real, work)) < 200_000


def test_the_request_being_worked_on_is_never_summarised_away(live, monkeypatch):
    from opentrain.kernel import loop as runner_mod

    async def summary(*a):
        return "Work went on.", ""

    monkeypatch.setattr(runner_mod.Runner, "_summarise", staticmethod(summary))
    prov = _counts("dense_two", lambda req: len(json.dumps([req.system, req.messages], default=str)) // 2)
    c = live.client(live.proj)
    _echo(live)
    sid = c.post("/api/session", {"model": "scripted/dense_two"})["id"]
    _run(c, sid, "FIRST request")
    prov.turns = [[{"tool": "echo", "input": {"text": f"{i} " * 14_000}}] for i in range(10, 22)]
    _run(c, sid, "SECOND: use BETA, never ALPHA")
    assert "compaction" in [m["role"] for m in c.get(f"/api/session/{sid}/message")]
    asked = [json.dumps([m for m in r.messages if m["role"] == "user"], default=str) for r in prov.requests]
    assert all("never ALPHA" in a for a in asked[1:])


def test_a_model_the_chat_comes_back_to_counts_what_another_one_added(live):
    reads = {"a": 20_000, "b": 140_000}
    provs = {n: _counts(f"back_{n}", lambda req, n=n: reads[n]) for n in reads}
    c = live.client(live.proj)
    _echo(live)
    sid = c.post("/api/session", {"model": "scripted/back_a"})["id"]
    _run(c, sid, "one")
    provs["b"].turns = [["word " * 130_000]]
    c.post(f"/api/session/{sid}/prompt", {"text": "two", "model": "scripted/back_b"})
    c.post(f"/api/session/{sid}/wait", {"timeout": 20})
    r = live.hub.project(live.proj).services["runner"]
    assert r._size(sid, "scripted/back_a", "", []) > 160_000


@pytest.mark.parametrize("read,summaries", [(149_000, 0), (151_000, 1)])
def test_older_messages_are_summarised_by_what_the_model_read_not_by_a_guess(live, read, summaries):
    """A picture counts as 26 tokens in the rough count, and kept thinking as none."""
    _counts("counted", lambda req: read)
    c = live.client(live.proj)
    _echo(live)
    s = c.post("/api/session", {"model": "scripted/counted"})
    for i in range(6):
        _run(c, s["id"], f"short {i}")
    n = [m["role"] for m in c.get(f"/api/session/{s['id']}/message")].count("compaction")
    assert (n > 0) == bool(summaries)
    assert c.get(f"/api/session/{s['id']}")["context"] == {"used": read, "window": 150_000, "model": "scripted/counted"}


def test_a_long_transcript_is_summarised_in_parts_and_the_calls_are_paid_for(live, monkeypatch):
    from opentrain.kernel import loop as runner_mod

    c = live.client(live.proj)
    p = _echo(live)
    prov = ScriptedProvider.register("cost_compact", [], cost=0.01)
    s = c.post("/api/session", {"model": "scripted/cost_compact"})
    for i in range(8):
        _run(c, s["id"], f"message number {i} " + "z" * 300)
    asst = next(m for m in p.store.find("message", session_id=s["id"]) if m["role"] == "assistant")
    p.store.update("message", asst["id"], {"native": {"content": [{"type": "thinking", "signature": "SIGNATURE"}]}})
    monkeypatch.setattr(runner_mod, "COMPACT_CHARS", 700)
    r = p.services["runner"]
    before = c.get(f"/api/session/{s['id']}")["cost"]
    n = len(prov.requests)
    _on_loop(r, r.compact(s["id"], prov, "scripted/cost_compact"))
    summaries = prov.requests[n:]
    assert len(summaries) > 2 and all(q.system == runner_mod.SUMMARY_PROMPT for q in summaries)
    # the parts put back together (a part may cut a message anywhere): the whole transcript
    sent = "".join(q.messages[0]["content"][0]["text"].split("goes on from there:\n\n", 1)[-1] for q in summaries)
    for i in range(1, 8 - runner_mod.KEEP_RECENT // 2):  # every old message reached the summarizer, middle too
        assert f"message number {i}" in sent
    assert "SIGNATURE" not in sent
    comp = next(m for m in p.store.find("message", session_id=s["id"]) if m["role"] == "compaction")
    assert comp["cost"] == pytest.approx(0.01 * len(summaries))
    assert c.get(f"/api/session/{s['id']}")["cost"] == pytest.approx(before + 0.01 * len(summaries))


class _Flaky:
    kind = "step"

    def __init__(self, failures):
        self.failures, self.calls = failures, 0

    async def stream(self, req):
        self.calls += 1
        if self.calls <= self.failures:
            raise llm.ProviderError("overloaded", retryable=True)
        yield llm.Delta("SUMMARY")
        yield llm.Usage(input=10, output=5, cost=0.02)
        yield llm.Finish("stop")


def test_a_failed_summary_call_is_tried_once_more(live):
    c = live.client(live.proj)
    p = _echo(live)
    ScriptedProvider.register("cost_flaky", [])
    s = c.post("/api/session", {"model": "scripted/cost_flaky"})
    for i in range(9):
        _run(c, s["id"], f"m{i}")
    r = p.services["runner"]
    flaky = _Flaky(1)
    _on_loop(r, r.compact(s["id"], flaky, "scripted/cost_flaky"))
    assert flaky.calls == 2
    assert "SUMMARY" in r.history(s["id"])[0]["content"][0]["text"]
    for i in range(9):
        _run(c, s["id"], f"n{i}")
    _on_loop(r, r.compact(s["id"], _Flaky(2), "scripted/cost_flaky"))  # no summary: one from the transcript
    head = r.history(s["id"])[0]["content"][0]["text"]
    assert "written from the transcript" in head and "n0" in head


class _Thinker:
    """A reasoning model that spends its whole answer thinking: reasoning text, never answer text."""

    kind = "step"

    def __init__(self, thought="THOUGHT SUMMARY"):
        self.thought, self.requests = thought, []

    async def stream(self, req):
        self.requests.append(req)
        if self.thought:
            yield llm.Reasoning(self.thought)
        yield llm.Usage(input=10, output=5, cost=0.01)
        yield llm.Finish("length")


def _long_chat(live, name, n=9):
    c = live.client(live.proj)
    p = _echo(live)
    ScriptedProvider.register(name, [])
    s = c.post("/api/session", {"model": f"scripted/{name}"})
    for i in range(n):
        _run(c, s["id"], f"m{i} " + "q" * 50)
    return p.services["runner"], s["id"]


def test_a_model_that_only_thinks_gets_a_summary_from_the_transcript_not_its_musing(live):
    r, sid = _long_chat(live, "cost_thinker")
    thinker = _Thinker()
    _on_loop(r, r.compact(sid, thinker, "scripted/cost_thinker"))
    assert thinker.requests[0].reasoning == "minimal" and thinker.requests[0].max_tokens >= 16_000
    head = r.history(sid)[0]["content"][0]["text"]
    assert "THOUGHT SUMMARY" not in head and "written from the transcript" in head and "m1" in head


def test_a_compaction_with_no_summary_at_all_is_written_from_the_transcript(live):
    r, sid = _long_chat(live, "cost_mute")
    _on_loop(r, r.compact(sid, _Thinker(thought=""), "scripted/cost_mute"))  # does not raise
    head = r.history(sid)[0]["content"][0]["text"]
    assert "written from the transcript" in head and "m1" in head
    assert any(m["role"] == "compaction" and m["finish"] == "stop" for m in r.window(sid))


def test_the_transcript_digest_keeps_the_latest_and_cuts_long_outputs():
    from opentrain.kernel.loop import DIGEST_CHARS, _digest

    msgs = [{"role": "user", "content": [{"type": "text", "text": f"old {i} " + "x" * 5000}]} for i in range(200)]
    msgs.append({"role": "tool", "content": [{"type": "tool_result", "id": "c", "output": "LATEST " + "y" * 9000}]})
    out = _digest(msgs, "EARLIER")
    assert "LATEST" in out and "old 199" in out and "old 0 " not in out and "EARLIER" in out
    assert len(out) < DIGEST_CHARS + 2000


def test_a_low_thinking_request_asks_the_provider_for_little_reasoning():
    from opentrain.kernel.engines.anthropic import _params
    from opentrain.kernel.engines.openai_compat import OpenAICompatProvider

    req = llm.Request(model="m", system="s", messages=[], reasoning="minimal")
    prov = OpenAICompatProvider("fireworks", "https://x/v1", "k")
    assert prov.request(req)[0]["reasoning_effort"] == "low"
    prov.no_effort.add("m")  # a model that refused the setting is asked without it
    assert "reasoning_effort" not in prov.request(req)[0]
    assert "reasoning_effort" not in prov.request(llm.Request(model="m2", system="s", messages=[]))[0]
    assert "thinking" not in _params(llm.Request(model="claude-opus-5-5", system="s", messages=[], reasoning="minimal"))
    assert "thinking" in _params(llm.Request(model="claude-opus-5-5", system="s", messages=[]))


def test_only_an_error_naming_reasoning_effort_turns_the_setting_off():
    from aiohttp import web

    from opentrain.kernel.engines.openai_compat import OpenAICompatProvider

    bodies: list[dict] = []

    async def completions(request):
        body = await request.json()
        bodies.append(body)
        if body["model"] == "long":
            return web.json_response({"error": "maximum context length exceeded"}, status=400)
        if "reasoning_effort" in body:
            return web.json_response({"error": "unknown parameter: reasoning_effort"}, status=400)
        resp = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
        await resp.prepare(request)
        await resp.write(b'data: {"choices":[{"delta":{"content":"ok"},"finish_reason":"stop"}]}\n\ndata: [DONE]\n\n')
        return resp

    async def run():
        app = web.Application()
        app.router.add_post("/chat/completions", completions)
        runner = web.AppRunner(app)
        await runner.setup()
        site = web.TCPSite(runner, "127.0.0.1", 0)
        await site.start()
        port = site._server.sockets[0].getsockname()[1]
        prov = OpenAICompatProvider("x", f"http://127.0.0.1:{port}", None)
        try:
            ok = [e async for e in prov.stream(llm.Request(model="m", system="s", messages=[], reasoning="minimal"))]
            try:
                [e async for e in prov.stream(llm.Request(model="long", system="s", messages=[], reasoning="minimal"))]
                err = None
            except llm.ProviderError as exc:
                err = exc
            return prov, ok, err
        finally:
            await runner.cleanup()

    prov, ok, err = asyncio.run(run())
    assert [e.text for e in ok if isinstance(e, llm.Delta)] == ["ok"] and "m" in prov.no_effort
    assert err is not None and "context length" in str(err) and err.status == 400
    assert "long" not in prov.no_effort  # a context-length 400 leaves the setting on for next time
    assert len(bodies) == 3


# ---------------------------------------------------------------- runaway control


def test_turns_without_the_person_that_change_nothing_stop_after_a_run(live, monkeypatch):
    monkeypatch.setattr(idle, "IDLE_TURNS", 2)
    c = live.client(live.proj)
    p = _echo(live)
    prov = ScriptedProvider.register("cost_idle", [])  # answers "done" and calls nothing
    s = c.post("/api/session", {"model": "scripted/cost_idle"})
    sid = s["id"]
    _run(c, sid, "start")
    r = p.services["runner"]

    async def wake(text):
        r.prompt(sid, text, synthetic=True)
        await asyncio.sleep(0.05)
        await r.wait_idle(sid, 20)

    for i in range(3):
        _on_loop(r, wake(f"run {i} finished"))
    assert len(prov.requests) == 3  # the person's turn and two idle ones; the third waits for the person
    assert "1 of 2 turns in a row" in prov.requests[2].messages[-1]["content"][-1]["text"]
    note = c.get(f"/api/session/{sid}/message")[-1]["error"]
    assert "last 2 turns started without you" in note
    _run(c, sid, "carry on")
    assert len(prov.requests) == 4  # the person writing starts it again


def test_a_jobs_result_always_gets_its_turn_and_counts_as_progress(live, monkeypatch):
    monkeypatch.setattr(idle, "IDLE_TURNS", 2)
    c = live.client(live.proj)
    p = _echo(live)
    prov = ScriptedProvider.register("cost_idle_jobs", [])  # answers "done" and calls nothing
    sid = c.post("/api/session", {"model": "scripted/cost_idle_jobs"})["id"]
    _run(c, sid, "start")
    r = p.services["runner"]

    async def wake(text, **kw):
        r.prompt(sid, text, synthetic=True, delivery="queue", **kw)
        await asyncio.sleep(0.05)
        await r.wait_idle(sid, 20)

    for i in range(3):  # reminders that change nothing: at the limit the chat waits
        _on_loop(r, wake(f"reminder {i}"))
    assert len(prov.requests) == 3
    _on_loop(r, wake("Job job_x (command: train) succeeded.", job_news=True))
    assert len(prov.requests) == 4  # the job's result is read, not skipped at the limit
    assert idle.idle_turns(p, sid) == 0  # and it starts the count again
    _on_loop(r, wake("reminder 3"))
    assert len(prov.requests) == 5


def test_a_job_that_changes_state_during_a_turn_is_progress(tmp_path):
    from types import SimpleNamespace

    from opentrain.kernel.loop import Runner
    from opentrain.kernel.project import Project

    project = Project(tmp_path, state=tmp_path / "state")
    sid = project.create_session()["id"]
    job = project.store.create("job", {"session_id": sid, "kind": "command", "title": "t", "state": "running"})
    project.services["jobs"] = SimpleNamespace(list=lambda s: project.store.find("job", session_id=s))
    mark = Runner._progress_mark(SimpleNamespace(project=project, store=project.store), sid)
    project.store.update("job", job["id"], {"state": "succeeded"})
    assert Runner._progress_mark(SimpleNamespace(project=project, store=project.store), sid) != mark


# ---------------------------------------------------------------- outside engines


def test_codex_reports_what_an_api_key_turn_cost_and_nothing_under_a_chatgpt_login():
    from opentrain.kernel.engines.codex import turn_cost

    u = llm.Usage(input=1_000_000, output=0)
    assert turn_cost("gpt-6.1", u, "api") == pytest.approx(2.0)
    assert turn_cost("gpt-6.1", u, "subscription") == 0.0


def test_a_claude_code_turn_is_bounded_by_the_step_limit_and_never_by_money(live, tmp_path, monkeypatch):
    argv_file = tmp_path / "argv.jsonl"
    script = tmp_path / "bin" / "claude"
    script.parent.mkdir()
    script.write_text(f"""#!/usr/bin/env python3
import json, sys
open({str(argv_file)!r}, "a").write(json.dumps(sys.argv) + "\\n")
sid = sys.argv[sys.argv.index("--resume") + 1] if "--resume" in sys.argv else sys.argv[sys.argv.index("--session-id") + 1]
print(json.dumps({{"type": "system", "subtype": "init", "session_id": sid, "apiKeySource": "ANTHROPIC_API_KEY"}}))
print(json.dumps({{"type": "result", "subtype": "error_max_turns", "usage": {{}}, "total_cost_usd": 0.5}}))
""")
    script.chmod(script.stat().st_mode | stat.S_IEXEC)
    monkeypatch.setenv("PATH", f"{script.parent}{os.pathsep}{os.environ['PATH']}")
    c = live.client(live.proj)
    s = c.post("/api/session", {"model": "claude-code/opus", "agent": "train"})
    _run(c, s["id"], "one")
    _run(c, s["id"], "two")
    first, second = (json.loads(x) for x in argv_file.read_text().splitlines())
    assert first[first.index("--max-turns") + 1] == "200"
    assert "--max-budget-usd" not in first and "--max-budget-usd" not in second  # the agent's model is never capped
    err = [m for m in c.get(f"/api/session/{s['id']}/message") if m["role"] == "assistant"][0]["error"]
    assert "limit of 200 model calls" in err


def test_a_claude_code_turn_records_every_billing_type_and_its_requests(live, tmp_path, monkeypatch):
    """Cache writes (Claude Code writes the 1-hour TTL, 2x input) were the largest part of real chats' bills and
    were dropped from the session's totals; one turn is many model calls, and each model's share is kept."""
    script = tmp_path / "bin" / "claude"
    script.parent.mkdir()
    script.write_text("""#!/usr/bin/env python3
import json, sys
sid = sys.argv[sys.argv.index("--resume") + 1] if "--resume" in sys.argv else sys.argv[sys.argv.index("--session-id") + 1]
print(json.dumps({"type": "system", "subtype": "init", "session_id": sid, "apiKeySource": "none"}))
print(json.dumps({"type": "result", "subtype": "success", "num_turns": 7, "total_cost_usd": 0.3,
                  "usage": {"input_tokens": 3, "output_tokens": 40, "cache_read_input_tokens": 9000,
                            "cache_creation_input_tokens": 1200},
                  "modelUsage": {"claude-opus-5-5": {"inputTokens": 3, "outputTokens": 40,
                                                     "cacheReadInputTokens": 9000, "cacheCreationInputTokens": 1200,
                                                     "cacheCreationEphemeral1hInputTokens": 1200}}}))
""")
    script.chmod(script.stat().st_mode | stat.S_IEXEC)
    monkeypatch.setenv("PATH", f"{script.parent}{os.pathsep}{os.environ['PATH']}")
    c = live.client(live.proj)
    s = c.post("/api/session", {"model": "claude-code/opus", "agent": "train"})
    _run(c, s["id"], "one")
    msg = [m for m in c.get(f"/api/session/{s['id']}/message") if m["role"] == "assistant"][0]
    assert msg["tokens"]["cache_write"] == 1200 and msg["tokens"]["requests"] == 7
    assert msg["model_usage"]["claude-opus-5-5"]["cacheCreationEphemeral1hInputTokens"] == 1200
    tokens = live.hub.project(live.proj).session(s["id"])["tokens"]
    assert tokens["cache_write"] == 1200 and tokens["cache_read"] == 9000 and tokens["requests"] == 7


def test_a_stopped_claude_code_turn_does_not_make_the_next_turn_record_the_whole_chat(live, tmp_path, monkeypatch):
    """Claude Code reports the resumed session's running total. A turn stopped before its result event used to reset
    the kept total to 0, so the next turn recorded everything the chat had spent so far."""
    calls = tmp_path / "calls"
    script = tmp_path / "bin" / "claude"
    script.parent.mkdir()
    script.write_text(f"""#!/usr/bin/env python3
import json, sys, pathlib
p = pathlib.Path({str(calls)!r}); n = int(p.read_text()) + 1 if p.exists() else 1; p.write_text(str(n))
sid = sys.argv[sys.argv.index("--resume") + 1] if "--resume" in sys.argv else sys.argv[sys.argv.index("--session-id") + 1]
print(json.dumps({{"type": "system", "subtype": "init", "session_id": sid, "apiKeySource": "ANTHROPIC_API_KEY"}}))
if n == 2:
    sys.exit(1)  # stopped: no result event
print(json.dumps({{"type": "result", "subtype": "success", "usage": {{}}, "total_cost_usd": 0.3 * n}}))
""")
    script.chmod(script.stat().st_mode | stat.S_IEXEC)
    monkeypatch.setenv("PATH", f"{script.parent}{os.pathsep}{os.environ['PATH']}")
    c = live.client(live.proj)
    s = c.post("/api/session", {"model": "claude-code/opus", "agent": "train"})
    for text in ("one", "two", "three"):
        _run(c, s["id"], text)
    costs = [m["cost"] for m in c.get(f"/api/session/{s['id']}/message") if m["role"] == "assistant"]
    assert costs == pytest.approx([0.3, 0.0, 0.6])  # not 0.9 on the third turn


def test_the_per_chat_part_of_the_system_prompt_comes_after_the_cached_part():
    from opentrain.kernel.context import VOLATILE
    from opentrain.kernel.engines.anthropic import _params

    system = "You are the agent.\n\n# Skills\n- a\n\n" + VOLATILE + "Today: 2026-12-15\n\nstep-limit note"
    params = _params(llm.Request(model="claude-opus-5-5", system=system,
                                 messages=[{"role": "user", "content": [{"type": "text", "text": "hi"}]}]))
    shared, per_chat = params["system"]
    assert shared["cache_control"] == {"type": "ephemeral"} and "Today" not in shared["text"]
    assert per_chat["text"].startswith(VOLATILE) and "cache_control" not in per_chat
    assert shared["text"] + "\n\n" + per_chat["text"] == system  # nothing added or lost
