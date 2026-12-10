"""What the agent's own model costs: the cache is kept, cached tokens are priced right, compaction loses nothing
and is paid for, and a chat cannot spend or idle on its own model without end."""

from __future__ import annotations

import asyncio
import json
import os
import stat

import pytest

from opentrain.kernel import agent_cap, llm
from opentrain.kernel.engines import FIREWORKS_AGENT, model_info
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
    sent = " ".join(q.messages[0]["content"][0]["text"] for q in summaries)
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
    with pytest.raises(RuntimeError, match="failed twice"):
        _on_loop(r, r.compact(s["id"], _Flaky(2), "scripted/cost_flaky"))


# ---------------------------------------------------------------- runaway control


def test_the_cap_defaults_to_at_least_50_dollars_and_can_be_turned_off(tmp_path, monkeypatch):
    from opentrain.kernel.project import Project

    monkeypatch.delenv("OPENTRAIN_AGENT_USD_CAP", raising=False)
    monkeypatch.setenv("OPENTRAIN_CONFIG_CONTENT", "{}")
    p = Project(tmp_path)
    assert agent_cap.cap(p) == 50.0  # the default Trainfile budget is $20: the larger wins
    (tmp_path / "Trainfile").write_text("budget  $200 a week\n")
    assert agent_cap.cap(p) == 200.0
    monkeypatch.setenv("OPENTRAIN_CONFIG_CONTENT", '{"agent_usd_cap": 12}')
    assert agent_cap.cap(p) == 12.0
    monkeypatch.setenv("OPENTRAIN_AGENT_USD_CAP", "off")
    assert agent_cap.cap(p) is None


def test_the_agents_own_spend_stops_at_its_cap_and_the_agent_sees_it_coming(live, monkeypatch):
    monkeypatch.setenv("OPENTRAIN_AGENT_USD_CAP", "0.05")
    c = live.client(live.proj)
    _echo(live)
    prov = ScriptedProvider.register("cost_cap", [[{"tool": "echo", "input": {"text": str(i)}}] for i in range(10)],
                                     cost=0.02)
    s = c.post("/api/session", {"model": "scripted/cost_cap"})
    _run(c, s["id"], "go")
    assert len(prov.requests) == 3  # $0.02, $0.04, $0.06: no fourth call
    assert "agent model $0.00 spent of a $0.05 cap" in prov.requests[0].messages[0]["content"][-1]["text"]
    note = c.get(f"/api/session/{s['id']}/message")[-1]["error"]
    assert "$0.06" in note and "cap of $0.05" in note and "OPENTRAIN_AGENT_USD_CAP" in note
    _run(c, s["id"], "and again")
    assert len(prov.requests) == 3  # a new turn does not start past the cap


def test_turns_without_the_person_that_change_nothing_stop_after_a_run(live, monkeypatch):
    monkeypatch.setattr(agent_cap, "IDLE_TURNS", 2)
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
        _on_loop(r, wake(f"job {i} finished"))
    assert len(prov.requests) == 3  # the person's turn and two idle ones; the third waits for the person
    assert "1 of 2 turns in a row" in prov.requests[2].messages[-1]["content"][-1]["text"]
    note = c.get(f"/api/session/{sid}/message")[-1]["error"]
    assert "last 2 turns started without you" in note
    _run(c, sid, "carry on")
    assert len(prov.requests) == 4  # the person writing starts it again


# ---------------------------------------------------------------- outside engines


def test_codex_reports_what_an_api_key_turn_cost_and_nothing_under_a_chatgpt_login():
    from opentrain.kernel.engines.codex import turn_cost

    u = llm.Usage(input=1_000_000, output=0)
    assert turn_cost("gpt-6.1", u, "api") == pytest.approx(2.0)
    assert turn_cost("gpt-6.1", u, "subscription") == 0.0


def test_a_claude_code_turn_is_bounded_by_the_step_limit_and_the_cap(live, tmp_path, monkeypatch):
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
    monkeypatch.setenv("OPENTRAIN_AGENT_USD_CAP", "10")
    c = live.client(live.proj)
    s = c.post("/api/session", {"model": "claude-code/opus", "agent": "train"})
    _run(c, s["id"], "one")
    _run(c, s["id"], "two")
    first, second = (json.loads(x) for x in argv_file.read_text().splitlines())
    assert first[first.index("--max-turns") + 1] == "200" and "--max-budget-usd" not in first
    assert second[second.index("--max-budget-usd") + 1] == "9.50"  # billed to a key: what the cap has left
    err = [m for m in c.get(f"/api/session/{s['id']}/message") if m["role"] == "assistant"][0]["error"]
    assert "limit of 200 model calls" in err
