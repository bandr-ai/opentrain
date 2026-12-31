"""The effort a chat asks its model for: which models take one, and that each engine sends the chat's pick."""

from __future__ import annotations

import json
import os

import pytest

from opentrain.kernel import llm
from opentrain.kernel.engines import CLAUDE_EFFORTS, effort_for, model_info
from opentrain.kernel.engines.agents import parse_codex_catalog
from opentrain.kernel.engines.anthropic import _params
from opentrain.kernel.engines.openai_compat import OpenAICompatProvider


def _req(reasoning: str) -> llm.Request:
    return llm.Request(model="m", system="s", reasoning=reasoning,
                       messages=[{"role": "user", "content": [{"type": "text", "text": "hi"}]}])


def test_which_models_take_an_effort():
    assert model_info("anthropic/claude-opus-5-6").efforts == CLAUDE_EFFORTS
    assert model_info("claude-code/opus").efforts == CLAUDE_EFFORTS
    assert model_info("openai/gpt-6.1").efforts == ("low", "medium", "high")
    assert model_info("openrouter/qwen/qwen3-coder").efforts == ()  # it does not reason: nothing to pick
    assert model_info("cursor/default").efforts == ()  # Cursor's efforts are models of their own
    codex = parse_codex_catalog({"models": [{"slug": "gpt-x", "default_reasoning_level": "low",
                                             "supported_reasoning_levels": [{"effort": "low"}, {"effort": "ultra"}]}]})
    assert (codex[0].efforts, codex[0].effort_default) == (("low", "ultra"), "low")
    for levels, default in (("high", {"x": 1}), (5, None), (None, 3)):  # not the shape Codex prints: no levels, no crash
        odd = parse_codex_catalog([{"slug": "m", "supported_reasoning_levels": levels, "default_reasoning_level": default}])
        assert (odd[0].efforts, odd[0].effort_default) == ((), "")


def test_a_listing_that_fails_keeps_what_the_last_one_said():
    from opentrain.kernel.engines import agents

    agents._live.clear()
    answers = [[llm.Model("x", "m1", "M1", efforts=("low",))], RuntimeError("no")]

    def lister(exe):
        a = answers.pop(0)
        if isinstance(a, Exception):
            raise a
        return a

    spec = agents.AgentSpec("x", "X", lambda: "/bin/x", lambda m: None, lambda: [], list_models=lister)
    agents.models_for(spec)
    agents.models_for(spec, refresh=True)
    assert agents.cached_model("x", "m1").efforts == ("low",)
    agents._live.clear()


def test_a_chat_keeps_its_pick_only_for_a_model_that_takes_it():
    assert effort_for({"effort": "xhigh"}, "anthropic/claude-opus-5-6") == "xhigh"
    assert effort_for({"effort": "xhigh"}, "openai/gpt-6.1") == ""  # picked for another model: this one's own default
    assert effort_for({}, "anthropic/claude-opus-5-6") == ""


def test_a_custom_provider_model_keeps_its_settings_and_efforts(monkeypatch):
    from opentrain.kernel import engines
    from opentrain.kernel.engines import agents

    monkeypatch.setattr(agents, "models_for", lambda *_a, **_k: [])
    monkeypatch.setattr(engines, "custom_providers", lambda: {"mine": {
        "base_url": "http://localhost:8000/v1",
        "models": [
            "plain",
            {"id": "thinker", "reasoning": True},
            {"id": "listed", "name": "Listed", "efforts": ["low", "high"], "effort_default": "high",
             "context": 123456, "output": 12345, "input_price": 1.5, "output_price": 2.5,
             "cache_read_price": 0.2, "cache_write_price": 1.8},
        ],
    }})
    thinker = model_info("mine/thinker")
    assert (thinker.efforts, thinker.reasoning) == (("low", "medium", "high"), True)
    assert model_info("mine/plain").efforts == ()
    listed = model_info("mine/listed")
    assert (listed.name, listed.efforts, listed.effort_default) == ("Listed", ("low", "high"), "high")
    assert (listed.context, listed.output, listed.input_price, listed.output_price) == (123456, 12345, 1.5, 2.5)
    assert (listed.cache_read_price, listed.cache_write_price) == (0.2, 1.8)
    assert effort_for({"effort": "high"}, "mine/thinker") == "high"
    assert effort_for({"effort": "medium"}, "mine/listed") == ""
    provider = next(p for p in engines.providers() if p.id == "mine")
    assert [m.efforts for m in provider.models] == [(), ("low", "medium", "high"), ("low", "high")]


def test_the_api_engines_send_the_pick_and_a_summary_still_asks_for_little():
    picked, plain, summary = (_params(_req(r)) for r in ("high", "", "minimal"))
    assert picked["output_config"] == {"effort": "high"} and picked["thinking"]["type"] == "adaptive"
    assert "output_config" not in plain and plain["thinking"]["type"] == "adaptive"
    assert "thinking" not in summary and "output_config" not in summary
    p = OpenAICompatProvider("openai", "http://x", None)
    assert [p.request(_req(r))[0].get("reasoning_effort") for r in ("high", "", "minimal")] == ["high", None, "low"]


@pytest.mark.parametrize("effort, sent", [("high", True), ("", False)])
def test_a_chat_stores_its_pick_and_can_go_back_to_the_default(live, effort, sent):
    c = live.client(live.proj)
    s = c.post("/api/session", {"title": "t", "model": "anthropic/claude-opus-5-6", "effort": "low"})
    assert s["effort"] == "low"
    c.patch(f"/api/session/{s['id']}", {"effort": effort})
    assert (c.get(f"/api/session/{s['id']}").get("effort") or "") == effort
    assert c.patch(f"/api/session/{s['id']}", {"effort": " High "})["effort"] == "high"
    with pytest.raises(Exception, match="effort is a word"):
        c.patch(f"/api/session/{s['id']}", {"effort": 5})
    rows = {m["ref"]: m for m in c.get("/api/model")["models"]}
    assert rows["anthropic/claude-opus-5-6"]["efforts"] == list(CLAUDE_EFFORTS)


def test_claude_code_is_started_with_the_effort_the_chat_picked(live, tmp_path, monkeypatch):
    seen = tmp_path / "argv"
    script = tmp_path / "bin" / "claude"
    script.parent.mkdir()
    script.write_text(f"""#!/usr/bin/env python3
import json, sys
open({str(seen)!r}, "a").write(json.dumps(sys.argv) + "\\n")
sid = sys.argv[sys.argv.index("--resume") + 1] if "--resume" in sys.argv else sys.argv[sys.argv.index("--session-id") + 1]
print(json.dumps({{"type": "system", "subtype": "init", "session_id": sid, "apiKeySource": "ANTHROPIC_API_KEY"}}))
print(json.dumps({{"type": "result", "subtype": "success", "usage": {{"input_tokens": 1, "output_tokens": 1}}, "total_cost_usd": 0}}))
""")
    script.chmod(0o755)
    monkeypatch.setenv("PATH", f"{script.parent}{os.pathsep}{os.environ['PATH']}")
    c = live.client(live.proj)
    s = c.post("/api/session", {"model": "claude-code/opus", "agent": "train", "effort": "low"})
    for effort in ("low", ""):  # the pick, then back to Claude Code's own default
        c.patch(f"/api/session/{s['id']}", {"effort": effort})
        c.post(f"/api/session/{s['id']}/prompt", {"text": "hi"})
        c.post(f"/api/session/{s['id']}/wait", {"timeout": 20})
    first, second = (json.loads(line) for line in seen.read_text().splitlines())
    assert first[first.index("--effort") + 1] == "low" and "--effort" not in second


@pytest.mark.parametrize("ref, effort, most", [
    ("anthropic/claude-opus-5-6", "", 32_000), ("anthropic/claude-opus-5-6", "high", 32_000),
    ("anthropic/claude-opus-5-6", "xhigh", 128_000), ("anthropic/claude-opus-5-6", "max", 128_000),
    ("openai/gpt-6.1", "high", 32_000), ("openai/gpt-6.1", "max", 32_000)])  # it does not take max: its own default
def test_a_reply_at_the_highest_levels_may_use_all_the_model_can_write(live, monkeypatch, ref, effort, most):
    """Thinking counts towards the limit, so 32,000 could end a reply at max before it said anything."""
    from opentrain.kernel import engines
    from opentrain.kernel.engines.scripted import ScriptedProvider

    asked = []

    class Seen(ScriptedProvider):
        async def stream(self, req):
            asked.append((req.max_tokens, req.reasoning))
            async for e in super().stream(req):
                yield e

    provider = Seen("seen", [["done"]])
    monkeypatch.setattr(engines, "get", lambda *_a, **_k: provider)
    c = live.client(live.proj)
    s = c.post("/api/session", {"model": ref, "agent": "train", "effort": effort})
    c.post(f"/api/session/{s['id']}/prompt", {"text": "hi"})
    c.post(f"/api/session/{s['id']}/wait", {"timeout": 20})
    assert asked[0] == (most, effort_for({"effort": effort}, ref))


def test_a_chat_started_by_another_thinks_as_hard_as_that_one(live):
    p = live.hub.project(live.proj)
    chat = p.create_session(title="chat", effort="max")["id"]
    assert p.create_session(title="helper", parent_id=chat)["effort"] == "max"
    assert p.create_session(title="helper", parent_id=chat, effort="low")["effort"] == "low"
    assert "effort" not in p.create_session(title="helper", parent_id=p.create_session(title="plain")["id"])
    assert "effort" not in p.create_session(title="another chat")
