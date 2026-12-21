"""Claude models offered on a login and on an API key, and a chat the API refuses over changed earlier turns."""

import asyncio
import sys
import types

import pytest

from opentrain.kernel import llm
from opentrain.kernel.engines import CATALOGUE, default_model, model_info


def test_each_version_can_be_chosen_on_a_login_and_on_a_key(monkeypatch):
    refs = {m.ref for m in CATALOGUE}
    for mid in ("claude-opus-5-6", "claude-opus-5-5", "claude-sonnet-5-6", "claude-sonnet-5-5"):
        assert {f"claude-code/{mid}", f"anthropic/{mid}"} <= refs
    assert "claude-code/opus" in refs  # chats already on the alias keep working
    monkeypatch.setenv("ANTHROPIC_API_KEY", "k")
    assert default_model() == "anthropic/claude-opus-5-6"
    assert model_info("anthropic/claude-opus-5-6").price(llm.Usage(input=1_000_000, output=1_000_000)) == pytest.approx(24.0)


class _Status(Exception):
    def __init__(self, text, status_code):
        super().__init__(text)
        self.status_code = status_code


def _provider(monkeypatch, refuse):
    """The Anthropic provider on a stand-in SDK whose ``refuse(kwargs)`` returns an error to raise, or None."""
    sent: list[dict] = []

    class Stream:
        def __init__(self, kwargs):
            self.kwargs = kwargs

        async def __aenter__(self):
            sent.append(self.kwargs)
            if err := refuse(self.kwargs):
                raise err
            return self

        async def __aexit__(self, *_):
            return False

        async def __aiter__(self):
            yield types.SimpleNamespace(type="text", text="ok")

        async def get_final_message(self):
            return types.SimpleNamespace(stop_reason="end_turn", content=[],
                                         usage=types.SimpleNamespace(input_tokens=1, output_tokens=1))

    client = types.SimpleNamespace(messages=types.SimpleNamespace(stream=lambda **kw: Stream(kw)))
    sdk = types.SimpleNamespace(AsyncAnthropic=lambda api_key: client, APIStatusError=_Status,
                                RateLimitError=type("R", (Exception,), {}), APIConnectionError=type("C", (Exception,), {}))
    monkeypatch.setitem(sys.modules, "anthropic", sdk)
    from opentrain.kernel.engines.anthropic import AnthropicProvider

    return AnthropicProvider("k"), sent


def _ask(prov, session="s1"):
    async def go():
        req = llm.Request(model="claude-opus-5-6", system="s", messages=[], session=session)
        return [e.text async for e in prov.stream(req) if isinstance(e, llm.Delta)]

    return asyncio.run(go())


def test_a_chat_refused_over_changed_earlier_turns_goes_on_without_the_stale_thinking(monkeypatch):
    def refuse(kw):
        if "block_binding" not in kw["thinking"]:
            return _Status("messages.1.content.0: The block is bound to a different conversation", 400)

    prov, sent = _provider(monkeypatch, refuse)
    assert _ask(prov) == ["ok"] and len(sent) == 2
    assert sent[1]["thinking"]["block_binding"] == {"prefix_mismatch_behavior": "drop_block"}
    assert sent[1]["extra_headers"] == {"anthropic-beta": "thinking-binding-controls-2026-08-01"}
    assert _ask(prov) == ["ok"] and len(sent) == 3  # that chat is not refused again on every step
    _ask(prov, "s2")
    assert "block_binding" not in sent[3]["thinking"]  # another chat is asked as usual first


def test_any_other_400_is_not_retried(monkeypatch):
    prov, sent = _provider(monkeypatch, lambda kw: _Status("max_tokens: too large", 400))
    with pytest.raises(llm.ProviderError, match="max_tokens"):
        _ask(prov)
    assert len(sent) == 1
