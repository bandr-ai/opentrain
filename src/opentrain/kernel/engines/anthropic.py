"""The Anthropic Messages API through the official SDK, streamed.

Assistant turns are replayed with their native content blocks (thinking included, unchanged), so
preserved thinking and prompt caching keep working across steps.
"""

from __future__ import annotations

from collections.abc import AsyncIterator
from typing import Any

from opentrain.kernel.llm import Delta, Event, Finish, Native, ProviderError, Reasoning, Request, ToolCall, Usage


def _result_content(c: dict[str, Any]) -> Any:
    """A tool result's content: its text, and the picture when it is a ``read`` of an image (read from disk now)."""
    from opentrain.kernel import images

    text = c["output"] or "(no output)"
    img = images.payload({"image": {"path": c["image"]}}) if c.get("image") else None
    if not img:
        return text
    return [{"type": "text", "text": text},
            {"type": "image", "source": {"type": "base64", "media_type": img[0], "data": img[1]}}]


def _messages(req: Request) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for m in req.messages:
        if m["role"] == "assistant":
            native = m.get("native") or {}
            if native.get("provider") == "anthropic" and native.get("content"):
                content = native["content"]
            else:
                content = []
                for c in m["content"]:
                    if c["type"] == "text" and c["text"]:
                        content.append({"type": "text", "text": c["text"]})
                    elif c["type"] == "tool_call":
                        content.append({"type": "tool_use", "id": c["id"], "name": c["name"], "input": c["input"]})
            if content:
                out.append({"role": "assistant", "content": content})
        elif m["role"] == "tool":
            out.append({"role": "user", "content": [
                {"type": "tool_result", "tool_use_id": c["id"], "content": _result_content(c),
                 "is_error": bool(c.get("is_error"))} for c in m["content"]]})
        else:
            out.append({"role": "user", "content": [{"type": "text", "text": c["text"]} for c in m["content"]
                                                    if c.get("text")] or [{"type": "text", "text": "(empty)"}]})
    # Consecutive user turns (a tool result then a steering message) are merged: the API wants alternation.
    merged: list[dict[str, Any]] = []
    for m in out:
        if merged and merged[-1]["role"] == m["role"] == "user":
            merged[-1] = {"role": "user", "content": list(merged[-1]["content"]) + list(m["content"])}
        else:
            merged.append(m)
    # A cache breakpoint on the newest block: the whole history up to it is written to the cache, and the next
    # step (which only appends) reads it back instead of paying for it again. With the one on the system prompt
    # that is two of the four the API allows. The block is copied: the stored turn is never changed.
    if merged and merged[-1]["content"]:
        last = merged[-1]
        merged[-1] = {**last, "content": [*last["content"][:-1],
                                          {**last["content"][-1], "cache_control": {"type": "ephemeral"}}]}
    return merged


def _params(req: Request) -> dict[str, Any]:
    """The Messages API request for ``req``."""
    tools = [{"name": t.name, "description": t.description, "input_schema": t.schema,
              "eager_input_streaming": True} for t in req.tools]
    # tools -> the system prompt's shared part [breakpoint] -> its per-chat part -> the history [breakpoint]: the
    # tools and shared instructions are cached once for every chat (and subagent) with the same facts, and a
    # per-chat date or a step-limit note in the tail no longer rewrites them
    from opentrain.kernel.context import split_volatile

    shared, per_chat = split_volatile(req.system)
    system = [{"type": "text", "text": shared, "cache_control": {"type": "ephemeral"}}]
    if per_chat:
        system.append({"type": "text", "text": per_chat})
    kwargs: dict[str, Any] = {"model": req.model, "max_tokens": max(req.max_tokens, 16_000),
                              "system": system,
                              "messages": _messages(req)}
    if req.reasoning != "minimal":  # a request that asks for little thinking (a chat's summary) is sent without it
        kwargs["thinking"] = {"type": "adaptive", "display": "summarized"}
        if req.reasoning:
            kwargs["output_config"] = {"effort": req.reasoning}
    if tools:
        kwargs["tools"] = tools
        if req.tool_choice == "none":
            kwargs["tool_choice"] = {"type": "none"}
    return kwargs


# What the API says when a thinking block is sent back after the system prompt, the tools or an earlier message
# changed (a compaction, a tool that appeared). Newer models refuse such a request by default.
STALE_THINKING = "bound to a different conversation"


def _dropping_stale_thinking(kwargs: dict[str, Any]) -> dict[str, Any]:
    """The same request, with the API leaving out the thinking blocks that no longer match what is before them."""
    thinking = {**(kwargs.get("thinking") or {"type": "adaptive"}),
                "block_binding": {"prefix_mismatch_behavior": "drop_block"}}
    return {**kwargs, "thinking": thinking, "extra_headers": {"anthropic-beta": "thinking-binding-controls-2026-08-01"}}


class AnthropicProvider:
    id = "anthropic"
    kind = "step"

    def __init__(self, api_key: str):
        try:
            import anthropic
        except ImportError:
            raise ProviderError("the anthropic package is not installed: pip install 'opentrain-cli[anthropic]'") from None
        self._anthropic = anthropic
        self.client = anthropic.AsyncAnthropic(api_key=api_key)
        self.stale: set[str] = set()  # chats whose earlier thinking the API refused once

    async def stream(self, req: Request) -> AsyncIterator[Event]:
        kwargs = _params(req)
        if req.session not in self.stale:
            try:
                async for ev in self._stream(kwargs):
                    yield ev
                return
            except ProviderError as exc:  # refused before anything was streamed, so nothing is said twice
                if exc.status != 400 or STALE_THINKING not in str(exc):
                    raise
            if req.session:
                self.stale.add(req.session)
        async for ev in self._stream(_dropping_stale_thinking(kwargs)):
            yield ev

    async def _stream(self, kwargs: dict[str, Any]) -> AsyncIterator[Event]:
        a = self._anthropic
        try:
            async with self.client.messages.stream(**kwargs) as stream:
                async for ev in stream:
                    if ev.type == "text":
                        yield Delta(ev.text)
                    elif ev.type == "thinking":
                        yield Reasoning(ev.thinking)
                final = await stream.get_final_message()
        except a.RateLimitError as exc:
            raise ProviderError(str(exc), retryable=True, status=429) from None
        except a.APIStatusError as exc:
            raise ProviderError(str(exc), retryable=exc.status_code >= 500, status=exc.status_code) from None
        except a.APIConnectionError as exc:
            raise ProviderError(str(exc), retryable=True) from None
        if final.stop_reason == "refusal":
            yield Finish("error", "the model declined this request")
            return
        for b in final.content:
            if b.type == "tool_use":
                if final.stop_reason == "max_tokens":
                    continue  # a cut-off tool call is never run
                yield ToolCall(b.id, b.name, dict(b.input or {}))
        u = final.usage
        yield Usage(input=u.input_tokens or 0, output=u.output_tokens or 0,
                    cache_read=getattr(u, "cache_read_input_tokens", 0) or 0,
                    cache_write=getattr(u, "cache_creation_input_tokens", 0) or 0)
        yield Native({"provider": "anthropic", "content": [b.model_dump(exclude_none=True) for b in final.content]})
        yield Finish({"tool_use": "tool_calls", "max_tokens": "length"}.get(final.stop_reason or "", "stop"),
                     None if final.stop_reason != "max_tokens" else "output limit reached")
