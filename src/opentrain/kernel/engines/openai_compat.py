"""Any OpenAI-compatible chat-completions endpoint, streamed: OpenAI, OpenRouter, Together, Groq,
Fireworks, and local servers (Ollama, LM Studio, vLLM) — including a model OpenTrain trained and
serves (``opentrain model serve``)."""

from __future__ import annotations

import json
from collections.abc import AsyncIterator
from typing import Any

from opentrain.kernel.llm import Delta, Event, Finish, ProviderError, Reasoning, Request, ToolCall, Usage

RETRY = {408, 409, 429, 500, 502, 503, 504, 529}


def _pictures(content: list[dict[str, Any]]) -> dict[str, Any] | None:
    """The pictures that ``read`` returned in one tool turn, as a user message: chat completions takes images
    only from the user, never in a tool result. Read from disk now; ``None`` when there are none."""
    from opentrain.kernel import images

    parts: list[dict[str, Any]] = []
    for c in content:
        img = images.payload({"image": {"path": c["image"]}}) if c.get("image") else None
        if img:
            parts.append({"type": "image_url", "image_url": {"url": f"data:{img[0]};base64,{img[1]}"}})
    if not parts:
        return None
    return {"role": "user", "content": [{"type": "text", "text": "The image you opened with `read`:"}, *parts]}


def _messages(req: Request, pictures: bool = True) -> list[dict[str, Any]]:
    """The conversation as chat-completions messages. With ``pictures``, an image opened with ``read`` follows
    its tool result as a user message; without, the model gets the one-line description only."""
    out: list[dict[str, Any]] = [{"role": "system", "content": req.system}]
    for m in req.messages:
        if m["role"] == "assistant":
            text = "".join(c["text"] for c in m["content"] if c["type"] == "text")
            calls = [{"id": c["id"], "type": "function",
                      "function": {"name": c["name"], "arguments": json.dumps(c["input"])}}
                     for c in m["content"] if c["type"] == "tool_call"]
            msg: dict[str, Any] = {"role": "assistant", "content": text or None}
            if calls:
                msg["tool_calls"] = calls
            out.append(msg)
        elif m["role"] == "tool":
            for c in m["content"]:
                out.append({"role": "tool", "tool_call_id": c["id"], "content": c["output"] or "(no output)"})
            if pictures and (pic := _pictures(m["content"])):
                out.append(pic)
        else:
            out.append({"role": "user", "content": "\n".join(c.get("text", "") for c in m["content"])})
    return out


def _usage(u: dict[str, Any]) -> Usage:
    """A chat-completions ``usage`` object. Cached prompt tokens are reported inside ``prompt_tokens``
    (``prompt_tokens_details.cached_tokens``, or DeepSeek's ``prompt_cache_hit_tokens``): they are priced as
    cache reads, the rest as input."""
    cached = int(((u.get("prompt_tokens_details") or {}).get("cached_tokens")) or u.get("prompt_cache_hit_tokens") or 0)
    prompt = int(u.get("prompt_tokens", 0) or 0)
    return Usage(input=max(0, prompt - cached), output=u.get("completion_tokens", 0) or 0, cache_read=cached,
                 cost=u.get("cost"))


class OpenAICompatProvider:
    kind = "step"

    def __init__(self, id: str, base_url: str, api_key: str | None, headers: dict[str, str] | None = None):
        self.id, self.base_url, self.api_key = id, base_url.rstrip("/"), api_key
        self.blind: set[str] = set()
        """Models that refused an image: they get the description only from then on."""
        self.no_effort: set[str] = set()
        """Models that refused a reasoning-effort setting: it is left out for them from then on."""
        self.headers = {"Content-Type": "application/json", **(headers or {})}
        if api_key:
            self.headers["Authorization"] = f"Bearer {api_key}"

    def request(self, req: Request, pictures: bool = True) -> tuple[dict[str, Any], dict[str, str]]:
        """The body and headers for ``req``. The chat's id goes as ``user`` (and, on Fireworks, as the
        ``x-session-affinity`` header): providers that cache prompts route one user's requests to the same
        machine, so each step reads the conversation from that machine's cache."""
        body: dict[str, Any] = {"model": req.model, "stream": True,
                                "messages": _messages(req, pictures and req.model not in self.blind),
                                "max_tokens": req.max_tokens, "stream_options": {"include_usage": True}}
        if req.tools:
            body["tools"] = [{"type": "function", "function": {"name": t.name, "description": t.description,
                                                               "parameters": t.schema}} for t in req.tools]
            body["tool_choice"] = "none" if req.tool_choice == "none" else "auto"
        if req.reasoning and req.model not in self.no_effort:
            body["reasoning_effort"] = "low" if req.reasoning == "minimal" else req.reasoning
        headers = dict(self.headers)
        if req.session:
            body["user"] = req.session
            if self.id == "fireworks":
                headers["x-session-affinity"] = req.session
        return body, headers

    async def stream(self, req: Request) -> AsyncIterator[Event]:
        import aiohttp

        body, headers = self.request(req)
        sent = any(isinstance(m.get("content"), list) for m in body["messages"])
        calls: dict[int, dict[str, Any]] = {}
        finish, usage = "stop", Usage()
        timeout = aiohttp.ClientTimeout(total=None, sock_connect=30, sock_read=600)
        try:
            async with aiohttp.ClientSession(timeout=timeout) as s:
                r = await s.post(f"{self.base_url}/chat/completions", json=body, headers=headers)
                if sent and r.status in (400, 404, 415, 422):
                    # A text-only model refuses an image: send again with the description only.
                    r.release()
                    self.blind.add(req.model)
                    body, headers = self.request(req, pictures=False)
                    r = await s.post(f"{self.base_url}/chat/completions", json=body, headers=headers)
                if "reasoning_effort" in body and r.status in (400, 422):
                    # Only an error that names the setting means the model takes none: send again without it and
                    # remember. Any other 400 (too long a context, a bad message) is surfaced as it is.
                    text = (await r.text())[:500]
                    r.release()
                    if "reasoning" not in text.lower():
                        raise ProviderError(f"{self.id} HTTP {r.status}: {text}", retryable=r.status in RETRY,
                                            status=r.status)
                    self.no_effort.add(req.model)
                    body, headers = self.request(req, pictures=req.model not in self.blind)
                    r = await s.post(f"{self.base_url}/chat/completions", json=body, headers=headers)
                async with r:
                    if r.status >= 400:
                        text = (await r.text())[:500]
                        raise ProviderError(f"{self.id} HTTP {r.status}: {text}", retryable=r.status in RETRY,
                                            status=r.status)
                    async for raw in r.content:
                        line = raw.decode("utf-8", "replace").strip()
                        if not line.startswith("data:"):
                            continue
                        data = line[5:].strip()
                        if data == "[DONE]":
                            break
                        try:
                            chunk = json.loads(data)
                        except ValueError:
                            continue
                        if chunk.get("usage"):
                            usage = _usage(chunk["usage"])
                        for ch in chunk.get("choices") or []:
                            d = ch.get("delta") or {}
                            if d.get("reasoning_content") or d.get("reasoning"):
                                yield Reasoning(d.get("reasoning_content") or d.get("reasoning"))
                            if d.get("content"):
                                yield Delta(d["content"])
                            for tc in d.get("tool_calls") or []:
                                slot = calls.setdefault(tc.get("index", 0), {"id": "", "name": "", "args": ""})
                                slot["id"] = tc.get("id") or slot["id"]
                                fn = tc.get("function") or {}
                                slot["name"] = fn.get("name") or slot["name"]
                                slot["args"] += fn.get("arguments") or ""
                            if ch.get("finish_reason"):
                                finish = ch["finish_reason"]
        except aiohttp.ClientError as exc:
            raise ProviderError(f"{self.id}: {exc}", retryable=True) from None
        for i in sorted(calls):
            c = calls[i]
            try:
                args = json.loads(c["args"] or "{}")
            except ValueError:
                args = {"_invalid_json": c["args"]}
            yield ToolCall(c["id"] or f"call_{i}", c["name"], args if isinstance(args, dict) else {"value": args})
        yield usage
        yield Finish({"tool_calls": "tool_calls", "length": "length"}.get(finish, "stop"))

    async def list_models(self) -> list[str]:
        import aiohttp

        async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=15)) as s:
            async with s.get(f"{self.base_url}/models", headers=self.headers) as r:
                if r.status >= 400:
                    return []
                data = await r.json()
        return sorted(m["id"] for m in data.get("data", []) if isinstance(m, dict) and m.get("id"))
