"""Chat to tokens and back on Fireworks, with Fireworks' own cookbook renderers (``fireworks-training-cookbook``).

Runs on the SDK's Python 3.12 (see ``fireworks``), in the training worker and in the sampler, so a model is asked with
exactly the rendering it was trained on. The renderer writes tool specs, tool calls and tool results as the model's
own template does, trains the token each turn stops at, and reads tool calls back out of what the model samples.
"""

from __future__ import annotations

import json
import threading
import uuid
from typing import Any

from opentrain.recipes.backends.tinker import tool_names_by_call_id


def _text(content: Any) -> str:
    """OpenAI message content as text; a part that is not text is refused, not dropped."""
    if content is None or isinstance(content, str):
        return content or ""
    out = []
    for part in content:
        if isinstance(part, str):
            out.append(part)
        elif part.get("type") in ("text", "input_text"):
            out.append(part.get("text") or "")
        else:
            raise ValueError(f"only text is supported here, not {part.get('type')!r} content")
    return "".join(out)


def messages_for(messages: list[dict[str, Any]], *, training: bool = False) -> list[dict[str, Any]]:
    """OpenAI messages as the cookbook takes them. ``training``: OpenTrain's ``train: false`` (a turn that is context,
    never a target) becomes the cookbook's ``trainable``, set on every message once any has it."""
    names = tool_names_by_call_id(messages)
    masked = training and any(m.get("train", True) is False for m in messages)
    out = []
    for m in messages:
        role = "system" if m["role"] == "developer" else m["role"]
        msg: dict[str, Any] = {"role": role, "content": _text(m.get("content"))}
        if m.get("tool_calls"):
            msg["tool_calls"] = [
                {"id": c.get("id"), "type": "function", "function": {
                    "name": c["function"]["name"],
                    "arguments": a if isinstance(a := c["function"].get("arguments") or "{}", str) else json.dumps(a)}}
                for c in m["tool_calls"]]
        if role == "assistant" and isinstance(m.get("reasoning_content"), str) and m["reasoning_content"]:
            msg["reasoning_content"] = m["reasoning_content"]
        if role == "tool":
            msg["tool_call_id"] = m.get("tool_call_id") or ""
            if name := m.get("name") or names.get(msg["tool_call_id"]):
                msg["name"] = name
        if masked:
            msg["trainable"] = role == "assistant" and m.get("train", True) is not False
        out.append(msg)
    return out


class Chat:
    """One model's tokenizer and renderer. Safe to share between threads (a fast tokenizer is not, by itself)."""

    def __init__(self, tokenizer_name: str, renderer_name: str):
        from training.renderer import get_renderer
        from transformers import AutoTokenizer

        self.tokenizer = AutoTokenizer.from_pretrained(tokenizer_name)
        self.renderer = get_renderer(renderer_name, self.tokenizer)
        self.name = renderer_name
        self.stop = list(self.renderer.get_stop_sequences())
        self.stop_text = [s if isinstance(s, str) else self.tokenizer.decode([s], skip_special_tokens=False)
                          for s in self.stop]
        """What to ask a sampler to stop at: it refuses token ids. The answer then ends with the stop token, with its
        logprob (seen 2026-12-27 on both free models)."""
        self._lock = threading.Lock()

    def examples(self, row: dict[str, Any]) -> list[tuple[list[int], list[float]]]:
        """``(tokens, weights)`` per training example of a chat row, never cut: weight 1 on what the assistant wrote,
        each turn's stop token included. One example for most renderers; several where earlier turns render
        differently once later ones are added."""
        from training.utils.supervised import render_messages_to_datums

        with self._lock:
            got = render_messages_to_datums(messages_for(row["messages"], training=True), renderer=self.renderer,
                                            tools=row.get("tools") or None)
        return [([int(t) for t in d.token_ids], [float(w) for w in d.token_weights]) for d in got]

    def prompt(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]] | None = None) -> list[int]:
        """The tokens the model continues from."""
        from training.utils.supervised import build_tool_prefixed_messages

        with self._lock:
            conv = build_tool_prefixed_messages(messages_for(messages), renderer=self.renderer, tools=tools or None)
            return [int(t) for t in self.renderer.build_generation_prompt(conv).to_ints()]

    def whole(self, tokens: list[int], stopped: bool = True) -> list[int]:
        """A sampled answer with the stop token it ended at, put back if the API left it off: training on it without
        one would teach the model not to stop."""
        tokens = [int(t) for t in tokens]
        if stopped and self.stop and not (tokens and tokens[-1] in self.stop):
            tokens.append(self.stop[0])
        return tokens

    def answer(self, tokens: list[int], stopped: bool = True) -> dict[str, Any]:
        """What the model sampled, as an OpenAI assistant message. ``stopped``: it ended by itself, so a stop token
        the API left off is put back before parsing (without it the renderer reads the answer as cut short)."""
        tokens = self.whole(tokens, stopped)
        with self._lock:
            msg, _ = self.renderer.parse_response(tokens)
        content = msg.get("content") or ""
        thinking = ""
        if not isinstance(content, str):
            thinking = "".join(p.get("thinking") or "" for p in content if p.get("type") == "thinking")
            content = "".join(p.get("text") or "" for p in content if p.get("type") == "text")
        elif "</think>" in content:  # cut short after it stopped thinking: the renderer leaves the block in
            thinking, _, content = content.partition("</think>")
        # a call the renderer could not read stays visible as text, so the harness sees what the model wrote
        for bad in msg.get("unparsed_tool_calls") or []:
            content += str(getattr(bad, "raw_text", bad))
        out: dict[str, Any] = {"role": "assistant", "content": content.strip()}
        if thinking.strip():
            out["reasoning_content"] = thinking.removeprefix("<think>").strip()
        if msg.get("tool_calls"):
            out["tool_calls"] = [{"id": "call_" + uuid.uuid4().hex[:24], "type": "function",
                                  "function": {"name": c.function.name, "arguments": c.function.arguments}}
                                 for c in msg["tool_calls"]]
        return out
