"""Local, deterministic training-data checks, with examples for human review."""
from __future__ import annotations

import hashlib
import json
import math
import statistics
from collections import Counter
from typing import Any

MIN_EXAMPLES = 30
"""Fewer coding examples than this teach a format, not the work: training refuses (overridable with a reason)."""
MIN_VERIFIED_SHARE = 0.6
"""At least this share of coding examples must end in a verified edit, or training refuses (overridable)."""
REQUEST_MAX_TOKENS = 32768
"""Longest one-request example trained (capped at the model's context); a longer request is left out."""
SESSION_MAX_SHARE = 0.5
"""Most of the examples, and of the loss tokens, the person's own requests may be when there are teacher passes
(``cap_sessions``); recipe ``traces.max_share`` changes it."""


def _is_edit(fn: dict[str, Any]) -> bool:
    from opentrain.recipes.data.traces_sft import is_edit

    return is_edit(fn)


def _calls(row: dict[str, Any]) -> list[dict[str, Any]]:
    """The calls of an example's trained turns (context, such as a follow-up's earlier requests, is not its work)."""
    return [c.get("function") or {} for m in row.get("messages") or []
            if m.get("role") == "assistant" and m.get("train", True) is not False for c in m.get("tool_calls") or []]


def verified_edit(row: dict[str, Any]) -> bool:
    """Whether an example ends in an edit that was checked: it edits a file, and either it says so itself
    (``verified: true`` on the row or its meta: a teacher's pass, a request whose checks passed or that was
    committed) or it is a verified pass on a training task (``source`` attempts, the build's own)."""
    if not any(_is_edit(fn) for fn in _calls(row)):
        return False
    meta = row.get("meta") or {}
    return row.get("verified") is True or meta.get("verified") is True or meta.get("source", "attempts") == "attempts"


def _approx_tokens(value: Any) -> int:
    return len(value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)) // 4


def loss_split(row: dict[str, Any]) -> Counter:
    """Approximate loss tokens of one example (its trained assistant turns), on edits, other tool calls and talk."""
    loss: Counter = Counter()
    for m in row.get("messages") or []:
        if m.get("role") != "assistant" or m.get("train", True) is False:
            continue
        content = m.get("content")
        loss["talk"] += _approx_tokens(content if isinstance(content, str) else
                                       "".join(p.get("text", "") for p in content or [] if isinstance(p, dict)))
        for c in m.get("tool_calls") or []:
            fn = c.get("function") or {}
            loss["edit" if _is_edit(fn) else "tool"] += _approx_tokens(fn.get("arguments") or "")
    return loss


def cap_sessions(rows: list[tuple[str, dict[str, Any]]], share: float = SESSION_MAX_SHARE
                 ) -> tuple[list[tuple[str, dict[str, Any]]], int]:
    """At most ``share`` of the examples and of the loss tokens from the person's requests (source ``traces``),
    when the set has teacher passes (source ``attempts``) to mix with: the student is scored on single tasks
    worked alone, which is what the teacher's passes look like. Requests ending in a verified edit are kept
    first, then in the order given (best first). With no teacher passes nothing is capped (the data check still
    applies). Returns the rows kept, in their order, and how many requests were left out."""
    if share >= 1 or not any(src == "attempts" for src, _ in rows):
        return rows, 0
    ratio = share / (1 - share)
    others = [ex for src, ex in rows if src != "traces"]
    max_n = ratio * len(others)
    max_loss = ratio * sum(sum(loss_split(ex).values()) for ex in others)
    sessions = [(i, ex) for i, (src, ex) in enumerate(rows) if src == "traces"]
    sessions.sort(key=lambda p: not verified_edit(p[1]))
    taken: set[int] = set()
    n = loss = 0
    for i, ex in sessions:
        cost = sum(loss_split(ex).values())
        if n + 1 <= max_n and loss + cost <= max_loss:
            taken.add(i)
            n, loss = n + 1, loss + cost
    out = [r for i, r in enumerate(rows) if r[0] != "traces" or i in taken]
    return out, len(sessions) - len(taken)


def report(rows: list[dict[str, Any]], max_tokens: int = REQUEST_MAX_TOKENS) -> dict[str, Any]:
    turns, endings, sources = [], Counter(), Counter()
    loss = Counter()
    groups = Counter()
    verified = windowed = 0
    tags = Counter()
    trained = masked = invented = follow_ups = 0
    mix: dict[str, dict[str, int]] = {}
    for row in rows:
        meta = row.get("meta") or {}
        src = meta.get("source", "attempts")
        sources[src] += 1
        groups["session" if src == "traces" else "teacher" if src == "teacher" else "other"] += 1
        verified += verified_edit(row)
        windowed += _approx_tokens(row.get("messages") or []) > max_tokens
        tags.update(r.get("tag", "unknown") for r in meta.get("requests", []))
        assistants = [m for m in row["messages"] if m["role"] == "assistant"]
        turns.append(len(assistants))
        trained += sum(m.get("train", True) for m in assistants)
        masked += sum(not m.get("train", True) for m in assistants)
        split = loss_split(row)
        loss.update(split)
        mix.setdefault(src, {"examples": 0, "loss_tokens": 0})
        mix[src]["examples"] += 1
        mix[src]["loss_tokens"] += sum(split.values())
        follow_ups += bool(meta.get("follows"))
        last = row["messages"][-1]
        endings["tool result" if last["role"] == "tool" else "assistant reply" if last["role"] == "assistant"
                else "user interruption"] += 1
        invented += bool(row.get("invented_ending") or meta.get("invented_ending"))
    return {"examples": len(rows), "sessions": len({r.get("meta", {}).get("trace") for r in rows
                                                    if r.get("meta", {}).get("kind") == "session"}),
            "assistant_turns_median": statistics.median(turns) if turns else 0,
            "assistant_turns_p90": sorted(turns)[max(0, math.ceil(.9 * len(turns)) - 1)] if turns else 0,
            "trained_assistant_messages": trained, "masked_assistant_messages": masked,
            "source_shares": {s: n / len(rows) for s, n in sources.items()} if rows else {},
            "verified_edits": verified, "verified_edit_share": round(verified / len(rows), 3) if rows else 0,
            "loss_tokens_approx": {k: loss.get(k, 0) for k in ("edit", "tool", "talk")},
            "source_groups": {k: groups.get(k, 0) for k in ("session", "teacher", "other")},
            "mix": mix, "follow_ups": follow_ups,
            "windowed": windowed, "window_tokens": max_tokens,
            "request_tags": dict(tags), "endings": dict(endings), "sources": dict(sources), "invented_endings": invented,
            "review_examples": rows[:3], "loss_weighting": "per-token, normalized across each batch"}


def validation_split(rows: list[dict[str, Any]], fraction: float = .05, seed: int = 0):
    """Split by session identity before windowing, keeping all parts of a session on one side."""
    if not 0 <= fraction < 1:
        raise ValueError("validation_fraction must be between 0 and 1")
    def key(row):
        return row.get("meta", {}).get("trace") or hashlib.sha256(
            json.dumps(row["messages"], sort_keys=True).encode()).hexdigest()
    keys = sorted({key(r) for r in rows}, key=lambda k: hashlib.sha256(f"{seed}:{k}".encode()).hexdigest())
    n = min(len(keys) - 1, max(1, round(len(keys) * fraction))) if fraction and len(keys) >= 2 else 0
    held = set(keys[:n])
    return [r for r in rows if key(r) not in held], [r for r in rows if key(r) in held]


def check(diagnostics: dict[str, Any], override: str | None = None) -> str | None:
    """Why this coding training set should not be trained on, for the agent, or None. Too few examples
    (``MIN_EXAMPLES``), or too few ending in a verified edit (``MIN_VERIFIED_SHARE``): the model would learn to
    talk and stop, not to edit and check. ``override``: the reason to train anyway (recorded with the job)."""
    n = int(diagnostics.get("examples") or 0)
    share = float(diagnostics.get("verified_edit_share") or 0)
    problems = []
    if n < MIN_EXAMPLES:
        problems.append(f"only {n} examples (at least {MIN_EXAMPLES} are needed)")
    if share < MIN_VERIFIED_SHARE:
        problems.append(f"only {share:.0%} of examples end in a verified edit (an edit whose checks passed, a "
                        f"commit, or a teacher's verified pass; at least {MIN_VERIFIED_SHARE:.0%} are needed)")
    if not problems or (override and override.strip()):
        return None
    return ("The training set fails the data check: " + "; ".join(problems) + ". Nothing was started and nothing "
            "was spent. Add verified work and run `run build` again: teacher passes on training tasks (sample with "
            "a teacher, then build), or more of the person's requests that edited code and passed their checks "
            "(import more traces). To train on this set anyway, pass override_data_check with the reason "
            "(it is recorded with the job).")
