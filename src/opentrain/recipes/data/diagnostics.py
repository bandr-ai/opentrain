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
"""Longest one-request example trained whole (capped at the model's context); a longer one is windowed."""
def _is_edit(fn: dict[str, Any]) -> bool:
    from opentrain.recipes.data.traces_sft import is_edit

    return is_edit(fn)


def _calls(row: dict[str, Any]) -> list[dict[str, Any]]:
    return [c.get("function") or {} for m in row.get("messages") or [] if m.get("role") == "assistant"
            for c in m.get("tool_calls") or []]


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


def report(rows: list[dict[str, Any]], max_tokens: int = REQUEST_MAX_TOKENS) -> dict[str, Any]:
    turns, endings, sources = [], Counter(), Counter()
    loss = Counter()
    groups = Counter()
    verified = windowed = 0
    tags = Counter()
    trained = masked = invented = 0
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
        for m in assistants:
            if m.get("train", True) is False:
                continue
            content = m.get("content")
            loss["talk"] += _approx_tokens(content if isinstance(content, str) else
                                           "".join(p.get("text", "") for p in content or [] if isinstance(p, dict)))
            for c in m.get("tool_calls") or []:
                fn = c.get("function") or {}
                loss["edit" if _is_edit(fn) else "tool"] += _approx_tokens(fn.get("arguments") or "")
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
