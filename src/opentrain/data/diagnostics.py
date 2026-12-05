"""Local, deterministic training-data checks, with examples for human review."""
from __future__ import annotations

import hashlib
import json
import math
import statistics
from collections import Counter
from typing import Any


def report(rows: list[dict[str, Any]]) -> dict[str, Any]:
    turns, endings, sources = [], Counter(), Counter()
    tags = Counter()
    trained = masked = invented = 0
    for row in rows:
        meta = row.get("meta") or {}
        sources[meta.get("source", "attempts")] += 1
        tags.update(r.get("tag", "unknown") for r in meta.get("requests", []))
        assistants = [m for m in row["messages"] if m["role"] == "assistant"]
        turns.append(len(assistants))
        trained += sum(m.get("train", True) for m in assistants)
        masked += sum(not m.get("train", True) for m in assistants)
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
