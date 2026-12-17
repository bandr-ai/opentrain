"""Price-weighted token report for the agent's own model, per chat and per request, from real sessions.

OpenTrain's chats on the Claude Code engine record one message per turn; the per-request usage lives in
Claude Code's own transcripts (``~/.claude/projects/*/<claude_session>.jsonl``). This reads both: the
projects' stores for which Claude Code sessions are OpenTrain chats, the transcripts for every request.

    python scripts/token_report.py                      # every project under ~/.opentrain
    python scripts/token_report.py --since 2026-12-16   # only chats with requests after a date (an A/B arm)
    python scripts/token_report.py --json out.json      # the numbers, for comparing two runs

What it reports:
- cost by billing type (output, uncached input, cache read, cache write by TTL), priced per model;
- cache writes by cause: the first request of a chat, a full miss after the TTL ran out, a full miss
  inside the TTL (a prefix that changed: a bug), and the ordinary new tail;
- context size per request, requests per chat and per turn;
- per tool action: share of chats that call it, calls, error rate, result size, results cut by the clip;
- the static prefix (system prompt and tool schemas) from the transcripts' request shapes.

Prices are $ per million tokens (Anthropic, 2026-12): input, output, cache read, 5-minute write, 1-hour write.
"""

from __future__ import annotations

import argparse
import collections
import datetime as dt
import glob
import json
import sqlite3
import statistics
from pathlib import Path

PRICES = {
    "claude-opus-5-5": (4.0, 20.0, 0.20, 5.0, 8.0),
    "claude-sonnet-5-5": (2.0, 10.0, 0.10, 2.5, 4.0),
    "claude-haiku-5-5": (0.10, 0.50, 0.01, 0.125, 0.20),
    "claude-fable-5-2": (8.0, 40.0, 0.20, 10.0, 16.0),
}
TTL_1H = 3600


def _ts(s: str) -> float:
    return dt.datetime.fromisoformat(s.replace("Z", "+00:00")).timestamp()


def chats(home: Path) -> dict[str, str]:
    """Claude Code session id -> OpenTrain project store, for every chat that ran on the Claude Code engine."""
    out: dict[str, str] = {}
    for db in glob.glob(str(home / "**" / "opentrain.db"), recursive=True):
        try:
            rows = sqlite3.connect(f"file:{db}?mode=ro", uri=True).execute(
                "select data from object where kind='session'").fetchall()
        except sqlite3.Error:
            continue
        for (data,) in rows:
            cs = (json.loads(data).get("metadata") or {}).get("claude_session")
            if cs:
                out.setdefault(cs, db)
    return out


def transcript(cs: str) -> Path | None:
    hits = glob.glob(str(Path.home() / ".claude" / "projects" / "*" / f"{cs}.jsonl"))
    return Path(hits[0]) if hits else None


def price(model: str, u: dict) -> dict[str, float]:
    i, o, r, w5, w1 = PRICES.get(model, PRICES["claude-opus-5-5"])
    cc = u.get("cache_creation") or {}
    w1t = cc.get("ephemeral_1h_input_tokens", 0) or 0
    w5t = max(0, (u.get("cache_creation_input_tokens", 0) or 0) - w1t)
    return {"uncached": (u.get("input_tokens", 0) or 0) * i / 1e6, "output": (u.get("output_tokens", 0) or 0) * o / 1e6,
            "cache_read": (u.get("cache_read_input_tokens", 0) or 0) * r / 1e6,
            "cache_write": (w5t * w5 + w1t * w1) / 1e6}


def report(files: list[Path], since: float | None = None) -> dict:
    cost = collections.Counter()
    tokens = collections.Counter()
    writes, writes_n = collections.Counter(), collections.Counter()
    tools: dict[str, collections.Counter] = collections.defaultdict(collections.Counter)
    tool_chats: dict[str, set] = collections.defaultdict(set)
    contexts, per_chat, prefix = [], [], {}
    n_chats = 0
    for f in files:
        lines = [json.loads(x) for x in f.open()]
        if since and not any(d.get("timestamp") and _ts(d["timestamp"]) >= since for d in lines):
            continue
        n_chats += 1
        seen, names, prev_t, prev_model, chat_cost, nreq = set(), {}, None, None, 0.0, 0
        for d in lines:
            t = d.get("type")
            if t == "api-request-shape":
                s = d.get("shape") or {}
                prefix[d.get("shapeHash")] = (sum(len(b.get("text", "")) for b in s.get("system", [])),
                                              sum(len(json.dumps(x)) for x in s.get("tools", [])), len(s.get("tools", [])))
            elif t == "assistant":
                m = d["message"]
                for b in m.get("content", []):
                    if b.get("type") == "tool_use":
                        names[b["id"]] = (b["name"].replace("mcp__opentrain__", ""),
                                          str((b.get("input") or {}).get("action", "")))
                if m["id"] in seen:
                    continue
                seen.add(m["id"])
                u = m.get("usage") or {}
                model = m.get("model") or "?"
                if model.startswith("<"):
                    continue
                nreq += 1
                c = price(model, u)
                cost.update(c)
                chat_cost += sum(c.values())
                for k in ("input_tokens", "output_tokens", "cache_read_input_tokens", "cache_creation_input_tokens"):
                    tokens[k] += u.get(k, 0) or 0
                w = u.get("cache_creation_input_tokens", 0) or 0
                ctx = w + (u.get("cache_read_input_tokens", 0) or 0) + (u.get("input_tokens", 0) or 0)
                contexts.append(ctx)
                now = _ts(d["timestamp"])
                if prev_t is None:
                    why = "first request of a chat"
                elif model != prev_model:
                    why = "model switch"
                elif ctx > 5000 and (u.get("cache_read_input_tokens", 0) or 0) < 0.1 * ctx:  # almost nothing read back
                    why = "full miss after the TTL" if now - prev_t > TTL_1H else "full miss inside the TTL (prefix changed)"
                else:
                    why = "new tail (incremental)"
                writes[why] += c["cache_write"]
                writes_n[why] += 1
                prev_t, prev_model = now, model
            elif t == "user" and isinstance(d["message"]["content"], list):
                for b in d["message"]["content"]:
                    if b.get("type") != "tool_result":
                        continue
                    name, action = names.get(b.get("tool_use_id"), ("?", ""))
                    body = b.get("content")
                    text = body if isinstance(body, str) else "".join(x.get("text", "") for x in body or []
                                                                     if isinstance(x, dict))
                    key = f"{name} {action}".strip()
                    tools[key]["calls"] += 1
                    tools[key]["chars"] += len(text)
                    tools[key]["errors"] += bool(b.get("is_error"))
                    tools[key]["clipped"] += "characters cut]" in text or "characters not shown here" in text
                    tool_chats[name].add(f.name)
        per_chat.append((nreq, chat_cost))
    total = sum(cost.values())
    inp = tokens["cache_read_input_tokens"] + tokens["cache_creation_input_tokens"] + tokens["input_tokens"]
    by_tool = {}
    for key, c in tools.items():
        by_tool[key] = {**c, "error_rate": round(c["errors"] / c["calls"], 3), "avg_chars": c["chars"] // c["calls"],
                        "chat_share": round(len(tool_chats[key.split()[0]]) / max(n_chats, 1), 3)}
    return {
        "chats": n_chats, "requests": sum(n for n, _ in per_chat),
        "cost_usd": {k: round(v, 2) for k, v in cost.items()}, "total_usd": round(total, 2),
        "cost_per_chat_usd": round(total / max(n_chats, 1), 3),
        "requests_per_chat_median": statistics.median([n for n, _ in per_chat]) if per_chat else 0,
        "tokens": dict(tokens), "cache_hit_rate": round(tokens["cache_read_input_tokens"] / max(inp, 1), 4),
        "context_tokens": {"mean": round(statistics.mean(contexts)) if contexts else 0,
                           "p50": round(statistics.median(contexts)) if contexts else 0,
                           "max": max(contexts, default=0)},
        "cache_writes_by_cause": {k: {"usd": round(v, 2), "requests": writes_n[k]} for k, v in writes.most_common()},
        "static_prefix_chars": sorted(prefix.values())[-1] if prefix else None,
        "tools": dict(sorted(by_tool.items(), key=lambda kv: -kv[1]["chars"])),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--home", default=str(Path.home() / ".opentrain"), help="where the project stores are")
    ap.add_argument("--since", help="only chats with a request on or after this date (YYYY-MM-DD)")
    ap.add_argument("--json", help="write the full report here")
    a = ap.parse_args()
    files = [p for cs in chats(Path(a.home)) if (p := transcript(cs))]
    since = _ts(a.since + "T00:00:00Z") if a.since else None
    r = report(files, since)
    if a.json:
        Path(a.json).write_text(json.dumps(r, indent=1))
    print(f"{r['chats']} chats, {r['requests']} requests, ${r['total_usd']} (${r['cost_per_chat_usd']} per chat)")
    print("by billing type:", r["cost_usd"])
    print(f"cache hit rate {r['cache_hit_rate']:.1%}; context per request {r['context_tokens']}")
    print("cache writes by cause:")
    for k, v in r["cache_writes_by_cause"].items():
        print(f"  {k:44s} {v['requests']:5d} requests  ${v['usd']:.2f}")
    print("largest tool results (calls, errors, avg chars, clipped, share of chats):")
    for k, v in list(r["tools"].items())[:15]:
        print(f"  {k:32s} {v['calls']:5d} {v['errors']:4d} {v['avg_chars']:7d} {v['clipped']:3d} {v['chat_share']:.0%}")


if __name__ == "__main__":
    main()
