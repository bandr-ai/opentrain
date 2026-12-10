"""Data recipes as objects: what goes into a training set, as steps that each say what they dropped and why.

    {"filters": ["dedup", "decontaminate", "drop_tool_loops", "max_turns:60", "max_chars:150000"],
     "mix": {"attempts": 0.5, "traces": 0.4, "public": 0.1}, "seed": 0}

Examples arrive labelled by source (``attempts``: verified passes on training tasks; ``traces``: the person's
own sessions; ``public``: public trajectories). Filters run in order; the mix then samples each source to
its weight (never above what a source has). The manifest records counts after every step and a hash of
the recipe, so two runs can be compared by what their data actually was, and one change at a time.
"""

from __future__ import annotations

import hashlib
import json
import random
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

DEFAULT_FILTERS = ["dedup", "decontaminate", "drop_tool_loops", "max_turns:80", "in_repo", "edits_only", "ended_well"]
SOURCES = ("attempts", "traces", "public")


@dataclass
class DataRecipe:
    filters: list[str] = field(default_factory=lambda: list(DEFAULT_FILTERS))
    mix: dict[str, float] | None = None
    seed: int = 0
    traces: dict[str, Any] = field(default_factory=dict)
    """Which of the person's trace examples come in, by quality score (``traces.quality``): ``min_score``
    (default 0.5) and ``top`` (keep only the best N). Examples the person chose in the Data tab always come in."""

    @classmethod
    def parse(cls, d: dict[str, Any] | None) -> DataRecipe:
        d = d or {}
        if d.get("preset") is not None:  # a proven recipe by name; any other key given changes that part of it
            name = str(d["preset"])
            if name not in PRESETS:
                raise ValueError(f"unknown data recipe {name!r}; proven ones: {', '.join(PRESETS)}")
            d = {**PRESETS[name]["recipe"], **{k: v for k, v in d.items() if k != "preset"}}
        tr = d.get("traces") or {}
        if not isinstance(tr, dict) or set(tr) - {"min_score", "top", "max_chat_fraction"}:
            raise ValueError("traces takes {min_score: 0..1, top: N, max_chat_fraction: 0..1}")
        traces: dict[str, Any] = {}
        if tr.get("min_score") is not None:
            ms = float(tr["min_score"])
            if not 0 <= ms <= 1:
                raise ValueError("traces.min_score is between 0 and 1")
            traces["min_score"] = ms
        if tr.get("top") is not None:
            if int(tr["top"]) < 1:
                raise ValueError("traces.top is at least 1")
            traces["top"] = int(tr["top"])
        if tr.get("max_chat_fraction") is not None:
            cap = float(tr["max_chat_fraction"])
            if not 0 <= cap <= 1:
                raise ValueError("traces.max_chat_fraction is between 0 and 1")
            traces["max_chat_fraction"] = cap
        filters = d.get("filters", list(DEFAULT_FILTERS))
        for f in filters:
            name = str(f).split(":", 1)[0]
            if name not in FILTERS:
                raise ValueError(f"unknown filter {name!r}; known: {', '.join(FILTERS)}")
        mix = d.get("mix")
        if mix is not None:
            bad = [k for k in mix if k not in SOURCES]
            if bad or any(float(v) < 0 for v in mix.values()) or not any(float(v) > 0 for v in mix.values()):
                raise ValueError(f"mix weights are non-negative, for {', '.join(SOURCES)}, and not all zero")
            mix = {k: float(v) for k, v in mix.items()}
        return cls(filters=[str(f) for f in filters], mix=mix, seed=int(d.get("seed", 0)), traces=traces)

    def hash(self) -> str:
        body = {"filters": self.filters, "mix": self.mix, "seed": self.seed}
        if self.traces:  # only when set, so recipes written before this field keep their hash
            body["traces"] = self.traces
        body = json.dumps(body, sort_keys=True)
        return hashlib.sha256(body.encode()).hexdigest()[:12]


PRESETS: dict[str, dict[str, Any]] = {
    "cleaned": {
        "name": "Your sessions, cleaned",
        "what": "Your own coding sessions and verified passes, with duplicates, anything close to a sealed task, "
                "tool loops and turns that change no file taken out.",
        "proven": "Deduplication and decontamination are standard practice (Lee et al., 2022).",
        "recipe": {"filters": list(DEFAULT_FILTERS)},
    },
    "passes_only": {
        "name": "Verified passes only",
        "what": "Only answers that passed their task's tests: nothing unverified is trained on.",
        "proven": "Training on a model's own checked answers: STaR (Zelikman et al., 2022), RFT (Yuan et al., 2023).",
        "recipe": {"filters": list(DEFAULT_FILTERS), "mix": {"attempts": 1, "traces": 0, "public": 0}},
    },
    "best_sessions": {
        "name": "Fewer, better sessions",
        "what": "Only your 200 best sessions by quality score, cleaned the same way.",
        "proven": "A small set of high-quality examples can beat a large noisy one: LIMA (Zhou et al., 2023).",
        "recipe": {"filters": list(DEFAULT_FILTERS), "traces": {"top": 200}},
    },
    "with_public": {
        "name": "Yours, plus public coding runs",
        "what": "Half verified passes, 40% your sessions, 10% public coding-agent runs, cleaned the same way.",
        "proven": "Public agent trajectories improve coding agents: SWE-Gym (Pan et al., 2024).",
        "recipe": {"filters": list(DEFAULT_FILTERS), "mix": {"attempts": 0.5, "traces": 0.4, "public": 0.1}},
    },
}
"""Proven data recipes, each built only from the filters, sources and mix above, with where it is proven."""


def preset_of(recipe_hash: str | None) -> str | None:
    """Which preset a built training set followed, by the recipe hash its manifest recorded."""
    if not recipe_hash:
        return None
    return next((k for k, p in PRESETS.items() if DataRecipe.parse(p["recipe"]).hash() == recipe_hash), None)


# ---------------------------------------------------------------- filters: (rows, arg, ctx) -> (kept, why)

Row = tuple[str, dict[str, Any]]  # (source, example)


def _text(ex: dict[str, Any]) -> str:
    out = []
    for m in ex.get("messages") or []:
        if m.get("role") == "system":
            continue
        c = m.get("content")
        out.append(c if isinstance(c, str) else "".join(p.get("text", "") for p in c or [] if isinstance(p, dict)))
        for call in m.get("tool_calls") or []:
            out.append(call.get("function", {}).get("arguments") or "")
    return "\n".join(out)


def _user(ex: dict[str, Any]) -> str:
    for m in ex.get("messages") or []:
        if m.get("role") == "user":
            c = m.get("content")
            return c if isinstance(c, str) else "".join(p.get("text", "") for p in c or [] if isinstance(p, dict))
    return ""


def dedup(rows: list[Row], arg: str | None, ctx: dict[str, Any]) -> tuple[list[Row], str]:
    seen, out = set(), []
    for src, ex in rows:
        h = hashlib.sha256(_text(ex).encode()).hexdigest()
        if h not in seen:
            seen.add(h)
            out.append((src, ex))
    return out, "exact duplicates"


def decontaminate(rows: list[Row], arg: str | None, ctx: dict[str, Any]) -> tuple[list[Row], str]:
    """No example whose request repeats a sealed task's instruction (6-word overlap), whatever its source."""
    from opentrain.recipes.research import leaks

    sealed = ctx.get("sealed_texts") or []
    if not sealed:
        return rows, "repeats a sealed task"
    return [(s, ex) for s, ex in rows if not leaks([_user({"messages": [m]})[:4000] for m in ex.get("messages", [])
                                         if m.get("role") == "user"], sealed)], "repeats a sealed task"


def drop_tool_loops(rows: list[Row], arg: str | None, ctx: dict[str, Any]) -> tuple[list[Row], str]:
    """The same call with the same result three times or more teaches the model to loop."""
    limit = int(arg or 3)

    def loops(ex: dict[str, Any]) -> bool:
        msgs = ex.get("messages") or []
        results = {m.get("tool_call_id"): m.get("content") for m in msgs if m.get("role") == "tool"}
        counts: dict[str, int] = {}
        for m in msgs:
            for c in m.get("tool_calls") or []:
                fn = c.get("function") or {}
                key = f"{fn.get('name')}|{fn.get('arguments')}|{results.get(c.get('id'))}"
                counts[key] = counts.get(key, 0) + 1
                if counts[key] >= limit:
                    if (ex.get("meta") or {}).get("kind") == "session":
                        m["train"] = False
                    else:
                        return True
        return False

    return [(s, ex) for s, ex in rows if not loops(ex)], f"a call repeated {limit}+ times with the same result"


def max_turns(rows: list[Row], arg: str | None, ctx: dict[str, Any]) -> tuple[list[Row], str]:
    n = int(arg or 80)
    keep = [(s, ex) for s, ex in rows if (ex.get("meta") or {}).get("kind") == "session" or
            sum(m.get("role") == "assistant" for m in ex.get("messages") or []) <= n]
    return keep, f"more than {n} model turns"


def max_chars(rows: list[Row], arg: str | None, ctx: dict[str, Any]) -> tuple[list[Row], str]:
    """A rough context cap (about 4 characters a token): examples longer than the model can train on."""
    n = int(arg or 150_000)
    return [(s, ex) for s, ex in rows if (ex.get("meta") or {}).get("kind") == "session" or
            len(json.dumps(ex.get("messages"))) <= n], f"longer than {n} characters"


def edits_only(rows: list[Row], arg: str | None, ctx: dict[str, Any]) -> tuple[list[Row], str]:
    """Coding work only. A request-level example is kept when it changes a file. A whole session is kept
    when any of its requests changes a file, and then only those requests are trained on: the others (a
    question, a status check, "what's my wifi password") stay in as context the model reads, never as
    turns it learns to produce."""
    names = {"edit", "write", "edit_file", "write_file"}
    keep: list[Row] = []
    for s, ex in rows:
        meta = ex.get("meta") or {}
        spans = meta.get("requests") or []
        if meta.get("kind") == "session" and spans:
            if not all("edits" in r for r in spans):
                keep.append((s, ex))  # a session recorded without per-request edits: nothing to decide on
                continue
            if not any(r["edits"] for r in spans):
                continue
            msgs = ex.get("messages") or []
            for r in spans:
                if not r["edits"]:
                    for m in msgs[r.get("start", 0):r.get("end", 0)]:
                        if m.get("role") == "assistant":
                            m["train"] = False
            keep.append((s, ex))
        elif meta.get("edits") or any(c.get("function", {}).get("name") in names
                                      for m in ex.get("messages") or [] for c in m.get("tool_calls") or []):
            keep.append((s, ex))
    return keep, "changes no file"


def in_repo(rows: list[Row], arg: str | None, ctx: dict[str, Any]) -> tuple[list[Row], str]:
    """Coding inside a repository only. A trace that worked in no git repository (Mac housekeeping, ops on
    a server, a chat in the home folder) goes. Inside a repo, a reply that reaches outside it is already
    context only (``traces_sft.mask_outside``). Examples recorded before ``in_repo`` existed stay."""
    return [(s, ex) for s, ex in rows if s != "traces" or (ex.get("meta") or {}).get("in_repo", True)], \
        "not inside a git repository"


def ended_well(rows: list[Row], arg: str | None, ctx: dict[str, Any]) -> tuple[list[Row], str]:
    """Only work that ended well is learned from: it changed code, the person did not push back or stop it,
    and the last tests after the last edit did not fail (``traces.signals.outcomes``). A request-level
    example that did not goes. In a session such a request stays as context (the model reads it, never
    learns to produce it), and a session with no request left to learn from goes. Examples recorded with no
    outcome stay."""
    keep: list[Row] = []
    for s, ex in rows:
        meta = ex.get("meta") or {}
        if s != "traces":
            keep.append((s, ex))
            continue
        spans = meta.get("requests") or []
        if meta.get("kind") == "session" and spans:
            msgs = ex.get("messages") or []
            for r in spans:
                o = r.get("outcome")
                if o and not o.get("ended_well"):
                    for m in msgs[r.get("start", 0):r.get("end", 0)]:
                        if m.get("role") == "assistant":
                            m["train"] = False
            if any(m.get("role") == "assistant" and m.get("train", True) is not False for m in msgs):
                keep.append((s, ex))
        elif not meta.get("outcome") or meta["outcome"].get("ended_well"):
            keep.append((s, ex))
    return keep, "did not end well (pushed back, stopped, or tests failing)"


FILTERS: dict[str, Callable[..., tuple[list[Row], str]]] = {
    "dedup": dedup, "decontaminate": decontaminate, "drop_tool_loops": drop_tool_loops, "max_turns": max_turns,
    "max_chars": max_chars, "in_repo": in_repo, "edits_only": edits_only, "ended_well": ended_well,
}


def apply(recipe: DataRecipe, rows: list[Row], ctx: dict[str, Any] | None = None) -> tuple[list[Row], dict[str, Any]]:
    """Run the recipe; return the rows kept and a report: counts in, after each step, out, per source."""
    ctx = ctx or {}

    def count(rs: list[Row]) -> dict[str, int]:
        out = {s: 0 for s in SOURCES}
        for s, _ in rs:
            out[s] = out.get(s, 0) + 1
        return {k: v for k, v in out.items() if v}

    steps = [{"step": "in", "kept": count(rows)}]
    for f in recipe.filters:
        name, _, arg = f.partition(":")
        before = len(rows)
        rows, why = FILTERS[name](rows, arg or None, ctx)
        steps.append({"step": f, "dropped": before - len(rows), "why": why, "kept": count(rows)})
    if recipe.mix:
        rng = random.Random(recipe.seed)
        have = count(rows)
        weights = {s: w for s, w in recipe.mix.items() if w > 0}
        total = min((have.get(s, 0) / w for s, w in weights.items() if have.get(s, 0)), default=0)
        by: dict[str, list[Row]] = {}
        for r in rows:
            by.setdefault(r[0], []).append(r)
        out: list[Row] = []
        for s, items in by.items():
            take = len(items) if s not in weights else min(len(items), round(total * weights[s]))
            if s in recipe.mix and recipe.mix[s] == 0:
                take = 0
            out += rng.sample(items, take)
        before = len(rows)
        rows = out
        steps.append({"step": "mix", "dropped": before - len(rows), "why": f"weights {recipe.mix}", "kept": count(rows)})
    return rows, {"recipe": {"filters": recipe.filters, "mix": recipe.mix, "seed": recipe.seed,
                             **({"traces": recipe.traces} if recipe.traces else {})},
                  "recipe_hash": recipe.hash(), "steps": steps, "out": count(rows)}


def sealed_texts(state: Any) -> list[str]:
    from opentrain.data.tasks import HeldoutStore

    try:
        return [t.instruction for t in HeldoutStore(state)]
    except Exception:  # noqa: BLE001 - no sealed tasks: nothing to compare against
        return []

