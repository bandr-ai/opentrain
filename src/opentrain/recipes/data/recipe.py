"""Data recipes as objects: what goes into a training set, as steps that each say what they dropped and why.

    {"filters": ["dedup", "decontaminate", "drop_tool_loops", "max_turns:60", "max_chars:150000"],
     "mix": {"attempts": 0.5, "traces": 0.4, "public": 0.1}, "seed": 0}

Two kinds share this one design. Coding examples arrive labelled by source (``attempts``: verified passes on
training tasks; ``traces``: the person's own sessions; ``public``: public trajectories). A dataset's rows
(``kind="dataset"``) arrive labelled by dataset name, so the mix weighs datasets:

    {"filters": ["dedup", "near_dedup:0.9", "decontaminate", "format", "teacher"], "mix": {"qa": 0.7, "faq": 0.3}}

Filters run in order; the mix then samples each source to its weight (never above what a source has). The
manifest records counts after every step (with a few of the dropped training ids) and a hash of the recipe,
so two runs can be compared by what their data actually was, and one change at a time. Held-out rows only
ever appear as counts.
"""

from __future__ import annotations

import hashlib
import json
import random
import re
import zlib
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

DEFAULT_FILTERS = ["dedup", "decontaminate", "drop_tool_loops", "max_turns:80", "in_repo", "edits_only", "ended_well",
                   "self_contained", "host_only", "seen_edits", "dedup_episodes", "max_per_trace:8",
                   "clip_outputs:500", "max_prose:550", "tiers", "heldout_split:0.05"]
"""No ``min_calls``: a clean three-call fix is good data (Dec 12). The steps from ``self_contained`` on act on the
person's requests built by ``traces_sft.episode_examples`` only
(``meta.kind`` ``request``, or ``episode`` from before the name was shared, with a ``tier``): every other row (a
teacher's or a sample's attempt, a session, a request from an import before episodes) passes them untouched."""
SOURCES = ("attempts", "traces", "public")
DATASET_FILTERS = ["dedup", "near_dedup:0.9", "decontaminate", "format"]
"""A dataset's default recipe: exact and near duplicates out, nothing close to a held-out row, well-formed rows."""
CODING_ONLY = {"drop_tool_loops", "edits_only", "min_calls", "dedup_episodes", "max_per_trace", "clip_outputs",
               "max_prose", "tiers", "heldout_split", "self_contained", "host_only", "seen_edits"}
DATASET_ONLY = {"format", "min_chars", "grader", "teacher", "rejection"}


@dataclass
class DataRecipe:
    filters: list[str] = field(default_factory=lambda: list(DEFAULT_FILTERS))
    mix: dict[str, float] | None = None
    seed: int = 0
    traces: dict[str, Any] = field(default_factory=dict)
    """Which of the person's trace examples come in, by quality score (``traces.quality``): ``min_score``
    (default 0.5) and ``top`` (keep only the best N). Examples the person chose in the Data tab always come in.
    ``max_share``: most of the examples and loss tokens they may be beside teacher passes (default 0.5,
    ``diagnostics.cap_sessions``)."""
    attempts: dict[str, Any] = field(default_factory=dict)
    """Which verified passes on training tasks come in (default: all): ``models`` (only these attempt models,
    e.g. ``teacher:claude-local:sonnet``) and ``since`` (only attempts saved at or after this time: epoch
    seconds or an ISO date-time), so one teach round's passes can be trained on without an earlier round's."""

    @classmethod
    def parse(cls, d: dict[str, Any] | None, kind: str = "coding") -> DataRecipe:
        """A recipe from its declared form. ``kind`` is ``coding`` (sources attempts, traces, public) or
        ``dataset`` (sources are dataset names; the dataset filters and presets)."""
        d = d or {}
        presets = DATASET_PRESETS if kind == "dataset" else PRESETS
        if d.get("preset") is not None:  # a proven recipe by name; any other key given changes that part of it
            name = str(d["preset"])
            if name not in presets:
                raise ValueError(f"unknown data recipe {name!r}; proven ones: {', '.join(presets)}")
            d = {**presets[name]["recipe"], **{k: v for k, v in d.items() if k != "preset"}}
        tr = d.get("traces") or {}
        if not isinstance(tr, dict) or set(tr) - {"min_score", "top", "max_share"}:
            raise ValueError("traces takes {min_score: 0..1, top: N, max_share: 0..1}")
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
        if tr.get("max_share") is not None:
            share = float(tr["max_share"])
            if not 0 < share <= 1:
                raise ValueError("traces.max_share is above 0 and at most 1 (1: no cap)")
            traces["max_share"] = share
        at = d.get("attempts") or {}
        if not isinstance(at, dict) or set(at) - {"models", "since"}:
            raise ValueError("attempts takes {models: [attempt model names], since: epoch seconds or ISO time}")
        attempts: dict[str, Any] = {}
        if at.get("models"):
            ms = at["models"] if isinstance(at["models"], list) else [at["models"]]
            attempts["models"] = sorted(str(m) for m in ms)
        if at.get("since") not in (None, ""):
            attempts["since"] = _epoch(at["since"])
        filters = d.get("filters", list(DATASET_FILTERS if kind == "dataset" else DEFAULT_FILTERS))
        if not isinstance(filters, list):
            raise ValueError("filters is a list, e.g. [\"dedup\", \"decontaminate\"]")
        other = CODING_ONLY if kind == "dataset" else DATASET_ONLY
        known = [f for f in FILTERS if f not in other]
        for f in filters:
            name = str(f).split(":", 1)[0]
            if name not in known:
                raise ValueError(f"unknown filter {name!r} for {kind} data; known: {', '.join(known)}")
        mix = d.get("mix")
        if mix is not None:
            if not isinstance(mix, dict):
                raise ValueError("mix maps each source to a weight, e.g. {\"qa\": 0.7, \"faq\": 0.3}")
            bad = [k for k in mix if k not in SOURCES] if kind != "dataset" else []
            what = "dataset names" if kind == "dataset" else ", ".join(SOURCES)
            if bad or any(float(v) < 0 for v in mix.values()) or not any(float(v) > 0 for v in mix.values()):
                raise ValueError(f"mix weights are non-negative, for {what}, and not all zero")
            mix = {k: float(v) for k, v in mix.items()}
        return cls(filters=[str(f) for f in filters], mix=mix, seed=int(d.get("seed", 0)), traces=traces,
                   attempts=attempts)

    def keeps(self, att: Any) -> bool:
        """Whether a verified pass on a training task comes in under ``attempts``."""
        a = self.attempts
        return ((not a.get("models") or att.model in a["models"])
                and (a.get("since") is None or (getattr(att, "created", 0) or 0) >= a["since"]))

    def to_dict(self) -> dict[str, Any]:
        """The recipe as declared and hashed."""
        body: dict[str, Any] = {"filters": self.filters, "mix": self.mix, "seed": self.seed}
        if self.traces:  # only when set, so recipes written before this field keep their hash
            body["traces"] = self.traces
        if self.attempts:
            body["attempts"] = self.attempts
        return body

    def hash(self) -> str:
        return hashlib.sha256(json.dumps(self.to_dict(), sort_keys=True).encode()).hexdigest()[:12]


def _epoch(v: Any) -> float:
    """Epoch seconds from a number or an ISO date-time (local time when it names no zone)."""
    from datetime import datetime

    try:
        return float(v)
    except (TypeError, ValueError):
        pass
    try:
        return datetime.fromisoformat(str(v).replace("Z", "+00:00")).timestamp()
    except ValueError:
        raise ValueError(f"attempts.since is epoch seconds or an ISO date-time like 2026-12-11T21:30, not {v!r}") from None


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

DATASET_PRESETS: dict[str, dict[str, Any]] = {
    "clean": {
        "name": "Cleaned",
        "what": "Exact and near duplicates out, any row close to a held-out row out, malformed rows out.",
        "proven": "Deduplication and decontamination are standard practice (Lee et al., 2022).",
        "recipe": {"filters": list(DATASET_FILTERS)},
    },
    "graded": {
        "name": "Only answers the grader passes",
        "what": "Cleaned, then only rows whose answer passes the dataset's grader.",
        "proven": "Filtering training answers by a verifier: RFT (Yuan et al., 2023).",
        "recipe": {"filters": [*DATASET_FILTERS, "grader"]},
    },
    "teacher_checked": {
        "name": "Teacher labels the grader passes",
        "what": "Cleaned, then teacher-written answers kept only where the grader passes them.",
        "proven": "Distillation with verified teacher outputs: STaR (Zelikman et al., 2022).",
        "recipe": {"filters": [*DATASET_FILTERS, "teacher"]},
    },
}
"""Proven recipes for a dataset's rows (``kind="dataset"``); ``clean`` is what training uses by default."""


def preset_of(recipe_hash: str | None) -> str | None:
    """Which preset a built training set followed, by the recipe hash its manifest recorded."""
    if not recipe_hash:
        return None
    for kind, presets in (("coding", PRESETS), ("dataset", DATASET_PRESETS)):
        for k, p in presets.items():
            if DataRecipe.parse(p["recipe"], kind).hash() == recipe_hash:
                return k
    return None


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


def _prompt(ex: dict[str, Any]) -> str:
    """Every user turn's text: what a near duplicate is judged on."""
    return "\n".join(_user({"messages": [m]}) for m in ex.get("messages") or [] if m.get("role") == "user")


def _shingles(text: str, n: int = 3) -> set[int]:
    """The text's word 3-grams, hashed (crc32: stable from run to run, unlike ``hash``)."""
    w = re.findall(r"\w+", text.lower())
    grams = [" ".join(w[i:i + n]) for i in range(len(w) - n + 1)] or ([" ".join(w)] if w else [])
    return {zlib.crc32(g.encode()) for g in grams}


def near_dedup(rows: list[Row], arg: str | None, ctx: dict[str, Any]) -> tuple[list[Row], str]:
    """A row whose prompt shares at least ``arg`` (default 0.9) of its word 3-grams with an earlier kept row's
    (Jaccard). Candidates are rows that share one of their four smallest hashes (a bottom-k MinHash sketch),
    then the exact Jaccard decides: no pair is compared that has no chance."""
    threshold = float(arg or 0.9)
    if not 0 < threshold <= 1:
        raise ValueError("near_dedup takes a Jaccard threshold between 0 and 1, e.g. near_dedup:0.9")
    kept: list[Row] = []
    sets: list[set[int]] = []
    by_key: dict[int, list[int]] = {}
    for src, ex in rows:
        sh = _shingles(_prompt(ex))
        keys = sorted(sh)[:4]
        cands = {i for k in keys for i in by_key.get(k, [])}
        if sh and any(len(sh & sets[i]) / len(sh | sets[i]) >= threshold for i in cands):
            continue
        for k in keys:
            by_key.setdefault(k, []).append(len(kept))
        sets.append(sh)
        kept.append((src, ex))
    return kept, f"prompt {threshold:g}+ similar to an earlier row's"


def _decontaminate_rows(rows: list[Row], heldout: list[tuple[str, str]]) -> list[Row]:
    """The held-out check the training file must pass (``evals.datasets.contamination``), row by row: a
    held-out prompt or reference whose 13-grams are covered 50% or more by training rows takes every row that
    shares one of them out; a short held-out prompt takes out rows whose prompt equals it, normalized."""
    from opentrain.data.datasets import norm_text, prompt_text
    from opentrain.kernel.integrity import OVERLAP, boilerplate, ngrams

    lines = [json.dumps({"messages": ex.get("messages") or []}, ensure_ascii=False) for _, ex in rows]
    # an instruction most prompts share is not a leak; learned from prompts only, so a copied answer, however
    # often it repeats, is never mistaken for one, and it is ignored only in held-out prompts
    template = boilerplate([*(prompt_text(ex) for _, ex in rows), *(p for p, _ in heldout)])
    held: list[tuple[set, str]] = []
    for prompt, ref in heldout:
        for label, text in (("prompt", prompt), ("reference", ref or "")):
            full = ngrams(text)
            g = full - template if label == "prompt" else full
            if len(g) >= 3:
                held.append((g, ""))
            elif label == "prompt" and len(full) < 3 and norm_text(text):
                held.append((set(), norm_text(text)))
    index: dict[tuple, list[int]] = {}
    for i, (g, _) in enumerate(held):
        for x in g:
            index.setdefault(x, []).append(i)
    short = {t: i for i, (_, t) in enumerate(held) if t}
    touched: dict[int, dict[tuple, list[int]]] = {}  # held-out text -> its grams found in training -> rows
    equal: set[int] = set()
    for n, (_, ex) in enumerate(rows):
        for x in ngrams(lines[n]):
            for i in index.get(x, ()):
                touched.setdefault(i, {}).setdefault(x, []).append(n)
        msgs = ex.get("messages") or []
        texts = {norm_text(prompt_text({"messages": msgs}))} | {norm_text(_user({"messages": [m]})) for m in msgs
                                                                  if m.get("role") == "user"}
        if any(t in short for t in texts):
            equal.add(n)
    drop = set(equal)
    for i, grams in touched.items():
        if len(grams) / len(held[i][0]) >= OVERLAP:
            drop.update(n for ns in grams.values() for n in ns)
    return [r for n, r in enumerate(rows) if n not in drop]


TEMPLATE_TASKS = 3
"""``decontaminate``: a 6-word run found in this many sealed tasks is shared template text, not one task's own."""


def decontaminate(rows: list[Row], arg: str | None, ctx: dict[str, Any]) -> tuple[list[Row], str]:
    """No example whose request repeats a sealed task's instruction (6-word overlap), whatever its source. For
    a dataset's rows: none that overlaps a held-out row (the 13-gram check), reported as a count only. The
    words every generated task shares are left out of the match (``_own_part``, ``_common_grams``)."""
    from opentrain.recipes.research import _shingles

    if "heldout" in ctx:
        return _decontaminate_rows(rows, ctx["heldout"]), "overlaps a held-out row (13-gram check)"
    sealed = [_own_part(t) for t in ctx.get("sealed_texts") or []]
    common = _common_grams(sealed)
    grams = [g for g in (_shingles(t) - common for t in sealed) if g]
    if not grams:
        return rows, "repeats a sealed task"

    def repeats(ex: dict) -> bool:
        q = set().union(*(_shingles(_own_part(_user({"messages": [m]})[:4000])) for m in ex.get("messages", [])
                          if m.get("role") == "user"))
        return any(q & g for g in grams)

    return [(s, ex) for s, ex in rows if not repeats(ex)], "repeats a sealed task"


def _own_part(text: str) -> str:
    """A task's request without the words every generated task shares (its fixed opening line and the
    "The failure:" label): a training task repeats them by construction, so they say nothing about a leak. What is
    left to match is the task's own part: the failing tests, the error, a replayed commit's request."""
    from opentrain.data.synth import INSTRUCTION_HEAD

    return (text or "").replace(INSTRUCTION_HEAD, " ").replace("The failure:", " ")


def _common_grams(sealed: list[str]) -> set[str]:
    """Word runs in ``TEMPLATE_TASKS`` or more sealed texts: another template's boilerplate (an older generated
    task's wording), not one task. A template in a third of the sealed tasks still matches every pass on a
    generated task, so a share of the sealed set would miss it."""
    from collections import Counter

    from opentrain.recipes.research import _shingles

    counts = Counter(g for t in sealed for g in _shingles(t))
    return {g for g, c in counts.items() if c >= TEMPLATE_TASKS}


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
                    if (ex.get("meta") or {}).get("kind") in ("session", "request", "episode"):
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
    """Coding work only. A request-level example is kept when it changes a file (``traces_sft.is_edit``: an edit
    or write, or a shell command that writes a file in the repo). A whole session is kept
    when any of its requests changes a file, and then only those requests are trained on: the others (a
    question, a status check, "what's my wifi password") stay in as context the model reads, never as
    turns it learns to produce. A request built by ``traces_sft.episode_examples`` is kept when its own work
    changed code and a reply it trains on makes the edit (``traces_sft.edited``): a request whose only edits were
    shell writes (context only) would teach reading and running, then stopping."""
    from opentrain.recipes.data.traces_sft import REQUEST_KINDS, edited, is_edit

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
        elif meta.get("kind") in REQUEST_KINDS and "edits" in meta:
            if edited(ex):  # its own work changed code, and the model trains on that edit
                keep.append((s, ex))
        elif meta.get("edits") or any(is_edit(c.get("function") or {})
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
    outcome stay. An episode is judged on its own request's outcome."""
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


# ---------------------------------------------------------------- filters for episodes (one request per row)

TOKEN_CHARS = 3.6
"""Characters per token, roughly, for budgets given in tokens."""
CLIP_OUTPUT_TOKENS = 500
"""``clip_outputs``' default, as in ``DEFAULT_FILTERS``: what the person's request rows are measured at for length
(``traces_sft.guard``)."""


def _is_episode(ex: dict[str, Any]) -> bool:
    """One of the person's requests as its own row (``traces_sft.REQUEST_KINDS``) built by
    ``traces_sft.episode_examples`` (it carries a ``tier``). A request cut by ``request_rows`` from traces imported
    before episodes existed passes these steps untouched, as it trained before."""
    from opentrain.recipes.data.traces_sft import REQUEST_KINDS

    meta = ex.get("meta") or {}
    return meta.get("kind") in REQUEST_KINDS and "tier" in meta


def _calls(ex: dict[str, Any]) -> int:
    meta = ex.get("meta") or {}
    if isinstance(meta.get("calls"), int):
        return meta["calls"]
    return sum(len(m.get("tool_calls") or []) for m in ex.get("messages") or [])


def min_calls(rows: list[Row], arg: str | None, ctx: dict[str, Any]) -> tuple[list[Row], str]:
    """An episode with fewer than ``arg`` (default 5) tool calls: a one-line fix teaches little about the long
    runs the model is evaluated on."""
    n = int(arg or 5)
    return [(s, ex) for s, ex in rows if not _is_episode(ex) or _calls(ex) >= n], f"fewer than {n} tool calls"


_QUOTED = re.compile(r"<assistant_citations>.*?(</assistant_citations>|$)|<pasted_content[^>]*>.*?(</pasted_content>|$)"
                     r"|\[assistant-quote-\d+\]|<!--.*?-->", re.S)
_ATTACHED = re.compile(r"\[Attached image|\[Image[:\s]|\.context/attachments/|userdata/attachments/|\.png\b|\.jpe?g\b",
                       re.I)
SELF_CONTAINED_WORDS = 8
ATTACHED_WORDS = 20
"""A request with a screenshot or attached file stays when its own words say what to do without it."""


def _content_text(c: Any) -> str:
    return c if isinstance(c, str) else "".join(p.get("text", "") for p in c or [] if isinstance(p, dict))


def own_request(ex: dict[str, Any]) -> str:
    """The person's own words in a request's prompt: quoted replies, citations and pasted blocks taken out."""
    msgs = _own(ex)["messages"]
    text = _content_text(msgs[0].get("content")) if msgs and msgs[0].get("role") == "user" else ""
    return _QUOTED.sub(" ", text)


def self_contained(rows: list[Row], arg: str | None, ctx: dict[str, Any]) -> tuple[list[Row], str]:
    """A request the model could act on from the row alone. Out: one that leans on a screenshot or an attached
    file the row does not hold (under ``ATTACHED_WORDS`` words of its own), and one whose own words (quotes of earlier replies and pasted blocks taken out)
    are under ``arg`` words (default 8): "yes do it", "like wtf", "check the downloads folder" lean on a chat the
    model never sees, and train it to act without knowing what was asked (Dec 12: 54 of 124 rows)."""
    n = int(arg or SELF_CONTAINED_WORDS)
    keep = []
    for s, ex in rows:
        if _is_episode(ex):
            msgs = _own(ex)["messages"]
            raw = _content_text(msgs[0].get("content")) if msgs else ""
            words = len(own_request(ex).split())
            if words < n or (_ATTACHED.search(raw) and words < ATTACHED_WORDS):
                continue
        keep.append((s, ex))
    return keep, f"the request leans on what the row does not hold (a screenshot, an attachment, under {n} words)"


HOST_ONLY = re.compile(
    r"(^|[\s;&|(])(gh|cursor-agent|claude|codex|aws|gcloud|az|docker|kubectl|modal|ssh|scp|open|osascript|pbcopy|"
    r"ps|pkill|kill|lsof|brew|curl|wget)(\s|$)"
    r"|(^|[\s;&|(])git\s+(push|pull|fetch|clone)\b"
    r"|(^|[\s'\"=:(])(/tmp/|/private/|/Users/|~/|\$HOME/)")
"""Commands that reach this machine, the network or other accounts: in the eval's container they fail or mean
nothing (Dec 12: 152 trained calls such as gh, cursor-agent, aws, docker, and 78 with host /tmp paths)."""


def host_only(rows: list[Row], arg: str | None, ctx: dict[str, Any]) -> tuple[list[Row], str]:
    """In a request, a reply whose bash call only works on the person's machine (``HOST_ONLY``) becomes context:
    the row keeps what it did and saw, the model does not learn to call it. A row with nothing left goes."""
    from opentrain.recipes.data.traces_sft import _command

    keep = []
    for s, ex in rows:
        if _is_episode(ex):
            for m in ex.get("messages") or []:
                if m.get("role") != "assistant" or m.get("train", True) is False:
                    continue
                if any((c.get("function") or {}).get("name") == "bash"
                       and HOST_ONLY.search(_command(c.get("function") or {}) or "") for c in m.get("tool_calls") or []):
                    m["train"] = False
            if not any(m.get("role") == "assistant" and m.get("train", True) is not False
                       for m in ex.get("messages") or []):
                continue
        keep.append((s, ex))
    return keep, "nothing left to learn once commands that only work on this machine are context"


def _old_texts(args: Any) -> list[str]:
    if isinstance(args, str):
        try:
            args = json.loads(args)
        except ValueError:
            return []
    if not isinstance(args, dict):
        return []
    out = [e.get("oldText") for e in args.get("edits") or [] if isinstance(e, dict)]
    out += [args.get("old_string")]
    return [o for o in out if isinstance(o, str) and o.strip()]


def _visible(old: str, seen: str) -> bool:
    lines = [ln.strip() for ln in old.splitlines() if len(ln.strip()) >= 8]
    if not lines:
        return old.strip() in seen
    return any(ln in seen for ln in lines)


def seen_edits(rows: list[Row], arg: str | None, ctx: dict[str, Any]) -> tuple[list[Row], str]:
    """In a request, an edit whose old text appears nowhere earlier in the row (no read, no output, no earlier
    call shows it) becomes context: the file was read in a part of the session the row does not hold, and
    learning it teaches the model to edit text it has not looked at (Dec 12: 45% of trained edit blocks). A row
    left with no trained edit goes (``traces_sft.trains_edit``)."""
    from opentrain.recipes.data.traces_sft import trains_edit

    keep = []
    for s, ex in rows:
        if _is_episode(ex):
            seen: list[str] = []
            for m in ex.get("messages") or []:
                calls = m.get("tool_calls") or []
                if (m.get("role") == "assistant" and m.get("train", True) is not False
                        and any((c.get("function") or {}).get("name") in ("edit", "edit_file") for c in calls)):
                    text = "\n".join(seen)
                    if any(not _visible(o, text) for c in calls
                           if (c.get("function") or {}).get("name") in ("edit", "edit_file")
                           for o in _old_texts((c.get("function") or {}).get("arguments"))):
                        m["train"] = False
                seen.append(_content_text(m.get("content")))
                seen.extend(str((c.get("function") or {}).get("arguments") or "") for c in calls)  # an earlier
                # edit's new text is text the model wrote, so a later edit of it is not blind
            if (ex.get("meta") or {}).get("edits") and not trains_edit(ex):
                continue
        keep.append((s, ex))
    return keep, "no edit left to learn once edits to text the row never shows are context"


def _first_calls(ex: dict[str, Any], n: int = 3) -> list[str]:
    out = []
    for m in ex.get("messages") or []:
        for c in m.get("tool_calls") or []:
            fn = c.get("function") or {}
            out.append(f"{fn.get('name')}|{fn.get('arguments')}")
            if len(out) >= n:
                return out
    return out


def _own(ex: dict[str, Any]) -> dict[str, Any]:
    """An episode from its own prompt on: a follow-up's earlier requests (its context) left out."""
    msgs = ex.get("messages") or []
    last_user = max((i for i, m in enumerate(msgs) if m.get("role") == "user"), default=0)
    return {"messages": msgs[last_user:]}


def dedup_episodes(rows: list[Row], arg: str | None, ctx: dict[str, Any]) -> tuple[list[Row], str]:
    """Near-identical episodes: the same prompt (case and spacing ignored) starting with the same calls, both
    the episode's own (not a follow-up's context). The verified one is kept, else the first."""
    order = sorted(range(len(rows)), key=lambda i: (rows[i][1].get("meta") or {}).get("tier") != "verified")
    seen: set[str] = set()
    drop: set[int] = set()
    for i in order:
        ex = rows[i][1]
        if not _is_episode(ex):
            continue
        own = _own(ex)
        key = hashlib.sha256(json.dumps([" ".join(_user(own).lower().split()), _first_calls(own)]).encode()).hexdigest()
        if key in seen:
            drop.add(i)
        seen.add(key)
    return [r for i, r in enumerate(rows) if i not in drop], "the same prompt and first calls as another episode"


def max_per_trace(rows: list[Row], arg: str | None, ctx: dict[str, Any]) -> tuple[list[Row], str]:
    """At most ``arg`` (default 8) episodes from one session, verified first, then the longest: one long
    session must not make up the person's whole style."""
    n = int(arg or 8)
    by: dict[str, list[int]] = {}
    for i, (_, ex) in enumerate(rows):
        if _is_episode(ex):
            by.setdefault(str((ex.get("meta") or {}).get("trace")), []).append(i)
    drop: set[int] = set()
    for idx in by.values():
        ranked = sorted(idx, key=lambda i: ((rows[i][1].get("meta") or {}).get("tier") != "verified",
                                            -_calls(rows[i][1]), i))
        drop.update(ranked[n:])
    return [r for i, r in enumerate(rows) if i not in drop], f"more than {n} episodes from one session"


def trim_output(text: str, limit: int) -> str:
    """A tool output cut to about ``limit`` characters: its first and last lines, with how many were cut
    between them (``[... N lines cut ...]``). One huge line is cut by characters instead."""
    if len(text) <= limit:
        return text
    lines = text.split("\n")
    half = limit // 2
    head: list[str] = []
    used = 0
    for ln in lines:
        if used + len(ln) + 1 > half:
            break
        head.append(ln)
        used += len(ln) + 1
    tail: list[str] = []
    used = 0
    for ln in reversed(lines[len(head):]):
        if used + len(ln) + 1 > half:
            break
        tail.insert(0, ln)
        used += len(ln) + 1
    cut = len(lines) - len(head) - len(tail)
    if not head and not tail or cut <= 0:
        return f"{text[:half]}\n[... {len(text) - 2 * half} characters cut ...]\n{text[-half:]}"
    return "\n".join([*head, f"[... {cut} lines cut ...]", *tail])


KEEP_WHOLE = frozenset({"read"})
"""Tools whose output ``clip_outputs`` never cuts: a file the model read is the code its next edit changes, and pi
shows it whole at eval time. Training on an edit to lines it never saw teaches guessing."""


def clipped(messages: list[dict[str, Any]], limit: int) -> list[dict[str, Any]]:
    """``messages`` with each tool output over ``limit`` characters cut to its head and tail, except the output of
    a ``KEEP_WHOLE`` call (a file read). Copies the messages it changes; the rest are the same objects."""
    names = {c.get("id"): (c.get("function") or {}).get("name") for m in messages if m.get("role") == "assistant"
             for c in m.get("tool_calls") or []}
    return [{**m, "content": trim_output(m["content"], limit)}
            if m.get("role") == "tool" and isinstance(m.get("content"), str) and len(m["content"]) > limit
            and names.get(m.get("tool_call_id")) not in KEEP_WHOLE else m for m in messages]


def clip_outputs(rows: list[Row], arg: str | None, ctx: dict[str, Any]) -> tuple[list[Row], str]:
    """Every tool output in an episode cut to about ``arg`` tokens (default ``CLIP_OUTPUT_TOKENS``), head and
    tail kept, except a file read's (``KEEP_WHOLE``): long command and test outputs were most of the tokens and
    none of the learning. Nothing is dropped."""
    limit = round(int(arg or CLIP_OUTPUT_TOKENS) * TOKEN_CHARS)
    for _, ex in rows:
        if _is_episode(ex):
            ex["messages"] = clipped(ex.get("messages") or [], limit)
    return rows, f"(command and test outputs cut to about {limit} characters, file reads kept whole; nothing dropped)"


def max_prose(rows: list[Row], arg: str | None, ctx: dict[str, Any]) -> tuple[list[Row], str]:
    """In an episode, a reply whose text runs over ``arg`` characters (default 550, about 150 tokens) becomes
    context only: a short note between actions is learned, an essay to the person is not. The episode's
    closing reply (text, no tool call) may run to three times that, so the model still learns how to finish
    and hand back. A reply that makes an edit or write call is never made context only: the edit is what the
    row is for. An episode with nothing left to learn goes."""
    from opentrain.recipes.data.traces_sft import EDIT_TOOLS

    n = int(arg or 550)
    keep: list[Row] = []
    for s, ex in rows:
        if not _is_episode(ex):
            keep.append((s, ex))
            continue
        msgs = ex.get("messages") or []
        last = max((i for i, m in enumerate(msgs) if m.get("role") == "assistant"), default=-1)
        for i, m in enumerate(msgs):
            c = m.get("content")
            text = c if isinstance(c, str) else "".join(p.get("text", "") for p in c or [] if isinstance(p, dict))
            limit = 3 * n if i == last and not m.get("tool_calls") else n
            edits = any((c.get("function") or {}).get("name") in EDIT_TOOLS for c in m.get("tool_calls") or [])
            if m.get("role") == "assistant" and len(text.strip()) > limit and not edits:
                m["train"] = False
        if any(m.get("role") == "assistant" and m.get("train", True) is not False for m in msgs):
            keep.append((s, ex))
    return keep, f"nothing left to learn once replies over {n} characters are context only"


def tiers(rows: list[Row], arg: str | None, ctx: dict[str, Any]) -> tuple[list[Row], str]:
    """Verified episodes (checks passed after the last edit, or committed) first, then unverified ones.
    ``tiers:verified`` keeps only the verified."""
    if arg not in (None, "", "verified", "all"):
        raise ValueError("tiers takes nothing (both tiers, verified first) or verified (tiers:verified)")
    out = [(s, ex) for s, ex in rows if arg != "verified" or not _is_episode(ex)
           or (ex.get("meta") or {}).get("tier") == "verified"]
    out.sort(key=lambda r: _is_episode(r[1]) and (r[1].get("meta") or {}).get("tier") != "verified")
    return out, "not verified (no checks passed after the last edit, no commit)"


HELDOUT_MIN_ROWS = 20


def heldout_split(rows: list[Row], arg: str | None, ctx: dict[str, Any]) -> tuple[list[Row], str]:
    """Mark about ``arg`` (default 0.05) of the episodes ``meta.split = "heldout"`` and the rest ``"train"``,
    by whole sessions (a hash of the trace id, so the same session always lands on the same side and no
    session is on both). With at least 20 episodes at least one is held out; with fewer, none."""
    frac = float(arg if arg not in (None, "") else 0.05)
    if not 0 <= frac < 1:
        raise ValueError("heldout_split takes a fraction between 0 and 1, e.g. heldout_split:0.05")
    eps = [ex for _, ex in rows if _is_episode(ex)]

    def h(trace: str) -> float:
        return int(hashlib.sha256(f"heldout:{trace}".encode()).hexdigest()[:12], 16) / 16 ** 12

    from collections import Counter

    size = Counter(str((ex.get("meta") or {}).get("trace")) for ex in eps)
    traces = sorted(size, key=h)
    held: set[str] = set()
    if len(eps) >= HELDOUT_MIN_ROWS and frac > 0 and len(traces) > 1:
        # whole sessions in hash order, up to about frac of the episodes: never one big session's worth of data
        target, taken = max(1, round(frac * len(eps))), 0
        for t in traces:
            if taken + size[t] <= target:
                held.add(t)
                taken += size[t]
        if not held:  # every session is bigger than the target: the smallest, if it is not far over
            smallest = min(traces, key=lambda t: (size[t], h(t)))
            if size[smallest] <= 2 * target:
                held = {smallest}
    for ex in eps:
        ex["meta"]["split"] = "heldout" if str(ex["meta"].get("trace")) in held else "train"
    n = sum(ex["meta"]["split"] == "heldout" for ex in eps)
    return rows, f"(marked {n} of {len(eps)} episodes held out by session; nothing dropped)"


# ---------------------------------------------------------------- filters for a dataset's rows


def _answer(ex: dict[str, Any]) -> str | None:
    msgs = ex.get("messages") or []
    return msgs[-1].get("content") if msgs and msgs[-1].get("role") == "assistant" else None


def fmt(rows: list[Row], arg: str | None, ctx: dict[str, Any]) -> tuple[list[Row], str]:
    """Rows a trainer can learn from: turns in order (system first, then user and assistant taking turns),
    no empty turn, and an answer that is not the prompt repeated. A row with no answer yet is left alone."""
    def ok(ex: dict[str, Any]) -> bool:
        msgs = [m for m in ex.get("messages") or [] if m.get("role") != "system"]
        if not msgs or msgs[0].get("role") != "user" or any(m.get("role") == "system" for m in
                                                               (ex.get("messages") or [])[1:]):
            return False
        if any(a.get("role") == b.get("role") for a, b in zip(msgs, msgs[1:])):
            return False
        if any(not str(m.get("content") or "").strip() for m in msgs):
            return False
        ans = _answer(ex)
        return ans is None or " ".join(ans.split()) != " ".join(_prompt(ex).split())
    return [(s, ex) for s, ex in rows if ok(ex)], "turns out of order, an empty turn, or the prompt as its answer"


def min_chars(rows: list[Row], arg: str | None, ctx: dict[str, Any]) -> tuple[list[Row], str]:
    n = int(arg or 1)
    return [(s, ex) for s, ex in rows if _answer(ex) is None or len(_answer(ex).strip()) >= n], \
        f"an answer shorter than {n} characters"


def _grade_all(items: list[tuple[dict[str, Any], str, str | None]], ctx: dict[str, Any]) -> list[bool | None]:
    """The dataset's grader on (row, answer, reference) triples, side by side; None where it could not grade."""
    from concurrent.futures import ThreadPoolExecutor

    grade = ctx.get("grade")
    if grade is None:
        raise ValueError("this step grades answers and needs the dataset's grader; it runs when a dataset's "
                         "training set is built")
    with ThreadPoolExecutor(max_workers=max(1, int(ctx.get("workers") or 6))) as pool:
        return list(pool.map(lambda t: grade(*t), items))


def grader(rows: list[Row], arg: str | None, ctx: dict[str, Any]) -> tuple[list[Row], str]:
    """Rows whose current answer passes the dataset's grader (against the original reference when a teacher
    replaced it). Rows with no answer, and rows the grader could not grade, stay."""
    todo = [(i, ex) for i, (_, ex) in enumerate(rows) if _answer(ex) is not None]
    verdicts = _grade_all([(ex, _answer(ex), ex.get("original_reference", _answer(ex))) for _, ex in todo], ctx)
    fail = {i for (i, _), v in zip(todo, verdicts) if v is False}
    unsure = sum(v is None for v in verdicts)
    return [r for i, r in enumerate(rows) if i not in fail], \
        "the answer fails the grader" + (f" ({unsure} could not be graded and stayed)" if unsure else "")


def _by_teacher(ex: dict[str, Any]) -> bool:
    return bool(ex.get("labels")) and (ex["labels"][-1] or {}).get("how") == "teacher"


def teacher(rows: list[Row], arg: str | None, ctx: dict[str, Any]) -> tuple[list[Row], str]:
    """Rows a teacher labelled stay only when the grader passes the teacher's answer (against the reference the
    row had before, if any). Rows nobody relabelled are untouched."""
    todo = [(i, ex) for i, (_, ex) in enumerate(rows) if _by_teacher(ex) and _answer(ex) is not None]
    verdicts = _grade_all([(ex, _answer(ex), ex.get("original_reference")) for _, ex in todo], ctx)
    fail = {i for (i, _), v in zip(todo, verdicts) if v is not True}  # an unchecked teacher answer is not kept
    return [r for i, r in enumerate(rows) if i not in fail], "a teacher's answer the grader does not pass"


def rejection(rows: list[Row], arg: str | None, ctx: dict[str, Any]) -> tuple[list[Row], str]:
    """Rejection sampling as a data step: ``rejection:<eval id>,<eval id>`` names training-row evals (each a
    sample of a model's answers, graded). A sampled row becomes one row per distinct passing answer; a row
    sampled with no passing answer goes; a row never sampled keeps its reference. A sample graded against an
    older reference or grader is graded again where ``ctx["regrade"]`` names its source, else not used."""
    ids = [x.strip() for x in (arg or "").split(",") if x.strip()]
    if not ids:
        raise ValueError("rejection names the samples to use: rejection:<eval id> (dataset_eval split=train "
                         "answers), several separated by commas")
    samples = ctx["samples"](ids) if ctx.get("samples") else {}
    by_id = {(src, ex.get("id")): ex for src, ex in rows}
    stale = [(k, s) for k, got in samples.items() if k in by_id for s in got if s.get("current") is False]
    again = [(k, s) for k, s in stale if k[0] in (ctx.get("regrade") or ())]
    verdicts = _grade_all([(by_id[k], s.get("answer") or "", _answer(by_id[k])) for k, s in again], ctx) \
        if again else []
    for (_, s), v in zip(again, verdicts):
        s["passed"], s["current"] = v, True
    unused = sum(s.get("current") is False for _, s in stale)
    samples = {k: [s for s in got if s.get("current") is not False] for k, got in samples.items()}
    out: list[Row] = []
    for src, ex in rows:
        got = samples.get((src, ex.get("id"))) or None  # every sample stale: as if never sampled
        if got is None:
            out.append((src, ex))
            continue
        msgs = ex.get("messages") or []
        prompt = msgs[:-1] if msgs and msgs[-1].get("role") == "assistant" else list(msgs)
        seen: set[str] = set()
        for s in got:
            text = (s.get("answer") or "").strip()
            if s.get("passed") is True and text and text not in seen:
                seen.add(text)
                out.append((src, {"id": f"{ex.get('id')}~{len(seen)}", "messages": [
                    *prompt, {"role": "assistant", "content": text}], "sampled": {"by": s.get("by"),
                                                                                  "eval": s.get("eval")}}))
    return out, "sampled, and no sampled answer passed" + (
        f" ({unused} sampled answers not used: graded against an older reference or grader)" if unused else "")


FILTERS: dict[str, Callable[..., tuple[list[Row], str]]] = {
    "dedup": dedup, "near_dedup": near_dedup, "decontaminate": decontaminate, "drop_tool_loops": drop_tool_loops,
    "max_turns": max_turns, "max_chars": max_chars, "edits_only": edits_only, "format": fmt, "min_chars": min_chars,
    "grader": grader, "teacher": teacher, "rejection": rejection, "in_repo": in_repo, "ended_well": ended_well,
    "min_calls": min_calls, "dedup_episodes": dedup_episodes, "max_per_trace": max_per_trace,
    "clip_outputs": clip_outputs, "max_prose": max_prose, "tiers": tiers, "heldout_split": heldout_split,
    "self_contained": self_contained, "host_only": host_only, "seen_edits": seen_edits,
}


def apply(recipe: DataRecipe, rows: list[Row], ctx: dict[str, Any] | None = None) -> tuple[list[Row], dict[str, Any]]:
    """Run the recipe; return the rows kept and a report: counts in, after each step, out, per source, and
    for each step a few of the rows it dropped (training ids: the rows in are only ever training rows).
    ``ctx["require"]`` is a last check before the mix, ``(step, keep, why)``: a dataset row with no answer."""
    ctx = ctx or {}

    def count(rs: list[Row]) -> dict[str, int]:
        out = {s: 0 for s in SOURCES}
        for s, _ in rs:
            out[s] = out.get(s, 0) + 1
        return {k: v for k, v in out.items() if v}

    def rid(src: str, ex: dict[str, Any]) -> str | None:
        i = ex.get("id") or (ex.get("meta") or {}).get("task_id") or (ex.get("meta") or {}).get("id")
        if i is None:
            return None
        return str(i) if src in (ctx.get("name"), *SOURCES) else f"{src}/{i}"

    def step(name: str, before: list[Row], after: list[Row], why: str) -> dict[str, Any]:
        left = {id(ex) for _, ex in after}
        gone = [r for r in before if id(r[1]) not in left]
        new = len(after) - (len(before) - len(gone))
        out = {"step": name, "dropped": len(gone), "why": why, "kept": count(after)}
        ids = [x for x in (rid(*r) for r in gone[:5]) if x]
        if ids:
            out["examples"] = ids
        if new:
            out["added"] = new
        return out

    steps = [{"step": "in", "kept": count(rows)}]
    for f in recipe.filters:
        name, _, arg = f.partition(":")
        before = rows
        rows, why = FILTERS[name](rows, arg or None, ctx)
        steps.append(step(f, before, rows, why))
    if ctx.get("require"):
        name, keep, why = ctx["require"]
        before, rows = rows, [r for r in rows if keep(r[1])]
        steps.append(step(name, before, rows, why))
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
        before, rows = rows, out
        steps.append(step("mix", before, rows, f"weights {recipe.mix}"))
    return rows, {"recipe": recipe.to_dict(), "recipe_hash": recipe.hash(), "steps": steps, "out": count(rows)}


def sealed_texts(state: Any) -> list[str]:
    from opentrain.data.tasks import HeldoutStore

    try:
        return [t.instruction for t in HeldoutStore(state)]
    except Exception:  # noqa: BLE001 - no sealed tasks: nothing to compare against
        return []

