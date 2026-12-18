"""Data recipes as objects: what goes into a training set, as steps that each say what they dropped and why.

    {"filters": ["dedup", "decontaminate", "drop_tool_loops", "max_turns:60", "max_chars:150000"],
     "mix": {"attempts": 0.5, "traces": 0.4, "public": 0.1}, "seed": 0}

Two kinds share this one design. Coding examples arrive labelled by source (``attempts``: verified passes on
training tasks; ``traces``: the person's own sessions; ``public``: public trajectories). A dataset's rows
(``kind="dataset"``) arrive labelled by dataset name, so the mix weighs datasets:

    {"filters": ["dedup", "near_dedup:0.9", "decontaminate", "format", "teacher"], "mix": {"qa": 0.7, "faq": 0.3}}

Filters run in order; the mix then samples each source to its weight (never above what a source has, so the
source with the fewest rows for its weight sets the size, and the report says which). ``upsample: true`` repeats
that source's rows instead (with replacement) up to the size the largest source sets. The manifest records counts after every step (with a few of the dropped training ids) and a hash of the recipe,
so two runs can be compared by what their data actually was, and one change at a time. Held-out rows only
ever appear as counts.

A filter never decides alone what the data is worth: it does what it was asked and the report says what that
did. A step that takes most of the rows it got, or every row of an answer several rows shared (a label), is
named in the report's ``warnings``, which the training tool repeats first. Nothing is refused for it: a recipe
that keeps 7 rows on purpose may be right, and the person or agent who chose it decides.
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

DEFAULT_FILTERS = ["dedup", "decontaminate", "drop_tool_loops", "max_turns:80", "in_repo", "edits_only", "ended_well"]
SOURCES = ("attempts", "traces", "public")
DATASET_FILTERS = ["dedup", "decontaminate", "format"]
"""A dataset's default recipe: only what is right for any data. Exact duplicates out, nothing close to a held-out
row, well-formed rows. ``near_dedup`` is not in it: several answers to one prompt, paraphrases written on purpose
and classes of short, similar requests are all real training data that a near-duplicate filter would thin, so
it is a choice the recipe makes, not a default."""
CODING_ONLY = {"drop_tool_loops", "edits_only"}
DATASET_ONLY = {"format", "min_chars", "grader", "teacher", "rejection"}


SOURCE_WORDS = {"attempts": "the model's own runs that passed a task's tests",
                "traces": "the person's own agent sessions, once imported",
                "public": "public agent trajectories, once imported"}


def _mix(mix: Any, kind: str) -> dict[str, float]:
    """The mix as shares, or a refusal that names the one thing wrong: a key that is not a source, a share that is
    not a number, a negative share, or nothing with a share above zero."""
    if kind == "dataset":
        example, keys = '{"qa": 0.7, "faq": 0.3}', "dataset names"
    else:
        example = '{"traces": 0.5, "public": 0.5}'
        keys = "the sources " + ", ".join(f"{k} ({w})" for k, w in SOURCE_WORDS.items())
    if not isinstance(mix, dict) or not mix:
        raise ValueError(f"mix maps each source to its share, e.g. {example}; its keys are {keys}")
    if kind != "dataset" and (bad := [k for k in mix if k not in SOURCES]):
        raise ValueError(f"mix keys are {keys}; {', '.join(map(repr, bad))} is not one of them. A public dataset is "
                         "not a key: once imported, its rows come in as public")
    out: dict[str, float] = {}
    for k, v in mix.items():
        try:
            if isinstance(v, bool):
                raise TypeError
            out[k] = float(v)
        except (TypeError, ValueError):
            raise ValueError(f"mix[{k!r}] is a share, a number such as 0.5, not {json.dumps(v, default=str)[:80]}; "
                             "which split, rows or filter of a dataset to take is set when it is imported, not in "
                             "the mix") from None
        if out[k] < 0:
            raise ValueError(f"mix[{k!r}] is {v}: a share is 0 or more")
    if not any(w > 0 for w in out.values()):
        raise ValueError(f"every share in the mix is 0: give at least one a share above 0, e.g. {example}")
    return out


@dataclass
class DataRecipe:
    filters: list[str] = field(default_factory=lambda: list(DEFAULT_FILTERS))
    mix: dict[str, float] | None = None
    seed: int = 0
    upsample: bool = False
    """Whether the mix repeats the rows of a source short for its weight (with replacement) to the size the
    largest source sets, instead of cutting every other source to match the shortest."""
    traces: dict[str, Any] = field(default_factory=dict)
    """Which of the person's trace examples come in, by quality score (``traces.quality``): ``min_score``
    (default 0.5) and ``top`` (keep only the best N). Examples the person chose in the Data tab always come in.
    ``max_share``: most of the examples and loss tokens they may be beside teacher passes (default 0.5,
    ``diagnostics.cap_sessions``)."""

    @classmethod
    def parse(cls, d: dict[str, Any] | None, kind: str = "coding") -> DataRecipe:
        """A recipe from its declared form. ``kind`` is ``coding`` (sources attempts, traces, public) or
        ``dataset`` (sources are dataset names; the dataset filters and presets)."""
        presets = DATASET_PRESETS if kind == "dataset" else PRESETS
        if isinstance(d, str):  # a name: a proven recipe, or one filter
            d = {"preset": d} if d in PRESETS or d in DATASET_PRESETS else {"filters": [d]}
        elif isinstance(d, list):  # a list: the filters
            d = {"filters": d}
        d = d or {}
        if not isinstance(d, dict):
            raise ValueError("a data recipe is {preset} or {filters: [...], mix: {...}, seed}, a preset name, or a "
                             f"list of filters, not {type(d).__name__}")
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
            mix = _mix(mix, kind)
        upsample = d.get("upsample", False)
        if not isinstance(upsample, bool):
            raise ValueError("upsample is true (repeat a short source's rows to fill its weight) or false (the "
                             "default: cut the other sources to match it)")
        return cls(filters=[str(f) for f in filters], mix=mix, seed=int(d.get("seed", 0)), upsample=upsample,
                   traces=traces)

    def to_dict(self) -> dict[str, Any]:
        """The recipe as declared and hashed."""
        body: dict[str, Any] = {"filters": self.filters, "mix": self.mix, "seed": self.seed}
        if self.traces:  # only when set, so recipes written before this field keep their hash
            body["traces"] = self.traces
        if self.upsample:  # the same
            body["upsample"] = True
        return body

    def hash(self) -> str:
        return hashlib.sha256(json.dumps(self.to_dict(), sort_keys=True).encode()).hexdigest()[:12]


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
        "what": "Exact duplicates out, any row close to a held-out row out, malformed rows out.",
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


TEMPLATE_SHARE = 0.1
"""A prompt 3-gram in at least this share of the distinct prompts (and at least five) is template to
``near_dedup``. Lower than the overlap check's 20% (``kernel.integrity.BOILERPLATE_SHARE``) because data often
mixes several instructions, each in a small share of the rows (a handful of task templates, one templated dataset
in a mix). Not lower: a cluster of near copies of one document is also text many rows share, and at a few percent
it would be taken for template and kept. Below this share a template is not seen; the step's warning says so
when it then takes most rows."""


def _template(prompts: list[set[int]]) -> set[int]:
    """The 3-grams ``TEMPLATE_SHARE`` of the distinct prompts (and at least five) share: an instruction, a label
    list or a format line rows repeat, which says nothing about whether two rows ask the same thing."""
    distinct = {frozenset(p) for p in prompts}
    counts: dict[int, int] = {}
    for p in distinct:
        for g in p:
            counts[g] = counts.get(g, 0) + 1
    floor = max(5, TEMPLATE_SHARE * len(distinct))
    return {g for g, c in counts.items() if c >= floor}


def near_dedup(rows: list[Row], arg: str | None, ctx: dict[str, Any]) -> tuple[list[Row], str]:
    """A row whose prompt shares at least ``arg`` (default 0.9) of its word 3-grams with an earlier kept row's
    (Jaccard), judged on each prompt's own words: the template the rows share (``_template``) is left out first,
    so rows that repeat one long instruction around short, different requests are not near duplicates. A prompt
    that is all template is compared whole. Candidates are rows that
    share one of their four smallest hashes (a bottom-k MinHash sketch), then the exact Jaccard decides: no pair
    is compared that has no chance."""
    threshold = float(arg or 0.9)
    if not 0 < threshold <= 1:
        raise ValueError("near_dedup takes a Jaccard threshold between 0 and 1, e.g. near_dedup:0.9")
    whole = [_shingles(_prompt(ex)) for _, ex in rows]
    shared = _template(whole)
    kept: list[Row] = []
    sets: list[set[int]] = []
    by_key: dict[int, list[int]] = {}
    for (src, ex), full in zip(rows, whole):
        sh = (full - shared) or full  # all template: compared whole, so the same bare prompt twice is one
        keys = sorted(sh)[:4]
        cands = {i for k in keys for i in by_key.get(k, [])}
        if sh and any(len(sh & sets[i]) / len(sh | sets[i]) >= threshold for i in cands):
            continue
        for k in keys:
            by_key.setdefault(k, []).append(len(kept))
        sets.append(sh)
        kept.append((src, ex))
    why = f"prompt {threshold:g}+ similar to an earlier row's"
    return kept, why + (" (beyond the template the rows share)" if shared else "")


def _decontaminate_rows(rows: list[Row], heldout: list[tuple[str, str]]) -> list[Row]:
    """The held-out check the training file must pass (``evals.datasets.contamination``), row by row, by its own
    measure (``integrity.HeldoutCheck``): a held-out prompt or reference whose 13-grams are covered 50% or more by
    training rows loses the rows that repeat most of it until it is under (``shed``), so a row that shares one
    phrase with it stays; a held-out prompt takes out rows whose prompt equals it, normalized, whatever its length,
    and a short one rows that hold its own words. The gate learns the prompts' template from the rows the file
    holds, so it is learned again from the rows left until a pass drops nothing: what this step keeps, the gate's
    check passes."""
    from opentrain.kernel.integrity import HeldoutCheck, ngrams, shed, train_side

    sides = [train_side(ex.get("messages")) for _, ex in rows]
    keep = list(range(len(rows)))
    while True:
        check = HeldoutCheck(heldout, [sides[n][1] for n in keep])
        held = list(check.grams.values())
        index: dict[tuple, list[int]] = {}
        for i, g in enumerate(held):
            for x in g:
                index.setdefault(x, []).append(i)
        touched: dict[int, dict[tuple, list[int]]] = {}  # held-out text -> its grams found in training -> rows
        equal: set[int] = set()
        for r, n in enumerate(keep):
            text, _, said = sides[n]
            for x in ngrams(text) if index else ():
                for i in index.get(x, ()):
                    touched.setdefault(i, {}).setdefault(x, []).append(r)
            if not said.isdisjoint(check.prompts) or check.copies.found(text):
                equal.add(r)
        drop = shed(touched, [len(g) for g in held], drop=equal)
        if not drop:
            return [rows[n] for n in keep]
        keep = [n for r, n in enumerate(keep) if r not in drop]


SEALED_N = 8
"""Words in a run a training request must repeat of a sealed task's own text to count towards a copy: shorter
runs ("traceback most recent call last file") are phrases any error output shares."""


def decontaminate(rows: list[Row], arg: str | None, ctx: dict[str, Any]) -> tuple[list[Row], str]:
    """No example whose requests repeat half or more of a sealed task's own words, whatever its source. For a
    dataset's rows: none that overlaps a held-out row (the 13-gram check), reported as a count only. The
    words every generated task shares, and runs most requests on either side share, are left out of the match
    (``_own_part``, ``_sealed_template``)."""
    if "heldout" in ctx:
        return _decontaminate_rows(rows, ctx["heldout"]), "overlaps a held-out row (13-gram check)"
    sealed = ctx.get("sealed_texts") or []
    if not sealed:
        return rows, "repeats a sealed task"
    return _decontaminate_sealed(rows, sealed), (f"repeats half or more of a sealed task's own words "
                                                  f"({SEALED_N}-word runs)")


def _decontaminate_sealed(rows: list[Row], sealed_texts: list[str]) -> list[Row]:
    """The dataset path's coverage rule on coding requests: a sealed task's own words (its text without what most
    requests share) that training requests repeat, in runs of ``SEALED_N`` words or more, are counted; at half or
    more, the requests that repeat most of it are taken out until it is under (``shed``). A sealed task too short
    for a run is taken out only by a request that holds its own words whole (``Copies``)."""
    from opentrain.kernel.integrity import OVERLAP, SHORT_COPY, Copies, _words, ngrams, own_run, shed

    n = SEALED_N
    sealed = [_own_part(t) for t in sealed_texts]
    asks = ["\n".join(_own_part(_user({"messages": [m]})[:4000]) for m in ex.get("messages") or []
                      if m.get("role") == "user") for _, ex in rows]
    template = _sealed_template(sealed, asks)
    index: dict[tuple[str, ...], list[tuple[int, int]]] = {}  # an own n-gram -> (sealed task, where it starts)
    sizes: dict[int, int] = {}
    short: dict[int, list[str]] = {}
    for i, text in enumerate(sealed):
        w = _words(text)
        shared = [False] * len(w)
        for p in range(len(w) - n + 1):
            if tuple(w[p:p + n]) in template:
                shared[p:p + n] = [True] * n
        own = {p for p in range(len(w) - n + 1) if not any(shared[p:p + n])}
        words_own = {q for p in own for q in range(p, p + n)}
        if words_own:
            sizes[i] = len(words_own)
            for p in own:
                index.setdefault(tuple(w[p:p + n]), []).append((i, p))
        elif len(run := own_run(text, template, n)) >= SHORT_COPY:
            short[i] = run
    touched: dict[int, dict[int, list[int]]] = {}  # sealed task -> its own word -> requests that repeat it
    copies, equal = Copies(short), set()
    for r, ask in enumerate(asks):
        for g in ngrams(ask, n) if index else ():
            for i, p in index.get(g, ()):
                for q in range(p, p + n):
                    touched.setdefault(i, {}).setdefault(q, []).append(r)
        if copies.found(ask):
            equal.add(r)
    drop = shed(touched, sizes, OVERLAP, drop=equal)
    return [row for r, row in enumerate(rows) if r not in drop]


def _sealed_template(sealed: list[str], asks: list[str]) -> set[tuple[str, ...]]:
    """Runs of ``SEALED_N`` words that are a template, not one task: in a fifth or more of the distinct sealed tasks,
    or of the requests on both sides together when two or more sealed tasks have them too (``template_of``: requests
    that each wrap one sealed task never make its words a template), or in half or more of three or more sealed
    tasks (a few tasks from one generator)."""
    from opentrain.kernel.integrity import _words, template_of

    out = template_of(sealed, asks, SEALED_N)
    if len(sealed) >= 3:
        counts: dict[tuple[str, ...], int] = {}
        for t in sealed:
            w = _words(t)
            for g in {tuple(w[p:p + SEALED_N]) for p in range(len(w) - SEALED_N + 1)}:
                counts[g] = counts.get(g, 0) + 1
        out |= {g for g, c in counts.items() if c * 2 >= len(sealed)}
    return out


def _own_part(text: str) -> str:
    """A task's request without the words every generated task shares (its fixed opening line and the
    "The failure:" label): a training task repeats them by construction, so they say nothing about a leak. What is
    left to match is the task's own part: the failing tests, the error, a replayed commit's request."""
    from opentrain.data.synth import INSTRUCTION_HEAD

    return (text or "").replace(INSTRUCTION_HEAD, " ").replace("The failure:", " ")


def _common_grams(sealed: list[str]) -> set[str]:
    """Word runs in half or more of three or more sealed texts: another template's boilerplate, not one task."""
    from opentrain.recipes.research import _shingles

    if len(sealed) < 3:
        return set()
    counts: dict[str, int] = {}
    for t in sealed:
        for g in _shingles(t):
            counts[g] = counts.get(g, 0) + 1
    return {g for g, c in counts.items() if c * 2 >= len(sealed)}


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
    """Coding work only. A request-level example is kept when it changes a file (``traces_sft.is_edit``: an edit
    or write, or a shell command that writes a file in the repo). A whole session is kept
    when any of its requests changes a file, and then only those requests are trained on: the others (a
    question, a status check, "what's my wifi password") stay in as context the model reads, never as
    turns it learns to produce."""
    from opentrain.recipes.data.traces_sft import is_edit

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


# ---------------------------------------------------------------- filters for a dataset's rows


def _answer(ex: dict[str, Any]) -> str | None:
    msgs = ex.get("messages") or []
    return msgs[-1].get("content") if msgs and msgs[-1].get("role") == "assistant" else None


def fmt(rows: list[Row], arg: str | None, ctx: dict[str, Any]) -> tuple[list[Row], str]:
    """Rows a trainer can learn from: turns in order (system first, then user and assistant taking turns),
    no empty turn, and an answer that is not the prompt repeated. A row with no answer yet is left alone.

    An agent session is in order too: a reply that only calls tools has no text, its tool results follow it
    (several in a row when it called several tools at once), and a tool may print nothing."""
    def ok(ex: dict[str, Any]) -> bool:
        msgs = [m for m in ex.get("messages") or [] if m.get("role") != "system"]
        if not msgs or msgs[0].get("role") != "user" or any(m.get("role") == "system" for m in
                                                               (ex.get("messages") or [])[1:]):
            return False
        calling = False  # the last reply called tools, so tool results may follow
        for prev, m in zip([None, *msgs], msgs):
            role = m.get("role")
            if role == "tool":
                if not calling:
                    return False
                continue
            if prev is not None and prev.get("role") == role:
                return False
            calling = role == "assistant" and bool(m.get("tool_calls"))
            if not _content(m).strip() and not calling:
                return False
        ans = _answer(ex)
        return ans is None or " ".join(_content(msgs[-1]).split()) != " ".join(_prompt(ex).split())
    return [(s, ex) for s, ex in rows if ok(ex)], "turns out of order, an empty turn, or the prompt as its answer"


LABEL_SHARE = 0.25
"""Answers are labels when the distinct ones are at most this share of the rows (a classifier, yes/no, a score):
then an answer several rows give is a class, and a step that removes all of its rows is worth saying."""


def _norm_answer(a: str | None) -> str | None:
    return " ".join(a.split()) if isinstance(a, str) and a.strip() else None


def labels(rows: list[Row]) -> set[str]:
    """The answers that are labels: when the rows' distinct answers are few (``LABEL_SHARE``), every answer at least
    two rows give. Empty otherwise: free-form answers have no labels, and a repeated reply there is just repeated."""
    counts: dict[str, int] = {}
    for _, ex in rows:
        a = _norm_answer(_answer(ex))
        if a is not None:
            counts[a] = counts.get(a, 0) + 1
    answered = sum(counts.values())
    if not answered or len(counts) > max(2, LABEL_SHARE * answered):
        return set()
    return {a for a, c in counts.items() if c >= 2}


def min_chars(rows: list[Row], arg: str | None, ctx: dict[str, Any]) -> tuple[list[Row], str]:
    """Answers shorter than ``arg`` characters out, as asked. It cannot tell a cut-off reply from a short label
    (``no``, ``42``, ``age_limit``), so it does not guess: a label it takes out whole is named in the recipe's
    warnings (``warnings_of``), before anything is paid for."""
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
}


SNIPPET = 160
"""Characters of a row's request or answer a manifest keeps as an example: enough to recognise it, never the row."""
SCAN = 200
"""Rows (from the front) each step compares before and after, to show a few it rewrote: bounded, so cheap."""
NO_TEXT = {"decontaminate", "sealed"}
"""Steps whose dropped rows are shown as ids only: a row taken out for matching held-out work would show it."""
MOST = 0.5
"""A step that takes at least this share of the rows it got (and ``MOST_FLOOR`` or more) is named in the warnings."""
MOST_FLOOR = 10
LOST_SHOWN = 8
"""Answers named per step when a step took every row of several: the rest are counted."""


def _answers(rs: list[Row]) -> dict[str, int]:
    out: dict[str, int] = {}
    for _, ex in rs:
        a = _norm_answer(_answer(ex))
        if a is not None:
            out[a] = out.get(a, 0) + 1
    return out


def _lost(before: list[Row], after: list[Row]) -> list[str]:
    """Answers at least two rows gave before a step and none give after it: a label the step took out whole.
    Only when the answers are labels at all (``labels``); a free-form answer repeated twice is a duplicate."""
    keep = labels(before)
    if not keep:
        return []
    now = _answers(after)
    return sorted(a for a in keep if not now.get(a))


def warnings_of(steps: list[dict[str, Any]], total_in: int) -> list[str]:
    """What a person should look at before training on this set, in plain words: steps that took most of what
    they got, and labels a step took out whole. Advice, never a refusal."""
    out = []
    for s in steps:
        if s.get("step") == "mix" and s.get("capped_by"):
            got, kept, by = s["weighted_in"], s["weighted_kept"], s["capped_by"]
            if got - kept >= MOST_FLOOR and (got - kept) / got >= MOST:
                out.append(f"mix kept {kept} of {got} rows; source {by['source']} capped it: its {by['rows']} rows "
                           f"at weight {by['weight']:g} set the size, so every other source was cut to match. Give "
                           f"{by['source']} more rows, lower the other weights, or set upsample: true to repeat "
                           f"{by['source']}'s rows instead")
            continue
        if s.get("step") in ("in", "mix") or not s.get("dropped"):
            continue
        got = s["dropped"] + sum((s.get("kept") or {}).values()) - int(s.get("added") or 0)
        took = s.get("net_dropped", s["dropped"])  # a step that rewrites rows loses only what it did not replace
        if "net_dropped" in s:
            got = took + sum((s.get("kept") or {}).values())
        if got and took >= MOST_FLOOR and took / got >= MOST:
            out.append(f"{s['step']} took {took} of the {got} rows it got ({took / got:.0%}): "
                       f"{s['why']}. If that is not what it was meant to do, change or drop the step")
        lost = s.get("labels_lost")
        if lost:
            names = s.get("labels_lost_names") or []
            said = f": {', '.join(names)}{', ...' if lost > len(names) else ''}" if names else ""
            out.append(f"{s['step']} took every row of {lost} answer{'s' if lost != 1 else ''} several rows "
                       f"gave{said}; a model trained on this never sees {'them' if lost != 1 else 'it'}")
    kept_total = sum((steps[-1].get("kept") or {}).values()) if steps else 0
    if total_in and out:
        out.append(f"{kept_total} of {total_in} rows are left for training")
    return out


def _snip(text: str) -> str:
    text = " ".join(str(text or "").split())
    return text if len(text) <= SNIPPET else text[:SNIPPET - 1] + "…"


def _content(m: dict[str, Any]) -> str:
    c = m.get("content")
    return c if isinstance(c, str) else "".join(p.get("text", "") for p in c or [] if isinstance(p, dict))


def view(ex: dict[str, Any]) -> dict[str, Any]:
    """A row in a few words for a manifest: its request and answer cut short, its turns, and how many of its
    replies are learned from (a step that keeps a row may still turn replies into context only)."""
    msgs = [m for m in ex.get("messages") or [] if m.get("role") != "system"]
    replies = [m for m in msgs if m.get("role") == "assistant"]
    return {"ask": _snip(_user(ex)), "answer": _snip(_content(replies[-1])) if replies else "",
            "turns": len(msgs), "learned_replies": sum(m.get("train", True) is not False for m in replies)}


def _row_hash(ex: dict[str, Any]) -> str:
    return hashlib.sha256(json.dumps(ex, sort_keys=True, default=str).encode()).hexdigest()


def split_id(heldout_ids: Any) -> str:
    """The held-out split as an id: a hash of its sorted ids, the same one a job's frozen snapshot records
    (``heldout_sha256``), cut to 16 characters. Two builds with the same split id held out the same work."""
    return hashlib.sha256("\n".join(sorted(str(i) for i in heldout_ids)).encode()).hexdigest()[:16]


def apply(recipe: DataRecipe, rows: list[Row], ctx: dict[str, Any] | None = None) -> tuple[list[Row], dict[str, Any]]:
    """Run the recipe; return the rows kept and a report: counts in, after each step, out, per source, and
    for each step a few of the rows it dropped (training ids: the rows in are only ever training rows).
    ``ctx["require"]`` is a last check before the mix, ``(step, keep, why)``: a dataset row with no answer.

    The report also says what went in (``source_snapshots``: rows and a content hash per source), the held-out
    split it was built against (``split``, from ``ctx["split"]``), the grader (``ctx["grader"]``) and whether the
    overlap check ran. Each step that dropped rows keeps up to two of them as ``samples`` ({id, ask}); a step
    that rewrote rows it kept (replies made context only, an answer replaced) keeps up to three ``changes``
    ({id, before, after}). Held-out rows never reach here; rows dropped for matching one show ids only."""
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

    def step(name: str, before: list[Row], after: list[Row], why: str,
             seen: dict[int, tuple[Row, dict[str, Any]]] | None = None) -> dict[str, Any]:
        left = {id(ex) for _, ex in after}
        gone = [r for r in before if id(r[1]) not in left]
        new = len(after) - (len(before) - len(gone))
        out = {"step": name, "dropped": len(gone), "why": why, "kept": count(after)}
        had = {id(ex) for _, ex in before}
        made = sum(id(ex) not in had for _, ex in after)  # rows a step wrote in place of others (rejection)
        if made:
            out["net_dropped"] = max(0, len(before) - len(after))
        lost = _lost(before, after) if gone and not made else []  # rewritten answers are not lost labels
        if lost:  # held-out matches are counted only: naming an answer could say which row it was
            out["labels_lost"] = len(lost)
            if name.partition(":")[0] not in NO_TEXT:
                out["labels_lost_names"] = [_snip(a) for a in lost[:LOST_SHOWN]]
        ids = [x for x in (rid(*r) for r in gone[:5]) if x]
        if ids:
            out["examples"] = ids
        if gone:
            plain = name.partition(":")[0] not in NO_TEXT
            out["samples"] = [{"id": rid(*r), **({"ask": _snip(_user(r[1]))} if plain else {})} for r in gone[:2]]
        if new:
            out["added"] = new
        if seen:
            by_id = {str(r[1].get("id")): v for r, v in seen.values() if r[1].get("id") is not None}
            changes = []
            for src, ex in after:
                if len(changes) >= 3:
                    break
                was = seen.get(id(ex))
                if was is None and isinstance(ex.get("id"), str) and "~" in ex["id"]:  # a row a step made from one
                    was = (None, by_id.get(ex["id"].rsplit("~", 1)[0]))
                    was = was if was[1] is not None else None
                if was is None:
                    continue
                now = view(ex)
                if now != was[1]:
                    changes.append({"id": rid(src, ex), "before": was[1], "after": now})
            if changes:
                out["changes"] = changes
        return out

    def look(rs: list[Row]) -> dict[int, tuple[Row, dict[str, Any]]]:
        return {id(r[1]): (r, view(r[1])) for r in rs[:SCAN]}

    snapshots: dict[str, dict[str, Any]] = {}
    hashes: dict[str, list[str]] = {}
    for src, ex in rows:
        hashes.setdefault(src, []).append(_row_hash(ex))
    for src, hs in hashes.items():
        snapshots[src] = {"rows": len(hs), "id": hashlib.sha256("\n".join(sorted(hs)).encode()).hexdigest()[:16]}

    steps = [{"step": "in", "kept": count(rows)}]
    cleaned = None  # the rows as the held-out decontaminate step left them
    for f in recipe.filters:
        name, _, arg = f.partition(":")
        before, seen = rows, look(rows)
        rows, why = FILTERS[name](rows, arg or None, ctx)
        steps.append(step(f, before, rows, why, seen))
        if name == "decontaminate" and ctx.get("heldout"):
            cleaned = [id(ex) for _, ex in rows]
    if ctx.get("require"):
        name, keep, why = ctx["require"]
        before, rows = rows, [r for r in rows if keep(r[1])]
        steps.append(step(name, before, rows, why))
    if recipe.mix:
        rng = random.Random(recipe.seed)
        have = count(rows)
        weights = {s: w for s, w in recipe.mix.items() if w > 0}
        sizes = {s: have[s] / w for s, w in weights.items() if have.get(s, 0)}
        total = (max if recipe.upsample else min)(sizes.values(), default=0)
        by: dict[str, list[Row]] = {}
        for r in rows:
            by.setdefault(r[0], []).append(r)
        out: list[Row] = []
        repeated: dict[str, int] = {}
        for s, items in by.items():
            take = len(items) if s not in weights else round(total * weights[s])
            if s in recipe.mix and recipe.mix[s] == 0:
                take = 0
            if take <= len(items):
                out += rng.sample(items, take)
            else:  # upsample: every row once, then rows drawn again at random
                out += items + rng.choices(items, k=take - len(items))
                repeated[s] = take - len(items)
        before, rows = rows, out
        mixed = step("mix", before, rows, f"weights {recipe.mix}" + (", short sources repeated" if repeated else ""))
        if repeated:
            mixed["repeated"] = repeated
        elif len(sizes) > 1:  # which source set the size, and how much of the weighted rows it left
            short = min(sizes, key=lambda s: (sizes[s], s))
            mixed.update(capped_by={"source": short, "rows": have[short], "weight": weights[short]},
                         weighted_in=sum(have[s] for s in sizes),
                         weighted_kept=sum(1 for s, _ in rows if s in sizes))
        steps.append(mixed)
    if cleaned is not None and [id(ex) for _, ex in rows] != cleaned:
        # later steps and the mix changed the rows, and with them the template the gate learns from the file:
        # checked again on what goes in, so the decontaminated set passes the gate's check
        before, rows = rows, _decontaminate_rows(rows, ctx["heldout"])
        if len(rows) < len(before):
            steps.append(step("decontaminate", before, rows, "overlaps a held-out row in the rows the later steps "
                              "and the mix left (13-gram check)"))
    decos = [s for s in steps if s["step"] == "decontaminate"]
    overlap = {"ran": bool(decos) and bool(ctx.get("heldout") or ctx.get("sealed_texts")),
               "dropped": sum(s.get("dropped", 0) for s in decos), "method": decos[0]["why"] if decos else None}
    warned = warnings_of(steps, sum(steps[0]["kept"].values()))
    return rows, {"recipe": recipe.to_dict(), "recipe_hash": recipe.hash(), "steps": steps, "out": count(rows),
                  **({"warnings": warned} if warned else {}),
                  "source_snapshots": snapshots, "overlap_check": overlap,
                  **({"split": ctx["split"]} if ctx.get("split") else {}),
                  **({"grader": ctx["grader"]} if ctx.get("grader") else {})}


MANIFEST_KEYS = ("source_snapshots", "split", "grader", "overlap_check", "warnings")
"""What a built training set's manifest keeps from the recipe's report beside its steps (``manifest_fields``)."""


def manifest_fields(report: dict[str, Any] | None) -> dict[str, Any]:
    """The report's identity fields for a manifest: source snapshot ids, split id, grader, the overlap check."""
    return {k: report[k] for k in MANIFEST_KEYS if (report or {}).get(k) is not None}


def sealed_texts(state: Any) -> list[str]:
    from opentrain.data.tasks import HeldoutStore

    try:
        return [t.instruction for t in HeldoutStore(state)]
    except Exception:  # noqa: BLE001 - no sealed tasks: nothing to compare against
        return []

