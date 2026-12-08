"""Recipes from the literature: what the research subagent hands back, and the limits it works within.

The research subagent reads papers, model cards and dataset cards in its own session and returns a short
ranked table of recipes: each row ties a measured result to the exact recipe that got it (data, method,
settings) and maps it onto what OpenTrain can run. The main agent turns the top row into the plan's
training step and cites it there, so a recipe is never a vague "papers suggest".

This module holds what does not need the tool framework:

- ``Report`` and ``check_report``: the table's shape, refused with a plain reason when a row has no source,
  no number, or no mapping, or the whole thing is too long to read;
- ``render`` and ``page``: the table as text for the chat and as a page for the Live tab;
- ``Budget``: what one research session may read (calls, characters, no repeats), kept on its session so it
  holds whatever engine runs the subagent;
- ``measured``: whether OpenTrain's own runs already measured a recipe for this kind of task at this size,
  which decides whether research comes before the first paid run.
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import asdict, dataclass, field
from typing import Any

from opentrain.recipes.defaults import METHODS

MAX_ROWS = 6
MAX_WORDS = 800
"""The table, the first pick and the evidence note together: longer than a screen and nobody reads it."""

EVIDENCE = ("strong", "medium", "weak")
FORMAT_MATCH = ("yes", "partly", "no")


class ReportError(ValueError):
    pass


@dataclass
class Row:
    source: str
    """The paper, card or repo, as a short name."""
    url: str
    result: str
    """What it measured, with the number: '34.4% on SWE-bench Verified (from 7.0%)'."""
    data: str
    """What it trained on: kind, size, where from."""
    format_match: str
    """Whether that data has the shape ours has: yes, partly, no (and why, in ``data``)."""
    method: str
    """The method and settings as the source states them."""
    why: str
    """What made it work, in the source's own ablation or analysis."""
    run_as: dict[str, Any]
    """The same recipe in OpenTrain's terms: method (sft, rejection, opd, rl) and any of rank, lr, epochs,
    max_tokens, trainer, teacher, notes."""
    evidence: str = "medium"


@dataclass
class Report:
    question: str
    rows: list[Row]
    try_first: str
    """Which row to run first and why, in two or three sentences."""
    thin: str = ""
    """When the evidence is thin (no measured result at this size, only other tasks), say so here."""
    dropped: str = ""
    """What was read and left out, in a line, so the person knows it was looked at."""
    trigger: str = "before_first_run"

    def public(self) -> dict[str, Any]:
        return asdict(self)


def _words(*texts: str) -> int:
    return sum(len(str(t).split()) for t in texts)


def _text(v: Any, name: str, i: int | None = None, cap: int = 400) -> str:
    s = " ".join(str(v or "").split())
    where = f"row {i + 1}: " if i is not None else ""
    if not s:
        raise ReportError(f"{where}{name} is missing")
    if len(s) > cap:  # refused, not cut: a cell cut mid-sentence says something it did not mean
        raise ReportError(f"{where}{name} is too long ({len(s)} characters): say it in under {cap}")
    return s


def check_report(payload: dict[str, Any]) -> Report:
    """A report as the subagent sent it, checked: every row a source with a link, a measured result with a
    number, the recipe, and how OpenTrain would run it. Raises ``ReportError`` saying what to fix."""
    rows_in = payload.get("rows")
    if not isinstance(rows_in, list) or not rows_in:
        raise ReportError("rows is a list of 1 to 6 recipes, best first")
    if len(rows_in) > MAX_ROWS:
        raise ReportError(f"at most {MAX_ROWS} rows: keep the best, merge rows that are the same change")
    rows = []
    for i, r in enumerate(rows_in):
        if not isinstance(r, dict):
            raise ReportError(f"row {i + 1} is an object")
        url = _text(r.get("url"), "url", i)
        if not re.match(r"https?://", url):
            raise ReportError(f"row {i + 1}: url is the link to the source (https://...)")
        result = _text(r.get("result"), "result", i)
        if not re.search(r"\d", result):
            raise ReportError(f"row {i + 1}: result needs the number it measured, on what ('41% on X, from 23%')")
        run_as = r.get("run_as")
        if not isinstance(run_as, dict) or run_as.get("method") not in METHODS:
            raise ReportError(f"row {i + 1}: run_as.method is one of {', '.join(METHODS)}: how OpenTrain would run it")
        fm = str(r.get("format_match") or "").strip().lower()
        if fm not in FORMAT_MATCH:
            raise ReportError(f"row {i + 1}: format_match is yes, partly or no: does their data have our shape?")
        ev = str(r.get("evidence") or "medium").strip().lower()
        if ev not in EVIDENCE:
            raise ReportError(f"row {i + 1}: evidence is strong, medium or weak")
        rows.append(Row(source=_text(r.get("source"), "source", i, 120), url=url[:300], result=result,
                        data=_text(r.get("data"), "data", i), format_match=fm,
                        method=_text(r.get("method"), "method", i), why=_text(r.get("why"), "why", i),
                        run_as={k: v for k, v in run_as.items() if v not in (None, "")}, evidence=ev))
    report = Report(question=_text(payload.get("question"), "question", cap=300), rows=rows,
                    try_first=_text(payload.get("try_first"), "try_first", cap=600),
                    thin=str(payload.get("thin") or "").strip()[:400],
                    dropped=str(payload.get("dropped") or "").strip()[:300],
                    trigger=str(payload.get("trigger") or "before_first_run"))
    n = _words(report.question, report.try_first, report.thin, report.dropped,
               *(f"{r.source} {r.result} {r.data} {r.method} {r.why} {_run_as(r.run_as)}" for r in rows))
    if n > MAX_WORDS:
        raise ReportError(f"{n} words: keep it under {MAX_WORDS}. Cut rows that add nothing and shorten the cells")
    return report


def _run_as(run_as: dict[str, Any]) -> str:
    keys = ("method", "rank", "lr", "epochs", "max_tokens", "trainer", "teacher")
    parts = [f"{k} {run_as[k]}" for k in keys if k in run_as and k != "method"]
    head = str(run_as.get("method", ""))
    extra = str(run_as.get("notes") or "").strip()
    return ", ".join([head, *parts]) + (f"; {extra}" if extra else "")


def label(i: int) -> str:
    """How the plan cites a row: R1, R2, ..."""
    return f"R{i + 1}"


COLUMNS = ["", "Source", "Result", "Data (our shape?)", "Method", "What made it work", "Run here as", "Evidence"]


def table_rows(report: Report) -> list[list[str]]:
    return [[label(i), f"[{r.source}]({r.url})", r.result, f"{r.data} ({r.format_match})", r.method, r.why,
             _run_as(r.run_as), r.evidence] for i, r in enumerate(report.rows)]


def render(report: Report) -> str:
    """The table as text for the chat: the same rows as the page."""
    def cell(s: str) -> str:
        return str(s).replace("|", "/").replace("\n", " ")

    lines = ["| # | " + " | ".join(COLUMNS[1:]) + " |", "|" + "---|" * len(COLUMNS)]
    for row in table_rows(report):
        lines.append("".join(f"| {cell(c)} " for c in row) + "|")
    out = [f"Question: {report.question}", "", *lines, "", f"Try first: {report.try_first}"]
    if report.thin:
        out.append(f"Evidence is thin: {report.thin}")
    if report.dropped:
        out.append(f"Read and left out: {report.dropped}")
    return "\n".join(out)


def page(report: Report) -> dict[str, Any]:
    """The page for the chat's Live tab: the question, the table, the first pick, what was thin."""
    blocks: list[dict[str, Any]] = [
        {"type": "text", "text": f"**Question.** {report.question}"},
        {"type": "table", "title": "Recipes, best first", "columns": COLUMNS, "rows": table_rows(report)},
        {"type": "callout", "tone": "info", "title": f"Try first: {label(0)}" if report.rows else "Try first",
         "text": report.try_first},
    ]
    if report.thin:
        blocks.append({"type": "callout", "tone": "warn", "title": "The evidence is thin", "text": report.thin})
    if report.dropped:
        blocks.append({"type": "text", "text": f"Read and left out: {report.dropped}"})
    top = report.rows[0]
    return {"kind": "research_recipes", "title": "Recipes from the literature",
            "summary": f"{len(report.rows)} recipe{'s' if len(report.rows) != 1 else ''}; first pick "
                       f"{label(0)}: {top.source}, {_run_as(top.run_as)}.",
            "blocks": blocks}


# ------------------------------------------------------------------ the session's reading budget


@dataclass
class Budget:
    """What one research session may read. Kept on the session (``metadata.research_budget``), so it holds
    whichever engine runs the subagent. Every read counts; past the warning share each result says how much
    is left; at the limit reads are refused and only the report remains. The same read twice is refused:
    the first result is already in the subagent's context."""

    calls: int = 0
    chars: int = 0
    seen: list[str] = field(default_factory=list)

    MAX_CALLS = 24
    MAX_CHARS = 150_000
    WARN = 0.75

    @classmethod
    def load(cls, meta: dict[str, Any] | None) -> Budget:
        d = (meta or {}).get("research_budget") or {}
        return cls(calls=int(d.get("calls") or 0), chars=int(d.get("chars") or 0), seen=list(d.get("seen") or []))

    def dump(self) -> dict[str, Any]:
        return {"calls": self.calls, "chars": self.chars, "seen": self.seen[-200:]}

    @staticmethod
    def key(tool: str, args: dict[str, Any]) -> str:
        norm = json.dumps({k: v for k, v in sorted(args.items()) if v not in (None, "", [])}, sort_keys=True,
                          default=str).lower()
        return hashlib.sha1(f"{tool}:{norm}".encode()).hexdigest()[:16]

    def used(self) -> float:
        return max(self.calls / self.MAX_CALLS, self.chars / self.MAX_CHARS)

    def refuse(self, tool: str, args: dict[str, Any]) -> str | None:
        """Why this read may not run, or None."""
        if self.used() >= 1:
            return ("Reading budget spent. Write the report now with what you have (recipes_report); say in `thin` "
                    "what you could not confirm.")
        if self.key(tool, args) in self.seen:
            return "You already read exactly this; its result is above. Use it, or read something else."
        return None

    def charge(self, tool: str, args: dict[str, Any], chars: int) -> str:
        """Count a read; return the note to add to its result (empty while there is room)."""
        self.calls += 1
        self.chars += max(0, int(chars))
        self.seen.append(self.key(tool, args))
        u = self.used()
        left = max(0, self.MAX_CALLS - self.calls)
        if u >= 1:
            return "Reading budget spent with this read. Write the report now (recipes_report)."
        if u >= 0.9:
            return f"About 10% of the reading budget left ({left} reads). Stop searching; write the report next."
        if u >= self.WARN:
            return f"A quarter of the reading budget left ({left} reads). Read only what decides the top rows."
        return ""


# ------------------------------------------------------------------ what our own runs have measured


@dataclass(frozen=True)
class Measured:
    kind: str
    """A dataset task kind (``dataset_recipes.KINDS``) or ``coding`` for agent work in repos."""
    family: str
    """A regex over the base model's id."""
    min_b: float
    max_b: float
    method: str
    gained: bool
    note: str


MEASURED = (
    Measured("label", r"(?i)qwen", 0.3, 1.0, "sft", True,
             "support tickets to 4 labels, Qwen2.5-0.5B: 42% to 96-100% on 24 sealed rows"),
    Measured("label", r"(?i)qwen", 2.0, 6.0, "sft", False,
             "medical multiple choice, Qwen3.5-4B: 76% to 70% (letters teach format, not medicine)"),
    Measured("reason", r"(?i)qwen", 0.5, 1.0, "rl", False,
             "GSM8K GRPO, Qwen3.5-0.8B: did not finish in budget; a 3-step smoke moved reward 19% to 25%"),
)
"""OpenTrain's own measured runs (docs/RECIPES.md). A recipe counts as measured for a task kind and model size
only when one of these gained there; anything else is a starting point, and research comes first."""


def _size_b(model: str) -> float | None:
    m = re.search(r"(\d+(?:\.\d+)?)\s*[bB](?![a-zA-Z])", model.split("/")[-1])
    return float(m.group(1)) if m else None


def measured(kind: str, base_model: str) -> dict[str, Any]:
    """Whether a recipe for this task kind at this model size has been measured to work here, with what was
    measured nearby: ``{"measured": bool, "nearby": [notes]}``."""
    size = _size_b(base_model)
    nearby = [m for m in MEASURED if m.kind == kind and re.search(m.family, base_model)]
    hit = [m for m in nearby if m.gained and size is not None and m.min_b <= size <= m.max_b]
    return {"measured": bool(hit), "nearby": [m.note for m in nearby],
            "size_b": size, "kind": kind}
