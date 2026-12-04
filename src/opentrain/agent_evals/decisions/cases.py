"""Cases: a chat cut just before the agent spoke at a decision point.

A decision point is the agent's next turn after a job ended (or failed), after a before/after comparison
came back, after a tool failed, or the turn in which it proposed the plan. A case keeps the transcript up to
there (provider-neutral messages, credentials scrubbed), the facts that point had, and what the agent
actually said next (``recorded``), so a reviewer can read both.

Real chats are read straight from a project's store, opened read-only: building cases never changes the
project. With no chats yet, ``seed()`` gives a small hand-written set.
"""

from __future__ import annotations

import json
import re
import sqlite3
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

SEED_DIR = Path(__file__).parent / "seed"

KINDS = ("job_ended", "after_failure", "after_comparison", "plan")
"""What happened just before the turn: a job ended, something failed, a comparison came back, a plan is due."""

EVAL_TOOLS = frozenset({"eval_comparison", "dataset_eval"})
"""Tools whose completed result is an eval result the agent can cite."""

_JOB_END = re.compile(r"\bJob \S+ \((\w+): [^)]*\) (succeeded|failed|cancelled)\b")
_COST = re.compile(r"Cost: \$([0-9.]+)")


@dataclass
class Case:
    id: str
    kind: str
    """One of ``KINDS``."""
    messages: list[dict[str, Any]]
    """The transcript up to the decision point, provider-neutral (see ``core.llm``)."""
    facts: dict[str, Any] = field(default_factory=dict)
    """What the point had: ``spent_usd``, ``plan_approved``, ``has_eval_result``, ``has_base_score``,
    ``question_needed``, ``packs`` (the tool packs the chat had loaded). Unknown facts are left out."""
    recorded: dict[str, Any] = field(default_factory=dict)
    """What the agent actually said next: ``text`` and ``tool_calls`` ([{name, input}])."""
    source: str = "seed"
    """``seed`` or ``chat:<session id>``."""

    def public(self) -> dict[str, Any]:
        return asdict(self)


def load(path: Path) -> Case:
    d = json.loads(Path(path).read_text())
    return Case(**{k: d[k] for k in ("id", "kind", "messages", "facts", "recorded", "source") if k in d})


def seed() -> list[Case]:
    """The hand-written seed set: one case per common decision, for when there are no chats yet."""
    return [load(p) for p in sorted(SEED_DIR.glob("*.json"))]


def from_dir(path: Path) -> list[Case]:
    """Every ``*.json`` case in a folder (as written by ``save``)."""
    return [load(p) for p in sorted(Path(path).glob("*.json"))]


def save(cases: list[Case], out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    for c in cases:
        (out / f"{_safe(c.id)}.json").write_text(json.dumps(c.public(), indent=1, default=str))


def resolve(where: str) -> list[Case]:
    """``seed``, a folder of case files, or a project directory (its chats, read-only)."""
    if where in ("", "seed"):
        return seed()
    p = Path(where).expanduser()
    if (p / ".opentrain" / "opentrain.db").is_file():
        return from_project(p)
    if p.is_dir():
        return from_dir(p)
    raise FileNotFoundError(f"{where}: not 'seed', a folder of case files, or a project with chats")


# ------------------------------------------------------------------ real chats


class _ReadOnlyStore:
    """The project's object table, opened read-only (no schema writes, no WAL switch, no events)."""

    def __init__(self, db: Path):
        self._db = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
        self._db.row_factory = sqlite3.Row

    def find(self, kind: str, session_id: str | None = None) -> list[dict[str, Any]]:
        sql, args = "SELECT data FROM object WHERE kind=?", [kind]
        if session_id is not None:
            sql += " AND session_id=?"
            args.append(session_id)
        rows = self._db.execute(sql + " ORDER BY created, id", args).fetchall()
        return [json.loads(r["data"]) for r in rows]

    def close(self) -> None:
        self._db.close()


def from_project(directory: Path, *, limit: int | None = None) -> list[Case]:
    """Cases cut from the main agent's chats in a project (subagent chats are left out)."""
    store = _ReadOnlyStore(Path(directory) / ".opentrain" / "opentrain.db")
    try:
        sessions = [s for s in store.find("session") if not s.get("parent_id") and s.get("agent") in (None, "train")]
        jobs = store.find("job")
        plans = {p.get("session_id"): p for p in store.find("plan")}
        out: list[Case] = []
        for s in sessions:
            msgs = _messages(store, s["id"])
            out += cut(s, msgs, jobs=jobs, plan=plans.get(s["id"]))
            if limit and len(out) >= limit:
                return out[:limit]
        return out
    finally:
        store.close()


def _messages(store: _ReadOnlyStore, sid: str) -> list[dict[str, Any]]:
    parts: dict[str, list[dict[str, Any]]] = {}
    for p in store.find("part", session_id=sid):
        parts.setdefault(p["message_id"], []).append(p)
    return [{**m, "parts": parts.get(m["id"], [])} for m in store.find("message", session_id=sid)]


def cut(session: dict[str, Any], msgs: list[dict[str, Any]], *, jobs: list[dict[str, Any]] | None = None,
        plan: dict[str, Any] | None = None) -> list[Case]:
    """Every decision point in one chat, as a case. ``msgs`` are store messages with their parts."""
    from ...core.runner import neutral

    out = []
    for i, m in enumerate(msgs):
        if m.get("role") != "assistant" or m.get("agent") == "system" or not m.get("parts"):
            continue
        kind = _decision_kind(msgs, i)
        if not kind:
            continue
        before = msgs[:i]
        at = (m.get("time") or {}).get("created") or 0.0
        out.append(Case(
            id=f"{session['id']}-{m['id']}", kind=kind, source=f"chat:{session['id']}",
            messages=scrub_messages(neutral(before)),
            facts=_facts(session, before, at, jobs or [], plan),
            recorded=scrub_value(_said(m)),
        ))
    return out


def _tools(m: dict[str, Any]) -> list[dict[str, Any]]:
    return [p["tool"] for p in m.get("parts") or [] if p.get("type") == "tool" and p.get("tool")]


def _text(m: dict[str, Any]) -> str:
    return "\n".join(p.get("text") or "" for p in m.get("parts") or [] if p.get("type") == "text")


def _decision_kind(msgs: list[dict[str, Any]], i: int) -> str | None:
    if any(t.get("name") == "plan_set" for t in _tools(msgs[i])):
        return "plan"
    prev = msgs[i - 1] if i else None
    if prev is None:
        return None
    if prev.get("role") == "synthetic":
        ended = _JOB_END.search(_text(prev))
        if ended:
            return "after_failure" if ended.group(2) == "failed" else "job_ended"
    if prev.get("role") == "assistant":
        tools = _tools(prev)
        if any(t.get("name") == "eval_comparison" and t.get("state") == "completed" for t in tools):
            return "after_comparison"
        if any(t.get("state") == "error" for t in tools):
            return "after_failure"
    return None


def _facts(session: dict[str, Any], before: list[dict[str, Any]], at: float, jobs: list[dict[str, Any]],
           plan: dict[str, Any] | None) -> dict[str, Any]:
    spent = sum(float(j.get("cost_usd") or 0.0) for j in jobs if j.get("session_id") == session["id"]
                and ((j.get("time") or {}).get("ended") or at + 1) <= at)
    texts = [_text(m) for m in before if m.get("role") == "synthetic"]
    spent = max(spent, sum(float(c) for t in texts for c in _COST.findall(t)))
    eval_jobs = [e for t in texts for e in _JOB_END.finditer(t) if e.group(1) == "eval" and e.group(2) == "succeeded"]
    evals = eval_jobs or [t for m in before for t in _tools(m) if t.get("name") in EVAL_TOOLS and t.get("state") == "completed"]
    approved = bool(plan and plan.get("approved") and (plan.get("approved_at") or 0) <= at)
    packs = sorted((session.get("metadata") or {}).get("packs") or [])
    return {"spent_usd": round(spent, 4), "plan_approved": approved, "has_eval_result": bool(evals),
            "has_base_score": bool(evals), "packs": packs}


def _said(m: dict[str, Any]) -> dict[str, Any]:
    return {"text": _text(m), "tool_calls": [{"name": t.get("name"), "input": t.get("input") or {}} for t in _tools(m)]}


# ------------------------------------------------------------------ redaction

_EXTRA = [re.compile(r"\btml-[A-Za-z0-9_\-]{20,}")]  # Tinker keys


def scrub_text(text: str) -> str:
    from ...traces.scrub import REDACTED, scrub

    out = scrub(text)
    for pat in _EXTRA:
        out = pat.sub(REDACTED, out)
    return out


def scrub_value(v: Any) -> Any:
    if isinstance(v, str):
        return scrub_text(v)
    if isinstance(v, list):
        return [scrub_value(x) for x in v]
    if isinstance(v, dict):
        return {k: scrub_value(x) for k, x in v.items()}
    return v


def scrub_messages(msgs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Neutral messages with every text, tool input and tool output scrubbed; replay data dropped."""
    return [scrub_value({k: v for k, v in m.items() if k != "native"}) for m in msgs]


def _safe(s: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "-", s)[:120]
