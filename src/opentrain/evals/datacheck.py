"""A data check: a separate model call samples rows of a training set and says whether each answer or label is
correct for its input, not just well formed.

It reads a dataset's training rows, or a JSONL file of the agent's own (any row shape: the row is shown as JSON).
The checker is a model call with no part in the training agent's work (by default the chat's judge model, as a
``judge`` grader uses). The result is recorded under ``<state>/datachecks/<id>.json``; nothing is refused because of
it: the report shows it, and a work item can point at its id.
"""

from __future__ import annotations

import json
import random
import re
import time
import uuid
from pathlib import Path
from typing import Any

from opentrain import jsonl

PROMPT = """You are checking one example from a training set. Decide whether its answer (or label, or output) is \
correct for its input: right in substance, not just well formatted. If you cannot tell from what is shown, say unsure.

<example>
{example}
</example>

Reply in one line: VERDICT: correct|wrong|unsure | one short reason"""

LINE = re.compile(r"VERDICT:\s*(correct|wrong|unsure)\s*\|?\s*(.*)", re.IGNORECASE)


def _dir(state: Path) -> Path:
    return state / "datachecks"


def _example(row: dict[str, Any]) -> str:
    from opentrain.data.datasets import prompt_text, reference_of

    try:
        p, r = prompt_text(row), reference_of(row)
    except Exception:  # noqa: BLE001 - a row in its own shape is shown as it is
        p, r = None, None
    if p and r is not None:
        return f"Input:\n{p[:6000]}\n\nAnswer:\n{str(r)[:4000]}"
    body = {k: v for k, v in row.items() if k not in ("id", "meta")}
    return json.dumps(body, ensure_ascii=False)[:10000]


def sample(rows: list[dict[str, Any]], n: int, seed: str) -> list[dict[str, Any]]:
    if len(rows) <= n:
        return list(rows)
    return random.Random(seed).sample(rows, n)


def run(state: Path, rows: list[dict[str, Any]], *, source: str, n: int, model: str, meter: Any = None,
        session_id: str | None = None, cancelled: Any = None) -> dict[str, Any]:
    """Check ``n`` sampled rows with ``model`` and record the result."""
    from opentrain.kernel.complete import CompletionError, complete

    picked = sample(rows, n, seed=source)
    out = []
    for i, row in enumerate(picked):
        if cancelled and cancelled():
            break
        rid = meter.hold() if meter is not None else None
        cost, item = 0.0, {"id": str(row.get("id", i))}
        try:
            c = complete(model, [{"role": "user", "content": PROMPT.format(example=_example(row))}], max_tokens=200)
            cost = c.cost
            m = LINE.search(c.text or "")
            if m:
                item.update(verdict=m.group(1).lower(), reason=m.group(2).strip()[:200])
            else:
                item.update(verdict="unsure", reason="the checker gave no verdict")
        except CompletionError as exc:
            item.update(verdict=None, error=str(exc)[:200])
        finally:
            if rid is not None:
                meter.settle(rid, cost)
        item["cost"] = cost
        out.append(item)
    count = lambda v: sum(1 for x in out if x.get("verdict") == v)  # noqa: E731
    rec = {"id": "check_" + time.strftime("%Y%m%d%H%M%S") + "_" + uuid.uuid4().hex[:6], "source": source,
           "model": model, "time": time.time(), **({"session_id": session_id} if session_id else {}),
           "of_rows": len(rows), "checked": len(out), "correct": count("correct"), "wrong": count("wrong"),
           "unsure": count("unsure"), "errors": sum(1 for x in out if x.get("error")),
           "wrong_ids": [x["id"] for x in out if x.get("verdict") == "wrong"][:50],
           "cost_usd": round(sum(x["cost"] for x in out), 4),
           "rows": [{k: x.get(k) for k in ("id", "verdict", "reason", "error")} for x in out]}
    _dir(state).mkdir(parents=True, exist_ok=True)
    (_dir(state) / f"{rec['id']}.json").write_text(json.dumps(rec, indent=1))
    return rec


def rows_of(state: Path, name: str | None, path: Path | None) -> tuple[list[dict[str, Any]], str]:
    """(rows, source label): a dataset's training rows, or a JSONL file's lines."""
    if path is not None:
        rows = [r if isinstance(r, dict) else {"row": r} for r in jsonl.read(path)]
        return rows, f"file:{path.name}"
    from opentrain.data.datasets import Datasets

    return Datasets(state).rows(name), f"dataset:{name}"


def checks(state: Path) -> list[dict[str, Any]]:
    d = _dir(state)
    out = []
    for p in sorted(d.glob("check_*.json"), reverse=True) if d.is_dir() else []:
        try:
            out.append(json.loads(p.read_text()))
        except ValueError:
            continue
    return out


def summaries(state: Path, session_id: str | None = None) -> list[dict[str, Any]]:
    """The newest check per source (this chat's when it has any), numbers only."""
    every = checks(state)
    mine = [c for c in every if session_id and c.get("session_id") == session_id]
    seen, out = set(), []
    for c in mine or every:
        if c["source"] in seen:
            continue
        seen.add(c["source"])
        out.append({k: c.get(k) for k in ("id", "source", "model", "of_rows", "checked", "correct", "wrong", "unsure",
                                           "errors", "cost_usd")})
    return out
