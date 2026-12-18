"""A chat's work list: every part of the filed recipe as an item, each ending with a status from the record.

When a recipe design is filed (``recipe_file``), its parts become items: the main plan, each candidate of each
open choice (``options``), each data step, the settings, the baseline, the eval, and every field the executor
cannot apply (``not_run(unsupported: <field>)``, set by code, so a dropped part is never silent). The agent
chooses the order and the method; OpenTrain records what happened to each item.

Statuses: proposed, running, scored, failed, not_run, replaced, deferred, inconclusive. The agent moves an item
with ``plan item``; the record decides whether the move stands:

- ``scored`` and ``inconclusive`` need a score in the record (an eval id, or the job that scored it);
  ``failed`` needs the job that failed. Marking an item done with nothing behind it is refused.
- ``not_run``, ``deferred`` and ``replaced`` need a reason that points at something real: a score, a job, a
  scored pilot (another item), the person's own words, real spend while little budget is left, or the time
  limit when little time is left. The judgment ("redundant", "a pilot already covers it") is the agent's; only
  that it cites a record entry is checked. ``replaced`` also names what replaced it.
- A loss within noise of what it lost to is recorded as ``inconclusive``, not as a loss.

Items left inconclusive, not run or deferred carry into a "next to try" list that the chat's next recipe and
the project's next chats see. At the end of a run code walks every item: one with no final status shows as
"not done". Nothing here blocks the run or asks the person anything.

Seams: ``score_exists`` and ``within_noise`` read scores (the scoring work may replace them);
``person_said`` checks a quote against the person's messages (the request lock may replace it).
"""

from __future__ import annotations

import re
import time
from typing import Any

STATUSES = ("proposed", "running", "scored", "failed", "not_run", "replaced", "deferred", "inconclusive")
FINAL = ("scored", "failed", "not_run", "replaced", "deferred", "inconclusive")
NEXT = ("inconclusive", "not_run", "deferred")
"""Statuses whose items carry into the "next to try" list."""
NEEDS_REASON = ("not_run", "deferred", "replaced")
PLENTY = 0.25
"""More than this share of the spend limit or of the time limit left is plenty: "budget" or "time" is no reason
while it is."""
BIND = "item"
"""The argument a paid call names its work item (or plan step) with, so its job is bound to what launched it."""

BINDS = ("dataset_ladder", "dataset_train", "job_start", "sample_run", "rl_update", "prompt_version", "job_command",
         "dataset_eval", "eval_request", "tasks_teach", "dataset_label", "dataset_generate")
"""The operations that start a paid or long job: each takes ``item``."""

EVIDENCE = ("eval:<id>, job:<id>, item:<id> (a scored pilot), said:<the person's words>, spend (only when little "
            "of the spend limit is left), time (only near the time limit)")


class WorkError(ValueError):
    pass


# ---------------------------------------------------------------- the record

def _root(project: Any, sid: str) -> str:
    from opentrain.kernel.plan import root_session

    try:
        return root_session(project, sid)
    except Exception:  # noqa: BLE001 - no session behind it: the id itself
        return sid


def record(project: Any, sid: str) -> dict[str, Any] | None:
    return next(iter(project.store.find("work", session_id=_root(project, sid))), None)


def _flat(v: Any) -> str:
    return " ".join(str(v).split())


def _short(v: Any, n: int = 160) -> str:
    v = _flat(v)
    return v if len(v) <= n else v[: n - 1].rstrip() + "…"


def items_from(recipe: dict[str, Any], fit: dict[str, Any] | None = None) -> list[dict[str, Any]]:
    """The work items of a filed recipe (``Recipe.public()``), in the order the recipe gives them."""
    out: list[dict[str, Any]] = []

    def add(kind: str, title: str, detail: str = "", status: str = "proposed", reason: str = "",
            field: str = "") -> None:
        out.append({"id": f"w{len(out) + 1}", "kind": kind, "title": _short(title, 120), "detail": _short(detail, 300),
                    "status": status, **({"reason": reason} if reason else {}), **({"field": field} if field else {}),
                    "evidence": [], "jobs": []})

    t = recipe.get("training") or {}
    method, base = t.get("method") or recipe.get("method") or "", recipe.get("base_model") or "the chat's model"
    add("main", f"Main plan: {method or 'the recipe'} on {base}", t.get("why") or recipe.get("why") or "")
    for o in recipe.get("options") or []:
        values = o.get("values") or []
        for v in values[1:]:
            add("option", f"Try {o.get('choice')}: {v} (instead of {values[0]})", o.get("compare") or o.get("why") or "")
    for s in recipe.get("data_steps") or []:
        add("data_step", f"Data step: {s}")
    settings = t.get("settings") or recipe.get("settings") or {}
    if settings:
        add("settings", "Settings: " + ", ".join(f"{k}={_flat(v)}" for k, v in settings.items()))
    bl = recipe.get("baseline") or {}
    if bl.get("option"):
        add("baseline", f"Baseline: {bl['option']}", bl.get("why") or "")
    if recipe.get("eval"):
        add("eval", f"Eval: {recipe['eval']}")
    for k, v in (recipe.get("unread") or {}).items():
        add("unsupported", f"{k}: {_short(v, 80)}", status="not_run", reason=f"unsupported: {k}", field=k)
    for n in (fit or {}).get("not_applied") or []:
        k = f"settings.{n.get('setting')}"
        add("unsupported", f"{k}: {_short(n.get('value'), 40)}", n.get("why") or "", status="not_run",
            reason=f"unsupported: {k}", field=k)
    return out


def build(project: Any, sid: str, recipe: dict[str, Any], fit: dict[str, Any] | None = None) -> dict[str, Any]:
    """The chat's work list for a recipe just filed. A list from an earlier recipe is replaced: its items left
    open, inconclusive, not run or deferred join the "next to try" list, so nothing it proposed is lost."""
    from opentrain.kernel.store import lock_for

    root = _root(project, sid)
    with lock_for(f"work:{root}"):
        old = record(project, sid)
        carried = list((old or {}).get("next") or [])
        if old:
            carried += [_next_entry(i, old.get("recipe")) for i in old.get("items") or []
                        if i["status"] in NEXT or i["status"] not in FINAL]
        body = {"session_id": root, "recipe": str(recipe.get("id") or ""), "items": items_from(recipe, fit),
                "next": _dedup(carried), "updated": time.time()}
        if old:
            body["handed_over"] = None
            project.store.update("work", old["id"], body)
            return {**old, **body}
        return project.store.create("work", body)


def _next_entry(i: dict[str, Any], recipe: Any) -> dict[str, Any]:
    status = i["status"] if i["status"] in FINAL else "not done"
    return {"title": i["title"], "status": status, **({"reason": i["reason"]} if i.get("reason") else {}),
            "from": str(recipe or "")}


def _dedup(entries: list[dict[str, Any]]) -> list[dict[str, Any]]:
    seen, out = set(), []
    for e in entries:
        if e["title"] not in seen:
            seen.add(e["title"])
            out.append(e)
    return out[-40:]


def next_to_try(project: Any, sid: str | None = None) -> list[dict[str, Any]]:
    """What is left to try: the chat's own list (its "next" and its items still open, inconclusive, not run or
    deferred), or with ``sid`` None every chat's in the project, newest first."""
    recs = [record(project, sid)] if sid else project.store.find("work", newest_first=True)
    out: list[dict[str, Any]] = []
    for rec in recs:
        if not rec:
            continue
        out += [_next_entry(i, rec.get("recipe")) for i in rec.get("items") or [] if i["status"] in NEXT]
        out += rec.get("next") or []
    return _dedup(out)


# ---------------------------------------------------------------- evidence

def score_exists(project: Any, ref: str) -> dict[str, Any] | None:
    """A recorded score by id: an eval record, or None. (Seam: the scoring work may widen what counts.)"""
    try:
        from opentrain.evals.datasets import get

        return get(project.state, ref)
    except Exception:  # noqa: BLE001 - no such eval
        return None


def within_noise(project: Any, a: str, b: str) -> bool | None:
    """Whether eval ``a`` and eval ``b`` cannot be told apart on the rows both graded (the paired test eval
    comparisons use); None when it cannot be read. (Seam for the scoring work.)"""
    ra, rb = score_exists(project, a), score_exists(project, b)
    if not ra or not rb:
        return None
    try:
        from opentrain.evals.datasets import compare_paired

        said = compare_paired(ra, rb)
    except Exception:  # noqa: BLE001 - unreadable records: no claim either way
        return None
    if "not comparable" in said:
        return None
    return "beyond noise" not in said


def _person_messages(project: Any, root: str) -> list[str]:
    parts: dict[str, list[str]] = {}
    for p in project.store.find("part", session_id=root):
        if p.get("type") == "text":
            parts.setdefault(p.get("message_id"), []).append(p.get("text") or "")
    return [m["said"] if "said" in m else "\n".join(parts.get(m["id"], []))
            for m in project.store.find("message", session_id=root) if m.get("role") == "user"]


def _words(text: str) -> list[str]:
    return re.findall(r"\w+", (text or "").lower())


def person_said(project: Any, sid: str, quote: str) -> bool:
    """``quote`` is the person's own words, in order, in one of their messages in this chat. (Seam: the request
    lock may check quotes against its locked requirements instead.)"""
    words = " ".join(_words(quote))
    if len(words) < 6 and len(words.split()) < 2:
        return False
    try:
        from opentrain.kernel.requirements import quote_supported

        if quote_supported(project, quote, _root(project, sid)):
            return True
    except Exception:  # noqa: BLE001 - fall back to the plain word match below
        pass
    return any(f" {words} " in f" {' '.join(_words(m))} " for m in _person_messages(project, _root(project, sid)))


def room(project: Any, sid: str) -> dict[str, Any]:
    """Budget and time left, as the turn's state line reads them: ``usd_left``/``usd_limit`` (None with no
    limit), ``spent``, ``seconds_left``/``seconds_total`` (None with no time limit)."""
    out: dict[str, Any] = {"usd_left": None, "usd_limit": None, "spent": 0.0, "seconds_left": None,
                           "seconds_total": None}
    try:
        from opentrain.kernel.spend import chat_run_id, chat_summary, limit
        from opentrain.kernel.spend import room as usd_room

        run_id = chat_run_id(project, sid)
        out["usd_limit"] = limit(project.state, run_id)
        out["usd_left"] = usd_room(project.state, run_id)
        out["spent"] = float(chat_summary(project, sid)["total_usd"])
    except Exception:  # noqa: BLE001 - no ledger: nothing known
        pass
    try:
        from opentrain.kernel import autonomy

        out["seconds_left"] = autonomy.time_left(project, sid)
        minutes = ((project.session(_root(project, sid)) or {}).get("metadata") or {}).get("auto_minutes")
        out["seconds_total"] = float(minutes) * 60 if minutes and out["seconds_left"] is not None else None
    except Exception:  # noqa: BLE001
        pass
    return out


def low_budget(r: dict[str, Any]) -> bool:
    return r["usd_limit"] is not None and (r["usd_left"] or 0.0) <= PLENTY * r["usd_limit"]


def low_time(r: dict[str, Any]) -> bool:
    return r["seconds_total"] is not None and (r["seconds_left"] or 0.0) <= PLENTY * r["seconds_total"]


def _ref(project: Any, sid: str, rec: dict[str, Any], raw: Any, r: dict[str, Any]) -> tuple[dict[str, Any] | None, str]:
    """One evidence reference checked against the record: (what it points at, "") or (None, why not)."""
    ref = _flat(raw)
    head, _, rest = ref.partition(":")
    head = head.lower().strip()
    if not rest and ref.startswith("eval_"):
        head, rest = "eval", ref
    elif not rest and ref.startswith("job_"):
        head, rest = "job", ref
    rest = rest.strip()
    if head == "eval":
        found = score_exists(project, rest)
        if not found:
            return None, f"no eval {rest} in the record"
        return {"type": "eval", "id": rest, "mean_score": (found.get("summary") or {}).get("mean_score"),
                "target": found.get("target")}, ""
    if head == "job":
        job = project.store.get("job", rest)
        if not job:
            return None, f"no job {rest} in the record"
        return {"type": "job", "id": rest, "state": job.get("state"),
                **({"eval": (job.get("result") or {}).get("eval")} if isinstance(job.get("result"), dict)
                   and (job.get("result") or {}).get("eval") else {})}, ""
    if head == "item":
        other = next((i for i in rec.get("items") or [] if i["id"] == rest), None)
        if not other or other["status"] not in ("scored", "failed", "inconclusive"):
            return None, f"item {rest} has no scored or failed result yet"
        return {"type": "item", "id": rest, "status": other["status"]}, ""
    if head == "said":
        if not person_said(project, sid, rest):
            return None, "said: is not the person's words (copy at least two words exactly from their message)"
        return {"type": "said", "quote": _short(rest, 200)}, ""
    if head in ("spend", "budget"):
        if not low_budget(r):
            left = ("no spend limit is set" if r["usd_limit"] is None else
                    f"${r['usd_left'] or 0:.2f} of the ${r['usd_limit']:.2f} limit is left")
            return None, f"spend: {left}, so there is still room to try it"
        return {"type": "spend", "spent": round(r["spent"], 2), "left": r["usd_left"]}, ""
    if head == "time":
        if not low_time(r):
            return None, ("time: this run has no time limit" if r["seconds_total"] is None else
                          f"time: {int((r['seconds_left'] or 0) // 60)} minutes are left, still room to try it")
        return {"type": "time", "seconds_left": round(r["seconds_left"] or 0)}, ""
    if head == "unsupported":
        field = rest
        if not any(i.get("field") == field for i in rec.get("items") or []):
            return None, f"{field} is not a field the executor reported it cannot apply"
        return {"type": "unsupported", "field": field}, ""
    return None, f"{ref!r} is not a reference to the record"


# ---------------------------------------------------------------- moving an item

def update(project: Any, sid: str, item: str, status: str, reason: str = "", evidence: list[Any] | None = None,
           by: str = "", against: str = "", outcome: str = "") -> dict[str, Any]:
    """Move one item to ``status``, checked against the record (see the module). Raises ``WorkError`` saying
    what to attach when the record does not back it. ``against``: for a scored item that lost, the eval it lost
    to: within noise, it is recorded as inconclusive. Returns the item as recorded."""
    from opentrain.kernel.store import lock_for

    if status not in STATUSES:
        raise WorkError(f"status is one of {', '.join(STATUSES)}")
    root = _root(project, sid)
    with lock_for(f"work:{root}"):
        rec = record(project, sid)
        if rec is None:
            raise WorkError("this chat has no work list yet: it is made when a recipe design is filed")
        items = rec.get("items") or []
        it = next((i for i in items if item in (i["id"], i["title"])), None)
        if it is None:
            raise WorkError(f"no item {item!r}: the work list's ids are {', '.join(i['id'] for i in items)}")
        r = room(project, sid)
        refs, problems = [], []
        for raw in ([evidence] if isinstance(evidence, str) else evidence or []):
            got, why = _ref(project, sid, rec, raw, r)
            (refs.append(got) if got else problems.append(why))
        reason = _short(reason, 400)
        scores = [x for x in refs if x["type"] == "eval" or (x["type"] == "job" and x.get("state") == "succeeded")]
        if status in ("scored", "inconclusive") and not scores:
            raise WorkError(f"To mark it {status}, attach the score this refers to in evidence (eval:<id>, or "
                            "job:<id> of the job that scored it)" + _also(problems))
        if status == "failed" and not any(x["type"] == "job" and x.get("state") in ("failed", "cancelled")
                                          for x in refs):
            raise WorkError("To mark it failed, attach the job this refers to in evidence (job:<id>)" + _also(problems))
        if status in NEEDS_REASON:
            if not reason:
                raise WorkError(f"To mark it {status}, add a reason and what it rests on in evidence: {EVIDENCE}")
            if not refs:
                raise WorkError(f"To mark it {status}, attach what the reason rests on in evidence: {EVIDENCE}. "
                                "A cheap pilot is often the quickest evidence" + _also(problems))
        if status == "replaced" and not _flat(by):
            raise WorkError("To mark it replaced, say what replaced it in `by`")
        own = next((x.get("eval") or x["id"] for x in scores if x["type"] == "eval" or x.get("eval")), None)
        if status == "scored" and own and against and outcome.strip().lower() in ("lost", "loss", "worse") \
                and within_noise(project, own, against.removeprefix("eval:").strip()):
            status, outcome = "inconclusive", "lost by less than noise"
        now = time.time()
        new = {**it, "status": status, "evidence": refs, "updated": now,
               "history": [*it.get("history", []), {"status": it["status"], "at": it.get("updated")}][-12:]}
        for k, v in (("reason", reason), ("by", _short(by, 160)), ("outcome", _short(outcome, 80)),
                     ("against", _flat(against))):
            if v:
                new[k] = v
            else:
                new.pop(k, None)
        rec_items = [new if i["id"] == it["id"] else i for i in items]
        project.store.update("work", rec["id"], {"items": rec_items, "updated": now})
        return {**new, **({"ignored": problems} if problems else {})}


def _also(problems: list[str]) -> str:
    return f" ({'; '.join(problems)})" if problems else ""


def job_started(project: Any, sid: str, ref: str, job_id: str, step: str = "") -> None:
    """A paid or long call named this item (``ref``): its job is bound to it and the item is running."""
    from opentrain.kernel.store import lock_for

    root = _root(project, sid)
    with lock_for(f"work:{root}"):
        rec = record(project, sid)
        it = next((i for i in (rec or {}).get("items") or [] if i["id"] == ref), None)
        if it is None:
            return
        new = {**it, "jobs": [*it.get("jobs", []), job_id][-20:], **({"step": step} if step else {})}
        if it["status"] == "proposed":
            new["status"] = "running"
        project.store.update("work", rec["id"], {"items": [new if i["id"] == ref else i for i in rec["items"]]})


def step_for(project: Any, sid: str, ref: str | None) -> str | None:
    """The plan step a call that named ``ref`` runs under: the step itself, or the step its work item ran under."""
    if not ref:
        return None
    rec = record(project, sid)
    it = next((i for i in (rec or {}).get("items") or [] if i["id"] == ref), None)
    return (it or {}).get("step") or (None if it else ref)


# ---------------------------------------------------------------- the end of a run

def open_items(project: Any, sid: str) -> list[dict[str, Any]]:
    return [i for i in (record(project, sid) or {}).get("items") or [] if i["status"] not in FINAL]


def best(project: Any, sid: str) -> dict[str, Any] | None:
    """The best usable result so far: the scored item whose eval scored highest, read from the eval record."""
    top = None
    for i in (record(project, sid) or {}).get("items") or []:
        if i["status"] != "scored":
            continue
        for e in i.get("evidence") or []:
            rec = score_exists(project, e.get("eval") or e["id"]) if e["type"] in ("eval", "job") else None
            score = ((rec or {}).get("summary") or {}).get("mean_score")
            if isinstance(score, (int, float)) and (top is None or score > top["mean_score"]):
                top = {"item": i["id"], "title": i["title"], "eval": rec["id"], "target": rec.get("target"),
                       "mean_score": score}
    return top


def hand_over(project: Any, sid: str, why: str) -> dict[str, Any] | None:
    """Budget or time is running out: the best usable result so far is what is handed over, labelled as such
    (only the label when nothing is scored yet). Recorded on the work list."""
    rec = record(project, sid)
    if rec is None:
        return None
    top = best(project, sid)
    label = (f"Best usable result so far ({why}): {top['title']}, {top['target']} scored {top['mean_score']:.3f} "
             f"(eval {top['eval']})" if top else f"Best usable result so far ({why}): nothing scored yet")
    out = {"label": label, "why": why, "at": time.time(), **({"best": top} if top else {})}
    project.store.update("work", rec["id"], {"handed_over": out})
    return out


def shown(project: Any, sid: str) -> dict[str, Any] | None:
    """The work list as the agent and the report read it: every item with its status (one with no final status
    is "not done"), the open count and the next-to-try list."""
    rec = record(project, sid)
    if rec is None:
        return None
    items = [{k: i[k] for k in ("id", "kind", "title", "status", "reason", "by", "outcome", "evidence", "jobs")
              if i.get(k)} | {"done": i["status"] in FINAL} for i in rec.get("items") or []]
    return {"recipe": rec.get("recipe"), "items": items, "open": sum(1 for i in items if not i["done"]),
            "next_to_try": next_to_try(project, sid), **({"handed_over": rec["handed_over"]}
                                                         if rec.get("handed_over") else {})}


def report_lines(project: Any, sid: str) -> list[str]:
    """Every item and its status, then the next-to-try list: the report's work section, made from the record."""
    w = shown(project, sid)
    if not w:
        return []
    lines = [f"Work list ({len(w['items']) - w['open']} of {len(w['items'])} items have an outcome):"]
    for i in w["items"]:
        status = i["status"] if i["done"] else "not done"
        why = "; ".join(x for x in (f"by {i['by']}" if i.get("by") else "", i.get("outcome", ""),
                                    i.get("reason", "")) if x)
        refs = ", ".join(f"{e['type']} {e.get('id') or e.get('quote') or e.get('field') or ''}".strip()
                         for e in i.get("evidence") or [])
        lines.append(f"- {i['id']} {i['title']}: {status}" + (f" ({why})" if why else "")
                     + (f" [{refs}]" if refs else ""))
    if w.get("handed_over"):
        lines.append(w["handed_over"]["label"])
    if w["next_to_try"]:
        lines.append("Next to try: " + "; ".join(f"{e['title']} ({e['status']})" for e in w["next_to_try"][:12]))
    return lines


def left_text(r: dict[str, Any]) -> str:
    if r["usd_limit"] is not None:
        return f"${r['usd_left'] or 0:.2f} of the ${r['usd_limit']:.2f} limit left"
    return f"${r['spent']:.2f} spent, no spend limit"


def has_room(r: dict[str, Any]) -> bool:
    """Budget and time are not about to run out."""
    return not low_budget(r) and not (r["seconds_left"] is not None and r["seconds_left"] <= 0)


def bind_tools(reg: Any) -> None:
    """Give each job-starting operation an ``item`` argument: the work item (or plan step) it is for. The call's
    job is bound to it (``kernel.tool.run`` sets ``ToolContext.for_item``) instead of the first open step."""
    for name in BINDS:
        t = reg.tools.get(name)
        if t is None or BIND in t.schema.get("properties", {}):
            continue
        t.schema = {**t.schema, "properties": {**t.schema.get("properties", {}), BIND: {
            "type": "string", "description": "the work item (or plan step) this job is for"}}}
        t.binds = True
