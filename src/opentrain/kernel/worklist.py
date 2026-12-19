"""A chat's work list: every part of the filed recipe as an item, each ending with a status from the record.

When a recipe design is filed (``recipe_file``), its parts become items: the main plan, each candidate of each
open choice (``options``), each data step, the settings, the baseline, the eval, each gap the recipe admits
(``gaps``: proposed, like an option), every field the executor cannot apply (``not_run(unsupported: <field>)``,
set by code, so a dropped part is never silent), and last the ship step (kind ``final``): train the chosen setup
properly, on all the training data (holdouts kept only to measure come back; the sealed final test stays sealed),
at the scale the evidence supports, and ship it. The agent chooses the order and the method; OpenTrain records
what happened to each item.

Statuses: proposed, running, scored, failed, not_run, replaced, deferred, inconclusive. They are set from what
ran: a job bound to an item (the call named it with ``item``, or its name, command or settings name it
unambiguously) makes it running, then scored when the job succeeds or failed when every job it had failed. The
ship step closes when a job bound to it succeeds and its version is registered or shipped. The agent can also
move an item (``plan item``): not_run, deferred, replaced, inconclusive or failed with a plain reason, refs
optional and never checked. The one refusal: ``scored`` with nothing behind it (no bound job that succeeded and
no recorded eval or succeeded job it names). A loss within noise of what it lost to is recorded as
``inconclusive``, not as a loss.

Numbers a data step or setting plans (hours, rows, epochs: any count with its word) are kept on the item; when a
bound job or the agent reports a built number well short of it, the item and the report say "planned X, built Y".
Information, never a target or a refusal.

Items left inconclusive, not run or deferred carry into a "next to try" list that the chat's next recipe and
the project's next chats see. At the end of a run code walks every item: one with no final status shows as
"not done", and the report's first line says what shipped. Nothing here blocks the run or asks the person
anything.

Seams: ``score_exists`` and ``within_noise`` read scores (the scoring work may replace them).
"""

from __future__ import annotations

import re
import time
from typing import Any

STATUSES = ("proposed", "running", "scored", "failed", "not_run", "replaced", "deferred", "inconclusive")
FINAL = ("scored", "failed", "not_run", "replaced", "deferred", "inconclusive")
SHIP_DONE = ("scored", "not_run", "replaced", "deferred")
"""What closes the ship step: shipped (scored), or skipped with a sentence. A failed or inconclusive final run
leaves it open."""
NEXT = ("inconclusive", "not_run", "deferred")
"""Statuses whose items carry into the "next to try" list."""
NEEDS_REASON = ("failed", "not_run", "deferred", "replaced", "inconclusive")
SHORT = 0.7
"""A built number under this share of the planned one shows as "planned X, built Y"."""
PLENTY = 0.25
"""More than this share of the spend limit left is plenty: the hand-over waits until less is left."""
BIND = "item"
"""The argument a paid call names its work item (or plan step) with, so its job is bound to what launched it."""
SHIP_TITLE = "train the chosen setup properly and ship it"
SHIP_DETAIL = ("All the training data, including anything held out only to measure; the sealed final test stays "
               "sealed (a small dev split for picking checkpoints may stay); at the scale the evidence supports.")

BINDS = ("dataset_ladder", "dataset_train", "job_start", "sample_run", "rl_update", "prompt_version", "job_command",
         "dataset_eval", "eval_request", "tasks_teach", "dataset_label", "dataset_generate")
"""The operations that start a paid or long job: each takes ``item``."""

ENDED = ("succeeded", "failed", "cancelled")
"""Job states that are over (``kernel.jobs.TERMINAL``)."""


class WorkError(ValueError):
    pass


def done(i: dict[str, Any]) -> bool:
    """The item has its outcome. The ship step only when shipped or skipped."""
    return i["status"] in (SHIP_DONE if i.get("kind") == "final" else FINAL)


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


_NUM = re.compile(r"(?<![\w.])(\d[\d,]*(?:\.\d+)?)([kKmM])?\b\s*([A-Za-z][A-Za-z-]*)")
_MULT = {"k": 1e3, "m": 1e6}


def _unit(word: str) -> str:
    w = str(word).lower().strip().replace("-", "_")
    return w[:-1] if len(w) > 3 and w.endswith("s") else w


def numbers(text: Any) -> list[dict[str, Any]]:
    """Every count in ``text`` with the word after it ("2,000 rows", "50k examples", "3 h"): ``{what, value}``.
    Plain and general: any word is the unit, nothing is read as a domain term; values under 1 are rates, not
    amounts, and are left out."""
    out: list[dict[str, Any]] = []
    for num, mult, word in _NUM.findall(str(text or "")):
        try:
            v = float(num.replace(",", "")) * _MULT.get(mult.lower(), 1.0)
        except ValueError:
            continue
        if v >= 1 and _unit(word) not in _STOP:
            out.append({"what": _unit(word), "value": int(v) if v == int(v) else v})
    return out


def _setting_numbers(settings: dict[str, Any]) -> list[dict[str, Any]]:
    out = []
    for k, v in (settings or {}).items():
        try:
            n = float(v) if not isinstance(v, bool) else None
        except (TypeError, ValueError):
            n = None
        if n is not None and n >= 1:
            out.append({"what": _unit(k), "value": int(n) if n == int(n) else n})
    return out


HOLD = re.compile(r"\b(?:hold(?:s|ing)?[- _]?out|held[- _]?out|heldout|holdout)", re.I)


def _holdouts(recipe: dict[str, Any]) -> list[str]:
    """What the recipe holds out to measure (a data step, a setting, an option that says so), never its eval:
    the ship step lists them to bring back."""
    t = recipe.get("training") or {}
    texts = [*map(str, recipe.get("data_steps") or [])]
    texts += [f"{k}={_flat(v)}" for k, v in (t.get("settings") or recipe.get("settings") or {}).items()]
    for o in recipe.get("options") or []:
        texts += [f"{o.get('choice')}: {_flat(v)}" for v in o.get("values") or []]
    texts += [f"{k}={_flat(v)}" for k, v in (recipe.get("data_recipe") or {}).items()]
    return list(dict.fromkeys(_short(x, 120) for x in texts if HOLD.search(x)))[:8]


def _gaps(recipe: dict[str, Any]) -> list[str]:
    """What the recipe admits it could not confirm (``gaps``, or ``unknowns``), one entry per line or sentence."""
    out: list[str] = []
    for key in ("gaps", "unknowns", "open_questions"):
        v = recipe.get(key)
        for part in (v if isinstance(v, list) else re.split(r"[\n;]+|(?<=[.!?])\s+", str(v or ""))):
            if (part := _flat(part).strip(" .-*")) and len(part) > 3:
                out.append(part)
    return list(dict.fromkeys(out))[:6]


def items_from(recipe: dict[str, Any], fit: dict[str, Any] | None = None) -> list[dict[str, Any]]:
    """The work items of a filed recipe (``Recipe.public()``), in the order the recipe gives them, the ship step
    last."""
    out: list[dict[str, Any]] = []

    def add(kind: str, title: str, detail: str = "", status: str = "proposed", reason: str = "",
            field: str = "", **extra: Any) -> None:
        out.append({"id": f"w{len(out) + 1}", "kind": kind, "title": _short(title, 120), "detail": _short(detail, 300),
                    "status": status, **({"reason": reason} if reason else {}), **({"field": field} if field else {}),
                    "evidence": [], "jobs": [], **{k: v for k, v in extra.items() if v}})

    t = recipe.get("training") or {}
    method, base = t.get("method") or recipe.get("method") or "", recipe.get("base_model") or "the chat's model"
    add("main", f"Main plan: {method or 'the recipe'} on {base}", t.get("why") or recipe.get("why") or "")
    for o in recipe.get("options") or []:
        values = o.get("values") or []
        for v in values[1:]:
            add("option", f"Try {o.get('choice')}: {v} (instead of {values[0]})", o.get("compare") or o.get("why") or "",
                value=_short(v, 80))
    for s in recipe.get("data_steps") or []:
        add("data_step", f"Data step: {s}", planned=numbers(s))
    settings = t.get("settings") or recipe.get("settings") or {}
    if settings:
        add("settings", "Settings: " + ", ".join(f"{k}={_flat(v)}" for k, v in settings.items()),
            planned=_setting_numbers(settings))
    bl = recipe.get("baseline") or {}
    if bl.get("option"):
        add("baseline", f"Baseline: {bl['option']}", bl.get("why") or "")
    if recipe.get("eval"):
        add("eval", f"Eval: {recipe['eval']}")
    for g in _gaps(recipe):
        add("gap", f"Gap: {g}", "the recipe could not confirm this: a cheap probe or pilot settles it")
    for k, v in (recipe.get("unread") or {}).items():
        add("unsupported", f"{k}: {_short(v, 80)}", status="not_run", reason=f"unsupported: {k}", field=k)
    for n in (fit or {}).get("not_applied") or []:
        k = f"settings.{n.get('setting')}"
        add("unsupported", f"{k}: {_short(n.get('value'), 40)}", n.get("why") or "", status="not_run",
            reason=f"unsupported: {k}", field=k)
    add("final", SHIP_TITLE, SHIP_DETAIL, holdouts=_holdouts(recipe))
    return out


def build(project: Any, sid: str, recipe: dict[str, Any], fit: dict[str, Any] | None = None) -> dict[str, Any]:
    """The chat's work list for a recipe just filed. A list from an earlier recipe is replaced: its items left
    open, inconclusive, not run or deferred join the "next to try" list, so nothing it proposed is lost (its ship
    step is not carried: the new list has its own)."""
    from opentrain.kernel.store import lock_for

    root = _root(project, sid)
    with lock_for(f"work:{root}"):
        old = record(project, sid)
        carried = list((old or {}).get("next") or [])
        if old:
            carried += [_next_entry(i, old.get("recipe")) for i in old.get("items") or []
                        if i.get("kind") != "final" and (i["status"] in NEXT or not done(i))]
        body = {"session_id": root, "recipe": str(recipe.get("id") or ""), "items": items_from(recipe, fit),
                "next": _dedup(carried), "updated": time.time()}
        if old:
            body["handed_over"] = None
            project.store.update("work", old["id"], body)
            return {**old, **body}
        return project.store.create("work", body)


def _next_entry(i: dict[str, Any], recipe: Any) -> dict[str, Any]:
    status = i["status"] if done(i) else "not done"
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
    """What is left to try: the chat's own list (its "next" and its items inconclusive, not run or deferred), or
    with ``sid`` None every chat's in the project, newest first."""
    recs = [record(project, sid)] if sid else project.store.find("work", newest_first=True)
    out: list[dict[str, Any]] = []
    for rec in recs:
        if not rec:
            continue
        out += [_next_entry(i, rec.get("recipe")) for i in rec.get("items") or [] if i["status"] in NEXT]
        out += rec.get("next") or []
    return _dedup(out)


# ---------------------------------------------------------------- what ran

def _job(project: Any, job_id: str) -> dict[str, Any] | None:
    try:
        return project.store.get("job", job_id)
    except Exception:  # noqa: BLE001 - gone: nothing behind it
        return None


def _job_eval(project: Any, job: dict[str, Any]) -> str | None:
    """The eval a job recorded (an eval job's own), else the newest eval of the version it trained."""
    r = job.get("result")
    if isinstance(r, dict) and r.get("eval"):
        return str(r["eval"])
    if job.get("version"):
        try:
            from opentrain.evals.datasets import _records

            got = _records(project.state, target=job["version"])
            return got[0]["id"] if got else None
        except Exception:  # noqa: BLE001 - no records
            return None
    return None


def _registered(project: Any, job: dict[str, Any]) -> str | None:
    """The version a succeeded job made, when the registry has it (registered or shipped)."""
    try:
        from opentrain.evals.registry import Registry

        if not (project.state / "models" / "registry.json").exists():
            return None
        reg = Registry(project.state)
        if job.get("version"):
            return reg.get(job["version"]).version
        return next((v.version for v in reg.versions() if getattr(v, "training_job_id", None) == job["id"]), None)
    except Exception:  # noqa: BLE001 - no registry or no such version
        return None


def _found(project: Any, ref: Any) -> dict[str, Any]:
    """A ref the agent named, kept as given; when it names a recorded eval or job, what that is (never refused)."""
    raw = _flat(ref)
    head, _, rest = raw.partition(":")
    rid = (rest if head.lower().strip() in ("eval", "job") else raw).strip()
    if rid and head.lower().strip() != "job" and (e := score_exists(project, rid)):
        return {"type": "eval", "id": rid, "mean_score": (e.get("summary") or {}).get("mean_score")}
    if rid and head.lower().strip() != "eval" and (j := _job(project, rid)):
        return {"type": "job", "id": rid, "state": j.get("state"),
                **({"eval": ev} if (ev := _job_eval(project, j)) else {})}
    return {"type": "note", "id": _short(raw, 120)}


def _built(project: Any, jobs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Counts the bound jobs report: numeric fields of their result and settings, and counts in their summary."""
    out: list[dict[str, Any]] = []

    def walk(d: Any, depth: int = 0) -> None:
        if not isinstance(d, dict) or depth > 1:
            return
        for k, v in d.items():
            if isinstance(v, (int, float)) and not isinstance(v, bool) and v >= 1:
                out.append({"what": _unit(k), "value": v})
            elif isinstance(v, dict):
                walk(v, depth + 1)

    for j in jobs:
        if j.get("state") != "succeeded":
            continue
        walk(j.get("result"))
        walk(j.get("settings"))
        out += numbers(j.get("summary") if isinstance(j.get("summary"), str) else "")
    return out


def _short_of(planned: list[dict[str, Any]], built: list[dict[str, Any]]) -> list[str]:
    """Each planned count the built ones fall well short of, as "planned X, built Y" (the most built of a kind)."""
    most: dict[str, float] = {}
    for b in built:
        most[b["what"]] = max(most.get(b["what"], 0), float(b["value"]))
    return [f"planned {p['value']:g} {p['what']}, built {most[p['what']]:g}" for p in planned
            if p["what"] in most and most[p["what"]] < SHORT * float(p["value"])]


def _synced(project: Any, sid: str) -> dict[str, Any] | None:
    """The work list with each item's status read from the jobs bound to it (see the module), saved when it
    changed. An item the agent moved itself keeps its status until another job of its starts."""
    from opentrain.kernel.store import lock_for

    rec = record(project, sid)
    if rec is None or not any(i.get("jobs") for i in rec.get("items") or []):
        return rec
    with lock_for(f"work:{_root(project, sid)}"):
        rec = record(project, sid) or rec
        items, changed = [], False
        for i in rec.get("items") or []:
            new = _from_jobs(project, i)
            changed |= new != i
            items.append(new)
        if changed:
            project.store.update("work", rec["id"], {"items": items, "updated": time.time()})
            rec = {**rec, "items": items}
    return rec


def _from_jobs(project: Any, i: dict[str, Any]) -> dict[str, Any]:
    if not i.get("jobs") or i.get("set_by") == "agent":
        return i
    jobs = [j for j in (_job(project, x) for x in i["jobs"]) if j]
    if not jobs:
        return i
    new = dict(i)
    ok = [j for j in jobs if j.get("state") == "succeeded"]
    if any(j.get("state") not in ENDED for j in jobs):
        status = "running"
    elif i.get("kind") == "final":
        shipped = next((v for j in reversed(ok) if (v := _registered(project, j))), None)
        status = "scored" if shipped else ("running" if ok else "failed")
        if shipped:
            new["version"] = shipped
        if ok and not shipped:
            new["unshipped"] = True
        else:
            new.pop("unshipped", None)
    else:
        status = "scored" if ok else "failed"
    if status in ("scored", "failed") and i["status"] in ("proposed", "running", "scored", "failed"):
        new["status"] = status
        new["evidence"] = [{"type": "job", "id": j["id"], "state": j.get("state"),
                            **({"eval": ev} if (ev := _job_eval(project, j)) else {})} for j in jobs[-6:]]
    elif status == "running" and i["status"] == "proposed":
        new["status"] = "running"
    if i.get("planned"):
        short = _short_of(i["planned"], _built(project, jobs) + list(i.get("built") or []))
        if short:
            new["short"] = short
        else:
            new.pop("short", None)
    return new


# ---------------------------------------------------------------- scores and room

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


# ---------------------------------------------------------------- moving an item

def update(project: Any, sid: str, item: str, status: str, reason: str = "", evidence: list[Any] | None = None,
           by: str = "", against: str = "", outcome: str = "", built: Any = None) -> dict[str, Any]:
    """Move one item to ``status`` (see the module). ``evidence``: optional refs, kept as given. ``built``: what was
    actually built ("598 rows, 2 epochs"), set beside the item's planned numbers. ``against``: for a scored item
    that lost, the eval it lost to: within noise, it is recorded as inconclusive. Raises ``WorkError`` only for
    an unknown item or status, a missing reason, or ``scored`` with nothing behind it. Returns the item."""
    from opentrain.kernel.store import lock_for

    if status not in STATUSES:
        raise WorkError(f"status is one of {', '.join(STATUSES)}")
    root = _root(project, sid)
    _synced(project, sid)
    with lock_for(f"work:{root}"):
        rec = record(project, sid)
        if rec is None:
            raise WorkError("this chat has no work list yet: it is made when a recipe design is filed")
        items = rec.get("items") or []
        it = next((i for i in items if item in (i["id"], i["title"])), None)
        if it is None:
            raise WorkError(f"no item {item!r}: the work list's ids are {', '.join(i['id'] for i in items)}")
        named = [_found(project, x) for x in ([evidence] if isinstance(evidence, str) else evidence or [])]
        bound = [_found(project, j) for j in it.get("jobs") or []] if status == "scored" else []
        reason = _short(reason, 400)
        refs = [*named, *(x for x in bound if x not in named)]
        if status == "scored" and not any(x["type"] == "eval" or (x["type"] == "job" and x.get("state") == "succeeded")
                                          for x in refs):
            raise WorkError("Not recorded: nothing bound to this item or named in `evidence` has a recorded eval "
                            "or a succeeded job, so it cannot be scored yet. Name the eval or job (eval:<id>, "
                            "job:<id>), or run it with `item: " + it["id"] + "`")
        if status in NEEDS_REASON and not reason:
            raise WorkError(f"To mark it {status}, say why in a sentence (`reason`)")
        own = next((x.get("eval") or x["id"] for x in refs if x["type"] == "eval" or x.get("eval")), None)
        if status == "scored" and own and against and outcome.strip().lower() in ("lost", "loss", "worse") \
                and within_noise(project, own, against.removeprefix("eval:").strip()):
            status, outcome = "inconclusive", "lost by less than noise"
        now = time.time()
        new = {**it, "status": status, "evidence": refs, "updated": now, "set_by": "agent",
               "history": [*it.get("history", []), {"status": it["status"], "at": it.get("updated")}][-12:]}
        for k, v in (("reason", reason), ("by", _short(by, 160)), ("outcome", _short(outcome, 80)),
                     ("against", _flat(against))):
            if v:
                new[k] = v
            else:
                new.pop(k, None)
        if built:
            new["built"] = numbers(built) if isinstance(built, str) else _setting_numbers(built) \
                if isinstance(built, dict) else []
            new["built_said"] = _short(built, 200)
        if new.get("planned"):
            jobs = [j for j in (_job(project, x) for x in new.get("jobs") or []) if j]
            if short := _short_of(new["planned"], _built(project, jobs) + list(new.get("built") or [])):
                new["short"] = short
        rec_items = [new if i["id"] == it["id"] else i for i in items]
        project.store.update("work", rec["id"], {"items": rec_items, "updated": now})
        return new


def job_started(project: Any, sid: str, ref: str | None, job_id: str, step: str = "", hint: str = "") -> str | None:
    """A job started: bound to the work item its call named (``ref``), else to the one its name, command or
    settings (``hint``) name unambiguously (``infer``), else to nothing. The item is running from then on, even
    one the agent had set aside. Returns the item's id, or None."""
    from opentrain.kernel.store import lock_for

    root = _root(project, sid)
    with lock_for(f"work:{root}"):
        rec = record(project, sid)
        items = (rec or {}).get("items") or []
        if not any(i["id"] == ref for i in items):
            ref = infer(items, hint)
        it = next((i for i in items if i["id"] == ref), None)
        if it is None:
            return None
        new = {**it, "jobs": [*it.get("jobs", []), job_id][-20:], **({"step": step} if step else {})}
        new.pop("set_by", None)
        if it["status"] != "scored":
            new["status"] = "running"
        project.store.update("work", rec["id"], {"items": [new if i["id"] == ref else i for i in items]})
        return ref


_STOP = frozenset("the and for with from into onto this that then than its their them a an of on in to by as at or "
                  "try main plan data step settings baseline eval gap instead run job model".split())


def _keywords(text: str) -> set[str]:
    return {w for w in re.findall(r"[a-z0-9][a-z0-9._/-]*", str(text or "").lower()) if w not in _STOP and
            (len(w) > 2 or any(c.isdigit() for c in w))}


SHIP_WORDS = re.compile(r"\b(?:final|full)[ _-](?:run|model|train\w*)\b|\bship\b", re.I)
"""What names the ship step in a job's name or command ("final run", "full_train", "ship"); "final test" does
not."""


def infer(items: list[dict[str, Any]], hint: str) -> str | None:
    """The one work item a job's name, command or settings point at, or None when none or several do. An item's
    id written as a word ("w3") names it. Otherwise an option is named by its candidate value (every word of
    it in the hint); the ship step by "final run", "full model", "ship" and the like; any other item by most of
    its title's words (at least two). One option that matches beats
    the general items; two that match, or two general ones, bind nothing."""
    text = str(hint or "")
    if not text.strip():
        return None
    ids = {i["id"] for i in items}
    said = {m for m in re.findall(r"\bw\d+\b", text.lower()) if m in ids}
    if len(said) == 1:
        return said.pop()
    if said:
        return None
    words = _keywords(text)
    opts, rest = [], []
    for i in items:
        if i.get("kind") == "unsupported":
            continue
        if i.get("kind") == "option":
            want = _keywords(i.get("value") or "")
            if want and want <= words:
                opts.append(i["id"])
            continue
        if i.get("kind") == "final":
            if SHIP_WORDS.search(text):
                rest.append(i["id"])
            continue
        want = _keywords(i["title"].split(":", 1)[-1])
        hit = want & words
        if len(hit) >= 2 and len(hit) >= 0.6 * len(want):
            rest.append(i["id"])
    if opts:
        return opts[0] if len(opts) == 1 else None
    return rest[0] if len(rest) == 1 else None


def step_for(project: Any, sid: str, ref: str | None) -> str | None:
    """The plan step a call that named ``ref`` runs under: the step itself, or the step its work item ran under."""
    if not ref:
        return None
    rec = record(project, sid)
    it = next((i for i in (rec or {}).get("items") or [] if i["id"] == ref), None)
    return (it or {}).get("step") or (None if it else ref)


# ---------------------------------------------------------------- the end of a run

def open_items(project: Any, sid: str) -> list[dict[str, Any]]:
    """Items with no outcome yet; the ship step stays among them until it is shipped or skipped."""
    return [i for i in (_synced(project, sid) or {}).get("items") or [] if not done(i)]


def _lower(project: Any, sid: str, ev: dict[str, Any]) -> bool:
    """Lower is better for this eval: its own record says so, or the plan's "done" target does."""
    for d in (ev, ev.get("grader") if isinstance(ev.get("grader"), dict) else {}, ev.get("summary") or {}):
        if str(d.get("direction") or "").lower() == "lower" or d.get("lower_is_better") is True:
            return True
    try:
        from opentrain.kernel.plan import show

        target = ((show(project, sid) or {}).get("brief") or {}).get("done") or {}
        return isinstance(target, dict) and target.get("direction") == "lower"
    except Exception:  # noqa: BLE001 - no plan: higher is better
        return False


def _test(ev: dict[str, Any]) -> tuple[Any, ...]:
    """Which test an eval is on: evals compare only when this is the same."""
    return (ev.get("dataset"), ev.get("split"), ev.get("test") or ev.get("slice"), ev.get("heldout_sha"))


def best(project: Any, sid: str) -> dict[str, Any] | None:
    """The best usable result so far: among the scored items' evals on the same test (the test most of them were
    scored on, the newest on a tie), the one that scored best, higher or lower as the metric reads."""
    found: list[tuple[dict[str, Any], dict[str, Any], float]] = []
    for i in (_synced(project, sid) or {}).get("items") or []:
        if i["status"] != "scored":
            continue
        for e in i.get("evidence") or []:
            ev = score_exists(project, e.get("eval") or e["id"]) if e["type"] in ("eval", "job") else None
            score = ((ev or {}).get("summary") or {}).get("mean_score")
            if isinstance(score, (int, float)) and not isinstance(score, bool):
                found.append((i, ev, float(score)))
    if not found:
        return None
    tests: dict[tuple[Any, ...], list[Any]] = {}
    for f in found:
        tests.setdefault(_test(f[1]), []).append(f)
    same = max(tests.values(), key=lambda fs: (len(fs), max(float(f[1].get("time") or 0) for f in fs)))
    sign = -1.0 if _lower(project, sid, same[0][1]) else 1.0
    i, ev, score = max(same, key=lambda f: sign * f[2])
    return {"item": i["id"], "title": i["title"], "eval": ev["id"], "target": ev.get("target"), "mean_score": score}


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


def _bring_back(project: Any, sid: str, it: dict[str, Any]) -> list[str]:
    """What the ship step brings back into training: the recipe's and the plan's measurement holdouts, and each
    training dataset's held-out share."""
    out = list(it.get("holdouts") or [])
    try:
        from opentrain.kernel.plan import show

        for s in (show(project, sid) or {}).get("steps") or []:
            text = f"{s.get('label') or ''} {s.get('note') or ''}"
            if s.get("kind") != "eval" and HOLD.search(text):
                out.append(_short(text, 120))
    except Exception:  # noqa: BLE001 - no plan
        pass
    try:
        from opentrain.kernel.trainfile import for_project

        share = for_project(project.directory).heldout_fraction
        if share:
            out.append(f"the {share:.0%} of each training dataset held out on import, unless that dataset is the "
                       "final test")
    except Exception:  # noqa: BLE001 - no Trainfile here
        pass
    return list(dict.fromkeys(out))


def shown(project: Any, sid: str) -> dict[str, Any] | None:
    """The work list as the agent and the report read it: every item with its status (one with no final status
    is "not done"), the open count and the next-to-try list."""
    rec = _synced(project, sid)
    if rec is None:
        return None
    keys = ("id", "kind", "title", "status", "reason", "by", "outcome", "evidence", "jobs", "short", "version",
            "unshipped")
    items = []
    for i in rec.get("items") or []:
        row = {k: i[k] for k in keys if i.get(k)} | {"done": done(i)}
        if i.get("kind") == "final":
            row["detail"] = i.get("detail") or SHIP_DETAIL
            if back := _bring_back(project, sid, i):
                row["bring_back"] = back
        items.append(row)
    return {"recipe": rec.get("recipe"), "items": items, "open": sum(1 for i in items if not i["done"]),
            "next_to_try": next_to_try(project, sid), **({"handed_over": rec["handed_over"]}
                                                         if rec.get("handed_over") else {})}


def shipped_line(project: Any, sid: str, w: dict[str, Any]) -> str:
    """What shipped: the final run, or the best pilot and why the final run was not done."""
    ship = next((i for i in w["items"] if i.get("kind") == "final"), None)
    if ship is None:
        return ""
    if ship["status"] == "scored":
        return "Shipped: final run" + (f" ({ship['version']})" if ship.get("version") else "")
    top = best(project, sid)
    pilot = f"pilot {top['item']} {top['title']}" if top else "no scored pilot"
    if ship["done"]:
        why = ship.get("reason") or ship["status"]
    else:
        why = {"running": "it ran, but no version from it is registered or shipped yet" if ship.get("unshipped")
               else "it is still running",
               "failed": "the final run failed", "inconclusive": ship.get("reason") or "inconclusive"
               }.get(ship["status"], "not started")
    return f"Shipped: {pilot}; final run not done: {why}"


def report_lines(project: Any, sid: str) -> list[str]:
    """What shipped, then every item and its status, then the next-to-try list: the report's work section, made
    from the record."""
    w = shown(project, sid)
    if not w:
        return []
    lines = [x for x in (shipped_line(project, sid, w),) if x]
    lines.append(f"Work list ({len(w['items']) - w['open']} of {len(w['items'])} items have an outcome):")
    for i in w["items"]:
        status = i["status"] if i["done"] else "not done"
        why = "; ".join(x for x in (f"by {i['by']}" if i.get("by") else "", i.get("outcome", ""),
                                    i.get("reason", ""), *(i.get("short") or [])) if x)
        refs = ", ".join(f"{e['type']} {e.get('id') or ''}".strip() for e in i.get("evidence") or [])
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
