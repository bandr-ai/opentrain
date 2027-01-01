"""A chat's work list: what the filed recipe proposed to try, each item ending with a status from the record.

When a recipe design is filed (``recipe_file``), its parts become items: the main plan (with the numbers its data
steps and settings plan, so the report can show planned beside built), each candidate of each open choice
(``options``), each gap the recipe admits (``gaps``), every field the executor cannot apply
(``not_run(unsupported: <field>)``, set by code, so a dropped part is never silent), and last the delivery step
(kind ``final``): deliver the strongest validated result that meets the person's requirements. The agent chooses
the order, the method and whether more training is worth it; OpenTrain records what happened to each item.

Statuses: proposed, running, done, scored, failed, not_run, replaced, deferred, inconclusive. A job is bound to an
item only when its call names the item (``item: <id>``, or a plan step exactly one item runs under); a job is
never matched to an item by its name or command. A bound job makes its item running, then scored when a succeeded
job of it has a recorded eval, done when it succeeded with no eval, failed (with the jobs' failure kinds as its
reason) when every job it had failed: a failed launch is not a tested idea, so it stays in "next to try". The
delivery step closes when a job bound to it succeeds and its version is registered or shipped. The agent can also
move an item (``plan item``) with a plain reason, refs optional. The one refusal: ``scored`` with no recorded eval
or succeeded job behind it. A scored item whose eval is worse than the eval it is ``against`` (in the metric's
recorded direction) by less than noise (the paired test, on evals that measured the same thing) is recorded as
``inconclusive``.

The recipe's structured settings (numbers in ``settings``) are kept on the main item and shown beside the same
fields of what bound jobs ran ("planned 2 epochs, built 1"). Information, never a target or a refusal; no number
is read out of prose.

Items left inconclusive, failed, not run or deferred carry into a "next to try" list that the chat's next recipe and
the project's next chats see. At the end of a run the report lists every item with its status. Nothing here
blocks the run or asks the person anything.

Seams: ``score_exists`` and ``within_noise`` read scores (the scoring work may replace them).
"""

from __future__ import annotations

import time
from typing import Any

STATUSES = ("proposed", "running", "done", "scored", "failed", "not_run", "replaced", "deferred", "inconclusive")
FINAL = ("done", "scored", "failed", "not_run", "replaced", "deferred", "inconclusive")
SHIP_DONE = ("done", "scored", "not_run", "replaced", "deferred")
"""What closes the ship step: shipped (scored or done), or skipped with a sentence. A failed or inconclusive final run
leaves it open."""
NEXT = ("inconclusive", "failed", "not_run", "deferred")
"""Statuses whose items carry into the "next to try" list (with their reason)."""
NEEDS_REASON = ("failed", "not_run", "deferred", "replaced", "inconclusive")
BIND = "item"
"""The argument a paid call names its work item (or plan step) with, so its job is bound to what launched it."""
SHIP_TITLE = "deliver the strongest validated result"
SHIP_DETAIL = ("The result that best meets the person's requirements on the evidence so far. Whether it needs more "
               "training, more or different data, or more evaluation first is your call from that evidence; the "
               "sealed final test stays sealed.")

BINDS = ("dataset_ladder", "dataset_train", "job_start", "sample_run", "rl_update", "prompt_version", "job_command",
         "dataset_eval", "versions_pick", "general_check", "eval_request", "tasks_teach", "dataset_label", "dataset_generate")
"""The operations that start a paid or long job: each takes ``item``."""

ENDED = ("succeeded", "failed", "cancelled")
"""Job states that are over (``kernel.jobs.TERMINAL``)."""


class WorkError(ValueError):
    pass


def _unsettled(i: dict[str, Any]) -> str:
    """Why an item whose jobs all ended is still open: nobody saw how they came out."""
    return (f"run {', '.join(i['unsettled'])} ended without its outcome being seen: `plan item` settles it, from the run's "
            "own output") if i.get("unsettled") else ""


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


def has(project: Any, sid: str, item: str) -> bool:
    return any(item in (i["id"], i["title"]) for i in (record(project, sid) or {}).get("items") or [])


def _flat(v: Any) -> str:
    return " ".join(str(v).split())


def _short(v: Any, n: int = 160) -> str:
    v = _flat(v)
    return v if len(v) <= n else v[: n - 1].rstrip() + "…"


def _unit(word: str) -> str:
    w = str(word).lower().strip().replace("-", "_")
    return w[:-1] if len(w) > 3 and w.endswith("s") else w


def _setting_numbers(settings: dict[str, Any]) -> list[dict[str, Any]]:
    out = []
    for k, v in (settings or {}).items():
        try:
            n = float(v) if not isinstance(v, bool) else None
        except (TypeError, ValueError):
            n = None
        if n is not None:  # every number, lr and shares included: no size decides which are shown
            out.append({"what": _unit(k), "value": int(n) if n == int(n) else n})
    return out


def _gaps(recipe: dict[str, Any]) -> list[str]:
    """What the recipe lists it could not confirm (``gaps``, ``unknowns``, ``open_questions``), when given as a
    list: one item per entry the agent wrote. Prose is never split into items."""
    out: list[str] = []
    for key in ("gaps", "unknowns", "open_questions"):
        v = recipe.get(key)
        for part in (v if isinstance(v, list) else []):
            if part := _flat(part).strip():
                out.append(part)
    return list(dict.fromkeys(out))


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
    settings = t.get("settings") or recipe.get("settings") or {}
    planned = _setting_numbers(settings)
    add("main", f"Main plan: {method or 'the recipe'} on {base}", t.get("why") or recipe.get("why") or "",
        planned=planned)
    for o in recipe.get("options") or []:
        values = o.get("values") or []
        for v in values[1:]:
            add("option", f"Try {o.get('choice')}: {v} (instead of {values[0]})", o.get("compare") or o.get("why") or "",
                value=_short(v, 80))
    for g in _gaps(recipe):
        add("gap", f"Gap: {g}", "the recipe could not confirm this")
    for k, v in (recipe.get("unread") or {}).items():
        add("unsupported", f"{k}: {_short(v, 80)}", status="not_run", reason=f"unsupported: {k}", field=k)
    for n in (fit or {}).get("not_applied") or []:
        k = f"settings.{n.get('setting')}"
        add("unsupported", f"{k}: {_short(n.get('value'), 40)}", n.get("why") or "", status="not_run",
            reason=f"unsupported: {k}", field=k)
    add("final", SHIP_TITLE, SHIP_DETAIL)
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
    return out


def next_to_try(project: Any, sid: str | None = None) -> list[dict[str, Any]]:
    """What is left to try: the chat's own list (its "next" and its items inconclusive, not run or deferred), or
    with ``sid`` None every chat's in the project, newest first."""
    recs = [record(project, sid)] if sid else project.store.find("work", newest_first=True)
    out: list[dict[str, Any]] = []
    for rec in recs:
        if not rec:
            continue
        out += [_next_entry(i, rec.get("recipe")) for i in rec.get("items") or [] if i["status"] in NEXT
                and not (i.get("kind") == "final" and i["status"] == "failed")]  # an open ship step shows as such
        out += rec.get("next") or []
    return _dedup(out)


# ---------------------------------------------------------------- what ran

def _job(project: Any, job_id: str) -> dict[str, Any] | None:
    from opentrain.kernel.plan import as_judged

    try:
        return as_judged(project.store.get("job", job_id))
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


def _promoted(project: Any, sid: str) -> str | None:
    """The newest version the registry records as promoted (put live through the gate) that this chat made: a job
    of the chat trained it, or the chat registered it (``version_register``), else None."""
    try:
        from opentrain.evals.registry import Registry

        if not (project.state / "models" / "registry.json").exists():
            return None
        root = _root(project, sid)
        for v in reversed(Registry(project.state).versions()):
            if v.decision != "promoted":
                continue
            if getattr(v, "session_id", None) and _root(project, v.session_id) == root:
                return v.version
            job = _job(project, getattr(v, "training_job_id", None) or "")
            if job and job.get("session_id") and _root(project, job["session_id"]) == root:
                return v.version
    except Exception:  # noqa: BLE001 - no registry: nothing promoted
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
    """Counts the bound jobs report: numeric fields of their result and settings (never numbers out of prose)."""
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
    return out


def _short_of(planned: list[dict[str, Any]], built: list[dict[str, Any]]) -> list[str]:
    """Each planned count beside the most built of its kind, as "planned X, built Y": information, no cutoff."""
    most: dict[str, float] = {}
    for b in built:
        most[b["what"]] = max(most.get(b["what"], 0), float(b["value"]))
    return [f"planned {p['value']:g} {p['what']}, built {most[p['what']]:g}" for p in planned
            if p["what"] in most]


def _synced(project: Any, sid: str) -> dict[str, Any] | None:
    from opentrain import scope

    with scope.chat(project, sid):  # also read for the turn's state line, outside any tool call
        return _sync(project, sid)


def _sync(project: Any, sid: str) -> dict[str, Any] | None:
    """The work list with each item's status read from the jobs bound to it (see the module), saved when it
    changed. An item the agent moved itself keeps its status until another job of its starts."""
    from opentrain.kernel.store import lock_for

    rec = record(project, sid)
    if rec is None:
        return rec
    live = _promoted(project, sid)
    if not live and not any(i.get("jobs") for i in rec.get("items") or []):
        return rec
    with lock_for(f"work:{_root(project, sid)}"):
        rec = record(project, sid) or rec
        items, changed = [], False
        for i in rec.get("items") or []:
            new = _from_jobs(project, i)
            if live and new.get("kind") == "final" and not done(new):  # put live through the gate: delivered
                new = {**new, "status": "scored", "version": live,
                       "evidence": [*(new.get("evidence") or []), {"type": "promotion", "version": live}]}
            changed |= new != i
            items.append(new)
        if changed:
            project.store.update("work", rec["id"], {"items": items, "updated": time.time()})
            rec = {**rec, "items": items}
    return rec


def _from_jobs(project: Any, i: dict[str, Any]) -> dict[str, Any]:
    """The item as its jobs leave it. A job whose outcome nobody saw (``plan.unverified``: an exit 0 whose log ends in an
    error) is no success and no failure: with no other success the item stays open until the agent settles it."""
    from opentrain.kernel.plan import unverified

    if not i.get("jobs") or i.get("set_by") == "agent":
        return i
    jobs = [j for j in (_job(project, x) for x in i["jobs"]) if j]
    if not jobs:
        return i
    new = dict(i)
    ended_ok = [j for j in jobs if j.get("state") == "succeeded"]
    ok = [j for j in ended_ok if not unverified(j)]
    unsettled = [] if ok else [j["id"] for j in ended_ok]
    if unsettled:
        new["unsettled"] = unsettled
    else:
        new.pop("unsettled", None)
    if unsettled or any(j.get("state") not in ENDED for j in jobs):
        status = "running"
    elif i.get("kind") == "final":
        shipped = next((v for j in reversed(ok) if (v := _registered(project, j))), None)
        # registered is not evaluated: scored only when an eval of it is recorded, else done (delivered, no eval)
        status = (("scored" if any(_job_eval(project, j) for j in ok) else "done") if shipped
                  else ("running" if ok else "failed"))
        if shipped:
            new["version"] = shipped
        if ok and not shipped:
            new["unshipped"] = True
        else:
            new.pop("unshipped", None)
    else:
        status = ("scored" if any(_job_eval(project, j) for j in ok) else "done") if ok else "failed"
    if status in ("done", "scored", "failed") and i["status"] in ("proposed", "running", "done", "scored", "failed"):
        new["status"] = status
        new["evidence"] = [{"type": "job", "id": j["id"], "state": j.get("state"),
                            **({"eval": ev} if (ev := _job_eval(project, j)) else {})} for j in jobs]
        if status == "failed":  # every launch failed: the reason is what the jobs recorded, not a verdict on the idea
            kinds = dict.fromkeys(str((j.get("failure") or {}).get("kind") or j.get("state")) for j in jobs)
            new["reason"] = f"{len(jobs)} run{'s' if len(jobs) != 1 else ''} ended without success: " + \
                ", ".join(k.replace("_", " ") for k in kinds)
            new["reason_from"] = "jobs"
        elif new.pop("reason_from", None):  # a job of it succeeded since: the launch failures are no longer why
            new.pop("reason", None)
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


def within_noise(project: Any, a: str, b: str, p_bar: float | None = None) -> bool | None:
    """Whether eval ``a`` and eval ``b`` cannot be told apart on the rows both graded (the two-sided paired test
    eval comparisons use, at ``p_bar``: ``evals.datasets.NOISE_P`` unless given); None when they did not measure the same thing (``autonomy._alike``), share no
    graded rows, or cannot be read. Read from the numbers, never from a comparison's words."""
    from opentrain.evals.datasets import NOISE_P

    pair = paired(project, a, b)
    return None if pair is None else pair["p"] > (NOISE_P if p_bar is None else p_bar)


def paired(project: Any, a: str, b: str) -> dict[str, Any] | None:
    """Eval ``a`` beside eval ``b`` on the rows both graded: ``gain`` (``a``'s mean less ``b``'s on those rows), ``p`` (two-sided),
    ``rows`` (how many both graded) and ``of`` (how many either tried). None as ``within_noise`` says."""
    ra, rb = score_exists(project, a), score_exists(project, b)
    if not ra or not rb:
        return None
    try:
        from opentrain.evals.datasets import _graded
        from opentrain.evals.harness.decisions.stats import paired_test
        from opentrain.kernel.autonomy import _alike

        if not _alike(ra, rb):
            return None
        ga, gb = _graded(ra), _graded(rb)
        common = sorted(set(ga) & set(gb))
        if not common:
            return None
        ca, cb = [ga[i]["score"] for i in common], [gb[i]["score"] for i in common]
        p = min(1.0, 2 * min(paired_test(ca, cb)["p"], paired_test(cb, ca)["p"]))
        tried = {r["id"] for rec in (ra, rb) for r in rec.get("rows") or []}
    except Exception:  # noqa: BLE001 - unreadable records: no claim either way
        return None
    return {"rows": len(common), "of": len(tried), "gain": (sum(ca) - sum(cb)) / len(common), "p": p}


def _worse(project: Any, sid: str, a: str, b: str) -> bool:
    """Eval ``a`` scored worse than eval ``b`` in the metric's recorded direction (``kernel.metric``)."""
    from opentrain.kernel import metric

    ra, rb = score_exists(project, a), score_exists(project, b)
    va, vb = metric.value(ra), metric.value(rb)
    higher = metric.higher_better(ra, _target(project, sid))
    if va is None or vb is None or higher is None:
        return False
    return va < vb if higher else va > vb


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
        out["spent"] = float(chat_summary(project, sid)["spent_usd"])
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


# ---------------------------------------------------------------- moving an item

def update(project: Any, sid: str, item: str, status: str, reason: str = "", evidence: list[Any] | None = None,
           by: str = "", against: str = "", outcome: str = "", built: Any = None) -> dict[str, Any]:
    """Move one item to ``status`` (see the module). ``evidence``: optional refs, kept as given. ``built``: what was
    actually built, as given (``{"rows": 598, "epochs": 2}``: its numbers sit beside the item's planned settings;
    words are kept as said). ``against``: for a scored item, the eval it is compared with: when the item's eval is
    worse by less than noise, it is recorded as inconclusive. ``outcome``: the agent's own word, kept as given. Raises ``WorkError`` only for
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
        reason = _flat(reason)
        refs = [*named, *(x for x in bound if x not in named)]
        if status == "scored" and not any(x["type"] == "eval" or (x["type"] == "job" and x.get("state") == "succeeded")
                                          for x in refs):
            raise WorkError("Not recorded: nothing bound to this item or named in `evidence` has a recorded eval "
                            "or a succeeded run, so it cannot be scored yet. Name the eval or run (eval:<id>, "
                            "job:<id>), or run it with `item: " + it["id"] + "`")
        if status in NEEDS_REASON and not reason:
            raise WorkError(f"To mark it {status}, say why in a sentence (`reason`)")
        own = next((x.get("eval") or x["id"] for x in refs if x["type"] == "eval" or x.get("eval")), None)
        other = against.removeprefix("eval:").strip()
        if status == "scored" and own and other and _worse(project, sid, own, other) \
                and within_noise(project, own, other):
            from opentrain.evals.datasets import NOISE_P

            status, outcome = "inconclusive", f"lost by less than noise (two-sided paired test, p > {NOISE_P:g})"
        now = time.time()
        new = {**it, "status": status, "evidence": refs, "updated": now, "set_by": "agent",
               "history": [*it.get("history", []), {"status": it["status"], "at": it.get("updated")}]}
        new.pop("unsettled", None)
        for k, v in (("reason", reason), ("by", _short(by, 160)), ("outcome", _short(outcome, 80)),
                     ("against", _flat(against))):
            if v:
                new[k] = v
            else:
                new.pop(k, None)
        if built:
            new["built"] = _setting_numbers(built) if isinstance(built, dict) else []
            new["built_said"] = _flat(built)
        if new.get("planned"):
            jobs = [j for j in (_job(project, x) for x in new.get("jobs") or []) if j]
            if short := _short_of(new["planned"], _built(project, jobs) + list(new.get("built") or [])):
                new["short"] = short
        rec_items = [new if i["id"] == it["id"] else i for i in items]
        project.store.update("work", rec["id"], {"items": rec_items, "updated": now})
        return new


def job_started(project: Any, sid: str, ref: str | None, job_id: str, step: str = "", hint: str = "") -> str | None:
    """A job started: bound to the work item its call named (``ref``: the item's id, or a plan step exactly one
    item runs under), else to nothing. A job's name or command never binds it (``hint`` is unused, kept for
    callers). The item is running from then on, even one the agent had set aside. Returns the item's id, or None."""
    from opentrain.kernel.store import lock_for

    root = _root(project, sid)
    with lock_for(f"work:{root}"):
        rec = record(project, sid)
        items = (rec or {}).get("items") or []
        if not any(i["id"] == ref for i in items):
            under = [i["id"] for i in items if ref and i.get("step") == ref]
            ref = under[0] if len(under) == 1 else None
        it = next((i for i in items if i["id"] == ref), None)
        if it is None:
            return None
        new = {**it, "jobs": [*it.get("jobs", []), job_id], **({"step": step} if step else {})}
        new.pop("set_by", None)
        if it["status"] != "scored":
            new["status"] = "running"
        project.store.update("work", rec["id"], {"items": [new if i["id"] == ref else i for i in items]})
        return ref


def step_moved(project: Any, sid: str, job_id: str, step: str) -> None:
    """A job was put on another plan step: its item runs under that one from now on."""
    from opentrain.kernel.store import lock_for

    root = _root(project, sid)
    with lock_for(f"work:{root}"):
        rec = record(project, sid)
        if rec and any((i.get("jobs") or [None])[-1] == job_id for i in rec.get("items") or []):
            project.store.update("work", rec["id"], {"items": [
                {**i, "step": step} if (i.get("jobs") or [None])[-1] == job_id else i for i in rec["items"]]})


def step_for(project: Any, sid: str, ref: str | None) -> str | None:
    """The plan step a call that named ``ref`` runs under: the step itself, or the step its work item ran under."""
    if not ref:
        return None
    rec = record(project, sid)
    it = next((i for i in (rec or {}).get("items") or [] if i["id"] == ref), None)
    return (it or {}).get("step") or (None if it else ref)


# ---------------------------------------------------------------- the end of a run

def _started_since(project: Any, sid: str, at: float) -> bool:
    """Whether the agent started a job after ``at``. One that work already going started by itself (a ladder's rung, a
    job of a subagent that was there before) is not the agent's."""
    def made(x: dict[str, Any]) -> float:
        return float((x.get("time") or {}).get("created") or 0)

    root = _root(project, sid)
    chat = {root} | {x["id"] for x in project.store.find("session", parent_id=root) if made(x) > at}
    return any(j.get("session_id") in chat and not j.get("under") and made(j) > at for j in project.store.find("job"))


def end(project: Any, sid: str, reason: str, person_asked: bool = False, goal_met: bool = False) -> dict[str, Any]:
    """The agent ends the run, in its own words: no more wake-ups or pushes until it starts a job after
    it, or the person turns autonomous mode on again. ``person_asked``: it says they asked for the end, which
    holds a run with a time limit as their Stop does. ``goal_met``: it says the goal is reached, which ends a run with a
    time limit. That is the agent's word alone: the plan's target may be older than what the person asks for now.
    Kept on the work list, or on the chat itself before there is one (a run can end before a recipe)."""
    from opentrain.kernel import autonomy
    from opentrain.kernel.store import lock_for

    reason = _flat(reason)
    if not reason:
        raise WorkError("To end the run, say why in a sentence (`reason`)")
    root = _root(project, sid)
    with lock_for(f"work:{root}"):
        out = {"reason": reason, "at": time.time(),
               **({"person_asked": True} if person_asked else {}), **({"goal_met": True} if goal_met else {})}
        if (rec := record(project, sid)) is not None:
            project.store.update("work", rec["id"], {"ended": out})
        else:
            project.store.update("session", root, {"metadata": {"run_ended": out}})
        if person_asked and autonomy.timed(project, root):
            project.store.update("session", root, {"metadata": {"auto_held": time.time()}})
        return out


def reopen(project: Any, sid: str) -> None:
    """The person turned the run on again: an earlier ``plan end`` no longer holds."""
    if (rec := record(project, sid)) is not None and rec.get("ended"):
        project.store.update("work", rec["id"], {"ended": None})
    project.store.update("session", _root(project, sid), {"metadata": {"run_ended": None}})


def ended(project: Any, sid: str) -> dict[str, Any] | None:
    """The agent's own end of the run, unless it started a job since (``_started_since``). Of a run with a time limit, only one
    made with the goal met: any other end is the person's (``auto_held``)."""
    from opentrain.kernel import autonomy

    e = (record(project, sid) or {}).get("ended")
    if not e:
        try:
            e = ((project.store.get("session", _root(project, sid)) or {}).get("metadata") or {}).get("run_ended")
        except Exception:  # noqa: BLE001 - no session: no end recorded
            e = None
    if not e or _started_since(project, sid, float(e["at"])):
        return None
    if autonomy.timed(project, sid) and not e.get("goal_met"):
        return None
    return e


def open_items(project: Any, sid: str) -> list[dict[str, Any]]:
    """Items with no outcome yet; the ship step stays among them until it is shipped or skipped."""
    return [i for i in (_synced(project, sid) or {}).get("items") or [] if not done(i)]


def _target(project: Any, sid: str) -> Any:
    try:
        from opentrain.kernel.plan import show

        return ((show(project, sid) or {}).get("brief") or {}).get("target")
    except Exception:  # noqa: BLE001 - no plan
        return None


def scores(project: Any, sid: str) -> list[dict[str, Any]]:
    """What was scored in this chat (``evals.scoreboard``): its evals and its subagents', and any eval a
    work item names as its evidence."""
    from opentrain import scope
    from opentrain.evals.scoreboard import scoreboard
    from opentrain.kernel.autonomy import _chat_evals

    found = {r["id"]: r for r in _chat_evals(project, sid)}
    items = (_synced(project, sid) or {}).get("items") or []
    with scope.chat(project, sid):
        for e in (e for i in items for e in i.get("evidence") or []):
            ref = e.get("eval") or e.get("id")
            if e["type"] in ("eval", "job") and ref not in found and (ev := score_exists(project, ref)) and scope.ours(ev.get("session_id")):
                found[ref] = ev
    newest = sorted(found.values(), key=lambda r: float(r.get("time") or 0), reverse=True)
    return scoreboard(newest, lambda r: r.get("version") or r.get("target"))


def hand_over(project: Any, sid: str, why: str) -> dict[str, Any] | None:
    """Money or time is running out: kept with the work list, whose report then says so beside every score there is
    (``report_lines``). No result is picked here: with none put live by the gate, that is the agent's call in its
    report, and the person's."""
    rec = record(project, sid)
    if rec is None:
        return None
    out = {"why": why, "at": time.time()}
    project.store.update("work", rec["id"], {"handed_over": out})
    return out


def _held_back(project: Any) -> list[str]:
    """A fact for the delivery step: the share of each training dataset held out on import (the Trainfile)."""
    try:
        from opentrain.kernel.trainfile import for_project

        share = for_project(project.directory).heldout_fraction
        if share:
            return [f"{share:.0%} of each training dataset is held out on import (not trained on) unless that "
                    "dataset is the final test"]
    except Exception:  # noqa: BLE001 - no Trainfile here
        pass
    return []


def shown(project: Any, sid: str) -> dict[str, Any] | None:
    """The work list as the agent and the report read it: every item with its status (one with no final status
    is "not done"), the open count and the next-to-try list."""
    rec = _synced(project, sid)
    if rec is None:
        return None
    keys = ("id", "kind", "title", "status", "reason", "by", "outcome", "evidence", "jobs", "short", "version",
            "unshipped", "unsettled")
    items = []
    for i in rec.get("items") or []:
        row = {k: i[k] for k in keys if i.get(k)} | {"done": done(i)}
        if i.get("kind") == "final":
            row["detail"] = i.get("detail") or SHIP_DETAIL
            if back := _held_back(project):
                row["held_back"] = back
        items.append(row)
    return {"recipe": rec.get("recipe"), "items": items, "open": sum(1 for i in items if not i["done"]),
            "next_to_try": next_to_try(project, sid), **({"handed_over": rec["handed_over"]}
                                                         if rec.get("handed_over") else {})}


def _self_scored_text(project: Any, sid: str) -> str:
    """With no recorded score: what the chat's own scripts scored (the newest per metric), said as such, or
    "nothing scored" when they scored nothing either."""
    try:
        from opentrain.evals.frozen import self_scored

        rows = self_scored(project.state, sid)
    except Exception:  # noqa: BLE001 - an unreadable note is no score
        rows = []
    newest: dict[str, tuple[float, str]] = {}
    for r in rows:
        for sc in r.get("scores") or []:
            if isinstance(sc.get("value"), (int, float)):
                newest[sc["metric"]] = (sc["value"], r.get("job") or "")
    if not newest:
        return "nothing scored"
    said = ", ".join(f"{m} {v:.4g} (run {j})" for m, (v, j) in newest.items())
    return f"no recorded score; self-scored by its own scripts (not frozen): {said}"


def shipped_line(project: Any, sid: str, w: dict[str, Any]) -> str:
    """What shipped, from the record only: a model version the delivery step registered, else why it registered none;
    and which version of the chat the gate put live, also when the delivery step names another. The agent may close
    the step whenever it judges; it is called delivered only when a registered version shows it."""
    ship = next((i for i in w["items"] if i.get("kind") == "final"), None)
    if ship is None:
        return ""
    live = _promoted(project, sid)
    if live and ship.get("version") in (None, live):  # the version record says what shipped: the gate put it live
        return f"Delivered: {live}, promoted by the gate{_gate_said(project, live)}" + _deliverable(project)
    if ship.get("version") and ship["status"] in ("scored", "done"):
        return (f"Delivered: delivery step ({ship['version']})"
                + ("" if ship["status"] == "scored" else ", with no eval of it recorded")
                + (f"; the gate put {live} live" if live else ""))
    gate = (f"the gate put {live} live" if live else "no version of this chat is live through the gate"
            if scores(project, sid) else _self_scored_text(project, sid))
    if ship["status"] in ("scored", "done"):
        why = f"marked {ship['status']} by the agent, with no model version registered by it"
    elif ship["done"]:
        why = ship.get("reason") or ship["status"]
    else:
        why = {"running": _unsettled(ship) or ("it ran, but no version from it is registered or shipped yet"
                                               if ship.get("unshipped") else "it is still running"),
               "failed": "the final run failed", "inconclusive": ship.get("reason") or "inconclusive"
               }.get(ship["status"], "not started")
    return f"Delivered: {gate}; delivery step not done: {why}"


def _gate_said(project: Any, version: str) -> str:
    """The gate's own numbers for ``version`` (its record), in a few words, or nothing."""
    try:
        from opentrain.evals.registry import Registry

        d = Registry(project.state).get(version).scores or {}
    except Exception:  # noqa: BLE001 - the line goes without them
        return ""
    if isinstance(d.get("candidate_score"), (int, float)) and isinstance(d.get("baseline_score"), (int, float)):
        on = d.get("judged_on")
        return (f" ({d['candidate_score']:.4g} against {d.get('baseline')} at {d['baseline_score']:.4g}"
                + (f" on {on}" if on else "") + (f", evals {d.get('candidate_eval')} and {d.get('baseline_eval')}"
                                                if d.get("candidate_eval") else "") + ")")
    return ""


def _deliverable(project: Any) -> str:
    try:
        from opentrain.app.delivery import line

        said = line(project.state)
    except Exception:  # noqa: BLE001
        said = ""
    return f". {said}" if said else ""


def report_lines(project: Any, sid: str) -> list[str]:
    """What shipped, how many scores there are and where they are listed, every item and its status, then the
    next-to-try list: the report's work section, made from the record."""
    from opentrain.evals.scoreboard import table_at
    from opentrain.kernel.plan import unseen_ends

    w = shown(project, sid)
    if not w:
        return []
    lines = [x for x in (shipped_line(project, sid, w),) if x]
    if (said := _deliverable(project)) and not any(said[2:] in x for x in lines):
        lines.append(said[2:])
    if w.get("handed_over"):
        lines.append(f"The work stopped with items open: {w['handed_over']['why']}.")
    if scored := scores(project, sid):
        tests = {(s["dataset"], s["split"], s["test"], s["rows_sha"]) for s in scored}
        lines.append(f"Scores recorded here: {len(scored)}, of {len({s['model'] for s in scored})} model(s) on "
                     f"{len(tests)} test(s), none ranked; each with its groups is in {table_at(project.state)}")
    lines.append(f"Work list ({len(w['items']) - w['open']} of {len(w['items'])} items have an outcome):")
    for i in w["items"]:
        status = i["status"] if i["done"] else "not done"
        why = "; ".join(x for x in (f"by {i['by']}" if i.get("by") else "", i.get("outcome", ""),
                                    i.get("reason", ""), _unsettled(i), *(i.get("short") or [])) if x)
        refs = ", ".join(f"{e['type']} {e.get('id') or ''}".strip() for e in i.get("evidence") or [])
        lines.append(f"- {i['id']} {i['title']}: {status}" + (f" ({why})" if why else "")
                     + (f" [{refs}]" if refs else ""))
    lines += [f"- plan step {x}" for x in unseen_ends(project, sid)]
    if w["next_to_try"]:
        lines.append("Next to try: " + "; ".join(f"{e['title']} ({e['status']}" + (f": {e['reason']}" if e.get("reason") else "")
                                                 + ")" for e in w["next_to_try"]))
    return lines


def left_text(r: dict[str, Any]) -> str:
    if r["usd_limit"] is not None:
        return f"${r['usd_left'] or 0:.2f} of the ${r['usd_limit']:.2f} limit left"
    return f"${r['spent']:.2f} spent, no spend limit"


def bind_tools(reg: Any) -> None:
    """Give each job-starting operation an ``item`` argument: the work item (or plan step) it is for. The call's
    job is bound to it (``kernel.tool.run`` sets ``ToolContext.for_item``) instead of the first open step."""
    for name in BINDS:
        t = reg.tools.get(name)
        if t is None or BIND in t.schema.get("properties", {}):
            continue
        t.schema = {**t.schema, "properties": {**t.schema.get("properties", {}), BIND: {
            "type": "string", "description": "the work item (or plan step) this run is for"}}}
        t.binds = True
