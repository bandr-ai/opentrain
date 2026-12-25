"""Money as the provider bills it.

While a job runs, its cost is OpenTrain's estimate (GPU time at the list price), marked ``estimate``.
Once the provider's own billing has the hours the job ran in, the job's cost is replaced by what the
provider charged, marked with the provider's name, and the spend ledger is corrected by the difference
(more spent than estimated adds to the chat's spend; less takes it off). Modal: ``modal.billing.workspace_billing_report`` per
app, hourly (Team and Enterprise plans; usually minutes behind). RunPod: ``GET /v2/billing/pods`` per
pod, hourly (a key with billing:read). Each hour's bill is split among the jobs that used that app or pod
in it; a Modal app an agent's command job started (``gpus.ModalWatch``) is billed to that job until the app
stops, even when it outlives the job: until then each reconcile charges what it has billed so far. A paid command
job whose apps no watch claimed (``cost_source`` "pending": nothing measured it) is matched to the apps created in
the Modal environment while it ran, when no other job of the project ran then and no job claims them. A job that
used a model server (``serving_apps``) is billed its share of that app's hours from its start to the server's idle
window after its end (``serve_scaledown_seconds``), so the cold start and the idle tail are in it. Tinker
reports its own per-session estimate, and Fireworks reports training only as accelerator-seconds, so their
jobs keep OpenTrain's figure, marked as an estimate.
"""

from __future__ import annotations

import datetime as dt
import functools
import logging
import time
from typing import Any

from opentrain.kernel.cost import ACCRUED, BILLED, METERED, QUOTE, record

log = logging.getLogger(__name__)
SETTLE_AFTER = 15 * 60
"""Seconds after a job ends before its last hour is asked for (Modal reports complete hours, minutes late)."""
GIVE_UP_AFTER = 48 * 3600
LAG_ACCEPT = 6 * 3600
"""Modal's report can lag hours. Until it has an hour at or past the job's last one, what it shows may be part of
the bill, so it is not taken as final (the job keeps the figure measured from its run time); after this long with
nothing later reported (an idle workspace), what is there is taken."""


def _hour(ts: float) -> dt.datetime:
    t = dt.datetime.fromtimestamp(ts, dt.UTC)
    return t.replace(minute=0, second=0, microsecond=0)


def _modal_report(account: str | None, **kw: Any) -> Any:
    """Modal's billing report of one account (a profile; None: the one active now)."""
    from modal.billing import workspace_billing_report

    from opentrain.serve.modal_account import reachable, sdk, using

    if not reachable(account):
        raise RuntimeError(f"the Modal profile {account} cannot be used now")  # another account's bill has no such app
    with using(account):
        return workspace_billing_report(**kw, **sdk())


def _listed(account: str | None) -> list[dict[str, Any]] | None:
    """The apps of one Modal account, or None when it cannot be asked."""
    from opentrain.serve.gpus import _modal_apps
    from opentrain.serve.modal_account import reachable, using

    if not reachable(account):
        return None
    with using(account):
        return _modal_apps()


def _rows(start: float, end: float, report=None) -> list[dict[str, Any]] | None:
    """Modal's hourly billing rows covering [start, end], or None when they cannot be read."""
    import warnings

    report = report or functools.partial(_modal_report, None)
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            rows = report(start=_hour(start), end=_hour(end) + dt.timedelta(hours=1), resolution="h")
    except Exception as exc:  # noqa: BLE001 - not on a plan with billing reports, or offline
        log.info("modal billing report unavailable: %s", exc)
        return None
    out = []
    for r in rows:
        r = r if isinstance(r, dict) else dict(getattr(r, "__dict__", {}))
        h0 = r.get("interval_start")
        h0 = h0 if isinstance(h0, dt.datetime) else dt.datetime.fromisoformat(str(h0))
        h0 = h0 if h0.tzinfo else h0.replace(tzinfo=dt.UTC)
        cost = r.get("cost")
        out.append({"object_id": r.get("object_id"), "description": r.get("description"), "hour": h0.timestamp(),
                    "cost": float(cost if not isinstance(cost, dict) else sum(float(v) for v in cost.values()))})
    return out


def _overlap(a0: float, a1: float, b0: float, b1: float) -> float:
    return max(0.0, min(a1, b1) - max(a0, b0))


def modal_cost(*, start: float, end: float, app_name: str | None = None, app_id: str | None = None,
               others: list[tuple[float, float]] | None = None, report=None,
               complete_by: float | None = None, now: float | None = None, tail: float = 0.0) -> float | None:
    """What Modal charged one job for an app it used between ``start`` and ``end``. Each hour's bill is
    split among the jobs that used the app in that hour (``others``: their start and end), by how long
    each used it; a job alone in an hour pays all of it (the server's start and idle minutes included).
    None when the report cannot be read, or, with ``complete_by`` (a time), when it does not yet reach the hour
    holding ``end`` and that time has not passed: the bill may still be coming in (``LAG_ACCEPT``). ``tail``:
    seconds after ``end`` the app still bills for the job (a model server's idle window before it scales down);
    an hour the tail reaches is split like the rest, and need not be reported yet."""
    rows = _rows(start, end + tail, report)
    if rows is None:
        return None
    if complete_by is not None and (now or time.time()) < complete_by and end > start \
            and not any(r["hour"] >= _hour(end - 1).timestamp() for r in rows):
        return None
    total = 0.0
    for r in rows:
        if (app_id and r["object_id"] != app_id) or (not app_id and r["description"] != app_name):
            continue
        h0, h1 = r["hour"], r["hour"] + 3600
        mine = _overlap(start, end + tail, h0, h1)
        if mine <= 0:
            continue
        theirs = sum(_overlap(s0, s1, h0, h1) for s0, s1 in (others or []))
        total += r["cost"] * mine / (mine + theirs)
    return round(total, 4)


def runpod_cost(*, pod_id: str, start: float, end: float, others: list[tuple[float, float]] | None = None,
                fetch=None) -> float | None:
    """What RunPod charged for one pod between two times, from ``GET /v2/billing/pods`` (hourly buckets,
    key with billing:read), each hour split among the jobs that used the pod like Modal's. None when it
    cannot be read."""
    import json as _json
    import urllib.parse
    import urllib.request

    try:
        if fetch is None:
            from opentrain.recipes.backends.runpod_backend import api_key

            key = api_key()
            if not key:
                return None
            q = urllib.parse.urlencode({"podId": pod_id, "bucketSize": "hour",
                                        "startTime": _hour(start).isoformat().replace("+00:00", "Z"),
                                        "endTime": (_hour(end) + dt.timedelta(hours=1)).isoformat().replace("+00:00", "Z")})
            req = urllib.request.Request(f"https://api.runpod.io/v2/billing/pods?{q}",
                                         headers={"Authorization": f"Bearer {key}"})
            with urllib.request.urlopen(req, timeout=30) as r:  # noqa: S310
                body = _json.loads(r.read().decode())
        else:
            body = fetch(pod_id)
    except Exception as exc:  # noqa: BLE001 - no billing scope, offline: keep the estimate
        log.info("runpod billing unavailable: %s", exc)
        return None
    total = 0.0
    for rec in body.get("records") or []:
        if rec.get("podId") not in (None, pod_id):
            continue
        h0 = dt.datetime.fromisoformat(str(rec["startTime"]).replace("Z", "+00:00")).timestamp()
        h1 = dt.datetime.fromisoformat(str(rec.get("endTime") or rec["startTime"]).replace("Z", "+00:00")).timestamp()
        h1 = h1 if h1 > h0 else h0 + 3600
        mine = _overlap(start, end, h0, h1)
        if mine <= 0:
            continue
        theirs = sum(_overlap(s0, s1, h0, h1) for s0, s1 in (others or []))
        total += float(rec.get("totalAmount") or 0.0) * mine / (mine + theirs)
    return round(total, 4)


def _correct(project: Any, j: dict[str, Any], usd: float, source: str) -> None:
    """The bill replaces the job's estimate, in the spend ledger first and then on the job. The ledger keeps
    one correction per job, set to the bill less the estimate it first charged (a total, not an addition), so
    a retry, or a later and larger bill after the job's own write failed, never charges a correction twice.
    The job is marked billed only once the ledger has it: a failed ledger write leaves it for the next try."""
    estimate = float(j.get("estimate_usd_was", j.get("cost_usd")) or 0.0)
    from opentrain.kernel.spend import Ledger

    ledger = Ledger(project.state)
    rid = j.get("reservation")  # a command job's own entry: its chat's run is there, not on the job
    run_id = j.get("run_id") or ((ledger.entry(rid) or {}).get("run_id") if rid else None)
    final = source != "estimate"  # "estimate": an app still up, billed so far
    ledger.correct(f"bill:{j['id']}", round(usd - estimate, 6),
                   f"{source} bill for {j.get('title') or j['id']} (correction of the estimate)", run_id,
                   how=BILLED if final else None)
    if rid and final:
        ledger.billed(rid)
    fields: dict[str, Any] = {"cost_usd": usd, "cost_source": source, "estimate_usd_was": estimate}
    if final:
        fields["cost"] = {**record(j), BILLED: {"usd": usd, "source": source, "through": time.time()}}
    project.store.update("job", j["id"], fields)


def _ts(v: Any) -> float | None:
    try:
        return dt.datetime.fromisoformat(str(v)).timestamp() if v else None
    except ValueError:
        return None


def _stops(j: dict[str, Any], listing: list[dict[str, Any]] | None, now: float) -> dict[str, float | None] | None:
    """When each Modal app the job's command started stopped (None: still up), from Modal's app list; an app
    no longer listed is gone by now. None when Modal cannot be asked and some app's stop is not yet known."""
    known = dict(j.get("modal_apps_stopped") or {})
    if any(a not in known for a in j["modal_apps"]):
        if listing is None:
            return None
        by_id = {a.get("app_id"): a for a in listing}
        for aid in j["modal_apps"]:
            a = by_id.get(aid)
            if aid not in known and (a is None or a.get("state") == "stopped"):
                known[aid] = (_ts(a.get("stopped_at")) if a else None) or now
    return {aid: known.get(aid) for aid in j["modal_apps"]}


OPEN = (None, "estimate", "pending", METERED, ACCRUED, QUOTE)
"""The ``cost_source`` of a job whose figure the bill still replaces: measured here, or nothing measured it."""


def served(j: dict[str, Any]) -> list[str]:
    """The model servers (Modal app names) a job used."""
    return list(dict.fromkeys([*([j["serving_app"]] if j.get("serving_app") else []), *(j.get("serving_apps") or [])]))


def _idle_after() -> float:
    """How long a model server stays up after its last request (``serve_scaledown_seconds``): billed to the job."""
    try:
        from opentrain.kernel import settings

        return float(settings.get("serve_scaledown_seconds") or 0)
    except Exception:  # noqa: BLE001 - no settings here: no tail
        return 0.0


def _match_apps(project: Any, j: dict[str, Any], jobs: list[dict[str, Any]], listing: list[dict[str, Any]] | None,
                now: float) -> list[str]:
    """The Modal apps created while a pending command job ran that no job claims, when no other command job of
    the project ran at the moment each was created: they were this job's. Recorded on the job, so its bill is read."""
    if listing is None:
        return []
    from opentrain.serve.gpus import own_work, registry

    t = j.get("time") or {}
    start, end = t.get("started") or 0, t.get("ended") or now
    claimed = {a for o in jobs for a in (o.get("modal_apps") or [])}
    reg = registry()
    found = []
    for a in listing:
        aid, name, made = a.get("app_id"), str(a.get("description") or ""), _ts(a.get("created_at"))
        if not aid or aid in claimed or own_work(aid, name, reg) or made is None or not start <= made <= end:
            continue
        if (reg.get(aid) or {}).get("job_id") not in (None, j["id"]):
            continue
        if any(o["id"] != j["id"] and o.get("kind") == "command"
               and ((o.get("time") or {}).get("started") or 0) <= made <= ((o.get("time") or {}).get("ended") or now)
               for o in jobs):
            continue  # another command ran then too: it could be either's, so neither is billed for it
        found.append(aid)
    if found:
        project.store.update("job", j["id"], {"modal_apps": found, "modal_apps_matched": True})
    return found


def reconcile(project: Any, now: float | None = None, report=None, apps: Any = ...) -> int:
    """Replace finished jobs' estimates with what Modal billed. Returns how many jobs were updated. ``apps``:
    Modal's app list (else read once per account, only when a job's command started apps). Each job is looked up in
    the Modal account it ran in (``modal_profile``): any other has no bill for it, which would read as $0."""
    now = now or time.time()
    jobs = project.store.find("job")
    done = 0
    tail = _idle_after()
    listed: dict[str | None, Any] = {}

    def listing(account: str | None) -> list[dict[str, Any]] | None:
        if apps is not ...:
            return apps
        if account not in listed:
            listed[account] = _listed(account)
        return listed[account]

    for j in jobs:
        source, account = j.get("cost_source"), j.get("modal_profile")
        bill = report or functools.partial(_modal_report, account)
        if j.get("state") not in ("succeeded", "failed", "cancelled") or (
                source not in OPEN and not (source == "measured" and served(j))):
            continue  # a job that used a model server books its answers as measured: the server's bill replaces it
        t = j.get("time") or {}
        start, end = t.get("started"), t.get("ended")
        if not start or not end or now - end < SETTLE_AFTER:
            continue
        if source in ("pending", ACCRUED, QUOTE) and not j.get("modal_apps") and j.get("kind") == "command" \
                and not j.get("bill_not_found"):
            if now - end > GIVE_UP_AFTER:  # no bill was ever found for it: it stays at its estimate, said as one
                _give_up(project, j)
                continue
            if found := _match_apps(project, j, jobs, listing(account), now):
                j = {**j, "modal_apps": found}
        if j.get("modal_apps"):  # Modal apps the job's own command started (gpus.ModalWatch): each billed to it
            stops = _stops(j, listing(account), now)  # from the job's start until that app stops, however long after
            if stops is None:
                continue
            stopped = {a: s for a, s in stops.items() if s}
            if stopped != (j.get("modal_apps_stopped") or {}):  # kept: Modal lists a stopped app only for a while
                j = project.store.update("job", j["id"], {"modal_apps_stopped": stopped})
            last = max([end, *stopped.values()])
            if None not in stops.values() and now - last > GIVE_UP_AFTER:
                continue
            final = None not in stops.values()
            costs = [modal_cost(start=start, end=stops[a] or now, app_id=a, report=bill,
                                complete_by=last + LAG_ACCEPT if final else None, now=now) for a in j["modal_apps"]]
            if None in costs:
                continue
            usd = round(sum(c or 0.0 for c in costs), 4)
            if None not in stops.values() and now - last >= SETTLE_AFTER:  # all stopped, last hour billed: final
                done += _try_correct(project, j, usd, "modal")
            elif usd > float(j.get("cost_usd") or 0.0):  # still up: the spend gets what it has billed so far
                done += _try_correct(project, j, usd, "estimate")
            continue
        if now - end > GIVE_UP_AFTER:
            continue
        servers = served(j)
        if servers and not j.get("modal_app"):  # each server it used, from its start to the server's idle tail
            costs = []
            for name in servers:
                others = [((o.get("time") or {}).get("started") or 0, ((o.get("time") or {}).get("ended") or now) + tail)
                          for o in jobs if o["id"] != j["id"] and name in served(o)]
                costs.append(modal_cost(start=start, end=end, app_name=name, others=others, report=bill,
                                        complete_by=end + LAG_ACCEPT, now=now, tail=tail))
            if None not in costs:
                done += _try_correct(project, j, round(sum(c or 0.0 for c in costs), 4), "modal")
            continue
        app_name, app_id = j.get("serving_app"), j.get("modal_app")
        backend_rec: dict[str, Any] = {}
        if j.get("backend_job"):
            try:
                from opentrain.recipes.backends import JobStore

                backend_rec = JobStore(project.state).load(j["backend_job"])
            except Exception:  # noqa: BLE001 - its record is gone: keep the estimate
                backend_rec = {}
        if backend_rec.get("modal_profile"):  # a training run keeps its account on its own record
            bill = report or functools.partial(_modal_report, backend_rec["modal_profile"])
        if j.get("backend") == "runpod" and backend_rec.get("pod"):  # a training run on its own pod
            usd = runpod_cost(pod_id=backend_rec["pod"], start=start, end=end)
            if usd is not None:
                done += _try_correct(project, j, usd, "runpod")
            continue
        if not app_id and j.get("backend") == "modal":  # a training run: its own app
            app_id = backend_rec.get("modal_app")
        if not (app_name or app_id):
            continue
        others = [((o.get("time") or {}).get("started") or 0, (o.get("time") or {}).get("ended") or now)
                  for o in jobs if o["id"] != j["id"] and app_name and o.get("serving_app") == app_name]
        usd = modal_cost(start=start, end=end, app_name=app_name, app_id=app_id, others=others, report=bill,
                         complete_by=end + LAG_ACCEPT, now=now)
        if usd is None:
            continue
        done += _try_correct(project, j, usd, "modal")
    return done


def _give_up(project: Any, j: dict[str, Any]) -> None:
    """A job whose bill was never found: it stays at what it accrued, and the job says no bill was found."""
    try:
        project.store.update("job", j["id"], {"bill_not_found": True})
    except Exception:  # noqa: BLE001 - tried again next time
        log.exception("could not record that no bill was found for job %s", j["id"])


def _try_correct(project: Any, j: dict[str, Any], usd: float, source: str) -> int:
    try:
        _correct(project, j, usd, source)
        return 1
    except Exception:  # noqa: BLE001 - the job stays an estimate: the next reconcile tries again
        log.exception("could not record the %s bill for job %s; will retry", source, j["id"])
        return 0
