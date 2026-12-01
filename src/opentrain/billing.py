"""Money as the provider bills it.

While a job runs, its cost is OpenTrain's estimate (GPU time at the list price), marked ``estimate``.
Once the provider's own billing has the hours the job ran in, the job's cost is replaced by what the
provider charged, marked with the provider's name. Modal: ``modal.billing.workspace_billing_report`` per
app, hourly (Team and Enterprise plans; usually minutes behind). A model server shared by several jobs
in one hour is split by how much of the hour each job used. Other providers keep the estimate until
their billing is connected here: RunPod (``GET /v2/billing/pods``), Tinker (``get_billing_usage``) and
Fireworks (training reported as accelerator-seconds) are the next ones.
"""

from __future__ import annotations

import datetime as dt
import logging
import time
from typing import Any

log = logging.getLogger(__name__)
SETTLE_AFTER = 15 * 60
"""Seconds after a job ends before its last hour is asked for (Modal reports complete hours, minutes late)."""
GIVE_UP_AFTER = 48 * 3600


def _hour(ts: float) -> dt.datetime:
    t = dt.datetime.fromtimestamp(ts, dt.timezone.utc)
    return t.replace(minute=0, second=0, microsecond=0)


def _rows(start: float, end: float, report=None) -> list[dict[str, Any]] | None:
    """Modal's hourly billing rows covering [start, end], or None when they cannot be read."""
    import warnings

    try:
        if report is None:
            from modal.billing import workspace_billing_report as report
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
        h0 = h0 if h0.tzinfo else h0.replace(tzinfo=dt.timezone.utc)
        cost = r.get("cost")
        out.append({"object_id": r.get("object_id"), "description": r.get("description"), "hour": h0.timestamp(),
                    "cost": float(cost if not isinstance(cost, dict) else sum(float(v) for v in cost.values()))})
    return out


def _overlap(a0: float, a1: float, b0: float, b1: float) -> float:
    return max(0.0, min(a1, b1) - max(a0, b0))


def modal_cost(*, start: float, end: float, app_name: str | None = None, app_id: str | None = None,
               others: list[tuple[float, float]] | None = None, report=None) -> float | None:
    """What Modal charged one job for an app it used between ``start`` and ``end``. Each hour's bill is
    split among the jobs that used the app in that hour (``others``: their start and end), by how long
    each used it; a job alone in an hour pays all of it (the server's start and idle minutes included).
    None when the report cannot be read."""
    rows = _rows(start, end, report)
    if rows is None:
        return None
    total = 0.0
    for r in rows:
        if (app_id and r["object_id"] != app_id) or (not app_id and r["description"] != app_name):
            continue
        h0, h1 = r["hour"], r["hour"] + 3600
        mine = _overlap(start, end, h0, h1)
        if mine <= 0:
            continue
        theirs = sum(_overlap(s0, s1, h0, h1) for s0, s1 in (others or []))
        total += r["cost"] * mine / (mine + theirs)
    return round(total, 4)


def reconcile(project: Any, now: float | None = None, report=None) -> int:
    """Replace finished jobs' estimates with what Modal billed. Returns how many jobs were updated."""
    now = now or time.time()
    jobs = project.store.find("job")
    done = 0
    for j in jobs:
        if j.get("state") not in ("succeeded", "failed", "cancelled") or j.get("cost_source") not in (None, "estimate"):
            continue
        t = j.get("time") or {}
        start, end = t.get("started"), t.get("ended")
        if not start or not end or now - end < SETTLE_AFTER or now - end > GIVE_UP_AFTER:
            continue
        app_name, app_id = j.get("serving_app"), j.get("modal_app")
        if not app_id and j.get("backend") == "modal" and j.get("backend_job"):  # a training run: its own app
            try:
                from .backends import JobStore

                app_id = JobStore(project.state).load(j["backend_job"]).get("modal_app")
            except Exception:  # noqa: BLE001 - its record is gone: keep the estimate
                app_id = None
        if not (app_name or app_id):
            continue
        others = [((o.get("time") or {}).get("started") or 0, (o.get("time") or {}).get("ended") or now)
                  for o in jobs if o["id"] != j["id"] and app_name and o.get("serving_app") == app_name]
        usd = modal_cost(start=start, end=end, app_name=app_name, app_id=app_id, others=others, report=report)
        if usd is None:
            continue
        project.store.update("job", j["id"], {"cost_usd": usd, "cost_source": "modal",
                                              "estimate_usd_was": j.get("cost_usd")})
        done += 1
    return done
