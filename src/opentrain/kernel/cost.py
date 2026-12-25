"""What a job's work cost: one record on the job (``cost``) and one rule for the figure its spend shows.

The record keeps, each as it becomes known:

* ``quote``: the estimate approved before the job started. Never spent: a job that started is booked at what it
  accrued, metered or was billed.
* ``accrued``: its run time at its rate (the ``usd_per_hour`` given, else the rate its quote implies over its
  expected minutes), from its start ``from`` (``work_began``, when its container came up on a provider, where that is
  known: an image build and a queue for a GPU are not GPU time) to ``to``, the last moment the provider or its log showed it alive.
* ``metered``: what Modal's containers of its apps cost at list price (``kernel.metering``); ``complete`` when every
  app was metered.
* ``billed``: what the provider billed (``billing.reconcile``), with whose bill it is.

``booked`` picks the figure: billed, else metered when complete, else accrued. Only a job with no rate to accrue by
keeps its quote, and it is said as a quote. The spend ledger records the same kind with each settlement
(``spend.Ledger.settle``).
"""

from __future__ import annotations

from typing import Any

from opentrain.kernel.spend import ACCRUED, BILLED, METERED, QUOTE, Ledger

__all__ = ["ACCRUED", "BILLED", "METERED", "QUOTE", "accrued", "book", "booked", "rate", "record"]


def rate(j: dict[str, Any]) -> tuple[float | None, str]:
    """The job's dollars per hour and how it is known; ``(None, "")`` with no rate."""
    per_h = j.get("usd_per_hour")
    if isinstance(per_h, (int, float)) and per_h > 0:
        return float(per_h), f"${per_h:g}/h"
    quote, minutes = j.get("estimate_usd"), j.get("expected_minutes")
    if isinstance(quote, (int, float)) and quote > 0 and isinstance(minutes, (int, float)) and minutes > 0:
        per_h = quote / minutes * 60
        return per_h, f"${per_h:.2f}/h, the rate its ${quote:g} quote for {minutes:g} min implies"
    return None, ""


def accrued(j: dict[str, Any], to: float, why: str, up: bool = True) -> dict[str, Any] | None:
    """What the job accrued from its start to ``to`` at its rate (``why``: how ``to`` is known); None with no rate.
    ``up``: False when the provider was asked and no container of the job has come up: no GPU time to count yet."""
    per_h, how = rate(j)
    start = j.get("work_began") or j.get("began") or (j.get("time") or {}).get("started")
    if per_h is None or not start:
        return None
    if not up and not j.get("work_began"):
        return {"usd": 0.0, "rate": round(per_h, 4), "from": float(start), "to": float(to),
                "basis": f"no container of it came up {why}, so no GPU time is counted (what the provider charges for "
                         "the image build or a failed start comes with its bill)"}
    secs = max(0.0, float(to) - float(start))
    return {"usd": round(per_h * secs / 3600, 4), "rate": round(per_h, 4), "from": float(start), "to": float(to),
            "basis": f"{secs / 60:.1f} min at {how}, {why}"}


def record(j: dict[str, Any]) -> dict[str, Any]:
    """The job's cost record; for a job recorded before there was one, what its fields say (its quote, and what a
    meter read while it ran)."""
    if isinstance(j.get("cost"), dict):
        return dict(j["cost"])
    rec: dict[str, Any] = {"quote": j.get("estimate_usd")}
    if j.get("cost_source") == METERED and isinstance(j.get("cost_usd"), (int, float)):
        rec[METERED] = {"usd": float(j["cost_usd"]), "complete": True, "how": "its Modal apps' containers"}
    return rec


def booked(rec: dict[str, Any]) -> tuple[float, str]:
    """The figure a cost record is booked at and its kind: billed, else metered when every app was metered, else
    accrued, else (no rate to accrue by) the quote."""
    if isinstance((b := rec.get(BILLED) or {}).get("usd"), (int, float)):
        return round(float(b["usd"]), 4), BILLED
    if (m := rec.get(METERED) or {}).get("complete") and isinstance(m.get("usd"), (int, float)):
        return round(float(m["usd"]), 4), METERED
    if isinstance((a := rec.get(ACCRUED) or {}).get("usd"), (int, float)):
        return round(float(a["usd"]), 4), ACCRUED
    return round(float(rec.get("quote") or 0.0), 4), QUOTE


def how(rec: dict[str, Any], kind: str) -> str:
    """In words, how the booked figure was counted."""
    if kind == BILLED:
        return f"{rec[BILLED].get('source') or 'the provider'}'s bill"
    if kind == METERED:
        return rec[METERED].get("how") or "its Modal apps' containers at list price"
    said = (rec.get(ACCRUED) or {}).get("basis") if kind == ACCRUED else "its quote (no rate to measure it by)"
    m = rec.get(METERED) or {}
    return said + (f". What Modal reported: {m['how']}" if m.get("how") and not m.get("complete") else "")


def book(project: Any, job_id: str, **parts: Any) -> tuple[float, str, str]:
    """Add what is now known (``accrued``, ``metered``, ``billed``) to the job's cost record, book the job at
    ``booked`` and settle its spend entry at the same figure and kind. A meter after a restart sees only the
    containers still up, so a complete reading is never taken below a complete one before it. Returns ``(dollars,
    kind, how)``."""
    j = project.store.get("job", job_id) or {}
    rec = record(j)
    new_m, old_m = parts.get(METERED), rec.get(METERED) or {}
    if new_m and new_m.get("complete") and old_m.get("complete") and old_m.get("usd", 0) > new_m.get("usd", 0):
        parts[METERED] = {**new_m, "usd": old_m["usd"]}
    rec.update({k: v for k, v in parts.items() if v is not None})
    usd, kind = booked(rec)
    project.store.update("job", job_id, {"cost": rec, "cost_usd": usd,
                                         "cost_source": (rec[BILLED].get("source") or BILLED) if kind == BILLED
                                         else kind})
    if rid := j.get("reservation"):
        Ledger(project.state).settle(rid, usd, kind)
    return usd, kind, how(rec, kind)


def metered(reading: Any) -> dict[str, Any] | None:
    """A ``metering.Reading`` as the record's ``metered`` part; None with no reading."""
    if reading is None:
        return None
    return {"usd": reading.usd, "complete": reading.complete, "how": reading.how()}
