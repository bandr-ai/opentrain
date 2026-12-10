"""Costs as the provider bills them: an estimate while running, then Modal's own figure."""

from __future__ import annotations

import datetime as dt
from types import SimpleNamespace

from opentrain.kernel import billing
from opentrain.kernel.store import Store

H13 = dt.datetime(2026, 12, 1, 13, tzinfo=dt.UTC).timestamp()


def _report(rows):
    return lambda **kw: rows


def test_a_job_alone_on_the_server_pays_each_hour_it_used_and_shares_hours_with_others():
    rows = [{"object_id": "ap-1", "description": "opentrain-serve-x", "interval_start": "2026-12-01T13:00:00",
             "cost": "4.00"},
            {"object_id": "ap-1", "description": "opentrain-serve-x", "interval_start": "2026-12-01T14:00:00",
             "cost": "2.00"},
            {"object_id": "ap-9", "description": "someone-else", "interval_start": "2026-12-01T13:00:00", "cost": "9"}]
    # 13:30 to 14:15, alone on the server: all of hour 13 and all of hour 14 (its start and idle included)
    usd = billing.modal_cost(start=H13 + 1800, end=H13 + 3600 + 900, app_name="opentrain-serve-x",
                             report=_report(rows))
    assert usd == 6.0
    # another job used the server 14:00-14:45: hour 14 is split 15 min to 45 min
    usd = billing.modal_cost(start=H13 + 1800, end=H13 + 3600 + 900, app_name="opentrain-serve-x",
                             others=[(H13 + 3600, H13 + 3600 + 2700)], report=_report(rows))
    assert usd == 4.5


def test_reconcile_replaces_the_estimate_once_the_hours_are_billed(tmp_path):
    store = Store(tmp_path / ".opentrain")
    project = SimpleNamespace(store=store, state=tmp_path / ".opentrain", directory=tmp_path)
    j = store.create("job", {"kind": "eval", "state": "succeeded", "cost_usd": 3.1, "cost_source": "estimate",
                             "serving_app": "opentrain-serve-x", "time": {"started": H13, "ended": H13 + 3600}})
    rows = [{"object_id": "ap-1", "description": "opentrain-serve-x", "interval_start": "2026-12-01T13:00:00",
             "cost": "2.51"}]
    assert billing.reconcile(project, now=H13 + 3600 + 60, report=_report(rows)) == 0  # too soon: hour not settled
    assert billing.reconcile(project, now=H13 + 3600 + 3600, report=_report(rows)) == 1
    got = store.get("job", j["id"])
    assert got["cost_usd"] == 2.51 and got["cost_source"] == "modal" and got["estimate_usd_was"] == 3.1
    assert billing.reconcile(project, now=H13 + 7200 + 60, report=_report(rows)) == 0  # done once


def test_an_unreadable_report_keeps_the_estimate():
    def broken(**kw):
        raise RuntimeError("billing reports need the Team plan")

    assert billing.modal_cost(start=H13, end=H13 + 60, app_name="x", report=broken) is None


def test_runpod_cost_from_its_hourly_pod_billing():
    body = {"records": [{"podId": "p1", "startTime": "2026-12-01T13:00:00Z", "endTime": "2026-12-01T14:00:00Z",
                         "totalAmount": 1.6}]}
    assert billing.runpod_cost(pod_id="p1", start=H13 + 600, end=H13 + 1800, fetch=lambda pid: body) == 1.6
