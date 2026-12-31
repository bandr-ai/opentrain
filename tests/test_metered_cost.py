"""Spend comes from what the provider measured, not from guesses: a job's Modal work is metered from the containers
Modal reports (each one, from its own start, at its GPUs' list price), work nothing measured waits for its bill
instead of being booked as spent, a job a restart cut is booked at what it used, a job that used a model server is
billed its share of that server's hours with its idle tail, and quotes are kept per method, model and GPU."""

from __future__ import annotations

import os
import time
from types import SimpleNamespace

import pytest
from test_job_truth import _run, _wait, env  # noqa: F401 - the fixture

from opentrain.kernel import billing, cost, costs, failures
from opentrain.kernel.metering import Meter, hardware_of
from opentrain.kernel.spend import Ledger, spend_text, summary
from opentrain.kernel.tools import command
from opentrain.recipes.backends.modal_backend import CPU_RATE, RATES

H13 = 1764594000.0  # 2025-12-01 13:00 UTC


def _book(watch, quote, per_h, minutes, secs):
    """A finished job's booking as job_command makes it: what its watch metered, else its run time at its rate."""
    j = {"estimate_usd": quote, "usd_per_hour": per_h, "expected_minutes": minutes, "began": 1000.0}
    rec = {"quote": quote, cost.METERED: cost.metered(watch and command._reading(watch)),
           cost.ACCRUED: cost.accrued(j, 1000.0 + secs, "to its end")}
    usd, kind = cost.booked(rec)
    return usd, kind, cost.how(rec, kind)


def _info(*gpus):
    """``modal app info --json`` for an app with one function per entry (None: CPU only)."""
    return {"functions": {f"f{i}": {"id": f"fu-{i}", "summary": {"gpu_config": [g] if g else []}}
                          for i, g in enumerate(gpus)}}


# ------------------------------------------------------------------ the meter

def test_every_container_counts_from_the_start_modal_gives_it_at_its_gpus_list_price():
    """#219 booked a job as one container (it sampled the app's task count) and lost the time before the first
    look: a GRPO run on two containers of H100:2 was booked at half or less."""
    now = 10_000.0
    rows = [{"id": "ta-1", "app_id": "ap-1", "app": "grpo", "started": now - 600},  # up 10 min before the first look
            {"id": "ta-2", "app_id": "ap-1", "app": "grpo", "started": now - 300},  # Modal scaled out
            {"id": "ta-9", "app_id": "ap-other", "app": "theirs", "started": now - 900}]  # not this job's
    m = Meter(["ap-1"], rows=lambda: rows, info=lambda a: _info({"gpu_type": "H100", "count": 2}))
    m.sample(now=now)
    rows = [r for r in rows if r["id"] != "ta-2"]  # one scaled down
    m.sample(rows, now=now + 60)
    r = m.reading()
    assert r.complete and r.containers == 2 and r.gpu == "H100:2"
    assert r.usd == round((660 + 300) * 2 * RATES["H100"], 4)
    assert "2 containers" in r.how() and "H100:2" in r.how()


def test_an_app_whose_hardware_modal_has_not_said_is_unmetered_and_asked_again():
    """#219 cached the GPU as None at its first look, before the device line printed, and never asked again."""
    answers = [None, _info({"gpu_type": "A10G", "count": 1})]
    m = Meter(["ap-1"], rows=lambda: [{"id": "ta-1", "app_id": "ap-1", "app": "x", "started": 100.0}],
              info=lambda a: answers.pop(0))
    m.sample(now=160.0)
    first = m.reading()
    assert not first.complete and "ap-1" in first.unmetered and first.usd == 0
    m.sample(now=220.0)
    assert m.reading().complete and m.reading().usd == round(120 * RATES["A10"], 4)


def test_hardware_that_cannot_be_told_per_container_is_not_guessed():
    assert hardware_of(_info({"gpu_type": "L4", "count": 1}))[0].label == "L4"
    hw, why = hardware_of(_info({"gpu_type": "H100", "count": 1}, None))  # a CPU function beside a GPU one
    assert hw is None and "different hardware" in why
    hw, why = hardware_of({"functions": {"f": {"summary": {"gpu_config": [{"gpu_type": "H100"},
                                                                         {"gpu_type": "A100-80GB"}]}}}})
    assert hw is None and "any of" in why
    assert hardware_of(_info({"gpu_type": "MI300X", "count": 1}))[0] is None  # no list price here


def test_opentrain_apps_add_the_cpu_and_memory_their_functions_ask_for():
    m = Meter(["ap-1"], rows=lambda: [{"id": "t", "app_id": "ap-1", "app": "opentrain-serve-x", "started": 0.0}],
              info=lambda a: _info({"gpu_type": "L40S", "count": 1}))
    m.sample(now=100.0)
    assert m.reading().usd == round(100 * (RATES["L40S"] + CPU_RATE), 4)


class _Watch:
    def __init__(self, meter, claimed=("ap-1",)):
        self.meter, self.claimed = meter, list(claimed)


def test_container_rows_read_the_keys_modals_cli_writes(monkeypatch):
    import json

    from modal.cli.utils import _col_name_to_json_key

    from opentrain.kernel import metering
    from opentrain.recipes.backends import modal_backend
    from opentrain.serve import gpus

    # the columns ``modal container list`` shows, turned into JSON keys the way Modal's own CLI does it
    keys = [_col_name_to_json_key(c) for c in ("Container ID", "App ID", "App Name", "Start Time")]
    out = [dict(zip(keys, ["ta-1", "ap-1", "grpo", "2026-12-20T10:00:00+00:00"], strict=True))]
    monkeypatch.setattr(modal_backend, "configured", lambda: (True, "token"))
    monkeypatch.setattr(gpus, "_modal", lambda *a, **k: SimpleNamespace(returncode=0, stdout=json.dumps(out)))
    rows = metering.container_rows()
    assert rows == [{"id": "ta-1", "app_id": "ap-1", "app": "grpo", "started": 1797760800.0}]
    m = Meter(["ap-1"], rows=lambda: rows, info=lambda a: _info({"gpu_type": "H100"}))
    m.sample(now=1797760800.0 + 600)
    assert m.reading().complete and m.reading().usd == round(600 * RATES["H100"], 4)


def test_an_app_with_no_container_seen_is_not_metered_at_zero():
    # a short job whose container started and stopped between two looks: Modal said its hardware, no look saw it
    m = Meter(["ap-1"], rows=lambda: [], info=lambda a: _info({"gpu_type": "H100"}))
    m.sample(now=600.0)
    r = m.reading()
    assert not r.complete and r.usd == 0.0 and "no container of it was seen" in r.unmetered["ap-1"]
    usd, kind, how = _book(_Watch(m), 9.0, None, 60, 600)
    assert kind == "accrued" and usd == 1.5 and "no container of it was seen" in how  # its quote's rate holds it


def test_a_job_is_metered_only_when_every_app_it_started_was_metered():
    full = Meter(["ap-1"], rows=lambda: [{"id": "t", "app_id": "ap-1", "app": "x", "started": 0.0}],
                 info=lambda a: _info({"gpu_type": "H100", "count": 1}))
    full.sample(now=600.0)
    usd, kind, _ = _book(_Watch(full), 9.0, None, 60, 3600)
    assert kind == "metered" and usd == round(600 * RATES["H100"], 4)
    part = Meter(["ap-1", "ap-2"], rows=lambda: [], info=lambda a: _info({"gpu_type": "H100"}) if a == "ap-1" else None)
    part.sample(now=600.0)
    usd, kind, how = _book(_Watch(part, ["ap-1", "ap-2"]), 9.0, None, 60, 600)
    assert kind == "accrued" and usd == 1.5 and "ap-2 (Modal has not said" in how  # its quote's rate until the bill
    assert _book(None, 0.4, None, None, 60)[:2] == (0.4, "quote")  # no rate to measure it by: its quote, said as one


# ------------------------------------------------------------------ the ledger and the spend line

def test_work_nothing_measured_is_shown_apart_from_spend_measured_here(tmp_path):
    led = Ledger(tmp_path)
    a, b = led.reserve(2.0, "metered", "r"), led.reserve(5.0, "quoted", "r")
    led.settle(a, 1.25, cost.METERED)
    led.settle(b, 5.0, cost.ACCRUED)
    s = summary(tmp_path, "r")
    assert s["total_usd"] == 6.25 and s["measured_usd"] == 1.25 and s["accrued_usd"] == 5.0
    led.billed(b)  # its bill is in (as a correction)
    s = summary(tmp_path, "r")
    assert s["accrued_usd"] == 0 and s["billed_usd"] == 5.0


def test_ledger_entries_written_with_the_old_flags_read_as_measured_and_accrued(tmp_path):
    led = Ledger(tmp_path)
    a, b = led.reserve(2.0, "metered", "r"), led.reserve(5.0, "quoted", "r")
    led._append({"op": "settle", "id": a, "usd": 1.25, "estimate": True})
    led._append({"op": "settle", "id": b, "usd": 5.0, "pending": True})
    s = summary(tmp_path, "r")
    assert s["measured_usd"] == 1.25 and s["accrued_usd"] == 5.0


def test_the_spend_line_names_what_waits_for_its_bill(tmp_path):
    from opentrain.kernel.project import Project

    project = Project(tmp_path, state=tmp_path / "state")
    sid = project.create_session()["id"]
    project.store.update("session", sid, {"metadata": {"run_id": "r"}})
    led = Ledger(project.state)
    led.settle(led.reserve(3.0, "x", "r"), 3.0, cost.ACCRUED)
    led.settle(led.reserve(1.0, "y", "r"), 1.0, cost.BILLED)
    led.reserve(2.0, "z", "r")
    assert spend_text(project, sid) == ("this chat's spend $4.00 on finished work (GPU $4.00, API $0.00): billed $1.00, measured "
                                        "$0.00, accrued (not yet billed) $3.00; $2.00 more is work not settled yet, "
                                        "at its estimate or what it has cost so far")


# ------------------------------------------------------------------ the bill

def _project(tmp_path):
    from opentrain.kernel.store import Store

    store = Store(tmp_path / ".opentrain")
    return SimpleNamespace(store=store, state=tmp_path / ".opentrain", directory=tmp_path)


def _pending(project, start, end, **more):
    led = Ledger(project.state)
    rid = led.reserve(5.79, "grpo", "r")
    led.settle(rid, 2.0, cost.ACCRUED)
    return project.store.create("job", {"kind": "command", "state": "succeeded", "cost_usd": 2.0,
                                        "cost_source": "accrued", "reservation": rid,
                                        "time": {"started": start, "ended": end}, **more})


NEW = {"app_id": "ap-newXYZ1234", "description": "grpo", "state": "stopped", "created_at": "2025-12-01 13:02:00+00:00",
       "stopped_at": "2025-12-01 13:29:00+00:00"}
OLD = {**NEW, "app_id": "ap-oldXYZ1234", "description": "older", "created_at": "2025-12-01 11:00:00+00:00"}
NEW_ROWS = [{"object_id": "ap-newXYZ1234", "description": "grpo", "interval_start": "2025-12-01T13:00:00", "cost": "3.30"}]


@pytest.mark.parametrize("kept", [".log", ".out"])
def test_a_job_whose_app_no_watch_claimed_gets_its_bill_by_the_page_its_output_has(tmp_path, monkeypatch, kept):
    """The server was down while it ran: what its process printed is in its own file. The page of an app that was there
    before the job, and an id with no page, are apps it only looked at."""
    from opentrain.serve import gpus

    monkeypatch.setattr(gpus, "registry", lambda: {})
    project = _project(tmp_path)
    j = _pending(project, H13, H13 + 1800)
    (project.state / "jobs").mkdir()
    (project.state / "jobs" / (j["id"] + kept)).write_text(
        "View run at\nhttps://modal.com/apps/me/main/ap-newXYZ12\n34\nhttps://modal.com/apps/me/main/ap-oldXYZ1234\n"
        "ap-seenXYZ123 ephemeral\n")
    listing = [NEW, OLD, {**NEW, "app_id": "ap-seenXYZ123"}]
    assert billing.reconcile(project, now=H13 + 7200, report=lambda **k: NEW_ROWS, apps=listing) == 1
    got = project.store.get("job", j["id"])
    assert got["modal_apps"] == ["ap-newXYZ1234"] and got["cost_usd"] == 3.3 and got["cost_source"] == "modal"
    s = summary(project.state, "r")
    assert s["total_usd"] == 3.3 == s["billed_usd"] and s["accrued_usd"] == 0


def test_an_app_created_while_a_job_ran_alone_is_not_billed_to_it(tmp_path, monkeypatch):
    from opentrain.serve import gpus

    monkeypatch.setattr(gpus, "registry", lambda: {})
    project = _project(tmp_path)
    j = _pending(project, H13, H13 + 1800)
    for later in (7200, 3 * 86400):
        assert billing.reconcile(project, now=H13 + later, report=lambda **k: NEW_ROWS, apps=[NEW]) == 0
    got = project.store.get("job", j["id"])
    assert not got.get("modal_apps") and got["cost_source"] == "accrued"
    assert summary(project.state, "r")["accrued_usd"] == 2.0


def test_a_job_that_used_a_model_server_pays_its_idle_tail_too(tmp_path, monkeypatch):
    """A label job ended at 13:59; the server idled into 14:00 before scaling down. That hour was nobody's."""
    monkeypatch.setattr(billing, "_idle_after", lambda: 180.0)
    project = _project(tmp_path)
    j = project.store.create("job", {"kind": "label", "state": "succeeded", "cost_usd": 1.0, "cost_source": "measured",
                                     "serving_apps": ["opentrain-serve-x"],
                                     "time": {"started": H13 + 600, "ended": H13 + 3540}})
    rows = [{"object_id": "ap-s", "description": "opentrain-serve-x", "interval_start": "2025-12-01T13:00:00",
             "cost": "2.00"},
            {"object_id": "ap-s", "description": "opentrain-serve-x", "interval_start": "2025-12-01T14:00:00",
             "cost": "0.20"}]
    assert billing.reconcile(project, now=H13 + 7200, report=lambda **k: rows) == 1
    assert project.store.get("job", j["id"])["cost_usd"] == 2.2


def test_a_job_records_every_model_server_it_sends_requests_to(tmp_path):
    from opentrain.kernel import progress
    from opentrain.kernel.jobs import Jobs
    from opentrain.kernel.project import Project

    project = Project(tmp_path, state=tmp_path / "state")
    sid = project.create_session()["id"]
    project.services["runner"] = SimpleNamespace(prompt=lambda *a, **k: None)
    jobs = Jobs(project)
    try:
        def work(job):
            import threading

            t = threading.Thread(target=progress.carry(lambda: progress.note_app("opentrain-serve-teacher")))
            t.start()
            t.join()
            progress.note_app("opentrain-serve-teacher")
            return {}

        jid = jobs.start_local(sid, "label", "label", work)["id"]
        end = time.time() + 10
        while jobs.get(jid)["state"] not in ("succeeded", "failed") and time.time() < end:
            time.sleep(0.05)
        j = jobs.get(jid)
        assert j["serving_apps"] == ["opentrain-serve-teacher"] and j["serving_app"] == "opentrain-serve-teacher"
    finally:
        jobs.close()


# ------------------------------------------------------------------ a restart

def _cut(tmp_path, **more):
    from opentrain.kernel.project import Project

    project = Project(tmp_path, state=tmp_path / "state")
    sid = project.create_session()["id"]
    led = Ledger(project.state)
    rid = led.reserve(5.79, "train", "r")
    began = time.time() - 3600
    j = project.store.create("job", {"session_id": sid, "kind": "command", "title": "grpo", "state": "running",
                                     "command": "python train.py", "pid": 999_999_9, "reservation": rid,
                                     "estimate_usd": 5.79, "expected_minutes": 60, "began": began,
                                     "time": {"created": began, "started": began}, **more})
    log = project.state / "jobs" / f"{j['id']}.log"
    log.parent.mkdir(parents=True, exist_ok=True)
    log.write_text("step 10\n")
    os.utime(log, (began + 1200, began + 1200))  # its last line, 20 min in: then the restart killed it
    return project, j, rid


def test_a_job_a_restart_cut_is_booked_for_the_time_it_ran_not_its_whole_estimate(tmp_path):
    from opentrain.kernel.jobs import Jobs

    project, j, rid = _cut(tmp_path)
    Jobs(project).close()
    got = project.store.get("job", j["id"])
    assert got["state"] == "failed" and got["cost_source"] == "accrued"
    assert got["cost_usd"] == pytest.approx(5.79 / 3, abs=0.02)  # 20 of its 60 quoted minutes, not $5.79
    assert summary(project.state, "r")["accrued_usd"] == pytest.approx(5.79 / 3, abs=0.02)


def test_a_metered_job_a_restart_cut_keeps_what_its_containers_measured(tmp_path):
    from opentrain.kernel.jobs import Jobs

    project, j, rid = _cut(tmp_path, cost_usd=1.9, cost_source="metered", modal_apps=["ap-1"])
    Jobs(project).close()
    got = project.store.get("job", j["id"])
    assert got["cost_usd"] == 1.9 and got["cost_source"] == "metered"
    s = summary(project.state, "r")
    assert s["total_usd"] == 1.9 and s["measured_usd"] == 1.9 and s["accrued_usd"] == 0


# ------------------------------------------------------------------ quotes

def _cmd(project, sid, usd, minutes, **fields):
    t = time.time()
    return project.store.create("job", {"session_id": sid, "kind": "command", "title": fields.pop("title", "run"),
                                        "state": "succeeded", "cost_usd": usd, "cost_source": "metered",
                                        "time": {"created": t, "started": t, "ended": t + minutes * 60}, **fields})


def test_a_measured_rate_is_kept_per_method_model_and_gpu_never_a_median_of_unlike_jobs(tmp_path):
    """R6-5: the 'measured' $1.70 was the median of a $0.09 SFT job and a $3.30 GRPO job."""
    from opentrain.kernel.project import Project

    project = Project(tmp_path, state=tmp_path / "state")
    sid = project.create_session()["id"]
    base = "Qwen/Qwen3.5-4B"
    _cmd(project, sid, 0.09, 4, method="sft", design_base_model=base, metered_gpu="H100")
    _cmd(project, sid, 3.30, 50, method="rl", design_base_model=base, metered_gpu="H100")
    _cmd(project, sid, 9.0, 50, method="rl", design_base_model=base, metered_gpu="H100", cost_source="pending")
    _cmd(project, sid, 0.5, 5, fingerprint="abc", title="eval harness", metered_gpu="L4")  # states no method
    rates = costs.measured(project)
    assert rates[costs.command_unit("grpo", base, "H100")]["usd"] == 3.3  # grpo is rl; the pending quote is no rate
    assert rates[costs.command_unit("sft", base, "H100")]["usd"] == 0.09
    assert rates[costs.command_unit(None, None, "L4", "abc")]["usd"] == 0.5
    assert set(costs.measured_for(project, "grpo", base)) == {costs.command_unit("rl", base, "H100")}
    assert "eval harness" in costs.name(costs.command_unit(None, None, "L4", "abc"), "eval harness")


def test_research_price_takes_the_methods_other_names_and_says_what_a_quote_stands_on(tmp_path):
    from opentrain.kernel.project import Project
    from opentrain.kernel.tool import ToolError
    from opentrain.kernel.tools.research import research_price

    project = Project(tmp_path, state=tmp_path / "state")
    sid = project.create_session()["id"]
    ctx = SimpleNamespace(project=project, session_id=sid, agent=SimpleNamespace(name="lead"))
    r = research_price(ctx, base_model="Qwen/Qwen3-4B", rows=1000, tokens_per_row=500, epochs=1, method="grpo")
    assert "error" not in r["train"] and r["train"]["method"] == "rl"
    assert r["train"]["options"] and all(o["source"] == "formula, not measured" for o in r["train"]["options"])
    gpu = r["train"]["options"][0]["gpu"]
    _cmd(project, sid, 3.3, 50, method="rl", design_base_model="Qwen/Qwen3-4B", metered_gpu=gpu)
    r = research_price(ctx, base_model="Qwen/Qwen3-4B", rows=1000, tokens_per_row=500, epochs=1, method="GRPO")
    o = next(o for o in r["train"]["options"] if o["gpu"] == gpu)
    assert o["source"].startswith("formula; what runs of this method") and list(o["measured_here"].values())[0]["usd"] == 3.3
    with pytest.raises(ToolError, match="grpo for rl"):
        research_price(ctx, base_model="Qwen/Qwen3-4B", rows=1000, tokens_per_row=500, epochs=1, method="ppo-x")


def test_a_local_job_with_no_price_is_not_said_to_be_billing():
    said = failures.over_time(10, 1200, paid=False)[0]["text"]
    assert "billing" not in said and "keeps running" in said
    assert "(and billing)" in failures.over_time(10, 1200)[0]["text"]


def test_a_server_opentrain_deployed_is_listed_as_tracked(monkeypatch):
    from opentrain.recipes.backends import modal_backend as mb
    from opentrain.serve import gpus

    monkeypatch.setattr(mb, "_deployments", lambda: {"Qwen/Qwen3-4B": {"gpu": ["L40S"]}})
    monkeypatch.setattr(mb, "users", lambda *a, **k: [])
    apps = [{"app_id": "ap-s", "description": mb.app_name("Qwen/Qwen3-4B"), "state": "deployed", "tasks": "1"}]
    item = gpus._modal_items(apps, {})[0]
    assert item.kind == "serving" and item.tracked


def test_a_command_job_is_booked_at_its_apps_metered_containers_not_the_agents_rate(env, monkeypatch):  # noqa: F811
    from opentrain.kernel import metering
    from opentrain.serve import gpus

    calls: list[int] = []
    app = {"app_id": "ap-mine01", "description": "grpo", "state": "ephemeral", "tasks": "2"}
    monkeypatch.setattr(gpus, "_modal_apps", lambda *a: [] if not calls.append(1) and len(calls) <= 1 else [app])
    monkeypatch.setattr(gpus, "remember", lambda *a, **k: None)
    monkeypatch.setattr(gpus, "_mark", lambda *a, **k: None)
    monkeypatch.setattr(gpus.ModalWatch, "EVERY", 0.0)
    t0 = time.time()
    rows = [{"id": "ta-1", "app_id": "ap-mine01", "app": "grpo", "started": t0 - 30},
            {"id": "ta-2", "app_id": "ap-mine01", "app": "grpo", "started": t0 - 30}]
    monkeypatch.setattr(metering, "container_rows", lambda *a: rows)
    monkeypatch.setattr(metering, "app_info", lambda *a: _info({"gpu_type": "H100", "count": 1}))
    jid = _run(env, title="grpo", command="echo 'View run at https://modal.com/apps/me/main/ap-mine01'; sleep 2",
               cost_usd=20.0, usd_per_hour=40.0, expected_minutes=30, method="grpo")
    j = _wait(env, jid)
    assert j["state"] == "succeeded" and j["cost_source"] == "metered" and j["metered_gpu"] == "H100"
    assert j["modal_apps"] == ["ap-mine01"] and j["method"] == "rl"
    secs = 2 * (j["time"]["ended"] - t0 + 30)  # two containers, each from its own start
    assert j["cost_usd"] == pytest.approx(secs * RATES["H100"], rel=0.25)  # not $40/h of the agent's rate
    assert any("booked $" in ln and "2 containers" in ln for ln in env.jobs.logs(jid))
    run_id = Ledger(env.project.state).entry(j["reservation"])["run_id"]
    s = summary(env.project.state, run_id)
    assert s["measured_usd"] == pytest.approx(j["cost_usd"]) and s["accrued_usd"] == 0
