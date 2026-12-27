"""One approval is enough, nobody-there chats never freeze, approvals survive a restart, and every Modal app a
job starts is seen, billed and stoppable, with shared servers stopped only on purpose.

Modal is never called: its app listing and billing report are faked."""

from __future__ import annotations

import ast
import asyncio
import json
import subprocess
import sys
import types
from pathlib import Path

import pytest
from harness import NO_GRAPH
from test_autonomous import STEP, _session, _tools
from test_engine_loop import _run

from opentrain.kernel import plan
from opentrain.kernel.jobs import Jobs
from opentrain.kernel.project import Project
from opentrain.kernel.tool import ToolError
from opentrain.recipes.backends import modal_backend as mb
from opentrain.serve import gpus

YES = {"unattended": True, "auto_approve": ["*"]}
STEPS = [{"kind": "eval", "label": "Score the base", "estimate_usd": 2.0},
         {"kind": "command", "label": "Train on Modal", "estimate_usd": 5.0}]


@pytest.fixture(autouse=True)
def isolated(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "xdg"))


def _project(tmp_path, **meta):
    project = Project(tmp_path, state=tmp_path / "state")
    return project, project.create_session(metadata=meta)["id"]


# ---------------------------------------------------------------- `opentrain run --yes` approves the plan


def test_run_yes_approves_the_plan_at_the_first_paid_step(tmp_path):
    project, sid = _project(tmp_path, **YES)
    plan.set_plan(project, sid, "sft", STEPS)
    assert plan.require(project, sid, "eval") == "s1"  # before: "the plan is waiting for the person's approval"
    shown = plan.show(project, sid)
    assert shown["approved"] and shown["approved_by"] == "opentrain run --yes"


def test_run_yes_plan_set_is_approved_at_once(live):
    c, s = _session(live, "yes1", [[{"tool": "plan_set", "input": {"recipe": "sft", "steps": [STEP]}}], ["done"]],
                    metadata=YES)
    _run(c, s["id"], "go")
    t = _tools(c, s["id"])[0]
    assert t["state"] == "completed" and "approved automatically (opentrain run --yes)" in t["output"]
    assert c.get(f"/api/session/{s['id']}/plan")["approved"]


def test_every_plan_refusal_names_its_gate_and_what_clears_it(tmp_path):
    project, sid = _project(tmp_path, unattended=True)  # `opentrain run` without --yes: nobody can approve
    with pytest.raises(plan.PlanError, match=r"\(plan gate\).*set the plan \(plan_set\)"):
        plan.require(project, sid, "eval")
    plan.set_plan(project, sid, "sft", STEPS)
    with pytest.raises(plan.PlanError, match=r"\(plan gate\).*nobody can approve it.*rerun with --yes"):
        plan.require(project, sid, "eval")
    plan.approve(project, sid)
    with pytest.raises(plan.PlanError, match=r"\(plan scope\).*To clear it: revise the plan"):
        plan.require(project, sid, "train")
    job = project.store.create("job", {"session_id": sid, "kind": "eval", "state": "succeeded", "cost_usd": 20.0})
    plan.link(project, sid, "s1", job["id"])
    assert plan.require(project, sid, "eval")  # spend past the estimate is never a gate


def test_an_attended_chat_is_told_to_wait_for_the_plan(tmp_path):
    project, sid = _project(tmp_path)
    plan.set_plan(project, sid, "sft", STEPS)
    with pytest.raises(plan.PlanError, match=r"\(plan gate\).*end your turn and wait"):
        plan.require(project, sid, "eval")


def test_an_ask_nobody_can_answer_says_so(tmp_path, monkeypatch):
    from opentrain.kernel.permission import PermissionRejected, Permissions

    monkeypatch.setenv("OPENTRAIN_CONFIG_CONTENT", json.dumps({"permissions": {"spend": "ask"}}))
    project, sid = _project(tmp_path, unattended=True)
    project.services = {}
    perms = Permissions(project)
    ctx = types.SimpleNamespace(session_id=sid, agent=types.SimpleNamespace(name="train", permissions=[]),
                                message_id=None, call_id=None)
    with pytest.raises(PermissionRejected, match=r"\(permission gate\).*nobody can give it.*rerun with --yes"):
        asyncio.run(perms.assert_allowed(ctx, "spend", ["modal"], metadata={}))


# ---------------------------------------------------------------- a chat nobody answers never freezes


def _failed(project, sid, created, fp=None):
    return project.store.create("job", {"session_id": sid, "kind": "command", "title": "train.py", "state": "failed",
                                        "error": "RuntimeError: exit code 1", "time": {"created": created},
                                        **({"fingerprint": fp} if fp else {})})


def test_an_autonomous_chat_retries_a_changed_input_and_stops_after_unchanged_repeats(tmp_path):
    project, sid = _project(tmp_path, autonomous=True)
    jobs = Jobs(project, loop=None)
    _failed(project, sid, 1.0, "aaa")
    _failed(project, sid, 2.0, "aaa")
    jobs._refuse_repeat(sid, "command", "train.py", "bbb")  # the script was edited: a real retry
    for _ in range(Jobs.REFUSALS_TO_STOP - 1):
        with pytest.raises(ToolError, match="input has not changed"):
            jobs._refuse_repeat(sid, "command", "train.py", "aaa")
    with pytest.raises(ToolError, match="autonomous mode is now off.*summary"):
        jobs._refuse_repeat(sid, "command", "train.py", "aaa")
    assert not (project.session(sid)["metadata"]).get("autonomous")  # nothing pushes it on to spin again


def test_a_run_with_a_time_limit_is_refused_the_job_and_goes_on(tmp_path):
    project, sid = _project(tmp_path, autonomous=True, auto_minutes=60, auto_until=4e9)
    jobs = Jobs(project, loop=None)
    _failed(project, sid, 1.0, "aaa")
    _failed(project, sid, 2.0, "aaa")
    for _ in range(Jobs.REFUSALS_TO_STOP + 1):
        with pytest.raises(ToolError, match="input has not changed"):
            jobs._refuse_repeat(sid, "command", "train.py", "aaa")
    assert project.session(sid)["metadata"]["autonomous"]


def test_an_attended_chat_retries_a_changed_input_and_refuses_only_the_unchanged_one(tmp_path):
    project, sid = _project(tmp_path)
    _failed(project, sid, 1.0, "aaa")
    _failed(project, sid, 2.0, "aaa")
    Jobs(project, loop=None)._refuse_repeat(sid, "command", "train.py", "bbb")  # the script was edited: it runs
    with pytest.raises(ToolError, match="input has not changed") as e:
        Jobs(project, loop=None)._refuse_repeat(sid, "command", "train.py", "aaa")
    assert "work around" not in str(e.value)


def test_a_commands_fingerprint_changes_with_the_script_it_runs(tmp_path):
    from opentrain.kernel.jobs import fingerprint

    (tmp_path / "train.py").write_text("print(1)\n")
    a = fingerprint("python train.py --lr 1e-4", tmp_path)
    assert fingerprint("python train.py --lr 1e-4", tmp_path) == a
    assert fingerprint("python train.py --lr 2e-4", tmp_path) != a
    (tmp_path / "train.py").write_text("print(2)\n")
    assert fingerprint("python train.py --lr 1e-4", tmp_path) != a


# ---------------------------------------------------------------- a proposal's approval survives a restart


def test_a_proposal_grant_is_kept_across_a_restart(tmp_path):
    from opentrain.kernel.proposals import Proposals

    project, sid = _project(tmp_path)
    Proposals(project).grant(sid, ["spend", "job.start"], 2.0, source="prp_abcdef", kinds=["eval"])
    again = Proposals(project)  # the server restarted
    assert again.granted(sid, "spend", {"usd": 1.0})
    assert not Proposals(project).granted(sid, "spend", {"usd": 2.5})  # one approval, one job: a relaunch asks
    assert Proposals(project).grants[sid][0]["spent_usd"] == 1.0  # what it spent is kept across a restart


# ---------------------------------------------------------------- Modal apps an agent's command starts


AGENT_APP = {"app_id": "ap-agent", "description": "my-sft-run", "state": "ephemeral", "tasks": "1"}
USERS_APP = {"app_id": "ap-user", "description": "persons-own-app", "state": "deployed", "tasks": "1"}


def test_a_command_jobs_modal_app_is_attributed_listed_flagged_and_stoppable(monkeypatch, tmp_path):
    project, sid = _project(tmp_path)
    job = project.store.create("job", {"session_id": sid, "kind": "command", "title": "launch", "state": "running"})
    listing = [[USERS_APP]]
    monkeypatch.setattr(gpus, "_modal_apps", lambda: listing[-1])
    lines: list[str] = []
    watch = gpus.ModalWatch(job["id"], str(project.state), 3.95, lines.append).start()
    listing.append([USERS_APP, AGENT_APP, {"app_id": "ap-t", "description": "opentrain-train", "tasks": "1"}])
    gpus.remember("modal", "eval", "ap-t", name="opentrain-eval")  # OpenTrain's own eval app, recorded at its start
    assert watch.check(force=True) == ["ap-agent"]  # not the person's app from before, nor OpenTrain's own
    assert gpus.registry()["ap-agent"]["job_id"] == job["id"]
    monkeypatch.setattr(gpus, "_runpod_pods", lambda: None)
    monkeypatch.setattr(gpus, "_processes", lambda: [])
    items = {i.id: i for i in gpus.inventory()[0]}
    assert "ap-user" not in items  # untracked and not OpenTrain's
    it = items["ap-agent"]
    assert it.kind == "command" and it.billing and it.usd_per_hour == 3.95 and not it.orphan

    assert watch.finish() == ["ap-agent"] and any("still up" in ln for ln in lines)
    it = {i.id: i for i in gpus.inventory()[0]}["ap-agent"]
    assert it.orphan  # its job is over and it still runs
    stopped: list[str] = []
    monkeypatch.setattr(gpus, "modal_stop", lambda a, **k: (stopped.append(a), (True, f"Modal app {a} stopped"))[1])
    out = gpus.reconcile()
    assert stopped == [] and any("LEFTOVER" in ln and "ap-agent" in ln for ln in out)  # flagged, not stopped unasked
    monkeypatch.setattr(gpus, "modal_gone", lambda app_id, timeout=30.0: True)
    assert gpus.stop(it)[0] and stopped == ["ap-agent"] and "ap-agent" not in gpus.registry()


def test_two_jobs_running_at_once_each_claim_only_the_apps_their_own_output_names(monkeypatch, tmp_path):
    project, sid = _project(tmp_path)
    a, b = (project.store.create("job", {"session_id": sid, "kind": "command", "title": t, "state": "running"})
            for t in ("a", "b"))
    listing = [[USERS_APP]]
    monkeypatch.setattr(gpus, "_modal_apps", lambda *x: listing[-1])
    told: dict[str, list[str]] = {"a": [], "b": []}
    wa = gpus.ModalWatch(a["id"], str(project.state), 3.95, told["a"].append).start()
    wb = gpus.ModalWatch(b["id"], str(project.state), 3.95, told["b"].append).start()
    stray = {"app_id": "ap-stray1", "description": "a-teammates-app", "state": "ephemeral", "tasks": "1"}
    deployed = {"app_id": "ap-dep001", "description": "b-server", "state": "deployed", "tasks": "1"}
    mine = {**AGENT_APP, "app_id": "ap-agent1"}
    listing.append([USERS_APP, mine, stray, deployed])
    wb.line("✓ App deployed! View Deployment: https://modal.com/apps/me/main/deployed/b-server")
    assert wa.check(force=True) == []  # b's app is not a's, and nobody's output names the stray one
    wa.line("View run at https://modal.com/apps/me/main/ap-agent1")
    assert wa.check(force=True) == ["ap-agent1"]
    assert wb.check(force=True) == ["ap-dep001"]
    assert gpus.registry()["ap-agent1"]["job_id"] == a["id"] and gpus.registry()["ap-dep001"]["job_id"] == b["id"]
    assert "ap-stray1" not in gpus.registry()
    assert sum("a-teammates-app" in ln and "not billed to this job" in ln for ln in told["a"]) == 1  # said once
    wb.finish()
    assert wa.check(force=True) == []  # it could have been b's: still not put down to a once b has ended
    alone = {"app_id": "ap-alone1", "description": "later", "state": "ephemeral", "tasks": "1"}
    listing.append([*listing[-1], alone])
    assert wa.check(force=True) == ["ap-alone1"]  # started while a ran alone: a's, as before
    wa.finish()


def test_an_app_modal_lists_as_stopping_counts_as_stopped(monkeypatch, tmp_path):
    """`modal app list` says "stopping..." (with the dots) while an app winds down."""
    assert gpus.modal_stopped("stopping...") and gpus.modal_stopped("stopped") and gpus.modal_stopped("Stopped")
    assert not gpus.modal_stopped("ephemeral (detached)") and not gpus.modal_stopped(None)
    project, sid = _project(tmp_path)
    job = project.store.create("job", {"session_id": sid, "kind": "command", "title": "launch", "state": "running"})
    listing = [[]]
    monkeypatch.setattr(gpus, "_modal_apps", lambda *a: listing[-1])
    lines: list[str] = []
    watch = gpus.ModalWatch(job["id"], str(project.state), 3.95, lines.append).start()
    listing.append([{**AGENT_APP, "state": "stopping..."}])
    assert watch.finish() == [] and not any("still up" in ln for ln in lines)
    assert "ap-agent" not in gpus.registry()  # already on its way down: nothing to track
    assert gpus.modal_gone("ap-agent", timeout=0, environment="") is True


def test_a_command_job_records_the_apps_it_started(live, monkeypatch):
    """job_command lists the Modal apps before the command and after it, and notes on the job what appeared."""
    from test_job_command import _call, _job_id, _wait

    calls: list[int] = []
    monkeypatch.setattr(gpus, "_modal_apps", lambda: [] if not calls.append(1) and len(calls) == 1 else [AGENT_APP])
    c = live.client(live.proj)
    jid = _job_id(_call(c, "job_command", view=NO_GRAPH, title="launch", command="echo launched"))
    assert _wait(c, jid)["state"] == "succeeded"
    job = live.hub.project(live.proj).store.get("job", jid)  # job_wait shows only some of the record
    assert job["modal_apps"] == ["ap-agent"] and job["fingerprint"]
    assert gpus.registry()["ap-agent"]["job_id"] == jid


def test_the_bill_of_a_command_jobs_modal_app_replaces_the_estimate(tmp_path):
    from test_billing import H13 as h13

    from opentrain.kernel import billing

    project, sid = _project(tmp_path)
    j = project.store.create("job", {"session_id": sid, "kind": "command", "title": "train.py", "state": "succeeded",
                                     "cost_usd": 1.0, "cost_source": "estimate", "modal_apps": ["ap-agent"],
                                     "time": {"started": h13, "ended": h13 + 3600}})
    rows = [{"object_id": "ap-agent", "description": "my-sft-run", "interval_start": "2026-12-01T13:00:00",
             "cost": "4.20"},
            {"object_id": "ap-other", "description": "x", "interval_start": "2026-12-01T13:00:00", "cost": "9"}]
    stopped = [{"app_id": "ap-agent", "state": "stopped", "stopped_at": "2026-12-01 14:00:00+00:00"}]
    assert billing.reconcile(project, now=h13 + 3600 + 3600, report=lambda **k: rows, apps=stopped) == 1
    got = project.store.get("job", j["id"])
    assert got["cost_usd"] == 4.2 and got["cost_source"] == "modal"


def test_an_app_that_outlives_its_command_job_is_billed_to_the_job_until_it_stops(tmp_path):
    """The job runs 12:15-12:45 and leaves its app up until 14:00; Modal bills $1 in each hour. The job stays
    open while the app is up, the spend gets each hour as it is billed, and the job is final at $2."""
    from test_billing import H13 as h13

    from opentrain.kernel import billing
    from opentrain.kernel.spend import Ledger

    project, sid = _project(tmp_path)
    j = project.store.create("job", {"session_id": sid, "kind": "command", "title": "launch", "state": "succeeded",
                                     "cost_usd": 0.5, "cost_source": "estimate", "modal_apps": ["ap-agent"],
                                     "time": {"started": h13 - 2700, "ended": h13 - 900}})
    rows = [{"object_id": "ap-agent", "description": "my-app", "interval_start": "2026-12-01T12:00:00", "cost": "1"}]
    report = lambda **k: rows  # noqa: E731
    up = [{"app_id": "ap-agent", "state": "deployed", "stopped_at": None}]
    spent = lambda: Ledger(project.state).committed()  # noqa: E731

    assert billing.reconcile(project, now=h13 + 600, report=report, apps=up) == 1  # hour 12 is billed
    got = project.store.get("job", j["id"])
    assert got["cost_usd"] == 1.0 and got["cost_source"] == "estimate" and spent() == 0.5  # still open
    rows.append({**rows[0], "interval_start": "2026-12-01T13:00:00"})  # the app is still up: hour 13 bills too
    assert billing.reconcile(project, now=h13 + 3000, report=report, apps=up) == 1
    got = project.store.get("job", j["id"])
    assert got["cost_usd"] == 2.0 and got["cost_source"] == "estimate" and spent() == 1.5  # the spend sees it

    stopped = [{"app_id": "ap-agent", "state": "stopped", "stopped_at": "2026-12-01 14:00:00+00:00"}]
    assert billing.reconcile(project, now=h13 + 3600 + 600, report=report, apps=stopped) == 0  # not settled yet
    assert project.store.get("job", j["id"])["modal_apps_stopped"] == {"ap-agent": h13 + 3600}
    assert billing.reconcile(project, now=h13 + 3600 + 1800, report=report, apps=[]) == 1  # no longer listed
    got = project.store.get("job", j["id"])
    assert got["cost_usd"] == 2.0 and got["cost_source"] == "modal" and got["estimate_usd_was"] == 0.5
    assert spent() == 1.5  # the estimate's 0.5 was never in this ledger: the corrections add the other 1.5
    assert billing.reconcile(project, now=h13 + 7200, report=report, apps=[]) == 0  # final: never again


def _open_app_job(tmp_path):
    """A command job whose Modal app is still up, its $0.25 estimate already in the spend."""
    from test_billing import H13 as h13

    from opentrain.kernel.spend import Ledger

    project, sid = _project(tmp_path)
    led = Ledger(project.state)
    led.charge(0.25, "launch (estimate)")
    j = project.store.create("job", {"session_id": sid, "kind": "command", "title": "launch", "state": "succeeded",
                                     "cost_usd": 0.25, "cost_source": "estimate", "modal_apps": ["ap-agent"],
                                     "time": {"started": h13 - 2700, "ended": h13 - 900}})
    return project, j, led, h13


def test_a_bill_whose_job_write_failed_is_not_charged_again_when_the_bill_grows(tmp_path, monkeypatch):
    """The ledger took the $1 bill, then marking the job failed: the $2 bill next time charged the first
    correction again (the spend saw $2.75)."""
    from opentrain.kernel import billing

    project, j, led, h13 = _open_app_job(tmp_path)
    rows = [{"object_id": "ap-agent", "description": "my-app", "interval_start": "2026-12-01T12:00:00", "cost": "1"}]
    up = [{"app_id": "ap-agent", "state": "deployed", "stopped_at": None}]
    real, failed = project.store.update, []

    def once_broken(kind, jid, patch):
        if "cost_usd" in patch and not failed:
            failed.append(1)
            raise OSError("disk full")
        return real(kind, jid, patch)

    monkeypatch.setattr(project.store, "update", once_broken)
    assert billing.reconcile(project, now=h13 + 600, report=lambda **k: rows, apps=up) == 0
    assert project.store.get("job", j["id"])["cost_usd"] == 0.25 and led.committed() == 1.0
    rows.append({**rows[0], "interval_start": "2026-12-01T13:00:00"})  # the next report is larger
    assert billing.reconcile(project, now=h13 + 3000, report=lambda **k: rows, apps=up) == 1
    got = project.store.get("job", j["id"])
    assert got["cost_usd"] == 2.0 and got["estimate_usd_was"] == 0.25 and led.committed() == 2.0


def test_reconciling_the_same_bill_again_charges_nothing_more(tmp_path):
    from opentrain.kernel import billing

    project, j, led, h13 = _open_app_job(tmp_path)
    rows = [{"object_id": "ap-agent", "description": "my-app", "interval_start": "2026-12-01T12:00:00", "cost": "1"}]
    stopped = [{"app_id": "ap-agent", "state": "stopped", "stopped_at": "2026-12-01 13:00:00+00:00"}]
    assert billing.reconcile(project, now=h13 + 1800, report=lambda **k: rows, apps=stopped) == 1
    assert led.committed() == 1.0
    project.store.update("job", j["id"], {"cost_source": "estimate"})  # as if marking it billed had failed
    assert billing.reconcile(project, now=h13 + 1800, report=lambda **k: rows, apps=stopped) == 1
    assert led.committed() == 1.0 and project.store.get("job", j["id"])["cost_source"] == "modal"


# ---------------------------------------------------------------- one serving app, several projects


def test_serving_state_is_locked_across_processes(tmp_path):
    """Two servers adding adapters to one base each read the other's first: the file lock is held across
    processes (flock), not only threads."""
    script = ("import fcntl, sys\nfh = open(sys.argv[1], 'w')\n"
              "try:\n    fcntl.flock(fh, fcntl.LOCK_EX | fcntl.LOCK_NB)\n    print('free')\n"
              "except OSError:\n    print('held')\n")
    lock = Path(str(mb._deployments_path()) + ".lock")
    with mb._state():
        held = subprocess.run([sys.executable, "-c", script, str(lock)], capture_output=True, text=True).stdout
    free = subprocess.run([sys.executable, "-c", script, str(lock)], capture_output=True, text=True).stdout
    assert held.strip() == "held" and free.strip() == "free"


def test_adapters_from_two_writers_are_both_kept(monkeypatch):
    monkeypatch.setattr(mb, "serving_key", lambda: "k")
    monkeypatch.setattr(mb, "_live_url", lambda base: "unknown")
    monkeypatch.setattr("opentrain.kernel.progress.note_server", lambda line: None)
    deployed: list[dict] = []
    monkeypatch.setattr(mb, "deploy", lambda base, adapters=None, gpu=None: deployed.append(dict(adapters)) or "https://u")
    mb.endpoint("Qwen/Q", "a1")
    mb.used_by("Qwen/Q", "/p/one")
    mb.endpoint("Qwen/Q", "a2")  # reads what the other wrote, under the lock (the server loads both by name)
    rec = json.loads(mb._deployments_path().read_text())["Qwen/Q"]
    assert rec["adapters"] == {"a1": 32, "a2": 32} and rec["users"].keys() == {"/p/one"}


def test_long_model_names_get_distinct_servers():
    a = "organization-with-a-long-name/model-family-variant-instruct-7b"
    b = "organization-with-a-long-name/model-family-variant-instruct-14b"
    assert mb.app_name(a) != mb.app_name(b) and len(mb.app_name(a)) <= 56
    assert mb._slug("Qwen/Qwen3.5-4B") == "qwen-qwen3-5-4b"  # a short name keeps its server
    src = (Path(mb.__file__).with_name("opentrain_modal.py")).read_text()  # the app file computes the same name
    fn = next(n for n in ast.parse(src).body if isinstance(n, ast.FunctionDef) and n.name == "slug")
    ns: dict = {"re": __import__("re")}
    exec(compile(ast.Module([fn], []), "slug", "exec"), ns)  # noqa: S102 - our own function, read from our file
    assert all(ns["slug"](m) == mb._slug(m) for m in (a, b, "Qwen/Qwen3.5-4B"))


def test_the_agents_stop_all_leaves_a_server_another_project_uses(monkeypatch, tmp_path):
    from opentrain.kernel.tools.ops import _gpu_stop

    serve = {"app_id": "ap-serve", "description": mb.app_name("Qwen/Q"), "state": "deployed", "tasks": "1"}
    mb.used_by("Qwen/Q", "/projects/other/.opentrain")
    monkeypatch.setattr(gpus, "_modal_apps", lambda: [serve])
    monkeypatch.setattr(gpus, "_runpod_pods", lambda: None)
    monkeypatch.setattr(gpus, "_processes", lambda: [])
    stopped: list[str] = []
    monkeypatch.setattr(gpus, "modal_stop", lambda a, **k: (stopped.append(a), (True, "stopped"))[1])
    monkeypatch.setattr(gpus, "modal_gone", lambda app_id, timeout=30.0: True)
    ctx = types.SimpleNamespace(project=types.SimpleNamespace(state=tmp_path / ".opentrain"))
    with pytest.raises(ToolError, match="other projects use them"):
        _gpu_stop(ctx, all=True)
    assert stopped == []
    out = _gpu_stop(ctx, id="ap-serve")  # named on purpose: stopped
    assert stopped == ["ap-serve"] and out["stopped"][0]["stopped"]


def test_a_server_another_chats_eval_is_using_is_not_stopped_even_by_name(monkeypatch, tmp_path):
    """One chat asking to stop the shared server must not cut another chat's eval off mid-run: while that eval
    holds its lease the agent's stop refuses, by name too; once the eval ends the same stop goes through."""
    from opentrain.kernel.tools.ops import _gpu_stop

    serve = {"app_id": "ap-serve", "description": mb.app_name("Qwen/Q"), "state": "deployed", "tasks": "1"}
    monkeypatch.setattr(gpus, "_modal_apps", lambda: [serve])
    monkeypatch.setattr(gpus, "_runpod_pods", lambda: None)
    monkeypatch.setattr(gpus, "_processes", lambda: [])
    stopped: list[str] = []
    monkeypatch.setattr(gpus, "modal_stop", lambda a, **k: (stopped.append(a), (True, "stopped"))[1])
    monkeypatch.setattr(gpus, "modal_gone", lambda app_id, timeout=30.0: True)
    ctx = types.SimpleNamespace(project=types.SimpleNamespace(state=tmp_path / ".opentrain"))
    with mb.lease("Qwen/Q", "/projects/other/.opentrain", "job_eval"):
        assert mb.leases(mb.app_name("Qwen/Q")) == {"job_eval": "/projects/other/.opentrain"}
        with pytest.raises(ToolError, match="in_use_by_evals"):
            _gpu_stop(ctx, id="ap-serve")
        assert stopped == []
    assert mb.leases(mb.app_name("Qwen/Q")) == {}
    out = _gpu_stop(ctx, id="ap-serve")
    assert stopped == ["ap-serve"] and out["stopped"][0]["stopped"]


def test_a_chats_own_eval_does_not_block_its_own_stop(monkeypatch, tmp_path):
    from opentrain.kernel.tools.ops import _gpu_stop

    serve = {"app_id": "ap-serve", "description": mb.app_name("Qwen/Q"), "state": "deployed", "tasks": "1"}
    monkeypatch.setattr(gpus, "_modal_apps", lambda: [serve])
    monkeypatch.setattr(gpus, "_runpod_pods", lambda: None)
    monkeypatch.setattr(gpus, "_processes", lambda: [])
    stopped: list[str] = []
    monkeypatch.setattr(gpus, "modal_stop", lambda a, **k: (stopped.append(a), (True, "stopped"))[1])
    monkeypatch.setattr(gpus, "modal_gone", lambda app_id, timeout=30.0: True)
    mine = tmp_path / ".opentrain"
    ctx = types.SimpleNamespace(project=types.SimpleNamespace(state=mine))
    with mb.lease("Qwen/Q", str(mine), "job_eval"):
        _gpu_stop(ctx, id="ap-serve")
    assert stopped == ["ap-serve"]
