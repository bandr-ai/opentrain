"""Spend tells the truth: what was spent is always in the ledger, per chat, and money never stops the work.
Nothing stays held after a restart, nothing spends without an approval that covers it, and a step past its
estimate goes on with the real price recorded on the plan."""

from __future__ import annotations

import time
from types import SimpleNamespace

import pytest

from opentrain.kernel import plan
from opentrain.kernel.spend import Ledger, chat_run_id, chat_summary
from opentrain.kernel.tool import ToolError


def _project(tmp_path):
    from opentrain.kernel.project import Project

    project = Project(tmp_path, state=tmp_path / "state")
    return project, project.create_session()["id"]


def _ledger(project):
    return Ledger(project.state)


# ---------------------------------------------------------------------- spend is always recorded


def test_nothing_is_refused_for_money_and_everything_is_recorded(tmp_path):
    led = Ledger(tmp_path)
    led.charge(1.4, "an eval that ran over its estimate")
    rid = led.reserve(1000.0, "a long training run")  # no cap anywhere: the hold is a forecast
    assert led.committed() == pytest.approx(1001.4) and led.reserved() == 1000.0
    led.settle(rid, 12.0)
    assert led.committed() == pytest.approx(13.4) and led.reserved() == 0
    with pytest.raises(ValueError):
        led.reserve(-1.0, "a negative amount is a bug")


def test_releasing_a_settled_reservation_does_not_give_the_money_back(tmp_path):
    led = Ledger(tmp_path)
    rid = led.reserve(1.0, "attempt")
    led.settle(rid, 0.8)
    led.release(rid)
    assert led.committed() == 0.8


def test_an_eval_runs_every_row_and_charges_each(tmp_path, monkeypatch):
    from opentrain.data.datasets import Datasets
    from opentrain.evals import datasets as evals
    from opentrain.evals.graders import Grade
    from opentrain.kernel.complete import Completion
    from opentrain.kernel.spend import Meter

    state = tmp_path / "state"
    Datasets(state).add("d", [{"prompt": f"q{i}", "completion": "a"} for i in range(5)], heldout=1.0)
    monkeypatch.setenv("OPENTRAIN_EVAL_CONCURRENCY", "1")
    monkeypatch.setattr(evals, "complete", lambda *a, **k: Completion(text="a", seconds=0.1, cost=1.0))
    monkeypatch.setattr(evals, "grade", lambda *a, **k: Grade(score=1.0, passed=True))
    led = Ledger(state)
    rec = evals.run(state, tmp_path, "d", "some/model", meter=Meter(led, "eval"))
    assert rec["summary"]["rows"] == 5 and rec["summary"]["cost_usd"] == 5.0  # money never stops it part-way
    assert led.committed() == 5.0 and led.reserved() == 0


def test_a_teacher_labelling_rows_charges_what_it_cost(tmp_path, monkeypatch):
    from opentrain.data.datasets import Datasets
    from opentrain.kernel.complete import Completion
    from opentrain.kernel.jobs import Jobs
    from opentrain.kernel.tools import data

    project, sid = _project(tmp_path)
    project.services["jobs"] = Jobs(project, loop=None)
    Datasets(project.state).add("d", [{"prompt": f"q{i}"} for i in range(3)], heldout=0.0)
    monkeypatch.setattr("opentrain.kernel.complete.complete",
                        lambda *a, **k: Completion(text="answer", seconds=0.1, cost=0.25))
    ctx = SimpleNamespace(project=project, session_id=sid)
    with pytest.raises(ToolError, match="plan gate"):  # a paid teacher is a plan step, like any paid job
        data.dataset_label(ctx, "d", teacher="some/teacher")
    _approved(project, sid, [{"kind": "teach", "label": "Teacher writes answers", "estimate_usd": 1.0}])
    out = data.dataset_label(ctx, "d", teacher="some/teacher")
    assert plan.show(project, sid)["steps"][0]["job_id"] == out.metadata["job_id"]  # it completes with its job
    job = project.services["jobs"].get(out.metadata["job_id"])
    for _ in range(100):
        job = project.services["jobs"].get(out.metadata["job_id"])
        if job["state"] != "running":
            break
        time.sleep(0.05)
    assert job["state"] == "succeeded", job
    # API calls by a job: recorded and shown beside GPU time
    assert _ledger(project).committed(kind="api") == 0.75 and _ledger(project).committed(kind="gpu") == 0


# ---------------------------------------------------------------------- one figure per chat


def test_api_costs_are_recorded_on_the_chats_spend(tmp_path, monkeypatch):
    from opentrain.kernel.complete import Completion
    from opentrain.kernel.tools import data

    project, sid = _project(tmp_path)
    assert chat_summary(project, sid)["total_usd"] == 0.0  # no run yet: nothing spent
    monkeypatch.setattr("opentrain.kernel.complete.complete",
                        lambda *a, **k: Completion(text="hi", seconds=0.1, cost=1.5))
    data.model_try(SimpleNamespace(project=project, session_id=sid), "some/model", "hello")
    assert _ledger(project).committed(chat_run_id(project, sid), kind="api") == 1.5
    got = chat_summary(project, sid)
    assert got["api_usd"] == 1.5 and got["gpu_usd"] == 0.0 and got["total_usd"] == 1.5


def test_the_state_line_shows_only_this_chats_spend(tmp_path):
    from opentrain.kernel.turn_state import turn_state

    project, sid = _project(tmp_path)
    project.store.update("session", sid, {"metadata": {"run_id": "run_1"}})
    _ledger(project).charge(2.0, "this chat's eval", "run_1")
    _ledger(project).charge(3.0, "another chat's eval", "run_2")
    _ledger(project).reserve(1.0, "this chat's running run", "run_1")
    line = turn_state(project, sid)
    assert "this chat's spend $2.00 on finished work (GPU $2.00, API $0.00)" in line
    assert "$1.00 reserved for work without a live cost reading" in line
    assert "left" not in line and "cap" not in line  # a spend, never a limit


# ---------------------------------------------------------------------- restarts


def test_a_restart_settles_what_a_local_job_held(tmp_path):
    from opentrain.kernel.jobs import Jobs
    from opentrain.kernel.progress import working_for

    project, sid = _project(tmp_path)
    job = project.store.create("job", {"session_id": sid, "kind": "sample", "title": "sample", "state": "running"})
    unstarted = project.store.create("job", {"session_id": sid, "kind": "command", "title": "c", "state": "running",
                                             "reservation": _ledger(project).reserve(2.0, "command"),
                                             "estimate_usd": 2.0})
    with working_for(sid, job["id"]):  # a serving hold taken inside the job
        _ledger(project).reserve(1.25, "serving")
    assert _ledger(project).reserved() == 3.25
    Jobs(project, loop=None)  # the server comes back: both jobs died with the old one
    assert project.store.get("job", job["id"])["state"] == "failed"
    assert project.store.get("job", unstarted["id"])["state"] == "failed"
    led = _ledger(project)
    assert led.reserved() == 0  # nothing stays held
    assert led.committed() == 1.25  # the serving hold is counted; the command that never started is given back


# ---------------------------------------------------------------------- reservations and approvals


def _approved(project, sid, steps):
    plan.set_plan(project, sid, "own-model", steps)
    plan.approve(project, sid)


def test_starting_a_model_server_needs_a_plan_step_and_counts_its_first_start(tmp_path, monkeypatch):
    from opentrain.kernel.tools import ops
    from opentrain.recipes.backends import modal_backend

    project, sid = _project(tmp_path)
    ctx = SimpleNamespace(project=project, session_id=sid)
    deployed = []
    monkeypatch.setattr(modal_backend, "serving_start",
                        lambda base, gpu=None: deployed.append(base) or SimpleNamespace(base_url="https://x.modal.run/v1"))
    monkeypatch.setattr(modal_backend, "rate", lambda gpu: 0.001)
    monkeypatch.setattr(modal_backend, "serve_gpu", lambda base, choice=None: ["A10G"])
    with pytest.raises(ToolError, match="plan"):
        ops._serving_start(ctx, "Qwen/Q")
    assert not deployed
    _approved(project, sid, [{"kind": "serve", "label": "Start the server", "estimate_usd": 1.0}])
    out = ops._serving_start(ctx, "Qwen/Q")
    assert deployed == ["Qwen/Q"] and out["counted_usd"] == 0.6
    assert _ledger(project).committed() == 0.6

    def broken(base, gpu=None):
        raise RuntimeError("modal deploy failed")
    monkeypatch.setattr(modal_backend, "serving_start", broken)
    with pytest.raises(RuntimeError):
        ops._serving_start(ctx, "Qwen/Q")
    assert _ledger(project).committed() == 0.6  # nothing deployed: its estimate was taken back off


@pytest.mark.parametrize("command", ["modal run train.py", "cd x && modal deploy app.py", "sky launch task.yaml",
                                     "runpodctl create pod --gpuType A100"])
def test_a_command_that_starts_paid_provider_work_needs_a_cost_and_a_run_time_but_no_limit(tmp_path, command):
    from opentrain.kernel.tools.command import job_command

    project, sid = _project(tmp_path)
    ctx = SimpleNamespace(project=project, session_id=sid)
    with pytest.raises(ToolError, match="cost_usd"):
        job_command(ctx, "launch", command=command)
    with pytest.raises(ToolError, match="expected_minutes"):  # open-ended paid work is never started
        job_command(ctx, "launch", command=command, cost_usd=3.0)
    try:  # no timeout needed: the next refusal is the plan or the provider's own stop, never a limit
        job_command(ctx, "launch", command=command, cost_usd=3.0, expected_minutes=20)
    except ToolError as exc:
        assert "plan gate" in str(exc) or "give cancel_command" in str(exc)  # the next gate, never a limit


def test_an_approved_plan_does_not_cover_a_kind_it_never_listed(tmp_path):
    project, sid = _project(tmp_path)
    _approved(project, sid, [{"kind": "eval", "label": "Score the base", "estimate_usd": 1.0}])
    with pytest.raises(plan.PlanError, match="revise the plan"):
        plan.require(project, sid, "train")
    with pytest.raises(plan.PlanError, match="revise the plan"):
        plan.require(project, sid, "train", smoke=True)


def test_spending_past_the_plan_estimate_never_stops_an_approved_plan(tmp_path):
    project, sid = _project(tmp_path)
    _approved(project, sid, [{"kind": "eval", "label": "Score the base", "estimate_usd": 2.0}])
    step = plan.require(project, sid, "eval")
    job = project.store.create("job", {"session_id": sid, "kind": "eval", "state": "succeeded", "cost_usd": 30.0})
    plan.link(project, sid, step, job["id"])
    assert plan.require(project, sid, "eval")  # 15x its estimate: a rerun still goes ahead
    got = plan.covers(project, sid, "spend", {"usd": 9.0}, step_id=step)
    assert got == {"ok": True, "reprice": step, "usd": 9.0}  # the real price joins the plan; nothing waits
    assert plan.covers(project, sid, "spend", {"usd": 1.0}, step_id=step) == {"ok": True}


def test_an_approved_proposal_covers_only_the_kind_it_was_for(tmp_path):
    project, sid = _project(tmp_path)
    grant = {"source": "prp_000abc123456", "needs": ["job.start", "spend"], "cap_usd": 3.0, "spent_usd": 0.0,
             "until": time.time() + 60, "kinds": ["eval"]}
    from opentrain.kernel.proposals import Proposals

    project.services["proposals"] = props = Proposals(project)
    props.grants[sid] = [grant]
    assert plan.require(project, sid, "eval")
    with pytest.raises(plan.PlanError):
        plan.require(project, sid, "train")
    unnamed = {**grant, "kinds": []}  # a proposal that named no kind covers the first job it is used for
    props.grants[sid] = [unnamed]
    assert plan.require(project, sid, "command")
    with pytest.raises(plan.PlanError):
        plan.require(project, sid, "train")


# ---------------------------------------------------------------------- the provider's bill


def test_the_providers_bill_corrects_the_ledger(tmp_path):
    import datetime as dt

    from opentrain.kernel import billing

    project, sid = _project(tmp_path)
    h13 = dt.datetime(2026, 12, 1, 13, tzinfo=dt.UTC).timestamp()
    _ledger(project).charge(3.1, "eval on the served model (estimate)")
    project.store.create("job", {"kind": "eval", "state": "succeeded", "cost_usd": 3.1, "cost_source": "estimate",
                                 "serving_app": "opentrain-serve-x", "time": {"started": h13, "ended": h13 + 3600}})
    rows = [{"object_id": "ap-1", "description": "opentrain-serve-x", "interval_start": "2026-12-01T13:00:00",
             "cost": "2.51"}]
    assert billing.reconcile(project, now=h13 + 7200, report=lambda **kw: rows) == 1
    assert _ledger(project).committed() == 2.51  # the estimate it charged, corrected to the bill


def test_a_bill_whose_ledger_write_failed_is_corrected_on_the_next_reconcile_once(tmp_path, monkeypatch):
    """The job was marked billed before the ledger was written: a failed write lost the correction for good."""
    import datetime as dt

    from opentrain.kernel import billing
    from opentrain.kernel.spend import Ledger

    project, sid = _project(tmp_path)
    h13 = dt.datetime(2026, 12, 1, 13, tzinfo=dt.UTC).timestamp()
    _ledger(project).charge(3.1, "eval on the served model (estimate)")
    job = project.store.create("job", {"kind": "eval", "state": "succeeded", "cost_usd": 3.1,
                                       "cost_source": "estimate", "serving_app": "opentrain-serve-x",
                                       "time": {"started": h13, "ended": h13 + 3600}})
    rows = [{"object_id": "ap-1", "description": "opentrain-serve-x", "interval_start": "2026-12-01T13:00:00",
             "cost": "2.51"}]
    real = Ledger.correct

    def broken(self, *a, **k):
        raise OSError("disk full")

    monkeypatch.setattr(Ledger, "correct", broken)
    assert billing.reconcile(project, now=h13 + 7200, report=lambda **kw: rows) == 0
    assert project.store.get("job", job["id"])["cost_source"] == "estimate"  # still to be corrected
    monkeypatch.setattr(Ledger, "correct", real)
    assert billing.reconcile(project, now=h13 + 7200, report=lambda **kw: rows) == 1
    assert _ledger(project).committed() == 2.51
    # the ledger was written but marking the job failed: the retry does not charge the correction twice
    project.store.update("job", job["id"], {"cost_source": "estimate", "cost_usd": 3.1})
    assert billing.reconcile(project, now=h13 + 7200, report=lambda **kw: rows) == 1
    assert _ledger(project).committed() == 2.51


def test_rows_record_what_a_row_has_been_costing_and_never_wait(tmp_path):
    from opentrain.kernel.spend import Meter

    led = Ledger(tmp_path)
    m = Meter(led, "eval", estimate=0.02)
    first, second = m.hold(), m.hold()  # nothing serialises rows: each records the estimate up front
    assert led.reserved() == pytest.approx(0.04)
    m.settle(first, 0.10)
    m.hold()
    assert led.reserved() == pytest.approx(0.12)  # the next row records what a row has really cost
    m.settle(second, 0.10)
    assert led.committed() == pytest.approx(0.30)


@pytest.mark.parametrize(("command", "needs_stop"), [
    ("cd x && modal deploy app.py", True), ("modal run --detach train.py", True), ("sky launch task.yaml", True),
    ("runpodctl create pod --gpuType A100", True), ("modal run train.py", False)])
def test_work_that_outlives_its_process_needs_the_providers_own_stop(tmp_path, command, needs_stop):
    """A local timeout stops the local process; `modal deploy` returns at once and its app bills on."""
    from opentrain.kernel.tools.command import job_command

    project, sid = _project(tmp_path)
    ctx = SimpleNamespace(project=project, session_id=sid)
    try:
        job_command(ctx, "launch", command=command, cost_usd=3.0, expected_minutes=30)
        refused = None
    except ToolError as exc:
        refused = str(exc)
    assert ("cancel_command" in (refused or "")) == needs_stop


def _fake_jobs(tmp_path):
    import threading

    from opentrain.kernel.jobs import JobContext

    class Jobs:
        def __init__(self):
            self.store = SimpleNamespace(update=lambda *a, **k: None)
            self.lines, self.done, self.kw = [], threading.Event(), {}
            self.project = SimpleNamespace(directory=tmp_path, state=tmp_path / ".opentrain")

        def append_log(self, _id, line, own=False):
            self.lines.append(line)

        def logs(self, _id, tail=200):
            return self.lines[-tail:]

        def start_local(self, sid, kind, title, fn, **kw):
            self.kw = kw

            def run():
                try:
                    self.result = fn(JobContext(self, kw["job_id"]))
                except BaseException as exc:  # noqa: BLE001 - the test reads how it ended
                    self.result = exc
                self.done.set()
            threading.Thread(target=run, daemon=True).start()
            return {"id": kw["job_id"]}

    return Jobs()


def test_a_timeout_that_passed_while_the_server_was_down_stops_the_job_and_its_provider_work(tmp_path):
    import subprocess
    import threading
    import time

    from opentrain.kernel.tools.command import resume

    proc = subprocess.Popen(["bash", "-c", "sleep 60"], start_new_session=True)
    threading.Thread(target=proc.wait, daemon=True).start()
    jobs = _fake_jobs(tmp_path)
    j = {"id": "job_1", "kind": "command", "pid": proc.pid, "title": "train", "session_id": "s",
         "workdir": str(tmp_path), "command": "python train.py", "deadline": time.time() - 60,
         "cancel_command": "touch stopped"}
    assert resume(jobs, j)
    assert jobs.done.wait(15)
    assert (tmp_path / "stopped").exists() and proc.poll() is not None
    assert any("timeout" in line for line in jobs.lines)


def test_a_deploy_that_returned_is_still_stopped_at_its_timeout_after_a_restart(tmp_path):
    """`modal deploy` exited long ago; its app bills on: the resumed job stands for it and stops it."""
    import time

    from opentrain.kernel.tools.command import resume

    jobs = _fake_jobs(tmp_path)
    j = {"id": "job_2", "kind": "command", "pid": 999_999, "title": "serve", "session_id": "s",
         "workdir": str(tmp_path), "command": "modal deploy app.py", "deadline": time.time() + 1,
         "cancel_command": "touch stopped"}
    assert resume(jobs, j)
    assert jobs.done.wait(15)
    assert (tmp_path / "stopped").exists()


def test_a_keyed_charge_that_failed_between_its_two_writes_is_finished_on_retry(tmp_path, monkeypatch):
    """The reserve carrying the key was written, the settle was not: a retry must record it, not skip it."""
    led = Ledger(tmp_path)
    real, calls = Ledger._settle, []  # the settle write itself (charge holds the lock around it)

    def once_broken(self, rid, usd):
        calls.append(rid)
        if len(calls) == 1:
            raise OSError("disk full")
        return real(self, rid, usd)

    monkeypatch.setattr(Ledger, "_settle", once_broken)
    with pytest.raises(OSError):
        led.charge(2, "correction", key="bill:job1")
    led.charge(2, "correction", key="bill:job1")
    assert led.committed() == 2.0
    led.charge(2, "correction", key="bill:job1")  # done: never twice
    assert led.committed() == 2.0


def test_a_line_still_being_written_is_not_read(tmp_path):
    """CI, 2026-12-10: a reservation read the ledger while an eval thread was appending its settle line."""
    led = Ledger(tmp_path)
    rid = led.reserve(1.0, "a step")
    with led.path.open("a") as fh:
        fh.write('{"op": "settle", "id": "')  # half a line: its writer has not finished
    assert led.committed() == 1.0 and led.reserved() == 1.0 and rid


def test_threads_reserving_and_settling_at_once_read_whole_lines(tmp_path):
    from concurrent.futures import ThreadPoolExecutor

    led = Ledger(tmp_path)

    def step(i: int) -> None:
        rid = led.reserve(0.01, f"row {i}")
        led.settle(rid, 0.005)

    with ThreadPoolExecutor(max_workers=12) as pool:
        list(pool.map(step, range(600)))  # raises if any read saw half a line
    assert led.committed() == pytest.approx(600 * 0.005) and led.reserved() == 0


def test_a_proposal_approves_one_job_and_a_relaunch_asks_again(tmp_path):
    from opentrain.kernel.proposals import Proposals

    project, sid = _project(tmp_path)
    project.services["proposals"] = props = Proposals(project)
    props.grant(sid, ["spend", "job.start"], 5.0, source="prp_000abc123456", kinds=["train"])
    assert plan.require(project, sid, "train")  # the approved job
    assert props.granted(sid, "job.start", {}) and props.granted(sid, "spend", {"usd": 60.0})  # whatever it costs
    assert not props.granted(sid, "spend", {"usd": 5.0})  # a second job under it asks
    with pytest.raises(plan.PlanError):  # and a relaunch is not covered by that one approval
        plan.require(project, sid, "train")


def test_a_job_followed_after_a_restart_is_metered_from_its_own_start(tmp_path):
    """The meter began again at zero with the new server, so what the job had cost before did not count toward the
    person's limit."""
    import time
    from types import SimpleNamespace

    from opentrain.kernel.tools.command import _meter_again

    job = SimpleNamespace(meter=lambda so_far: so_far)
    started = {"began": time.time() - 7200, "usd_per_hour": 3.0}
    assert _meter_again(job, started, tmp_path)()[0] == pytest.approx(6.0, abs=0.01)
    assert _meter_again(job, {**started, "cost_command": "echo 7.5"}, tmp_path)() == (7.5, "billed")
    assert _meter_again(job, {"began": time.time() - 7200}, tmp_path)() is None  # no rate: it counts at its estimate


@pytest.mark.parametrize("name", ["ledger.jsonl", "limits.json", "live.json"])
def test_the_file_tools_never_write_what_the_limit_is_read_from(tmp_path, name):
    """The shell could not write the person's limit; the write tool could, and so raise it."""
    from types import SimpleNamespace

    from opentrain.kernel import sandbox
    from opentrain.kernel.tool import ToolError
    from opentrain.kernel.tools.paths import guard

    state = tmp_path / ".opentrain" / "projects" / "a"
    project = SimpleNamespace(state=state, directory=tmp_path / "work")
    for owner in (state, state.parent / "b"):
        guard(project, owner / "runs" / name)  # reading it is fine
        with pytest.raises(ToolError, match="only the server"):
            guard(project, owner / "runs" / name, write=True)
    guard(project, tmp_path / "work" / "runs" / name, write=True)  # the person's own file of that name
    assert name.replace(".", "\\.") in sandbox.seatbelt_profile()


def test_a_limit_counts_running_work_nobody_priced_and_stops_it(tmp_path):
    from opentrain.kernel.jobs import JobContext, Jobs
    from opentrain.kernel.spend import LimitReached, open_chat_run, room, set_limit

    project, sid = _project(tmp_path)
    jobs, run_id = Jobs(project), open_chat_run(project, sid)
    set_limit(project.state, run_id, 10.0)
    a, b = (project.store.create("job", {"kind": "command", "session_id": sid, "title": t, "state": "running"})["id"] for t in "ab")
    one, two = JobContext(jobs, a), JobContext(jobs, b)
    one.cost(6.0, "metered")
    assert not one.cancel_event.is_set() and room(project.state, run_id) == pytest.approx(4.0)
    now = chat_summary(project, sid)
    assert (now["total_usd"], now["running_usd"], now["measured_usd"]) == (6.0, 6.0, 0.0), "it still runs"
    with pytest.raises(LimitReached):
        _ledger(project).reserve_budget(5.0, "training", run_id)
    two.cost(4.5, "metered")
    assert two.cancel_event.is_set()
    # the figure it ends at replaces what was booked on the way: nothing is counted twice
    one.cost(6.1234, "metered", final=True)
    assert _ledger(project).committed(run_id) == pytest.approx(10.6234)
    assert chat_summary(project, sid)["total_usd"] == pytest.approx(10.6234)


def test_a_script_that_ends_without_a_last_figure_is_settled_at_what_it_had_cost(tmp_path):
    from opentrain.kernel.jobs import JobContext, Jobs

    project, sid = _project(tmp_path)
    jobs = Jobs(project)
    a = project.store.create("job", {"kind": "command", "session_id": sid, "title": "a", "state": "running"})["id"]
    JobContext(jobs, a).cost(2.0, "metered")
    project.store.update("job", a, {"state": "succeeded"})
    jobs._close_entry(a)
    now = chat_summary(project, sid)
    assert (now["total_usd"], now["running_usd"]) == (2.0, 0.0)


def test_the_limit_counts_the_total_the_person_is_shown_a_script_never_booked_too(tmp_path):
    from opentrain.kernel.spend import LimitReached, open_chat_run, room, set_limit

    project, sid = _project(tmp_path)
    run_id = open_chat_run(project, sid)
    project.store.create("job", {"kind": "command", "session_id": sid, "title": "old", "state": "succeeded", "cost_usd": 14.38})
    set_limit(project.state, run_id, 10.0)
    assert chat_summary(project, sid)["total_usd"] == 14.38 and room(project.state, run_id) == 0.0
    with pytest.raises(LimitReached):
        _ledger(project).reserve_budget(5.0, "training", run_id)


def test_a_limit_counts_a_run_past_its_estimate_at_what_it_has_cost(tmp_path):
    from opentrain.kernel.spend import LimitReached, at_limit, open_chat_run, room, set_limit

    project, sid = _project(tmp_path)
    led, run_id = _ledger(project), open_chat_run(project, sid)
    set_limit(project.state, run_id, 10.0)
    rid = led.reserve(2.0, "a run", run_id)
    assert at_limit(project.state, rid, 7.0) is None and room(project.state, run_id) == pytest.approx(3.0)
    with pytest.raises(LimitReached):
        led.reserve_budget(5.0, "another", run_id)


def test_chat_reports_spend_and_forecast_separately_without_releasing_budget(live):
    """The chat reads its spend from the board (#160); a partial reading is not a bill or the full reservation."""
    from opentrain.kernel.spend import API, room, set_limit, spend_text
    from opentrain.kernel.walls import _budget

    p = live.hub.project(live.proj)
    client = live.client(live.proj)
    sid = client.post("/api/session", {"title": "spend regression"})["id"]
    p.store.update("session", sid, {"metadata": {"run_id": "r160"}})
    led = Ledger(p.state)
    led.charge(0.18, "completed API calls", "r160", kind=API)
    rid = led.reserve(4.47, "training", "r160")
    set_limit(p.state, "r160", 5.0)

    def figures():
        return client.get("/api/board", session_id=sid)["spend"]

    s = figures()
    assert (s["spent_usd"], s["unmetered_usd"], s["remaining_usd"]) == (0.18, 4.47, 0)
    led.so_far(rid, 0.0)  # a confirmed zero reading is different from an absent reading
    s = figures()
    assert (s["spent_usd"], s["remaining_usd"], s["unmetered_usd"]) == (0.18, 4.47, 0)
    led.so_far(rid, 2.73)
    s = figures()
    assert (s["spent_usd"], s["spent_gpu_usd"], s["spent_api_usd"]) == (2.91, 2.73, 0.18)
    assert (s["remaining_usd"], s["unmetered_usd"]) == (1.74, 0)
    assert s["total_usd"] == 4.65 and room(p.state, "r160") == 0.35
    assert "$2.91 spent" in _budget(p, sid)
    assert "$2.91" in spend_text(p, sid) and "about $1.74 more" in spend_text(p, sid)
    led.so_far(rid, 4.61)
    s = figures()
    assert (s["spent_usd"], s["remaining_usd"]) == (4.79, 0)
    led.settle(rid, 4.55)
    s = figures()
    assert (s["spent_usd"], s["remaining_usd"], s["running_usd"]) == (4.73, 0, 0)


def test_a_live_reading_on_the_job_updates_the_forecast_but_a_quote_does_not(tmp_path):
    project, sid = _project(tmp_path)
    project.store.update("session", sid, {"metadata": {"run_id": "r160"}})
    led = _ledger(project)
    rid = led.reserve(4.47, "training", "r160")
    led.so_far(rid, 1.0)
    job = project.store.create("job", {"session_id": sid, "state": "running", "kind": "command", "reservation": rid,
                                       "cost_usd": 2.73, "cost_source": "metered"})
    s = chat_summary(project, sid)
    assert (s["spent_usd"], s["remaining_usd"]) == (2.73, 1.74)
    project.store.update("job", job["id"], {"cost_usd": 4.47, "cost_source": "quote"})
    assert chat_summary(project, sid)["spent_usd"] == 1.0


def test_an_unrelated_open_quote_does_not_hide_a_jobs_confirmed_gpu_bill(tmp_path):
    project, sid = _project(tmp_path)
    project.store.update("session", sid, {"metadata": {"run_id": "r160"}})
    led = _ledger(project)
    led.charge(6.5, "eval's servers", "r160")
    led.reserve(10, "a separate training run", "r160")
    project.store.create("job", {"session_id": sid, "state": "succeeded", "kind": "eval",
                                 "cost_usd": 7.8, "cost_source": "modal"})
    s = chat_summary(project, sid)
    assert (s["spent_gpu_usd"], s["spent_usd"], s["unmetered_usd"], s["remaining_usd"]) == (7.8, 7.8, 10, 0)
    assert led.committed("r160") == 16.5
