"""The budget tells the truth: what was spent is always in the ledger, every figure of what is left is the
same one, nothing stays held after a restart, and nothing spends without a reservation and an approval
that covers it."""

from __future__ import annotations

import time
from types import SimpleNamespace

import pytest

from opentrain.kernel import plan
from opentrain.kernel.budget import Ledger, budget_left
from opentrain.kernel.tool import ToolError
from opentrain.kernel.trainfile import Budget, for_project, set_value


def _project(tmp_path, budget: str | None = None):
    from opentrain.kernel.project import Project

    if budget:
        set_value(tmp_path, "budget", budget)
    project = Project(tmp_path, state=tmp_path / "state")
    return project, project.create_session()["id"]


def _ledger(project):
    return Ledger(project.state, for_project(project.directory).budget)


# ---------------------------------------------------------------------- spend is always recorded


def test_spend_past_the_limit_is_still_recorded_and_the_next_reservation_is_refused(tmp_path):
    from opentrain.kernel.budget import BudgetExceeded

    led = Ledger(tmp_path, Budget(1.0, 7, "$1 a week"))
    led.charge(1.4, "an eval that ran over")
    assert led.committed() == 1.4 and led.remaining() == -0.4
    with pytest.raises(BudgetExceeded):
        led.reserve(0.01, "the next thing")


def test_releasing_a_settled_reservation_does_not_give_the_money_back(tmp_path):
    led = Ledger(tmp_path, Budget(5.0, 7, "$5 a week"))
    rid = led.reserve(1.0, "attempt")
    led.settle(rid, 0.8)
    led.release(rid)
    assert led.committed() == 0.8


def test_an_eval_stopped_by_the_budget_still_charges_the_rows_it_paid_for(tmp_path, monkeypatch):
    from opentrain.data.datasets import Datasets
    from opentrain.evals import datasets as evals
    from opentrain.evals.graders import Grade
    from opentrain.kernel.budget import Meter
    from opentrain.kernel.complete import Completion

    state = tmp_path / "state"
    Datasets(state).add("d", [{"prompt": f"q{i}", "completion": "a"} for i in range(5)], heldout=1.0)
    monkeypatch.setenv("OPENTRAIN_EVAL_CONCURRENCY", "1")
    monkeypatch.setattr(evals, "complete", lambda *a, **k: Completion(text="a", seconds=0.1, cost=1.0))
    monkeypatch.setattr(evals, "grade", lambda *a, **k: Grade(score=1.0, passed=True))
    led = Ledger(state, Budget(2.5, 7, "$2.50 a week"))
    rec = evals.run(state, tmp_path, "d", "some/model", budget=Meter(led, "eval"))
    # two rows ran ($1 each); the third needed $1.50 held and only $0.50 was left
    assert rec["summary"]["rows"] == 2 and rec["summary"]["cost_usd"] == 2.0
    assert "stopped_by_budget" in rec["summary"]
    assert led.committed() == 2.0 and led.reserved() == 0


def test_a_teacher_labelling_rows_charges_what_it_cost(tmp_path, monkeypatch):
    from opentrain.data.datasets import Datasets
    from opentrain.kernel.complete import Completion
    from opentrain.kernel.jobs import Jobs
    from opentrain.kernel.tools import data

    project, sid = _project(tmp_path, "$10 a week")
    project.services["jobs"] = Jobs(project, loop=None)
    Datasets(project.state).add("d", [{"prompt": f"q{i}"} for i in range(3)], heldout=0.0)
    monkeypatch.setattr("opentrain.kernel.complete.complete",
                        lambda *a, **k: Completion(text="answer", seconds=0.1, cost=0.25))
    ctx = SimpleNamespace(project=project, session_id=sid)
    out = data.dataset_label(ctx, "d", teacher="some/teacher")
    job = project.services["jobs"].get(out.metadata["job_id"])
    for _ in range(100):
        job = project.services["jobs"].get(out.metadata["job_id"])
        if job["state"] != "running":
            break
        time.sleep(0.05)
    assert job["state"] == "succeeded", job
    assert _ledger(project).committed() == 0.75


# ---------------------------------------------------------------------- one figure for what is left


def test_dataset_costs_count_against_a_per_run_budget(tmp_path, monkeypatch):
    from opentrain.kernel.complete import Completion
    from opentrain.kernel.tools import data

    project, sid = _project(tmp_path, "$5 a run")
    assert budget_left(project, sid) == 5.0  # no run yet: all of it
    monkeypatch.setattr("opentrain.kernel.complete.complete",
                        lambda *a, **k: Completion(text="hi", seconds=0.1, cost=1.5))
    data.model_try(SimpleNamespace(project=project, session_id=sid), "some/model", "hello")
    assert budget_left(project, sid) == 3.5  # the try was charged to this chat's run
    other = project.create_session()["id"]
    assert budget_left(project, other) == 5.0  # another chat's run is untouched


def test_the_state_line_shows_the_chats_budget_left(tmp_path):
    from opentrain.kernel.turn_state import turn_state

    project, sid = _project(tmp_path, "$5 a run")
    project.store.update("session", sid, {"metadata": {"run_id": "run_1"}})
    _ledger(project).charge(2.0, "this chat's eval", "run_1")
    _ledger(project).charge(3.0, "another chat's eval", "run_2")
    assert "budget $3.00 left" in turn_state(project, sid)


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


def test_starting_a_model_server_needs_a_plan_step_and_holds_its_first_start(tmp_path, monkeypatch):
    from opentrain.kernel.tools import ops
    from opentrain.recipes.backends import modal_backend

    project, sid = _project(tmp_path, "$20 a week")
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
    assert deployed == ["Qwen/Q"] and out["budget_usd"] == 0.6
    assert _ledger(project).committed() == 0.6

    def broken(base, gpu=None):
        raise RuntimeError("modal deploy failed")
    monkeypatch.setattr(modal_backend, "serving_start", broken)
    with pytest.raises(RuntimeError):
        ops._serving_start(ctx, "Qwen/Q")
    assert _ledger(project).committed() == 0.6  # nothing deployed: its hold was given back


@pytest.mark.parametrize("command", ["modal run train.py", "cd x && modal deploy app.py", "sky launch task.yaml",
                                     "runpodctl create pod --gpuType A100"])
def test_a_command_that_starts_paid_provider_work_needs_a_cost_and_a_timeout(tmp_path, command):
    from opentrain.kernel.tools.command import job_command

    project, sid = _project(tmp_path)
    ctx = SimpleNamespace(project=project, session_id=sid)
    with pytest.raises(ToolError, match="cost_usd"):
        job_command(ctx, "launch", command=command)
    with pytest.raises(ToolError, match="timeout_minutes"):
        job_command(ctx, "launch", command=command, cost_usd=3.0)


def test_an_approved_plan_does_not_cover_a_kind_it_never_listed(tmp_path):
    project, sid = _project(tmp_path)
    _approved(project, sid, [{"kind": "eval", "label": "Score the base", "estimate_usd": 1.0}])
    with pytest.raises(plan.PlanError, match="revise the plan"):
        plan.require(project, sid, "train")
    with pytest.raises(plan.PlanError, match="revise the plan"):
        plan.require(project, sid, "train", smoke=True)


def test_spending_past_the_plan_estimate_needs_a_new_approval(tmp_path):
    project, sid = _project(tmp_path)
    _approved(project, sid, [{"kind": "eval", "label": "Score the base", "estimate_usd": 2.0}])
    step = plan.require(project, sid, "eval")
    job = project.store.create("job", {"session_id": sid, "kind": "eval", "state": "succeeded", "cost_usd": 2.9})
    plan.link(project, sid, step, job["id"])
    assert plan.require(project, sid, "eval")  # $2.90 is inside $2 x 1.5: a rerun may go ahead
    project.store.update("job", job["id"], {"cost_usd": 3.2})
    with pytest.raises(plan.PlanError, match="the person approves it again"):
        plan.require(project, sid, "eval")


def test_an_approved_proposal_covers_only_the_kind_it_was_for(tmp_path):
    project, sid = _project(tmp_path)
    grant = {"source": "prp_000abc123456", "needs": ["job.start", "spend"], "cap_usd": 3.0, "spent_usd": 0.0,
             "until": time.time() + 60, "kinds": ["eval"]}
    project.services["proposals"] = SimpleNamespace(grants={sid: grant})
    assert plan.require(project, sid, "eval")
    with pytest.raises(plan.PlanError):
        plan.require(project, sid, "train")
    unnamed = {**grant, "kinds": []}  # a proposal that named no kind covers the first job it is used for
    project.services["proposals"] = SimpleNamespace(grants={sid: unnamed})
    assert plan.require(project, sid, "command")
    with pytest.raises(plan.PlanError):
        plan.require(project, sid, "train")


# ---------------------------------------------------------------------- the provider's bill


def test_the_providers_bill_corrects_the_ledger(tmp_path):
    import datetime as dt

    from opentrain.kernel import billing

    project, sid = _project(tmp_path, "$20 a week")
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
    from opentrain.kernel.budget import Ledger

    project, sid = _project(tmp_path, "$20 a week")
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


def test_a_paid_row_never_starts_with_nothing_left_and_unknown_cost(tmp_path):
    """Four workers could each reserve $0 before the first row's cost was known, with no budget at all."""
    from opentrain.kernel.budget import Budget, BudgetExceeded, Ledger, Meter

    led = Ledger(tmp_path, Budget(dollars=0, period_days=None, text="$0 a run"))
    with pytest.raises(BudgetExceeded, match="nothing is left"):
        Meter(led, "eval").hold()


def test_until_one_row_settles_rows_go_one_at_a_time_then_hold_what_a_row_costs(tmp_path):
    import threading
    import time

    from opentrain.kernel.budget import Budget, Ledger, Meter

    led = Ledger(tmp_path, Budget(dollars=0.25, period_days=None, text="$0.25 a run"))
    m = Meter(led, "eval")
    first = m.hold()
    started = []
    t = threading.Thread(target=lambda: started.append(m.hold()))
    t.start()
    time.sleep(0.2)
    assert not started  # the second row waits for the first row's real cost
    m.settle(first, 0.10)
    t.join(2)
    assert started and led.reserved() == pytest.approx(0.15)  # 1.5x what a row cost
    from opentrain.kernel.budget import BudgetExceeded

    with pytest.raises(BudgetExceeded):  # $0.10 spent + $0.15 held: another $0.15 does not fit in $0.25
        m.hold()


@pytest.mark.parametrize(("command", "needs_stop"), [
    ("cd x && modal deploy app.py", True), ("modal run --detach train.py", True), ("sky launch task.yaml", True),
    ("runpodctl create pod --gpuType A100", True), ("modal run train.py", False)])
def test_work_that_outlives_its_process_needs_the_providers_own_stop(tmp_path, command, needs_stop):
    """A local timeout stops the local process; `modal deploy` returns at once and its app bills on."""
    from opentrain.kernel.tools.command import job_command

    project, sid = _project(tmp_path, "$20 a week")
    ctx = SimpleNamespace(project=project, session_id=sid)
    try:
        job_command(ctx, "launch", command=command, cost_usd=3.0, timeout_minutes=30)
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

        def append_log(self, _id, line):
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
    led = Ledger(tmp_path, Budget(dollars=20, period_days=None, text="$20 a run"))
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
    led = Ledger(tmp_path, Budget(10.0, None, "$10"))
    rid = led.reserve(1.0, "a step")
    with led.path.open("a") as fh:
        fh.write('{"op": "settle", "id": "')  # half a line: its writer has not finished
    assert led.remaining() == 9.0 and rid


def test_threads_reserving_and_settling_at_once_read_whole_lines(tmp_path):
    from concurrent.futures import ThreadPoolExecutor

    led = Ledger(tmp_path, Budget(1000.0, None, "$1000"))

    def step(i: int) -> None:
        rid = led.reserve(0.01, f"row {i}")
        led.settle(rid, 0.005)

    with ThreadPoolExecutor(max_workers=12) as pool:
        list(pool.map(step, range(600)))  # raises if any read saw half a line
    assert led.remaining() == pytest.approx(1000.0 - 600 * 0.005)


def test_an_approved_eval_step_covers_starting_the_server_it_scores_on(tmp_path, monkeypatch):
    """A plan with only an eval step (the server was stopped since): starting the server is part of that step,
    not a new paid step the person must approve again."""
    from opentrain.kernel.tools import ops
    from opentrain.recipes.backends import modal_backend

    project, sid = _project(tmp_path, "$20 a week")
    ctx = SimpleNamespace(project=project, session_id=sid)
    deployed = []
    monkeypatch.setattr(modal_backend, "serving_start",
                        lambda base, gpu=None: deployed.append(base) or SimpleNamespace(base_url="https://x.modal.run/v1"))
    monkeypatch.setattr(modal_backend, "rate", lambda gpu: 0.001)
    monkeypatch.setattr(modal_backend, "serve_gpu", lambda base, choice=None: ["A10G"])
    _approved(project, sid, [{"kind": "eval", "label": "Score v2", "estimate_usd": 2.0}])
    ops._serving_start(ctx, "Qwen/Q")
    assert deployed == ["Qwen/Q"]
