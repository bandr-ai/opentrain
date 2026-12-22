"""What the agent sees as spent is the best real number there is: a finished command job is booked at its run time,
not its up-front estimate, and labelled an estimate until the provider's bill replaces it; a command that finished
is not reported as still running; a dropped connection and a command's own glue code are not blamed on the run's
time cap or its data."""

from __future__ import annotations

import time

from harness import told
from test_job_truth import FAKE_MODAL, _run, _wait, env  # noqa: F401 - the fixture

from opentrain.kernel import billing, cost, failures
from opentrain.kernel.spend import Ledger, spend_text, summary
from opentrain.kernel.tools import command

H13 = 1764594000.0  # 2025-12-01 13:00 UTC


def test_a_finished_job_is_booked_at_its_run_time_not_its_whole_estimate():
    # a $2.50 quote for 30 min that crashed after one minute: a minute at the rate the quote implies
    def book(quote, per_h, minutes, secs):
        j = {"estimate_usd": quote, "usd_per_hour": per_h, "expected_minutes": minutes, "began": 1000.0}
        rec = {"quote": quote, "accrued": cost.accrued(j, 1000.0 + secs, "to its end")}
        return (*cost.booked(rec), rec["accrued"])

    usd, kind, acc = book(2.5, None, 30, 60)
    assert usd == round(2.5 / 30, 4) and kind == "accrued" and "$5.00/h" in acc["basis"]
    assert book(2.5, 4.0, 30, 900)[0] == 1.0  # a rate given: its run time at that rate
    assert book(2.5, None, 30, 3600)[0] == 5.0  # longer than quoted: what it ran, past the quote
    assert book(0.4, None, None, 60)[:2] == (0.4, "quote")  # nothing to measure by: the quote, said as one


def test_a_crashed_command_billed_by_modal_is_not_booked_at_its_estimate_and_is_labelled(env):  # noqa: F811
    """A run's ledger booked every job's estimate as real spend: cost_source "modal" stamped the job as billed,
    so the bill that would have replaced the estimate was never read."""
    jid = _run(env, title="train", command="echo starting; exit 1", cost_usd=2.5, expected_minutes=30,
               cost_source="modal")
    j = _wait(env, jid)
    assert j["state"] == "failed"
    # no Modal app of it was seen, so nothing measured it: held at its run time at the quote's rate, pending its bill
    assert j["cost_source"] == "accrued" and j["cost_usd"] < 0.05  # seconds, not the $2.50 quote
    rid = j["reservation"]
    run_id = Ledger(env.project.state).entry(rid)["run_id"]
    s = summary(env.project.state, run_id)
    assert s["total_usd"] < 0.05 and s["accrued_usd"] == s["total_usd"] and s["running_usd"] == 0
    assert s["measured_usd"] == 0 == s["billed_usd"]
    assert f"accrued (not yet billed) ${s['accrued_usd']:.2f}" in spend_text(env.project, env.ctx.session_id)
    assert any("booked $" in ln and "(accrued)" in ln for ln in env.jobs.logs(jid))

    # Modal's bill is read later: it replaces the figure in this chat's spend, and is no longer an estimate
    env.project.store.update("job", jid, {"modal_apps": ["ap-1"], "time": {"started": H13, "ended": H13 + 60}})
    rows = [{"object_id": "ap-1", "description": "x", "interval_start": "2025-12-01T13:00:00", "cost": "0.07"}]
    stopped = [{"app_id": "ap-1", "state": "stopped", "stopped_at": "2025-12-01 13:01:00+00:00"}]
    assert billing.reconcile(env.project, now=H13 + 3600, report=lambda **k: rows, apps=stopped) == 1
    s = summary(env.project.state, run_id)
    assert s["total_usd"] == 0.07 == s["billed_usd"] and s["accrued_usd"] == 0
    assert env.jobs.get(jid)["cost_source"] == "modal"


def test_a_bill_that_does_not_reach_the_jobs_last_hour_yet_is_not_taken_as_final(tmp_path):
    from types import SimpleNamespace

    from opentrain.kernel.store import Store

    store = Store(tmp_path / ".opentrain")
    project = SimpleNamespace(store=store, state=tmp_path / ".opentrain", directory=tmp_path)
    j = store.create("job", {"kind": "command", "state": "succeeded", "cost_usd": 1.0, "cost_source": "estimate",
                             "modal_apps": ["ap-1"], "time": {"started": H13, "ended": H13 + 5400}})
    stopped = [{"app_id": "ap-1", "state": "stopped", "stopped_at": "2025-12-01 14:30:00+00:00"}]
    rows = [{"object_id": "ap-1", "description": "x", "interval_start": "2025-12-01T13:00:00", "cost": "0.40"}]
    # Modal has hour 13 only: hour 14 may still be coming, so the job keeps its measured figure
    assert billing.reconcile(project, now=H13 + 7200, report=lambda **k: rows, apps=stopped) == 0
    assert store.get("job", j["id"])["cost_source"] == "estimate"
    rows.append({**rows[0], "interval_start": "2025-12-01T14:00:00", "cost": "0.30"})
    assert billing.reconcile(project, now=H13 + 7200, report=lambda **k: rows, apps=stopped) == 1
    got = store.get("job", j["id"])
    assert got["cost_usd"] == 0.7 and got["cost_source"] == "modal"


def test_a_finished_command_whose_app_stays_up_is_not_reported_as_running_late(env, monkeypatch):  # noqa: F811
    """`modal deploy && eval` finished, the deployed app stayed up: "it has run 40 min, past 4x its expected
    10 min, and it keeps running" was said again and again for a command that had ended."""
    looks: list[int] = []
    late: list[list[str]] = []  # what was said about its run time by each look, all after the command finished

    def said_late():
        return [k for j in env.jobs.list(env.ctx.session_id) for k in j.get("warned") or [] if k.startswith("over_time")]

    def fake(cmd, lines, started=()):
        looks.append(1)
        late.append(said_late())
        return ("ap-abc123", "stopped") if len(looks) > 4 else ("ap-abc123", "deployed")

    monkeypatch.setattr(command, "remote_state", fake)
    monkeypatch.setattr(command, "REMOTE_POLL", 0.3)
    jid = _run(env, title="deploy", command=FAKE_MODAL + "modal deploy app.py", cost_usd=0.3,
               expected_minutes=0.001, timeout_minutes=5, cancel_command="true")
    j = _wait(env, jid)
    assert j["state"] == "succeeded"
    warned = j.get("warned") or []
    # a slow machine may take past the 0.06 s expected to run the command itself, and that is said; nothing more is
    # said once it finished, though the app stays up many times longer
    assert said_late() == late[0] and warned.count("remote_up") == 1
    up = [t for t in env.told if t.startswith(f"Job {jid} (command: deploy): its command finished")]
    assert len(up) == 1 and "ap-abc123" in up[0] and "opentrain gpus --stop" in up[0] and f"jobs stop {jid}" in up[0]
    assert "still running" not in up[0]
    ended = told(env, f"Job {jid}", "succeeded")
    assert "Cost: $" in ended and "(accrued: " in ended  # its run time at the rate its quote implies
    assert j.get("command_done_at")
    # and a finished command is not "quiet" either
    quiet = failures.warnings({**j, "state": "running", "moved_at": time.time() - 3600}, {})
    assert not any(w["kind"] == "quiet" for w in quiet)


# The lines below are from a real job's log: Modal's client lost its link to the server mid-run.
CONNECTION_LOG = [
    "step 130/548 epoch 0 loss 0.4123 lr 8.68e-05",
    '  File "/w/.venv/lib/python3.12/site-packages/grpclib/utils.py", line 70, in __exit__',
    "    raise self._error",
    "TimeoutError: Deadline exceeded",
    "During handling of the above exception, another exception occurred:",
    "Traceback (most recent call last):",
    '  File "/w/.venv/lib/python3.12/site-packages/modal/runner.py", line 68, in _heartbeat',
    "    await client._stub.AppHeartbeat(request, retry=Retry(attempt_timeout=HEARTBEAT_TIMEOUT))",
    "modal.exception.ConnectionError: Deadline exceeded",
    "step 140/548 epoch 0 loss 1.3477 lr 8.47e-05",
    "[modal-client] 2026-12-18T22:26:02+0000 Received a cancellation signal while processing input ('in-01',)",
    "Stopping app - uncaught exception raised locally: RemoteError('Function call was cancelled by user or a "
    "failure.').",
    "RemoteError: Function call was cancelled by user or a failure.",
]


def test_a_dropped_connection_is_a_connection_failure_not_a_time_cap():
    f = failures.classify(CONNECTION_LOG, "RuntimeError: exit code 1. Last log lines:\nRemoteError: Function call "
                                          "was cancelled by user or a failure.")
    assert f["kind"] == "connection", f
    assert "ConnectionError" in f["evidence"] and "not the run's own code" in f["about"] and "longer cap" not in f["about"]
    assert failures.classify(["requests.exceptions.ConnectionError: Connection reset by peer"])["kind"] == "connection"
    assert failures.classify(["stopped at its timeout (30 min)"])["kind"] == "timeout"  # a real cap still is one


def test_a_key_error_in_the_commands_own_inline_code_is_not_blamed_on_the_data():
    # a real job's log: a `python -c` in the command read a CLI's --json output by a key it does not have
    inline = ["Traceback (most recent call last):", '  File "<string>", line 1, in <module>', "KeyError: 'App ID'"]
    f = failures.classify(inline, "RuntimeError: exit code 1. Last log lines:\n" + "\n".join(inline))
    assert f["kind"] == "own_code" and "'App ID'" in f["evidence"] and "rows" not in f["about"]
    in_a_file = ["Traceback (most recent call last):", '  File "/w/train.py", line 40, in build',
                 "    row['messages']", "KeyError: 'messages'"]
    assert failures.classify(in_a_file)["kind"] == "data"  # the training script reading its rows still is data


def test_after_its_command_finished_a_job_is_booked_only_for_the_containers_its_apps_ran():
    """A deployed server held 57 min after its command ended, idle at zero containers: wall time at the quoted
    rate would book far more than Modal billed. Its containers' own time is what is booked."""
    from opentrain.kernel.metering import Meter
    from opentrain.recipes.backends.modal_backend import RATES
    from opentrain.serve.gpus import ModalWatch

    info = {"functions": {"serve": {"summary": {"gpu_config": [{"gpu_type": "L4", "count": 1}]}}}}
    now = time.time()
    rows = [[{"id": "ta-1", "app_id": "ap-1", "app": "mine", "started": now - 300}]]
    w = ModalWatch("job_1", "/tmp/x", meter=Meter(rows=lambda: rows[0], info=lambda a: info))
    w.claimed = ["ap-1"]
    w.meter.add("ap-1")
    w.meter.sample(now=now - 180)  # the container is up: from the start Modal gives it
    rows[0] = []  # it scaled to zero; the app stays deployed for the rest of the hour
    w.meter.sample(now=now)
    rec = {cost.METERED: cost.metered(command._reading(w)),
           cost.ACCRUED: cost.accrued({"usd_per_hour": 9.0, "began": now - 3600}, now, "to its end")}
    usd, kind = cost.booked(rec)
    how = cost.how(rec, kind)
    assert kind == cost.METERED and usd == round(120 * RATES["L4"], 4)  # 2 min of one L4, not 60 at $9/h
    assert "1 container" in how and "L4" in how
