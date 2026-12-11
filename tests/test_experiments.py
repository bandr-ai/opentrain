"""Observed stages, verifier evidence, process streaming, and sealed snapshots."""
import json
import sys
import time
from pathlib import Path

import pytest

from opentrain.evals import harbor
from opentrain.kernel import experiments as ex
from opentrain.kernel.progress import observing, reporting


def ev(kind, task="t1", ident="trial1", **extra):
    return {"event": kind, "task": task, "id": ident, "at": time.time(), **extra}


def test_observer_counts_results_independently_of_execution():
    snapshots = []
    observer = ex.Observer(snapshots.append)
    observer({"event": "begin", "tasks": ["t1", "t2", "t3"], "n": 1})
    for task, reward, err in [("t1", 1, None), ("t2", 0, None), ("t3", 0, "ApiError")]:
        observer(ev("start", task, task))
        observer(ev("agent-start", task, task))
        observer(ev("verification-start", task, task))
        observer(ev("end", task, task, reward=reward, error_type=err))
    observer({"event": "settled"})
    m = ex.outcome({"experiment": observer.data, "state": "succeeded"})
    assert (m["passed"], m["failed"], m["ungraded"], m["graded"]) == (1, 1, 1, 2)
    before = observer.data["revision"]
    observer(ev("end", reward=1))  # repeated final event cannot change the verdict
    assert observer.data["revision"] == before
    assert snapshots[0]["attempts"][0]["stage"] == "queued"  # immutable published snapshots


@pytest.mark.parametrize("reward", [None, True, "1", -1, 2, float("inf"), float("nan")])
def test_invalid_reward_never_becomes_a_pass(reward):
    trial = harbor.Trial("t", reward)
    assert not trial.graded and not trial.passed


def test_error_with_positive_reward_is_not_a_pass():
    assert not harbor.Trial("t", 1, error="bad", error_type="ApiError").passed
    assert not harbor.Trial("t", 1, error="timeout", error_type="AgentTimeoutError").passed


def test_out_of_order_duplicates_heartbeat_and_timeout_are_honest():
    observer = ex.Observer(lambda _: None)
    observer({"event": "begin", "tasks": ["t1", "t2"], "n": 1})
    observer(ev("verification-start"))
    progress = observer.data["last_activity"]
    observer(ev("agent-start"))  # cannot regress a stage
    observer({"event": "heartbeat"})
    assert observer.data["last_activity"] == progress
    observer(ev("end", reward=0))
    observer(ev("end", reward=1))
    observer({"event": "settled"})
    assert [a["outcome"] for a in observer.data["attempts"]] == ["failed", "unreported"]


def test_sealed_snapshots_have_no_task_identity_error_or_payload():
    snapshots = []
    observer = ex.Observer(snapshots.append)
    observer({"event": "begin", "tasks": ["secret-task"], "n": 1, "sealed": True})
    observer(ev("start", "secret-task", "secret-task"))
    observer(ev("end", "secret-task", "secret-task", reward=0, error="secret-prompt"))
    text = json.dumps(snapshots)
    assert "secret-prompt" not in text
    assert "secret-task" not in text  # even local evaluator ids are redacted


def test_partial_result_file_is_not_a_verdict(tmp_path):
    folder = tmp_path / "trial"
    folder.mkdir()
    path = folder / "result.json"
    path.write_text('{"task_name":')
    assert harbor.read_job(tmp_path) == []
    path.write_text(json.dumps({"task_name": "t1", "verifier_result": {"rewards": {"reward": 0}}}))
    trial, = harbor.read_job(tmp_path)
    assert trial.graded and not trial.passed


def test_streaming_observations_arrive_before_exit_and_stderr_cannot_block(tmp_path, monkeypatch):
    script = tmp_path / "child.py"
    script.write_text('''import hashlib, hmac, json, os, sys, time
secret = os.environ.pop("OPENTRAIN_EVENT_SECRET")
def emit(record):
 payload = json.dumps(record)
 signature = hmac.new(secret.encode(), payload.encode(), hashlib.sha256).hexdigest()
 print("OPENTRAIN_EVENT " + json.dumps({"payload": payload, "signature": signature}), file=sys.stderr, flush=True)
print("diagnostic", flush=True)
emit({"event":"agent-start", "id":"t", "task":"t1", "at":time.time()})
time.sleep(.3)
for _ in range(200): print("x" * 1000, file=sys.stderr, flush=True)
emit({"event":"end", "id":"t", "task":"t1", "at":time.time(), "reward":0})
''')
    monkeypatch.setattr(harbor, "_stream_command", lambda _: [sys.executable, "-u", str(script)])
    seen, logs = [], []
    start = time.monotonic()
    with observing(lambda event: seen.append((time.monotonic() - start, event))), reporting(logs.append):
        code, _ = harbor._execute([], tmp_path, 5)
    assert code == 0 and logs
    solving = next(t for t, e in seen if e["event"] == "agent-start")
    ended = next(t for t, e in seen if e["event"] == "end")
    assert ended - solving >= .2


def test_sealed_process_diagnostics_never_reach_the_job_log(tmp_path, monkeypatch):
    monkeypatch.setattr(harbor, "_stream_command", lambda _: [sys.executable, "-c", 'print("sealed prompt secret")'])
    logs = []
    with reporting(logs.append):
        code, text = harbor._execute([], tmp_path, 5, sealed=True)
    assert code == 0 and text == "" and logs == []


def test_a_secret_is_redacted_from_the_log_but_a_short_flag_value_is_not(tmp_path, monkeypatch):
    monkeypatch.setattr(harbor, "_stream_command",
                        lambda _: [sys.executable, "-c", 'print("token sk-ant-oat01-abc in run 1 of 1")'])
    logs = []
    with reporting(logs.append):
        _, text = harbor._execute([], tmp_path, 5, secrets_env={"CLAUDE_CODE_OAUTH_TOKEN": "sk-ant-oat01-abc",
                                                                "CLAUDE_FORCE_OAUTH": "1"})
    assert text == "token [redacted] in run 1 of 1" and "sk-ant" not in " ".join(logs)


def test_cancellation_stops_the_streaming_process(tmp_path, monkeypatch):
    from opentrain.kernel.progress import Cancelled

    monkeypatch.setattr(harbor, "_stream_command", lambda _: [sys.executable, "-c", "import time; time.sleep(30)"])
    with reporting(None, lambda: True), pytest.raises(Cancelled):
        harbor._execute([], tmp_path, 10)


def test_live_job_api_exposes_partial_evidence_and_canonical_artifacts(live):
    import threading

    from opentrain.kernel import plan
    from opentrain.kernel.progress import event

    client = live.client(live.proj)
    sid = client.post("/api/session", {"title": "Live evidence"})["id"]
    project = live.hub.project(live.proj)
    draft = plan.set_plan(project, sid, "fixture", [{"kind": "sample_base", "label": "Try tasks"}])
    assert draft["artifact_id"] is None
    approved = client.post(f"/api/session/{sid}/plan/approve", {})
    art = client.get(f"/api/artifacts/{approved['artifact_id']}")
    assert art["kind"] == "canonical_plan" and not art.get("tab")
    ready, release = threading.Event(), threading.Event()

    def work(ctx):
        event({"event": "begin", "tasks": ["a", "b"], "n": 1})
        event(ev("start", "a", "first"))
        event(ev("end", "a", "first", reward=0))
        ready.set()
        assert release.wait(5)
        event(ev("end", "b", "second", reward=0))
        return {"attempts": 2, "passed": 0, "ungraded": 0}

    jobs = project.services["jobs"]
    job = jobs.start_local(sid, "sample", "Fixture experiment", work)
    plan.link(project, sid, approved["steps"][0]["id"], job["id"])
    try:
        assert ready.wait(3)
        partial = client.get(f"/api/job/{job['id']}")
        assert partial["state"] == "running"
        assert ex.counts(partial["experiment"])["failed"] == 1
        rows = client.get(f"/api/session/{sid}/runs")
        assert rows[0]["experiment"] == partial["experiment"]
        assert client.get(f"/api/artifacts/experiment-{job['id'].lower()}")["source"] == f"job:{job['id']}"
    finally:
        release.set()
    deadline = time.monotonic() + 5
    while jobs.get(job["id"])["state"] == "running" and time.monotonic() < deadline:
        time.sleep(.01)
    final = jobs.get(job["id"])
    assert final["state"] == "succeeded"  # execution finished, not model success
    assert ex.outcome(final)["passed"] == 0 and ex.outcome(final)["failed"] == 2
    state = client.get(f"/api/session/{sid}/plan")
    assert "0/2 graded attempts passed" in state["steps"][0]["result"]
    assert state["artifact_id"] == approved["artifact_id"]


def test_metrics_do_not_count_ungraded_attempts_as_model_failures(tmp_path):
    from types import SimpleNamespace

    from opentrain.app.views import metrics
    from opentrain.evals.sample import save_attempt
    from opentrain.kernel.plugs import Attempt

    save_attempt(tmp_path, Attempt("t", "model", True, 1), 0)
    save_attempt(tmp_path, Attempt("t", "model", None, 1, end_reason="model_error"), 1)
    save_attempt(tmp_path, Attempt("t", "model", False, 1), 2)
    row, = metrics(SimpleNamespace(state=tmp_path))["attempts"]
    assert (row["tries"], row["graded"], row["ungraded"], row["pass_rate"]) == (3, 2, 1, .5)


def test_unsigned_diagnostic_cannot_forge_a_pass(tmp_path, monkeypatch):
    payload = json.dumps(ev("end", reward=1))
    monkeypatch.setattr(harbor, "_stream_command", lambda _: [sys.executable, "-c", f"print('OPENTRAIN_EVENT ' + {payload!r})"])
    seen = []
    with observing(seen.append):
        harbor._execute([], tmp_path, 5)
    assert all(e.get("event") != "end" for e in seen)


def test_cancellation_preserves_finalized_trials_even_if_end_event_was_not_read(tmp_path, monkeypatch):
    from opentrain.kernel.progress import Cancelled

    monkeypatch.setattr(harbor.shutil, "which", lambda _: "/usr/bin/tool")
    monkeypatch.setattr(harbor, "materialize", lambda folder, root: root / folder.name)

    def execute(command, *args, **kwargs):
        output = Path(command[command.index("-o") + 1]) / "trials" / "trial"
        output.mkdir(parents=True)
        (output / "result.json").write_text(json.dumps({"id": "done", "task_name": "t1",
                                                       "verifier_result": {"rewards": {"reward": 1}}}))
        raise Cancelled()

    monkeypatch.setattr(harbor, "_execute", execute)
    observer = ex.Observer(lambda _: None)
    with observing(observer), reporting(None, lambda: True), pytest.raises(Cancelled):
        harbor.run([tmp_path / "t1", tmp_path / "t2"], work=tmp_path)
    assert [r["outcome"] for r in observer.data["attempts"]] == ["passed", "cancelled"]


def test_batches_of_an_announced_run_fill_one_list_instead_of_replacing_it():
    observer = ex.Observer(lambda exp: None)
    observer({"event": "begin", "tasks": ["t1", "t2", "t3", "t4"], "n": 1, "outer": True})
    assert ex.counts(observer.data)["queued"] == 4  # every task shows from the start
    observer({"event": "begin", "tasks": ["t1", "t2"], "n": 1})  # the first batch's own Harbor run
    observer(ev("start", "t1", "a"))
    observer(ev("end", "t1", "a", reward=1))
    observer(ev("start", "t2", "b"))
    observer({"event": "settled"})  # the batch settles; t2 was still running when its Harbor run ended
    c = ex.counts(observer.data)
    assert (len(observer.data["attempts"]), c["passed"], c["active"], c["queued"], c["unreported"]) == (4, 1, 1, 2, 0)
    observer({"event": "begin", "tasks": ["t3", "t4"], "n": 1})
    observer(ev("start", "t3", "c"))
    assert ex.counts(observer.data)["passed"] == 1  # the first batch's pass stays listed
    observer({"event": "settled", "outer": True})
    c = ex.counts(observer.data)
    assert (c["passed"], c["queued"], c["unreported"]) == (1, 0, 3) and "ended" in observer.data
    observer({"event": "begin", "tasks": ["t3"], "n": 1})  # after the run ends, a new begin starts afresh
    assert len(observer.data["attempts"]) == 1
