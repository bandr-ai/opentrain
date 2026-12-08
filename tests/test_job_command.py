"""Work in the user's own environment is a run like any other: job_command, attach, and what shell leaves behind."""

from __future__ import annotations

import json
import os
import subprocess
import time


def _call(c, tool, **inp):
    return c.post("/api/outside/call", {"name": tool, "input": inp})


def _job_id(r):
    assert not r["is_error"], r["output"]
    return r["output"].split("job ")[1].split(" ")[0]


def _wait(c, jid, timeout=30):
    return json.loads(_call(c, "job_wait", job_id=jid, timeout=timeout)["output"])


def test_a_command_runs_as_a_job_with_its_log_and_progress(live):
    c = live.client(live.proj)
    jid = _job_id(_call(c, "job_command", title="rollout", command="for i in 1 2 3; do echo \"episode $i/3\"; done",
                        progress_regex=r"episode (\d+)/(\d+)"))
    job = _wait(c, jid)
    assert job["state"] == "succeeded", job
    assert job["progress"] == 1.0
    logs = _call(c, "job_logs", job_id=jid)["output"]
    assert "episode 3/3" in logs


def test_a_failing_command_fails_its_job_with_the_last_lines(live):
    c = live.client(live.proj)
    jid = _job_id(_call(c, "job_command", title="bad", command="echo boom; exit 3"))
    job = _wait(c, jid)
    assert job["state"] == "failed" and "exit code 3" in job["error"] and "boom" in job["error"]


def test_stopping_a_command_job_ends_its_whole_process_group(live):
    c = live.client(live.proj)
    marker = live.proj / "child.pid"
    jid = _job_id(_call(c, "job_command", title="long", command=f"sleep 300 & echo $! > {marker}; wait"))
    for _ in range(50):
        if marker.exists() and marker.read_text().strip():
            break
        time.sleep(0.1)
    child = int(marker.read_text())
    _call(c, "job_stop", job_id=jid)
    job = _wait(c, jid)
    assert job["state"] == "cancelled"
    time.sleep(0.5)
    try:
        os.kill(child, 0)
        alive = True
    except ProcessLookupError:
        alive = False
    assert not alive


def test_a_paid_command_needs_an_approved_plan_step(live):
    c = live.client(live.proj)
    r = _call(c, "job_command", title="grok on 40 tasks", command="true", cost_usd=5)
    assert r["is_error"] and "plan" in r["output"].lower()


def test_attach_follows_a_process_already_running(live):
    c = live.client(live.proj)
    log = live.proj / "outside.log"
    p = subprocess.Popen(["bash", "-c", f"echo started > {log}; sleep 1; echo done >> {log}"], start_new_session=True)
    jid = _job_id(_call(c, "job_command", title="outside run", attach_pid=p.pid, log_path="outside.log"))
    p.wait()
    job = _wait(c, jid)
    assert job["state"] == "succeeded", job
    assert "done" in _call(c, "job_logs", job_id=jid)["output"]


def test_what_shell_leaves_running_becomes_a_job(tmp_path):
    import asyncio
    import threading
    from types import SimpleNamespace

    from opentrain.kernel.jobs import JobContext
    from opentrain.kernel.tools.general import _shell

    class Jobs:
        def __init__(self):
            self.store = SimpleNamespace(update=lambda *a, **k: None)
            self.lines, self.done = [], threading.Event()

        def append_log(self, _id, line):
            self.lines.append(line)

        def logs(self, _id, tail=200):
            return self.lines[-tail:]

        def start_local(self, sid, kind, title, fn, **kw):
            def run():
                self.result = fn(JobContext(self, "job_x"))
                self.done.set()
            threading.Thread(target=run, daemon=True).start()
            return {"id": "job_x"}

    jobs = Jobs()
    project = SimpleNamespace(directory=tmp_path, state=tmp_path / ".opentrain", services={"jobs": jobs})
    ctx = SimpleNamespace(project=project, session_id="s", agent=SimpleNamespace(name="train"),
                          progress=lambda **k: None)
    r = asyncio.run(_shell(ctx, "nohup bash -c 'sleep 1; echo finished' > left.log 2>&1 &"))
    assert "follows them as job job_x" in r.output
    assert jobs.done.wait(20)
    assert "finished" in "\n".join(jobs.lines)
    quick = asyncio.run(_shell(ctx, "echo hi"))
    assert "follows them" not in quick.output


def test_a_worker_left_running_by_the_command_keeps_its_job_open(live):
    c = live.client(live.proj)
    jid = _job_id(_call(c, "job_command", title="launcher", command="(sleep 2; echo worker done) & echo launched"))
    job = _wait(c, jid)
    assert job["state"] == "succeeded"
    assert "worker done" in _call(c, "job_logs", job_id=jid)["output"]


def test_bad_inputs_are_refused_before_anything_is_reserved_or_run(live):
    c = live.client(live.proj)
    r = _call(c, "job_command", title="x", command="true", progress_regex="(unclosed")
    assert r["is_error"] and "progress_regex" in r["output"]
    r = _call(c, "job_command", title="x", command="true", usd_per_hour=3.0)
    assert r["is_error"] and "cost_usd" in r["output"]
    r = _call(c, "job_command", title="x", command="true", log_path=".opentrain/heldout/t1/instruction.md")
    assert r["is_error"] and "sealed" in r["output"]


def test_a_command_still_running_after_a_server_restart_is_followed_again(tmp_path):
    import threading
    from types import SimpleNamespace

    from opentrain.kernel.jobs import JobContext
    from opentrain.kernel.tools.command import resume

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
                self.result = fn(JobContext(self, kw["job_id"]))
                self.done.set()
            threading.Thread(target=run, daemon=True).start()
            return {"id": kw["job_id"]}

    log = tmp_path / "run.log"
    log.write_text("before the restart\n")
    proc = subprocess.Popen(["bash", "-c", f"sleep 1; echo after the restart >> {log}"], start_new_session=True)
    threading.Thread(target=proc.wait, daemon=True).start()  # reaped, as an orphan is after the server is gone
    jobs = Jobs()
    j = {"id": "job_1", "kind": "command", "pid": proc.pid, "log_path": str(log), "title": "rollout",
         "session_id": "s", "workdir": str(tmp_path)}
    assert resume(jobs, j) and jobs.kw["job_id"] == "job_1"  # the same job carries on
    assert jobs.done.wait(15)
    assert "after the restart" in jobs.lines and "before the restart" not in jobs.lines
    assert not resume(jobs, j)  # once it has ended there is nothing to follow: it is marked failed as before


def test_the_real_bill_replaces_the_estimate_when_it_can_be_read(live):
    c = live.client(live.proj)
    bill = live.proj / "bill.txt"
    bill.write_text("spent: $0.42\n")
    jid = _job_id(_call(c, "job_command", title="gateway run", command="echo working",
                        cost_command=f"cat {bill}", cost_source="litellm"))
    job = _wait(c, jid)
    assert job["state"] == "succeeded" and job["cost_usd"] == 0.42  # the biller's figure, not an estimate


def test_a_crash_piped_through_tee_fails_its_job(live):
    """2026-12-08: `python train.py 2>&1 | tee log` crashed, the pipe exited 0, the job said succeeded."""
    c = live.client(live.proj)
    jid = _job_id(_call(c, "job_command", title="piped", command="(echo working; exit 7) | tee out.log"))
    job = _wait(c, jid)
    assert job["state"] == "failed" and "exit code 7" in job["error"]


def test_exit_zero_with_a_crash_at_the_end_of_the_log_fails_its_job(live):
    c = live.client(live.proj)
    script = ("echo step 1/2; echo 'Traceback (most recent call last):'; echo '  File \"x.py\", line 3'; "
              "echo 'RuntimeError: Engine core initialization failed'; exit 0")
    job = _wait(c, _job_id(_call(c, "job_command", title="swallowed", command=script)))
    assert job["state"] == "failed" and "Engine core initialization failed" in job["error"]


def test_job_logs_are_readable_and_lead_with_the_known_fix(live):
    c = live.client(live.proj)
    script = ("printf '\\033[31mred\\033[0m\\n'; echo '╭──── Traceback ────╮'; "
              "echo '│ ❱ 1393 │ wait_for_engine_startup( │'; echo '╰───────────────────╯'; "
              "echo 'RuntimeError: flashinfer sampling_from_probs JIT failed'; exit 1")
    jid = _job_id(_call(c, "job_command", title="noisy", command=script))
    assert _wait(c, jid)["state"] == "failed"
    out = _call(c, "job_logs", job_id=jid)["output"]
    assert "\x1b[" not in out and "╭" not in out and "╰" not in out
    assert "wait_for_engine_startup(" in out and "red" in out
    assert out.startswith("Crash in this log") and "VLLM_USE_FLASHINFER_SAMPLER=0" in out
