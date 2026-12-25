"""A job's result is true, and the agent learns why it ended: a crash inside a script fails it, a limit it hit
says which limit and how far it got, a person's cancel is a cancel, nothing graded is not a result, and a local
job going quiet or running past its estimate wakes the agent, and money never stops it."""

from __future__ import annotations

import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from opentrain.kernel import experiments, failures, plan
from opentrain.kernel.jobs import Jobs
from opentrain.kernel.project import Project
from opentrain.kernel.tools import command
from opentrain.kernel.tools.command import job_command, unsafe_image

DONE = ("succeeded", "failed", "cancelled")


@pytest.fixture
def env(tmp_path):
    project = Project(tmp_path, state=tmp_path / "state")
    sid = project.create_session()["id"]
    told: list[str] = []
    project.services["runner"] = SimpleNamespace(prompt=lambda s, text, **k: told.append(text))
    jobs = Jobs(project)
    project.services["jobs"] = jobs
    plan.set_plan(project, sid, "x", [{"kind": "command", "label": f"step {i}", "estimate_usd": 5.0}
                                      for i in range(4)])
    plan.approve(project, sid)
    ctx = SimpleNamespace(project=project, session_id=sid, agent=SimpleNamespace(name="train"))
    yield SimpleNamespace(project=project, jobs=jobs, ctx=ctx, told=told, dir=tmp_path)
    jobs.close()


def _run(env, **kw):
    return job_command(env.ctx, **kw).metadata["job_id"]



FAKE_MODAL = 'modal() { echo "modal $* (pretend)"; }; '
"""A shell function named ``modal`` before the command: the line runs ``modal`` as a real launch would, and no
Modal CLI is ever reached."""


def _wait(env, jid, timeout=30.0):
    end = time.time() + timeout
    while time.time() < end:
        j = env.jobs.get(jid)
        if j["state"] in DONE and any(_end_message(t, jid) for t in env.told):
            return j
        time.sleep(0.05)
    raise AssertionError(f"job {jid} did not end: {env.jobs.get(jid)}")


def _end_message(text, jid):
    """The message that says how job ``jid`` ended: not a warning while it ran, nor that its command finished and
    left an app up."""
    return f"Job {jid}" in text and "still running" not in text and "): its command finished" not in text


def _ended(env, jid):
    return next(t for t in env.told if _end_message(t, jid))


# ------------------------------------------------------------------ a crash inside a script

def test_a_crash_inside_a_script_piped_through_tail_fails_the_job(env):
    # `| tail -2` keeps the last frame and the exception, not the "Traceback" header
    (env.dir / "run.sh").write_text("echo setup\npython3 -c \"raise ValueError('bad shape')\" 2>&1 | tail -2\n")
    jid = _run(env, title="script", command="bash run.sh")
    j = _wait(env, jid)
    assert j["state"] == "failed", j
    assert "ValueError: bad shape" in j["error"]


def test_a_traceback_cut_to_its_tail_still_counts_as_a_crash():
    frames = ['  File "/root/train.py", line 88, in <module>', "    main()", "ValueError: bad shape"]
    assert failures.crash_in_log(["step 1/10", *frames]) == "ValueError: bad shape"
    assert failures.crash_in_log(["step 3", "torch.OutOfMemoryError: CUDA out of memory"]).startswith("torch.Out")
    assert "Killed" in failures.crash_in_log(["run.sh: line 2: 4242 Killed                  python train.py"])
    assert failures.crash_in_log(["loading", "Killed"]) == "Killed"
    # a normal log is not a crash
    assert failures.crash_in_log(["epoch 3", "MeanSquaredError: 0.12"]) is None
    assert failures.crash_in_log(["ValueError: retried", *(f"step {i}" for i in range(5)), "done"]) is None
    assert failures.crash_in_log(["Training complete. Error: 0.1"]) is None


IGNORED_AT_SHUTDOWN = [
    "Exception ignored in: <function _MultiProcessingDataLoaderIter.__del__ at 0x7f2a1c3b5e40>",
    "Traceback (most recent call last):",
    '  File "/usr/lib/python3.11/site-packages/torch/utils/data/dataloader.py", line 1479, in __del__',
    "    self._shutdown_workers()",
    "AttributeError: '_MultiProcessingDataLoaderIter' object has no attribute '_workers_status'",
]


def test_an_error_python_printed_and_ignored_at_shutdown_is_not_a_crash():
    assert failures.crash_in_log(["step 100/100", "saved adapter to out/", *IGNORED_AT_SHUTDOWN]) is None
    atexit = ["Error in atexit._run_exitfuncs:", "Traceback (most recent call last):",
              '  File "/x/wandb/sdk/wandb_run.py", line 2310, in _atexit_cleanup', "    self._on_finish()",
              "ValueError: I/O operation on closed file", "During handling of the above exception, another "
              "exception occurred:", "Traceback (most recent call last):", '  File "/x/a.py", line 1, in f',
              "OSError: broken pipe"]
    assert failures.crash_in_log(["done", *atexit]) is None
    assert failures.crash_in_log(["done", "Exception ignored in: <object repr() failed>",
                                  "TypeError: 'NoneType' object is not callable"]) is None
    # a real crash still fails, before or after the ignored one
    crash = ["Traceback (most recent call last):", '  File "/root/train.py", line 88, in <module>', "    main()",
             "ValueError: bad shape"]
    assert failures.crash_in_log(["step 3", *crash, *IGNORED_AT_SHUTDOWN]) == "ValueError: bad shape"
    assert failures.crash_in_log(["step 3", *IGNORED_AT_SHUTDOWN, *crash]) == "ValueError: bad shape"


def test_a_running_command_stops_at_the_persons_limit_and_says_so(env, monkeypatch):
    """The limit only kept new work from starting: a running job metered past it went on to its end."""
    from opentrain.kernel.spend import set_limit
    from opentrain.kernel.tools.train import _server

    monkeypatch.setattr(command, "read_cost", lambda c, cwd: 4.0)
    set_limit(env.project.state, _server(env.ctx).run.run_id, 3.0)
    jid = _run(env, title="pricey", command="sleep 20", cost_usd=1.0, expected_minutes=1, cost_command="echo 4",
               cancel_command="touch stopped")
    j = _wait(env, jid, timeout=20)
    assert j["state"] == "failed" and "$3.00 spend limit the person set" in j["error"], j
    assert (env.dir / "stopped").exists()  # what it started on the provider is stopped too


def test_a_run_that_exits_0_with_an_ignored_shutdown_error_succeeds(env):
    script = env.dir / "noise.txt"
    script.write_text("\n".join(["step 10/10", *IGNORED_AT_SHUTDOWN]) + "\n")
    jid = _run(env, title="train", command=f"cat {script}")
    assert _wait(env, jid)["state"] == "succeeded"


# ------------------------------------------------------------------ why it failed

def test_a_step_counter_is_not_an_http_status_and_a_crash_beats_a_later_line():
    f = failures.classify(["RuntimeError: flashinfer sampling_from_probs JIT failed", "step 401/500 loss 0.3"])
    assert f["kind"] == "flashinfer" and "flashinfer" in f["evidence"]
    assert failures.classify(["torch.OutOfMemoryError: CUDA out of memory", "Saving checkpoint at step 503"])[
        "kind"] == "oom"
    assert failures.classify(["step 401/500", "checkpoint at step 503"])["kind"] == "unknown"
    assert failures.classify(["HTTP Error 401: Unauthorized"])["kind"] == "auth"
    assert failures.classify(["status code 403"])["kind"] == "auth"
    assert failures.classify(["503 Server Error: Service Unavailable for url"])["kind"] == "infrastructure"
    assert failures.classify(["HTTP/1.1 502"])["kind"] == "infrastructure"
    # without a decisive kind the newest line still wins
    assert failures.classify(["KeyError: 'x'", "connection reset by peer"])["kind"] == "connection"


def test_a_flashinfer_crash_names_the_image_env_to_add():
    f = failures.classify(["flashinfer JIT compile failed"])
    assert ".env({'VLLM_USE_FLASHINFER_SAMPLER': '0'" in f["about"]


def test_the_wake_message_puts_cause_and_fix_before_the_log_tail(env):
    jid = _run(env, title="bad", command="echo 'torch.OutOfMemoryError: CUDA out of memory'; "
                                         "for i in 1 2 3; do echo noise $i; done; exit 3")
    _wait(env, jid)
    msg = _ended(env, jid)
    assert msg.index("Failure: oom") < msg.index("noise 3")
    assert msg.index("Error: exit code 3") < msg.index("Failure: oom")


# ------------------------------------------------------------------ limits: timeout, cancel; never money

def test_a_long_run_is_named_by_the_highest_multiple_of_its_expected_time():
    assert failures.over_time(10, 9 * 60) == [] and failures.over_time(None, 10_000) == []
    assert failures.over_time(10, 11 * 60)[0]["kind"] == "over_time_1x"
    got = failures.over_time(10, 45 * 60)[0]
    assert got["kind"] == "over_time_4x" and "keeps running" in got["text"] and "until they say stop" in got["text"]


def test_a_paid_job_past_its_expected_time_warns_and_runs_to_the_end(env):
    jid = _run(env, title="sft", command="sleep 2; echo done", cost_usd=0.05, expected_minutes=0.01)
    j = _wait(env, jid)
    assert j["state"] == "succeeded", j  # never stopped for running long
    assert any(k.startswith("over_time_") for k in j["warned"])
    assert any("past" in t and "expected" in t and "until they say stop" in t for t in env.told)


def test_alerts_keep_coming_every_doubling_so_a_job_that_keeps_billing_is_never_silent():
    kinds = [failures.over_estimate(1.0, c)[0]["kind"] for c in (1.6, 3.1, 6.1, 12.5, 25.0)]
    assert kinds == ["over_estimate_1.5x", "over_estimate_3x", "over_estimate_6x", "over_estimate_12x",
                     "over_estimate_24x"]
    assert [failures.over_time(10, m * 60)[0]["kind"] for m in (11, 21, 41, 81)] == [
        "over_time_1x", "over_time_2x", "over_time_4x", "over_time_8x"]


def test_reruns_of_a_planned_step_are_counted_together_against_what_was_approved(env):
    project, sid = env.project, env.ctx.session_id
    plan.set_plan(project, sid, "own-model", [{"kind": "command", "label": "Train", "estimate_usd": 20.0}])
    plan.approve(project, sid)
    for i, cost in enumerate((25.0, 30.0)):  # the first run and one rerun, each a bit over on its own
        step = plan.require(project, sid, "command")
        j = project.store.create("job", {"session_id": sid, "kind": "command", "title": f"t{i}",
                                         "state": "succeeded" if i == 0 else "running", "cost_usd": cost})
        plan.link(project, sid, step, j["id"])
    rerun = project.store.get("job", j["id"])
    assert rerun["plan_estimate_usd"] == 20.0 and rerun["plan_prior_usd"] == 25.0 and rerun["plan_runs"] == 2
    got = failures.overruns(rerun, 30.0)  # $55 over two runs against the $20 approved
    assert [w["kind"] for w in got] == ["plan_step_over_1.5x"] and "$55.00 over 2 runs" in got[0]["text"]
    first = plan.show(project, sid)["steps"][0]
    assert first["runs_cost_usd"] == 55.0 and first["runs"] == 2 and first["estimate_usd"] == 20.0


def test_an_overrun_is_named_by_the_highest_multiple_passed():
    assert failures.over_estimate(2.0, 2.9) == []  # inside 1.5x: no alarm
    assert failures.over_estimate(2.0, 3.1)[0]["kind"] == "over_estimate_1.5x"
    got = failures.over_estimate(2.0, 6.5)[0]
    assert got["kind"] == "over_estimate_3x" and "$6.50" in got["text"] and "keeps running" in got["text"]
    assert failures.over_estimate(None, 100.0) == [] and failures.over_estimate(0, 100.0) == []


def test_an_alert_says_where_a_run_under_the_persons_limit_stops():
    free = failures.over_estimate(2.0, 6.5)[0]["text"]
    assert "keeps running." in free and "limit" not in free  # no limit: only the person stops it
    # a training run under the person's limit goes past its own estimate, up to what the chat had left
    status = {"cost_usd": 6.5, "spend_limit_usd": 12.0}
    job = {"estimate_usd": 2.0, "backend_job": "b", "estimate_minutes": 10, "time": {"started": 0.0}}
    said = {w["kind"]: w["text"] for w in failures.warnings(job, status, now=45 * 60)}
    for kind in ("over_estimate_3x", "over_time_4x"):
        assert "keeps running" in said[kind] and "reaches the person's spend limit" in said[kind]
        assert "at most the $12.00 this chat had left" in said[kind]
    assert "until they say stop or it reaches that limit" in said["over_time_4x"]


def test_a_metered_job_past_its_estimate_warns_and_runs_to_the_end(env):
    # 10 cents a second; estimate $0.05: it passes 1.5x and 3x of it and is never stopped for money
    jid = _run(env, title="sft", command="for i in $(seq 1 30); do echo step $i/30; sleep 0.1; done",
               cost_usd=0.05, usd_per_hour=360, progress_regex=r"step (\d+)/(\d+)")
    j = _wait(env, jid)
    assert j["state"] == "succeeded", j
    assert j["cost_usd"] > 0.15  # what it ran, well past the estimate, and it was never stopped for it
    # it ended before the meter's next look: not reported as "still running" after it had stopped
    assert not any("keeps running" in t for t in env.told)


def test_a_timeout_fails_the_job_saying_so(env):
    jid = _run(env, title="long", command="sleep 30", timeout_minutes=0.02)
    j = _wait(env, jid)
    assert j["state"] == "failed" and j["error"].startswith("stopped at its timeout (0.02 min)")
    assert j["failure"]["kind"] == "timeout"


def test_detached_work_at_its_timeout_fails_and_runs_its_stop(env):
    stopped = env.dir / "stopped"
    jid = _run(env, title="deploy", command=FAKE_MODAL + "modal deploy app.py", cost_usd=0.5, expected_minutes=30,
               timeout_minutes=0.02, cancel_command=f"touch {stopped}")
    j = _wait(env, jid)
    assert j["state"] == "failed" and "stopped at its timeout" in j["error"], j
    assert stopped.exists()
    assert "Exit code 0" not in _ended(env, jid)


def test_a_persons_cancel_of_detached_work_is_a_cancel(env):
    stopped = env.dir / "stopped"
    jid = _run(env, title="deploy", command=FAKE_MODAL + "modal deploy app.py", cost_usd=0.5, expected_minutes=30,
               timeout_minutes=5, cancel_command=f"touch {stopped}")
    for _ in range(100):
        if any("keeps running" in ln for ln in env.jobs.logs(jid)):
            break
        time.sleep(0.05)
    env.jobs.cancel(jid)
    j = _wait(env, jid)
    assert j["state"] == "cancelled" and j["error"] == "cancelled by the person", j
    assert stopped.exists()


def test_detached_work_that_stops_on_the_provider_ends_the_job_without_claiming_success(env, monkeypatch):
    looks: list[str] = []

    def fake(cmd, lines, started=()):
        looks.append(cmd)
        return ("ap-abc123", "stopped") if len(looks) > 1 else ("ap-abc123", "ephemeral (detached)")

    monkeypatch.setattr(command, "remote_state", fake)
    monkeypatch.setattr(command, "REMOTE_POLL", 0.05)
    stopped = env.dir / "stopped"
    jid = _run(env, title="detached",
               command=FAKE_MODAL + "modal run --detach app.py; echo 'View run at .../ap-abc123'",
               cost_usd=0.5, expected_minutes=30, timeout_minutes=5, cancel_command=f"touch {stopped}")
    j = _wait(env, jid)
    assert j["state"] == "succeeded"
    assert j["result"]["remote"] == {"app": "ap-abc123", "state": "stopped", "verified": False}
    msg = _ended(env, jid)
    assert "Exit code 0" not in msg and "modal app logs ap-abc123" in msg and "unverified" in msg
    assert not stopped.exists()  # it stopped by itself: nothing to stop
    step = next(s for s in plan.show(env.project, env.ctx.session_id)["steps"] if s.get("job_id") == jid)
    assert step["verified"] is False  # it ended; whether it worked was not seen, so it is not a step done well
    assert "says where its own output is" in step["check"]
    from opentrain.kernel.turn_state import turn_state

    assert "0 of 4 steps done (1 more ended unverified)" in turn_state(env.project, env.ctx.session_id)


def test_a_plan_whose_last_step_ended_unverified_is_not_finished(monkeypatch):
    from opentrain.kernel.loop import Runner

    shown = {"approved": True, "steps": [{"id": "s1", "state": "succeeded"},
                                         {"id": "s2", "state": "succeeded", "verified": False}]}
    monkeypatch.setattr(plan, "show", lambda project, sid: shown)
    runner = SimpleNamespace(project=SimpleNamespace(services={}), _working=lambda sid: [])
    assert Runner._plan_done(runner, "ses") is False  # its output needs a look first
    shown["steps"][1].pop("verified")
    assert Runner._plan_done(runner, "ses") is True


def _modal_lists(monkeypatch, rows):
    """`modal app list --json` as modal>=1.6 prints it: snake_case keys, "stopping..." with its dots."""
    import json

    from opentrain.serve import gpus

    out = json.dumps(rows)
    monkeypatch.setattr(gpus, "_modal_apps", lambda *a: json.loads(out))


def _app(app_id, name, state):
    return {"app_id": app_id, "description": name, "state": state, "tasks": "0",
            "created_at": "2026-12-18 10:00:00+00:00", "stopped_at": None}


def test_remote_state_reads_modal_app_list(monkeypatch):
    _modal_lists(monkeypatch, [_app("ap-abc123", "trainer", "stopped"), _app("ap-zzz999", "other", "deployed")])
    cmd = "modal run --detach app.py"
    assert command.remote_state(cmd, ["View run at https://modal.com/apps/me/main/ap-abc123"]) == (
        "ap-abc123", "stopped")
    assert command.remote_state(cmd, ["nothing printed"]) is None
    assert command.remote_state("sky launch x.yaml", ["ap-abc123"]) is None
    assert command.remote_state("modal deploy app.py", ["View Deployment: https://modal.com/apps/me/main/deployed/other"]
                                ) == ("ap-zzz999", "deployed")


def test_detached_work_has_stopped_only_when_every_app_it_started_has(monkeypatch):
    cmd = "modal run --detach app.py"
    printed = ["View run at https://modal.com/apps/me/main/ap-abc123"]
    _modal_lists(monkeypatch, [_app("ap-abc123", "trainer", "stopping..."), _app("ap-def456", "worker", "ephemeral")])
    assert command.remote_state(cmd, printed) == ("ap-abc123", "stopped")
    assert command.remote_state(cmd, printed, ["ap-def456"]) == ("ap-def456", "ephemeral")  # its watch saw it start
    _modal_lists(monkeypatch, [_app("ap-abc123", "trainer", "stopped"), _app("ap-def456", "worker", "stopped")])
    assert command.remote_state(cmd, printed, ["ap-def456"]) == ("ap-abc123, ap-def456", "stopped")


def test_detached_work_that_stopped_while_the_server_was_down_ends_on_resume(tmp_path, monkeypatch):
    from test_spend_truth import _fake_jobs

    monkeypatch.setattr(command, "remote_state", lambda cmd, lines, started=(): ("ap-abc123", "stopped"))
    jobs = _fake_jobs(tmp_path)
    j = {"id": "job_3", "kind": "command", "pid": 999_999, "title": "detached", "session_id": "s",
         "workdir": str(tmp_path), "command": "modal run --detach app.py", "cancel_command": "touch stopped"}
    assert command.resume(jobs, j)
    assert jobs.done.wait(15)
    assert jobs.result["remote"] == {"app": "ap-abc123", "state": "stopped", "verified": False}
    assert not (tmp_path / "stopped").exists()  # it stopped on its own: nothing to stop


def test_a_command_job_claims_the_modal_app_its_output_names_while_another_job_runs(env, monkeypatch):
    from opentrain.serve import gpus

    calls: list[int] = []
    apps = [_app("ap-mine01", "my-run", "ephemeral (detached)"), _app("ap-theirs", "their-run", "ephemeral")]
    monkeypatch.setattr(gpus, "_modal_apps", lambda *a: [] if not calls.append(1) and len(calls) <= 2 else apps)
    other = gpus.ModalWatch("job_other", str(env.project.state)).start()  # another job running at the same time
    jid = _run(env, title="launch", command="echo 'View run at https://modal.com/apps/me/main/ap-mine01'")
    assert _wait(env, jid)["state"] == "succeeded"
    assert env.project.store.get("job", jid)["modal_apps"] == ["ap-mine01"]  # not the other job's app
    other.finish()


def test_a_fixed_paid_job_says_its_cost_is_an_estimate(env):
    jid = _run(env, title="eval harness", command="echo ok", cost_usd=0.3, timeout_minutes=5)
    _wait(env, jid)
    assert "Cost: $0.30 (quote: its quote (no rate to measure it by))" in _ended(env, jid)


def test_a_fixed_paid_job_naming_its_biller_stays_an_estimate_for_the_time_it_ran(env):
    """The agent passes cost_source as who bills it; that made a fixed estimate look billed, so the bill never
    replaced it and the whole estimate was counted even for a job that failed in two minutes of forty."""
    from opentrain.kernel.spend import Ledger

    jid = _run(env, title="prep", command="echo ok; exit 1", cost_usd=0.4, expected_minutes=40, cost_source="modal")
    j = _wait(env, jid)
    assert j["state"] == "failed" and j["cost_source"] == "accrued" and j["provider"] == "modal"
    assert 0 < j["cost_usd"] < 0.01 and Ledger(env.project.state).committed() == pytest.approx(j["cost_usd"])
    assert "the rate its $0.4 quote for 40 min implies" in _ended(env, jid)


# ------------------------------------------------------------------ nothing graded

def test_a_sample_where_nothing_was_graded_fails_with_how_attempts_ended(env):
    r = {"teacher": "base", "attempts": 3, "passed": 0, "ungraded": 3, "ended": {"verifier_error": 3}}
    job = env.jobs.start_local(env.ctx.session_id, "sample", "sample base x3", lambda job: r)
    j = _wait(env, job["id"])
    assert j["state"] == "failed" and j["error"].startswith("nothing was graded"), j
    assert "3 verifier_error" in j["error"] and j["failure"]["kind"] == "ungraded"
    assert "0/0" not in _ended(env, job["id"])


def test_an_eval_counts_its_errored_rows_as_ungraded():
    m = experiments.outcome({"kind": "eval", "result": {"rows": 4, "graded": 0, "passed": 0, "errors": 4}})
    assert m["graded"] == 0 and m["ungraded"] == 4 and m["expected"] == 4
    assert experiments.nothing_graded({"kind": "eval", "result": {"rows": 4, "graded": 0, "passed": 0,
                                                                  "errors": 4}})
    ok = {"kind": "eval", "result": {"tasks": 3, "passed": 1, "ungraded": 1}}
    assert experiments.outcome(ok)["expected"] == 4 and experiments.nothing_graded(ok) is None


# ------------------------------------------------------------------ local jobs warn too

def test_a_quiet_local_job_wakes_the_agent_once_with_its_log_tail(env, monkeypatch):
    monkeypatch.setattr(failures, "QUIET_MINUTES", 0.02)  # 1.2 s: long enough that the first line is logged first
    env.jobs.watch_every = 0.1
    jid = _run(env, title="rollout", command="echo 'loading the env'; sleep 3")
    _wait(env, jid)
    warned = [t for t in env.told if "still running" in t]
    assert len(warned) == 1 and "no new step" in warned[0] and "loading the env" in warned[0]


def test_a_nan_loss_in_a_local_jobs_log_is_named(env):
    env.jobs.watch_every = 0.1
    jid = _run(env, title="train", command="echo 'step 1 loss=nan'; sleep 1")
    j = _wait(env, jid)
    assert "loss_nan" in j["warned"]


# ------------------------------------------------------------------ known crashes off by default

def test_a_command_runs_with_the_known_crashes_turned_off(env):
    jid = _run(env, title="env", command="echo flashinfer=$VLLM_USE_FLASHINFER_SAMPLER kernels=$USE_HUB_KERNELS")
    _wait(env, jid)
    assert "flashinfer=0 kernels=0" in env.jobs.logs(jid)


def test_a_modal_app_without_the_safe_env_is_named_at_launch(tmp_path):
    (tmp_path / "app.py").write_text("import modal\nimage = modal.Image.debian_slim().pip_install('vllm')\n")
    note = unsafe_image("modal run --detach app.py::main", tmp_path)
    assert note and failures.SAFE_ENV_CODE in note
    (tmp_path / "safe.py").write_text("import modal\nimage = modal.Image.debian_slim().pip_install('vllm')"
                                      f"{failures.SAFE_ENV_CODE}\n")
    assert unsafe_image("modal run safe.py", tmp_path) is None
    assert unsafe_image("python train.py", tmp_path) is None


def test_the_safe_env_matches_opentrains_own_images():
    src = Path(__file__).parents[1] / "src/opentrain/recipes/backends"
    for f in ("opentrain_modal.py", "runpod_backend.py"):
        text = (src / f).read_text()
        for k, v in failures.SAFE_ENV.items():
            assert f'"{k}": "{v}"' in text, (f, k)


def test_a_progress_bar_redrawn_in_place_keeps_the_job_from_looking_quiet(env):
    """A bar that rewrites one line (``\\r``, no new line) gives no whole log line for minutes: the job is still
    moving, and is not warned about as quiet."""
    bar = "import sys, time\nfor i in range(25):\n    sys.stdout.write(f'\\r{i}/25'); sys.stdout.flush(); time.sleep(0.1)\n"
    (env.dir / "bar.py").write_text(bar)
    jid = _run(env, title="bar", command="python3 bar.py")
    t0, seen = time.time(), []
    while env.jobs.get(jid)["state"] == "running" and time.time() - t0 < 20:
        if jid in env.jobs.moved:
            seen.append(env.jobs.moved[jid] - t0)
        time.sleep(0.2)
    assert seen and max(seen) > 1.5  # touched while the bar ran, though no new line came until the end
    j = _wait(env, jid)
    assert j["state"] == "succeeded" and any("24/25" in ln for ln in env.jobs.logs(jid))


def test_a_file_the_job_writes_counts_as_moving(tmp_path, monkeypatch):
    from opentrain.kernel.tools import command

    monkeypatch.setattr(command, "WROTE_EVERY", 0.0)
    touched, noted = [], {}
    job = SimpleNamespace(touch=lambda: touched.append(1), note=lambda **f: noted.update(f))
    out = tmp_path / "out"
    out.mkdir()
    looks = command._outputs(job, None, out)
    looks.check()  # the first look only sets where it stands
    assert not touched and noted["outputs_seen"]["files"] == 0
    (out / "ckpt").mkdir()
    (out / "ckpt" / "adapter.bin").write_bytes(b"x")
    looks.check()
    looks.check()
    assert len(touched) == 1 and noted["outputs_seen"]["newest"] == "ckpt/adapter.bin"


@pytest.mark.parametrize("breaks", ["classify", "summarize"])
def test_a_job_whose_ending_cannot_be_read_still_ends_and_wakes_its_chat(env, monkeypatch, breaks):
    """An error while reading what a job showed left it running forever, or ended with the chat never told."""
    def boom(*a, **k):
        raise RuntimeError("broken evidence")

    def work(job):
        if breaks == "classify":
            raise ValueError("the work failed")
        return {"ok": True}

    if breaks == "classify":
        monkeypatch.setattr("opentrain.kernel.jobs.classify", boom)
    job = env.jobs.start_local(env.ctx.session_id, "command", "x", work, summarize=boom)
    assert _wait(env, job["id"])["state"] == ("failed" if breaks == "classify" else "succeeded")
