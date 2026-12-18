"""Failed jobs say why and what to change; a smoke run checks the real shape for cents and gates full runs after
two failures; the GPU is picked by cost to finish; a running job going quiet raises one warning each."""

from __future__ import annotations

import math

import pytest

from opentrain.kernel import failures
from opentrain.kernel.jobs import Jobs
from opentrain.kernel.project import Project
from opentrain.recipes import hardware

# ------------------------------------------------------------------ diagnosis


@pytest.mark.parametrize("line,kind", [
    ("torch.OutOfMemoryError: CUDA out of memory. Tried to allocate 2.00 GiB", "oom"),
    ("HTTPError: 401 Unauthorized: invalid api key", "auth"),
    ("ModuleNotFoundError: No module named 'flash_attn'", "import"),
    ("KeyError: 'messages'", "data"),
    ("modal.exception.FunctionTimeoutError: function timed out", "timeout"),
    ("https://x.modal.run/v1 did not come up: connection refused", "cold_start"),
    ("ToolError: refused by the plan: the person removed this step", "refused"),
    ("ConnectionResetError: [Errno 54] connection reset by peer", "infrastructure"),
])
def test_a_failed_jobs_log_names_its_kind_with_the_line_and_a_fix(line, kind):
    f = failures.classify(["step 3/40 loss=1.2", line, ""], None)
    assert f["kind"] == kind and f["evidence"] == line and f["fix"]


def test_the_newest_line_wins_and_out_of_memory_gets_the_ladder():
    f = failures.classify(["KeyError: 'old warning'", "CUDA out of memory"], "RuntimeError: boom")
    assert f["kind"] == "oom"
    assert "device_batch" in f["fix"] and "vllm_memory" in f["fix"] and "next GPU" in f["fix"]
    assert all("max_tokens" not in rung and "shorten" not in rung for rung in failures.OOM_LADDER)
    assert failures.classify(["all quiet"], None)["kind"] == "other"
    assert failures.classify(["connection refused"], None)["kind"] == "infrastructure"  # not a server refusal
    assert "smoke run" not in failures.classify(["403 Forbidden"], None)["fix"]  # a refusal is not retried cheaply
    assert failures.note(None) is None and failures.note(failures.classify(["exit code 137"])).startswith("Failure: oom")


# ------------------------------------------------------------------ smoke gate

def _job(state, created, smoke=False, kind="train", failure=None, passed=None):
    j = {"kind": kind, "state": state, "time": {"created": created}}
    if smoke:
        j["smoke"] = True
        j["smoke_result"] = {"passed": bool(passed)}
    if failure:
        j["failure"] = {"kind": failure}
    return j


def test_two_failed_full_runs_wait_for_a_passing_smoke_run():
    assert failures.smoke_gate([_job("failed", 1, failure="oom")]) is None
    two = [_job("failed", 1, failure="oom"), _job("failed", 2, failure="data")]
    why = failures.smoke_gate(two)
    assert why and "smoke=true" in why and "oom" in why and "data" in why
    assert failures.smoke_gate([*two, _job("failed", 3, smoke=True, passed=False)])  # a failed smoke run is not a pass
    assert failures.smoke_gate([*two, _job("succeeded", 3, smoke=True, passed=True)]) is None
    assert failures.smoke_gate([*two, _job("succeeded", 3)]) is None  # a full run that worked resets it
    refused = [_job("failed", 1, failure="refused"), _job("failed", 2, failure="oom")]
    assert failures.smoke_gate(refused) is None  # a refusal is not a broken run
    assert failures.smoke_gate([_job("failed", 1, kind="eval"), _job("failed", 2, kind="eval")]) is None


def test_smoke_run_measures_speed_and_checks_the_loss():
    clock = failures.track_steps({}, "training: step 1/5", 100.0)
    clock = failures.track_steps({"steps_seen": clock}, "training: step 5/5", 140.0)
    assert failures.seconds_per_step(clock) == 10.0 and clock["total"] == 5
    job = {"steps_seen": clock, "curve": [[0.2, 2.0], [0.6, 1.8], [1.0, 1.7]]}
    r = failures.smoke_result(job, {"state": "succeeded", "gpu": "NVIDIA L40S", "peak_memory_gb": 31.5})
    assert r["passed"] and r["seconds_per_step"] == 10.0 and r["peak_memory_gb"] == 31.5
    assert "passed" in failures.smoke_note(r) and "10.0 s/step" in failures.smoke_note(r)
    bad = failures.smoke_result({"curve": [[0.5, 1.0], [1.0, float("nan")]]}, {"state": "succeeded"})
    assert not bad["passed"] and "did not pass" in failures.smoke_note(bad)


# ------------------------------------------------------------------ quiet failures

def test_a_running_job_going_wrong_without_failing_is_named():
    now = 10_000.0
    base = {"time": {"started": now - 3600}, "moved_at": now - 20 * 60, "estimate_usd": 1.0,
            "curve": [[i / 10, 1.0 + i * 0.1] for i in range(10)]}
    kinds = {w["kind"] for w in failures.warnings(base, {"cost_usd": 2.0, "last_save_at": now - 1900,
                                                         "save_every_s": 600}, now)}
    assert kinds == {"quiet", "loss_rising", "over_estimate_1.5x", "saves_stopped"}
    nan = failures.warnings({"moved_at": now}, {"loss": math.nan}, now)
    assert [w["kind"] for w in nan] == ["loss_nan"]
    assert failures.warnings({"moved_at": now, "curve": [[0, 2.0], [1, 1.0]]}, {"loss": 1.0}, now) == []


# ------------------------------------------------------------------ hardware

def test_the_gpus_are_ordered_by_time_to_finish_and_each_is_priced():
    opts = hardware.options("Qwen/Qwen3.5-4B", "sft", seconds=3 * 3600)
    assert [o["gpu"] for o in opts] and all(o["usd"] > 0 and o["minutes"] > 0 for o in opts)
    by = {o["gpu"]: o for o in opts}
    assert by["H100"]["minutes"] < by["L40S"]["minutes"]  # faster
    assert [o["minutes"] for o in opts] == sorted(o["minutes"] for o in opts)  # soonest first, never cheapest first
    assert hardware.pick(opts) == opts[0]
    # with the person's time: the cheapest GPU that finishes within it; none does: the soonest to finish
    slow = max(opts, key=lambda o: o["minutes"])
    cheapest = min(opts, key=lambda o: (o["usd"], o["minutes"]))
    assert hardware.pick(opts, max_minutes=slow["minutes"]) == cheapest
    assert hardware.pick(opts, max_minutes=1) == opts[0]
    assert hardware.order(opts, max_minutes=slow["minutes"])[0] == cheapest
    line = hardware.preflight(opts)
    assert line.startswith("fastest") and "cheapest" in line and "estimates" in line
    assert hardware.preflight(hardware.options("Qwen/Qwen3.5-4B", "sft", seconds=60)) is None  # short: no choice
    measured = hardware.options("Qwen/Qwen3.5-4B", "sft", seconds=999_999, measured_on="NVIDIA L40S",
                                sec_per_step=2.0, steps=300)
    assert "measured 2.0 s/step on L40S" in measured[0]["basis"]
    assert hardware.gpu_key("NVIDIA H100 80GB HBM3") == "H100" and hardware.gpu_key("A100-SXM4-80GB") == "A100-80GB"


# ------------------------------------------------------------------ through the job service

class _Runner:
    def __init__(self):
        self.said: list[str] = []

    def prompt(self, sid, text, **_kw):
        self.said.append(text)


@pytest.fixture
def jobs(tmp_path, monkeypatch):
    p = Project(tmp_path)
    runner = _Runner()
    p.services["runner"] = runner
    sid = p.store.create("session", {"title": "t"})["id"]
    statuses: list[dict] = []

    class Server:
        def __init__(self, *_a, **_k):
            pass

        def t_train_status(self, _bid):
            return statuses.pop(0)

    monkeypatch.setattr("opentrain.recipes.service.RunService", Server)
    events: list[tuple[str, dict]] = []
    publish = p.store.publish
    monkeypatch.setattr(p.store, "publish", lambda t, d, **k: (events.append((t, d)), publish(t, d, **k))[1])
    j = Jobs(p)
    return p, j, sid, statuses, runner, events


def test_a_failed_training_job_carries_its_diagnosis_to_the_agent(jobs):
    p, j, sid, statuses, runner, _ = jobs
    job = j.track_backend(sid, "b1", "fake", "train", None, 1.0)
    j.append_log(job["id"], "step 2/10 loss=1.1")
    j.append_log(job["id"], "torch.OutOfMemoryError: CUDA out of memory")
    statuses.append({"state": "failed", "detail": "the job died"})
    assert j.refresh(job["id"])
    rec = j.get(job["id"])
    assert rec["failure"]["kind"] == "oom" and "out of memory" in rec["failure"]["evidence"]
    assert "Failure: oom" in runner.said[-1] and "device_batch" in runner.said[-1]


def test_quiet_failures_warn_once_each_and_a_smoke_run_reports_itself(jobs, monkeypatch):
    p, j, sid, statuses, runner, events = jobs
    job = j.track_backend(sid, "b1", "fake", "train", None, 1.0)
    statuses += [{"state": "running", "loss": float("nan"), "detail": "step 1/5"},
                 {"state": "running", "loss": float("nan"), "detail": "step 1/5"}]
    j.refresh(job["id"])
    j.refresh(job["id"])
    warned = [d for t, d in events if t == "job.warning"]
    assert [w["kind"] for w in warned] == ["loss_nan"]  # once, not every poll
    assert any("warning: loss is nan" in ln for ln in j.logs(job["id"]))

    smoke = j.track_backend(sid, "b2", "fake", "smoke run", None, 0.05, smoke=True)
    clock = iter([100.0, 130.0, 131.0, 131.0])
    monkeypatch.setattr("opentrain.kernel.jobs._now", lambda: next(clock))
    statuses += [{"state": "running", "detail": "step 1/5", "loss": 2.0},
                 {"state": "running", "detail": "step 4/5", "loss": 1.8},
                 {"state": "succeeded", "detail": "step 4/5 done", "gpu": "NVIDIA L40S"}]
    j.refresh(smoke["id"])
    j.refresh(smoke["id"])
    assert j.refresh(smoke["id"])
    rec = j.get(smoke["id"])
    assert rec["smoke_result"]["passed"] and rec["smoke_result"]["seconds_per_step"] == 10.0
    assert runner.said[-1].endswith("Smoke run passed: the full run may go ahead (10.0 s/step, loss 2.000 → 1.800).")


# ------------------------------------------------------------------ smoke runs through the plan and the launch

def test_a_smoke_run_keeps_the_shape_and_cuts_only_the_length(tmp_path):
    from opentrain.recipes.service import _smoke_cut

    data = tmp_path / "train.jsonl"
    data.write_text("".join('{"messages": [{"role": "user", "content": "' + "x" * n + '"}]}\n' for n in range(1, 101)))
    out, kw = _smoke_cut(data, {"batch_size": 4, "epochs": 3, "lora_rank": 32})
    rows = out.read_text().splitlines()
    assert len(rows) == 4 * failures.SMOKE_STEPS and kw == {"batch_size": 4, "epochs": 1, "lora_rank": 32}
    assert min(len(r) for r in rows) > max(len(r) for r in data.read_text().splitlines()[:50])  # the longest rows
    same, rl = _smoke_cut(data, {"method": "rl", "extra": {"samples": 8}})
    assert same == data and rl["extra"] == {"samples": 8, "steps": failures.SMOKE_STEPS}


def test_a_smoke_run_takes_its_own_plan_step_never_the_real_runs(tmp_path):
    from opentrain.kernel.plan import approve, require, set_plan

    p = Project(tmp_path)
    sid = p.store.create("session", {"title": "t"})["id"]
    set_plan(p, sid, "sft", [{"kind": "train", "label": "SFT on your sessions", "estimate_usd": 2}])
    approve(p, sid)
    smoke = require(p, sid, "train", smoke=True)
    assert smoke != "s1"  # added, marked, beside the real run's step
    assert require(p, sid, "train") == "s1"
    set_plan(p, sid, "sft", [{"kind": "train", "label": "Smoke run: 5 steps"}, {"kind": "train", "label": "SFT"}])
    approve(p, sid)
    assert require(p, sid, "train", smoke=True) == "s1" and require(p, sid, "train") == "s2"


def test_job_start_refuses_a_full_run_after_two_failures(tmp_path):
    from types import SimpleNamespace

    from opentrain.kernel.tool import ToolError
    from opentrain.kernel.tools.train import _smoke_gate

    p = Project(tmp_path)
    sid = p.store.create("session", {"title": "t"})["id"]
    ctx = SimpleNamespace(project=p, session_id=sid)
    _smoke_gate(ctx)  # nothing failed: fine
    for i in (1, 2):
        p.store.create("job", {"session_id": sid, "kind": "train", "state": "failed", "time": {"created": i},
                               "failure": {"kind": "oom"}})
    with pytest.raises(ToolError, match="smoke=true"):
        _smoke_gate(ctx)
    p.store.create("job", {"session_id": sid, "kind": "train", "state": "succeeded", "smoke": True,
                           "smoke_result": {"passed": True}, "time": {"created": 3}})
    _smoke_gate(ctx)


def test_what_code_deep_in_a_job_says_lands_in_the_job_log(jobs):
    """An eval waiting 25 minutes on a cold start said "waiting for the model" every 30 s to nobody: the job's
    log stayed empty and the agent could not see what it was waiting on."""
    import time as _time

    from opentrain.kernel.progress import carry, say

    p, j, sid, *_ = jobs

    def work(ctx):
        say("waiting for the model to answer (30s so far)")
        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(2) as pool:  # an eval's rows run in a pool
            list(pool.map(carry(lambda i: say(f"server: row {i}")), range(2)))
        return {}

    job = j.start_local(sid, "eval", "eval x", work)
    for _ in range(100):
        if j.get(job["id"])["state"] != "running":
            break
        _time.sleep(0.05)
    text = "\n".join(j.logs(job["id"]))
    assert "waiting for the model" in text and "server: row 0" in text and "server: row 1" in text


def test_a_methods_other_numbers_become_one_series_each_and_a_repeated_reading_is_drawn_once(jobs):
    p, j, sid, statuses, runner, _ = jobs
    job = j.track_backend(sid, "b1", "fake", "train", None, 1.0)
    statuses += [{"state": "running", "progress": 0.1, "loss": 2.0, "metrics": {"val_loss": 2.1, "kl": 0.5}},
                 {"state": "running", "progress": 0.2, "loss": 1.8, "metrics": {"val_loss": 2.1, "kl": 0.4}},
                 {"state": "running", "progress": 0.3, "loss": 1.6, "metrics": {"val_loss": 1.9, "kl": 0.3}}]
    for _ in range(3):
        j.refresh(job["id"])
    series = j.get(job["id"])["series"]
    assert [p[:2] for p in series["kl"]] == [[0.1, 0.5], [0.2, 0.4], [0.3, 0.3]]
    assert [p[:2] for p in series["val_loss"]] == [[0.1, 2.1], [0.3, 1.9]]  # measured now and then: drawn once
