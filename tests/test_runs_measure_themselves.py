"""Every run measures itself, the same way for any model, method and trainer: the batch it was asked for is the
batch it trains with, its pace and time left are said to the agent once they are known, against what it was
quoted, with how much of the GPU and its memory it uses and what the libraries said at start. Nothing here
names a model or a task: the numbers do the work."""

from __future__ import annotations

import logging
import warnings
from pathlib import Path

import pytest

from opentrain.kernel import failures
from opentrain.kernel.jobs import Jobs
from opentrain.kernel.project import Project
from opentrain.recipes import hardware
from opentrain.recipes.backends import runtime
from opentrain.recipes.models import active_b

SRC = Path(__file__).parents[1] / "src" / "opentrain"

# ------------------------------------------------------------------ asked, resolved


@pytest.mark.parametrize("effective,asked,db,acc", [
    (8, None, 1, 8), (8, 4, 4, 2), (8, 3, 2, 4), (8, 5, 4, 2), (8, 16, 8, 1), (6, 4, 3, 2), (1, 4, 1, 1)])
def test_the_effective_batch_is_what_was_asked_and_only_the_micro_batch_moves(effective, asked, db, acc):
    r = runtime.resolve_batch(effective, asked)
    assert (r["device_batch"], r["accumulation"], r["effective"]) == (db, acc, effective)
    assert bool(r["note"]) == (asked is not None and asked != db)  # a change is said, never silent


def test_auto_is_measured_later_and_a_split_over_devices_that_cannot_be_even_is_said():
    auto = runtime.resolve_batch(8, "auto")
    assert auto["auto"] and auto["asked"] == "auto" and auto["device_batch"] == 1 and not auto["note"]
    assert runtime.resolve_batch(8, 2, devices=2)["effective"] == 8
    odd = runtime.resolve_batch(7, None, devices=2)
    assert odd["effective"] == 6 and "does not split evenly" in odd["note"]


def test_every_sft_path_resolves_the_batch_the_same_way():
    # the old paths floored ``batch_size // device_batch`` with different defaults (1, 4, a hardcoded 1)
    for f in ("recipes/backends/opentrain_modal.py", "recipes/frameworks/runners/trl_run.py",
              "recipes/backends/local.py"):
        text = (SRC / f).read_text()
        assert "resolve_batch(" in text and '// int(extra.get("device_batch"' not in text, f
        assert '.get("device_batch", 4)' not in text and '.get("device_batch", 1)' not in text, f
    assert "runtime.py" in (SRC / "recipes/frameworks/remote.py").read_text()  # shipped next to every runner


# ------------------------------------------------------------------ the run's own record

def test_the_runtime_record_folds_the_workers_events():
    rt: dict = {}
    rt = runtime.fold(rt, {"event": "started", "gpu": "NVIDIA A100-SXM4-80GB", "versions": {"torch": "x"},
                           "memory_gb": 79.3}, gpu="A100-80GB", usd_per_hour=2.72)
    rt = runtime.fold(rt, {"event": "settings", "settings": {"device_batch": 2, "accumulation": 4}})
    for text in ("lib: slow path", "lib: slow path", "other: note"):
        rt = runtime.fold(rt, {"event": "notice", "text": text})
    for n in range(1, 30):
        rt = runtime.fold(rt, {"event": "step", "step": n, "total": 100, "seconds": 300 + n * 4.0,
                               "tokens": n * 500, "peak_memory_gb": 20 + (n % 3)})
    assert rt["device"].startswith("NVIDIA A100") and rt["usd_per_hour"] == 2.72
    assert rt["settings"]["device_batch"] == 2 and rt["notices"] == ["lib: slow path", "other: note"]
    assert rt["clock"]["first"][1] == 1 and rt["clock"]["last"][1] == 29 and len(rt["clock"]["recent"]) == 12
    assert rt["peak_memory_gb"] == 22 and rt["clock"]["total"] == 100


# ------------------------------------------------------------------ the general signal

def test_gpu_use_reads_the_same_for_any_model_from_three_numbers():
    # 6 x N x tokens/s over the GPU's peak: a 4B LoRA at 150 tokens/s on an A100 uses about 1% of it
    u = hardware.utilization(4, 150, "NVIDIA A100-SXM4-80GB")
    assert u == pytest.approx(0.0115, abs=0.001)
    assert hardware.utilization(70, 900, "H100") == pytest.approx(0.38, abs=0.01)
    assert hardware.utilization(4, 150, "some-unknown-accelerator") is None
    assert hardware.utilization(None, 150, "H100") is None
    # a mixture of experts costs its active parameters per token, not its total
    assert active_b("Qwen/Qwen3-30B-A3B") == 3 and active_b("org/Dense-8B") == 8


def _running(steps: int, sps: float = 4.47, total: int = 1080, tokens: int = 520, model="Qwen/Qwen3.5-4B",
             quoted: float | None = 8.0, started: float = 0.0, load_s: float = 315.0) -> dict:
    rt: dict = runtime.fold({}, {"event": "started", "gpu": "NVIDIA A100-SXM4-80GB", "memory_gb": 79.3},
                            gpu="A100-80GB", usd_per_hour=2.72)
    for n in range(1, steps + 1):
        rt = runtime.fold(rt, {"event": "step", "step": n, "total": total, "seconds": load_s + (n - 1) * sps,
                               "tokens": n * tokens, "peak_memory_gb": 31.0})
    return {"kind": "train", "backend_job": "b1", "base_model": model, "estimate_minutes": quoted,
            "time": {"started": started}, "runtime": rt}


def test_a_forecast_waits_for_a_real_pace_then_says_time_money_and_gpu_use():
    assert failures.forecast(_running(5), failures.observe(_running(5)), now=340) == []  # warm-up is not a pace
    job = _running(20)  # the pilot's Countdown run at step 20: 6.5 minutes in
    now = 393.0
    seen = failures.observe(job, now)
    assert seen["seconds_per_step"] == pytest.approx(4.47) and seen["tokens_per_s"] == pytest.approx(116, abs=1)
    assert seen["seconds_left"] == pytest.approx(1060 * 4.47, rel=0.01) and seen["usd_left"] == pytest.approx(3.58, abs=0.05)
    (w,) = failures.forecast(job, seen, now)
    t = w["text"]
    assert "1,060 of 1,080 steps left" in t and "79 min more" in t and "against 8 min quoted" in t
    assert "of the NVIDIA A100-SXM4-80GB's peak compute" in t and "peak memory 31 of 79.3 GB" in t
    assert "job_stop with keep=true" in t
    assert "Qwen" not in t and "countdown" not in t.lower()  # nothing about the model is guessed


def test_the_same_forecast_is_said_once_and_again_only_when_the_projection_moves():
    job = _running(20)
    first = failures.forecast(job, failures.observe(job, 393), 393)[0]["kind"]
    later = _running(40)
    assert failures.forecast(later, failures.observe(later, 482), 482)[0]["kind"] == first  # deduped by kind
    slower = _running(40, sps=9.0)  # the pace halved: the projection moved past another 1.5x
    assert failures.forecast(slower, failures.observe(slower, 700), 700)[0]["kind"] != first


def test_any_model_size_gets_the_same_mechanism():
    for model, sps, tokens in (("org/Tiny-1B", 0.4, 4000), ("Qwen/Qwen3-30B-A3B", 2.0, 8000),
                               ("org/Big-70B", 12.0, 9000)):
        job = _running(30, sps=sps, tokens=tokens, model=model, quoted=None)
        (w,) = failures.forecast(job, failures.observe(job, 400 + 30 * sps), 400 + 30 * sps)
        assert "steps left" in w["text"] and "peak compute" in w["text"] and "quoted" not in w["text"]


def test_a_native_trainers_job_gets_the_time_alert_a_command_has():
    job = {**_running(2), "estimate_minutes": 8.0, "moved_at": 600.0, "cost_usd": 0.1, "estimate_usd": 1.0}
    kinds = [w["kind"] for w in failures.warnings(job, {}, now=600.0)]
    assert "over_time_1x" in kinds
    assert not [k for k in (w["kind"] for w in failures.warnings({**job, "smoke": True}, {}, now=600.0))
                if k.startswith(("over_time", "forecast"))]  # a smoke run is a check, not a run to forecast


def test_a_job_that_reports_only_a_fraction_done_gets_time_left_too():
    job = {"kind": "command", "time": {"started": 0.0}, "progress_seen": {"first": [10.0, 0.1], "last": [130.0, 0.4]},
           "series": {"peak_memory_gb": [[0.4, 12.5, {}]], "tokens_per_s": [[0.4, 900.0, {}]]}}
    seen = failures.observe(job, 130.0)
    assert seen["basis"] == "progress" and seen["seconds_left"] == 240 and seen["peak_memory_gb"] == 12.5
    (w,) = failures.forecast({**job, "expected_minutes": 3}, seen, 130.0)
    assert "40% done" in w["text"] and "against 3 min quoted" in w["text"]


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
    return p, Jobs(p), sid, statuses, runner


def test_the_agent_hears_the_forecast_once_with_the_libraries_notices(jobs, monkeypatch):
    p, j, sid, statuses, runner = jobs
    monkeypatch.setattr("opentrain.kernel.jobs._now", lambda: 1000.0)
    job = j.track_backend(sid, "b1", "fake", "sft", None, 0.33)
    p.store.update("job", job["id"], {"base_model": "Qwen/Qwen3.5-4B", "estimate_minutes": 8.0,
                                      "time": {"created": 607.0, "started": 607.0}})
    rt = {**_running(20)["runtime"], "notices": ["transformers: a fast path is not available, falling back"]}
    for _ in range(2):
        statuses.append({"state": "running", "progress": 20 / 1080, "detail": "step 20/1080", "loss": 0.6,
                         "runtime": rt})
        j.refresh(job["id"])
    said = [s for s in runner.said if "is running:" in s]
    assert len(said) == 1 and "steps left" in said[0] and "falling back" in said[0]
    assert "not an instruction" in said[0]
    rec = j.get(job["id"])
    assert rec["observed"]["seconds_per_step"] == pytest.approx(4.47) and rec["runtime"]["notices"]


def test_a_commands_progress_is_its_clock(jobs):
    from opentrain.kernel.jobs import JobContext

    p, j, sid, *_ = jobs
    rec = p.store.create("job", {"session_id": sid, "kind": "command", "state": "running"})
    ctx = JobContext(j, rec["id"])
    ctx.progress(0.0)
    ctx.progress(0.2)
    ctx.progress(0.5)
    seen = p.store.get("job", rec["id"])["progress_seen"]
    assert seen["first"][1] == 0.2 and seen["last"][1] == 0.5  # 0 is no pace yet


# ------------------------------------------------------------------ what the libraries say

def test_library_warnings_at_start_are_kept_once_each_whatever_the_library():
    got: list[str] = []
    n = runtime.Notices(got.append).start()
    try:
        own = logging.getLogger("somelib.models.x")
        own.warning("The fast path is not available; falling back to the slow implementation")
        own.warning("The fast path is not available; falling back to the slow implementation")
        quiet = logging.getLogger("otherlib")
        quiet.propagate = False
        n.stop()
        n.start()
        quiet.warning("optional package missing")
        logging.getLogger("x").info("not a warning")
        with warnings.catch_warnings():
            warnings.simplefilter("always")
            warnings.warn("setting ignored", UserWarning, stacklevel=1)
    finally:
        n.stop()
    assert got[0].startswith("somelib.models.x: The fast path") and len([g for g in got if "fast path" in g]) == 1
    assert any("optional package missing" in g for g in got) and any("UserWarning: setting ignored" in g for g in got)
    assert not any("not a warning" in g for g in got)
    logging.getLogger("somelib.models.x").warning("after stop")
    assert not any("after stop" in g for g in got)
