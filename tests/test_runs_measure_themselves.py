"""Every run measures itself, the same way for any model, method and trainer: the batch it was asked for is the
batch it trains with, its pace and time left are said to the agent once they are known, against what it was
quoted, with how much of the GPU and its memory it uses and what the libraries said at start. Nothing here
names a model or a task: the numbers do the work."""

from __future__ import annotations

import logging
import sys
import types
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
    assert odd["effective"] == 6 and not odd["exact"] and "does not split evenly" in odd["note"]
    few = runtime.resolve_batch(1, None, devices=2)  # fewer rows than devices: one each, and said
    assert few["effective"] == 2 and not few["exact"] and "2 rows per step" in few["note"]
    assert runtime.resolve_batch(8, 3)["exact"] and runtime.resolve_batch(8, 2, devices=2)["exact"]


def test_every_sft_path_resolves_the_batch_the_same_way():
    # the old paths floored ``batch_size // device_batch`` with different defaults (1, 4, a hardcoded 1)
    for f in ("recipes/backends/opentrain_modal.py", "recipes/frameworks/runners/trl_run.py",
              "recipes/backends/local.py"):
        text = (SRC / f).read_text()
        assert "resolve_batch(" in text and '// int(extra.get("device_batch"' not in text, f
        assert '.get("device_batch", 4)' not in text and '.get("device_batch", 1)' not in text, f
    assert "runtime.py" in (SRC / "recipes/frameworks/remote.py").read_text()  # shipped next to every runner


# ------------------------------------------------------------------ the run's own record

def test_both_gpu_sft_paths_share_one_rule_for_auto_and_the_retry():
    for f in ("recipes/backends/opentrain_modal.py", "recipes/frameworks/runners/trl_run.py"):
        text = (SRC / f).read_text()
        assert "runtime.auto_batch(" in text and "runtime.train_fitting(" in text, f
        assert "PROBE_MIN_STEPS" not in text, f  # the threshold lives in one place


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


def test_the_compute_per_token_comes_from_what_the_run_trains_not_an_assumed_method():
    assert hardware.flops_per_token(0.0, True) == 6 and hardware.flops_per_token(1.0, True) == 8
    assert hardware.flops_per_token(0.0, False) == 4 and hardware.flops_per_token() == 6  # unknown: LoRA + checkpointing
    lora = hardware.utilization(4, 150, "A100-80GB", trainable_share=0.01)
    full = hardware.utilization(4, 150, "A100-80GB", trainable_share=1.0)
    assert full / lora == pytest.approx(8 / 6.02, rel=0.01)
    assert hardware.utilization(4, 150, "A100-80GB", devices=2) == pytest.approx(lora / 2, rel=0.01)
    job = _running(20)
    job["runtime"]["settings"] = {"trainable_params": 100, "total_params": 100, "gradient_checkpointing": False}
    assert failures.observe(job, 393)["utilization"] == pytest.approx(
        hardware.utilization(4, 116, "A100-80GB", trainable_share=1.0, checkpointing=False), rel=0.02)


def test_the_optimizer_memory_counted_is_the_runs_own_optimizer():
    assert runtime.optimizer_bytes("adamw_torch") == 8 and runtime.optimizer_bytes(None) == 8  # unknown: the safe side
    assert runtime.optimizer_bytes("adamw_bnb_8bit") == 2 and runtime.optimizer_bytes("paged_adamw_8bit") == 2
    assert runtime.optimizer_bytes("sgd") == 4 and runtime.optimizer_bytes("adafactor") == 4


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
    assert seen["seconds_per_step_run"] == pytest.approx(4.47) and seen["tokens_per_s_run"] == pytest.approx(116, abs=1)
    assert seen["seconds_left"] == pytest.approx(1060 * 4.47, rel=0.01) and seen["usd_left"] == pytest.approx(3.58, abs=0.05)
    (w,) = failures.forecast(job, seen, now)
    t = w["text"]
    assert "1,060 of 1,080 steps left" in t and "79 min more" in t and "against 8 min quoted" in t
    assert "estimated model FLOPs utilization" in t and "of the NVIDIA A100-SXM4-80GB's peak" in t
    assert "peak memory 31 of 79.3 GB" in t
    assert "job_stop with keep=true" in t
    assert "Qwen" not in t and "countdown" not in t.lower()  # nothing about the model is guessed


def _told(job: dict, w: dict) -> dict:
    """The job as ``say_warnings`` leaves it after saying ``w``."""
    return {**job, "warned": [*(job.get("warned") or []), w["kind"]], "forecast_said_s": w["total_s"]}


def test_the_same_forecast_is_said_once_and_again_only_when_the_projection_moves_by_its_step():
    job = _running(20)
    (w,) = failures.forecast(job, failures.observe(job, 393), 393)
    assert w["kind"] == "forecast_1"
    later = _told(_running(40), w)  # same pace: nothing new
    assert failures.forecast(later, failures.observe(later, 482), 482) == []
    near = _told(_running(40, sps=5.5), w)  # 1.2x slower: a small move near any boundary is not news
    assert failures.forecast(near, failures.observe(near, 540), 540) == []
    slower = _told(_running(40, sps=9.0), w)  # about 2x slower
    (w2,) = failures.forecast(slower, failures.observe(slower, 700), 700)
    assert w2["kind"] == "forecast_2" and "libraries said" not in w2["text"]
    back = _told(_told(_running(40), w), w2)  # back to the first pace: 1.5x faster than last said, said again
    (w3,) = failures.forecast(back, failures.observe(back, 482), 482)
    assert w3["kind"] == "forecast_3" and w3["total_s"] < w2["total_s"] / 1.5


def test_the_forecast_shows_the_whole_money_picture_when_there_is_one():
    job = {**_running(20), "estimate_usd": 0.33}
    (w,) = failures.forecast(job, failures.observe(job, 393), 393, spent=0.30)
    assert "quoted $0.33, spent $0.30, ≈ $3.58 to go, ≈ $3.88 in all" in w["text"]
    (w,) = failures.forecast(_running(20), failures.observe(_running(20), 393), 393)
    assert "no quote" in w["text"] and "spent" not in w["text"]


def test_a_script_that_reports_peak_memory_but_not_the_devices_total_still_says_it():
    job = {"kind": "command", "time": {"started": 0.0}, "progress_seen": {"first": [10.0, 0.1], "last": [130.0, 0.4]},
           "series": {"peak_memory_gb": [[0.4, 12.5, {}]]}}
    (w,) = failures.forecast(job, failures.observe(job, 130.0), 130.0)
    assert "peak memory 12.5 GB" in w["text"] and "only what it reports" in w["text"]


def test_many_notices_say_how_many_there_were():
    job = _running(20)
    job["runtime"]["notices"] = [f"lib: note {i}" for i in range(8)]
    (w,) = failures.forecast(job, failures.observe(job, 393), 393)
    assert "(first 5 of 8)" in w["text"] and "note 4" in w["text"] and "note 5" not in w["text"]


def test_any_model_size_gets_the_same_mechanism():
    for model, sps, tokens in (("org/Tiny-1B", 0.4, 4000), ("Qwen/Qwen3-30B-A3B", 2.0, 8000),
                               ("org/Big-70B", 12.0, 9000)):
        job = _running(30, sps=sps, tokens=tokens, model=model, quoted=None)
        (w,) = failures.forecast(job, failures.observe(job, 400 + 30 * sps), 400 + 30 * sps)
        assert "steps left" in w["text"] and "FLOPs utilization" in w["text"] and "quoted" not in w["text"]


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
    assert rec["forecast_said_s"] > 0 and rec["warned"] == ["forecast_1"]  # what the next forecast is held against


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


# ------------------------------------------------------------------ the micro-batch, measured (a stand-in GPU)


class _OOM(RuntimeError):
    pass


class _GPU:
    """A stand-in for ``torch``: ``fill(bytes)`` is what a pass allocates; past ``total`` it runs out of memory."""

    def __init__(self, total: float = 100.0):
        self.total, self.peak, self.freed = total, 0.0, 0
        gpu = self

        class Cuda:
            @staticmethod
            def is_available():
                return True

            @staticmethod
            def get_device_properties(_i):
                return types.SimpleNamespace(total_memory=gpu.total)

            @staticmethod
            def max_memory_allocated():
                return gpu.peak

            @staticmethod
            def reset_peak_memory_stats():
                gpu.peak = 0.0

            @staticmethod
            def empty_cache():
                gpu.freed += 1

            @staticmethod
            def synchronize():
                pass

        self.cuda, self.OutOfMemoryError = Cuda, _OOM

    def fill(self, n: float) -> None:
        if n > self.total:
            raise _OOM("out of memory")
        self.peak = max(self.peak, n)


@pytest.fixture
def gpu(monkeypatch):
    import itertools
    import time

    g = _GPU()
    monkeypatch.setitem(sys.modules, "torch", g)
    ticks = itertools.count()
    monkeypatch.setattr(time, "time", lambda: float(next(ticks)))  # every pass takes one second
    return g


def test_the_probe_warms_up_then_keeps_the_fastest_that_fits_with_the_optimizer_counted(gpu):
    calls: list[int] = []

    def step(b):
        calls.append(b)
        gpu.fill(10 + 15 * b)
        return 1000.0 * b

    choice, trials = runtime.pick_device_batch(step, [1, 2, 4, 8], lambda _m: None)
    assert choice == 4 and [t["device_batch"] for t in trials] == [1, 2, 4, 8]  # 8 is past the 80% headroom
    assert calls[:3] == [1, 1, 1]  # one untimed warm-up, then the timed repeats
    # the optimizer's state the probe never allocates is counted: with 20 more, 4 no longer fits
    choice, _ = runtime.pick_device_batch(step, [1, 2, 4, 8], lambda _m: None, reserve_bytes=20)
    assert choice == 2


def test_a_pass_that_runs_out_of_memory_ends_the_probe_and_nothing_is_left_behind(gpu):
    def step(b):
        gpu.fill(40 * b)
        return float(b)

    before = gpu.freed
    choice, trials = runtime.pick_device_batch(step, [1, 2, 4], lambda _m: None)
    assert choice == 2 and trials[-1] == {"device_batch": 4, "oom": True} and gpu.freed > before
    assert runtime.pick_device_batch(lambda b: gpu.fill(1000), [1, 2], lambda _m: None)[0] is None  # first fails


class _Data(list):
    column_names = ["input_ids"]

    def __getitem__(self, k):
        return [r["input_ids"] for r in self] if k == "input_ids" else list.__getitem__(self, k)


class _Model:
    def __init__(self, gpu, per_token: float):
        self.gpu, self.per_token, self.device, self.zeroed = gpu, per_token, "cuda", 0

    def parameters(self):
        return [types.SimpleNamespace(numel=lambda: 1, requires_grad=True)]

    def train(self):
        pass

    def zero_grad(self, set_to_none=True):
        self.zeroed += 1

    def __call__(self, input_ids):
        self.gpu.fill(self.per_token * input_ids.n)
        return types.SimpleNamespace(loss=types.SimpleNamespace(backward=lambda: None))


class _Ids:
    def __init__(self, n):
        self.n = n

    def to(self, _d):
        return self

    def numel(self):
        return self.n


class _Args(types.SimpleNamespace):
    @property
    def train_batch_size(self):
        return self.per_device_train_batch_size


def _trainer(gpu, lengths, per_token):
    args = _Args(per_device_train_batch_size=1, gradient_accumulation_steps=8, gradient_checkpointing=False)
    return types.SimpleNamespace(
        args=args, model=_Model(gpu, per_token), _train_batch_size=1,
        train_dataset=_Data({"input_ids": [0] * n} for n in lengths),
        data_collator=lambda rows: {"input_ids": _Ids(sum(len(r["input_ids"]) for r in rows))})


def test_a_hint_from_an_earlier_run_is_checked_on_this_runs_longest_examples(gpu):
    t = _trainer(gpu, [100] * 30 + [1000], per_token=0.01)  # one long row: 4 rows of it fit
    got = runtime.probe_trainer(t, 8, lambda _m: None, hint=4)
    assert got["device_batch"] == 4 and got["accumulation"] == 2 and got["trials"][0]["from"].startswith("an earlier")
    assert t.args.per_device_train_batch_size == 4 and t._train_batch_size == 4
    long = _trainer(gpu, [100] * 30 + [4096] * 4, per_token=0.01)  # same mean band, a much longer tail
    logs: list[str] = []
    got = runtime.probe_trainer(long, 8, logs.append, hint=4)
    assert got["device_batch"] < 4 and got["effective"] == 8 and "does not fit" in logs[0]
    assert long.model.zeroed >= len(got["trials"])  # every pass, failed or not, cleared its gradients
    # a short run only checks the hint: when it does not fit, the default stays and nothing is probed
    short = _trainer(gpu, [4096] * 8, per_token=0.01)
    assert runtime.probe_trainer(short, 8, lambda _m: None, hint=4, full=False) is None
    assert runtime.probe_trainer(short, 8, lambda _m: None, hint=None, full=False) is None
    assert short.model.zeroed == 1 + 0  # one check pass (it ran out at once), no warm-up repeats past it


def test_one_rule_for_every_sft_path_short_runs_resumes_and_long_runs(gpu, tmp_path):
    t = _trainer(gpu, [100] * 20, per_token=0.01)
    assert runtime.auto_batch(t, 8, 20, lambda _m: None) is None  # short, no hint: 1, no probe
    assert t.model.zeroed == 0
    assert runtime.auto_batch(t, 8, 20, lambda _m: None, hint=2)["device_batch"] == 2  # short: the hint, checked
    assert runtime.auto_batch(t, 8, 60, lambda _m: None)["device_batch"] in (1, 2, 4, 8)  # long: probed
    (tmp_path / "trainer_state.json").write_text('{"train_batch_size": 2, "global_step": 40}')
    assert runtime.checkpoint_batch(str(tmp_path)) == 2 and runtime.checkpoint_batch(None) is None
    got = runtime.auto_batch(t, 8, 60, lambda _m: None, hint=8, resume=str(tmp_path))
    assert got["device_batch"] == 2 and got["accumulation"] == 4  # a resume continues as its checkpoint ran
    broken = types.SimpleNamespace(args=None, train_dataset=None)
    logs: list[str] = []
    assert runtime.auto_batch(broken, 8, 60, logs.append) is None  # never fails the run


def test_the_first_update_running_out_of_memory_retries_smaller_only_when_the_runtime_chose(gpu):
    t = _trainer(gpu, [100] * 20, per_token=0.01)
    batch = {**runtime.resolve_batch(8, 4), "asked": "auto", "auto": True}
    runtime.set_batch(t, batch)
    t.state, t.optimizer, t.lr_scheduler, t.model_wrapped = types.SimpleNamespace(global_step=0), "adam", "s", "w"
    seen: list[dict] = []

    def train():
        if t.args.per_device_train_batch_size > 2:
            raise _OOM("out of memory")
        return "trained"

    assert runtime.train_fitting(t, batch, train, lambda _m: None, seen.append) == "trained"
    assert (t.args.per_device_train_batch_size, t.args.gradient_accumulation_steps) == (2, 4)
    assert seen[-1]["retried_from"] == 4 and seen[-1]["effective"] == 8 and t.optimizer is None
    pinned = {**runtime.resolve_batch(8, 4), "auto": False}
    runtime.set_batch(t, pinned)
    logs: list[str] = []
    with pytest.raises(_OOM):
        runtime.train_fitting(t, pinned, train, logs.append)
    assert "pinned micro-batch 4" in logs[0] and "divisors: 1, 2" in logs[0]
    runtime.set_batch(t, batch)
    t.state.global_step = 5  # an update already finished: a later out-of-memory is not the micro-batch's first
    with pytest.raises(_OOM):
        runtime.train_fitting(t, batch, train, lambda _m: None)


# ------------------------------------------------------------------ what earlier runs measured

SHAPE = {"method": "sft", "lora_rank": 32, "max_tokens": 16384, "framework": "", "extra": {}}


def _finished(model="org/Some-4B", tps=150, sps=4.0, device="NVIDIA A100-SXM4-80GB", db=2, effective=8, steps=40,
              shape=SHAPE, **job):
    return {"id": job.pop("id", f"job_{device}_{tps}_{sps}"), "kind": "train", "base_model": model, "method": "sft",
            "state": "succeeded", "shape": shape,
            "observed": {"tokens_per_s": tps, "seconds_per_step": sps, "steps_measured": steps, "peak_memory_gb": 30},
            "runtime": {"device": device, "settings": {"device_batch": db, "effective": effective,
                                                       "longest_tokens": 700},
                        "versions": {"torch": "x"}}, **job}


def test_a_measured_run_is_kept_per_model_gpu_and_length_band():
    from opentrain.recipes import measured

    assert measured.record({**_finished(), "observed": {"tokens_per_s": 150, "seconds_per_step": 4,
                                                        "steps_measured": 3}}) is None  # too few steps to trust
    rec = measured.record(_finished())
    assert rec["gpu"] == "A100-80GB" and rec["band"] == 128 and rec["longest_tokens"] == 700  # 150*4/8 = 75 a row
    measured.record(_finished(device="NVIDIA L40S", tps=300, sps=2.0))  # twice as fast, the same 75 tokens a row
    assert measured.best("org/Some-4B", "sft", 75, ["L40S", "A100-80GB"])["tokens_per_s"] == 300
    assert measured.best("org/Some-4B", "sft", 75, ["H100"])["gpu"] in ("L40S", "A100-80GB")  # any GPU, scaled later
    assert measured.best("org/Other-4B", "sft") is None and measured.best("org/Some-4B", "rl") is None
    assert measured.hints("org/Some-4B", "sft", 8, 75, SHAPE) == {"NVIDIA L40S": 2, "NVIDIA A100-SXM4-80GB": 2}
    assert measured.hints("org/Some-4B", "sft", 3, 75, SHAPE) == {}  # 2 does not divide an effective batch of 3
    assert measured.hints("org/Some-4B", "sft", 8, 5000, SHAPE) == {}  # longer rows need their own measurement


def test_a_micro_batch_is_handed_on_only_to_a_run_of_the_same_shape_and_known_length():
    from opentrain.recipes import measured

    measured.record(_finished())
    assert measured.hints("org/Some-4B", "sft", 8, None, SHAPE) == {}  # length unknown: probe instead
    assert measured.hints("org/Some-4B", "sft", 8, 75, None) == {}  # shape unknown: probe instead
    for changed in ({**SHAPE, "max_tokens": 4096}, {**SHAPE, "lora_rank": 64}, {**SHAPE, "framework": "trl"},
                    {**SHAPE, "extra": {"gradient_checkpointing": False}}, {**SHAPE, "extra": {"load_in_4bit": True}}):
        assert measured.hints("org/Some-4B", "sft", 8, 75, changed) == {}, changed

    from opentrain.kernel.plugs import TrainSpec

    spec = TrainSpec(base_model="m", data=Path("x"), extra={"device_batch": "auto", "runtime_hint": {"x": 1},
                                                             "packing": True, "some_new_setting": 3})
    assert measured.shape(spec)["extra"] == {"packing": True, "some_new_setting": 3}  # unknown settings count


def test_a_record_keeps_the_whole_runs_rate_not_its_last_steps():
    from opentrain.recipes import measured

    job = _finished()
    job["observed"].update(tokens_per_s_run=300, seconds_per_step_run=2.0)
    rec = measured.record(job)
    assert rec["tokens_per_s"] == 300 and rec["seconds_per_step"] == 2.0


def test_a_run_that_ran_out_of_memory_or_failed_never_becomes_a_known_fit():
    from opentrain.recipes import measured

    assert measured.record(_finished(state="failed", error="OutOfMemoryError: CUDA out of memory")) is None
    rec = measured.record(_finished(state="failed", error="the server restarted during the job"))
    assert rec["device_batch"] is None and rec["tokens_per_s"] == 150  # its pace counts, not its micro-batch
    assert measured.hints("org/Some-4B", "sft", 8, 75, SHAPE) == {}


def test_a_quote_says_which_earlier_runs_it_rests_on_and_takes_their_median():
    import time as _time

    from opentrain.recipes import measured

    for i, tps in enumerate((100, 400, 150)):  # one run fast, one slow: the median is the middle
        measured.record(_finished(tps=tps, sps=600 / tps, id=f"j{i}"))
    exact = measured.best("org/Some-4B", "sft", 75, ["A100-80GB"])
    assert exact["tokens_per_s"] == 150 and exact["runs"] == 3 and exact["match"] == "exact"
    assert "median of 3 earlier runs" in exact["evidence"] and "newest today" in exact["evidence"]
    assert measured.best("org/Some-4B", "sft", 75, ["H100"])["match"] == "other GPU"
    far = measured.best("org/Some-4B", "sft", 3000, ["A100-80GB"])
    assert far["match"] == "other length" and "not this run's 4096" in far["evidence"]
    old = measured.load()
    for r in old:
        r["at"] = _time.time() - 40 * 86400
    measured.path().write_text(__import__("json").dumps(old))
    assert measured.best("org/Some-4B", "sft", 75) is None  # stale: the rule of thumb again


def test_two_jobs_finishing_together_both_land_and_repeats_do_not_evict_other_models():
    import threading

    from opentrain.recipes import measured

    jobs = [_finished(model=f"org/M{i % 4}-4B", id=f"j{i}") for i in range(40)]
    threads = [threading.Thread(target=measured.record, args=(j,)) for j in jobs]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    rows = measured.load()  # readable, and every model kept its newest runs
    assert {r["base_model"] for r in rows} == {f"org/M{i}-4B" for i in range(4)}
    assert all(sum(r["base_model"] == f"org/M{i}-4B" for r in rows) == measured.PER_CONFIG for i in range(4))
    for i in range(30):  # many repeats of one model
        measured.record(_finished(model="org/M0-4B", id=f"again{i}"))
    assert sum(r["base_model"] == "org/M1-4B" for r in measured.load()) == measured.PER_CONFIG
    assert not list(measured.path().parent.glob("measured.*.tmp"))


def test_a_quote_uses_the_measured_pace_of_this_model_before_the_rule_of_thumb(tmp_path):
    import json as _json

    from opentrain.kernel.plugs import TrainSpec
    from opentrain.recipes import measured
    from opentrain.recipes.backends import modal_backend as mb

    data = tmp_path / "t.jsonl"
    data.write_text("\n".join(_json.dumps({"messages": [{"role": "user", "content": "q " * 40},
                                                        {"role": "assistant", "content": "a " * 40}]})
                              for _ in range(400)))
    spec = TrainSpec(base_model="org/Some-4B", data=data, method="sft", epochs=2)
    guess = mb.quote(spec)
    assert "not measured" in guess["basis"] and "rule of thumb" in guess["basis"] and "measured_from" not in guess
    per_row = guess["breakdown"]["trained_tokens"] / 2 / guess["breakdown"]["examples"]
    measured.record(_finished(tps=150, sps=per_row * 8 / 150))  # the same band as this run
    q = mb.quote(spec)
    # the first GPU is by published peak (one GPU measured is not two to compare), scaled from that measurement
    assert "from earlier runs on A100-80GB" in q["basis"] and "earlier run of this model" in q["basis"]
    assert "150 tokens/s measured on" in q["note"]
    assert q["measured_from"]["runs"] == 1 and "earlier run of this model" in q["note"]
    assert q["minutes"] > guess["minutes"]  # 150 tokens/s, not the ~2,000 the rule of thumb assumes for 4B
    smoke = mb.quote(spec, {"seconds_per_step": 2.0, "gpu": "A100-80GB"})
    # the smoke run's GPU is measured; the first GPU (by published peak) is scaled from it
    assert next(o for o in smoke["options"] if o["gpu"] == "A100-80GB")["measured"]
    assert smoke["basis"].startswith("not measured: from smoke run on A100-80GB,")
    rl = mb.quote(TrainSpec(base_model="org/Some-4B", data=data, method="rl", epochs=1))
    assert "measured_from" not in rl  # RL keeps its own estimate


def test_a_launch_hands_the_worker_what_fit_before_unless_the_batch_was_set():
    from opentrain.kernel.plugs import TrainSpec
    from opentrain.recipes import measured
    from opentrain.recipes.service import _with_hints

    spec = TrainSpec(base_model="org/Some-4B", data=Path("x"), method="sft", epochs=2, batch_size=8)
    measured.record(_finished(shape=measured.shape(spec)))
    b = {"trained_tokens": 75 * 400 * 2, "examples": 400}
    assert _with_hints(spec, b).extra["runtime_hint"] == {"NVIDIA A100-SXM4-80GB": 2}
    pinned = TrainSpec(base_model="org/Some-4B", data=Path("x"), method="sft", epochs=2, extra={"device_batch": 1})
    assert "runtime_hint" not in _with_hints(pinned, b).extra  # what the agent set is theirs
    assert "runtime_hint" not in _with_hints(TrainSpec(base_model="org/Some-4B", data=Path("x"), method="rl"), b).extra
    longer = TrainSpec(base_model="org/Some-4B", data=Path("x"), method="sft", epochs=2, max_tokens=32768)
    assert "runtime_hint" not in _with_hints(longer, b).extra  # another shape: probed, not assumed
