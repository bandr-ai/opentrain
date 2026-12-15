"""RL from the model's own attempts is a building block, not a loop: ``sample_run`` makes a batch, ``rl_update``
learns once from it, starting from the weights that made it. The agent decides the rounds."""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from opentrain.evals.registry import Registry
from opentrain.evals.sample import load_attempts, save_attempt
from opentrain.kernel.plugs import Attempt, JobStatus
from opentrain.kernel.tool import ToolError
from opentrain.kernel.tools import train
from opentrain.recipes.backends import JobStore, algorithm

BASE = "Qwen/Qwen3.5-4B"


def _att(task, passed, job, end="finished"):
    msgs = [{"role": "user", "content": f"fix {task}"}, {"role": "assistant", "content": "done"}]
    return Attempt(task_id=task, model="m", passed=passed, seconds=1.0, tokens_in=10, tokens_out=10, messages=msgs,
                   error=None, end_reason=end, job_id=job)


class Backend:
    def __init__(self, state, trainer):
        self.store, self.trainer, self.specs = JobStore(state), trainer, []

    def estimate(self, spec):
        return 0.5

    def launch(self, spec):
        self.specs.append(spec)
        jid = f"j{len(self.specs)}"
        ckpt = f"modal://{jid}" if self.trainer == "modal" else f"tinker://run/sampler_weights/{jid}"
        self.store.save({"job_id": jid, "backend": self.trainer, "state": "succeeded", "checkpoint": ckpt, "created_at": 1,
                         "resume": {"step": 1, "path": f"tinker://run/state/{jid}"}})
        return jid

    def status(self, jid):
        return JobStatus(job_id=jid, state="succeeded", cost_usd=0.5, checkpoint=self.store.load(jid)["checkpoint"],
                         loss=0.1)


@pytest.fixture
def world(tmp_path, monkeypatch):
    state = tmp_path / "state"
    jobs, ran = {}, []

    class Jobs:
        def start_local(self, sid, kind, title, fn, run_id=None, summarize=None):
            ctx = SimpleNamespace(job_id="t1", cancel_event=SimpleNamespace(is_set=lambda: False),
                                  note=lambda **kw: None, progress=lambda *a: None, log=lambda _: None,
                                  cost=lambda _: None)
            out = fn(ctx)
            ran.append(out)
            return {"id": "t1", "summary": summarize(out)}

    w = SimpleNamespace(state=state, jobs=jobs, ran=ran, trainer="modal", backend=None)
    ctx = SimpleNamespace(project=SimpleNamespace(state=state, store=SimpleNamespace(get=lambda k, i: jobs.get(i)),
                                                  services={"jobs": Jobs()}), session_id="c1")
    w.ctx = ctx
    monkeypatch.setattr(train, "need_model", lambda c: None)
    from opentrain.kernel import trainfile
    from opentrain.kernel.budget import Ledger

    w.budget = None  # no cap, the default
    w.spends = []
    monkeypatch.setattr(train, "_server", lambda c: SimpleNamespace(
        tf=SimpleNamespace(trainer=w.trainer, base_model=BASE),
        run=SimpleNamespace(run_id="r1", add=lambda kind, **d: w.spends.append(d)),
        ledger=Ledger(state, trainfile.Budget(w.budget, None, f"${w.budget} per run" if w.budget else ""))))
    monkeypatch.setattr(train, "_plan_step", lambda *a, **kw: "")
    monkeypatch.setattr(train, "_plan_link", lambda *a: None)
    monkeypatch.setattr(train, "_sft_ready_alongside", lambda c: "")

    def backend(name, st):
        w.backend = w.backend or Backend(st, name)
        return w.backend

    monkeypatch.setattr("opentrain.recipes.backends.get_backend", backend)
    monkeypatch.setattr("opentrain.recipes.backends.harbor_rl.update_tokens", lambda rows: 100)

    def sampled(job, target, outcomes):
        jobs[job] = {"id": job, "kind": "sample", "state": "succeeded", "target": target}
        for i, (task, passed) in enumerate(outcomes):
            save_attempt(state, _att(task, passed, job), 100 + len(load_attempts(state)) + i)

    w.sampled = sampled
    return w


def test_one_update_learns_from_the_tasks_with_signal_and_registers_a_version(world):
    world.sampled("s1", "base", [("a", True), ("a", False), ("b", True), ("b", True), ("c", False), ("c", True)])
    train.rl_update(world.ctx, sample="s1")
    out = world.ran[-1]
    spec = world.backend.specs[-1]
    rows = [json.loads(x) for x in spec.data.read_text().splitlines()]
    assert {r["group"] for r in rows} == {"a", "c"} and sorted(r["advantage"] for r in rows) == [-.5, -.5, .5, .5]
    assert "init_from" not in spec.extra and out["optimizer"] == "fresh, warming up"
    assert spec.extra["lrs"] == pytest.approx([4e-5 / 3, 8e-5 / 3])  # two tasks, two small steps, ramping up
    v = Registry(world.state).get(out["version"])
    assert v.checkpoint == "modal://j1" and v.origin["kind"] == "rl_update" and v.origin["sample"] == "s1"


def test_the_next_update_goes_on_from_the_version_that_sampled_and_its_optimizer(world):
    world.sampled("s1", "base", [("a", True), ("a", False)])
    train.rl_update(world.ctx, sample="s1")
    v1 = world.ran[-1]["version"]
    world.sampled("s2", v1, [("a", True), ("a", False), ("b", False), ("b", True)])
    train.rl_update(world.ctx, sample="s2", learning_rate=1e-5, updates=1)
    spec = world.backend.specs[-1]
    assert spec.extra["init_from"] == "j1" and spec.extra["lrs"] == [1e-5]  # carried optimizer: no ramp
    assert world.ran[-1]["from"] == v1 and world.ran[-1]["optimizer"] == "carried"
    assert algorithm.update_lrs(3, 1e-5, warmup=0) == [1e-5] * 3
    assert algorithm.update_lrs(3, 1e-5, warmup=1, fresh=False) == pytest.approx([5e-6, 1e-5, 1e-5])


def test_a_batch_with_no_signal_or_the_wrong_source_is_refused(world):
    world.sampled("flat", "base", [("a", True), ("a", True), ("b", False), ("b", False)])
    with pytest.raises(ToolError, match="nothing to learn from flat: 2 of 2 tasks"):
        train.rl_update(world.ctx, sample="flat")
    world.sampled("claude", "frontier", [("a", True), ("a", False)])
    with pytest.raises(ToolError, match="data_build, then train with sft"):
        train.rl_update(world.ctx, sample="claude")
    with pytest.raises(ToolError, match="not a sampling job"):
        train.rl_update(world.ctx, sample="nope")
    world.jobs["run"] = {"id": "run", "kind": "sample", "state": "running", "target": "base"}
    with pytest.raises(ToolError, match="learns from a finished batch"):
        train.rl_update(world.ctx, sample="run")
    with pytest.raises(ToolError, match="fail or skip"):
        world.sampled("s", "base", [("a", True), ("a", False)])
        train.rl_update(world.ctx, sample="s", timeouts={"a": "ignore"})
    assert world.ran == []


def test_a_timeout_counts_as_a_fail_or_is_left_out_as_the_update_says(world):
    world.jobs["s"] = {"id": "s", "kind": "sample", "state": "succeeded", "target": "base"}
    for i, (passed, end) in enumerate([(True, "finished"), (False, "timed_out"), (False, "finished")]):
        save_attempt(world.state, _att("a", passed, "s", end), i)
    train.rl_update(world.ctx, sample="s")
    assert world.ran[-1]["trained_on"] == 3 and world.ran[-1]["timeouts"] == "fail"
    train.rl_update(world.ctx, sample="s", timeouts={"a": "skip"})
    assert world.ran[-1]["trained_on"] == 2 and world.ran[-1]["timed_out"] == 1


def test_on_tinker_an_update_resumes_the_training_save_of_the_weights_that_sampled(world):
    world.trainer = "tinker"
    world.sampled("s1", "base", [("a", True), ("a", False)])
    train.rl_update(world.ctx, sample="s1")
    first = world.backend.specs[-1]
    assert first.method == "rl" and first.extra["environment"] == "attempts" and "resume_from" not in first.extra
    v1 = world.ran[-1]["version"]
    world.sampled("s2", v1, [("a", True), ("a", False)])
    train.rl_update(world.ctx, sample="s2")
    nxt = world.backend.specs[-1].extra
    assert nxt["resume_from"] == "j1" and nxt["sampler"] == "tinker://run/sampler_weights/j1"
    other = Registry(world.state).add(run_id=None, base_model=BASE, backend="tinker", checkpoint="tinker://x/y")
    world.sampled("s3", other.version, [("a", True), ("a", False)])
    with pytest.raises(ToolError, match="no training save on Tinker"):
        train.rl_update(world.ctx, sample="s3")



def test_an_update_is_held_against_the_gpu_budget_and_shows_in_the_ledger(world):
    from opentrain.kernel import trainfile
    from opentrain.kernel.budget import Ledger

    world.sampled("s1", "base", [("a", True), ("a", False)])
    world.budget = 1e-9  # less than any update costs
    with pytest.raises(ToolError, match="GPU time"):
        train.rl_update(world.ctx, sample="s1")
    world.budget = None
    train.rl_update(world.ctx, sample="s1")
    led = Ledger(world.state, trainfile.Budget(None, None, ""))
    assert led.committed() > 0 and not led.reserved() and world.spends
