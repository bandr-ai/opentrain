"""What the plan shows, checked after every event of thousands of random projects, not of one remembered story.

The model below keeps its own account of what was started for what, apart from the code under test. Whatever the order
of starts, stops, failures, reruns, side-by-side jobs, moved jobs, dropped steps, changed plans and restarts:

1. work that runs is on the board exactly once: on one step, or beside the steps;
2. a step says running exactly when something runs for it, and otherwise what its own latest run came to;
3. a job whose call named its step is on that step, and one that could be for several is on none until it is put there;
4. everything that reads the plan (the counts, the agent's state line, whether the plan is finished) agrees with it.
"""

from __future__ import annotations

import os
import random
from types import SimpleNamespace

import pytest

from opentrain.kernel import plan
from opentrain.kernel.store import Store

ENDED = ("succeeded", "failed", "cancelled")
KINDS = ("command", "command", "eval", "train")  # several steps of one kind are the rule, not the exception
RUNS = int(os.environ.get("OT_PLAN_RUNS", "300"))  # projects per seed, each up to 45 events


class World:
    def __init__(self, tmp_path, rng):
        self.rng, self.clock, self.n = rng, 1000.0, 0
        store = Store(tmp_path / ".opentrain")
        self.p = SimpleNamespace(state=tmp_path / ".opentrain", directory=tmp_path, store=store, services={},
                                 session=lambda sid: store.get("session", sid))
        store.create("session", {"id": "ses", "title": "chat"})
        store.create("session", {"id": "sub", "title": "helper", "parent_id": "ses"})
        self.jobs: dict[str, dict] = {}  # id -> {state, at, step (or None), kind, smoke, about}
        self.steps: dict[str, dict] = {}
        self.approved = False
        self.log: list[str] = []
        self.revise()

    # ---- events
    def revise(self):
        keep = [s for s in self.steps.values() if self.rng.random() < 0.8]
        new = [{"id": f"n{self.n + i}", "kind": self.rng.choice(KINDS), "label": f"step {self.n + i}",
                "smoke": self.rng.random() < 0.1} for i in range(self.rng.randint(0 if keep else 1, 3))]
        self.n += len(new)
        steps = [{k: s[k] for k in ("id", "kind", "label", "smoke")} for s in keep] + new
        rec = plan._record(self.p, "ses")
        over = rec is not None and plan.finished_at(self.p, rec) is not None
        before = {i: self.good_run(i) for i in self.steps}
        plan.set_plan(self.p, "ses", "r", steps, goal="g")
        rec = plan._record(self.p, "ses")
        self.steps = {s["id"]: {**s, "skipped": False, "about": next(x for x in rec["steps"] if x["id"] == s["id"]).get("about")}
                      for s in steps}
        self.approved = False
        for i, j in self.jobs.items():  # a finished plan's jobs, and runs that came to nothing, are history
            stands = j["step"] in self.steps and not over and (j["state"] == "running" or before.get(j["step"]) == i)
            j["step"] = j["step"] if stands else None
        self.log.append(f"revise {[s['id'] for s in steps]} over={over}")

    def approve(self):
        drop = [i for i in self.steps if self.rng.random() < 0.12]
        plan.approve(self.p, "ses", skip=drop)
        for i, s in self.steps.items():
            s["skipped"] = i in drop
        self.approved = True
        self.log.append(f"approve, dropped {drop}")

    def start(self):
        live = [s for s in self.steps.values() if not s["skipped"]]
        if not live:
            return
        step = self.rng.choice(live)
        named = self.rng.random() < 0.6
        kind = step["kind"] if self.rng.random() < 0.9 else self.rng.choice(KINDS)
        smoke = self.rng.random() < 0.15
        call = plan.Call("t", {"n": len(self.log)})  # two arms differ in something
        token = plan.CALL.set(call)
        sid = self.rng.choice(("ses", "ses", "sub"))
        try:
            if self.rng.random() < 0.2 and not smoke:  # free work
                row = plan.attach(self.p, sid, kind, None, step["id"] if named else None)
            else:
                row = plan.require(self.p, sid, kind, smoke=smoke, prefer=step["id"] if named else None, named=named)
        except plan.PlanError:  # it said why: nothing started, so nothing may change
            self.log.append(f"refused {kind} for {step['id'] if named else 'none'}")
            return
        finally:
            call.ended = True
            plan.CALL.reset(token)
        if self.rng.random() < 0.08:  # the launch died after taking its step
            self.log.append(f"launch died on {row}")
            return
        self.n += 1
        self.clock += 1
        job = f"j{self.n}"
        self.p.store.create("job", {"id": job, "session_id": sid, "kind": kind, "state": "running", "title": job,
                                    "time": {"created": self.clock, "started": self.clock}})
        if row:
            plan.link(self.p, sid, row, job)
        on = self.where(job)
        if named and row:  # free work before the approval is beside the plan, named or not
            assert on == step["id"], f"{job} named {step['id']} but is on {on}"
        self.jobs[job] = {"state": "running", "at": self.clock, "step": on, "kind": kind, "smoke": smoke}
        if not named and on is None and row:
            could = job in [j["job_id"] for j in plan.unfiled(self.p, "ses")]  # asked only when a step could be meant
            assert ("plan file" in plan.filed(self.p, "ses", job, False)) == could
        self.log.append(f"start {job} {kind}{' smoke' if smoke else ''} named={step['id'] if named else None} on={on}")

    def background(self):
        """Work started outside every plan path (a followed script, an import) and a subagent's own job."""
        self.n += 1
        self.clock += 1
        kind = self.rng.choice(("mine", "command", "subagent"))
        self.p.store.create("job", {"id": f"j{self.n}", "session_id": "ses", "kind": kind, "state": "running", "title": "bg",
                                    "time": {"created": self.clock, "started": self.clock}})
        self.jobs[f"j{self.n}"] = {"state": "running", "at": self.clock, "step": None, "kind": kind, "smoke": False}
        self.log.append(f"background j{self.n} {kind}")

    def end(self):
        going = [i for i, j in self.jobs.items() if j["state"] == "running"]
        if going:
            job, state = self.rng.choice(going), self.rng.choice(ENDED)
            self.clock += 1
            self.p.store.update("job", job, {"state": state, "time": {"ended": self.clock}})
            self.jobs[job]["state"] = state
            self.log.append(f"{job} {state}")

    def move(self):
        steps = [i for i, s in self.steps.items() if not s["skipped"]]
        jobs = [i for i, j in self.jobs.items() if j["kind"] != "subagent"]
        if steps and jobs:
            job, to = self.rng.choice(jobs), self.rng.choice(steps)
            plan.refile(self.p, "ses", job, to)
            self.jobs[job]["step"] = to
            if self.jobs[job]["kind"] == "mine":
                self.jobs[job]["kind"] = "command"  # work the plan has no name for counts as a command
            self.log.append(f"move {job} to {to}")

    def restart(self):
        plan._holds.clear()
        self.log.append("restart")

    # ---- the account kept apart, and the checks
    def where(self, job):
        return next((s["id"] for s in plan.show(self.p, "ses")["steps"] if job in [r["job_id"] for r in s.get("all_runs") or []]), None)

    def good_run(self, step):
        """The run a revised plan keeps for a step: the latest that worked, whatever failed after it."""
        s = self.steps[step]
        good = [(j["at"], i) for i, j in self.jobs.items() if j["step"] == step and j["state"] == "succeeded"
                and j["kind"] == s["kind"] and j["smoke"] == s["smoke"]]
        return max(good)[1] if good and not s["skipped"] else None

    def expected(self, step):
        """(state, job) of a step, worked out from the account alone."""
        s = self.steps[step]
        if s["skipped"]:
            return "skipped", None
        on = sorted((j["at"], i, j) for i, j in self.jobs.items() if j["step"] == step)
        for _, i, j in reversed(on):
            if j["state"] == "running":
                return "running", i
        own = [(i, j) for _, i, j in on if j["kind"] == s["kind"] and j["smoke"] == s["smoke"]]
        while own and own[-1][1]["state"] == "cancelled" and any(j["state"] == "succeeded" for _, j in own):
            own.pop()
            if own[-1][1]["state"] != "cancelled":
                own = [x for x in own if x[1]["state"] == "succeeded"]
        return (own[-1][1]["state"], own[-1][0]) if own else ("ready" if self.approved else "planned", None)

    def check(self):
        shown = plan.show(self.p, "ses")
        steps = {s["id"]: s for s in shown["steps"] if not s.get("of") and not s.get("unfiled")}
        assert set(steps) == set(self.steps)
        on = [r["job_id"] for i, s in steps.items() if s["state"] != "skipped" for r in s["all_runs"] if r["state"] == "running"]
        board = sorted(on + [o["job_id"] for o in shown["others"]])
        assert board == sorted(i for i, j in self.jobs.items() if j["state"] == "running" and j["kind"] != "subagent"), "hidden or doubled"
        for i, s in steps.items():
            state, job = self.expected(i)
            assert s["state"] == state, f"{i} says {s['state']}, is {state}"
            assert job is None or s["job_id"] == job
        done = sum(self.expected(i)[0] == "succeeded" for i in steps)
        kept = sum(not s["skipped"] for s in self.steps.values())
        assert (shown["progress"]["done"], shown["progress"]["steps"]) == (done, kept)
        from opentrain.kernel.turn_state import turn_state

        self.p.services = {}
        assert f"{done} of {kept} steps done" in turn_state(self.p, "ses")
        over = plan.finished_at(self.p, plan._record(self.p, "ses")) is not None
        if over:
            assert all(self.expected(i)[0] in (*ENDED, "skipped") for i in steps)
        ids = [s["id"] for s in plan._record(self.p, "ses")["steps"]]
        assert len(ids) == len(set(ids)), "two rows with one id"


@pytest.mark.parametrize("seed", range(4))
def test_the_plan_is_right_after_every_event_of_random_projects(tmp_path, seed):
    for n in range(RUNS):
        rng = random.Random(f"{seed}:{n}")
        w = World(tmp_path / f"{n}", rng)
        try:
            w.check()
            for _ in range(rng.randint(10, 45)):
                if not w.approved and rng.random() < 0.7:
                    w.approve()
                else:
                    event = rng.choices((w.start, w.end, w.move, w.background, w.restart, w.revise), (9, 7, 2, 1, 1, 1))[0]
                    event()
                w.check()
        except Exception as exc:
            raise AssertionError(f"seed {seed}:{n}: {type(exc).__name__}: {exc}\n" + "\n".join(w.log[-25:])) from exc
