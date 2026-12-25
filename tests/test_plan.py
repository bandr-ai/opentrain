"""A chat's plan: approved once, dropped steps cannot run, nothing paid before approval, live from jobs."""

from __future__ import annotations

import time
from types import SimpleNamespace

import pytest

from opentrain.kernel import plan
from opentrain.kernel.store import Store


def _project(tmp_path):
    store = Store(tmp_path / ".opentrain")
    p = SimpleNamespace(state=tmp_path / ".opentrain", store=store, session=lambda sid: store.get("session", sid))
    store.create("session", {"id": "ses_a", "title": "a"})
    store.create("session", {"id": "ses_b", "title": "b"})
    return p


STEPS = [{"kind": "eval", "label": "Score the base", "estimate_usd": 2.0},
         {"kind": "sample_frontier", "label": "Claude solves training tasks", "estimate_usd": 0.0},
         {"kind": "train", "label": "SFT", "estimate_usd": 5.0}]


def test_nothing_paid_runs_without_an_approved_plan(tmp_path):
    p = _project(tmp_path)
    with pytest.raises(plan.PlanError, match=r"\(plan gate\).*set the plan"):
        plan.require(p, "ses_a", "eval")
    plan.set_plan(p, "ses_a", "own-model", STEPS)
    with pytest.raises(plan.PlanError, match="waiting for the person"):
        plan.require(p, "ses_a", "eval")


def test_a_dropped_step_cannot_run_and_the_rest_can(tmp_path):
    p = _project(tmp_path)
    plan.set_plan(p, "ses_a", "own-model", STEPS)
    shown = plan.approve(p, "ses_a", skip=["s2"])
    assert shown["estimate_usd"] == 7.0 and [s["state"] for s in shown["steps"]] == ["ready", "skipped", "ready"]
    with pytest.raises(plan.PlanError, match="removed this step"):
        plan.require(p, "ses_a", "sample_frontier")
    assert plan.require(p, "ses_a", "eval") == "s1"


def test_a_plan_approved_in_one_chat_does_not_cover_another(tmp_path):
    p = _project(tmp_path)
    plan.set_plan(p, "ses_a", "own-model", STEPS)
    plan.approve(p, "ses_a")
    with pytest.raises(plan.PlanError, match=r"\(plan gate\).*set the plan"):
        plan.require(p, "ses_b", "eval")


def test_steps_read_their_state_and_cost_from_the_job(tmp_path):
    p = _project(tmp_path)
    plan.set_plan(p, "ses_a", "own-model", STEPS)
    plan.approve(p, "ses_a")
    step = plan.require(p, "ses_a", "eval")
    job = p.store.create("job", {"session_id": "ses_a", "kind": "eval", "state": "running", "cost_usd": 0.4})
    plan.link(p, "ses_a", step, job["id"])
    s1 = plan.show(p, "ses_a")["steps"][0]
    assert s1["state"] == "running" and s1["cost_usd"] == 0.4 and s1["job_id"] == job["id"]
    p.store.update("job", job["id"], {"state": "succeeded", "cost_usd": 1.9, "cost_source": "modal"})
    s1 = plan.show(p, "ses_a")["steps"][0]
    assert s1["state"] == "succeeded" and s1["cost_source"] == "modal" and plan.show(p, "ses_a")["spent_usd"] == 1.9
    again = plan.require(p, "ses_a", "eval")  # run again after approval: allowed, and shown in the plan
    assert all(s["id"] != again for s in plan.show(p, "ses_a")["steps"])  # not shown until its job starts
    added = next(s for s in plan._record(p, "ses_a")["steps"] if s["id"] == again)
    assert added["added"] and added["note"] == "run again after approval" and again != step
    with pytest.raises(plan.PlanError, match="has no step of this kind \\(rewrite"):  # a kind nobody planned needs a new plan
        plan.require(p, "ses_a", "rewrite")


def _ran(p, sid, step, state, ended=100.0):
    job = p.store.create("job", {"session_id": sid, "kind": "eval", "state": state, "time": {"ended": ended}})
    plan.link(p, sid, step, job["id"])
    return job


def test_a_finished_plan_does_not_cover_what_the_person_asks_for_next(tmp_path):
    p = _project(tmp_path)
    plan.set_plan(p, "ses_a", "base-score", [STEPS[0]])
    plan.approve(p, "ses_a")
    _ran(p, "ses_a", plan.require(p, "ses_a", "eval"), "failed")
    assert plan.require(p, "ses_a", "eval")  # a retry in the same turn, before the person writes: fine
    _ran(p, "ses_a", plan.require(p, "ses_a", "eval"), "succeeded", ended=200.0)
    p.store.create("message", {"session_id": "ses_a", "role": "synthetic", "time": {"created": 300.0}})
    assert plan.require(p, "ses_a", "eval")  # a job notice is not the person asking for more
    p2 = _project(tmp_path / "b")
    plan.set_plan(p2, "ses_a", "base-score", [STEPS[0]])
    plan.approve(p2, "ses_a")
    _ran(p2, "ses_a", plan.require(p2, "ses_a", "eval"), "succeeded", ended=200.0)
    p2.store.create("message", {"session_id": "ses_a", "role": "user", "time": {"created": 300.0}})
    with pytest.raises(plan.PlanError, match="plan is finished"):
        plan.require(p2, "ses_a", "eval")
    fresh = plan.set_plan(p2, "ses_a", "sft", [STEPS[2], STEPS[0]])  # the new request's plan: nothing carried over
    assert not fresh["approved"] and all(not s.get("job_id") for s in fresh["steps"])
    assert len(fresh["approvals"]) == 1  # the first plan's approval stays in the history


def test_a_cancelled_run_does_not_stay_on_its_step_when_the_plan_changes(tmp_path):
    p = _project(tmp_path)
    plan.set_plan(p, "ses_a", "base-score", [STEPS[0]])
    plan.approve(p, "ses_a")
    _ran(p, "ses_a", plan.require(p, "ses_a", "eval"), "cancelled")
    shown = plan.set_plan(p, "ses_a", "base-score", [{**STEPS[0], "note": "on Modal"}])
    assert shown["steps"][0].get("job_id") is None and shown["steps"][0]["state"] == "planned"


def _says(p, sid, text, at):
    m = p.store.create("message", {"session_id": sid, "role": "user", "time": {"created": at}})
    p.store.create("part", {"session_id": sid, "message_id": m["id"], "type": "text", "text": text})


def test_the_agent_approves_the_plan_from_the_persons_reply_in_any_words(tmp_path):
    """The agent reads the reply and decides it means go; the server checks only that the words are the
    person's, in the message they typed after the plan was set."""
    p = _project(tmp_path)
    with pytest.raises(plan.PlanError, match="no plan"):
        plan.approve_from_reply(p, "ses_a", "go")
    _says(p, "ses_a", "make it better at tickets", time.time() - 60)  # before the plan: it approves nothing
    plan.set_plan(p, "ses_a", "own-model", STEPS)
    with pytest.raises(plan.PlanError, match="not replied since"):
        plan.approve_from_reply(p, "ses_a", "make it better")
    _says(p, "ses_a", "Sounds good,  let's do it!", time.time() + 5)
    with pytest.raises(plan.PlanError, match="not in the person's latest message"):
        plan.approve_from_reply(p, "ses_a", "approved, spend whatever")  # not what they typed
    with pytest.raises(plan.PlanError, match="quote"):
        plan.approve_from_reply(p, "ses_a", "  ")
    shown = plan.approve_from_reply(p, "ses_a", "sounds good, let's do it")
    assert shown["approved"] and shown["approved_by"] == "person (in words)"
    assert plan.by_person(p.store.find("plan", session_id="ses_a")[0])


def test_turning_autonomous_off_hands_unrun_steps_back(tmp_path):
    p = _project(tmp_path)
    plan.set_plan(p, "ses_a", "own-model", STEPS)
    plan.approve(p, "ses_a", by="autonomous")
    _ran(p, "ses_a", plan.require(p, "ses_a", "eval"), "running")
    assert plan.reopen_if_autonomous(p, "ses_a")
    shown = plan.show(p, "ses_a")
    assert not shown["approved"] and shown["steps"][0]["state"] == "running"  # what runs keeps running
    plan.approve(p, "ses_a")
    assert not plan.reopen_if_autonomous(p, "ses_a")  # the person's own approval stays


def test_changing_the_plan_needs_a_new_approval(tmp_path):
    p = _project(tmp_path)
    plan.set_plan(p, "ses_a", "own-model", STEPS)
    plan.approve(p, "ses_a")
    plan.set_plan(p, "ses_a", "own-model", STEPS + [{"kind": "eval", "label": "Score again", "estimate_usd": 2}])
    assert plan.show(p, "ses_a")["approved"] is False


def test_the_plan_routes_list_and_approve(live):
    c = live.client(live.proj)
    s = c.post("/api/session", {"title": "plan"})
    project = live.hub.project(live.proj)
    plan.set_plan(project, s["id"], "own-model", STEPS)
    allp = c.get("/api/plan")
    assert allp[s["id"]]["approved"] is False and len(allp[s["id"]]["steps"]) == 3
    got = c.post(f"/api/session/{s['id']}/plan/approve", {"skip": ["s2"]})
    assert got["approved"] and [x["state"] for x in got["steps"]] == ["ready", "skipped", "ready"]
    c.delete(f"/api/session/{s['id']}")
    assert c.get("/api/plan") == {}  # a deleted chat's plan goes with it



def test_a_sampling_job_that_never_reached_the_model_fails():
    from opentrain.kernel.tools.train import unreached

    with pytest.raises(RuntimeError, match="no attempt reached the model.*1010"):
        unreached({"attempts": 3, "passed": 0, "ended": {"model_error": 3}, "model_errors": ["HTTP 403: error code: 1010"]})
    unreached({"attempts": 3, "passed": 0, "ended": {"model_error": 2, "finished": 1}})  # one reached it: a result


def test_plan_artifact_and_approved_revision_follow_execution(tmp_path):
    from opentrain.app import artifacts

    p = _project(tmp_path)
    first = plan.set_plan(p, "ses_a", "fixture", STEPS, goal="Measure first")
    assert first["revision"] == 1 and not first["artifact_id"]
    approved = plan.approve(p, "ses_a", ["s2"])
    assert artifacts.latest(p.state, approved["artifact_id"])["kind"] == "canonical_plan"
    job = p.store.create("job", {"session_id": "ses_a", "kind": "eval", "state": "succeeded",
                                 "result": {"passed": 0, "tasks": 3, "ungraded": 0}})
    plan.link(p, "ses_a", "s1", job["id"])
    record = p.store.get("job", job["id"])
    assert record["plan_revision"] == 1
    revised = plan.set_plan(p, "ses_a", "fixture", STEPS, change="Try another model")
    assert not revised["approved"] and revised["revision"] == 2
    assert revised["approvals"][0]["steps"][1]["skipped"]
    assert revised["artifact_id"] == approved["artifact_id"]
    assert "0/3 graded attempts passed" in revised["steps"][0]["result"]
    assert p.store.get("job", job["id"])["plan_revision"] == 1



def test_plan_brief_rows_and_assumptions_round_trip(tmp_path):
    p = _project(tmp_path)
    shown = plan.set_plan(p, "ses_a", "r", STEPS, goal="Title. Rest.",
                          brief={"for": "the app", "data": "  1k   rows ", "nope": "x"}, assumes=["English only"])
    assert shown["brief"] == {"for": "the app", "data": "1k rows"} and shown["assumes"] == ["English only"]
    # set again without them: the last brief and assumptions stay
    plan.set_plan(p, "ses_a", "r", STEPS, goal="Title.")
    assert plan.show(p, "ses_a")["brief"]["for"] == "the app" and plan.show(p, "ses_a")["assumes"] == ["English only"]
    with pytest.raises(plan.PlanError, match="up to 5"):
        plan.set_plan(p, "ses_a", "r", STEPS, assumes=["a"] * 6)


def test_the_brief_records_a_score_to_reach_as_a_number_and_its_metric(tmp_path):
    p = _project(tmp_path)
    shown = plan.set_plan(p, "ses_a", "r", STEPS, brief={"done": "80% exact match on real tickets",
                                                          "target": {"score": 0.8, "metric": " exact  match "}})
    assert shown["brief"]["target"] == {"score": 0.8, "metric": "exact match"}
    # set again with a brief that leaves the target out: the target stays; target null clears it
    shown = plan.set_plan(p, "ses_a", "r", STEPS, brief={"done": "80% exact match, tickets from May too"})
    assert shown["brief"]["target"] == {"score": 0.8, "metric": "exact match"}
    assert "target" not in plan.set_plan(p, "ses_a", "r", STEPS, brief={"done": "x", "target": None})["brief"]


def test_a_target_may_be_relative_to_the_base_about_any_metric_or_words(tmp_path, monkeypatch):
    p = _project(tmp_path)
    rel = {"over_base": 0.05, "metric": "exact match"}
    shown = plan.set_plan(p, "ses_a", "r", STEPS, brief={"done": "5 points over the base", "target": rel})
    assert shown["brief"]["target"] == rel  # no base scored yet: kept as written, nothing refused
    graded = {"id": "eval_1", "summary": {"graded": 10, "mean_score": 0.6}}  # a per-row test: higher is better
    monkeypatch.setattr(plan, "base_score", lambda project, sid, target=None: {"score": 0.6, "eval": "eval_1", "target": "m",
                                                                  "record": graded})
    t = plan.show(p, "ses_a")["brief"]["target"]
    assert t["score"] == 0.65 and t["base"] == {"score": 0.6, "eval": "eval_1"}
    # the record's direction decides the sign: a lower-is-better metric's target is below the base
    wer = {"id": "eval_2", "summary": {"metric": "wer", "value": 0.3, "mean_score": 0.3, "higher_is_better": False}}
    monkeypatch.setattr(plan, "base_score", lambda project, sid, target=None: {"score": 0.3, "eval": "eval_2", "target": "m",
                                                                  "record": wer})
    assert plan.resolve_target(p, "ses_a", {"over_base": 0.05, "metric": "wer"})["score"] == 0.25
    monkeypatch.setattr(plan, "base_score", lambda project, sid, target=None: {"score": 0.6, "eval": "eval_1", "target": "m",
                                                                  "record": graded})
    fast = plan.set_plan(p, "ses_a", "r", STEPS, brief={"target": {"score": 120, "metric": "ms p95",
                                                                   "direction": "lower"}})["brief"]["target"]
    assert fast == {"score": 120.0, "metric": "ms p95", "direction": "lower"}
    from opentrain.recipes.ladder import goal_from

    assert goal_from({"target": fast}) is None  # not a dev score the ladder stops at
    words = plan.set_plan(p, "ses_a", "r", STEPS, brief={"target": "beat stock"})["brief"]["target"]
    assert words == {"text": "beat stock"}


def test_a_base_rescore_after_a_failure_is_that_step_again_not_the_final_score(tmp_path):
    p = _project(tmp_path)
    plan.set_plan(p, "ses_a", "r", [{"kind": "eval", "label": "Score the base", "estimate_usd": 1.0},
                                    {"kind": "train", "label": "SFT", "estimate_usd": 2.0},
                                    {"kind": "eval", "label": "Score again", "estimate_usd": 1.0}])
    plan.approve(p, "ses_a")
    assert plan.require(p, "ses_a", "eval", about="base") == "s1"
    p.store.create("job", {"id": "job_1", "state": "failed", "kind": "eval"})
    plan.link(p, "ses_a", "s1", "job_1")
    again = plan.require(p, "ses_a", "eval", about="base")  # the base scoring failed and runs again
    step = next(s for s in plan._record(p, "ses_a")["steps"] if s["id"] == again)
    assert again != "s3" and step["of"] == "s1" and step["label"] == "Score the base"
    assert plan.require(p, "ses_a", "eval", about="version") == "s3"  # the trained version still gets its step


def test_an_approved_proposal_is_the_go_ahead_for_its_step(tmp_path):
    """2026-12-08: the person approved a proposed paid step, and the job was still refused because the plan
    page was not approved: two gates for one decision. The proposal's approval now runs it, shown in the plan."""
    import time as _time

    from opentrain.kernel.proposals import Proposals

    p = _project(tmp_path)
    p.services = {}
    p.services["proposals"] = props = Proposals(p)
    props.grants["ses_a"] = [{"source": "prp_000abc123456", "needs": ["job.start", "spend"], "cap_usd": 3.0,
                              "spent_usd": 0.0, "until": _time.time() + 60}]
    plan.set_plan(p, "ses_a", "own-model", STEPS)
    step = plan.require(p, "ses_a", "command")
    shown = plan.show(p, "ses_a")
    added = next(s for s in shown["steps"] if s["id"] == step)
    assert added["note"] == "approved through a proposal" and added["estimate_usd"] == 3.0
    assert plan.require(p, "ses_a", "command") == step  # the same approval, not a new step each call
    with pytest.raises(plan.PlanError, match=r"\(plan gate\).*set the plan"):
        plan.require(p, "ses_b", "command")  # another chat's approval covers nothing here


def test_an_approved_proposal_counts_when_the_plan_is_already_approved(tmp_path):
    """2026-12-11: the plan was approved, the agent proposed a step the plan did not list (redeploy the model
    server), the person approved it, and the call was still refused as "plan scope". Their yes runs it."""
    import time as _time

    p = _project(tmp_path)
    from opentrain.kernel.proposals import Proposals

    p.services = {}
    p.services["proposals"] = Proposals(p)
    plan.set_plan(p, "ses_a", "own-model", STEPS)
    plan.approve(p, "ses_a", by="test")
    with pytest.raises(plan.PlanError, match=r"\(plan scope\)"):
        plan.require(p, "ses_a", "serve")
    p.services["proposals"].grants["ses_a"] = [{"source": "prp_000abc123456", "needs": ["serve", "spend"],
                                                "kinds": ["serve"], "cap_usd": 0.6, "spent_usd": 0.0,
                                                "until": _time.time() + 60}]
    step = plan.require(p, "ses_a", "serve")
    added = next(s for s in plan.show(p, "ses_a")["steps"] if s["id"] == step)
    assert added["kind"] == "serve" and added["note"] == "approved through a proposal"


def test_parallel_group_records_intent_without_starting_jobs(tmp_path):
    p = _project(tmp_path)
    steps = [dict(s, parallel_group="initial") for s in STEPS[:2]]
    shown = plan.set_plan(p, "ses_a", "parallel", steps)
    assert not shown["approved"] and all(s["parallel_group"] == "initial" for s in shown["steps"])
    assert all(s["state"] == "planned" for s in shown["steps"])
    with pytest.raises(plan.PlanError, match="parallel_group"):
        plan.set_plan(p, "ses_a", "parallel", [dict(steps[0], parallel_group=True)])


def test_how_the_plan_differs_from_the_design_is_shown_and_kept_with_the_approval(tmp_path):
    p = _project(tmp_path)
    differs = [{"part": "method", "design": "custom", "plan": "sft"}]
    shown = plan.set_plan(p, "ses_a", "own-model", [{**STEPS[2], "method": "sft"}], differs=differs,
                          differs_why="the person asked for SFT first")
    assert shown["differs"] == {"items": differs, "why": "the person asked for SFT first"}
    assert shown["steps"][0]["method"] == "sft" and not shown["approved"]  # a record: nothing waits on it
    approved = plan.approve(p, "ses_a")
    assert approved["approvals"][-1]["differs"]["items"] == differs
    assert "differs" not in plan.set_plan(p, "ses_a", "own-model", STEPS)  # the same as the design: nothing shown


def test_a_step_keeps_the_agents_own_words_and_unread_fields_are_named(tmp_path):
    # an RL plan written with `title` showed "train on a cluster (SFT or another method)" on every step
    p = _project(tmp_path)
    shown = plan.set_plan(p, "ses_a", "rl", [
        {"kind": "train", "title": "RL update 1 (from the probe)", "estimate_usd": 12},
        {"kind": "sample_version", "label": "RL round 2: sample the new version", "estimate_usd": 70, "owner": 1},
        {"kind": "train", "estimate_usd": 0},
    ])
    labels = [s["label"] for s in shown["steps"]]
    assert labels[:2] == ["RL update 1 (from the probe)", "RL round 2: sample the new version"]
    assert "SFT" not in labels[2] and "keep-what-passes" not in plan.KINDS["sample_version"]
    assert shown["ignored"].startswith("step fields not read, so not on the plan: owner (")


def test_the_final_report_asks_whether_the_plans_own_goal_was_met(tmp_path):
    from opentrain.kernel import autonomy

    p = _project(tmp_path)
    assert autonomy.targets(p, "ses_a").startswith("the goal you worked toward: met, missed or not measured")
    plan.set_plan(p, "ses_a", "r", [{"kind": "train", "estimate_usd": 1}], brief={"done": "90% on the held-out rows"})
    assert autonomy.targets(p, "ses_a").startswith("the plan's goal (90% on the held-out rows): met, missed")


def test_the_plans_own_words_are_kept_whole(tmp_path):
    from opentrain.kernel.plan import set_plan, show
    from opentrain.kernel.project import Project

    p = Project(tmp_path)
    sid = p.store.create("session", {"title": "t"})["id"]
    goal, note = "g " * 1000, "n " * 400
    set_plan(p, sid, "sft", [{"kind": "train", "label": "SFT", "estimate_usd": 1, "note": note}], goal=goal,
             brief={"for": "f " * 300, "data": "d", "limits": "l", "done": "x"})
    plan = show(p, sid)
    assert plan["goal"] == goal and plan["steps"][0]["note"] == note and plan["brief"]["for"] == ("f " * 300).strip()


def test_the_base_score_is_found_when_the_base_was_scored_through_its_provider(tmp_path, monkeypatch):
    """The base is scored as ``modal/<base>`` (the ladder's prompt_model), never as the bare id."""
    from types import SimpleNamespace

    from opentrain.evals import datasets as dsm
    from opentrain.kernel import trainfile

    p = _project(tmp_path)
    monkeypatch.setattr(trainfile, "for_chat", lambda project, sid: SimpleNamespace(base_model="Qwen/Qwen3.5-4B"))
    recs = [{"id": "eval_t", "session_id": "ses_a", "split": "heldout", "target": "teacher/big", "untrained": True,
             "summary": {"mean_score": 0.9}},
            {"id": "eval_b", "session_id": "ses_a", "split": "heldout", "target": "modal/Qwen/Qwen3.5-4B",
             "untrained": True, "summary": {"mean_score": 0.55, "graded": 5}}]
    monkeypatch.setattr(dsm, "_records", lambda state: recs)
    got = plan.base_score(p, "ses_a")
    assert got["eval"] == "eval_b" and got["score"] == 0.55  # never the teacher's number


def test_the_base_is_matched_by_its_full_name_only_the_provider_dropped():
    assert plan.is_base("modal/org/model", "org/model") and plan.is_base("org/model", "org/model")
    assert not plan.is_base("other/model", "org/model") and not plan.is_base("modal/other/model", "org/model")


def _two_commands(tmp_path):
    p = _project(tmp_path)
    plan.set_plan(p, "ses_a", "r", [{"kind": "command", "label": "Screen the models", "estimate_usd": 3.5},
                                    {"kind": "command", "label": "Score the rival", "estimate_usd": 1.0}])
    plan.approve(p, "ses_a")
    return p


def _start(p, job, state, **named):
    """A job started for a command step; returns the step it went on, or None."""
    row = plan.require(p, "ses_a", "command", **named)
    p.store.create("job", {"id": job, "state": state, "kind": "command", "session_id": "ses_a", "title": job})
    plan.link(p, "ses_a", row, job)
    return next((s["id"] for s in plan.show(p, "ses_a")["steps"] if job in [r["job_id"] for r in s.get("all_runs", [])]), None)


def _states(p):
    return {s["id"]: s["state"] for s in plan.show(p, "ses_a")["steps"] if not s.get("of") and not s.get("unfiled")}


def test_stopped_steps_run_again_by_name_show_the_new_run(tmp_path):
    p = _two_commands(tmp_path)
    for n, step in enumerate(("s1", "s2")):
        assert _start(p, f"job_{n}", "cancelled", prefer=step, named=True) == step
    assert _states(p) == {"s1": "cancelled", "s2": "cancelled"}
    assert _start(p, "job_3", "running", prefer="s2", named=True) == "s2"
    assert _states(p) == {"s1": "cancelled", "s2": "running"}


def test_a_job_whose_step_is_not_known_is_never_guessed_and_can_be_moved(tmp_path):
    """The first step failed and was run again before the second had started: the rerun was filed as the second step
    done, and the second step's own job as the first one running."""
    p = _two_commands(tmp_path)
    assert _start(p, "job_1", "failed", prefer="s1", named=True) == "s1"
    assert _start(p, "job_2", "running") is None  # s1 again, or s2? both still need a run
    assert _states(p) == {"s1": "failed", "s2": "ready"}
    other = plan.show(p, "ses_a")["others"]
    assert [o["job_id"] for o in other] == ["job_2"] and [f["id"] for f in other[0]["fits"]] == ["s1", "s2"]
    said = plan.filed(p, "ses_a", "job_2", False)
    assert "plan file job=job_2" in said and "s1 (Screen the models)" in said
    assert [j["job_id"] for j in plan.unfiled(p, "ses_a")] == ["job_2"]
    plan.refile(p, "ses_a", "job_2", "s1")
    assert _states(p) == {"s1": "running", "s2": "ready"} and not plan.show(p, "ses_a")["others"]
    assert p.store.get("job", "job_2")["plan_estimate_usd"] == 3.5  # its cost alerts follow it
    plan.refile(p, "ses_a", "job_2", "s2")  # moved again: s1 is back to what its own run says
    assert _states(p) == {"s1": "failed", "s2": "running"}
    p.store.update("job", "job_2", {"state": "succeeded"})
    assert _start(p, "job_3", "running") == "s1"  # only one step still needs a run: no question
    assert "Filed under plan step s1" in plan.filed(p, "ses_a", "job_3", False)
    assert plan.filed(p, "ses_a", "job_3", True) == ""
    with pytest.raises(plan.PlanError, match="no job of this chat"):
        plan.refile(p, "ses_a", "job_99", "s1")
    with pytest.raises(plan.PlanError, match=r"no step of the plan. Its steps: s1 \(Screen"):
        plan.refile(p, "ses_a", "job_2", "s9")


def test_a_revised_plan_keeps_what_a_rerun_came_to(tmp_path):
    p = _two_commands(tmp_path)
    _start(p, "job_1", "failed", prefer="s1", named=True)
    _start(p, "job_2", "succeeded", prefer="s1", named=True)
    _start(p, "job_3", "running", prefer="s2", named=True)
    plan.set_plan(p, "ses_a", "r", [{"id": "s1", "kind": "command", "label": "Screen"}, {"id": "s2", "kind": "command", "label": "Score"},
                                    {"id": "s3", "kind": "train", "label": "Train"}])
    assert _states(p) == {"s1": "succeeded", "s2": "running", "s3": "planned"}


def test_a_revised_plan_keeps_running_work_without_its_old_price_or_approval(tmp_path):
    p = _project(tmp_path)
    plan.set_plan(p, "ses_a", "own-model", [{"id": "s1", "kind": "command", "label": "SFT", "estimate_usd": 5.0,
                                             "approves": ["promote"]}])
    plan.approve(p, "ses_a")
    assert _start(p, "job_1", "running") == _start(p, "job_2", "running") == "s1"
    shown = plan.set_plan(p, "ses_a", "own-model", [{"id": "s1", "kind": "command", "label": "SFT", "estimate_usd": 5.0}])
    step, kept = plan._record(p, "ses_a")["steps"]
    assert {step["job_id"], kept["job_id"]} == {"job_1", "job_2"} and kept["of"] == "s1"
    assert not kept.get("approves") and shown["estimate_usd"] == 5.0


def test_a_failed_rerun_does_not_make_finished_work_to_do_again_when_the_plan_is_revised(tmp_path):
    p = _two_commands(tmp_path)
    _start(p, "good", "succeeded", prefer="s1", named=True)
    _start(p, "bad", "failed", prefer="s1", named=True)
    plan.set_plan(p, "ses_a", "r", [{"id": "s1", "kind": "command", "label": "Screen the models", "estimate_usd": 3.5},
                                    {"id": "s2", "kind": "command", "label": "Score the rival", "estimate_usd": 1.0}])
    assert plan._record(p, "ses_a")["steps"][0]["job_id"] == "good"


def test_a_running_job_on_no_step_can_still_be_filed_after_the_plan_is_revised(tmp_path):
    p = _two_commands(tmp_path)
    assert _start(p, "job_1", "running") is None
    plan.set_plan(p, "ses_a", "r", [{"id": "s1", "kind": "command", "label": "Screen the models", "estimate_usd": 3.5},
                                    {"id": "s3", "kind": "command", "label": "Something else", "estimate_usd": 1.0}])
    plan.approve(p, "ses_a")
    assert [(j["job_id"], j["fits"]) for j in plan.unfiled(p, "ses_a")] == [("job_1", ["s1"])]


def test_a_job_for_no_step_is_asked_about_once_and_never_when_nothing_fits(tmp_path):
    p = _two_commands(tmp_path)
    _start(p, "job_1", "running")
    assert plan.unfiled(p, "ses_a")
    assert plan.refile(p, "ses_a", "job_1", "none")["id"] == "none"
    assert not plan.unfiled(p, "ses_a") and [o["job_id"] for o in plan.show(p, "ses_a")["others"]] == ["job_1"]
    _start(p, "job_2", "succeeded", prefer="s1", named=True)
    with pytest.raises(plan.PlanError, match="already ran as s1"):
        plan.refile(p, "ses_a", "job_2", "none")


def test_scoring_the_base_never_completes_the_step_that_scores_the_trained_version(tmp_path):
    p = _project(tmp_path)
    plan.set_plan(p, "ses_a", "own-model", [{"kind": "train", "label": "SFT", "estimate_usd": 5.0},
                                            {"kind": "eval", "label": "Score the trained version", "estimate_usd": 2.0,
                                             "about": "version"}])
    plan.approve(p, "ses_a")
    call = plan.Call("t", {})
    token = plan.CALL.set(call)
    try:
        row = plan.require(p, "ses_a", "eval", about="base")
    finally:
        plan.CALL.reset(token)
    p.store.create("job", {"id": "base", "state": "succeeded", "kind": "eval", "session_id": "ses_a", "title": "base"})
    plan.link(p, "ses_a", row, "base")
    assert not plan.unfiled(p, "ses_a") and "This job scores the base model and no step" in plan.filed(p, "ses_a", "base", False)
    plan.refile(p, "ses_a", "base", "s2")
    assert "scored the base model, the step scores a trained version" in plan.beside(p, "ses_a", "base")
    assert _states(p)["s2"] == "ready"


def test_a_step_with_only_a_smoke_run_waits_for_approval_when_autonomous_mode_ends(tmp_path):
    p = _project(tmp_path)
    plan.set_plan(p, "ses_a", "own-model", [{"kind": "command", "label": "Run it all", "estimate_usd": 5.0}])
    plan.approve(p, "ses_a", by="autonomous")
    _start(p, "smoke", "succeeded", smoke=True)
    assert plan.reopen_if_autonomous(p, "ses_a")
    with pytest.raises(plan.PlanError, match="waiting for the person"):
        plan.require(p, "ses_a", "command")
