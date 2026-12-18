"""The work list: every part of a filed recipe gets an item, and every item ends with a status the record backs."""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from opentrain.kernel import plan, worklist
from opentrain.kernel.store import Store
from opentrain.recipes import design as D

RECIPE = {"id": "r1", "base_model": "org/base", "training": {"method": "sft", "settings": {"lr": 1e-4}, "why": "w"},
          "options": [{"choice": "base model", "values": ["org/base", "org/other", "other/family"]}],
          "data_steps": ["generate rows with a teacher"], "baseline": {"option": "the base with a prompt"},
          "eval": "held-out rows, exact match", "unread": {"training.reward": "-1 to +2 per turn"}}


def _project(tmp_path):
    store = Store(tmp_path / ".opentrain")
    p = SimpleNamespace(state=tmp_path / ".opentrain", store=store, session=lambda sid: store.get("session", sid),
                        services={})
    store.create("session", {"id": "ses_a", "title": "a"})
    return p


def _eval(p, eid, score, rows=None):
    d = p.state / "evals"
    d.mkdir(parents=True, exist_ok=True)
    (d / f"{eid}.json").write_text(json.dumps({"id": eid, "dataset": "d", "target": eid, "split": "train",
                                               "summary": {"mean_score": score}, "rows": rows or []}))


def _say(p, text):
    m = p.store.create("message", {"session_id": "ses_a", "role": "user"})
    p.store.create("part", {"session_id": "ses_a", "message_id": m["id"], "type": "text", "text": text})


def test_every_part_of_the_recipe_is_an_item_and_unsupported_fields_are_not_run(tmp_path):
    p = _project(tmp_path)
    fit = {"not_applied": [{"setting": "num_generations", "value": 8, "why": "not on this trainer"}]}
    w = worklist.build(p, "ses_a", RECIPE, fit)
    kinds = [(i["kind"], i["status"]) for i in w["items"]]
    assert kinds == [("main", "proposed"), ("option", "proposed"), ("option", "proposed"), ("data_step", "proposed"),
                     ("settings", "proposed"), ("baseline", "proposed"), ("eval", "proposed"),
                     ("unsupported", "not_run"), ("unsupported", "not_run")]
    assert w["items"][7]["reason"] == "unsupported: training.reward"
    assert w["items"][8]["reason"] == "unsupported: settings.num_generations"
    lines = worklist.report_lines(p, "ses_a")
    assert "w1 Main plan: sft on org/base: not done" in lines[1]
    assert any("not_run (unsupported: training.reward)" in ln for ln in lines)


def test_the_recipe_check_keeps_the_fields_it_does_not_read():
    payload = {"goal": "g", "datasets": [{"name": "d", "url": "https://x.org/d", "format": "multi-turn"}],
               "training": {"method": "rl", "why": "w", "reward": {"ok": 2, "bad": -1}},
               "sources": [{"claim": "c", "url": "https://x.org/p"}], "eval": "held-out rows", "rollouts": 4}
    r = D.check(payload)
    assert set(r.unread) == {"rollouts", "training.reward", "datasets[0].format"}
    assert "training.reward" in D.render(r)


def test_a_finished_status_needs_the_record_behind_it(tmp_path):
    p = _project(tmp_path)
    worklist.build(p, "ses_a", RECIPE)
    with pytest.raises(worklist.WorkError, match="attach the score"):
        worklist.update(p, "ses_a", "w1", "scored")
    with pytest.raises(worklist.WorkError, match="attach the score"):
        worklist.update(p, "ses_a", "w1", "scored", evidence=["eval:eval_none"])
    _eval(p, "eval_a", 0.7)
    it = worklist.update(p, "ses_a", "w1", "scored", evidence=["eval:eval_a"], outcome="won")
    assert it["status"] == "scored" and it["evidence"][0]["mean_score"] == 0.7
    job = p.store.create("job", {"session_id": "ses_a", "state": "succeeded"})
    with pytest.raises(worklist.WorkError, match="job this refers to"):
        worklist.update(p, "ses_a", "w4", "failed", evidence=[f"job:{job['id']}"])
    bad = p.store.create("job", {"session_id": "ses_a", "state": "failed"})
    assert worklist.update(p, "ses_a", "w4", "failed", evidence=[bad["id"]])["status"] == "failed"


def test_a_skip_reason_must_point_at_something_in_the_record(tmp_path):
    p = _project(tmp_path)
    worklist.build(p, "ses_a", RECIPE)
    with pytest.raises(worklist.WorkError, match="attach what the reason rests on"):
        worklist.update(p, "ses_a", "w2", "not_run", reason="compute")
    with pytest.raises(worklist.WorkError, match="no spend limit"):
        worklist.update(p, "ses_a", "w2", "not_run", reason="budget", evidence=["spend"])
    with pytest.raises(worklist.WorkError, match="no time limit"):
        worklist.update(p, "ses_a", "w2", "deferred", reason="time", evidence=["time"])
    with pytest.raises(worklist.WorkError, match="no scored or failed result"):
        worklist.update(p, "ses_a", "w2", "not_run", reason="redundant", evidence=["item:w1"])
    _eval(p, "eval_a", 0.7)
    worklist.update(p, "ses_a", "w1", "scored", evidence=["eval_a"])
    it = worklist.update(p, "ses_a", "w2", "not_run", reason="the main pilot already covers this family",
                         evidence=["item:w1"])
    assert it["status"] == "not_run" and it["evidence"] == [{"type": "item", "id": "w1", "status": "scored"}]
    _say(p, "please do not generate any data with a teacher")
    with pytest.raises(worklist.WorkError, match="replaced it"):
        worklist.update(p, "ses_a", "w4", "replaced", reason="they said no", evidence=["said:do not generate"])
    with pytest.raises(worklist.WorkError, match="not the person's words"):
        worklist.update(p, "ses_a", "w4", "replaced", by="their rows", reason="r", evidence=["said:use only gold"])
    it = worklist.update(p, "ses_a", "w4", "replaced", by="their own rows", reason="they said no",
                         evidence=["said:do not generate any data"])
    assert it["by"] == "their own rows"


def test_budget_is_a_reason_only_when_little_is_left(tmp_path, monkeypatch):
    p = _project(tmp_path)
    worklist.build(p, "ses_a", RECIPE)
    left = {"usd_left": 6.0, "usd_limit": 10.0, "spent": 4.0, "seconds_left": None, "seconds_total": None}
    monkeypatch.setattr(worklist, "room", lambda project, sid: dict(left))
    with pytest.raises(worklist.WorkError, match="still room"):
        worklist.update(p, "ses_a", "w3", "deferred", reason="budget", evidence=["spend"])
    left["usd_left"] = 1.0
    assert worklist.update(p, "ses_a", "w3", "deferred", reason="budget", evidence=["spend"])["status"] == "deferred"
    assert not worklist.has_room(left)


def test_a_loss_within_noise_is_inconclusive_and_carries_to_next_to_try(tmp_path, monkeypatch):
    p = _project(tmp_path)
    worklist.build(p, "ses_a", RECIPE)
    _eval(p, "eval_a", 0.70)
    _eval(p, "eval_b", 0.68)
    monkeypatch.setattr(worklist, "within_noise", lambda project, a, b: (a, b) == ("eval_b", "eval_a"))
    it = worklist.update(p, "ses_a", "w2", "scored", evidence=["eval:eval_b"], outcome="lost", against="eval:eval_a")
    assert it["status"] == "inconclusive" and it["outcome"] == "lost by less than noise"
    assert [e["title"] for e in worklist.next_to_try(p, "ses_a")] == [it["title"], "training.reward: -1 to +2 per turn"]
    # the next recipe filed in this chat keeps what is left to try, with the items left open
    worklist.build(p, "ses_a", {**RECIPE, "id": "r2", "options": []})
    nxt = worklist.next_to_try(p, "ses_a")
    carried = [e for e in nxt if e["from"] == "r1"]
    assert carried[0] == {"title": "Main plan: sft on org/base", "status": "not done", "from": "r1"}
    assert {"title": it["title"], "status": "inconclusive", "from": "r1"} in carried


def test_the_best_scored_result_is_handed_over_labelled(tmp_path):
    p = _project(tmp_path)
    worklist.build(p, "ses_a", RECIPE)
    assert "nothing scored yet" in worklist.hand_over(p, "ses_a", "the time limit was reached")["label"]
    _eval(p, "eval_a", 0.6)
    _eval(p, "eval_b", 0.8)
    worklist.update(p, "ses_a", "w1", "scored", evidence=["eval_a"])
    worklist.update(p, "ses_a", "w2", "scored", evidence=["eval_b"])
    out = worklist.hand_over(p, "ses_a", "the time limit was reached")
    assert out["best"]["item"] == "w2" and out["label"].startswith("Best usable result so far")
    assert out["label"] in worklist.report_lines(p, "ses_a")


STEPS = [{"kind": "eval", "label": "Score the base", "estimate_usd": 1.0},
         {"kind": "train", "label": "SFT, recipe's pick", "estimate_usd": 2.0},
         {"kind": "train", "label": "SFT, option b", "estimate_usd": 2.0}]


def test_a_job_is_bound_to_the_step_or_item_that_launched_it(tmp_path):
    p = _project(tmp_path)
    plan.set_plan(p, "ses_a", "r", STEPS)
    plan.approve(p, "ses_a")
    assert plan.require(p, "ses_a", "train", prefer="s3") == "s3"  # not the first open train step
    worklist.build(p, "ses_a", RECIPE)
    job = p.store.create("job", {"session_id": "ses_a", "kind": "train", "state": "running"})
    plan.link(p, "ses_a", "s3", job["id"])
    worklist.job_started(p, "ses_a", "w2", job["id"], "s3")
    it = worklist.record(p, "ses_a")["items"][1]
    assert it["status"] == "running" and it["jobs"] == [job["id"]] and it["step"] == "s3"
    assert worklist.step_for(p, "ses_a", "w2") == "s3" and worklist.step_for(p, "ses_a", "s2") == "s2"
    assert plan.require(p, "ses_a", "train", prefer="s3") == "s2"  # its step has a job: the next open one


def test_paid_operations_take_an_item_argument():
    from opentrain.kernel.tool import Registry
    from opentrain.kernel.tools import add_all

    reg = add_all(Registry())
    for name in worklist.BINDS:
        t = reg.tools[name]
        assert t.binds and "item" in t.schema["properties"], name
    assert "item" in reg.tools["plan"].actions
