"""The work list: what a filed recipe proposed to try gets an item, and every item ends with a status the record backs."""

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


def test_what_the_recipe_proposes_is_an_item_and_unsupported_fields_are_not_run(tmp_path):
    p = _project(tmp_path)
    fit = {"not_applied": [{"setting": "num_generations", "value": 8, "why": "not on this trainer"}]}
    w = worklist.build(p, "ses_a", RECIPE, fit)
    kinds = [(i["kind"], i["status"]) for i in w["items"]]
    # data steps, settings, the baseline and the eval run anyway: they are not items to tick off
    assert kinds == [("main", "proposed"), ("option", "proposed"), ("option", "proposed"),
                     ("unsupported", "not_run"), ("unsupported", "not_run"), ("final", "proposed")]
    assert w["items"][3]["reason"] == "unsupported: training.reward"
    assert w["items"][4]["reason"] == "unsupported: settings.num_generations"
    assert w["items"][5]["title"] == worklist.SHIP_TITLE
    assert "all the" not in worklist.SHIP_DETAIL.lower()  # the delivery step prescribes no method or data share
    lines = worklist.report_lines(p, "ses_a")
    assert lines[0] == "Delivered: nothing scored; delivery step not done: not started"
    assert "w1 Main plan: sft on org/base: not done" in lines[2]
    assert any("not_run (unsupported: training.reward)" in ln for ln in lines)


def test_the_recipe_check_keeps_the_fields_it_does_not_read():
    payload = {"goal": "g", "datasets": [{"name": "d", "url": "https://x.org/d", "format": "multi-turn"}],
               "training": {"method": "rl", "why": "w", "reward": {"ok": 2, "bad": -1}},
               "sources": [{"claim": "c", "url": "https://x.org/p"}], "eval": "held-out rows", "rollouts": 4}
    r = D.check(payload)
    assert set(r.unread) == {"rollouts", "training.reward", "datasets[0].format"}
    assert "training.reward" in D.render(r)


def test_scored_needs_something_behind_it_and_nothing_else_needs_proof(tmp_path):
    p = _project(tmp_path)
    worklist.build(p, "ses_a", RECIPE)
    with pytest.raises(worklist.WorkError, match="nothing bound to this item"):
        worklist.update(p, "ses_a", "w1", "scored")
    with pytest.raises(worklist.WorkError, match="nothing bound to this item"):
        worklist.update(p, "ses_a", "w1", "scored", evidence=["eval:eval_none"])
    _eval(p, "eval_a", 0.7)
    it = worklist.update(p, "ses_a", "w1", "scored", evidence=["eval:eval_a"], outcome="won")
    assert it["status"] == "scored" and it["evidence"][0]["mean_score"] == 0.7
    # every other status takes one plain sentence: no refs, no type checks, no budget or time rule
    with pytest.raises(worklist.WorkError, match="say why in a sentence"):
        worklist.update(p, "ses_a", "w2", "not_run")
    assert worklist.update(p, "ses_a", "w2", "not_run", reason="plateaued at two sizes")["status"] == "not_run"
    it = worklist.update(p, "ses_a", "w3", "deferred", reason="budget", evidence=["spend", "said:whatever"])
    assert it["status"] == "deferred" and [e["type"] for e in it["evidence"]] == ["note", "note"]
    assert worklist.update(p, "ses_a", "w4", "replaced", reason="their own rows are better")["status"] == "replaced"
    assert worklist.update(p, "ses_a", "w1", "failed", reason="the trainer rejected the setting")["status"] == "failed"
    assert worklist.update(p, "ses_a", "w5", "inconclusive", reason="too few rows to tell")["status"] == "inconclusive"
    assert worklist.update(p, "ses_a", "w2", "done")["status"] == "done"  # done needs no reason


def test_statuses_follow_the_jobs_bound_to_each_item(tmp_path):
    p = _project(tmp_path)
    worklist.build(p, "ses_a", RECIPE)
    job = p.store.create("job", {"session_id": "ses_a", "kind": "train", "state": "running"})
    assert worklist.job_started(p, "ses_a", "w2", job["id"]) == "w2"
    assert worklist.shown(p, "ses_a")["items"][1]["status"] == "running"
    _eval(p, "eval_a", 0.6)
    p.store.update("job", job["id"], {"state": "succeeded", "result": {"eval": "eval_a"}})
    it = worklist.shown(p, "ses_a")["items"][1]
    assert it["status"] == "scored" and it["evidence"][0]["eval"] == "eval_a"
    bad = p.store.create("job", {"session_id": "ses_a", "kind": "train", "state": "failed"})
    worklist.job_started(p, "ses_a", "w3", bad["id"])
    assert worklist.shown(p, "ses_a")["items"][2]["status"] == "failed"
    # an item the agent set aside runs again when a job of its starts; a success with no eval is done, not scored
    worklist.update(p, "ses_a", "w1", "deferred", reason="later")
    again = p.store.create("job", {"session_id": "ses_a", "kind": "command", "state": "succeeded"})
    worklist.job_started(p, "ses_a", "w1", again["id"])
    assert worklist.shown(p, "ses_a")["items"][0]["status"] == "done"
    # a bound job that succeeded is enough for the agent's own scored
    assert worklist.update(p, "ses_a", "w1", "scored", outcome="kept")["status"] == "scored"


def test_the_delivery_step_closes_on_a_registered_version_or_a_sentence(tmp_path):
    from opentrain.evals.registry import Registry

    p = _project(tmp_path)
    worklist.build(p, "ses_a", RECIPE)
    final = worklist.shown(p, "ses_a")["items"][-1]
    assert final["kind"] == "final" and not final["done"] and "bring_back" not in final
    assert final["id"] in [i["id"] for i in worklist.open_items(p, "ses_a")]
    job = p.store.create("job", {"session_id": "ses_a", "kind": "train", "state": "succeeded"})
    worklist.job_started(p, "ses_a", final["id"], job["id"])
    final = worklist.shown(p, "ses_a")["items"][-1]
    assert final["status"] == "running" and not final["done"] and final["unshipped"]  # no version yet
    v = Registry(p.state).add(run_id=None, base_model="org/base", backend="modal", checkpoint="c",
                              training_job_id=job["id"])
    final = worklist.shown(p, "ses_a")["items"][-1]
    assert final["status"] == "scored" and final["done"] and final["version"] == v.version
    assert worklist.report_lines(p, "ses_a")[0] == f"Delivered: delivery step ({v.version})"


def test_a_skipped_delivery_step_says_the_best_so_far_and_why(tmp_path):
    p = _project(tmp_path)
    worklist.build(p, "ses_a", RECIPE)
    _eval(p, "eval_a", 0.6)
    worklist.update(p, "ses_a", "w2", "scored", evidence=["eval_a"])
    final = worklist.shown(p, "ses_a")["items"][-1]["id"]
    worklist.update(p, "ses_a", final, "not_run", reason="the pilot is the best model: more data hurt it")
    assert final not in [i["id"] for i in worklist.open_items(p, "ses_a")]
    line = worklist.report_lines(p, "ses_a")[0]
    assert line.startswith("Delivered: best so far: eval_a 0.6 on d (Try base model: org/other")
    assert line.endswith("delivery step not done: the pilot is the best model: more data hurt it")


def test_a_job_binds_only_to_the_item_its_call_names_never_by_its_name_or_command(tmp_path):
    p = _project(tmp_path)
    worklist.build(p, "ses_a", RECIPE)
    assert not hasattr(worklist, "infer")
    job = p.store.create("job", {"session_id": "ses_a", "kind": "command", "state": "running"})
    # a command naming an option's value, a final run, or an item id binds nothing
    for hint in ("python train.py --base other/family", "the final run, all the data", "rerun of w3"):
        assert worklist.job_started(p, "ses_a", None, job["id"], hint=hint) is None
    assert all(not i["jobs"] for i in worklist.record(p, "ses_a")["items"])
    assert worklist.job_started(p, "ses_a", "w2", job["id"]) == "w2"
    # a plan step binds the one item that runs under it, and nothing when none or several do
    assert worklist.job_started(p, "ses_a", "s9", job["id"]) is None


def test_planned_numbers_show_beside_what_was_built(tmp_path):
    p = _project(tmp_path)
    recipe = {**RECIPE, "data_steps": ["generate 2,000 rows with a teacher"],
              "training": {**RECIPE["training"], "settings": {"lr": 1e-4, "epochs": 3}}}
    worklist.build(p, "ses_a", recipe)
    main = worklist.record(p, "ses_a")["items"][0]
    assert main["planned"] == [{"what": "row", "value": 2000}, {"what": "epoch", "value": 3}]  # lr is a rate
    job = p.store.create("job", {"session_id": "ses_a", "kind": "command", "state": "succeeded",
                                 "result": {"rows": 1990}})
    worklist.job_started(p, "ses_a", "w1", job["id"])
    # shown whatever the gap: information, no cutoff
    assert worklist.shown(p, "ses_a")["items"][0]["short"] == ["planned 2000 row, built 1990"]
    it = worklist.update(p, "ses_a", "w1", "scored", evidence=[job["id"]], built="1 epoch")
    assert it["short"] == ["planned 2000 row, built 1990", "planned 3 epoch, built 1"]
    assert any("planned 3 epoch, built 1" in ln for ln in worklist.report_lines(p, "ses_a"))


def test_gaps_the_recipe_admits_become_proposed_items(tmp_path):
    p = _project(tmp_path)
    w = worklist.build(p, "ses_a", {**RECIPE, "gaps": "The system prompt is unknown. Label noise not measured"})
    gaps = [i for i in w["items"] if i["kind"] == "gap"]
    assert [(i["title"], i["status"]) for i in gaps] == [("Gap: The system prompt is unknown", "proposed"),
                                                         ("Gap: Label noise not measured", "proposed")]


def test_best_lists_each_tests_leader_and_reads_direction_from_the_record(tmp_path):
    p = _project(tmp_path)
    worklist.build(p, "ses_a", RECIPE)
    d = p.state / "evals"
    d.mkdir(parents=True, exist_ok=True)
    recs = (("eval_a", "test", 0.30, 1, {"direction": "lower"}), ("eval_b", "test", 0.20, 2, {"direction": "lower"}),
            # a scorer-command test: its own higher_is_better says lower is better (a word error rate)
            ("eval_c", "wer", 9.0, 3, {"summary_extra": {"metric": "wer", "higher_is_better": False}}),
            ("eval_d", "wer", 4.0, 4, {"summary_extra": {"metric": "wer", "higher_is_better": False}}))
    for eid, ds, score, t, extra in recs:
        summary = {"mean_score": score, **extra.pop("summary_extra", {})}
        (d / f"{eid}.json").write_text(json.dumps({"id": eid, "dataset": ds, "target": eid, "split": "heldout",
                                                   "time": t, "summary": summary, "rows": [], **extra}))
    for item, eid in (("w1", "eval_a"), ("w2", "eval_b"), ("w3", "eval_c"), ("w5", "eval_d")):
        worklist.update(p, "ses_a", item, "scored", evidence=[eid])
    tops = {t["dataset"]: t for t in worklist.best(p, "ses_a")}
    assert tops["test"]["eval"] == "eval_b" and tops["wer"]["eval"] == "eval_d"  # lower wins on both
    assert [t["dataset"] for t in worklist.best(p, "ses_a")] == ["wer", "test"]  # one per test, none chosen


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
    # _eval records carry no direction field: nothing says which is better, so the newest is listed, marked
    assert out["best"][0]["direction"] == "unknown"
    assert out["label"].startswith("Best usable results so far") and "direction unknown" in out["label"]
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


def test_an_unpaid_job_still_binds_to_the_item_its_call_named(tmp_path):
    """No plan step (a free job): the item the call named still gets the job, and one with no item and no match
    binds to nothing."""
    from opentrain.kernel.tools.train import _plan_link

    p = _project(tmp_path)
    worklist.build(p, "ses_a", RECIPE)
    named = p.store.create("job", {"session_id": "ses_a", "kind": "command", "state": "running", "title": "probe"})
    _plan_link(SimpleNamespace(project=p, session_id="ses_a", for_item="w5"), None, named)
    loose = p.store.create("job", {"session_id": "ses_a", "kind": "command", "state": "running", "title": "probe"})
    _plan_link(SimpleNamespace(project=p, session_id="ses_a", for_item=None), None, loose, hint="python probe.py")
    by = {i["id"]: i["jobs"] for i in worklist.record(p, "ses_a")["items"]}
    assert by["w5"] == [named["id"]] and not any(loose["id"] in j for j in by.values())
