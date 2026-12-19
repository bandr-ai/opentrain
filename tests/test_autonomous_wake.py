"""After the plan's steps are done, an autonomous run is woken while improvement work is open and there is room:
what the wake-up says, when it goes on, and what ends it."""

from __future__ import annotations

import pytest
from test_autonomous import AUTO, STEP, _session, _synthetic
from test_engine_loop import _run
from test_engine_loop import _tools as _register

from opentrain.kernel import autonomy, worklist


@pytest.fixture(autouse=True)
def isolated(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "xdg"))


RECIPE = {"id": "r", "training": {"method": "sft"}, "options": [{"choice": "data", "values": ["a", "b"]}]}
def _ship(p, sid):
    """The ship step the work list adds to every recipe (kind ``final``)."""
    return next(i for i in worklist.record(p, sid)["items"] if i.get("kind") == "final")


def _done_plan(live, name, turns, shipped=False, done=None, target=None):
    """A chat whose approved plan has every step dropped, with a work list; its ship step is open unless
    ``shipped`` (then it is skipped with a sentence, so only the other items are open)."""
    from opentrain.kernel.plan import approve, set_plan

    c, s = _session(live, name, turns, **AUTO)
    p, _ = _register(live, live.proj)
    brief = {**({"done": done} if done else {}), **({"target": target} if target else {})}
    plan = set_plan(p, s["id"], "sft", [STEP], **({"brief": brief} if brief else {}))
    approve(p, s["id"], skip=[st["id"] for st in plan["steps"]])
    worklist.build(p, s["id"], RECIPE)
    if shipped:
        worklist.update(p, s["id"], _ship(p, s["id"])["id"], "not_run", reason="the pilot is the final model here")
    return c, s, p


def _room(monkeypatch, limit=None, left=None, spent=2.75):
    monkeypatch.setattr(worklist, "room", lambda project, sid: {
        "usd_limit": limit, "usd_left": left, "spent": spent, "seconds_left": None, "seconds_total": None})


def test_the_wake_up_leads_with_spend_and_room_then_the_delivery_step_and_what_is_untried(live, monkeypatch):
    _room(monkeypatch, limit=15.0, left=12.25)
    c, s, p = _done_plan(live, "w1", [["Trained the pick; done."]] * 6)
    _run(c, s["id"], "go")
    said = _synthetic(c, s["id"])
    assert said and said[0].startswith("Run still open: $2.75 spent, $12.25 of the $15.00 limit left.")
    first = said[0]
    ship = _ship(p, s["id"])["id"]
    assert first.index(f"Delivery step open: {ship}") < first.index("Untried or open:") and "w2 Try data: b" in first
    assert "what would most improve the result next" in first.lower() and "`plan end`" in first
    assert "record why" not in first.lower() and "lean toward" not in first.lower()


def test_with_a_limit_it_keeps_waking_while_another_job_is_affordable_and_hands_over_when_not(live, monkeypatch):
    from opentrain.kernel import costs

    _room(monkeypatch, limit=15.0, left=12.25)
    turns = [["Trained."], [{"tool": "echo", "input": {"text": "pilot"}}], ["Piloted."],
             [{"tool": "echo", "input": {"text": "more"}}], ["Done."], ["Done."], ["unused"]]
    c, s, _ = _done_plan(live, "w2", turns, shipped=True)
    _run(c, s["id"], "go")
    # work between wake-ups keeps it going; two in a row answered with words only end it
    assert len(_synthetic(c, s["id"])) == 4

    # no share of the limit is a cutoff: $0.50 left still wakes it while nothing measured costs more
    _room(monkeypatch, limit=15.0, left=0.5)
    c, s, _ = _done_plan(live, "w3", [["Trained."]] * 4, shipped=True)
    _run(c, s["id"], "go")
    assert _synthetic(c, s["id"])

    # the cheapest measured job costs more than what is left: no room, the best so far is handed over
    monkeypatch.setattr(costs, "measured", lambda project: {"run": {"usd": 1.2, "minutes": 9, "jobs": 3}})
    c, s, p = _done_plan(live, "w3b", [["Trained."]] * 4, shipped=True)
    _run(c, s["id"], "go")
    assert _synthetic(c, s["id"]) == []
    assert "no room for another job" in worklist.record(p, s["id"])["handed_over"]["label"]


def test_a_flat_last_step_is_shown_with_its_interval_and_never_ends_the_run(live, monkeypatch):
    _room(monkeypatch)
    flat = {"gain": 0.004, "beyond": False, "interval": (-0.02, 0.03), "level": 0.9, "dataset": "qa",
            "eval": "eval_2", "against": "eval_1"}
    monkeypatch.setattr(autonomy, "last_gain", lambda project, sid: flat)
    c, s, p = _done_plan(live, "w5", [["Trained."]] * 4)
    _run(c, s["id"], "go")
    said = _synthetic(c, s["id"])
    assert said and "no spend limit; the last step gained +0.004 on qa (90% interval -0.020 to +0.030)" in said[0]
    # what is untried stays in front of the agent: one flat step says nothing about a different idea
    assert f"Delivery step open: {_ship(p, s['id'])['id']}" in said[0] and "Untried or open:" in said[0] and "w2 Try data: b" in said[0]


def test_only_plan_end_ends_the_run_and_no_words_are_parsed(live, monkeypatch):
    _room(monkeypatch)
    # a phrase is not a decision: words alone only count toward the idle cap (two in a row)
    c, s, _ = _done_plan(live, "w6", [["Trained."], ["Nothing worth trying remains: three sizes scored the same."],
                                      ["unused"]])
    _run(c, s["id"], "go")
    assert len(_synthetic(c, s["id"])) == 2

    # the person's words are the agent's to read, never matched here
    c, s, _ = _done_plan(live, "w7", [["Trained."]] * 4)
    _run(c, s["id"], "No more than $15 please")
    assert _synthetic(c, s["id"])

    # the agent's own end, with its reason, stops the wake-ups; a job started after it reopens the run
    c, s, p = _done_plan(live, "w7b", [["Trained."]] * 4)
    assert worklist.end(p, s["id"], "three sizes scored the same; the data idea needs rows we do not have")
    _run(c, s["id"], "go")
    assert _synthetic(c, s["id"]) == []
    assert worklist.ended(p, s["id"])["reason"].startswith("three sizes")
    p.store.create("job", {"session_id": s["id"], "kind": "train", "state": "running"})
    assert worklist.ended(p, s["id"]) is None
    with pytest.raises(worklist.WorkError, match="say why"):
        worklist.end(p, s["id"], "  ")


def test_the_plans_structured_target_unmet_is_sent_back_with_the_room_left(live, monkeypatch):
    from opentrain.evals import frozen

    _room(monkeypatch, limit=15.0, left=10.0)
    c, s, p = _done_plan(live, "w8", [["Trained."]] * 4, done="at least 80% on the test",
                         target={"score": 0.8, "metric": "accuracy"})
    rec = worklist.record(p, s["id"])  # every item has an outcome: only the target keeps it going
    p.store.update("work", rec["id"], {"items": [{**i, "status": "not_run"} for i in rec["items"]]})
    # only the model picked on the scored final counts, never another model's or another test's best
    monkeypatch.setattr(frozen, "report", lambda state, sid: {"tests": [{"id": "t", "final": {
        "scored": True, "pick": "v1", "scores": {"v1": {"mean_score": 0.71, "eval": "eval_1"},
                                                  "teacher": {"mean_score": 0.93, "eval": "eval_t"}}}}]})
    _run(c, s["id"], "go")
    said = _synthetic(c, s["id"])
    assert said and "Your own rule isn't met: accuracy ≥ 0.8 (recorded best 0.710 against 0.800" in said[0]
    assert "missed by the record" in autonomy.targets(p, s["id"])


def test_a_lower_is_better_target_is_compared_the_right_way(live, monkeypatch):
    from opentrain.evals import frozen
    from opentrain.kernel.plan import set_plan

    c, s = _session(live, "w11", [["x"]], **AUTO)
    p, _ = _register(live, live.proj)
    set_plan(p, s["id"], "sft", [STEP], brief={"target": {"score": 5.0, "metric": "wer", "direction": "lower"}})
    for got, met in ((0.9, True), (1.1, True), (6.0, False)):  # percentage points throughout: never rescaled
        monkeypatch.setattr(frozen, "report", lambda state, sid, got=got: {"tests": [{"id": "t", "final": {
            "scored": True, "pick": "v1", "scores": {"v1": {"mean_score": got, "eval": "e"}}}}]})
        assert autonomy.target_check(p, s["id"])["met"] is met


def test_a_rule_that_names_no_score_is_not_read_as_one(live):
    from opentrain.kernel.plan import set_plan

    c, s = _session(live, "w10", [["x"]], **AUTO)
    p, _ = _register(live, live.proj)
    set_plan(p, s["id"], "sft", [STEP], brief={"done": "under 50 ms per call, over 2 GB fine"})
    assert autonomy.target_check(p, s["id"]) is None


def test_the_work_nudge_text_names_items_and_next_once():
    items = [{"id": "w2", "kind": "option", "title": "Try lr: 1e-4"},
             {"id": "w9", "kind": "final", "title": "deliver the strongest validated result"}]
    text = autonomy.work_nudge(items, "$1.00 spent, no spend limit", buys="$9 buys ~20 runs.",
                               next_up=[{"title": "Try lr: 1e-4"}, {"title": "Bigger model"}])
    assert text.startswith("Run still open: $1.00 spent, no spend limit. $9 buys ~20 runs. Delivery step open: w9")
    assert text.count("Try lr: 1e-4") == 1 and "Bigger model" in text


def test_the_final_reports_scores_carry_the_recorded_interval(monkeypatch):
    from opentrain.evals import datasets, frozen

    rows = lambda scores: [{"id": f"r{i}", "score": x} for i, x in enumerate(scores)]  # noqa: E731
    recs = {"e_pick": {"id": "e_pick", "rows": rows([1] * 18 + [0] * 2)},
            "e_base": {"id": "e_base", "rows": rows([1] * 8 + [0] * 12)}}
    monkeypatch.setattr(frozen, "report", lambda state, sid: {"tests": [{"id": "t1", "final": {
        "scored": True, "pick": "v2", "scores": {"v2": {"eval": "e_pick", "mean_score": 0.9},
                                                  "base": {"eval": "e_base", "mean_score": 0.4}}}}]})
    monkeypatch.setattr(frozen, "report_line", lambda state, sid: "t1: v2 (pick) 0.900; base 0.400")
    monkeypatch.setattr(datasets, "get", lambda state, eid: recs[eid])
    project = type("P", (), {"state": None})()
    line = autonomy.scores(project, "s")
    assert "v2 vs base on t1: +0.500 (90% interval" in line and "beyond noise" in line
    assert "a gain you call real goes with its interval" in line
