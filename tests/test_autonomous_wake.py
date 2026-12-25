"""After the plan's steps are done, an autonomous run is woken while improvement work is open and there is room:
what the wake-up says, when it goes on, and what ends it."""

from __future__ import annotations

import time

import pytest
from test_autonomous import AUTO, STEP, _session, _synthetic
from test_autonomous import _tools as _calls
from test_engine_loop import _run
from test_engine_loop import _tools as _register

from opentrain.kernel import autonomy, worklist


@pytest.fixture(autouse=True)
def isolated(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "xdg"))

    async def no_watch(runner):
        """The watch runs when a test says so: its first round, at the server's start, could land inside a test."""

    monkeypatch.setattr("opentrain.kernel.loop.Runner._watch_deadlines", no_watch)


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
    assert "`plan end`" in first and "what would most improve" not in first.lower()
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
    assert said and ("no spend limit; newest trained version eval_2 against the best earlier eval_1 on qa (same "
                     "rows, grader and settings): +0.004 in the metric's better direction (90% interval -0.020 to "
                     "+0.030)") in said[0]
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


def test_plan_end_stops_the_push_even_with_steps_left_and_no_work_list(live):
    """The reminder said "to end the run, use `plan end`", but `plan end` failed with no work list and the push
    ignored an end anyway: two more pushes followed. Through the real tools: plan set, plan end, then a question."""
    step = {"kind": "eval", "label": "Score the base", "estimate_usd": 1}  # no training: no data review agent
    turns = lambda end: [[{"tool": "plan_set", "input": {"recipe": "sft", "steps": [step]}}],  # noqa: E731
                         *([[{"tool": "plan_end", "input": {"reason": "the base already meets their bar"}}]]
                           if end else []), ["Shall I train anyway?"], ["unused"], ["unused"]]
    c, s = _session(live, "w30", turns(False), **AUTO)
    _run(c, s["id"], "go")
    assert _synthetic(c, s["id"])  # without an end, a question to nobody with a step left is pushed on
    c, s = _session(live, "w31", turns(True), **AUTO)
    _run(c, s["id"], "go")
    end = next(t for t in _calls(c, s["id"]) if t["name"] == "plan_end")
    assert end["state"] == "completed" and "Recorded" in end["output"]
    assert _synthetic(c, s["id"]) == []


def test_the_plans_structured_target_unmet_is_sent_back_with_the_room_left(live, monkeypatch):

    _room(monkeypatch, limit=15.0, left=10.0)
    c, s, p = _done_plan(live, "w8", [["Trained."]] * 4, done="at least 80% on the test",
                         target={"score": 0.8, "metric": "pass_rate", "unit": "fraction"})
    rec = worklist.record(p, s["id"])  # every item has an outcome: only the target keeps it going
    p.store.update("work", rec["id"], {"items": [{**i, "status": "not_run"} for i in rec["items"]]})
    # only the model picked on the scored final counts, never another model's or another test's best
    _final(monkeypatch, [("t", "qa", {"v1": _score("eval_1", 0.71, pass_rate=0.71),
                                      "teacher": _score("eval_t", 0.93, pass_rate=0.93)})])
    _run(c, s["id"], "go")
    said = _synthetic(c, s["id"])
    assert said and "The plan's target is not met by the record: pass_rate ≥ 0.8 (the final pick's 0.710 against 0.800" in said[0]
    assert "ship and say" not in said[0]  # the facts; whether to stop is the agent's call (`plan end`)
    assert "missed by the record" in autonomy.targets(p, s["id"])


def _score(eid, mean, **kw):
    return {"eval": eid, "mean_score": mean, **kw}


def _final(monkeypatch, tests, records=None):
    """Scored frozen finals ``[(test id, dataset, {model: recorded score})]``, the first model the pick; the eval
    records come from ``records`` (by eval id), else a per-row record with nothing but its grades."""
    from opentrain.evals import datasets, frozen

    monkeypatch.setattr(frozen, "report", lambda state, sid: {"tests": [
        {"id": tid, "dataset": ds, "final": {"scored": True, "pick": next(iter(sc)), "picks": [next(iter(sc))],
                                            "scores": sc}} for tid, ds, sc in tests]})
    monkeypatch.setattr(datasets, "get", lambda state, eid: (records or {}).get(eid)
                        or {"id": eid, "summary": {"mean_score": 0.5, "graded": 10}})


def _target(live, name, target):
    from opentrain.kernel.plan import set_plan

    c, s = _session(live, name, [["x"]], **AUTO)
    p, _ = _register(live, live.proj)
    set_plan(p, s["id"], "sft", [STEP], brief={"target": target})
    return p, s["id"]


def test_a_lower_is_better_target_is_compared_the_right_way(live, monkeypatch):
    p, sid = _target(live, "w11", {"score": 5.0, "metric": "wer", "direction": "lower", "unit": "points"})
    for got, met in ((0.9, True), (1.1, True), (6.0, False)):  # percentage points throughout: never rescaled
        _final(monkeypatch, [("t", "speech", {"v1": _score("e", got, metric="wer", value=got, unit="points")})],
               {"e": {"id": "e", "summary": {"mean_score": got, "metric": "wer", "value": got}}})
        assert autonomy.target_check(p, sid)["met"] is met


def test_the_target_is_read_on_the_test_recording_its_metric(live, monkeypatch):
    """Two scored tests, accuracy 0.71 and a latency scorer 0.95: an accuracy target reads the accuracy test only,
    and a target no test records is not measured (never compared with another metric's number)."""
    lat = {"id": "e_lat", "summary": {"mean_score": 0.95, "metric": "latency ms", "value": 0.95,
                                      "higher_is_better": False}}
    tests = [("acc", "qa", {"v1": _score("e_acc", 0.71, pass_rate=0.71)}),
             ("lat", "speed", {"v1": _score("e_lat", 0.95, metric="latency ms", value=0.95,
                                            higher_is_better=False, unit="ms")})]
    p, sid = _target(live, "w12", {"score": 0.8, "metric": "pass_rate", "unit": "fraction"})
    _final(monkeypatch, tests, {"e_lat": lat})
    c = autonomy.target_check(p, sid)
    assert c["met"] is False and c["have"] == pytest.approx(0.71) and c["eval"] == "e_acc"
    p, sid = _target(live, "w13", {"score": 300, "metric": "latency ms", "unit": "ms"})  # direction: the record's
    assert autonomy.target_check(p, sid)["met"] is True and "≤ 300" in autonomy.target_check(p, sid)["rule"]
    # a target in another unit than the test records, or in none, is not compared: never converted
    for unit in ("s", None):
        p, sid = _target(live, f"w13{unit}", {"score": 300, "metric": "latency ms", **({"unit": unit} if unit else {})})
        assert autonomy.target_check(p, sid) is None
    p, sid = _target(live, "w14", {"score": 50, "metric": "tokens/s"})
    assert autonomy.target_check(p, sid) is None
    assert "not measured by the record" in autonomy.targets(p, sid)
    p, sid = _target(live, "w15", {"score": 0.5})  # no metric, no test, two tests: not measured
    assert autonomy.target_check(p, sid) is None
    p, sid = _target(live, "w16", {"score": 0.9, "test": "lat", "unit": "ms"})  # the test it names
    assert autonomy.target_check(p, sid)["eval"] == "e_lat"


def test_the_records_direction_comes_before_the_targets(live, monkeypatch):
    """A WER scorer recorded lower-is-better: 0.1 meets a 0.2 target that gives no direction, and beats one that
    wrongly says higher."""
    rec = {"e": {"id": "e", "summary": {"mean_score": 0.1, "metric": "wer", "value": 0.1,
                                        "higher_is_better": False}}}
    for i, target in enumerate(({"score": 0.2, "metric": "wer", "unit": "points"},
                                {"score": 0.2, "metric": "wer", "direction": "higher", "unit": "points"})):
        p, sid = _target(live, f"w2{i}", target)
        _final(monkeypatch, [("t", "speech", {"v1": _score("e", 0.1, metric="wer", value=0.1,
                                                            higher_is_better=False, unit="points")})], rec)
        assert autonomy.target_check(p, sid)["met"] is True
    # nothing on the record or the target says which way: not measured
    p, sid = _target(live, "w23", {"score": 0.2, "metric": "wer"})
    _final(monkeypatch, [("t", "speech", {"v1": _score("e", 0.1, metric="wer", value=0.1)})],
           {"e": {"id": "e", "summary": {"mean_score": 0.1, "metric": "wer", "value": 0.1}}})
    assert autonomy.target_check(p, sid) is None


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
    many = autonomy.work_nudge([], "$1.00 spent", next_up=[{"title": f"idea {i}"} for i in range(11)])
    assert "idea 7" in many and "idea 8" not in many and "and 3 more (`plan show`)" in many


def test_the_final_reports_scores_carry_the_recorded_interval(monkeypatch):
    from opentrain.evals import datasets, frozen

    rows = lambda scores: [{"id": f"r{i}", "score": x} for i, x in enumerate(scores)]  # noqa: E731
    recs = {"e_pick": {"id": "e_pick", "summary": {"mean_score": 0.9, "graded": 20}, "rows": rows([1] * 18 + [0] * 2)},
            "e_base": {"id": "e_base", "summary": {"mean_score": 0.4, "graded": 20}, "rows": rows([1] * 8 + [0] * 12)}}
    monkeypatch.setattr(frozen, "report", lambda state, sid: {"tests": [{"id": "t1", "final": {
        "scored": True, "pick": "v2", "scores": {"v2": {"eval": "e_pick", "mean_score": 0.9},
                                                  "base": {"eval": "e_base", "mean_score": 0.4}}}}]})
    monkeypatch.setattr(frozen, "report_line", lambda state, sid: "t1: v2 (pick) 0.900; base 0.400")
    monkeypatch.setattr(datasets, "get", lambda state, eid: recs[eid])
    project = type("P", (), {"state": None})()
    line = autonomy.scores(project, "s")
    assert "v2 vs base on t1: +0.500 in the metric's better direction (90% interval" in line
    assert "beyond noise" in line and "a gain you call real goes with its interval" in line
    # lower is better (WER): v2 at 0.1 against the base at 0.4 is a gain, beyond noise, never a loss
    wer = lambda eid, x: {"id": eid, "summary": {"mean_score": x, "metric": "wer", "value": x,  # noqa: E731
                                                 "higher_is_better": False}, "rows": rows([x] * 30)}
    recs.update({"e_pick": wer("e_pick", 0.1), "e_base": wer("e_base", 0.4)})
    recs["e_pick"]["rows"] = rows([0.1] * 28 + [0.2] * 2)
    line = autonomy.intervals(project, "s")
    assert line.startswith("v2 vs base on t1: +0.") and "beyond noise" in line
    # no direction recorded: the raw difference, with no verdict
    for r in recs.values():
        r["summary"].pop("higher_is_better")
    line = autonomy.intervals(project, "s")
    assert "raw difference" in line and "noise" not in line


def _ev(eid, target, scores, t, **kw):
    return {"id": eid, "target": target, "dataset": "qa", "split": "heldout", "time": t,
            "grader": kw.pop("grader", {"type": "exact"}), "inference": kw.pop("inference", None),
            "summary": {"mean_score": sum(scores) / len(scores), "graded": len(scores), **kw},
            "rows": [{"id": f"r{i}", "score": x} for i, x in enumerate(scores)]}


def test_last_gain_compares_a_trained_version_like_with_like(monkeypatch):
    """Never the base or a teacher as the new side; the best earlier of another model on the same rows, grader
    and settings; direction from the record."""
    base = _ev("e_base", "org/base", [0] * 14 + [1] * 6, 1)
    teacher = _ev("e_teacher", "frontier/teacher", [1] * 18 + [0] * 2, 2)
    v2 = _ev("e_v2", "v2", [1] * 12 + [0] * 8, 3)
    base_again = _ev("e_base2", "org/base", [0] * 14 + [1] * 6, 4)  # scored after v2: newest, but not a version
    monkeypatch.setattr(autonomy, "_chat_evals", lambda p, s: [base_again, v2, teacher, base])
    g = autonomy.last_gain(None, "s")
    assert g["eval"] == "e_v2" and g["against"] == "e_teacher" and g["gain"] < 0  # the teacher is better: said so
    # a teacher judged by another grader is not the same measure: v2 is read against the base
    teacher_judge = _ev("e_teacher", "frontier/teacher", [1] * 18 + [0] * 2, 2, grader={"type": "judge"})
    monkeypatch.setattr(autonomy, "_chat_evals", lambda p, s: [base_again, v2, teacher_judge, base])
    g = autonomy.last_gain(None, "s")
    assert g["against"] == "e_base" and g["gain"] > 0 and g["model"] == "v2"
    # nothing trained yet: nothing to claim
    monkeypatch.setattr(autonomy, "_chat_evals", lambda p, s: [teacher, base])
    assert autonomy.last_gain(None, "s") is None


def test_last_gain_on_a_lower_is_better_metric_counts_a_drop_as_the_gain(monkeypatch):
    base = _ev("e_base", "org/base", [0.8] * 10, 1, metric="wer", higher_is_better=False)
    v2 = _ev("e_v2", "v2", [0.3] * 10, 2, metric="wer", higher_is_better=False)
    monkeypatch.setattr(autonomy, "_chat_evals", lambda p, s: [v2, base])
    g = autonomy.last_gain(None, "s")
    assert g["against"] == "e_base" and g["gain"] == pytest.approx(0.5) and g["beyond"]


def test_a_target_over_the_base_is_read_against_the_base_on_the_same_final_and_metric(live, monkeypatch):
    """The base scored 0.62 accuracy on one test and WER 0.40 on another: a WER target 0.1 over the base is
    WER <= 0.30, from the base's WER on the same final, never its accuracy."""
    from opentrain.kernel import plan

    monkeypatch.setattr(plan, "base_model_of", lambda project, sid: "org/base")
    wer = {"metric": "wer", "higher_is_better": False, "unit": "fraction"}
    for pick, met in ((0.1, True), (0.35, False)):
        p, sid = _target(live, f"wb{int(pick * 100)}", {"over_base": 0.1, "metric": "wer", "unit": "fraction"})
        _final(monkeypatch, [("acc", "qa", {"v1": _score("e_a", 0.7, pass_rate=0.7),
                                            "modal/org/base": _score("e_ab", 0.62, pass_rate=0.62)}),
                             ("asr", "speech", {"v1": _score("e_w", pick, value=pick, **wer),
                                                "modal/org/base": _score("e_wb", 0.4, value=0.4, **wer)})],
               {"e_w": {"id": "e_w", "summary": {"mean_score": pick, "value": pick, **wer}}})
        c = autonomy.target_check(p, sid)
        assert c["met"] is met and c["want"] == pytest.approx(0.30) and c["eval"] == "e_w"
    # the base not scored on that final: not measured, nothing else stands in
    _final(monkeypatch, [("asr", "speech", {"v1": _score("e_w", 0.1, value=0.1, **wer)})],
           {"e_w": {"id": "e_w", "summary": {"mean_score": 0.1, "value": 0.1, **wer}}})
    assert autonomy.target_check(p, sid) is None


def _timed(minutes=120):
    return {"metadata": {"autonomous": True, "auto_minutes": minutes, "auto_until": time.time() + minutes * 60}}


def _sweep(c, p, sid):
    """One round of the watch, and the turn it may start."""
    import asyncio

    r = p.services["runner"]
    asyncio.run_coroutine_threadsafe(r.sweep_deadlines(), r.loop).result(20)
    c.post(f"/api/session/{sid}/wait", {"timeout": 20})


def test_plan_end_does_not_end_a_timed_run_before_its_time(live):
    """2026-12-24, router chat: 6 minutes into a 5-hour run the agent called `plan end` ("further work needs
    independent supervision") and nothing pushed it again until the person wrote."""
    turns = [[{"tool": "plan_end", "input": {"reason": "further work needs independent supervision"}}],
             ["Ended."], [{"tool": "shell", "input": {"command": "echo more"}}], ["ok"], ["ok"], ["ok"], ["ok"], ["unused"]]
    c, s = _session(live, "w40", turns, **_timed())
    _run(c, s["id"], "go")
    calls = _calls(c, s["id"])
    assert calls[0]["name"] == "plan_end" and autonomy.TIMED_END in calls[0]["output"]
    assert "independent supervision" in calls[0]["output"]  # its reason is kept
    assert calls[1]["name"] == "shell"  # pushed on after it
    p = live.hub.project(live.proj)
    assert worklist.ended(p, s["id"]) is None
    assert "The person gave this run 2 hours" in autonomy.system(p, s["id"])
    # its reminders do not offer the end either
    assert "plan end" not in autonomy.work_nudge([], "$1 spent", timed=True)
    assert "plan end" in autonomy.work_nudge([], "$1 spent")


def test_an_agent_that_insists_on_the_end_of_a_timed_run_is_given_a_rest(live):
    from opentrain.kernel.engines.scripted import ScriptedProvider

    turns = [x for i in range(30) for x in ([{"tool": "plan_end", "input": {"reason": f"nothing left ({i})"}}], ["Ended."])]
    c, s = _session(live, "w50", turns, **_timed())
    _run(c, s["id"], "go")
    assert len(_synthetic(c, s["id"])) == autonomy.TIMED_IDLE  # not one reminder after another
    assert len(ScriptedProvider.named("w50").requests) < 12
    assert live.hub.project(live.proj).session(s["id"])["metadata"].get("idle_turns", 0) == 0  # the person's own turn


def test_plan_end_ends_a_timed_run_when_the_person_asked(live, monkeypatch):
    monkeypatch.setattr(autonomy, "TIMED_PAUSES", (0.0,))
    turns = [[{"tool": "plan_end", "input": {"reason": "they said to hold", "person_asked": True}}], ["Holding."], ["unused"]]
    c, s = _session(live, "w41", turns, **_timed())
    _run(c, s["id"], "wait, hold")
    p = live.hub.project(live.proj)
    _sweep(c, p, s["id"])
    assert _synthetic(c, s["id"]) == [] and p.session(s["id"])["metadata"]["auto_held"] is True


def test_a_quiet_timed_run_is_woken_after_longer_and_longer_pauses(live, monkeypatch):
    """2026-12-24: "still holding" three times ended the run with hours left, without a word to the person."""
    c, s = _session(live, "w44", [["Still holding."]] * 30, **_timed())
    p = live.hub.project(live.proj)
    _run(c, s["id"], "go")
    n = len(_synthetic(c, s["id"]))
    assert n == autonomy.TIMED_IDLE
    _sweep(c, p, s["id"])
    assert len(_synthetic(c, s["id"])) == n  # it rests first
    monkeypatch.setattr(autonomy, "TIMED_PAUSES", (0.0, 0.0, 3600.0))
    for _ in range(2):
        _sweep(c, p, s["id"])
    woken = len(_synthetic(c, s["id"]))
    assert woken == n + 4 and p.session(s["id"])["metadata"]["auto_rests"] == 2  # a wake and one reminder, twice
    _sweep(c, p, s["id"])
    assert len(_synthetic(c, s["id"])) == woken  # the third pause is longer
    _run(c, s["id"], "try the other data")  # the person writing starts the count again
    assert "auto_rests" not in p.session(s["id"])["metadata"]


def test_the_no_progress_limit_does_not_strand_a_timed_run(live, monkeypatch):
    from opentrain.kernel import idle

    monkeypatch.setattr(autonomy, "TIMED_PAUSES", (0.0,))
    c, s = _session(live, "w45", [["Still holding."]] * 80, **_timed())
    p = live.hub.project(live.proj)
    _run(c, s["id"], "go")
    before = 0
    for _ in range(idle.IDLE_TURNS + 3):
        _sweep(c, p, s["id"])
        now = len(_synthetic(c, s["id"]))
        assert now > before
        before = now
    assert not any("waiting for you" in (m.get("error") or "") for m in c.get(f"/api/session/{s['id']}/message"))


def test_the_persons_stop_holds_a_timed_run_until_they_write(live, monkeypatch):
    monkeypatch.setattr(autonomy, "TIMED_PAUSES", (0.0,))
    c, s = _session(live, "w46", [["ok"]] * 30, **_timed())
    p = live.hub.project(live.proj)
    _run(c, s["id"], "go")
    for body in ({"stop_subagents": True}, {}):
        c.post(f"/api/session/{s['id']}/interrupt", body)
        n = len(_synthetic(c, s["id"]))
        _sweep(c, p, s["id"])
        assert len(_synthetic(c, s["id"])) == n
        _run(c, s["id"], "go on")
        n = len(_synthetic(c, s["id"]))
        _sweep(c, p, s["id"])
        assert len(_synthetic(c, s["id"])) > n


def test_turning_the_mode_on_again_reopens_a_run_the_agent_had_ended(live):
    """An end made before stayed in force until a new job started: the run got one turn and no push after it."""
    for listed in (False, True):  # kept on the chat, or on its work list
        name = f"w47{listed}"
        c, s = _session(live, name, [["ok"]] * 12)
        p, _ = _register(live, live.proj)
        _run(c, s["id"], "hi")
        if listed:
            worklist.build(p, s["id"], RECIPE)
        worklist.end(p, s["id"], "nothing left")
        c.post(f"/api/session/{s['id']}/autonomous", {"on": True, "minutes": 60})
        assert worklist.ended(p, s["id"]) is None
        c.post(f"/api/session/{s['id']}/wait", {"timeout": 20})
        assert any(t.startswith(autonomy.KEEP_GOING) for t in _synthetic(c, s["id"]))
        c.post(f"/api/session/{s['id']}/autonomous", {"on": False})
        assert worklist.ended(p, s["id"]) is None  # nor does it come back


def _agent_engine(monkeypatch, run_turn):
    """An engine that runs its own loop, as Codex and Claude Code do."""
    from types import SimpleNamespace

    from opentrain.kernel import engines

    monkeypatch.setattr(engines, "get", lambda ref: SimpleNamespace(kind="agent", run_turn=run_turn))


def test_a_turn_the_repetition_guard_stopped_is_not_reminded_but_woken_afresh(live, monkeypatch):
    """2026-12-24 03:35: the reminders went into the stopped turn, where every call is refused: ten in a minute,
    then `plan end` ("blocked by repeated tool refusals")."""
    guards = []

    async def run_turn(runner, turn, agent, ref):
        m = runner.store.create("message", {"session_id": turn.session_id, "role": "assistant", "time": {"created": time.time()}})
        turn.message_id = m["id"]
        guards.append((id(turn), turn.guard.stop))
        if len(guards) == 1:
            turn.guard._halt("the agent kept repeating the same calls")

    c, s = _session(live, "w48", [], **_timed())
    _agent_engine(monkeypatch, run_turn)
    p = live.hub.project(live.proj)
    _run(c, s["id"], "go")
    assert len(guards) == 1 and _synthetic(c, s["id"]) == []
    assert "Stopped: the agent kept repeating" in c.get(f"/api/session/{s['id']}/message")[-1]["error"]
    monkeypatch.setattr(autonomy, "TIMED_PAUSES", (0.0,))
    _sweep(c, p, s["id"])
    assert len(guards) > 1 and not any(stopped for _, stopped in guards[1:])


def test_a_failed_engine_is_tried_once_more_then_again_after_a_pause(live, monkeypatch):
    """A usage limit lasts hours: no burst of retries, and the run goes on once it is lifted."""
    ran, down = [], [True]

    async def run_turn(runner, turn, agent, ref):
        m = runner.store.create("message", {"session_id": turn.session_id, "role": "assistant", "time": {"created": time.time()},
                                            "finish": "error" if down[0] else "stop",
                                            "error": "usage limit" if down[0] else None})
        turn.message_id = m["id"]
        ran.append(down[0])

    c, s = _session(live, "w49", [], **_timed())
    _agent_engine(monkeypatch, run_turn)
    p = live.hub.project(live.proj)
    _run(c, s["id"], "go")
    assert ran == [True, True]
    down[0] = False
    monkeypatch.setattr(autonomy, "TIMED_PAUSES", (0.0,))
    _sweep(c, p, s["id"])
    assert ran[2:] and not any(ran[2:])


def test_looking_around_before_plan_end_is_not_work(live):
    """An agent that sees nothing to do looks at something first and words its reason anew each time: reminded at
    once every time, it made 400 model calls in 6 seconds."""
    from opentrain.kernel.engines.scripted import ScriptedProvider

    turns = [x for i in range(60) for x in (
        [{"tool": "shell", "input": {"command": f"echo {i}"}}, {"tool": "plan_end", "input": {"reason": f"nothing left ({i})"}}],
        ["Nothing left."])]
    c, s = _session(live, "w51", turns, **_timed())
    _run(c, s["id"], "go")
    assert len(_synthetic(c, s["id"])) == autonomy.TIMED_IDLE and len(ScriptedProvider.named("w51").requests) < 12


def test_reminders_that_change_nothing_are_bounded_though_the_agent_calls_tools(live, monkeypatch):
    from opentrain.kernel import idle

    async def run_turn(runner, turn, agent, ref):
        sid = turn.session_id
        turn.message_id = runner.store.create("message", {"session_id": sid, "role": "assistant",
                                                          "time": {"created": time.time()}})["id"]
        runner.store.create("part", {"session_id": sid, "message_id": turn.message_id, "type": "tool",
                                     "tool": {"name": "plan_show", "state": "completed"}})

    c, s = _session(live, "w52", [], **_timed())
    _agent_engine(monkeypatch, run_turn)
    _run(c, s["id"], "go")
    assert len(_synthetic(c, s["id"])) == idle.IDLE_TURNS


def test_a_jobs_result_after_the_persons_stop_does_not_start_the_run_again(live, monkeypatch):
    monkeypatch.setattr(autonomy, "TIMED_PAUSES", (0.0,))
    c, s = _session(live, "w53", [["ok"]] * 30, **_timed())
    p = live.hub.project(live.proj)
    _run(c, s["id"], "go")
    c.post(f"/api/session/{s['id']}/interrupt", {"stop_subagents": True})
    n = len(_synthetic(c, s["id"]))
    p.services["runner"].prompt(s["id"], "Job x succeeded.", delivery="queue", synthetic=True, job_news=True)
    _sweep(c, p, s["id"])
    _sweep(c, p, s["id"])
    assert _synthetic(c, s["id"])[n:] == ["Job x succeeded."]
    from opentrain.kernel.turn_state import turn_state

    assert "the person stopped this run" in turn_state(p, s["id"])  # what the agent reads with that result
    _run(c, s["id"], "go on")
    assert "the person stopped this run" not in turn_state(p, s["id"])


def test_what_a_crashed_turn_left_in_the_inbox_is_taken_up(live, monkeypatch):
    monkeypatch.setattr(autonomy, "TIMED_PAUSES", (0.0,))
    c, s = _session(live, "w54", [], **_timed())
    p, ran = live.hub.project(live.proj), []

    async def run_turn(runner, turn, agent, ref):
        ran.append(1)
        if len(ran) == 1:
            runner.prompt(s["id"], "Job x succeeded.", delivery="queue", synthetic=True, job_news=True)
            raise ValueError("Separator is not found, and chunk exceed the limit")
        turn.message_id = runner.store.create("message", {"session_id": s["id"], "role": "assistant",
                                                          "time": {"created": time.time()}})["id"]

    _agent_engine(monkeypatch, run_turn)
    _run(c, s["id"], "go")
    assert len(ran) == 1
    _sweep(c, p, s["id"])
    assert len(ran) > 1 and not p.services["runner"]._pending(s["id"])


@pytest.mark.parametrize("how", ["stopped", "crashed"])
def test_a_final_report_that_never_came_leaves_a_normal_chat(live, monkeypatch, how):
    """The mark that turns tools off for the report stayed on: `opentrain run` waited for it for good."""
    c, s = _session(live, f"w60{how}", [], **_timed())
    p, ran = live.hub.project(live.proj), []

    async def run_turn(runner, turn, agent, ref):
        import asyncio

        ran.append(1)
        if how == "crashed":
            raise ValueError("no")
        await asyncio.sleep(30)

    _agent_engine(monkeypatch, run_turn)
    p.store.update("session", s["id"], {"metadata": {"auto_until": 1.0}})
    p.store.create("message", {"session_id": s["id"], "role": "user", "time": {"created": 1}})
    r = p.services["runner"]
    import asyncio

    asyncio.run_coroutine_threadsafe(r.sweep_deadlines(), r.loop).result(20)
    for _ in range(200):
        if ran:
            break
        time.sleep(0.05)
    c.post(f"/api/session/{s['id']}/interrupt", {"stop_subagents": True})
    c.post(f"/api/session/{s['id']}/wait", {"timeout": 20})
    assert ran and "auto_reporting" not in p.session(s["id"])["metadata"]


def _engine(monkeypatch, live, name, **body):
    """A chat whose engine answers in words, or fails while ``down[0]``; the replies so far."""
    c, s = _session(live, name, [], **body)
    p, down, said = _started(live), [False], []

    async def run_turn(runner, turn, agent, ref):
        said.append("error" if down[0] else f"reply {len(said)}")
        turn.message_id = runner.store.create("message", {
            "session_id": s["id"], "role": "assistant", "time": {"created": time.time()},
            "finish": "error" if down[0] else "stop", "error": "usage limit" if down[0] else None})["id"]
        runner.store.create("part", {"session_id": s["id"], "message_id": turn.message_id, "type": "text", "text": said[-1]})

    _agent_engine(monkeypatch, run_turn)
    return c, p, s["id"], down, said


def _cut(c, p, sid):
    p.store.update("session", sid, {"metadata": {"auto_until": 1.0}})
    _sweep(c, p, sid)


def _cards(p, sid):
    return [m for m in p.store.find("message", session_id=sid) if m.get("auto_report")]


def test_a_final_report_the_engine_failed_is_asked_for_again(live, monkeypatch):
    """The usage limit's own error was shown as the run's report, and nothing asked again."""
    c, p, sid, down, said = _engine(monkeypatch, live, "w70", **_timed())
    _run(c, sid, "go")
    down[0] = True
    _cut(c, p, sid)
    n = len(said)
    _sweep(c, p, sid)
    assert len(said) == n and not _cards(p, sid)  # not at once
    p.services["runner"]._resume([])  # a restart in between keeps it
    down[0] = False
    monkeypatch.setattr(autonomy, "TIMED_PAUSES", (0.0,) * 4)
    for _ in range(3):
        _sweep(c, p, sid)
    assert len(said) == n + 1 and [m["finish"] for m in _cards(p, sid)] == ["stop"]
    assert not {"auto_reporting", "auto_report_tries"} & set(p.session(sid)["metadata"])


def test_a_final_report_is_not_asked_for_without_end_nor_before_the_persons_message(live, monkeypatch):
    monkeypatch.setattr(autonomy, "TIMED_PAUSES", (0.0,) * 2)
    c, p, sid, down, said = _engine(monkeypatch, live, "w71", **_timed())
    _run(c, sid, "go")
    down[0], n = True, len(said)
    _cut(c, p, sid)
    for _ in range(6):
        _sweep(c, p, sid)
    assert len(said) == n + 3 and "auto_reporting" not in p.session(sid)["metadata"]

    c, p, sid, down, said = _engine(monkeypatch, live, "w72", **_timed())
    _run(c, sid, "go")
    down[0] = True
    _cut(c, p, sid)
    down[0] = False
    assert p.session(sid)["metadata"]["auto_reporting"]
    _run(c, sid, "now ship it")  # with its tools, and its reply is no report
    assert "auto_reporting" not in p.session(sid)["metadata"] and not _cards(p, sid)


def test_the_persons_stop_ends_the_wait_for_a_final_report(live, monkeypatch):
    monkeypatch.setattr(autonomy, "TIMED_PAUSES", (0.0,) * 4)
    for name, body in (("w75", {"stop_subagents": True}), ("w76", {})):
        c, p, sid, down, said = _engine(monkeypatch, live, name, **_timed())
        _run(c, sid, "go")
        down[0] = True
        _cut(c, p, sid)
        n = len(said)
        c.post(f"/api/session/{sid}/interrupt", body)
        _sweep(c, p, sid)
        assert len(said) == n and "auto_reporting" not in p.session(sid)["metadata"]


def test_stop_on_a_chat_that_is_gone_is_no_error(live):
    c = live.client(live.proj)
    for body in ({}, {"stop_subagents": True}):
        assert not c.post("/api/session/ses_gone/interrupt", body)["interrupted"]


def test_a_report_whose_turn_crashed_with_a_jobs_result_waiting_is_still_written(live, monkeypatch):
    """The result left in the inbox kept the watch from ever asking again, and `opentrain run` from returning."""
    from types import SimpleNamespace

    from opentrain.kernel import engines

    c, p, sid, _, said = _engine(monkeypatch, live, "w77", **_timed())
    _run(c, sid, "go")
    answer, crashed = engines.get("x").run_turn, []

    async def crash_once(runner, turn, agent, ref):
        if not crashed:
            crashed.append(runner.prompt(sid, "Job x stopped.", delivery="queue", synthetic=True, job_news=True))
            raise RuntimeError("the engine died")
        await answer(runner, turn, agent, ref)

    monkeypatch.setattr(engines, "get", lambda ref: SimpleNamespace(kind="agent", run_turn=crash_once))
    _cut(c, p, sid)
    assert crashed and not _cards(p, sid)
    monkeypatch.setattr(autonomy, "TIMED_PAUSES", (0.0,) * 4)
    _sweep(c, p, sid)
    assert len(_cards(p, sid)) == 1 and "auto_reporting" not in p.session(sid)["metadata"]
    assert _synthetic(c, sid)[-2:] == ["Job x stopped.", autonomy.REPORT_AGAIN]


def test_the_final_report_is_the_last_word_though_the_persons_plan_has_steps_left(live, monkeypatch):
    from opentrain.kernel.plan import approve, set_plan

    c, p, sid, _, said = _engine(monkeypatch, live, "w73")
    set_plan(p, sid, "sft", [STEP])
    approve(p, sid, by="person")
    c.post(f"/api/session/{sid}/autonomous", {"on": True, "minutes": 60})
    _run(c, sid, "go")
    n = len(said)
    _cut(c, p, sid)
    assert len(said) == n + 1 and len(_cards(p, sid)) == 1


def test_a_warning_after_the_persons_stop_starts_no_turn(live, monkeypatch):
    c, p, sid, _, said = _engine(monkeypatch, live, "w74", **_timed())
    _run(c, sid, "go")
    c.post(f"/api/session/{sid}/interrupt", {"stop_subagents": True})
    n = len(said)
    p.services["runner"].prompt(sid, "The GPU is idle.", delivery="queue", synthetic=True)
    c.post(f"/api/session/{sid}/wait", {"timeout": 20})
    assert len(said) == n and _synthetic(c, sid)[-1] == "The GPU is idle."  # read with the next turn


def test_the_persons_stop_holds_the_runs_subagents_too(live, monkeypatch):
    """A job a subagent started reports to the subagent's chat: after Stop its warning started a turn there, and its
    result a turn that was then pushed to carry on with the plan's paid steps."""
    said = []

    async def run_turn(runner, turn, agent, ref):
        said.append(turn.session_id)
        m = runner.store.create("message", {"session_id": turn.session_id, "role": "assistant", "agent": "train",
                                            "finish": "stop", "time": {"created": time.time()}})
        turn.message_id = m["id"]
        runner.store.create("part", {"session_id": turn.session_id, "message_id": m["id"], "type": "text",
                                     "text": "Should I start the paid run?", "time": {"created": time.time()}})

    c, s = _session(live, "w75", [], **_timed())
    _agent_engine(monkeypatch, run_turn)
    p = live.hub.project(live.proj)
    runner = p.services["runner"]
    sub = p.store.create("session", {"parent_id": s["id"], "agent": "train", "model": s["model"], "metadata": {}})["id"]

    def tell(text, **k):
        n = len(said)
        runner.prompt(sub, text, delivery="queue", synthetic=True, **k)
        c.post(f"/api/session/{sub}/wait", {"timeout": 20})
        return said[n:]

    assert len(tell("Job a succeeded.", job_news=True)) > 1  # the run goes on: its subagent is pushed as well
    c.post(f"/api/session/{s['id']}/interrupt", {"stop_subagents": True})
    assert tell("The GPU is idle.") == []
    assert tell("Job b succeeded.", job_news=True) == [sub]  # handed over in one turn, and no push after it


def test_a_restart_during_the_final_report_asks_for_it_again(live, monkeypatch):
    """The request was already handed over and the mode already off, so nothing woke the chat after the restart."""
    c, s = _session(live, "w61", [], **_timed())
    p, tools_off = _started(live), []

    async def run_turn(runner, turn, agent, ref):
        tools_off.append(bool(p.session(s["id"])["metadata"].get("auto_reporting")))
        turn.message_id = runner.store.create("message", {"session_id": s["id"], "role": "assistant",
                                                          "time": {"created": time.time()}})["id"]

    _agent_engine(monkeypatch, run_turn)
    p.store.update("session", s["id"], {"metadata": {"autonomous": False, "auto_cut": True, "auto_reporting": True}})
    p.services["runner"]._resume([s["id"]])
    c.post(f"/api/session/{s['id']}/wait", {"timeout": 20})
    assert tools_off == [True] and "auto_reporting" not in p.session(s["id"])["metadata"]
    assert any(m.get("auto_report") for m in p.store.find("message", session_id=s["id"]))
    p.services["runner"]._resume([])  # written now: the next restart asks for nothing
    assert not p.services["runner"]._pending(s["id"]) and len(tools_off) == 1


def _started(live):
    """The project, once its server's own look at what a restart left is over (it would act on what a test sets up)."""
    p = live.hub.project(live.proj)
    p.services["runner"].resumed.result(20)
    return p


def _report_cut(live, name, idle_turns=0):
    c, s = _session(live, name, [], **_timed())
    p = _started(live)
    p.store.update("session", s["id"], {"metadata": {"autonomous": False, "auto_cut": True, "auto_reporting": True,
                                                     "auto_until": time.time() - 60, "idle_turns": idle_turns}})
    p.store.create("inbox", {"session_id": s["id"], "text": autonomy.REPORT.split("{")[0], "delivery": "queue",
                             "status": "delivered", "synthetic": True, "time": {"created": time.time() - 30}})
    r = p.services["runner"]
    r.wake = lambda sid: None  # what the restart queued is read, not run
    return p, s["id"], r


def _queued(r, sid):
    return [i["text"] for i in r._pending(sid)]


def test_no_other_message_takes_the_place_of_the_report_after_a_restart(live, monkeypatch):
    p, sid, r = _report_cut(live, "w63", idle_turns=8)
    monkeypatch.setattr(r, "_plan_unfinished", lambda *a, **k: True)  # approved by the person, steps left
    r._resume([sid])
    assert _queued(r, sid) == [autonomy.REPORT_AGAIN]
    assert not p.session(sid)["metadata"]["idle_turns"]  # restarts are not turns without progress
    r._resume([])  # restarted again before that was handed over: asked for once
    assert _queued(r, sid) == [autonomy.REPORT_AGAIN]

    p, sid, r = _report_cut(live, "w64")
    r.prompt(sid, "Job x succeeded.", delivery="queue", synthetic=True, job_news=True)
    r._resume([sid])
    assert _queued(r, sid) == ["Job x succeeded.", autonomy.REPORT_AGAIN]


def test_what_the_person_wrote_before_the_restart_runs_with_its_tools(live):
    p, sid, r = _report_cut(live, "w65")
    r.prompt(sid, "now ship it", delivery="queue")
    r._resume([sid])
    assert _queued(r, sid) == ["now ship it"] and "auto_reporting" not in p.session(sid)["metadata"]


def test_an_old_chat_with_the_report_mark_left_on_is_not_woken(live):
    p, sid, r = _report_cut(live, "w66")
    r._resume([])
    assert not _queued(r, sid) and "auto_reporting" not in p.session(sid)["metadata"]


def test_a_restart_while_a_timed_run_was_being_stopped_stops_it_again(live, monkeypatch):
    """Marked as stopped, but its mode still on: the watch skipped it and it ran on past its time."""
    c, s = _session(live, "w62", [], **_timed())
    p, ran = _started(live), []

    async def run_turn(runner, turn, agent, ref):
        ran.append(1)

    _agent_engine(monkeypatch, run_turn)
    p.store.update("session", s["id"], {"metadata": {"auto_until": 1.0, "auto_cut": True}})
    p.services["runner"]._resume([])
    _sweep(c, p, s["id"])
    assert ran and p.session(s["id"])["metadata"]["autonomous"] is False


def test_writing_resumes_a_run_the_person_had_ended(live, monkeypatch):
    monkeypatch.setattr(autonomy, "TIMED_PAUSES", (0.0,))
    turns = [[{"tool": "plan_end", "input": {"reason": "they said to hold", "person_asked": True}}], ["Holding."]]
    c, s = _session(live, "w55", turns + [["ok"]] * 20, **_timed())
    _run(c, s["id"], "hold")
    assert _synthetic(c, s["id"]) == []
    _run(c, s["id"], "continue")
    assert _synthetic(c, s["id"])


def test_the_reminder_says_when_no_paid_step_can_run(live, monkeypatch):
    c, s = _session(live, "w56", [["ok"]], **_timed())
    runner = live.hub.project(live.proj).services["runner"]
    _room(monkeypatch, limit=5.0, left=0.0)
    assert autonomy.NO_ROOM in runner._keep_going(s["id"])
    _room(monkeypatch, limit=5.0, left=5.0)
    assert autonomy.NO_ROOM not in runner._keep_going(s["id"])
    _room(monkeypatch)
    assert autonomy.NO_ROOM not in runner._keep_going(s["id"])


def test_a_chat_switched_off_during_a_round_of_the_watch_is_not_woken_in_it(live, monkeypatch):
    monkeypatch.setattr(autonomy, "TIMED_PAUSES", (0.0,))
    (c, a), (_, b) = _session(live, "w57a", [["ok"]] * 30, **_timed()), _session(live, "w57b", [["ok"]] * 30, **_timed())
    p = live.hub.project(live.proj)
    r = p.services["runner"]
    for x in (a, b):
        _run(c, x["id"], "go")
        p.store.update("session", x["id"], {"metadata": {"auto_until": 1.0}})
    cut = []

    async def cutoff(sid):  # whichever is cut off first, the person turns the other one off meanwhile
        cut.append(sid)
        autonomy.set_mode(p, next(x["id"] for x in (a, b) if x["id"] != sid), False)

    monkeypatch.setattr(r, "cutoff", cutoff)
    _sweep(c, p, a["id"])
    assert len(cut) == 1


def test_a_quiet_run_with_a_job_going_is_woken_only_after_the_longest_pause(live, monkeypatch):
    c, s = _session(live, "w58", [["Waiting for the job."]] * 20, **_timed())
    p = live.hub.project(live.proj)
    runner = p.services["runner"]
    monkeypatch.setattr(runner, "_working", lambda sid: [{"id": "job_1"}])
    _run(c, s["id"], "go")
    monkeypatch.setattr(autonomy, "TIMED_PAUSES", (0.0, 3600.0))
    _sweep(c, p, s["id"])
    assert _synthetic(c, s["id"]) == []
    monkeypatch.setattr(autonomy, "TIMED_PAUSES", (3600.0, 0.0))
    _sweep(c, p, s["id"])
    assert [t.split(".")[0] for t in _synthetic(c, s["id"])] == [autonomy.JOB_GOING.split(".")[0]]


def test_the_same_reminder_from_failed_turns_is_said_once(live):
    from opentrain.kernel.engines.codex import CodexProvider

    c, s = _session(live, "w59", [["ok"]])
    p = live.hub.project(live.proj)
    for role, text in (("synthetic", "keep going"), ("user", "yes"), ("synthetic", "keep going"), ("user", "yes")):
        m = p.store.create("message", {"session_id": s["id"], "role": role, "time": {"created": time.time()}})
        p.store.create("part", {"session_id": s["id"], "message_id": m["id"], "type": "text", "text": text})
    prompt, ids = CodexProvider("default")._prompt(p.services["runner"], s["id"], set())
    assert prompt.count("keep going") == 1 and prompt.count("yes") == 2 and len(ids) == 4


def test_a_timed_runs_agent_is_never_shown_the_clock(live):
    """No deadline in the system prompt, no time left in the state line, the reminder or the budget line; the
    untimed run's state line still has the time."""
    from opentrain.kernel import turn_state, walls

    until = time.time() + 3600
    c, s = _session(live, "w42", [["x"]], metadata={"autonomous": True, "auto_minutes": 60, "auto_until": until})
    p = live.hub.project(live.proj)
    said = autonomy.system(p, s["id"])
    assert "you get no countdown" in said and time.strftime("%H:%M", time.gmtime(until)) not in said
    assert "The person gave this run 1 hour" in said  # the limit they set is known, its countdown is not
    assert "date -u" not in said
    assert [autonomy.say_limit(m) for m in (90, 120, 240, 1)] == ["90 minutes", "2 hours", "4 hours", "1 minute"]
    line = turn_state.turn_state(p, s["id"])
    assert line.startswith("[Now: state") and " UTC" not in line and "time limit" not in line
    assert "left" not in walls._budget(p, s["id"]).split(";")[-1]
    assert not any(ch.isdigit() for ch in autonomy.KEEP_GOING)
    c2, u = _session(live, "w43", [["x"]], **AUTO)
    assert autonomy.system(p, u["id"]) == autonomy.SYSTEM
    assert " UTC" in turn_state.turn_state(p, u["id"])


def test_a_run_stopped_on_a_version_that_did_not_keep_the_stop_stays_stopped(live, monkeypatch):
    """The record main leaves (seen by stopping a run there and opening it here): an interrupted turn, no hold."""
    from opentrain.kernel.autonomy import set_mode

    monkeypatch.setattr(autonomy, "TIMED_PAUSES", (0.0,))
    c, s = _session(live, "w60", [["ok"]] * 30, **_timed())
    p = live.hub.project(live.proj)
    _run(c, s["id"], "go")
    reply = [m for m in p.store.find("message", session_id=s["id"]) if m["role"] == "assistant"][-1]
    p.store.update("message", reply["id"], {"finish": "interrupted", "error": "interrupted by the user"})
    n = len(_synthetic(c, s["id"]))
    _sweep(c, p, s["id"])
    assert len(_synthetic(c, s["id"])) == n and p.session(s["id"])["metadata"]["auto_held"] is True
    set_mode(p, s["id"], True)  # the person starts it again without writing
    _sweep(c, p, s["id"])
    assert len(_synthetic(c, s["id"])) > n


@pytest.mark.parametrize("news", [False, True])
def test_a_rest_counts_from_the_end_of_the_turn_not_from_news_that_came_during_it(live, monkeypatch, news):
    import asyncio

    turns = []

    async def run_turn(runner, turn, agent, ref):
        sid = turn.session_id
        m = runner.store.create("message", {"session_id": sid, "role": "assistant", "agent": "train",
                                            "time": {"created": time.time()}})
        turn.message_id = m["id"]
        turns.append(1)
        if len(turns) == 1:
            runner.project.services["jobs"].start_local(sid, "command", "long job", lambda job: time.sleep(15))
            if news:
                asyncio.get_running_loop().call_later(0.1, lambda: runner.prompt(
                    sid, "Job j is quiet", delivery="queue", synthetic=True, in_call=True))
            await runner.external_tool_call(sid, "shell", {"command": "sleep 0.4"}, "c0")
            await runner.external_tool_call(sid, "shell", {"command": "sleep 3"}, "c1")
        runner.store.update("message", m["id"], {"finish": "stop", "time": {"completed": time.time()}})

    monkeypatch.setattr(autonomy, "TIMED_PAUSES", (2.0,))
    c, s = _session(live, f"w61{news}", [], **_timed())
    _agent_engine(monkeypatch, run_turn)
    p = live.hub.project(live.proj)
    _run(c, s["id"], "go")
    _sweep(c, p, s["id"])
    assert len(turns) == 1
    time.sleep(2.1)
    _sweep(c, p, s["id"])
    assert len(turns) > 1  # rested, it is woken
