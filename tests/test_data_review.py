"""The data review before paid training: it starts by itself when a plan trains, a separate agent with fresh
context measures the data for free, and its verdict lands on the plan and with the builder. It never blocks:
a review that fails or runs out of time says so on the plan, and the plan goes on as it is."""

from __future__ import annotations

import json
import time
from types import SimpleNamespace

import pytest

from opentrain.kernel import plan, review
from opentrain.kernel.engines.scripted import ScriptedProvider

ALLOW = [{"action": "*", "resource": "*", "effect": "allow"}]
TRAIN = [{"kind": "eval", "label": "Score the base", "estimate_usd": 1.0},
         {"kind": "train", "label": "SFT", "estimate_usd": 5.0}]


def _rows(n, start=0):
    return [{"id": f"r{i}", "prompt": f"What is the capital of country number {i}?", "answer": f"city{i}"}
            for i in range(start, start + n)]


def _setup(live, reviewer: str, minutes: float = 1.0):
    (live.proj / "opentrain.jsonc").write_text(json.dumps({"agents": {"review": {"model": f"scripted/{reviewer}"}},
                                                           "review": {"minutes": minutes}}))
    from opentrain.data.datasets import Datasets
    from opentrain.recipes import recipe as rc

    project = live.hub.project(live.proj)
    ds = Datasets(project.state)
    ds.add("qa", _rows(30), heldout=0.3)
    ds.update_meta("qa", grader={"type": "exact"})
    c = live.client(live.proj)
    s = c.post("/api/session", {"model": "scripted/main", "permissions": ALLOW})
    rc.write_meta(project, s["id"], {"recipe_design": {"recipe": {"method": "sft", "data_steps": ["import qa"]},
                                                       "at": 1}})
    return c, s, project


def _tools(c, sid):
    return [p["tool"] for m in c.get(f"/api/session/{sid}/message") for p in m["parts"] if p["type"] == "tool"]


def _texts(c, sid):
    return "\n".join(p.get("text") or "" for m in c.get(f"/api/session/{sid}/message") for p in m["parts"])


def _until(fn, timeout=30.0):
    end = time.time() + timeout
    while time.time() < end:
        got = fn()
        if got:
            return got
        time.sleep(0.2)
    raise AssertionError("timed out")


def _review(c, sid):
    return (c.get("/api/plan").get(sid) or {}).get("data_review") or {}


def _reviewers(project, sid):
    return [x for x in project.store.find("session", parent_id=sid) if x.get("agent") == review.AGENT]


def test_a_training_plan_starts_one_review_whose_verdict_lands_on_the_plan_and_with_the_builder(live):
    ScriptedProvider.register("main", [[{"tool": "plan_set", "input": {"recipe": "sft", "steps": TRAIN}}], ["Planned."]])
    ScriptedProvider.register("rev", [
        [{"tool": "data_measure", "input": {"dataset": "qa"}}],
        [{"tool": "review_file", "input": {"verdict": "not_ready", "numbers": ["base scores 92% on training rows"],
                                           "change": "base already scores 92% on these rows: change the data, not the settings"}}],
        ["Not ready. Base scores 92% on training rows."],
    ])
    c, s, project = _setup(live, "rev")
    c.patch(f"/api/session/{s['id']}", {"effort": "max"})
    c.post(f"/api/session/{s['id']}/prompt", {"text": "train it"})
    c.post(f"/api/session/{s['id']}/wait", {"timeout": 30})

    first = _tools(c, s["id"])[0]
    assert first["name"] == "plan_set" and first["state"] == "completed", first
    out = json.loads(first["output"])
    assert "data review started by itself" in out["data_review"] and out["approved"] is False  # nothing approved for it

    got = _until(lambda: _review(c, s["id"]).get("state") == "done" and _review(c, s["id"]))
    assert got["verdict"] == "not_ready" and "change the data" in got["change"]
    shown = c.get("/api/plan")[s["id"]]
    by_kind = {st["kind"]: st for st in shown["steps"]}
    assert by_kind["train"]["review"]["verdict"] == "not_ready" and "review" not in by_kind["eval"]

    rev = _reviewers(project, s["id"])
    assert len(rev) == 1 and rev[0]["effort"] == "max"  # it thinks as hard as the chat it reviews
    measured = _tools(c, rev[0]["id"])
    assert [t["name"] for t in measured[:2]] == ["data_measure", "review_file"]
    assert all(t["state"] == "completed" for t in measured[:2]), measured
    m = json.loads(measured[0]["output"])
    assert m["training_rows"] > 0 and m["controls"]["reference_passes"].startswith(str(m["controls"]["rows"]))
    brief = c.get(f"/api/session/{rev[0]['id']}/message")[0]["parts"][0]["text"]
    assert brief.startswith("Data review brief") and "Dataset qa" in brief and "grader: exact" in brief

    # the builder hears the verdict as a reminder when the review ends
    _until(lambda: "Data review: not ready" in _texts(c, s["id"]))

    # the plan set again on the same data: not reviewed again, the verdict stays
    ScriptedProvider.register("main", [[{"tool": "plan_set", "input": {"recipe": "sft", "steps": TRAIN,
                                                                      "change": "cheaper"}}], ["ok"]])
    c.post(f"/api/session/{s['id']}/prompt", {"text": "cheaper"})
    c.post(f"/api/session/{s['id']}/wait", {"timeout": 30})
    again = json.loads([t for t in _tools(c, s["id"]) if t["name"] == "plan_set"][-1]["output"])
    assert "Same data as the last review" in again["data_review"] and "not ready" in again["data_review"]
    assert len(_reviewers(project, s["id"])) == 1 and _review(c, s["id"])["verdict"] == "not_ready"

    # new rows: a new review replaces the old verdict (here it only replies, even when asked again to file: no
    # verdict is read out of its words, and the plan and the builder hear "no verdict", never silence)
    from opentrain.data.datasets import Datasets

    Datasets(project.state).add("qa", _rows(10, start=100), heldout=0.0)
    ScriptedProvider.register("rev", [["Ready\n- 0 of 40 stub answers pass the grader\n- 0 rows over the limit"],
                                      ["Still ready: 0 of 40 stub answers pass the grader."]])
    ScriptedProvider.register("main", [[{"tool": "plan_set", "input": {"recipe": "sft", "steps": TRAIN}}], ["ok"]])
    c.post(f"/api/session/{s['id']}/prompt", {"text": "new data"})
    c.post(f"/api/session/{s['id']}/wait", {"timeout": 30})
    new = _until(lambda: _review(c, s["id"]).get("state") == "done" and _review(c, s["id"]).get("reply")
                 and _review(c, s["id"]))
    assert new.get("verdict") is None and "0 of 40 stub answers" in new["reply"]
    assert new["text"].startswith("Data review: no verdict. The reviewer filed none, even when asked again.")
    rev = _reviewers(project, s["id"])
    assert len(rev) == 2
    asked = [m["parts"][0]["text"] for m in c.get(f"/api/session/{rev[-1]['id']}/message") if m["role"] == "user"]
    assert len(asked) == 2 and asked[1] == review.NUDGE
    _until(lambda: "Data review: no verdict" in _texts(c, s["id"]))


def test_a_reviewer_that_ends_without_filing_is_asked_once_more_and_its_verdict_lands(live):
    ScriptedProvider.register("main", [[{"tool": "plan_set", "input": {"recipe": "sft", "steps": TRAIN}}], ["Planned."]])
    ScriptedProvider.register("forgets", [
        ["Looks ready to me: answers are short and the grader passes them."],
        [{"tool": "review_file", "input": {"verdict": "ready", "numbers": ["30 of 30 references pass"]}}],
        ["Ready. 30 of 30 references pass."],
    ])
    c, s, project = _setup(live, "forgets")
    c.post(f"/api/session/{s['id']}/prompt", {"text": "train it"})
    c.post(f"/api/session/{s['id']}/wait", {"timeout": 30})
    got = _until(lambda: _review(c, s["id"]).get("state") == "done" and _review(c, s["id"]))
    assert got["verdict"] == "ready" and got["numbers"] == ["30 of 30 references pass"]
    _until(lambda: (project.store.get("job", got["job_id"]) or {}).get("state") == "succeeded")


def test_a_review_that_runs_out_of_time_says_so_and_blocks_nothing(live):
    ScriptedProvider.register("main", [[{"tool": "plan_set", "input": {"recipe": "sft", "steps": TRAIN}}], ["Planned."]])
    ScriptedProvider.register("slow", [["thinking", "still thinking"]], delay=3.0)
    c, s, project = _setup(live, "slow", minutes=0.02)
    c.post(f"/api/session/{s['id']}/prompt", {"text": "train it"})
    c.post(f"/api/session/{s['id']}/wait", {"timeout": 30})
    got = _until(lambda: _review(c, s["id"]).get("state") == "failed" and _review(c, s["id"]))
    assert "could not run" in got["text"].lower() and "minutes" in got["why"]
    approved = c.post(f"/api/session/{s['id']}/plan/approve", {})  # the approval flow is unchanged
    assert approved["approved"] and plan.require(project, s["id"], "train") == "s2"


def test_a_review_that_cannot_start_leaves_the_reason_and_the_plan_is_set(live, monkeypatch):
    def broken(*a, **k):
        raise RuntimeError("no engine")

    monkeypatch.setattr(review, "start", broken)
    ScriptedProvider.register("main", [[{"tool": "plan_set", "input": {"recipe": "sft", "steps": TRAIN}}], ["Planned."]])
    c, s, project = _setup(live, "unused")
    c.post(f"/api/session/{s['id']}/prompt", {"text": "train it"})
    c.post(f"/api/session/{s['id']}/wait", {"timeout": 30})
    t = _tools(c, s["id"])[0]
    assert t["state"] == "completed" and "could not run: RuntimeError: no engine" in json.loads(t["output"])["data_review"]
    assert _review(c, s["id"])["state"] == "failed" and len(c.get("/api/plan")[s["id"]]["steps"]) == 2


def _project(tmp_path):
    from opentrain.kernel.store import Store

    store = Store(tmp_path / ".opentrain")
    p = SimpleNamespace(state=tmp_path / ".opentrain", directory=tmp_path, store=store, services={},
                        session=lambda sid: store.get("session", sid))
    store.create("session", {"id": "ses_a", "title": "a"})
    return p


def test_a_plan_without_training_starts_no_review(tmp_path):
    p = _project(tmp_path)
    plan.set_plan(p, "ses_a", "score", [{"kind": "eval", "label": "Score the base", "estimate_usd": 1.0}])
    assert review.on_plan(p, "ses_a") is None and "data_review" not in plan.show(p, "ses_a")


def test_reviews_can_be_turned_off(tmp_path):
    p = _project(tmp_path)
    (tmp_path / "opentrain.jsonc").write_text('{"review": {"minutes": 0}}')
    plan.set_plan(p, "ses_a", "sft", TRAIN)
    assert review.on_plan(p, "ses_a") is None


def test_the_data_fingerprint_moves_with_the_data_not_the_price(tmp_path):
    from opentrain.data.datasets import Datasets

    p = _project(tmp_path)
    plan.set_plan(p, "ses_a", "sft", TRAIN)
    rec = plan._record(p, "ses_a")
    Datasets(p.state).add("qa", _rows(10))
    before = review.fingerprint(p, "ses_a", rec)
    plan.set_plan(p, "ses_a", "sft", [{**TRAIN[0], "estimate_usd": 9.0}, TRAIN[1]])
    assert review.fingerprint(p, "ses_a", plan._record(p, "ses_a")) == before
    time.sleep(1.1)  # change times are kept to the second
    Datasets(p.state).add("qa", _rows(5, start=50))
    assert review.fingerprint(p, "ses_a", rec) != before


def test_a_reply_without_a_filed_verdict_is_handed_over_as_it_is_never_read_as_one():
    """The old first-line read took "Not yet ready: 40% empty" for ready, right before paid training."""
    for reply in ("Not yet ready: 40% of rows have empty answers", "Ready? No. 30% duplicates.",
                  "I could not tell whether it is ready"):
        r = {"state": "done", "verdict": None, "reply": reply}
        assert review.line(r) == f"Data review: no verdict. The reviewer filed none. Its reply: {reply}"
        assert "Nothing to change" not in review.for_builder(r) and "blocks nothing" in review.for_builder(r)
    assert not hasattr(review, "parse")


def test_the_verdict_reads_in_plain_words_and_never_says_it_blocks():
    nr = {"state": "done", "verdict": "not_ready", "numbers": ["base 92% on training rows"],
          "change": "change the data, not the settings"}
    assert review.line(nr) == "Data review: not ready. base 92% on training rows. Change: change the data, not the settings"
    assert "blocks nothing" in review.for_builder(nr)
    assert review.for_builder({"state": "failed", "why": "x"}).startswith("Review could not run: x.")


def test_measure_finds_a_grader_a_stub_passes_and_rows_the_limit_cuts(tmp_path):
    from opentrain.data.datasets import Datasets
    from opentrain.kernel.tools.review import measure_dataset

    p = _project(tmp_path)
    ds = Datasets(p.state)
    rows = [{"id": f"r{i}", "prompt": f"Say something about item {i}. " + "word " * (400 if i < 3 else 5),
             "answer": "TODO"} for i in range(20)]
    ds.add("loose", rows, heldout=0.0)
    ds.update_meta("loose", grader={"type": "contains"})
    ctx = SimpleNamespace(project=p, session_id="ses_a", agent=SimpleNamespace(name="review"))
    m = measure_dataset(ctx, "loose", max_tokens=256)
    assert m["controls"]["stub 'TODO' passes"].startswith("20 of 20")
    assert m["token_limit"]["rows_over"] == 3 and m["recorded_scores_on_training_rows"] == "none recorded"


def test_only_the_review_agent_files_and_it_cannot_spend_or_write():
    from opentrain.kernel import agent, permission
    from opentrain.kernel.tool import ToolError
    from opentrain.kernel.tools.review import review_file

    agents, _ = agent.load()
    a = agents["review"]
    assert a.subagent and a.hidden
    for action in ("shell", "edit", "write", "job_start", "dataset_train", "dataset_eval", "plan_set", "plan_approve",
                   "dataset_edit", "question", "subagent"):
        assert permission.evaluate(a.permissions, action, "*") == "deny", action
    for action in ("data_measure", "review_file", "data_sample", "tasks_list"):
        assert permission.evaluate(a.permissions, action, "*") == "allow", action
    try:
        review_file(SimpleNamespace(agent=SimpleNamespace(name="train")), verdict="ready", numbers=[])
    except ToolError as exc:
        assert "only the review agent" in str(exc)
    else:
        raise AssertionError("filed")


def test_a_running_review_never_holds_back_the_push_to_carry_on_with_the_plan():
    from opentrain.kernel.loop import Runner

    jobs = SimpleNamespace(list=lambda sid, active=False: [{"id": "j1", "kind": "subagent", "data_review": "rv1"}])
    me = SimpleNamespace(project=SimpleNamespace(services={"jobs": jobs}))
    assert Runner._working(me, "ses_a") == []
    jobs.list = lambda sid, active=False: [{"id": "j2", "kind": "train"}, {"id": "j1", "data_review": "rv1"}]
    assert [j["id"] for j in Runner._working(me, "ses_a")] == ["j2"]


# ------------------------------------------------------------------ after the independent review


def _real(tmp_path):
    from opentrain.kernel.project import Project

    p = Project(tmp_path)
    sid = p.store.create("session", {"title": "run"})["id"]
    return p, sid


def test_a_failed_review_never_counts_as_the_chats_last_failed_job(tmp_path):
    from opentrain.kernel.loop import Runner

    p = _project(tmp_path)
    plan.set_plan(p, "ses_a", "sft", TRAIN)
    plan.approve(p, "ses_a")
    listed = [{"id": "j9", "state": "failed", "kind": "subagent", "data_review": "rv"},
              {"id": "j1", "state": "succeeded", "kind": "eval"}]
    p.services["jobs"] = SimpleNamespace(list=lambda sid, active=False: [] if active else listed)
    me = SimpleNamespace(project=p)
    me._working = lambda sid: Runner._working(me, sid)
    me._last_job_failed = Runner._last_job_failed
    assert Runner._plan_unfinished(me, "ses_a", pages=[]) is True
    listed[0].pop("data_review")  # the same failure from any other job: the person decides first
    assert Runner._plan_unfinished(me, "ses_a", pages=[]) is False


def test_reviews_cut_by_restarts_never_make_a_job_refused_and_the_plan_says_so(tmp_path):
    from opentrain.kernel.jobs import Jobs
    from opentrain.kernel.tool import ToolError

    p, sid = _real(tmp_path)
    for _ in range(3):
        p.store.create("job", {"session_id": sid, "kind": "subagent", "title": review.TITLE, "state": "failed",
                               "error": "the server restarted during the run", "data_review": "rv",
                               "time": {"created": 1.0}})
    me = SimpleNamespace(store=p.store, project=p, REPEAT_FAILURES=2, REFUSALS_TO_STOP=3, _refusals={})
    Jobs._refuse_repeat(me, sid, "subagent", review.TITLE)  # not refused
    for j in p.store.find("job", session_id=sid):
        p.store.update("job", j["id"], {"data_review": None})
    try:
        Jobs._refuse_repeat(me, sid, "subagent", review.TITLE)
    except ToolError:
        pass
    else:
        raise AssertionError("the same failures from another run are refused")

    plan.set_plan(p, sid, "sft", TRAIN)
    review._put(p, sid, {"state": "running", "token": "rv1"})
    review.cut_by_restart(p, {"data_review": "rv1"})
    got = plan.show(p, sid)["data_review"]
    assert got["state"] == "failed" and "restarted" in got["why"]


def test_the_reviewer_never_makes_a_paid_grading_call(tmp_path, monkeypatch):
    import pytest

    from opentrain.data.datasets import Datasets
    from opentrain.evals import graders
    from opentrain.kernel.tool import ToolError
    from opentrain.kernel.tools.data import dataset_grade
    from opentrain.kernel.tools.review import measure_dataset

    p = _project(tmp_path)
    ds = Datasets(p.state)
    ds.add("judged", _rows(10), heldout=0.0)  # a new dataset is graded by a judge
    calls = []
    monkeypatch.setattr(graders, "grade", lambda *a, **k: calls.append(a) or (_ for _ in ()).throw(AssertionError))
    ctx = SimpleNamespace(project=p, session_id="ses_a", agent=SimpleNamespace(name="review"))
    with pytest.raises(ToolError, match="costs a call: not run in review"):
        dataset_grade(ctx, "judged", "city1", row_id="r1")
    m = measure_dataset(ctx, "judged")
    assert "not run" in m["controls"] and not calls


def test_a_dry_run_never_counts_grading_steps_it_could_not_run_as_drops(tmp_path, monkeypatch):
    from opentrain.data.datasets import Datasets
    from opentrain.kernel.tools import data as data_tools
    from opentrain.kernel.tools.review import measure_dataset
    from opentrain.recipes.data.recipe import DataRecipe

    p = _project(tmp_path)
    Datasets(p.state).add("judged", _rows(10), heldout=0.0)
    monkeypatch.setattr(data_tools, "data_recipe_for", lambda ctx: (
        DataRecipe.parse({"filters": ["dedup", "grader"]}, "dataset"), "declared"))
    ctx = SimpleNamespace(project=p, session_id="ses_a", agent=SimpleNamespace(name="review"))
    dry = measure_dataset(ctx, "judged")["data_recipe_dry_run"]
    assert dry["examples_out"] == 10 and dry["dropped"] == [] and "grader" in dry["not_graded"][0]


def test_grading_in_measure_stops_at_its_time_budget_and_says_so(tmp_path, monkeypatch):
    from opentrain.data.datasets import Datasets
    from opentrain.kernel.tools import review as rt

    p = _project(tmp_path)
    ds = Datasets(p.state)
    ds.add("qa", _rows(10), heldout=0.0)
    ds.update_meta("qa", grader={"type": "exact"})
    monkeypatch.setattr(rt, "GRADE_SECONDS", 0.0)
    m = rt.measure_dataset(SimpleNamespace(project=p, session_id="ses_a", agent=None), "qa", sample=10_000)
    assert m["controls"]["rows"] == 10 and "grading budget ran out" in m["not_graded"]


def test_the_fingerprint_follows_the_base_model_and_settings_not_a_reworded_line(tmp_path):
    from opentrain.recipes import recipe as rc

    p, sid = _real(tmp_path)
    plan.set_plan(p, sid, "sft", TRAIN, brief={"data": "the qa rows"})
    fp = review.fingerprint(p, sid, plan._record(p, sid))
    plan.set_plan(p, sid, "sft", TRAIN, brief={"data": "all the question rows we imported"})
    assert review.fingerprint(p, sid, plan._record(p, sid)) == fp
    p.store.update("session", sid, {"metadata": {"model": {"base_model": "org/other-model"}}})
    fp2 = review.fingerprint(p, sid, plan._record(p, sid))
    assert fp2 != fp
    rc.write_meta(p, sid, {"recipes": {"training": {"method": "sft", "settings": {"max_tokens": 2048}}}})
    assert review.fingerprint(p, sid, plan._record(p, sid)) != fp2


def test_two_plans_set_at_once_start_one_review_and_a_filed_verdict_is_never_written_over(tmp_path):
    import threading

    from opentrain.data.datasets import Datasets

    p, sid = _real(tmp_path)
    Datasets(p.state).add("qa", _rows(10))  # data to review
    started = []
    p.services["agents"] = SimpleNamespace(find=lambda name: SimpleNamespace(model=None))
    p.services["agents"].get = p.services["agents"].find
    p.services["runner"] = SimpleNamespace(resolve_model=lambda session, agent: "scripted/chat")
    p.services["jobs"] = SimpleNamespace(
        start_local=lambda *a, **k: (time.sleep(0.2), started.append(a))[1] or p.store.create(
            "job", {"session_id": sid, "kind": "subagent", "state": "running"}),
        cancel=lambda *a, **k: None)
    plan.set_plan(p, sid, "sft", TRAIN)
    said = []
    threads = [threading.Thread(target=lambda: said.append(review.on_plan(p, sid))) for _ in range(2)]
    [t.start() for t in threads]
    [t.join() for t in threads]
    assert len(started) == 1 and sum("Same data" in s for s in said) == 1
    rv = plan._record(p, sid)["review"]
    assert rv["state"] == "running" and rv.get("job_id")

    reviewer = rv["session_id"]
    review.file(p, reviewer, "ready", ["0 of 40 stubs pass"])
    assert not review.fail(p, sid, rv["token"], "late timeout")  # the verdict stays
    assert not review._patch(p, sid, rv["token"], {"state": "running"}, running=True)
    assert plan._record(p, sid)["review"]["verdict"] == "ready"


SCRIPT = [{"kind": "eval", "label": "Score the base", "estimate_usd": 1.0},
          {"kind": "command", "label": "Train with my script", "estimate_usd": 4.0}]


def _with_recipe(p, method):
    p.store.update("session", "ses_a", {"metadata": {"recipe_design": {"recipe": {
        "method": method, "training": {"method": method, "settings": {}}}, "at": 1}}})


def test_a_script_step_is_reviewed_whatever_its_price_unless_it_only_measures(tmp_path, monkeypatch):
    """Two runs skipped the review because their script steps were stored at $0: what a step does decides, not
    its price. A script that only scores or samples a model (``about``) is not one that touches the data."""
    started = []
    monkeypatch.setattr(review, "start", lambda p, root, rec, fp, limit: started.append(rec) or "started")
    p = _project(tmp_path)
    (tmp_path / "rows.jsonl").write_text('{"prompt": "q", "answer": "a"}\n')
    for price in (4.0, 0, None):
        step = {**SCRIPT[1], "note": "reads rows.jsonl"}
        step = {k: v for k, v in step.items() if k != "estimate_usd"} if price is None else {**step, "estimate_usd": price}
        plan.set_plan(p, "ses_a", "own script", [SCRIPT[0], step])
        p.store.update("plan", plan._record(p, "ses_a")["id"], {"review": None})
        assert review.on_plan(p, "ses_a") == "started", price
        assert [s["label"] for s in review.reviewed_steps(p, "ses_a", started[-1]["steps"])] == ["Train with my script"]
    plan.set_plan(p, "ses_a", "own script", [SCRIPT[0], {**SCRIPT[1], "about": "base"},
                                             {"kind": "command", "label": "Score v1", "about": "version"}])
    assert review.on_plan(p, "ses_a") is None  # scripts that only measure a model: no review


def test_a_step_that_builds_training_data_is_reviewed_and_a_teacher_counts():
    steps = [{"id": "s1", "kind": "teach", "label": "Teacher solves tasks"}, {"id": "s2", "kind": "eval", "about": "base"},
             {"id": "s3", "kind": "sample_base"}, {"id": "s4", "kind": "train", "estimate_usd": 0.0}]
    assert [s["id"] for s in review.training_steps(steps)] == ["s1", "s4"]


def test_a_step_with_no_estimate_is_unpriced_never_zero_and_a_misnamed_price_is_named_back(tmp_path):
    """A price under another name used to read as $0, which hid the step from anything keyed on a price. It is
    named back as ignored, and the step stays unpriced (no figure), shown as such, until its real price arrives."""
    p = _project(tmp_path)
    out = plan.set_plan(p, "ses_a", "sft", [
        {"kind": "eval", "label": "a", "estimate_usd": 1.5}, {"kind": "train", "label": "b", "cost_usd": 2.4},
        {"kind": "train", "label": "c", "estimate_usd": 0}])
    steps = plan._record(p, "ses_a")["steps"]
    assert [s["estimate_usd"] for s in steps] == [1.5, None, 0.0]
    assert [bool(s.get("unpriced")) for s in steps] == [False, True, False]
    assert "cost_usd" in out["ignored"] and "estimate_usd" in out["ignored"] and "Unpriced" in out["ignored"]
    assert out["ignored"].endswith(": b") and "b" in out["unpriced"] and out["estimate_usd"] == 1.5
    with pytest.raises(plan.PlanError):
        plan.set_plan(p, "ses_a", "sft", [{"kind": "train", "estimate_usd": "~10 min"}])


def test_a_plan_set_before_any_data_waits_and_the_first_training_step_starts_the_review(tmp_path, monkeypatch):
    """Planned before a script builds its data, a review has nothing to look at: it waits instead of reporting
    "0 datasets, can't tell", and the first training job starts it with the files its command names."""
    started = []
    monkeypatch.setattr(review, "start", lambda p, root, rec, fp, limit, at=None: started.append(at) or "started")
    p = _project(tmp_path)
    _with_recipe(p, "sft")
    plan.set_plan(p, "ses_a", "own script", SCRIPT)
    said = review.on_plan(p, "ses_a")
    assert "waits for the training data" in said and not started
    assert plan._record(p, "ses_a")["review"]["state"] == "waiting"
    assert review.on_step(p, "ses_a", "s1") is None  # the base eval trains nothing: still waiting
    (tmp_path / "data").mkdir()
    (tmp_path / "data" / "sft.jsonl").write_text('{"prompt": "q", "answer": "a"}\n')
    (tmp_path / "train.py").write_text("print(1)")
    assert review.on_step(p, "ses_a", "s2", command="python train.py --data data/sft.jsonl", cwd=tmp_path) == "started"
    assert started == [{"label": "Train with my script", "command": "python train.py --data data/sft.jsonl",
                        "files": ["data/sft.jsonl"]}]


def test_a_review_brief_at_the_training_step_names_its_command_and_files(tmp_path):
    p = _project(tmp_path)
    _with_recipe(p, "sft")
    plan.set_plan(p, "ses_a", "own script", SCRIPT)
    text = review.brief(p, "ses_a", plan._record(p, "ses_a"),
                        {"label": "Train", "command": "python train.py --data d.jsonl", "files": ["d.jsonl"]})
    assert "python train.py --data d.jsonl" in text and "d.jsonl" in text.split("plan names")[1]


def test_data_files_a_step_names_are_found_and_sealed_ones_never(tmp_path):
    p = _project(tmp_path)
    (tmp_path / "a.jsonl").write_text("{}\n")
    (tmp_path / "s").mkdir()
    (tmp_path / "s" / "b.csv").write_text("x\n")
    (tmp_path / ".opentrain" / "heldout").mkdir(parents=True, exist_ok=True)
    (tmp_path / ".opentrain" / "heldout" / "c.jsonl").write_text("{}\n")
    got = review.named_files(p, ["train on a.jsonl --data=b.csv .opentrain/heldout/c.jsonl missing.jsonl run.py"],
                             cwd=tmp_path / "s")
    assert got == ["a.jsonl", "s/b.csv"]


def test_a_step_starting_on_data_changed_since_its_review_starts_a_new_one_and_the_same_data_none(tmp_path,
                                                                                                    monkeypatch):
    """A teacher or a script that built new rows after the review: the step that uses them gets a review of them."""
    started = []
    monkeypatch.setattr(review, "start", lambda p, root, rec, fp, limit, at=None: started.append(fp) or "started")
    p = _project(tmp_path)
    (tmp_path / "train.py").write_text("print(1)")
    (tmp_path / "sft.jsonl").write_text('{"prompt": "q", "answer": "a"}\n')
    plan.set_plan(p, "ses_a", "own script", SCRIPT)
    cmd = "python train.py --data sft.jsonl"
    assert review.on_step(p, "ses_a", "s2", command=cmd, cwd=tmp_path) == "started"  # no review yet: one starts
    rid = plan._record(p, "ses_a")["id"]
    p.store.update("plan", rid, {"review": {"state": "running", "fingerprint": started[-1], "token": "t"}})
    assert review.on_step(p, "ses_a", "s2", command=cmd, cwd=tmp_path) is None  # a running review is left to finish
    p.store.update("plan", rid, {"review": {"state": "done", "verdict": "ready", "fingerprint": started[-1]}})
    assert review.on_step(p, "ses_a", "s2", command=cmd, cwd=tmp_path) is None  # the same data: not again
    assert review.on_step(p, "ses_a", "s1", command="python eval.py", cwd=tmp_path) is None  # scoring the base
    time.sleep(1.1)
    (tmp_path / "sft.jsonl").write_text('{"prompt": "q", "answer": "a"}\n{"prompt": "r", "answer": "b"}\n')
    assert review.on_step(p, "ses_a", "s2", command=cmd, cwd=tmp_path) == "started" and len(started) == 2
    # free work names no step: it is never guessed to be one (the plan and the data's fingerprint start reviews)
    p.store.update("plan", rid, {"review": {"state": "waiting", "token": "w"}})
    assert review.on_step(p, "ses_a", None, command=cmd, cwd=tmp_path) is None


def test_a_data_files_rows_and_answers_are_counted_the_way_an_import_reads_them(tmp_path):
    """A distill run's review reported 0 labels: its rows had their answers under a name a fixed key missed.
    Rows are read the way an import reads them, whatever names hold the prompt and the answer."""
    p = _project(tmp_path)
    rows = [{"prompt": "Is my card payment reverted?", "answer": "reverted_card_payment"},
            {"question": "how long are top ups pending", "label": "pending_top_up"},
            {"messages": [{"role": "user", "content": "activate my card"},
                          {"role": "assistant", "content": "activate_my_card"}]},
            {"messages": [{"role": "user", "content": "weather?"},
                          {"role": "assistant", "content": None,
                           "tool_calls": [{"type": "function", "function": {"name": "weather", "arguments": "{}"}}]}]},
            {"prompt": "no answer yet"},
            {"id": 7}]
    (tmp_path / "labeled.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    got = review.file_rows(p, "labeled.jsonl")
    assert got["rows"] == 6 and got["with_answer"] == 4 and got["without_answer"] == 1 and got["no_prompt_found"] == 1
    assert "prompt=prompt, answer=answer" in got["read_as"] and "chat turns" in got["read_as"]
    (tmp_path / "rows.csv").write_text("input,output\nq,a\nr,\n")
    assert review.file_rows(p, "rows.csv")["with_answer"] == 1
    assert "not_counted" in review.file_rows(p, "missing.jsonl")
    line = review.count_line(got)
    assert line.startswith("labeled.jsonl: 6 rows, 4 with an answer to learn from, 1 with no prompt found")


def test_the_brief_and_data_measure_count_the_files_a_step_trains_on(tmp_path):
    from opentrain.kernel.tools.review import data_measure

    p = _project(tmp_path)
    (tmp_path / "work").mkdir()
    (tmp_path / "work" / "train_lora.jsonl").write_text(
        "\n".join(json.dumps({"messages": [{"role": "user", "content": f"q{i}"},
                                           {"role": "assistant", "content": f"a{i}"}]}) for i in range(5)) + "\n")
    plan.set_plan(p, "ses_a", "own script", [SCRIPT[0], {**SCRIPT[1], "note": "trains on work/train_lora.jsonl"}])
    text = review.brief(p, "ses_a", plan._record(p, "ses_a"))
    assert "work/train_lora.jsonl: 5 rows, 5 with an answer to learn from" in text
    ctx = SimpleNamespace(project=p, session_id="ses_rev")
    assert data_measure(ctx, "work/train_lora.jsonl")["with_answer"] == 5
    p.store.update("plan", plan._record(p, "ses_a")["id"],
                   {"review": {"state": "running", "session_id": "ses_rev", "files": ["work/train_lora.jsonl"]}})
    assert data_measure(ctx)["files"][0]["rows"] == 5


@pytest.mark.parametrize("minutes", [60, None])
def test_a_plan_set_after_the_persons_stop_is_not_approved_and_starts_no_review(live, minutes):
    """After Stop a job's news woke the agent, whose new plan was approved and started a reviewer that spends."""
    from opentrain.kernel import autonomy

    ScriptedProvider.register("main", [[{"tool": "plan_set", "input": {"recipe": "sft", "steps": TRAIN}}]]
                              + [["Planned."]] * 9)
    ScriptedProvider.register("held", [["No verdict."]] * 4)
    c, s, project = _setup(live, "held")
    sid, runner = s["id"], project.services["runner"]
    project.store.update("session", sid, {"metadata": {"autonomous": True, "auto_minutes": minutes}})
    runner.hold(sid)
    runner.prompt(sid, "Job x succeeded.", delivery="queue", synthetic=True, job_news=True)
    c.post(f"/api/session/{sid}/wait", {"timeout": 30})
    said = _tools(c, sid)[0]["output"]
    assert _reviewers(project, sid) == [] and project.store.find("job") == []
    assert not plan._record(project, sid).get("approved")
    assert autonomy.HELD_PLAN in said and "run its first step now" not in said
    c.post(f"/api/session/{sid}/prompt", {"text": "go on"})
    c.post(f"/api/session/{sid}/wait", {"timeout": 30})
    assert plan.require(project, sid, "eval") and plan._record(project, sid).get("approved")  # nothing is lost
