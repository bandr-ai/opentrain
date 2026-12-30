"""The request lock: the person's exact words on a hashed record, with readings, checks and what each recipe
builds against them; a reading that swaps what the words name shows as an alternative, and the report shows each
quote with its check result (UNVERIFIED until a check ran)."""

from __future__ import annotations

import json
import time
import types

import pytest

from opentrain.kernel import requirements as REQ

RECIPE = {
    "goal": "a model that picks one option from a list",
    "kind": "other",
    "base_model": "Qwen/Qwen3.5-4B",
    "datasets": [{"name": "picks", "url": "https://huggingface.co/datasets/example/picks", "size": "2k rows",
                  "use": "train"}],
    "training": {"method": "sft", "settings": {"lr": 1e-4}, "why": "the paper fine-tuned this way."},
    "sources": [{"claim": "lr 1e-4", "url": "https://arxiv.org/abs/2501.00001"}],
    "eval": "held-out lists: pick accuracy",
    "model_why": {"why": "the paper used it", "url": "https://arxiv.org/abs/2501.00001"},
}
TERM_URL = "https://huggingface.co/org/chooser"


def _chat(tmp_path, agent="recipe"):
    from opentrain.kernel.project import Project

    p = Project(tmp_path)
    sid = p.store.create("session", {"title": "run"})["id"]
    return types.SimpleNamespace(project=p, session_id=sid, result_bytes=None, agent=types.SimpleNamespace(name=agent))


def _said(ctx, words, role="user"):
    msg = ctx.project.store.create("message", {"session_id": ctx.session_id, "role": role,
                                                    "time": {"created": time.time()}})
    ctx.project.store.create("part", {"session_id": ctx.session_id, "message_id": msg["id"], "type": "text",
                                      "text": words})


def test_a_quote_must_be_the_persons_own_words(tmp_path):
    ctx = _chat(tmp_path)
    _said(ctx, "train me a small option picker for my support bot")
    _said(ctx, "a reranker would do", role="assistant")  # the agent's words are not theirs
    p, chat = ctx.project, ctx.session_id
    assert REQ.quote_supported(p, "small option picker") and REQ.quote_supported(p, "Option  Picker!", chat)
    assert not REQ.quote_supported(p, "a reranker would do") and not REQ.quote_supported(p, "option reranker")
    with pytest.raises(REQ.RequestError, match="isn't in the person's messages; quote their exact words"):
        REQ.lock(p, chat, "a small reranker", by="recipe")
    e = REQ.lock(p, chat, "a small option picker", by="main")
    assert e["quote"] == "a small option picker" and e["message"] == 1
    assert REQ.lock(p, chat, "a  small option picker", by="researcher")["id"] == e["id"]  # same words, same entry


def test_readings_and_checks_add_up_and_nothing_is_removed(tmp_path):
    ctx = _chat(tmp_path)
    _said(ctx, "train me a small option picker")
    p, chat = ctx.project, ctx.session_id
    e = REQ.lock(p, chat, "option picker", by="main")
    h = REQ.load(p)["hash"]
    REQ.note(p, chat, e["id"], by="researcher", reading="options in, one choice out", source=TERM_URL,
             check="given a list, the model returns one of its options")
    REQ.note(p, chat, "option picker", by="recipe", reading="per-option scores", ambiguous=True,
             check="given a list, the model returns one of its options")  # a repeated check is not added twice
    rec = REQ.load(p)
    got = rec["entries"][0]
    assert [r["by"] for r in got["readings"]] == ["researcher", "recipe"] and got["ambiguous"] is True
    assert len(got["checks"]) == 1 and got["checks"][0]["result"] is None and rec["hash"] != h
    assert not rec.get("tampered")


def test_a_later_message_can_replace_a_quote_and_an_earlier_one_cannot(tmp_path):
    ctx = _chat(tmp_path)
    _said(ctx, "train an option picker")
    _said(ctx, "make it a reranker for the list")
    p, chat = ctx.project, ctx.session_id
    old = REQ.lock(p, chat, "an option picker", by="main")
    newer = REQ.lock(p, chat, "a reranker for the list", by="main", supersedes=old["id"])
    assert REQ.entries(p, chat) == [REQ.load(p)["entries"][1]] and newer["supersedes"] == old["id"]
    assert REQ.entries(p, chat, current=False)[0]["superseded_by"] == newer["id"]  # still on record
    with pytest.raises(REQ.RequestError, match="later than the one"):
        REQ.lock(p, chat, "train an option picker", by="main", supersedes=newer["id"])


def test_a_record_edited_by_hand_is_marked_and_its_quotes_checked_again(tmp_path):
    ctx = _chat(tmp_path)
    _said(ctx, "train an option picker")
    p, chat = ctx.project, ctx.session_id
    REQ.lock(p, chat, "an option picker", by="main")
    path = p.state / REQ.FILE
    rec = json.loads(path.read_text())
    rec["entries"][0]["quote"] = "a reranker"
    path.write_text(json.dumps(rec))
    lines = REQ.asked_lines(p, chat)
    assert "edited outside its tools" in lines[0] and "[quote no longer found in their messages]" in lines[1]
    REQ.lock(p, chat, "train an option picker", by="main")  # a later write keeps the mark
    assert REQ.load(p)["tampered"]


def test_asked_versus_built_shows_unverified_until_a_check_ran(tmp_path):
    ctx = _chat(tmp_path)
    _said(ctx, "train an option picker")
    p, chat = ctx.project, ctx.session_id
    assert REQ.asked_lines(p, chat) == []
    e = REQ.lock(p, chat, "an option picker", by="main")
    assert "Checks: none: UNVERIFIED." in REQ.asked_lines(p, chat)[0]
    e = REQ.note(p, chat, e["id"], by="recipe", check="returns one of the options")
    assert "returns one of the options: UNVERIFIED" in REQ.asked_lines(p, chat)[0]
    with pytest.raises(REQ.RequestError, match="needs the record"):
        REQ.record_result(p, e["checks"][0]["id"], "pass", "", by="checker")
    REQ.record_result(p, e["checks"][0]["id"], "pass", "job_1 scored answers", by="checker")
    assert "returns one of the options: PASS" in REQ.asked_lines(p, chat)[0]


def _designed(tmp_path):
    from opentrain.kernel.tools.research import note_links

    ctx = _chat(tmp_path)
    _said(ctx, "train me a small option chooser for my support bot")
    note_links(ctx, {"urls": ["https://arxiv.org/abs/2501.00001", "https://huggingface.co/datasets/example/picks"]})
    note_links(ctx, {}, {"url": TERM_URL}, opened=True)
    e = REQ.lock(ctx.project, ctx.session_id, "a small option chooser", by="main")
    meant = {"term": "option chooser", "means": "a model that scores each option", "url": TERM_URL}
    rest = {"meant": meant, "baseline": {"option": "a keyword rule"}, "keep": "pick accuracy"}
    return ctx, {**RECIPE, **rest, "quotes": [e["id"]]}


def test_main_true_with_an_instead_swap_is_recorded_as_an_alternative(tmp_path):
    from opentrain.kernel.tools import recipe_design as RD

    ctx, payload = _designed(tmp_path)
    swap = {"what": "an option chooser", "main": True, "instead": "a small reranker", "url": "",
            "quotes": payload.pop("quotes")}
    out = RD.recipe_file(ctx, **{**payload, "asked_for": swap}).output  # no web page needed: recorded, not refused
    assert "**Against their words:** \u201ca small option chooser\u201d: an alternative to an option chooser: " \
           "a small reranker" in out
    assert "This recipe builds something else instead" in out  # recorded as main false, never as what was asked
    e = REQ.entries(ctx.project, ctx.session_id)[0]
    assert e["built"][-1]["as_asked"] is False and e["readings"][-1]["source"] == TERM_URL
    line = REQ.asked_lines(ctx.project, ctx.session_id)[0]
    assert "read as \u201coption chooser\u201d: a model that scores each option" in line and "an alternative" in line


def test_a_recipe_that_builds_what_they_asked_shows_as_asked(tmp_path):
    from opentrain.kernel.tools import recipe_design as RD

    ctx, payload = _designed(tmp_path)
    q = payload.pop("quotes")
    out = RD.recipe_file(ctx, **{**payload, "asked_for": {"what": "an option chooser", "main": True,
                                                         "instead": "n/a", "quotes": q}}).output
    # "as asked" comes from the checks on the delivered model, never from the recipe's own fields
    assert "\u201ca small option chooser\u201d: an option chooser; as asked: UNVERIFIED" in out
    shown = RD.recipe_show(ctx)
    assert "an option chooser; as asked: UNVERIFIED" in shown["asked_versus_built"][0]


def test_the_request_tool_locks_words_and_nudges_a_source_that_was_not_opened(tmp_path):
    from opentrain.kernel.tool import ToolError
    from opentrain.kernel.tools import recipe_design as RD

    ctx, _ = _designed(tmp_path)
    with pytest.raises(ToolError, match="isn't in the person's messages"):
        RD.request_lock(ctx, quote="a reranker", reading="x")
    out = RD.request_lock(ctx, quote="option chooser", reading="a reranker")
    assert out["next"] == "Recorded."  # no word list decides that a term needed a source
    out = RD.request_lock(ctx, quote="option chooser", reading="x", source="https://example.com/never-opened")
    assert "was not opened" in out["next"]
    out = RD.request_lock(ctx, quote="option chooser", reading="options in, a choice out", source=TERM_URL,
                          check="returns one option")
    assert out["next"] == "Recorded." and out["entry"]["readings"][-1]["opened"] is True
    assert "returns one option: UNVERIFIED" in RD.request_lock(ctx)["asked_versus_built"][1]
    lines = REQ.brief_lines(ctx.project, ctx.session_id)
    assert lines and "cite its source" in lines[0] and "options in, a choice out" in "\n".join(lines)


def test_the_final_report_asks_for_asked_versus_built_from_the_record(tmp_path):
    from opentrain.kernel import autonomy

    ctx = _chat(tmp_path)
    assert autonomy.asked_line(ctx.project, ctx.session_id) == ""
    _said(ctx, "train an option picker")
    REQ.lock(ctx.project, ctx.session_id, "an option picker", by="main")
    said = autonomy.asked_line(ctx.project, ctx.session_id)
    assert "**Asked versus built:**" in said and "\u201can option picker\u201d" in said and "UNVERIFIED" in said


def test_each_check_runs_against_the_delivered_models_recorded_scores(tmp_path):
    from opentrain.evals import frozen

    ctx = _chat(tmp_path)
    _said(ctx, "make my scorer better than the base model and keep the error rate under 20%")
    p, chat = ctx.project, ctx.session_id
    e = REQ.lock(p, chat, "make my scorer better than the base model", by="main")
    for check, measure in (("error rate under 20%", {"metric": "error rate", "op": "<", "value": 0.2, "unit": "fraction"}),
                           ("beats the base model", {"metric": "error rate", "op": "beats_base"}),
                           ("error rate below 0.05", {"metric": "error rate", "op": "<", "value": 0.05, "unit": "fraction"}),
                           # a value with no unit is never compared: the test's own unit may differ
                           ("error rate under 30", {"metric": "error rate", "op": "<", "value": 30}),
                           ("answers read naturally", None),
                           # words alone are never parsed for numbers, even when they name a threshold
                           ("error rate at most 0.5", None)):
        e = REQ.note(p, chat, e["id"], by="recipe", check=check, measure=measure)
    with pytest.raises(REQ.RequestError, match="op one of"):
        REQ.note(p, chat, e["id"], by="recipe", measure={"metric": "error rate", "op": "under", "value": 20})
    state = p.state
    (tmp_path / "s.py").write_text("import json,os\nwho=os.environ['OPENTRAIN_CANDIDATE']\nprint(json.dumps("
                                   "{'metric':'error rate','value':{'v2':0.12}.get(who,0.3),'higher_is_better':False}))")
    (tmp_path / "d.jsonl").write_text("{}\n")
    frozen.freeze(state, tmp_path, "err", scorer={"command": "python3 s.py", "files": ["d.jsonl"], "metric": "error rate",
                                                "higher_is_better": False, "unit": "fraction"}, session_id=chat)
    line = REQ.asked_lines(p, chat)[0]
    assert "error rate under 20%: UNVERIFIED (not checkable yet" in line  # nothing delivered yet
    frozen.claim_final(state, "err", "v2", ["base"])
    ids = {m: frozen.score_command(state, tmp_path, "err", "final", label=m, candidate=m)["id"] for m in ("base", "v2")}
    frozen.note_final(state, "err", evals=ids, scored=1.0)
    line = REQ.asked_lines(p, chat)[0]
    assert "error rate under 20%: PASS (v2 error rate 0.12" in line and "against < 0.2" in line
    assert "beats the base model: PASS (v2 error rate 0.12 on test_" in line and "base 0.3" in line
    assert "error rate below 0.05: FAIL" in line
    assert "error rate under 30: UNVERIFIED (" in line and "the check does not state its unit" in line
    assert "answers read naturally: UNVERIFIED (needs a judgment" in line
    assert "error rate at most 0.5: UNVERIFIED (needs a judgment" in line
    assert "as asked" not in line  # no recipe filed: nothing claims it was built as asked


def test_a_recipe_binds_only_the_quotes_it_names_never_every_quote(tmp_path):
    ctx = _chat(tmp_path)
    _said(ctx, "build me an option chooser. keep it under $20")
    p, chat = ctx.project, ctx.session_id
    a = REQ.lock(p, chat, "build me an option chooser", by="main")
    b = REQ.lock(p, chat, "keep it under $20", by="main")
    asked = {"what": "an option chooser", "main": True}
    # no ids: nothing is bound (the old fallback filed it against every quote)
    assert REQ.built(p, chat, "r1", asked, {"term": "reranker", "means": "x"}) == []
    # its term is word for word in a quote, but no id names it: still nothing (no word matching binds a quote)
    assert REQ.built(p, chat, "r1", asked, {"term": "option chooser", "means": "x"}) == []
    assert all(not e["built"] for e in REQ.entries(p, chat))
    hit = REQ.built(p, chat, "r2", asked, {"term": "", "means": ""}, ids=[a["id"]])
    assert [e["id"] for e in hit] == [a["id"]]
    assert not next(e for e in REQ.entries(p, chat) if e["id"] == b["id"])["built"]


def test_a_check_reads_only_the_delivered_pick_on_its_named_test_and_all_of_them_otherwise():
    acc = lambda v: {"pass_rate": v, "mean_score": v}  # noqa: E731
    delivered = [{"model": "v4", "test": "dev", "score": acc(0.40), "bases": {}},
                 {"model": "v4", "test": "final", "score": acc(0.90), "bases": {}}]
    m = {"metric": "pass_rate", "op": ">=", "value": 0.8, "unit": "fraction"}
    assert REQ.judge_check({"measure": {**m, "test": "final"}}, delivered)[0] == "pass"
    assert REQ.judge_check({"measure": {**m, "test": "dev"}}, delivered)[0] == "fail"
    result, said = REQ.judge_check({"measure": m}, delivered)  # no test named: every delivered test must hold
    assert result == "fail" and "0.4 on dev" in said and "0.9 on final" in said
    assert REQ.judge_check({"measure": {**m, "test": "other"}}, delivered)[0] == "unverified"


def test_a_check_in_another_unit_than_the_test_records_is_never_passed_or_converted():
    """'WER under 5%' locked before the scorer existed, against a scorer that records WER as a fraction: comparing
    0.009 with 5 would pass anything, so differing stated units leave it unverified, saying both."""
    wer = lambda v, unit=None: {"metric": "wer", "value": v, "higher_is_better": False,  # noqa: E731
                                **({"unit": unit} if unit else {})}
    m = {"metric": "wer", "op": "<", "value": 5.0, "unit": "percent"}
    got = REQ.judge_check({"measure": m}, [{"model": "v4", "test": "final", "score": wer(0.009, "fraction"), "bases": {}}])
    assert got[0] == "unverified" and "percent" in got[1] and "restate the check's value in fraction" in got[1]
    same = REQ.judge_check({"measure": m}, [{"model": "v4", "test": "final", "score": wer(0.9, "Percent"), "bases": {}}])
    assert same[0] == "pass" and same[1].endswith("against < 5 Percent")
    # a unit on one side only is not the same unit: never compared (85 percent is not > 0.9)
    one = REQ.judge_check({"measure": {"metric": "wer", "op": "<", "value": 0.05}},
                          [{"model": "v4", "test": "final", "score": wer(7.0, "percent"), "bases": {}}])
    assert one[0] == "unverified" and "the check does not state its unit" in one[1]
    other = REQ.judge_check({"measure": m}, [{"model": "v4", "test": "final", "score": wer(0.07), "bases": {}}])
    assert other[0] == "unverified" and "the test does not state the unit" in other[1]
    # a run that printed another metric or direction than the test froze is never read
    off = {**wer(0.01, "percent"), "mismatch": "metric 'cer' where the test froze 'wer'", "comparable": False}
    assert REQ.judge_check({"measure": m}, [{"model": "v4", "test": "final", "score": off, "bases": {}}])[0] == "unverified"
    # a per-row test's pass rate is a fraction: a check stated in percent is not compared with it
    pr = REQ.judge_check({"measure": {"metric": "pass_rate", "op": ">=", "value": 90, "unit": "percent"}},
                         [{"model": "v4", "test": "final", "score": {"pass_rate": 0.92, "mean_score": 0.92}, "bases": {}}])
    assert pr[0] == "unverified" and "in fraction" in pr[1]
    assert REQ._measure({"metric": "WER", "op": "<", "value": 5, "unit": " percent "})["unit"] == "percent"


def test_beats_base_holds_only_when_every_delivered_pick_beats_its_bases():
    err = lambda v: {"metric": "wer", "value": v, "higher_is_better": False}  # noqa: E731
    base = {"base": err(0.3)}
    delivered = [{"model": "a", "test": "final", "score": err(0.2), "bases": base},
                 {"model": "b", "test": "final", "score": err(0.4), "bases": base}]
    result, said = REQ.judge_check({"measure": {"metric": "wer", "op": "beats_base"}}, delivered)
    assert result == "fail" and "a wer 0.2" in said and "b wer 0.4" in said
    assert REQ.judge_check({"measure": {"metric": "wer", "op": "beats_base"}}, delivered[:1])[0] == "pass"


def _asked(ctx, question, options, answer, by=None, **kw):
    """The person answers a question card the way the page does."""
    import asyncio

    from opentrain.kernel.questions import Questions

    ctx.message_id, ctx.call_id = "msg_q", "call_q"
    cards = ctx.project.services.get("questions") or Questions(ctx.project)
    ctx.project.services["questions"] = cards

    async def go():
        waiting = asyncio.ensure_future(cards.ask(ctx, [{"question": question, "options": options, **kw}]))
        while not cards.waiting:
            await asyncio.sleep(0)
        cards.reply(next(iter(cards.waiting)), [answer if isinstance(answer, list) else [answer]], by=by)
        await waiting

    asyncio.run(go())


def test_what_they_answer_on_a_card_is_on_the_record_with_its_question(tmp_path):
    ctx = _chat(tmp_path)
    p, chat = ctx.project, ctx.session_id
    assert REQ.brief_lines(p, chat) == [] and REQ.beside_work(p, chat) == []  # nothing on record: nothing added
    _said(ctx, "train an option picker")
    _asked(ctx, "Which tone should it have?", ["Formal", "Plain"], "like our old\n support macros")
    _asked(ctx, "Which languages?", ["English", "All"], "English")
    _asked(ctx, "Keep the short ones?", ["Yes", "No"], "Yes")
    _asked(ctx, "And the long ones?", ["Yes", "No"], "Yes")  # the same word to another question is its own entry
    _asked(ctx, "Your key?", ["Skip"], "sk-private", secret=True)
    _asked(ctx, "Which size?", ["Small", "Large"], "Small", by="autonomous")  # answered for them
    p.store.create("question", {"session_id": chat, "status": "defaulted", "answers": [["Later"]],
                                "questions": [{"question": "When?", "options": ["Later"]}], "time": {"created": 1.0}})
    lines = REQ.brief_lines(p, chat)[1:]
    assert len(lines) == 4
    assert "\u201clike our old support macros\u201d (typed in answer to: Which tone" in lines[0]
    assert "in the agent's words and not theirs: \u201cEnglish\u201d (asked: Which languages?)" in lines[1]
    assert "Keep the short ones?" in lines[2] and "And the long ones?" in lines[3]
    assert not (p.state / REQ.FILE).exists()  # reading the record writes nothing
    # an answer is a quote like any other: read, checked, and shown in the report as only their words until then
    said = "\n".join(REQ.asked_lines(p, chat))
    assert "support macros" in said and "UNVERIFIED" not in said
    e = REQ.lock(p, chat, "like our old support macros", by="main")
    REQ.note(p, chat, e["id"], by="main", reading="short and friendly", check="reads like the macros")
    assert len(REQ.entries(p, chat)) == 4 and not REQ.load(p).get("tampered")
    assert "read as short and friendly; checks: reads like the macros" in REQ.brief_lines(p, chat)[1]


def test_a_subagents_card_is_on_its_chats_record_and_no_other(tmp_path):
    ctx = _chat(tmp_path)
    p, chat = ctx.project, ctx.session_id
    child = p.store.create("session", {"title": "sub", "parent_id": chat})["id"]
    other = p.store.create("session", {"title": "another"})["id"]
    _asked(types.SimpleNamespace(project=p, session_id=child, agent=ctx.agent), "Which?", ["A", "B"], "the older one")
    assert "the older one" in REQ.beside_work(p, chat)[1] and REQ.beside_work(p, child) == REQ.beside_work(p, chat)
    assert REQ.beside_work(p, other) == []


def test_a_later_answer_can_replace_what_they_asked_and_an_earlier_one_cannot(tmp_path):
    ctx = _chat(tmp_path)
    p, chat = ctx.project, ctx.session_id
    _said(ctx, "make it formal")
    _asked(ctx, "Which tone?", ["Formal", "Plain"], "plain after all")
    with pytest.raises(REQ.RequestError, match="only a later message"):
        REQ.lock(p, chat, "make it formal", by="main", supersedes="plain after all")
    REQ.lock(p, chat, "make it formal", by="main")
    REQ.lock(p, chat, "plain after all", by="main", supersedes="make it formal")
    assert [e["quote"] for e in REQ.entries(p, chat)] == ["plain after all"]


def test_the_plan_and_the_data_review_carry_what_they_asked_and_never_wait_on_it(tmp_path, monkeypatch):
    from opentrain.kernel import plan, review
    from opentrain.kernel.tools import train

    ctx = _chat(tmp_path)
    p, chat = ctx.project, ctx.session_id
    plan.set_plan(p, chat, "r", [{"kind": "train", "estimate_usd": 1}], goal="one small step")
    assert "request" not in train.plan_show(ctx)
    assert "What the person asked for" not in review.brief(p, chat, plan._record(p, chat))
    _asked(ctx, "Which tone?", ["Formal", "Plain"], "like our old support macros")
    assert "like our old support macros" in "\n".join(train.plan_show(ctx)["request"])
    set_ = train.plan_set(ctx, "r", [{"kind": "train", "estimate_usd": 1}], goal="one small step")
    assert "like our old support macros" in "\n".join(set_["request"])
    assert "like our old support macros" in review.brief(p, chat, plan._record(p, chat))

    def broken(*a, **k):
        raise ValueError("unreadable")

    monkeypatch.setattr(REQ, "load", broken)
    assert train.plan_show(ctx)["steps"] and "request" not in train.plan_show(ctx)
    assert review.brief(p, chat, plan._record(p, chat)).startswith("Data review brief")


def test_an_answer_that_repeats_a_sealed_task_is_withheld_from_the_briefs(tmp_path, monkeypatch):
    from opentrain.kernel.tools import recipe_design

    ctx = _chat(tmp_path)
    task = "write a function that merges two sorted lists of customer orders by their delivery date"
    monkeypatch.setattr(recipe_design, "_sealed_texts", lambda c: [task])
    _asked(ctx, "What should it do?", ["Other"], task)
    lines = "\n".join(REQ.brief_lines(ctx.project, ctx.session_id) + REQ.asked_lines(ctx.project, ctx.session_id))
    assert "customer orders" not in lines and recipe_design.WITHHELD in lines


def test_a_recipes_note_on_its_own_term_does_not_stand_in_for_the_reading_of_each_quote(tmp_path):
    ctx = _chat(tmp_path)
    _said(ctx, "train an option picker, and score it on data people marked")
    p, chat = ctx.project, ctx.session_id
    a, b = (REQ.lock(p, chat, q, by="main") for q in ("option picker", "score it on data people marked"))
    REQ.note(p, chat, b["id"], by="main", reading="the test set is labelled by people")
    REQ.built(p, chat, "rec_1", {"what": "an option picker"}, {"term": "option picker", "means": "scores each option"},
              ids=[a["id"], b["id"]])
    first, second = REQ.brief_lines(p, chat)[1:]
    assert "scores each option" in first  # nobody read this one: the recipe's note is all there is
    assert "labelled by people" in second and "scores each option" not in second


def test_the_reports_targets_start_from_what_they_asked_and_then_the_last_plans_goal(tmp_path):
    from opentrain.kernel import autonomy, plan

    ctx = _chat(tmp_path)
    _said(ctx, "train an option picker that beats the big ones")
    p, chat = ctx.project, ctx.session_id
    plan.set_plan(p, chat, "r", [{"kind": "train", "estimate_usd": 1}], brief={"done": "the timing run ends"})
    alone = autonomy.targets(p, chat)
    assert alone.startswith("the plan's goal (the timing run ends): met, missed")
    e = REQ.lock(p, chat, "beats the big ones", by="main")
    assert autonomy.targets(p, chat) == alone  # no check on record: as before
    for check in ("beats the big ones on accuracy", "answers as fast"):
        e = REQ.note(p, chat, e["id"], by="main", check=check)
    REQ.record_result(p, e["checks"][0]["id"], "fail", "job_1 scored both", by="checker")
    line = autonomy.targets(p, chat)
    assert line.startswith("what the person asked for, by the checks on record: 0 of 2 met, 1 missed, 1 not measured")
    assert line.endswith(alone)


def test_an_option_they_picked_is_never_their_words_and_never_replaces_what_they_typed(tmp_path):
    from opentrain.kernel.tools.recipe_design import person_messages, quoted

    ctx = _chat(tmp_path)
    p, chat = ctx.project, ctx.session_id
    _said(ctx, "train me a decision model")
    typed = REQ.lock(p, chat, "a decision model", by="main")
    _asked(ctx, "Which should I build?", ["A reranker (Recommended)", "A decision model"], "A reranker (Recommended)")
    assert person_messages(ctx, chat) == ["train me a decision model"]  # what `said:` and every quote is checked against
    assert not quoted(person_messages(ctx, chat), "A reranker") and not REQ.quote_supported(p, "A reranker", chat)
    picked = next(e for e in REQ.entries(p, chat) if e.get("options"))
    for words in ("A reranker", "A reranker (Recommended)", picked["id"]):
        with pytest.raises(REQ.RequestError):
            REQ.lock(p, chat, words, by="main", supersedes=typed["id"])
    REQ.note(p, chat, REQ.lock(p, chat, picked["id"], by="main")["id"], by="main", reading="scores each option")
    first, second = REQ.brief_lines(p, chat)[1:]
    assert "\u201ca decision model\u201d" in first
    assert "in the agent's words and not theirs: \u201cA reranker (Recommended)\u201d" in second and "scores each" in second
    report = REQ.asked_lines(p, chat)
    assert len(report) == 2 and "the agent's words and not theirs" in report[1]
    # what they typed before the card does not undo it; what they type after does
    with pytest.raises(REQ.RequestError, match="only a later message"):
        REQ.lock(p, chat, "train me", by="main", supersedes=picked["id"])
    _said(ctx, "no, not a reranker")
    REQ.lock(p, chat, "not a reranker", by="main", supersedes=picked["id"])
    assert [e["quote"] for e in REQ.entries(p, chat)] == ["a decision model", "not a reranker"]


def test_options_and_typed_words_in_one_answer_are_kept_apart(tmp_path):
    from opentrain.kernel.tools.recipe_design import person_messages

    ctx = _chat(tmp_path)
    p, chat = ctx.project, ctx.session_id
    _asked(ctx, "Tone?", ["Formal", "Plain", "Warm"], ["Plain", "Warm", "but never rude"], multiple=True)
    assert person_messages(ctx, chat) == ["but never rude"]
    picked, typed = REQ.brief_lines(p, chat)[1:]
    assert "\u201cPlain\u201d, \u201cWarm\u201d (asked: Tone?)" in picked and "but never rude" not in picked
    assert "\u201cbut never rude\u201d (typed in answer to: Tone?)" in typed


def test_a_long_record_is_cut_to_a_size_options_first_and_the_brief_names_the_call_that_reads_it_all(tmp_path):
    from opentrain.kernel import plan, review
    from opentrain.kernel.agent import Agents
    from opentrain.kernel.permission import Permissions
    from opentrain.kernel.tools import recipe_design

    ctx = _chat(tmp_path)
    p, chat = ctx.project, ctx.session_id
    _said(ctx, "train an option picker")
    REQ.lock(p, chat, "an option picker", by="main")
    for n in range(40):
        _asked(ctx, f"Question {n}: " + "which of these do you want for the thing above " * 3, ["Yes, do that", "No"],
               f"my own words {n}" if n in (15, 25) else "Yes, do that")
    lines = REQ.brief_lines(p, chat)
    assert len(json.dumps(lines, indent=1)) <= REQ.SHOWN
    assert "of 41 entries are not shown here: `recipe request`" in lines[1]
    text = "\n".join(lines)
    assert "an option picker" in text and "my own words 15" in text and "my own words 25" in text
    plan.set_plan(p, chat, "r", [{"kind": "train", "estimate_usd": 1}], goal="g")
    assert lines[1] in review.brief(p, chat, plan._record(p, chat))
    # the call it names reads every one, for the data reviewer too
    whole = recipe_design.request_lock(ctx)
    assert len(whole["entries"]) == 41 and len(whole["asked_versus_built"]) == 41
    assert not Permissions(p).hidden(Agents(p).get("review"), "request_lock")
    # one answer longer than the whole room is cut, and says so
    _asked(ctx, "Anything else?", ["No"], "a very long answer " * 2000)
    last = REQ.brief_lines(p, chat)
    assert len(json.dumps(last, indent=1)) <= REQ.SHOWN and "(cut: `recipe request`" in last[-1]


def test_one_long_message_keeps_its_reading_its_check_and_its_end(tmp_path):
    """A pasted spec as the first message: its last sentence, its reading and its check were cut off the brief."""
    ctx = _chat(tmp_path)
    p, chat = ctx.project, ctx.session_id
    for size, whole in ((40, True), (400, False)):
        spec = f"train a picker {size}. " + "it reads the ticket and picks one option. " * size + f"answer in under {size} ms"
        _said(ctx, spec)
        e = REQ.lock(p, chat, spec, by="main")
        REQ.note(p, chat, e["id"], by="main", reading="a small classifier", check="p95 latency on the test rows")
        line = REQ.brief_lines(p, chat)[-1]
        assert f"train a picker {size}." in line and f"answer in under {size} ms\u201d" in line
        assert line.endswith("read as a small classifier; checks: p95 latency on the test rows")
        assert ("(cut: `recipe request`" not in line) == whole
    assert len(json.dumps(REQ.brief_lines(p, chat), indent=1)) <= REQ.SHOWN


def test_the_record_pushes_nothing_out_of_a_long_plan(tmp_path):
    from opentrain.kernel import plan
    from opentrain.kernel.tool import MAX_OUTPUT, _normalize
    from opentrain.kernel.tools import train

    ctx = _chat(tmp_path)
    p, chat = ctx.project, ctx.session_id
    for n in range(30):  # each approval keeps a copy of the plan, so the result is long
        plan.set_plan(p, chat, "r", [{"kind": "train", "label": f"step {n} {k} " + "x" * 200} for k in range(5)])
        plan.approve(p, chat)
    tool = next(t for t in train.tools() if t.name == "plan_show")
    before = _normalize(train.plan_show(ctx), ctx, MAX_OUTPUT).output
    head, tail = before.split("\n\n... [")[0], before.split("] ...\n\n")[1]
    for n in range(40):
        _asked(ctx, f"Question {n}: " + "which of these do you want for the thing above " * 3, ["Yes", "No"], "Yes")
    after = _normalize(train.plan_show(ctx), ctx, tool.max_output).output
    assert '"request"' in after and head.lstrip("{") in after and after.endswith(tail)


def test_the_record_read_whole_withholds_a_sealed_tasks_text(tmp_path, monkeypatch):
    from opentrain.kernel.tools import recipe_design

    ctx = _chat(tmp_path)
    task = "write a function that merges two sorted lists of customer orders by their delivery date"
    monkeypatch.setattr(recipe_design, "_sealed_texts", lambda c: [task])
    _asked(ctx, "What should it do?", [task, "Other"], task)
    whole = json.dumps(recipe_design.request_lock(ctx))
    assert "customer orders" not in whole and recipe_design.WITHHELD in whole
