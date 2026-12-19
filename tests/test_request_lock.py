"""The request lock: the person's exact words on a hashed record, with readings, checks and what each recipe
builds against them; a reading that swaps what the words name shows as an alternative, and the report shows each
quote with its check result (UNVERIFIED until a check ran)."""

from __future__ import annotations

import json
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
    return types.SimpleNamespace(project=p, session_id=sid, agent=types.SimpleNamespace(name=agent))


def _said(ctx, words, role="user"):
    msg = ctx.project.store.create("message", {"session_id": ctx.session_id, "role": role})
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
    from opentrain.recipes.recipe import write_meta

    ctx = _chat(tmp_path)
    _said(ctx, "train me a small option chooser for my support bot")
    note_links(ctx, {"urls": ["https://arxiv.org/abs/2501.00001", "https://huggingface.co/datasets/example/picks"]})
    note_links(ctx, {}, {"url": TERM_URL}, opened=True)
    write_meta(ctx.project, ctx.session_id, {"recipe_terms": {"at": 0, "terms": {"option chooser": [TERM_URL]}}},
               keys=("recipe_terms",))
    REQ.lock(ctx.project, ctx.session_id, "a small option chooser", by="main")
    meant = {"term": "option chooser", "means": "a model that scores each option", "url": TERM_URL}
    rest = {"meant": meant, "baseline": {"option": "a keyword rule"}, "keep": "pick accuracy"}
    return ctx, {**RECIPE, **rest}


def test_main_true_with_an_instead_swap_is_checked_and_recorded_as_an_alternative(tmp_path):
    from opentrain.kernel.tool import ToolError
    from opentrain.kernel.tools import recipe_design as RD

    ctx, payload = _designed(tmp_path)
    swap = {"what": "an option chooser", "main": True, "instead": "a small reranker", "url": ""}
    with pytest.raises(ToolError, match="recorded as an alternative and asked_for.url is a source opened"):
        RD.recipe_file(ctx, **{**payload, "asked_for": swap})
    out = RD.recipe_file(ctx, **{**payload, "asked_for": {**swap, "url": TERM_URL}}).output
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
    out = RD.recipe_file(ctx, **{**payload, "asked_for": {"what": "an option chooser", "main": True,
                                                         "instead": "n/a"}}).output
    # "as asked" comes from the checks on the delivered model, never from the recipe's own fields
    assert "\u201ca small option chooser\u201d: an option chooser; as asked: UNVERIFIED" in out
    shown = RD.recipe_show(ctx)
    assert "an option chooser; as asked: UNVERIFIED" in shown["asked_versus_built"][0]


def test_the_request_tool_locks_words_and_nudges_a_reading_without_a_source(tmp_path):
    from opentrain.kernel.tool import ToolError
    from opentrain.kernel.tools import recipe_design as RD

    ctx, _ = _designed(tmp_path)
    with pytest.raises(ToolError, match="isn't in the person's messages"):
        RD.request_lock(ctx, quote="a reranker", reading="x")
    out = RD.request_lock(ctx, quote="option chooser", reading="a reranker")
    assert "names no source" in out["next"]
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
    for check, measure in (("error rate under 20%", {"metric": "error rate", "op": "<", "value": 0.2}),
                           ("beats the base model", {"metric": "error rate", "op": "beats_base"}),
                           ("error rate below 0.05", {"metric": "error rate", "op": "<", "value": 0.05}),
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
    frozen.freeze(state, tmp_path, "err", scorer={"command": "python3 s.py", "files": ["d.jsonl"]}, session_id=chat)
    line = REQ.asked_lines(p, chat)[0]
    assert "error rate under 20%: UNVERIFIED (not checkable yet" in line  # nothing delivered yet
    frozen.claim_final(state, "err", "v2", ["base"])
    ids = {m: frozen.score_command(state, tmp_path, "err", "final", label=m, candidate=m)["id"] for m in ("base", "v2")}
    frozen.note_final(state, "err", evals=ids, scored=1.0)
    line = REQ.asked_lines(p, chat)[0]
    assert "error rate under 20%: PASS (v2 error rate 0.12" in line and "against < 0.2" in line
    assert "beats the base model: PASS (v2 error rate 0.12 on test_" in line and "base 0.3" in line
    assert "error rate below 0.05: FAIL" in line
    assert "answers read naturally: UNVERIFIED (needs a judgment" in line
    assert "error rate at most 0.5: UNVERIFIED (needs a judgment" in line
    assert "as asked" not in line  # no recipe filed: nothing claims it was built as asked
