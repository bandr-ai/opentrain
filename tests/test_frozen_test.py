"""A frozen test: a setup check before the freeze, a hash after it, a practice slice with answers, a final slice
scored once on the pick and the base, predictions files graded by the frozen grader, the base screen, the data
check, and a report line that says UNVERIFIED when the evidence is missing."""

from __future__ import annotations

import json

import pytest

from opentrain.data import datasets as dsm
from opentrain.evals import datacheck, frozen
from opentrain.evals import datasets as evals
from opentrain.kernel import sandbox
from opentrain.kernel.engines.scripted import ScriptedProvider
from opentrain.kernel.state import state_dir


@pytest.fixture(autouse=True)
def isolated(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "xdg"))


def _test(tmp_path, n=12, grader=None):
    state = tmp_path / "state"
    ds = dsm.Datasets(state)
    rows = [{"prompt": f"item {i}", "completion": "done" if i % 2 else f"answer {i}"} for i in range(n)]
    ds.add("t", rows, heldout=1.0)
    ds.add("t", [{"prompt": f"train {i}", "completion": "done"} for i in range(4)], heldout=0.0)
    ds.update_meta("t", grader=grader or {"type": "exact"})
    return state, ds


def test_a_grader_that_passes_wrong_answers_is_not_frozen(tmp_path):
    state, ds = _test(tmp_path, grader={"type": "command", "command": "echo 1"})
    with pytest.raises(frozen.FrozenError, match="setup check"):
        frozen.freeze(state, tmp_path, "t")
    assert frozen.test_of(state, "t") is None and not evals.heldout_evaluated(state, "t")


def test_a_grader_with_no_references_needs_known_examples(tmp_path):
    state = tmp_path / "state"
    ds = dsm.Datasets(state)
    ds.add("open", [{"prompt": f"write {i}"} for i in range(6)], heldout=1.0)
    ds.update_meta("open", grader={"type": "regex", "pattern": "ok"})
    with pytest.raises(frozen.FrozenError, match="known examples"):
        frozen.freeze(state, tmp_path, "open")
    t = frozen.freeze(state, tmp_path, "open", known=[{"prompt": "p", "answer": "ok", "expect": "right"},
                                                       {"prompt": "p", "answer": "no", "expect": "wrong"}])
    assert t["setup"]["passed"] and t["setup"]["right"]["n"] == 1


def test_freeze_hashes_splits_and_then_refuses_changes(tmp_path):
    state, ds = _test(tmp_path)
    t = frozen.freeze(state, tmp_path, "t", final_share=0.5)
    whole = frozen.test_of(state, "t")
    assert t["practice_rows"] == 6 and t["final_rows"] == 6 and "final" not in t  # final ids are never handed out
    assert set(whole["practice"]).isdisjoint(whole["final"])
    assert set(whole["practice"]) | set(whole["final"]) == set(ds.heldout_ids("t"))
    assert t["setup"]["passed"] and t["setup"]["wrong"]["mean"] == 0.0
    assert evals.heldout_evaluated(state, "t")  # sealed: the tools refuse grader, system and row changes
    with pytest.raises(frozen.FrozenError, match="already frozen"):
        frozen.freeze(state, tmp_path, "t")
    ds.update_meta("t", grader={"type": "contains"})  # an edit by hand
    with pytest.raises(frozen.FrozenError, match="changed since it was frozen"):
        frozen.check_unchanged(state, tmp_path, "t")
    ScriptedProvider.register("fz", [])
    with pytest.raises(frozen.FrozenError):
        evals.run(state, tmp_path, "t", "scripted/fz", split="practice")


def test_a_new_test_records_what_it_replaces(tmp_path):
    state, ds = _test(tmp_path)
    old = frozen.freeze(state, tmp_path, "t")
    ds.add("t2", [{"prompt": f"q {i}", "completion": f"a {i}"} for i in range(6)], heldout=1.0)
    ds.update_meta("t2", grader={"type": "exact"})
    new = frozen.freeze(state, tmp_path, "t2", replaces=old["id"])
    assert new["replaces"] == old["id"] and frozen.test_of(state, "t")["replaced_by"] == new["id"]


def test_practice_returns_answers_final_stays_sealed_and_the_gate_reads_it(tmp_path):
    state, _ = _test(tmp_path)
    frozen.freeze(state, tmp_path, "t")
    ScriptedProvider.register("fz", [])
    p = evals.run(state, tmp_path, "t", "scripted/fz", split="practice")
    assert p["split"] == "practice" and p["slice"] == "practice" and p["untrained"]
    assert all("reason" in r for r in p["rows"]) and evals.answers(state, p["id"])[0]["answer"]
    assert {r["id"] for r in p["rows"]} == set(frozen.test_of(state, "t")["practice"])
    f = evals.run(state, tmp_path, "t", "scripted/fz", split="final")
    assert f["split"] == "heldout" and f["slice"] == "final" and not any("reason" in r for r in f["rows"])
    with pytest.raises(dsm.DatasetError):
        evals.answers(state, f["id"])
    assert evals.latest(state, "t", "scripted/fz")["id"] == f["id"]


def test_predictions_are_graded_by_the_frozen_grader_and_a_missing_row_counts_wrong(tmp_path):
    state, ds = _test(tmp_path)
    frozen.freeze(state, tmp_path, "t")
    rows = {r["id"]: r for r in ds.heldout_rows("t")}
    practice = frozen.test_of(state, "t")["practice"]
    answers = {i: dsm.reference_of(rows[i]) for i in practice[:-1]} | {"nope": "x"}
    rec = frozen.score_predictions(state, tmp_path, "t", answers, which="practice", label="ranker")
    s = rec["summary"]
    assert s["missing"] == 1 and s["extra_ids"] == 1 and s["passed"] == len(practice) - 1
    assert s["graded"] == len(practice) and rec["target"] == "ranker" and rec["slice"] == "practice"
    structured = frozen.score_predictions(state, tmp_path, "t", {i: {"label": 1} for i in practice}, which="practice",
                                          label="ranker2")
    assert structured["summary"]["passed"] == 0  # any JSON answer is graded, as JSON text


def test_a_predict_command_runs_on_practice_and_the_final_needs_the_sandbox(tmp_path, monkeypatch):
    state, _ = _test(tmp_path)
    frozen.freeze(state, tmp_path, "t")
    cmd = ("python3 -c \"import json,os;f=open(os.environ['OPENTRAIN_PREDICTIONS'],'w');"
           "[f.write(json.dumps({'id':json.loads(l)['id'],'answer':'done'})+chr(10)) "
           "for l in open(os.environ['OPENTRAIN_INPUTS'])]\"")
    got, _ = frozen.predict(state, tmp_path, "t", "practice", cmd)
    assert set(got) == set(frozen.test_of(state, "t")["practice"])
    monkeypatch.setattr(sandbox, "kind", lambda: "none")
    with pytest.raises(frozen.FrozenError, match="sandbox"):
        frozen.predict(state, tmp_path, "t", "final", cmd)


def test_the_final_is_claimed_once_on_the_pick(tmp_path):
    state, _ = _test(tmp_path)
    frozen.freeze(state, tmp_path, "t")
    frozen.claim_final(state, "t", "v2", ["base-model"])
    frozen.note_final(state, "t", evals={"base-model": "eval_b"})
    # a scoring that failed before the pick was scored can be claimed again; the base keeps its eval
    again = frozen.claim_final(state, "t", "v3", ["base-model"])
    assert again["evals"] == {"base-model": "eval_b"} and again["pick"] == "v3"
    frozen.note_final(state, "t", evals={"v3": "eval_p"}, scored=1.0)
    with pytest.raises(frozen.FrozenError, match="scored on v3"):
        frozen.claim_final(state, "t", "v4", ["base-model"])


def test_a_final_that_died_after_scoring_a_pick_can_be_finished_but_not_moved_to_another(tmp_path):
    """The job saves each score as it comes and marks the final scored at its end: a server that died in between left
    a scored pick that another claim would drop."""
    state, _ = _test(tmp_path)
    frozen.freeze(state, tmp_path, "t")
    frozen.claim_final(state, "t", "v2", ["base-model"], picks=["v3"])
    frozen.note_final(state, "t", job="job_dead", evals={"base-model": "eval_b", "v2": "eval_p"})
    with pytest.raises(frozen.FrozenError, match="already scored on v2"):
        frozen.claim_final(state, "t", "v4", ["base-model"], lambda j: False)
    again = frozen.claim_final(state, "t", "v2", ["base-model"], lambda j: False, ["v3"])
    assert again["evals"] == {"base-model": "eval_b", "v2": "eval_p"}  # only v3 is still to be scored


def test_the_base_screen_and_the_report_line_come_from_the_record(tmp_path):
    state, _ = _test(tmp_path)
    assert frozen.report_line(state).startswith("UNVERIFIED: no frozen test")
    frozen.freeze(state, tmp_path, "t")
    ScriptedProvider.register("fz", [])
    p = evals.run(state, tmp_path, "t", "scripted/fz", split="practice")
    screen = frozen.base_screen(state, "t")
    assert screen[0]["model"] == "scripted/fz" and screen[0]["eval"] == p["id"]
    assert screen[0]["failed"] == p["summary"]["graded"] - p["summary"]["passed"]
    assert "practice" in frozen.screen_lines(state)[0] and "item" not in frozen.screen_lines(state)[0]
    assert "UNVERIFIED, the final slice was not scored" in frozen.report_line(state)
    b = evals.run(state, tmp_path, "t", "scripted/fz", split="final")
    frozen.claim_final(state, "t", "pick-model", ["scripted/fz"])
    pick = frozen.score_predictions(state, tmp_path, "t", {}, which="final", label="pick-model")
    frozen.note_final(state, "t", evals={"scripted/fz": b["id"], "pick-model": pick["id"]}, scored=1.0)
    line = frozen.report_line(state)
    assert "pick-model (pick) 0.000" in line and b["id"] in line and "UNVERIFIED" not in line
    assert frozen.report(state)["verified"] and frozen.recorded_score(state, pick["id"])["final"]
    # a chat that froze no test of its own counts none: another chat's final never speaks for it
    mine = frozen.report(state, "ses_other")
    assert mine["tests"] == [] and "pick-model" not in frozen.report_line(state, "ses_other")


def test_a_data_check_records_what_a_separate_model_said(tmp_path):
    state, ds = _test(tmp_path)
    ScriptedProvider.register("checker", [["VERDICT: wrong | the label does not match"],
                                          ["VERDICT: correct | fine"], ["no verdict here"]])
    rows, source = datacheck.rows_of(state, "t", None)
    rec = datacheck.run(state, rows, source=source, n=3, model="scripted/checker")
    assert (rec["wrong"], rec["correct"], rec["unsure"], rec["checked"]) == (1, 1, 1, 3)
    assert datacheck.summaries(state)[0]["id"] == rec["id"]
    assert f"data check {rec['id']}" in frozen.report_line(state)
    f = tmp_path / "own.jsonl"
    f.write_text(json.dumps({"text": "a", "label": 1}) + "\n")
    rows, source = datacheck.rows_of(state, None, f)
    assert source == "file:own.jsonl" and rows[0]["label"] == 1


def _call(c, tool, **inp):
    r = c.post("/api/outside/call", {"name": tool, "input": inp})
    return r, (json.loads(r["output"]) if not r["is_error"] and r["output"].lstrip().startswith(("{", "[")) else None)


def _wait(c, r):
    jid = r["output"].split("job ")[1].split(" ")[0]
    job = c.post("/api/outside/call", {"name": "job_wait", "input": {"job_id": jid, "timeout": 30}})
    return json.loads(job["output"])


def test_the_eval_tool_runs_practice_then_the_final_once(live):
    c = live.client(live.proj)
    content = "".join(json.dumps({"question": f"q{i}", "answer": "done" if i % 2 else f"a{i}"}) + "\n" for i in range(12))
    c.post("/api/dataset/ft/upload", {"filename": "ft.jsonl", "content": content})
    c.patch("/api/dataset/ft", {"grader": {"type": "exact"}})
    ds = dsm.Datasets(state_dir(live.proj))
    if not ds.heldout_ids("ft"):
        pytest.skip("the upload put no rows in held-out")
    r, out = _call(c, "test_freeze", name="ft")
    assert not r["is_error"], r["output"]
    r, _ = _call(c, "dataset_eval", name="ft", model="scripted/ftm", split="heldout")
    assert r["is_error"] and "practice" in r["output"]
    ScriptedProvider.register("ftm", [])
    ScriptedProvider.register("ftb", [])
    r, _ = _call(c, "dataset_eval", name="ft", model="scripted/ftb")  # practice is the default on a frozen test
    assert not r["is_error"], r["output"]
    assert _wait(c, r)["result"]["split"] == "practice"
    r, _ = _call(c, "dataset_eval", name="ft", model="scripted/ftm", split="final")  # base: the screened one
    assert not r["is_error"], r["output"]
    res = _wait(c, r)["result"]
    assert set(res["final"]) == {"scripted/ftb", "scripted/ftm"} and res["pick"] == "scripted/ftm"
    r, _ = _call(c, "dataset_eval", name="ft", model="scripted/ftb2", split="final", base=["scripted/ftb"])
    assert r["is_error"] and "scored on scripted/ftm" in r["output"]
    _, shown = _call(c, "tests_show", name="ft")
    assert shown["final"]["scored"] and shown["practice"] and "final" not in str(shown.get("practice"))


def test_a_final_whose_job_died_can_be_scored_again(live):
    """Round 10 tool-agent: the server died while it scored the final slice. The claim kept the dead job's id, and
    every later final was refused as "being scored now"."""
    c = live.client(live.proj)
    content = "".join(json.dumps({"question": f"q{i}", "answer": f"a{i}"}) + "\n" for i in range(12))
    c.post("/api/dataset/fd/upload", {"filename": "fd.jsonl", "content": content})
    c.patch("/api/dataset/fd", {"grader": {"type": "exact"}})
    r, _ = _call(c, "test_freeze", name="fd")
    assert not r["is_error"], r["output"]
    ScriptedProvider.register("fdm", [])
    ScriptedProvider.register("fdb", [])
    r, _ = _call(c, "dataset_eval", name="fd", model="scripted/fdb")
    ended = _wait(c, r)
    assert ended["state"] == "succeeded"
    frozen.note_final(state_dir(live.proj), "fd", job=ended["id"])
    r, _ = _call(c, "dataset_eval", name="fd", model="scripted/fdm", split="final")
    assert not r["is_error"], r["output"]
    assert set(_wait(c, r)["result"]["final"]) == {"scripted/fdb", "scripted/fdm"}


def test_an_empty_reference_does_not_make_the_setup_check_contradict_itself(tmp_path):
    state = tmp_path / "state"
    ds = dsm.Datasets(state)
    ds.add("abstain", [{"prompt": f"q {i}", "completion": "" if i == 0 else f"a {i}"} for i in range(6)], heldout=1.0)
    ds.update_meta("abstain", grader={"type": "exact"})
    t = frozen.freeze(state, tmp_path, "abstain")  # row 0's right answer is empty: "an empty answer fails" is skipped
    assert t["setup"]["passed"], t["setup"]["problems"]


# a scoring script for a metric that is not a per-row answer (lower is better here): it reads the data and the
# candidate OpenTrain hands it, and prints the metric line last
SCORE_PY = """import json, os, sys
items = [json.loads(l) for p in os.environ["OPENTRAIN_DATA"].split(os.pathsep) if p for l in open(p)]
who = os.environ["OPENTRAIN_CANDIDATE"] or os.environ["OPENTRAIN_CANDIDATE_COMMAND"]
err = {"good": 0.1, "base": 0.4}.get(who, 0.9)
print("scoring", len(items), "items")
print(json.dumps({"metric": "error rate", "value": err, "higher_is_better": False,
                  "items": {i["id"]: err for i in items}}))
"""


def _scorer_test(tmp_path):
    state = tmp_path / "state"
    (tmp_path / "score.py").write_text(SCORE_PY)
    (tmp_path / "final.jsonl").write_text("".join(json.dumps({"id": f"f{i}"}) + "\n" for i in range(3)))
    (tmp_path / "dev.jsonl").write_text(json.dumps({"id": "d0"}) + "\n")
    t = frozen.freeze(state, tmp_path, "err", scorer={"command": "python3 score.py", "files": ["final.jsonl"],
                                                      "practice_files": ["dev.jsonl"], "metric": "error rate",
                                                      "higher_is_better": False})
    return state, t


def test_a_scorer_command_test_is_hashed_with_its_script_and_data_and_refuses_changes(tmp_path):
    state, t = _scorer_test(tmp_path)
    assert t["kind"] == "scorer" and t["setup"]["script"] == ["score.py"]
    rec = frozen.score_command(state, tmp_path, "err", "practice", label="base", candidate="base", untrained=True)
    assert rec["slice"] == "practice" and rec["summary"]["metric"] == "error rate" and len(rec["rows"]) == 1
    (tmp_path / "more.jsonl").write_text("".join(json.dumps({"id": f"m{i}"}) + "\n" for i in range(3)))
    other = frozen.score_command(state, tmp_path, "err", "practice", label="good", candidate="good",
                                 data=[str(tmp_path / "more.jsonl")])  # practice runs on any data it is given
    assert len(other["rows"]) == 3 and frozen.better(0.1, 0.4, False)
    with pytest.raises(frozen.FrozenError, match="practice data includes the final's frozen files"):
        frozen.score_command(state, tmp_path, "err", "practice", label="good", candidate="good",
                             data=[str(tmp_path / "final.jsonl")])  # never the final's own files
    with pytest.raises(frozen.FrozenError, match="scorer.code"):  # a script the command does not name as a file
        frozen.freeze(state, tmp_path, "err2", scorer={"command": "python3 -m score", "files": ["final.jsonl"],
                                                       "metric": "error rate", "higher_is_better": False})
    t2 = frozen.freeze(state, tmp_path, "err2", scorer={"command": "python3 -m score", "files": ["final.jsonl"],
                                                        "code": ["score.py"], "metric": "error rate",
                                                        "higher_is_better": False})
    (tmp_path / "score.py").write_text(SCORE_PY + "\n# edited\n")  # the listed code is frozen too
    with pytest.raises(frozen.FrozenError, match="changed since it was frozen"):
        frozen.check_unchanged(state, tmp_path, "err2")
    assert t2["kind"] == "scorer"
    (tmp_path / "score.py").write_text(SCORE_PY)
    (tmp_path / "score.py").write_text(SCORE_PY.replace("0.1", "0.0"))  # the script changed after the freeze
    with pytest.raises(frozen.FrozenError, match="changed since it was frozen"):
        frozen.score_command(state, tmp_path, "err", "practice", label="good", candidate="good")
    with pytest.raises(frozen.FrozenError, match="is a dataset"):
        dsm.Datasets(state).add("taken", [{"prompt": "p", "completion": "c"}], heldout=0.0)
        frozen.freeze(state, tmp_path, "taken", scorer={"command": "true", "files": ["dev.jsonl"], "metric": "m",
                                                        "higher_is_better": True})


def test_a_scorer_final_scores_several_picks_once_and_the_report_counts_it(tmp_path):
    state, t = _scorer_test(tmp_path)
    frozen.claim_final(state, "err", "good", ["base"], picks=["small"])
    evals = {}
    for m in ("base", "good", "small"):
        evals[m] = frozen.score_command(state, tmp_path, "err", "final", label=m, candidate=m,
                                        untrained=m == "base")["id"]
    frozen.note_final(state, "err", evals=evals, scored=1.0)
    with pytest.raises(frozen.FrozenError, match="scored on good, small"):
        frozen.claim_final(state, "err", "other", ["base"])
    line = frozen.report_line(state)
    assert "good (pick) error rate 0.1, lower is better" in line and "small (pick) error rate 0.9" in line
    assert "base error rate 0.4" in line and "UNVERIFIED" not in line and frozen.report(state)["verified"]


def test_scores_a_script_printed_itself_are_self_scored_and_offer_the_freeze_once(tmp_path):
    state = tmp_path / "state"
    (tmp_path / "eval.py").write_text("print('hi')")
    lines = ["step 3 loss=0.2", json.dumps({"metric": "reward", "value": 0.61, "higher_is_better": True}),
             json.dumps({"metric": "reward", "value": 0.64, "higher_is_better": True})]
    e = frozen.record_self_scored(state, "job_1", lines, command="python3 eval.py --n 5", files=["env.json"],
                                  directory=tmp_path, session_id="ses_1")
    assert e["scores"] == [{"metric": "reward", "value": 0.64, "higher_is_better": True}]
    assert e["offer"] == {"command": "python3 eval.py --n 5", "files": ["env.json", "eval.py"]}
    shown = frozen.self_scored_line(e, "eval-score")
    assert shown.startswith("Self-scored (not frozen): reward 0.64") and "eval freeze name=eval-score" in shown
    again = frozen.record_self_scored(state, "job_2", lines[1:], command="python3 eval.py --n 5", directory=tmp_path)
    assert again["offer"] is None and "eval freeze" not in frozen.self_scored_line(again)  # once per script
    assert frozen.record_self_scored(state, "job_3", ["no metric here"]) is None
    line = frozen.report_line(state, "ses_1")
    assert line.startswith("UNVERIFIED") and "self-scored (not frozen) by job job_1: reward 0.64" in line


def test_opentrains_own_held_out_evals_count_as_recorded_scores(tmp_path):
    state = tmp_path / "state"
    ds = dsm.Datasets(state)
    ds.add("own", [{"prompt": f"q {i}", "completion": "done"} for i in range(4)], heldout=1.0)
    ds.update_meta("own", grader={"type": "exact"})
    ScriptedProvider.register("own", [])
    rec = evals.run(state, tmp_path, "own", "scripted/own", split="heldout", session_id="ses_9")
    line = frozen.report_line(state, "ses_9")
    assert "recorded held-out eval (no frozen test) scripted/own on own" in line and rec["id"] in line
    assert "UNVERIFIED" not in line and frozen.report(state, "ses_9")["verified"]
    assert frozen.report_line(state, "ses_other").startswith("UNVERIFIED")


def test_predictions_read_answer_and_prediction_alike(tmp_path):
    p = tmp_path / "p.jsonl"
    p.write_text(json.dumps({"id": 1, "answer": "a"}) + "\n" + json.dumps({"id": 2, "prediction": "b"}) + "\n")
    assert frozen.read_predictions(p) == {"1": "a", "2": "b"}


def test_the_final_scores_a_command_run_base_and_pick_and_never_asks_to_publish(live):
    c = live.client(live.proj)
    content = "".join(json.dumps({"question": f"q{i}", "answer": "done"}) + "\n" for i in range(12))
    c.post("/api/dataset/fc/upload", {"filename": "fc.jsonl", "content": content})
    c.patch("/api/dataset/fc", {"grader": {"type": "exact"}})
    ds = dsm.Datasets(state_dir(live.proj))
    if not ds.heldout_ids("fc"):
        pytest.skip("the upload put no rows in held-out")
    r, _ = _call(c, "test_freeze", name="fc")
    assert not r["is_error"], r["output"]
    cmd = ("python3 -c \"import json,os;f=open(os.environ['OPENTRAIN_PREDICTIONS'],'w');"
           "[f.write(json.dumps({'id':json.loads(l)['id'],'answer':'done'})+chr(10)) "
           "for l in open(os.environ['OPENTRAIN_INPUTS'])]\"")
    r, _ = _call(c, "dataset_eval", name="fc", model="my-local-base", command=cmd, untrained=True)
    assert not r["is_error"], r["output"]
    assert _wait(c, r)["result"]["split"] == "practice"
    # a pick OpenTrain cannot ask, with no command: refused with the command route, not a publishing step
    r, _ = _call(c, "dataset_eval", name="fc", model="my-local-pick", split="final")
    assert r["is_error"] and "commands=" in r["output"] and "register" not in r["output"]
    if sandbox.kind() == "none":
        pytest.skip("the final runs a command only inside an OS sandbox")
    r, _ = _call(c, "dataset_eval", name="fc", model="my-local-pick", split="final", commands={"my-local-pick": cmd})
    assert not r["is_error"], r["output"]
    res = _wait(c, r)
    # the base reused the command that scored it on practice
    assert set((res.get("result") or {}).get("final") or {}) == {"my-local-base", "my-local-pick"}, res


def test_a_scorer_test_fixes_its_metric_and_direction_at_the_freeze_and_a_run_that_differs_is_not_comparable(
        tmp_path):
    from opentrain.kernel import metric
    from opentrain.kernel.tools.data import _metric_against

    state = tmp_path / "state"
    (tmp_path / "final.jsonl").write_text("{}\n")
    (tmp_path / "dev.jsonl").write_text("{}\n")
    with pytest.raises(frozen.FrozenError, match="scorer.metric and scorer.higher_is_better"):
        frozen.freeze(state, tmp_path, "wer", scorer={"command": "true", "files": ["final.jsonl"]})
    (tmp_path / "s.py").write_text(
        "import json,os\nwho=os.environ['OPENTRAIN_CANDIDATE']\n"
        "line={'base':{'metric':'wer','value':0.31,'higher_is_better':False},"
        "'tuned':{'metric':'wer','value':0.22,'higher_is_better':False},"
        "'flipped':{'metric':'wer','value':0.2,'higher_is_better':True},"
        "'other':{'metric':'cer','value':0.1,'higher_is_better':False}}[who]\nprint(json.dumps(line))")
    frozen.freeze(state, tmp_path, "wer", scorer={"command": "python3 s.py", "files": ["final.jsonl"], "metric": "wer",
                                                  "higher_is_better": False})
    run = {m: frozen.score_command(state, tmp_path, "wer", "practice", label=m, candidate=m, data=["dev.jsonl"])
           for m in ("base", "tuned", "flipped", "other")}
    # lower is better: the tuned model's 0.22 beats the base's 0.31, read from the frozen direction
    assert metric.higher_better(run["tuned"]) is False and metric.value(run["tuned"]) == 0.22
    assert "better, lower is better" in _metric_against(run["tuned"], run["base"], "base")
    assert "worse" in _metric_against(run["base"], run["tuned"], "tuned")
    for m in ("flipped", "other"):  # another direction or metric: kept, marked, never compared
        s = run[m]["summary"]
        assert s["comparable"] is False and s["mean_score"] is None and metric.value(run[m]) is None
        assert "not comparable" in _metric_against(run[m], run["base"], "base")
        assert "not comparable" in frozen.said(s)


def test_a_scorer_unit_stated_at_the_freeze_is_kept_on_every_score_and_shown_never_converted(tmp_path):
    state = tmp_path / "state"
    (tmp_path / "score.py").write_text(SCORE_PY)
    (tmp_path / "final.jsonl").write_text("".join(json.dumps({"id": f"f{i}"}) + "\n" for i in range(3)))
    frozen.freeze(state, tmp_path, "err", scorer={"command": "python3 score.py", "files": ["final.jsonl"],
                                                  "metric": "error rate", "higher_is_better": False,
                                                  "unit": "fraction"})
    frozen.claim_final(state, "err", "good", ["base"])
    evals = {m: frozen.score_command(state, tmp_path, "err", "final", label=m, candidate=m,
                                     untrained=m == "base")["id"] for m in ("base", "good")}
    frozen.note_final(state, "err", evals=evals, scored=1.0)
    final = frozen.report(state)["tests"][0]["final"]
    assert final["scores"]["good"]["unit"] == "fraction" and final["scores"]["good"]["value"] == 0.1
    assert "good (pick) error rate 0.1 fraction, lower is better" in frozen.report_line(state)


def test_a_judge_that_cannot_be_reached_is_no_verdict_never_a_failure_of_the_answer(monkeypatch):
    from opentrain.evals import graders
    from opentrain.kernel import complete as cm

    def down(*a, **k):
        raise cm.CompletionError("429 rate limited")

    monkeypatch.setattr(cm, "complete", down)
    with pytest.raises(graders.JudgeUnavailable):
        graders._judge({"type": "judge"}, "q", "a", "r", 0.7, "m")
    assert issubclass(graders.JudgeUnavailable, graders.GraderError)


def test_practice_grades_in_the_finals_wall_so_a_grader_that_needs_more_fails_there_first(tmp_path):
    """R7 trl: a reward whose runner needed what the wall stops (Docker) passed its setup on cached references and
    unwalled practice, then gave 0/164 on held-out rows. Practice now grades in the same wall."""
    if sandbox.kind() not in ("seatbelt", "bwrap"):
        pytest.skip("no OS sandbox here")
    (tmp_path / "reward.py").write_text(
        "def reward(prompt, answer, reference):\n"
        "    if answer == 'model':  # a new answer: the runner reaches outside (cached ones did not)\n"
        f"        open({str(tmp_path / 'runner.out')!r}, 'w').write('x')\n"
        "    return float(answer == reference)\n")
    state, ds = _test(tmp_path, grader={"type": "python", "path": "reward.py", "threshold": 1.0})
    frozen.freeze(state, tmp_path, "t")
    practice = frozen.test_of(state, "t")["practice"]
    score = lambda: frozen.score_predictions(state, tmp_path, "t", {i: "model" for i in practice},  # noqa: E731
                                             which="practice", label="m")
    if sandbox.kind() == "bwrap" and str(tmp_path).startswith("/tmp/"):
        score()  # bwrap gives the grader its own /tmp: the write lands there, never in the person's folder
    else:
        with pytest.raises(frozen.FrozenError, match="no row got a verdict from the grader: reward failed .it ran in "
                           "OpenTrain's eval sandbox: no network"):
            score()
    assert not (tmp_path / "runner.out").exists()


def test_a_practice_predict_command_runs_in_the_finals_wall(tmp_path):
    """R7 search-picks: a practice predict ran with network and writes, the final without; what the wall stops
    now fails on practice, with its error shown."""
    if sandbox.kind() not in ("seatbelt", "bwrap"):
        pytest.skip("no OS sandbox here")
    state, _ = _test(tmp_path)
    frozen.freeze(state, tmp_path, "t")
    cmd = f"echo x > {tmp_path / 'outside.txt'}"
    with pytest.raises(frozen.FrozenError, match="no network and no writes outside its own scratch folder"):
        frozen.predict(state, tmp_path, "t", "practice", cmd)


def test_a_reimported_copy_of_a_frozen_test_no_model_was_scored_on_is_not_fixed(tmp_path):
    """R7 trl (N17): trl-1.18.2-test re-imported the frozen rows; its grader edit and its delete were refused as
    "scored" though no model had been scored yet: the freeze's seal was read as a score."""
    state, ds = _test(tmp_path)
    frozen.freeze(state, tmp_path, "t")
    ds.add("copy", [{"prompt": f"item {i}", "completion": "done" if i % 2 else f"answer {i}"} for i in range(12)],
           heldout=1.0)
    assert evals.heldout_evaluated(state, "t") and not evals.heldout_evaluated(state, "copy")
    rows = {r["id"]: r for r in ds.heldout_rows("t")}
    practice = frozen.test_of(state, "t")["practice"]
    frozen.score_predictions(state, tmp_path, "t", {i: dsm.reference_of(rows[i]) for i in practice},
                             which="practice", label="m")
    assert evals.heldout_evaluated(state, "copy")  # scored under t now: the copy carries the seal
