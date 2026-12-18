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
