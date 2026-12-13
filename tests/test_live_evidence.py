"""What the Live workspace reads as evidence: the data manifest's identities and examples, the chat's paired
comparison, job release and cost settlement, hardware choice under a deadline and a budget, and the routes that
serve them. Held-out rows stay counts and ids."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from opentrain.data.tasks import Controls, HeldoutStore, Task, task_toml
from opentrain.kernel.project import Project
from opentrain.kernel.runspace import training_set
from opentrain.kernel.state import write_json
from opentrain.recipes import hardware
from opentrain.recipes.data.recipe import DataRecipe, apply, manifest_fields, split_id
from opentrain.recipes.data.sft import build_sft
from opentrain.web import api

SECRET = "SENTINEL-sealed-ask-7f3a"


def _row(i: int, ask: str, answer: str, **meta) -> dict:
    return {"id": f"tr{i}", "messages": [{"role": "user", "content": ask}, {"role": "assistant", "content": answer}],
            "meta": {"source": "traces", **meta}}


def _sealed(tmp: Path, project: Project, tid: str = "h1") -> None:
    t = Task(task_id=tid, instruction=f"{SECRET} please repair the frobnicator widget in the parser module now",
             repo="/src/w", base_commit="a" * 40, reference_commit="b" * 40, test_command="pytest -q",
             test_files=("tests/test_f.py",), created_at="2026-11-01T10:00:00+00:00")
    f = tmp / "build" / tid
    (f / "solution").mkdir(parents=True)
    (f / "task.toml").write_text(task_toml(t))
    (f / "instruction.md").write_text(t.instruction)
    (f / "solution" / "solution.patch").write_text("")
    HeldoutStore(project.state).add(f, Controls(reference=True, noop=False, wrong=False, seconds=1.0))


# ------------------------------------------------------------------ the recipe's report


def test_report_names_its_inputs_split_and_keeps_a_few_examples_per_step():
    rows = [("traces", _row(1, "Fix the login bug", "done")), ("traces", _row(2, "Fix the login bug", "done")),
            ("traces", _row(3, "Add a flag", "ok"))]
    kept, rep = apply(DataRecipe.parse({"filters": ["dedup"]}), rows,
                      {"split": {"id": split_id(["h2", "h1"]), "heldout": 2}})
    assert len(kept) == 2
    assert rep["source_snapshots"]["traces"]["rows"] == 3 and len(rep["source_snapshots"]["traces"]["id"]) == 16
    assert rep["split"] == {"id": split_id(["h1", "h2"]), "heldout": 2}  # order does not change the split id
    dedup = rep["steps"][1]
    assert dedup["dropped"] == 1 and dedup["why"] and dedup["samples"] == [{"id": "tr2", "ask": "Fix the login bug"}]
    assert manifest_fields(rep).keys() == {"source_snapshots", "split", "overlap_check"}
    # the same inputs give the same snapshot id; a changed row gives another
    _, again = apply(DataRecipe.parse({"filters": ["dedup"]}), [(s, json.loads(json.dumps(r))) for s, r in rows])
    assert again["source_snapshots"] == rep["source_snapshots"]
    rows[2][1]["messages"][1]["content"] = "changed"
    _, changed = apply(DataRecipe.parse({"filters": ["dedup"]}), rows)
    assert changed["source_snapshots"]["traces"]["id"] != rep["source_snapshots"]["traces"]["id"]


def test_a_step_that_rewrites_rows_it_keeps_shows_before_and_after():
    long = "x" * 1000
    sess = {"id": "s1", "messages": [{"role": "user", "content": "Refactor " + long},
                                     {"role": "assistant", "content": "first"}, {"role": "user", "content": "and?"},
                                     {"role": "assistant", "content": "second"}],
            "meta": {"source": "traces", "kind": "session",
                     "requests": [{"start": 0, "end": 2, "outcome": {"ended_well": False}},
                                  {"start": 2, "end": 4, "outcome": {"ended_well": True}}]}}
    _, rep = apply(DataRecipe.parse({"filters": ["ended_well"]}), [("traces", sess)])
    step = rep["steps"][1]
    assert step["dropped"] == 0 and len(step["changes"]) == 1
    ch = step["changes"][0]
    assert ch["id"] == "s1" and ch["before"]["learned_replies"] == 2 and ch["after"]["learned_replies"] == 1
    assert len(ch["before"]["ask"]) <= 160  # long text is cut


def test_rows_dropped_for_matching_sealed_work_show_ids_only(tmp_path):
    project = Project(tmp_path)
    _sealed(tmp_path, project)
    leak = _row(1, f"{SECRET} please repair the frobnicator widget in the parser module now", "done")
    out, _ = training_set(project.state, "r1")
    m = build_sft({}, project.state, out, extra=[leak, _row(2, "Add a flag", "ok")],
                  recipe=DataRecipe.parse({"filters": ["dedup", "decontaminate"]}))
    deco = next(s for s in m["recipe_steps"] if s["step"] == "decontaminate")
    assert deco["dropped"] == 1 and deco["samples"] == [{"id": "tr1"}]
    assert SECRET not in json.dumps(m)
    held = sorted(HeldoutStore(project.state).ids())
    assert m["split"] == {"id": split_id(held), "heldout": 1}
    assert m["overlap_check"]["ran"] is True and m["overlap_check"]["dropped"] == 1
    assert m["source_snapshots"]["traces"]["rows"] == 2


def test_dataset_build_records_split_grader_and_output_path(tmp_path):
    from opentrain.data.datasets import Datasets

    ds = Datasets(Project(tmp_path).state)
    rows = [{"question": f"q{i}", "answer": "yes"} for i in range(30)]
    ds.add("qa", rows)
    out = tmp_path / "train.jsonl"
    m = ds.training_file("qa", out)
    assert m["file"] == str(out) and len(m["split"]["id"]) == 16 and m["split"]["heldout"] == len(ds.heldout_rows("qa"))
    assert m["grader"]["type"] and "fingerprint" in m["grader"]
    assert m["source_snapshots"]["qa"]["rows"] == m["recipe_steps"][0]["kept"]["qa"]


# ------------------------------------------------------------------ the Data tab's manifest


def _chat(tmp_path: Path) -> tuple[Project, str]:
    project = Project(tmp_path)
    s = project.store.create("session", {"title": "train", "metadata": {"run_id": "r1"}})
    return project, s["id"]


def test_chat_manifest_shape(tmp_path):
    project, sid = _chat(tmp_path)
    _sealed(tmp_path, project)
    out, _ = training_set(project.state, "r1")
    extra = [_row(1, "Fix the login bug", "done"), _row(2, "Fix the login bug", "done"), _row(3, "Add a flag", "ok"),
             _row(4, f"{SECRET} please repair the frobnicator widget in the parser module now", "x")]
    build_sft({}, project.state, out, extra=extra, recipe=DataRecipe.parse({"filters": ["dedup", "decontaminate"]}))
    m = api.chat_manifest(project, sid)
    assert m["available"] and len(m["manifest_id"]) == 16 and m["format"] == "openai-chat-tools"
    assert m["output"] == {"kind": "sft", "unit": "examples", "count": 2, "tasks": None, "path": str(out),
                           "sha256": m["output"]["sha256"]}
    assert m["sources"] == [{"name": "traces", "kind": "your sessions", "count": 4, "kept": 2,
                             "snapshot_id": m["sources"][0]["snapshot_id"]}]
    r = m["recipe"]
    assert r["hash"] and r["seed"] == 0 and r["filters"] == ["dedup", "decontaminate"]
    assert [(s["step"], s["in"], s["out"], s["dropped"]) for s in r["steps"]] == [("dedup", 4, 3, 1),
                                                                                  ("decontaminate", 3, 2, 1)]
    assert [(e["step"], e["count"]) for e in m["exclusions"]] == [("dedup", 1), ("decontaminate", 1)]
    assert all(e["reason"] for e in m["exclusions"])
    assert m["split"]["heldout"] == 1 and len(m["split"]["split_id"]) == 16 and m["split"]["train"] == 2
    assert m["split"]["overlap_check"]["ran"] and m["split"]["frozen"] == []
    assert [e["ask"] for e in m["final_examples"]] == ["Fix the login bug", "Add a flag"]
    assert SECRET not in json.dumps(m)


def test_chat_manifest_before_any_build_and_for_an_old_manifest(tmp_path):
    project, sid = _chat(tmp_path)
    assert api.chat_manifest(project, sid)["available"] is False
    out, mpath = training_set(project.state, "r1")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"messages": [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "yo"}]}) + "\n")
    write_json(mpath, {"examples": 1, "tasks": [], "skipped": [{"task_id": "t9", "reason": "not a verified pass"}]})
    m = api.chat_manifest(project, sid)  # written before recipes and split ids: what is known, the rest None
    assert m["available"] and m["recipe"] is None and m["sources"] == [] and m["split"]["split_id"] is None
    assert m["exclusions"] == [{"step": "build", "reason": "not a verified pass", "count": 1, "examples": [{"id": "t9"}]}]
    assert m["final_examples"][0]["answer"] == "yo"


# ------------------------------------------------------------------ the Metrics tab's paired comparison


def _scores(project: Project, sid: str, name: str, rows: list[tuple], at: float) -> None:
    import os

    from opentrain.evals.scores import file_stem

    p = project.state / "heldout" / "scores" / "by-chat" / file_stem(sid) / f"{file_stem(name)}.json"
    body = {"name": name, "scores": [{"task_id": t, "passed": ok, "graded": graded, **extra}
                                     for t, ok, graded, *more in rows for extra in [more[0] if more else {}]]}
    write_json(p, body)
    os.utime(p, (at, at))


def test_chat_comparison_pairs_matched_tasks_with_losses_first(tmp_path):
    project, sid = _chat(tmp_path)
    _scores(project, sid, "base:Qwen/Q", [("t1", True, True), ("t2", False, True), ("t3", True, True),
                                          ("t4", False, True), ("t5", True, True), ("t6", False, False),
                                          ("t7", True, True, {"task_digest": "aaa"}), ("t8", True, True)], 100)
    _scores(project, sid, "v1", [("t1", False, True), ("t2", True, True), ("t3", True, True), ("t4", False, True),
                                 ("t5", True, True), ("t6", True, True), ("t7", True, True, {"task_digest": "bbb"}),
                                 ("t9", True, True), ("t2", True, True)], 200)  # t2 twice: one task
    c = api.chat_comparison(project, sid)
    assert c["available"] and c["baseline"]["name"] == "base:Qwen/Q" and c["candidate"]["name"] == "v1"
    assert c["candidate"]["attempts"] == 9 and c["candidate"]["tasks"] == 8
    assert c["counts"] == {"regressed": 1, "fixed": 1, "ungraded": 1, "incomparable": 1, "new": 1, "dropped": 1,
                           "unchanged_fail": 1, "unchanged_pass": 2}
    assert c["matched"] == 7 and c["graded_both"] == 5
    assert [r["change"] for r in c["rows"]][:4] == ["regressed", "fixed", "ungraded", "incomparable"]
    assert c["rates"]["baseline"] == pytest.approx(3 / 5) and c["rates"]["candidate"] == pytest.approx(3 / 5)
    assert c["rates"]["delta_points"] == 0.0 and not c["provisional"] and len(c["limits"]) == 3
    assert api.chat_comparison(project, sid, a="v1", b="base:Qwen/Q")["counts"]["regressed"] == 1  # the other way


def test_chat_comparison_keeps_the_trained_model_as_candidate_when_base_is_rescored_last(tmp_path):
    project, sid = _chat(tmp_path)
    _scores(project, sid, "base:Qwen/Q", [("t1", False, True), ("t2", True, True)], 100)
    _scores(project, sid, "v1", [("t1", True, True), ("t2", True, True)], 200)
    _scores(project, sid, "base:Qwen/Q", [("t1", False, True), ("t2", True, True)], 300)  # base scored again after
    c = api.chat_comparison(project, sid)
    assert c["baseline"]["name"] == "base:Qwen/Q" and c["candidate"]["name"] == "v1"
    assert c["counts"]["fixed"] == 1 and c["counts"]["regressed"] == 0


def test_chat_comparison_reads_repeated_attempts_by_rate_like_the_doctor(tmp_path):
    from opentrain.recipes import doctor as D

    project, sid = _chat(tmp_path)
    base = [("t", True, True)] * 4 + [("u", True, True), ("u", False, True)]
    cand = [("t", True, True), ("t", False, True), ("t", True, True), ("t", False, True),
            ("u", False, True), ("u", True, True)]  # u: pass-then-fail vs fail-then-pass, both 1/2
    _scores(project, sid, "base:Qwen/Q", base, 100)
    _scores(project, sid, "v1", cand, 200)
    c = api.chat_comparison(project, sid)
    rows = {r["task_id"]: r for r in c["rows"]}
    assert rows["t"]["change"] == "regressed" and rows["u"]["change"] == "unchanged_fail"
    assert rows["t"]["baseline_attempts"] == {"passes": 4, "attempts": 4, "rate": 1.0}
    assert rows["t"]["candidate_attempts"] == {"passes": 2, "attempts": 4, "rate": 0.5}
    assert rows["t"]["candidate"] is None  # several attempts: read by rate, no single verdict
    assert c["rates"]["baseline"] == pytest.approx(0.75) and c["rates"]["candidate"] == pytest.approx(0.5)
    as_rows = lambda body: [{"task_id": t, "passed": p, "graded": g} for t, p, g in body]  # noqa: E731
    d = D.compare(D.per_task_scores(as_rows(base))[0], D.per_task_scores(as_rows(cand))[0])
    assert d.regressed == ["t"] and d.fixed == []  # the doctor reads the same rows the same way


def test_verdict_uses_an_exact_sign_test():
    from opentrain.evals.attempts import sign_test_p

    assert sign_test_p(5, 0) == pytest.approx(0.0625)
    assert api.verdict(5, 0) == "close"  # five of five improving is still too few to call a gain
    assert api.verdict(6, 0) == "better" and api.verdict(0, 6) == "worse"
    assert api.verdict(7, 3) == "close" and api.verdict(0, 0) == "same"


def test_chat_comparison_is_provisional_while_an_eval_runs_and_empty_alone(tmp_path):
    project, sid = _chat(tmp_path)
    assert api.chat_comparison(project, sid)["available"] is False
    _scores(project, sid, "base:Qwen/Q", [("t1", True, True)], 100)
    alone = api.chat_comparison(project, sid)
    assert alone["available"] is False and alone["candidate"]["name"] == "base:Qwen/Q" and alone["limits"]
    project.store.create("job", {"session_id": sid, "kind": "eval", "state": "running", "title": "Score v1"})
    _scores(project, sid, "v1", [("t1", True, True)], 200)
    c = api.chat_comparison(project, sid)
    assert c["provisional"] and c["running"][0]["title"] == "Score v1" and "provisional" in c["limits"][-1]
    other = project.store.create("session", {"title": "other"})["id"]
    assert api.chat_comparison(project, other)["choices"] == []  # another chat's scores are not this chat's


# ------------------------------------------------------------------ job release and cost


def test_job_evidence_passes_release_through_and_never_invents_a_cost():
    bare = api.job_evidence({"state": "running"})
    assert bare == {"release": {"state": "unknown", "at": None, "evidence": None},
                    "cost_status": {"usd": None, "source": "unknown", "settlement": "unknown",
                                    "final_cost_pending": False}}
    rel = {"state": "released", "at": 5.0, "evidence": "modal app stopped", "provider": "modal"}
    j = api.job_evidence({"state": "succeeded", "cost_usd": 1.2, "cost_source": "estimate", "release": rel})
    assert j["release"] == rel and j["cost_status"]["settlement"] == "pending" and j["cost_status"]["final_cost_pending"]
    assert api.job_evidence({"state": "running", "cost_usd": 0.3, "cost_source": "estimate"})["cost_status"][
        "settlement"] == "estimate"
    assert api.job_evidence({"state": "succeeded", "cost_usd": 1.4, "cost_source": "modal"})["cost_status"] == \
        {"usd": 1.4, "source": "modal", "settlement": "billed", "final_cost_pending": False}


# ------------------------------------------------------------------ hardware under a deadline and a budget


OPTS = [{"gpu": "A", "minutes": 70, "usd": 3.5}, {"gpu": "B", "minutes": 30, "usd": 3.0}]


def test_pick_is_the_cheapest_that_meets_deadline_and_budget():
    assert hardware.pick(OPTS, 40, 8)["gpu"] == "B" and hardware.pick(OPTS, 40, 8)["fits"] is True
    assert hardware.pick([{"gpu": "A", "minutes": 20, "usd": 1.0}, OPTS[1]], 40, 8)["gpu"] == "A"
    assert hardware.pick(OPTS)["gpu"] == "B" and hardware.pick([]) is None


@pytest.mark.parametrize("deadline,budget,binding,gpu", [
    (20, 8, "deadline", "B"),             # nothing finishes in 20 min: the fastest within budget
    (90, 2, "budget", "B"),               # nothing costs $2: the cheapest in time
    (20, 2, "deadline and budget", "B"),  # neither can be met
    (40, 3.2, None, "B"),
])
def test_pick_names_the_binding_constraint_when_nothing_fits(deadline, budget, binding, gpu):
    got = hardware.pick(OPTS, deadline, budget)
    assert got["gpu"] == gpu and got["binding"] == binding and got["fits"] is (binding is None)
    if binding:
        assert got["reason"] and "estimates" in got["reason"]


def test_pick_when_the_in_time_options_cost_too_much_and_the_cheap_ones_are_late():
    opts = [{"gpu": "fast", "minutes": 20, "usd": 9.0}, {"gpu": "slow", "minutes": 90, "usd": 2.0}]
    got = hardware.pick(opts, 40, 5)
    assert got["fits"] is False and got["binding"] == "deadline and budget" and got["gpu"] == "fast"
    assert "fast" in got["reason"] and "slow" in got["reason"]


# ------------------------------------------------------------------ the routes


def test_session_routes_serve_manifest_comparison_and_release(live):
    c = live.client(live.proj)
    sid = c.post("/api/session", {})["id"]
    p = live.hub.project(str(live.proj))
    p.store.update("session", sid, {"metadata": {"run_id": "r1"}})
    out, _ = training_set(p.state, "r1")
    build_sft({}, p.state, out, extra=[_row(1, "Fix it", "done")], recipe=DataRecipe.parse({"filters": ["dedup"]}))
    _scores(p, sid, "base:Qwen/Q", [("t1", False, True)], 100)
    _scores(p, sid, "v1", [("t1", True, True)], 200)
    p.store.create("job", {"session_id": sid, "kind": "train", "state": "succeeded", "title": "SFT",
                           "cost_usd": 2.0, "cost_source": "estimate",
                           "release": {"state": "released", "at": 1.0, "evidence": "stopped"}})
    data = c.get(f"/api/session/{sid}/data")
    assert "tasks" in data and data["manifest"]["available"] and data["manifest"]["output"]["count"] == 1
    metrics = c.get(f"/api/session/{sid}/metrics")
    assert "scores" in metrics and metrics["comparison"]["counts"]["fixed"] == 1
    assert c.get(f"/api/session/{sid}/metrics", a="v1", b="base:Qwen/Q")["comparison"]["counts"]["regressed"] == 1
    run = c.get(f"/api/session/{sid}/runs")[0]
    assert run["release"]["state"] == "released" and run["cost_status"]["final_cost_pending"] is True
    job = c.get("/api/job", session=sid)[0]
    assert job["release"]["state"] == "released" and c.get(f"/api/job/{job['id']}")["cost_status"]["usd"] == 2.0


def test_gate_reads_repeated_attempts_by_rate():
    from opentrain.evals.gate import Score, decide

    base = [Score("t", True)] * 4 + [Score("u", False)]
    cand = [Score("t", p) for p in (True, False, True, False)] + [Score("u", False)]
    d = decide(base, cand)
    assert d.regressions == ["t"] and not d.promote  # 4/4 to 2/4 is a loss, not two "passed" tasks
    flipped = decide([Score("t", True), Score("t", False), Score("u", False)],
                     [Score("t", False), Score("t", True), Score("u", False)])
    assert flipped.regressions == [] and flipped.fixed == []  # pass-then-fail and fail-then-pass are both 1/2
