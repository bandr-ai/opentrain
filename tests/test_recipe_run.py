"""`run recipe`: once a recipe is chosen, one approval runs it to the comparison page with nobody chatting each step
through. The fake trainer and scripted models only: the base answers wrong, a trained version answers right."""

from __future__ import annotations

import json
import re
from types import SimpleNamespace

import pytest

from opentrain.kernel import complete as complete_mod
from opentrain.kernel.complete import Completion


def _base(ref, messages, max_tokens, t0):
    return Completion(text="no", seconds=0.0, cost=0.0001)


def _trained(state, version, messages, max_tokens, timeout, t0, thinking, probe=True, sampling=None):
    n = re.search(r"\d+", messages[-1]["content"])
    return Completion(text=f"yes-{n.group(0)}", seconds=0.0, cost=0.0)


@pytest.fixture
def run(live, monkeypatch):
    from opentrain.kernel.tools import ladder as ladder_tool

    monkeypatch.setenv("OPENTRAIN_FAKE_BACKEND", "1")
    monkeypatch.setenv("OPENTRAIN_MIN_HELDOUT", "5")
    monkeypatch.setattr(ladder_tool, "POLL", 0.05)
    monkeypatch.setattr(complete_mod, "_version", _trained)
    monkeypatch.setattr(complete_mod, "_provider", _base)
    monkeypatch.setattr("opentrain.kernel.review.minutes", lambda project: 0.0)
    (live.proj / "Trainfile").write_text("trainer      fake\nbase model   Qwen/Qwen2.5-0.5B-Instruct\n")
    c = live.client(live.proj)
    rows = "".join(json.dumps({"question": f"item {i}", "answer": f"yes-{i}"}) + "\n" for i in range(60))
    c.post("/api/dataset/yn/upload", {"filename": "yn.jsonl", "content": rows})
    c.patch("/api/dataset/yn", {"grader": {"type": "exact"}})
    c.post("/api/outside/call", {"name": "trainer_set", "input": {"base_model": "Qwen/Qwen2.5-0.5B-Instruct"}})
    project = live.hub.project(live.proj)
    sid = project.services["runner"].outside_session()

    def plan(*kinds: str) -> None:
        _call(c, "plan_set", recipe="sft on yn", steps=[{"kind": k, "label": f"{k} on yn", "estimate_usd": 1.0}
                                                         for k in kinds])
        c.post(f"/api/session/{sid}/plan/approve", {})

    return SimpleNamespace(c=c, project=project, sid=sid, plan=plan)


def _call(c, tool, **inp):
    r = c.post("/api/outside/call", {"name": tool, "input": inp})
    assert not r["is_error"], r["output"]
    out = r["output"]
    return json.loads(out) if out.lstrip().startswith(("{", "[")) else out


def _err(c, tool, **inp) -> str:
    r = c.post("/api/outside/call", {"name": tool, "input": inp})
    assert r["is_error"], r["output"]
    return r["output"]


def _go(t, **inp):
    out = _call(t.c, "run", action="recipe", **{"name": "yn", "model": "fake/task", **inp})
    jid = out.split("job ")[1].split(":")[0]
    job = json.loads(t.c.post("/api/outside/call", {"name": "job_wait", "input": {"job_id": jid,
                                                                                    "timeout": 120}})["output"])
    return out, jid, job


def _said(t) -> list[str]:
    return [p.get("text") or "" for p in t.project.store.find("part", session_id=t.sid) if p.get("type") == "text"]


def test_one_approval_runs_the_recipe_to_the_comparison_page_and_wakes_the_chat_once(run):
    run.plan("eval", "train", "eval")
    out, jid, job = _go(run)
    assert "start none of its steps yourself" in out and "end your turn" in out
    assert job["state"] == "succeeded", job.get("error")
    r = job["result"]
    assert r["baseline_score"] == 0.0 and r["score"] == 1.0 and r["verdict"]["gate_would_pass"]
    assert r["page"] and r["run_file"] == f"recipe_runs/{jid}.json"
    steps = {s["id"]: s for s in run.project.store.get("job", jid)["run"]["steps"]}
    assert [s["state"] for s in steps.values()] == ["done", "done", "done", "done"]
    assert steps["train"]["version"] == r["version"] and steps["eval"]["score"] == 1.0
    # every step was an ordinary job filed under the run, and nothing was promoted: Ship it? is the person's
    under = [j for j in run.project.store.find("job") if j.get("under") == jid]
    assert {j["kind"] for j in under} >= {"eval", "train"}
    from opentrain.evals.registry import Registry

    assert Registry(run.project.state).get(r["version"]).decision == "proposed"
    # the plan's own steps show what the run did: train on the run, each eval on its eval
    plan = {s["id"]: s for s in _call(run.c, "plan_show")["steps"]}
    assert plan["s1"].get("job_id") == steps["baseline"]["job"] and plan["s2"].get("job_id") == jid
    assert plan["s3"].get("job_id") == steps["eval"]["job"]
    assert not [s for s in plan.values() if s.get("added")], plan  # no stray "run again" rows
    assert not list((run.project.state / "recipe_runs").glob(".json"))
    # the steps' own jobs did not each wake the chat: the run spoke for them, once
    said = _said(run)
    assert not [s for s in said if re.match(r"Job \S+ \((eval|train)", s)]
    woke = [s for s in said if s.startswith(f"Job {jid}")]
    assert len(woke) == 1 and "Recipe run on yn" in woke[0] and "fake/task 0.000 -> " in woke[0]


def test_the_run_file_records_what_training_used_and_again_reuses_finished_steps(run):
    run.plan("train", "train")
    _, first, job = _go(run)
    assert job["state"] == "succeeded", job.get("error")
    lock = json.loads((run.project.state / "recipe_runs" / f"{first}.json").read_text())
    assert lock["method"] == "sft" and lock["base_model"] == "Qwen/Qwen2.5-0.5B-Instruct" and lock["trainer"] == "fake"
    assert lock["training"]["epochs"] and lock["training"]["learning_rate"] and lock["data_recipe_hash"]
    out, again, job = _go(run, again=first, name=None)
    assert "the settings of run" in out and "reused: the base's score, version" in out
    assert job["state"] == "succeeded", job.get("error")
    steps = {s["id"]: s for s in run.project.store.get("job", again)["run"]["steps"]}
    assert [steps[k]["state"] for k in ("baseline", "train", "eval")] == ["reused"] * 3  # no held-out slot spent
    assert steps["train"]["version"] == job["result"]["version"] == lock["steps"][1]["version"]
    assert not [j for j in run.project.store.find("job") if j.get("under") == again and j["kind"] == "train"]


def test_a_failed_step_says_what_finished_and_how_to_go_on(run, monkeypatch):
    from opentrain.kernel.tools import data as D

    async def broken(*a, **k):
        raise RuntimeError("the trainer is out of memory")

    run.plan("train")
    monkeypatch.setattr(D, "dataset_train", broken)
    _, jid, job = _go(run)
    assert job["state"] == "failed"
    assert "Train failed: the trainer is out of memory" in job["error"]
    assert "Done before it: score the base" in job["error"] and f"run recipe again={jid}" in job["error"]
    steps = {s["id"]: s["state"] for s in run.project.store.get("job", jid)["run"]["steps"]}
    assert steps == {"baseline": "done", "train": "failed", "eval": "waiting", "compare": "waiting"}


def test_it_needs_an_approved_training_step_and_runs_one_at_a_time(run):
    assert "plan" in _err(run.c, "run", action="recipe", name="yn", model="fake/task").lower()
    run.plan("train", "train")
    from opentrain.kernel.tools import recipe_run as RR

    run.project.store.create("job", {"session_id": run.sid, "kind": RR.KIND, "state": "running", "title": "x"})
    assert "is still going for this chat" in _err(run.c, "run", action="recipe", name="yn", model="fake/task")


def test_again_refuses_a_model_or_trainer_the_chat_no_longer_trains(run):
    run.plan("train")
    (run.project.state / "recipe_runs").mkdir(parents=True, exist_ok=True)
    (run.project.state / "recipe_runs" / "job_old.json").write_text(json.dumps({
        "dataset": "yn", "method": "sft", "base_model": "Qwen/Qwen3-8B", "trainer": "modal", "steps": []}))
    said = _err(run.c, "run", action="recipe", again="job_old")
    assert "trained Qwen/Qwen3-8B on modal" in said and "`recipe trainer` switches back" in said


def test_again_retrains_with_the_settings_the_first_run_used(run):
    run.plan("train", "train")
    _, first, job = _go(run)
    assert job["state"] == "succeeded", job.get("error")
    p = run.project.state / "recipe_runs" / f"{first}.json"
    lock = json.loads(p.read_text())
    lock["steps"] = [{**st, "version": None, "state": "failed"} if st["id"] == "train" else st for st in lock["steps"]]
    lock["steps"][1].pop("job", None)
    lock["training"]["epochs"] = 2
    p.write_text(json.dumps(lock))
    _, again, job = _go(run, again=first, name=None)
    assert job["state"] == "succeeded", job.get("error")
    trains = [j for j in run.project.store.find("job") if j.get("under") == again and j["kind"] == "train"]
    assert len(trains) == 1 and trains[0]["recipe"]["epochs"] == 2
    assert job["result"]["version"] != lock["steps"][1].get("version")
