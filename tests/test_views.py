"""A chat's Data, Metrics and Runs tabs: what they show, and that sealed tasks stay sealed in them."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from opentrain.app import views
from opentrain.data.tasks import Controls, HeldoutStore, Store, Task, task_toml
from opentrain.evals.sample import save_attempt
from opentrain.kernel.plugs import Attempt
from opentrain.kernel.project import Project
from opentrain.kernel.state import write_json

SECRET = "SENTINEL-sealed-instruction-41c2"
PATCH = "diff --git a/f.py b/f.py\n--- a/f.py\n+++ b/f.py\n@@ -1 +1,2 @@\n-x = 1\n+x = 2\n+y = 3\n"


def _task(tmp: Path, tid: str, instruction: str) -> Path:
    t = Task(task_id=tid, instruction=instruction, repo="/src/widget", base_commit="a" * 40, reference_commit="b" * 40,
             test_command="pytest -q", test_files=("tests/test_f.py",), created_at="2026-11-01T10:00:00+00:00")
    f = tmp / "build" / tid
    (f / "solution").mkdir(parents=True)
    (f / "task.toml").write_text(task_toml(t))
    (f / "instruction.md").write_text(instruction)
    (f / "solution" / "solution.patch").write_text(PATCH)
    return f


@pytest.fixture
def chat(tmp_path: Path):
    project = Project(tmp_path)
    ok = Controls(reference=True, noop=False, wrong=False, seconds=2.0)
    Store(project.state).add(_task(tmp_path, "t1", "Make x two."), ok)
    Store(project.state).add(_task(tmp_path, "t2", "Add y."), ok)
    HeldoutStore(project.state).add(_task(tmp_path, "h1", f"{SECRET} fix the parser"), ok)
    s = project.store.create("session", {"title": "train", "metadata": {"run_id": "r1"}})
    save_attempt(project.state, Attempt(task_id="t1", model="teacher:claude", passed=True, seconds=10, tokens_out=500,
                                        patch=PATCH, session_id=s["id"]), 0)
    save_attempt(project.state, Attempt(task_id="t1", model="base:Qwen/Q", passed=False, seconds=20, tokens_out=900,
                                        session_id=s["id"]), 1)
    drafts = project.state / "data" / "drafts" / "r1"
    drafts.mkdir(parents=True)
    rows = [{"messages": [{"role": "system", "content": "sys"}, {"role": "user", "content": "Fix the bug"},
                          {"role": "assistant", "content": "", "tool_calls": [{"function": {"name": "bash", "arguments": "{}"}}]},
                          {"role": "tool", "content": "ok"}, {"role": "assistant", "content": "done"}]}]
    (drafts / "train.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    write_json(drafts / "manifest.json", {"examples": 1, "from_traces": 1, "tasks": []})
    return project, s["id"]


def test_data_shows_tasks_with_how_models_did_and_the_chats_training_set(chat):
    project, sid = chat
    d = views.data(project, sid)
    assert d["tasks"]["training"] == 2 and d["tasks"]["sealed"] == 1
    t1 = next(t for t in d["tasks"]["items"] if t["id"] == "t1")
    assert t1["models"] == {"teacher:claude": {"passed": 1, "tries": 1, "graded": 1, "ungraded": 0},
                            "base:Qwen/Q": {"passed": 0, "tries": 1, "graded": 1, "ungraded": 0}}
    assert (t1["files"], t1["lines"]) == (1, 3)
    assert d["training_set"]["examples"] == 1 and len(d["training_set"]["sizes"]) == 1
    rows = views.training_rows(project, sid)
    assert rows["total"] == 1 and rows["rows"][0]["ask"] == "Fix the bug"
    assert rows["rows"][0]["turns"] == 2 and rows["rows"][0]["tool_calls"] == 1
    assert views.training_row(project, sid, 0)["messages"][-1]["content"] == "done"


def test_sealed_tasks_show_as_counts_only(chat):
    project, sid = chat
    assert SECRET not in json.dumps(views.data(project, sid))
    with pytest.raises(PermissionError):
        views.task(project.state, "h1")


def test_a_task_in_full_with_its_attempts(chat):
    project, _ = chat
    t = views.task(project.state, "t1")
    assert t["instruction"] == "Make x two." and t["controls"]["valid"] and "+x = 2" in t["patch"]
    assert {a["model"]: a["passed"] for a in t["attempts"]} == {"base:Qwen/Q": False, "teacher:claude": True}


def test_metrics_per_model_and_sealed_scores(chat):
    project, _ = chat
    write_json(project.state / "heldout" / "scores" / "base_Qwen_Q.json",
               {"name": "base:Qwen/Q", "tasks": 1, "passed": 0, "pass_rate": 0.0, "scores": [{"task_id": "h1", "passed": False}]})
    m = views.metrics(project)
    assert [s["name"] for s in m["scores"]] == ["base:Qwen/Q"]
    by = {a["model"]: a for a in m["attempts"]}
    assert by["teacher:claude"]["pass_rate"] == 1.0 and by["base:Qwen/Q"]["mean_tokens_out"] == 900


def test_runs_show_what_each_job_ran_on(chat):
    project, sid = chat
    project.store.create("job", {"session_id": sid, "kind": "eval", "title": "Score the base", "state": "running",
                                 "billing": "modal", "gpu": ["H200", "H100"], "model": "Qwen/Q", "cost_usd": 0.4,
                                 "cost_source": "estimate", "time": {"created": 1.0, "started": 1.0}})
    [r] = views.runs(project, sid)
    assert r["provider"] == "modal" and r["gpu"] == ["H200", "H100"] and r["usd_per_hour"] > 0
    assert r["cost_source"] == "estimate"


def test_a_new_chat_shows_nothing_of_other_chats(chat):
    """A chat's Data and Metrics tabs start empty: another chat's attempts, scores and data stay out."""
    from opentrain.kernel.progress import working_for

    project, sid = chat
    fresh = project.store.create("session", {"title": "new chat"})["id"]
    d = views.data(project, fresh)
    assert d["chat"] == {"started": False}
    assert all(t["models"] == {} for t in d["tasks"]["items"])
    m = views.metrics(project, fresh)
    assert m == {"scores": [], "attempts": []}
    # the chat that made the attempts sees them, and has started on data (it has a training set)
    assert views.data(project, sid)["chat"]["started"]
    assert {a["model"] for a in views.metrics(project, sid)["attempts"]} == {"teacher:claude", "base:Qwen/Q"}
    # an attempt saved inside a job carries that job's chat
    with working_for(fresh):
        save_attempt(project.state, Attempt(task_id="t2", model="base:Qwen/Q", passed=True, seconds=5), 0)
    assert [a["model"] for a in views.metrics(project, fresh)["attempts"]] == ["base:Qwen/Q"]
    assert views.metrics(project, sid)["attempts"][0]["tasks"] == 1  # still only its own


def test_a_chat_starts_on_data_with_its_first_data_job(chat):
    project, _ = chat
    fresh = project.store.create("session", {"title": "new chat"})["id"]
    project.store.create("job", {"session_id": fresh, "kind": "import", "title": "import traces", "state": "succeeded"})
    assert views.data(project, fresh)["chat"]["started"]


def test_experiment_history_keeps_training_identity_and_seals_answers(chat, tmp_path):
    import hashlib

    from opentrain.kernel.plugs import TrainSpec
    from opentrain.recipes.backends import JobStore

    project, sid = chat
    data = tmp_path / "training.jsonl"
    data.write_bytes(b"{}\n")
    spec = TrainSpec(base_model="test/model", data=data, epochs=4, extra={"token": SECRET})
    job = JobStore(project.state).new("fake", spec)
    data.write_bytes(b"changed")
    project.store.create("job", {"session_id": sid, "kind": "train", "backend_job": job["job_id"],
                                 "state": "succeeded", "cost_usd": 0.25})
    project.store.create("job", {"session_id": sid, "kind": "eval", "dataset": "sample", "target": "v2",
                                 "settings": {"temperature": 0, "secret": SECRET}, "split": "heldout",
                                 "result": {"rows": 8, "passed": 6, "answers": [SECRET]}})
    history = views.experiments(project)
    assert SECRET not in json.dumps(history)
    train = next(r for r in history if r["kind"] == "train")
    assert train["data_hash"] == hashlib.sha256(b"{}\n").hexdigest()
    assert train["settings"]["epochs"] == 4 and train["model"] == "test/model"
    evaluation = next(r for r in history if r["kind"] == "eval")
    assert evaluation["metrics"] == {"rows": 8, "passed": 6}
    assert evaluation["settings"] == {"temperature": 0}
    assert evaluation["model"] == "v2"


def test_explorer_duplicates_use_full_messages_and_skip_sealed_rows(chat, monkeypatch):
    from opentrain.kernel.tools import coding

    def examples(state, min_score, review):
        for i, answer in enumerate(["a", "a", "b", "a"]):
            messages = [{"role": "user", "content": "same"}, {"role": "assistant", "content": answer}]
            review.append({"key": str(i), "sealed": i == 3, "ex": {"messages": messages},
                           "quality": {}, "out": None, "choice": None})
        return [], {}

    monkeypatch.setattr(coding, "trace_examples", examples)
    rows = views.trace_review(chat[0])["rows"]
    assert [r["copies"] for r in rows] == [2, 2, 1, 0]
    assert not rows[-1]["ask"]
    assert all("_fingerprint" not in r for r in rows)
