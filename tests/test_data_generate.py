"""Synthetic data for any task: OpenTrain runs whatever method the agent writes as instructions, with any teacher,
in parallel, and keeps what it made. Nothing here knows what kind of task it is."""

from __future__ import annotations

import json
import threading
import time
from types import SimpleNamespace

import pytest

from opentrain.data import generate as G
from opentrain.kernel import plan
from opentrain.kernel.tool import ToolError


def test_the_rows_a_teacher_returns_are_read_in_any_common_shape():
    lines = '{"prompt": "a", "answer": "b"}\n{"question": "c", "response": "d", "topic": "x"}\nnot json\n'
    assert G.parse_rows(lines) == [{"prompt": "a", "completion": "b"},
                                   {"prompt": "c", "completion": "d", "meta": {"topic": "x"}}]
    fenced = 'Here you go:\n```json\n[{"input": "e"}, {"messages": [{"role": "user", "content": "f"}]}]\n```'
    rows = G.parse_rows(fenced)
    assert rows[0] == {"prompt": "e"} and rows[1]["messages"][0]["content"] == "f"
    assert G.parse_rows("no rows at all") == [] and G.parse_rows('{"answer": "no prompt"}') == []


def test_templates_fill_named_fields_and_leave_other_braces():
    assert G.fill("as {persona}: {n} rows {{\"prompt\": ...}} {unknown}", {"persona": "a nurse", "n": 3}) == \
        'as a nurse: 3 rows {"prompt": ...} {unknown}'


def test_each_call_gets_its_seed_and_a_different_few_examples():
    examples = [{"id": str(i), "messages": [{"role": "user", "content": f"q{i}"},
                                            {"role": "assistant", "content": f"a{i}"}]} for i in range(10)]
    reqs = G.row_requests(instruction="Write support tickets.", template=None,
                          seeds=[{"persona": "angry customer"}, "billing"], calls=4, per_call=2,
                          examples=examples, shots=2)
    assert len(reqs) == 4 and all(r[0] == {"role": "system", "content": "Write support tickets."} for r in reqs)
    assert '"persona": "angry customer"' in reqs[0][1]["content"] and "billing" in reqs[1][1]["content"]
    assert '"persona": "angry customer"' in reqs[2][1]["content"]  # seeds cycle
    assert len({r[1]["content"] for r in reqs}) == 4 and "Example 2" in reqs[0][1]["content"]
    own = G.row_requests(instruction="x", template="Persona {persona}, {n} rows", seeds=[{"persona": "p"}],
                         calls=1, per_call=7)
    assert own[0][1]["content"] == "Persona p, 7 rows"


def test_answers_are_written_for_the_system_prompt_the_student_runs_with():
    rows = [{"id": "1", "messages": [{"role": "user", "content": "help"}, {"role": "assistant", "content": "old"}]}]
    (req,) = G.answer_requests(rows, instruction="Reply in under 80 words.", system="You are the helpdesk.")
    assert req[0]["role"] == "system" and "under 80 words" in req[0]["content"] and "the helpdesk" in req[0]["content"]
    assert req[1:] == [{"role": "user", "content": "help"}]  # the old answer is not shown


def test_calls_run_in_parallel_and_a_stop_keeps_what_finished():
    live, peak, got = [0], [0], []
    lock = threading.Lock()

    def call(x):
        with lock:
            live[0] += 1
            peak[0] = max(peak[0], live[0])
        time.sleep(0.05)
        with lock:
            live[0] -= 1
        if x == 3:
            raise RuntimeError("teacher said no")
        return x * 10

    errors = []
    G.run_parallel(list(range(8)), call, parallel=4, on_result=lambda i, r: got.append(r),
                   on_error=lambda i, e: errors.append(i))
    assert peak[0] > 1 and sorted(got) == [0, 10, 20, 40, 50, 60, 70] and errors == [3]

    done = []
    calls = [0]

    def stop():
        calls[0] += 1
        if done:
            raise RuntimeError("cancelled")

    with pytest.raises(RuntimeError, match="cancelled"):
        G.run_parallel(list(range(50)), lambda x: (time.sleep(0.02), x)[1], parallel=2,
                       on_result=lambda i, r: done.append(r), on_error=lambda i, e: None, check=stop)
    assert 0 < len(done) < 50


def _project(tmp_path):
    from opentrain.kernel.jobs import Jobs
    from opentrain.kernel.project import Project

    project = Project(tmp_path, state=tmp_path / "state")
    project.services["jobs"] = Jobs(project, loop=None)
    return project, project.create_session()["id"]


def _wait(project, job_id):
    for _ in range(200):
        job = project.services["jobs"].get(job_id)
        if job["state"] != "running":
            return job
        time.sleep(0.05)
    return job


def test_a_teacher_writes_new_rows_for_any_task_into_training(tmp_path, monkeypatch):
    from opentrain.data.datasets import Datasets
    from opentrain.kernel.complete import Completion
    from opentrain.kernel.tools import data

    project, sid = _project(tmp_path)
    ds = Datasets(project.state)
    ds.add("tickets", [{"prompt": f"ticket {i}", "completion": f"reply {i}"} for i in range(6)], heldout=0.0,
           system="You are the helpdesk.")
    ds.add("tickets", [{"prompt": "sealed ticket", "completion": "sealed reply"}], heldout=1.0)
    ds.update_meta("tickets", grader={"type": "judge", "rubric": "short and right"})
    seen = []

    def teacher(model, messages, **kw):
        seen.append(messages)
        n = len(seen)
        return Completion(text="\n".join(json.dumps({"prompt": f"new {n}-{j}", "answer": f"ans {n}-{j}"})
                                         for j in range(2)), seconds=0.1, cost=0.1)

    monkeypatch.setattr("opentrain.kernel.complete.complete", teacher)
    ctx = SimpleNamespace(project=project, session_id=sid)
    with pytest.raises(ToolError, match="instruction"):
        data.dataset_generate(ctx, "more", "  ", source="tickets")
    with pytest.raises(ToolError, match="plan gate"):  # a paid teacher is a plan step, like labelling
        data.dataset_generate(ctx, "more", "Write new tickets.", teacher="some/teacher", source="tickets")
    plan.set_plan(project, sid, "own-model", [{"kind": "teach", "label": "Teacher writes rows", "estimate_usd": 1.0}])
    plan.approve(project, sid)
    out = data.dataset_generate(ctx, "more", "Write new tickets.", teacher="some/teacher", source="tickets",
                                seeds=["printers", "vpn", "email"], per_call=2)
    job = _wait(project, out.metadata["job_id"])
    assert job["state"] == "succeeded", job
    assert len(seen) == 3 and not any("sealed" in m["content"] for req in seen for m in req)
    rows = ds.rows("more")
    assert len(rows) == 6 and ds.heldout_ids("more") == []  # generated rows train; they never measure
    meta = ds.meta("more")
    assert meta["system"] == "You are the helpdesk." and meta["grader"]["type"] == "judge"


def test_a_teacher_answers_the_same_prompts_in_a_style_into_a_new_dataset(tmp_path, monkeypatch):
    from opentrain.data.datasets import Datasets, reference_of
    from opentrain.kernel.complete import Completion
    from opentrain.kernel.tools import data

    project, sid = _project(tmp_path)
    ds = Datasets(project.state)
    ds.add("tickets", [{"prompt": f"ticket {i}", "completion": f"long reply {i}"} for i in range(4)], heldout=0.0)
    monkeypatch.setattr("opentrain.kernel.complete.complete",
                        lambda model, messages, **kw: Completion(text=f"short: {messages[-1]['content']}",
                                                                 seconds=0.1, cost=0.0, billing="plan"))
    ctx = SimpleNamespace(project=project, session_id=sid)
    with pytest.raises(ToolError, match="new dataset"):
        data.dataset_generate(ctx, "tickets", "Be brief.", mode="answers", source="tickets",
                              teacher="claude-code/sonnet")
    out = data.dataset_generate(ctx, "tickets-short", "Be brief.", mode="answers", source="tickets",
                                teacher="claude-code/sonnet")  # free on the person's login: no plan step
    assert _wait(project, out.metadata["job_id"])["state"] == "succeeded"
    refs = sorted(reference_of(r) for r in ds.rows("tickets-short"))
    assert refs == [f"short: ticket {i}" for i in range(4)]
    assert sorted(reference_of(r) for r in ds.rows("tickets")) == [f"long reply {i}" for i in range(4)]
