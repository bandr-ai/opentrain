"""The ship gate and the graders it trusts: a gain must clear its noise, both sides must answer the same way,
the eval that counts is fixed, and a grader must fail empty and wrong answers. Fake models only."""

from __future__ import annotations

import json
import time

import pytest

from opentrain.data import datasets as dsm
from opentrain.evals import datasets as evals
from opentrain.evals import gate, graders
from opentrain.evals.gate import Score as S
from opentrain.kernel.complete import Completion
from opentrain.kernel.engines.scripted import ScriptedProvider
from opentrain.kernel.home import project_state


def _rows(tmp_path, name, n, system=None):
    ds = dsm.Datasets(tmp_path)
    ds.add(name, [{"prompt": f"say {i}", "completion": "done"} for i in range(n)], heldout=1.0, system=system)
    ds.update_meta(name, grader={"type": "exact"})
    return ds


def _model(monkeypatch, right):
    """A model that answers right on the rows where ``right(n)`` holds."""
    def complete(target, messages, **kw):
        n = int(messages[-1]["content"].split()[-1])
        return Completion("done" if right(n) else "nope", 0.1)

    monkeypatch.setattr(evals, "complete", complete)


# ---------------------------------------------------------------------- the dataset gate


def test_five_rows_and_one_more_right_is_not_a_promotion(tmp_path, monkeypatch):
    """The audit's case: 3/5 against 2/5 shipped on a +0.05 bar with no interval."""
    _rows(tmp_path, "d", 5)
    _model(monkeypatch, lambda n: n < 2)
    evals.run(tmp_path, tmp_path, "d", "base")
    _model(monkeypatch, lambda n: n < 3)
    evals.run(tmp_path, tmp_path, "d", "cand")
    d = evals.decide(tmp_path, "d", "cand", "base")
    assert not d["promote"]
    assert any("only 5 held-out rows" in r and "need 30" in r and "to detect a" in r for r in d["reasons"])
    # enough rows asked for or not, a gain inside its 95% interval is noise
    d = evals.decide(tmp_path, "d", "cand", "base", min_rows=1)
    assert not d["promote"] and d["gain_interval"][0] <= 0
    assert any("interval" in r and "may be noise" in r for r in d["reasons"])


def test_a_clear_paired_gain_on_enough_rows_promotes(tmp_path, monkeypatch):
    _rows(tmp_path, "d", 40)
    _model(monkeypatch, lambda n: n < 10)
    evals.run(tmp_path, tmp_path, "d", "base")
    _model(monkeypatch, lambda n: n < 30)
    evals.run(tmp_path, tmp_path, "d", "cand")
    d = evals.decide(tmp_path, "d", "cand", "base")
    assert d["promote"] and d["rows"] == 40 and d["gain_interval"][0] > 0


def test_the_gate_refuses_evals_made_with_other_inference_settings(tmp_path, monkeypatch):
    """Baseline at 2048 tokens, thinking off; candidate at 9999, thinking on: not a comparison."""
    ds = _rows(tmp_path, "d", 40)
    _model(monkeypatch, lambda n: n < 10)
    evals.run(tmp_path, tmp_path, "d", "base")
    ds.update_meta("d", inference={"max_tokens": 9999, "thinking": True})
    _model(monkeypatch, lambda n: n < 30)
    evals.run(tmp_path, tmp_path, "d", "cand")
    d = evals.decide(tmp_path, "d", "cand", "base", min_rows=1)
    assert not d["promote"]
    assert "max_tokens 2048, thinking off" in d["reasons"][0] and "max_tokens 9999, thinking on" in d["reasons"][0]
    _model(monkeypatch, lambda n: n < 10)
    evals.run(tmp_path, tmp_path, "d", "base")  # both answer the same way now
    assert evals.latest(tmp_path, "d", "base")["inference"]["max_tokens"] == 9999
    assert evals.decide(tmp_path, "d", "cand", "base")["promote"]


def test_a_changed_system_prompt_makes_older_evals_incomparable(tmp_path, monkeypatch):
    ds = _rows(tmp_path, "d", 40)
    _model(monkeypatch, lambda n: n < 10)
    evals.run(tmp_path, tmp_path, "d", "base")
    before = ds.heldout_hash("d")
    ds.update_meta("d", system="Answer with one word.")
    assert ds.heldout_hash("d") != before
    _model(monkeypatch, lambda n: n < 30)
    evals.run(tmp_path, tmp_path, "d", "cand")
    assert evals.latest(tmp_path, "d", "base") is None
    assert not evals.decide(tmp_path, "d", "cand", "base")["promote"]


def test_the_first_full_eval_speaks_for_a_model_not_the_luckiest(tmp_path, monkeypatch):
    _rows(tmp_path, "d", 40)
    _model(monkeypatch, lambda n: n < 10)
    first = evals.run(tmp_path, tmp_path, "d", "cand")
    time.sleep(1.1)  # eval ids carry the second they were made
    _model(monkeypatch, lambda n: n < 35)  # a re-roll that happened to go well
    evals.run(tmp_path, tmp_path, "d", "cand")
    assert evals.latest(tmp_path, "d", "cand")["id"] == first["id"]


def test_a_judge_grader_is_pinned_to_its_model_at_the_first_heldout_eval(tmp_path, monkeypatch):
    ds = _rows(tmp_path, "d", 6)
    ds.update_meta("d", grader={"type": "judge"})
    evals.pin_judge(tmp_path, "d", "scripted/judge-a")
    assert ds.meta("d")["grader"] == {"type": "judge", "model": "scripted/judge-a"}
    evals.pin_judge(tmp_path, "d", "scripted/judge-b")  # another chat's model does not replace it
    assert ds.meta("d")["grader"]["model"] == "scripted/judge-a"


# ---------------------------------------------------------------------- the coding gate


def test_the_coding_gate_wants_the_gain_outside_its_noise():
    cur = [S(f"t{i}", i < 2) for i in range(5)]
    cand = [S(f"t{i}", i < 3) for i in range(5)]  # one more task out of five
    d = gate.decide(cur, cand, "quality")
    assert not d.promote and "may be noise" in d.explain() and "to detect a" in d.explain()
    cur = [S(f"t{i}", i < 10) for i in range(40)]
    cand = [S(f"t{i}", i < 30) for i in range(40)]
    d = gate.decide(cur, cand, "quality")
    assert d.promote and d.summary["gain_interval"][0] > 0


def test_the_coding_gate_needs_thirty_sealed_tasks_by_default(monkeypatch):
    from opentrain.kernel.integrity import min_heldout

    monkeypatch.delenv("OPENTRAIN_MIN_HELDOUT", raising=False)
    assert min_heldout() == 30


# ---------------------------------------------------------------------- graders


def test_a_command_grader_that_prints_no_score_gives_no_verdict(tmp_path):
    with pytest.raises(graders.GraderError, match="not a score"):
        graders.grade({"type": "command", "command": "true"}, "p", "", "ref", directory=tmp_path)
    exit_code = {"type": "command", "command": "true", "exit_code": True}  # declared: exit 0 passes
    assert graders.grade(exit_code, "p", "", "ref", directory=tmp_path).passed
    assert not graders.grade({**exit_code, "command": "false"}, "p", "x", "ref", directory=tmp_path).passed


def test_contains_does_not_pass_an_answer_naming_every_option():
    spec = {"type": "contains"}
    assert not graders.grade(spec, "p", "A B C D", "B").passed
    assert not graders.grade(spec, "p", "B or C", "B").passed
    assert graders.grade(spec, "p", "The answer is B.", "B").passed
    assert graders.grade(spec, "p", "I think it is (B), a guess", "B").passed


def test_a_judge_reply_with_no_score_is_ungraded():
    ScriptedProvider.register("mute-judge", [["I cannot grade this"]])
    with pytest.raises(graders.GraderError, match="no score"):
        graders.grade({"type": "judge", "model": "scripted/mute-judge"}, "p", "a", "b")


def test_controls_catch_a_grader_that_passes_empty_or_wrong_answers(tmp_path):
    cases = [("r1", "q1", "Paris"), ("r2", "q2", "Rome"), ("r3", "q3", "Oslo")]
    always = {"type": "command", "command": "echo 1"}
    problems = graders.controls(always, cases, directory=tmp_path)
    assert any("empty answer" in p for p in problems) and any("another row's reference" in p for p in problems)
    never = {"type": "command", "command": "echo 0"}
    assert any("own reference" in p for p in graders.controls(never, cases, directory=tmp_path))
    assert graders.controls({"type": "exact"}, cases) == []
    assert graders.controls({"type": "judge"}, cases) == []  # every call would be paid: not tried


# ---------------------------------------------------------------------- the agent's tools


def _call(c, tool, **inp):
    r = c.post("/api/outside/call", {"name": tool, "input": inp})
    out = r["output"]
    return r["is_error"], (json.loads(out) if out.lstrip().startswith(("{", "[")) else out)


def _wait(c, out):
    jid = out.split("job ")[1].split(" ")[0]
    job = c.post("/api/outside/call", {"name": "job_wait", "input": {"job_id": jid, "timeout": 120}})
    res = json.loads(job["output"])
    assert res.get("state") == "succeeded", res
    return res["result"]


def _upload(c, name, n=40):
    rows = "".join(json.dumps({"question": f"item {i}", "answer": f"yes-{i}"}) + "\n" for i in range(n))
    c.post(f"/api/dataset/{name}/upload", {"filename": f"{name}.jsonl", "content": rows})


def test_dataset_edit_refuses_a_grader_that_fails_its_controls(live):
    c = live.client(live.proj)
    _upload(c, "g")
    err, out = _call(c, "dataset_edit", name="g", grader={"type": "command", "command": "echo 1"})
    assert err and "fails its controls" in out and "empty answer" in out
    err, out = _call(c, "dataset_edit", name="g", grader={"type": "exact"})
    assert not err, out


def test_heldout_evals_are_capped_and_aggregate_only(live, monkeypatch):
    from opentrain.kernel import complete as complete_mod

    monkeypatch.setattr(complete_mod, "_provider", lambda ref, messages, max_tokens, t0: Completion("no", 0.0))
    monkeypatch.setenv("OPENTRAIN_HELDOUT_EVALS", "2")
    c = live.client(live.proj)
    _upload(c, "h")
    _call(c, "dataset_edit", name="h", grader={"type": "exact"})
    for _ in range(2):
        err, out = _call(c, "dataset_eval", name="h", model="fake/m")
        assert not err, out
        res = _wait(c, out)
        assert "failed_ids" not in res and res["passed"] == 0
    err, out = _call(c, "dataset_eval", name="h", model="fake/m")
    assert err and "already has 2 held-out evals" in out
    err, shown = _call(c, "evals", eval_id=res["eval"])
    assert not err and isinstance(shown["rows"], str) and "sealed" in shown["rows"]
    err, out = _call(c, "dataset_eval", name="h", model="fake/m", split="train", limit=3)  # training rows: not capped
    assert not err and "failed_ids" in _wait(c, out)


def test_heldout_evals_still_running_count_against_the_cap(live, monkeypatch):
    """The review's case: cap 1, four calls before any ends; only one starts. A cancelled one gives its slot back."""
    import threading

    from opentrain.kernel import complete as complete_mod

    go = threading.Event()

    def provider(ref, messages, max_tokens, t0):
        go.wait(30)
        return Completion("no", 0.0)

    monkeypatch.setattr(complete_mod, "_provider", provider)
    monkeypatch.setenv("OPENTRAIN_HELDOUT_EVALS", "1")
    c = live.client(live.proj)
    _upload(c, "q")
    _call(c, "dataset_edit", name="q", grader={"type": "exact"})
    calls = [_call(c, "dataset_eval", name="q", model="fake/m") for _ in range(4)]
    assert [err for err, _ in calls] == [False, True, True, True], calls
    assert all("held-out eval(s) on q running" in out for _, out in calls[1:])
    jid = calls[0][1].split("job ")[1].split(" ")[0]
    _call(c, "job_stop", job_id=jid)
    go.set()
    job = json.loads(c.post("/api/outside/call", {"name": "job_wait", "input": {"job_id": jid, "timeout": 120}})["output"])
    assert job["state"] == "cancelled", job
    err, out = _call(c, "dataset_eval", name="q", model="fake/m")  # the cancelled run showed no score
    assert not err, out
    _wait(c, out)
    err, out = _call(c, "dataset_eval", name="q", model="fake/m")
    assert err and "already has 1 held-out evals" in out


def _delay_dispatch(monkeypatch):
    """Hold every eval job before run() starts, as a busy worker would: returns the event that lets them go."""
    import threading

    go, real = threading.Event(), evals.run

    def held(*a, **kw):
        go.wait(30)
        return real(*a, **kw)

    monkeypatch.setattr(evals, "run", held)
    return go


def _job(c, out):
    jid = out.split("job ")[1].split(" ")[0]
    return json.loads(c.post("/api/outside/call", {"name": "job_wait", "input": {"job_id": jid, "timeout": 120}})["output"])


def test_an_admitted_eval_runs_with_the_settings_it_was_admitted_with(live, monkeypatch):
    """The review's case: A admitted at 1024, inference changed to 2048, B admitted, both dispatched. A answers
    at 1024 and records 1024, so only B counts against the cap at 2048."""
    from opentrain.kernel import complete as complete_mod

    asked: list[int] = []

    def provider(ref, messages, max_tokens, t0):
        asked.append(max_tokens)
        return Completion("no", 0.0)

    monkeypatch.setattr(complete_mod, "_provider", provider)
    monkeypatch.setenv("OPENTRAIN_HELDOUT_EVALS", "1")
    c = live.client(live.proj)
    _upload(c, "q", n=10)
    _call(c, "dataset_edit", name="q", grader={"type": "exact"}, inference={"max_tokens": 1024})
    go = _delay_dispatch(monkeypatch)
    err, a = _call(c, "dataset_eval", name="q", model="fake/m")
    assert not err, a
    _call(c, "dataset_edit", name="q", inference={"max_tokens": 2048})
    err, b = _call(c, "dataset_eval", name="q", model="fake/m")
    assert not err, b
    go.set()
    ra, rb = _job(c, a), _job(c, b)
    assert ra["state"] == rb["state"] == "succeeded", (ra, rb)
    state = project_state(live.proj)
    made = [evals.get(state, r["result"]["eval"])["inference"]["max_tokens"] for r in (ra, rb)]
    assert made == [1024, 2048] and sorted(set(asked)) == [1024, 2048], (made, asked)
    assert len(evals.comparable(state, "q", "fake/m")) == 1


def test_an_admitted_eval_fails_when_its_dataset_changed_before_it_started(live, monkeypatch):
    """A new system prompt between admission and dispatch changes what the held-out rows ask: the eval does
    not run under it, it fails and says to start it again."""
    from opentrain.kernel import complete as complete_mod

    monkeypatch.setattr(complete_mod, "_provider", lambda ref, messages, max_tokens, t0: Completion("no", 0.0))
    c = live.client(live.proj)
    _upload(c, "s", n=10)
    _call(c, "dataset_edit", name="s", grader={"type": "exact"})
    go = _delay_dispatch(monkeypatch)
    err, a = _call(c, "dataset_eval", name="s", model="fake/m")
    assert not err, a
    _call(c, "dataset_edit", name="s", system="Answer in French.")
    go.set()
    job = _job(c, a)
    assert job["state"] == "failed" and "changed after this eval was admitted" in json.dumps(job), job
    assert not evals.list_evals(project_state(live.proj), "s")


def test_a_named_baseline_weaker_than_the_live_version_does_not_let_a_version_past_it(live, monkeypatch):
    from opentrain.evals.registry import Registry
    from opentrain.kernel import complete as complete_mod
    from opentrain.kernel.state import state_dir

    def provider(ref, messages, max_tokens, t0):  # weak answers right on 10 rows, live on 30, cand on 31
        n = int(messages[-1]["content"].split()[-1])
        system = "".join(m["content"] for m in messages if m["role"] == "system")
        right = {"weak": n < 10, "live": n < 30, "cand": n < 31}.get(system, False)
        return Completion(f"yes-{n}" if right else "no", 0.0)

    monkeypatch.setattr(complete_mod, "_provider", provider)
    c = live.client(live.proj)
    _upload(c, "p", 80)
    _call(c, "dataset_edit", name="p", grader={"type": "exact"})
    state = state_dir(live.proj)
    reg = Registry(state)
    vs = {}
    for who in ("weak", "live", "cand"):
        vs[who] = reg.add_prompt("fake/m", who, base_model="b", dataset="p", how="hand").version
        _wait(c, _call(c, "dataset_eval", name="p", model=vs[who])[1])
    reg.promote(vs["live"], "test")
    err, d = _call(c, "dataset_promote", version=vs["cand"], baseline=vs["weak"])
    assert not err and not d["promote"] and d["live"]["version"] == vs["live"] and not d["live"]["beaten"]
    assert any(f"does not beat the live {vs['live']}" in r for r in d["reasons"])
    assert isinstance(d["fixed"], int) and isinstance(d["regressed"], int)  # counted, never named


# ---------------------------------------------------------------------- the doctor


def test_the_doctor_reads_dataset_evals(tmp_path, monkeypatch):
    from opentrain.recipes import doctor

    _rows(tmp_path, "d", 10)
    _model(monkeypatch, lambda n: n < 4)
    evals.run(tmp_path, tmp_path, "d", "base")
    _model(monkeypatch, lambda n: n < 5)
    evals.run(tmp_path, tmp_path, "d", "cand")

    class Store:
        def find(self, kind, session_id=None):
            return [{"id": "j1", "kind": "eval", "title": "eval cand on d", "dataset": "d", "target": "cand",
                     "split": "heldout", "state": "succeeded", "result": {"mean_score": 0.5},
                     "time": {"created": 1}}]

    class Project:
        state, store = tmp_path, Store()

    monkeypatch.setattr("opentrain.kernel.plan.root_session", lambda project, sid: sid)
    s, seen = doctor.gather(Project(), "s1")
    assert s.version == "cand" and seen["baseline"] == "base" and seen["sealed_tasks_compared"] == 10
    assert all(k.startswith("row") for k in s.scores)  # held-out ids stay sealed
    assert any(f.rule == "within_noise" for f in doctor.diagnose(s))
