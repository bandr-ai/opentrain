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
    """Baseline at 2048 tokens, thinking off; candidate at 9999, thinking on: not a comparison. (A seal made
    before the settings were recorded with it: a new seal refuses the second setting outright, below.)"""
    ds = _rows(tmp_path, "d", 40)
    _model(monkeypatch, lambda n: n < 10)
    evals.run(tmp_path, tmp_path, "d", "base")
    seal = evals._seal_file(tmp_path, "d")
    seal.write_text(json.dumps({k: v for k, v in json.loads(seal.read_text()).items() if k != "scoring"}))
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


def test_inference_settings_are_fixed_at_the_seal(tmp_path, monkeypatch):
    """Each new setting used to buy every model fresh held-out evals: now the first held-out eval fixes them."""
    ds = _rows(tmp_path, "d", 10)
    _model(monkeypatch, lambda n: n < 5)
    evals.run(tmp_path, tmp_path, "d", "base")
    assert evals.sealed_scoring(tmp_path, "d") == {"inference": {"max_tokens": 2048, "thinking": False}}
    ds.update_meta("d", inference={"max_tokens": 4096})  # by hand: the eval still refuses
    with pytest.raises(evals.DatasetError, match="cannot change.*new dataset.*max_tokens 4096"):
        evals.run(tmp_path, tmp_path, "d", "base")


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


def test_the_coding_gate_splits_its_bar_over_the_versions_tried_and_wants_enough_shared_tasks():
    """5 more of 40 sealed tasks clears 1 in 20 once (p 0.03), not after four versions were tried on them; and a
    comparison on fewer shared graded tasks than the floor is refused, as the dataset gate refuses one."""
    cur = [S(f"t{i}", i < 10) for i in range(40)]
    cand = [S(f"t{i}", i < 15) for i in range(40)]
    assert gate.decide(cur, cand, "quality", min_shared=30).promote
    d = gate.decide(cur, cand, "quality", tries=4, min_shared=30)
    assert not d.promote and d.summary["tries"] == 4 and "4 versions tried" in d.explain()
    ungraded = [S(s.task_id, s.passed, graded=i >= 15) for i, s in enumerate(cur)]  # 15 the baseline could not run
    d = gate.decide(ungraded, cand, "quality", min_shared=30)
    assert not d.promote and "only 25 sealed tasks graded for both (need 30)" in d.explain()


def test_the_versions_a_chat_scored_on_the_same_sealed_tasks_are_counted(tmp_path):
    from opentrain.evals.evaluator import Evaluator
    from opentrain.kernel.progress import working_for

    ev = Evaluator(tmp_path, 4)
    same = [S(f"t{i}", True, task_digest=f"d{i}") for i in range(3)]
    other = [S(f"t{i}", True, task_digest=f"x{i}") for i in range(3)]  # the tasks changed since
    with working_for("chat-1"):
        for name, scores in (("v1", same), ("v2", same), ("v3", other), ("base:q", same)):
            ev.save_scores(name, scores)
        assert ev.tries(same, "v1") == 1  # v2; the baseline, the base and v3 (other tasks) aside
        assert ev.tries(same, "base:q") == 2
    with working_for("chat-2"):
        assert ev.tries(same, "base:q") == 1  # another chat is another climb


def test_the_time_each_container_attempt_gets_is_part_of_the_protocol(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from opentrain.evals.evaluator import Evaluator

    tasks = [SimpleNamespace(task_id="t1", digest=lambda: "d1")]
    ev = Evaluator(tmp_path, 4, where="docker")

    def digest():
        return ev._fingerprint(tasks, [S("t1", True)])[0].protocol_digest

    monkeypatch.delenv("OPENTRAIN_EVAL_AGENT_SECONDS", raising=False)
    unset = digest()
    monkeypatch.setenv("OPENTRAIN_EVAL_AGENT_SECONDS", "900")
    short = digest()
    monkeypatch.setenv("OPENTRAIN_EVAL_AGENT_SECONDS", "3600")
    assert len({unset, short, digest()}) == 3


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


def test_contains_fails_an_answer_that_also_names_a_wrong_capital_option():
    """"A" and "I" were left out as English words, so "The answer is A, but B" passed for B. A capital letter
    counts unless a lowercase word follows it; options the prompt lists narrow what counts."""
    spec = {"type": "contains"}
    assert not graders.grade(spec, "p", "The answer is A, but on reflection B", "B").passed
    assert not graders.grade(spec, "p", "I pick B, not I", "B").passed
    assert graders.grade(spec, "p", "A good answer is B", "B").passed
    options = "Which?\nA. one\nB. two\nC. three"
    assert graders.grade(spec, options, "B, since x > y", "B").passed  # x and y are not options here
    assert not graders.grade(spec, options, "B, or maybe C", "B").passed


def test_regex_with_no_pattern_wants_the_reference_on_its_own():
    spec = {"type": "regex"}
    assert not graders.grade(spec, "p", "The answer is 14", "4").passed
    assert not graders.grade(spec, "p", "about 4.5", "4").passed
    assert graders.grade(spec, "p", "The answer is 4.", "4").passed
    assert graders.grade(spec, "p", "costs $4", "$4").passed


def test_number_reads_the_marked_answer_before_the_last_number():
    spec = {"type": "number"}
    assert graders.grade(spec, "p", "The answer is 42 (from 3 steps)", "42").passed
    assert graders.grade(spec, "p", "so 3 + 4 = 7\n#### 7\nchecked in 2 ways", "#### 7").passed
    assert graders.grade(spec, "p", "\\boxed{1,250} after 3 tries", "1250").passed
    assert graders.grade(spec, "p", "3 apples and 5 pears: 8", "8").passed  # nothing marked: the last number


def test_the_judge_sees_the_end_of_a_long_answer(monkeypatch):
    from opentrain.kernel import complete as complete_mod

    seen = {}

    def judge(model, messages, **kw):
        seen["text"] = messages[-1]["content"]
        return Completion("SCORE: 9 | fine", 0.0)

    monkeypatch.setattr(complete_mod, "complete", judge)
    graders.grade({"type": "judge", "model": "m"}, "p", "START " + "x" * 50000 + " FINAL ANSWER 17", "17")
    assert "START" in seen["text"] and "FINAL ANSWER 17" in seen["text"] and "characters cut" in seen["text"]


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
    """The review's case: A admitted at 1024, inference changed to 2048 (nothing sealed yet), B admitted, both
    dispatched. The first to run answers at the setting it was admitted with and seals the dataset there; the
    other refuses (settings are fixed at the seal) instead of opening a second eval set on the same sealed rows."""
    from opentrain.kernel import complete as complete_mod

    asked: list[int] = []

    def provider(ref, messages, max_tokens, t0):
        asked.append(max_tokens)
        return Completion("no", 0.0)

    monkeypatch.setattr(complete_mod, "_provider", provider)
    monkeypatch.setenv("OPENTRAIN_HELDOUT_EVALS", "2")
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
    ra, rb = _job(c, a), _job(c, b)  # whichever runs first seals: the other refuses, at the setting it was admitted
    done = [r for r in (ra, rb) if r["state"] == "succeeded"]
    failed = [r for r in (ra, rb) if r["state"] == "failed"]
    assert len(done) == len(failed) == 1 and "cannot change" in failed[0]["error"], (ra, rb)
    state = project_state(live.proj)
    made = evals.get(state, done[0]["result"]["eval"])["inference"]["max_tokens"]
    assert made == (1024 if done[0] is ra else 2048) and set(asked) == {made}
    # and the agent cannot change them now: it is told to make a new dataset
    err, out = _call(c, "dataset_edit", name="q", inference={"max_tokens": 4096})
    assert err and "cannot change" in out and "new dataset" in out
    err, out = _call(c, "dataset_edit", name="q", system="Answer in French.")
    assert err and "system prompt" in out and "new dataset" in out


def test_one_heldout_budget_per_model_whatever_the_settings(live, monkeypatch):
    """The cap used to be per setting: each change of max_tokens gave the same model fresh held-out evals."""
    from opentrain.kernel import complete as complete_mod

    monkeypatch.setattr(complete_mod, "_provider", lambda ref, messages, max_tokens, t0: Completion("no", 0.0))
    monkeypatch.setenv("OPENTRAIN_HELDOUT_EVALS", "1")
    c = live.client(live.proj)
    _upload(c, "w", n=10)
    _call(c, "dataset_edit", name="w", grader={"type": "exact"})
    err, out = _call(c, "dataset_eval", name="w", model="fake/m")
    assert not err, out
    _wait(c, out)
    state = project_state(live.proj)
    dsm.Datasets(state).update_meta("w", system="Be brief.")  # the person changed it in the app: a new hash
    err, out = _call(c, "dataset_eval", name="w", model="fake/m")
    assert err and "already has 1 held-out evals" in out and "whatever settings" in out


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


# ---------------------------------------------------------------------- the bar: exact tests, plain words


def test_four_fixed_none_lost_on_thirty_rows_is_not_enough_five_is(tmp_path, monkeypatch):
    """A percentile bootstrap passed 4 fixed / 0 regressed on 30 rows; the exact sign test says 1 in 16."""
    _rows(tmp_path, "d", 30)
    _model(monkeypatch, lambda n: n < 10)
    evals.run(tmp_path, tmp_path, "d", "base")
    _model(monkeypatch, lambda n: n < 14)
    evals.run(tmp_path, tmp_path, "d", "four")
    d = evals.decide(tmp_path, "d", "four", "base")
    assert not d["promote"] and d["p"] == 0.0625 and d["gain_interval"][0] <= 0
    assert d["verdict"].startswith("better on 4 rows, worse on 0 of 30; a gain this size happens by chance about "
                                   "1 time in 16, so it does not count yet")
    _model(monkeypatch, lambda n: n < 15)
    evals.run(tmp_path, tmp_path, "d", "five")
    d = evals.decide(tmp_path, "d", "five", "base")
    assert d["promote"] and d["gain_interval"][0] > 0 and "so it counts" in d["verdict"]
    assert d["test"].startswith("exact sign test")


def test_fixes_outweigh_regressions_by_default_and_a_strict_trainfile_refuses_any(tmp_path, monkeypatch):
    from opentrain.evals.rule import parse

    _rows(tmp_path, "d", 40)
    _model(monkeypatch, lambda n: n < 20)
    evals.run(tmp_path, tmp_path, "d", "base")
    _model(monkeypatch, lambda n: n < 30 and n not in (0, 1))  # 10 fixed, 2 lost
    evals.run(tmp_path, tmp_path, "d", "cand")
    d = evals.decide(tmp_path, "d", "cand", "base")
    assert d["promote"] and len(d["regressed"]) == 2 and len(d["fixed"]) == 10
    assert d["verdict"].startswith("better on 10 rows, worse on 2 of 40")
    strict = evals.decide(tmp_path, "d", "cand", "base", rule=parse("beats current, no row may regress"))
    assert not strict["promote"] and "no row may regress" in strict["reasons"][-1]
    lenient = evals.decide(tmp_path, "d", "cand", "base", rule=parse("beats current, gain of at least 30 points"))
    assert not lenient["promote"] and "a gain under 0.30" in lenient["reasons"][0]


def test_every_version_tried_on_the_same_rows_raises_the_bar(tmp_path, monkeypatch):
    """Best of N on the sealed rows: the chance rate is split over the versions scored there."""
    from opentrain.evals.rule import parse

    monkeypatch.setattr(evals, "prepare", lambda *a, **k: None)  # versions here are names only
    _rows(tmp_path, "d", 30)
    _model(monkeypatch, lambda n: n < 10)
    evals.run(tmp_path, tmp_path, "d", "base")
    _model(monkeypatch, lambda n: n < 16)  # 6 fixed: 1 in 64
    evals.run(tmp_path, tmp_path, "d", "v1")
    assert evals.decide(tmp_path, "d", "v1", "base")["promote"]
    for v in ("v2", "v3", "v4"):
        _model(monkeypatch, lambda n: n < 11)
        evals.run(tmp_path, tmp_path, "d", v)
    d = evals.decide(tmp_path, "d", "v1", "base")
    assert not d["promote"] and d["versions_tried"] == 4 and d["chance_bar"] == 0.0125
    assert "1 in 80 (4 versions tried on these rows in this chat)" in d["verdict"]
    assert evals.decide(tmp_path, "d", "v1", "base", rule=parse("each version on its own"))["promote"]
    # another chat is another climb: its tries start from one, not from every version ever scored
    _model(monkeypatch, lambda n: n < 16)
    evals.run(tmp_path, tmp_path, "d", "v5", session_id="ses_other")
    fresh = evals.decide(tmp_path, "d", "v5", "base")
    assert fresh["promote"] and fresh["versions_tried"] == 1


def test_a_comparison_never_mixes_batched_and_served_answers_it_could_have_avoided(tmp_path, monkeypatch):
    monkeypatch.setattr(evals, "prepare", lambda *a, **k: None)
    _rows(tmp_path, "d", 40)
    _model(monkeypatch, lambda n: n < 10)
    base = evals.run(tmp_path, tmp_path, "d", "modal/org/base", batched=False)
    _model(monkeypatch, lambda n: n < 30)
    cand = evals.run(tmp_path, tmp_path, "d", "claude-code/haiku")
    assert evals.path_of(base) == evals.path_of(cand) == "served"
    p = evals._dir(tmp_path) / f"{cand['id']}.json"
    rec = json.loads(p.read_text())
    p.write_text(json.dumps({**rec, "answered": "one batch on Modal"}))  # as if batched (it cannot be: the point)
    d = evals.decide(tmp_path, "d", "claude-code/haiku", "modal/org/base")
    assert not d["promote"] and "batched=true" in d["reasons"][0] and "modal/org/base" in d["reasons"][0]
    p.write_text(json.dumps(rec))
    q = evals._dir(tmp_path) / f"{base['id']}.json"
    q.write_text(json.dumps({**json.loads(q.read_text()), "answered": "one batch on Modal"}))
    d = evals.decide(tmp_path, "d", "claude-code/haiku", "modal/org/base")
    assert d["promote"] and "cannot be answered in one batch" in d["paths"]  # unavoidable: said, not refused


def test_the_paired_test_holds_at_small_n_for_scores_too():
    from opentrain.evals.harness.decisions.stats import one_in, paired_test

    # 6 rows each a little better: exact sign flips say 1 in 64, under the default 1 in 20
    t = paired_test([0.6, 0.7, 0.5, 0.8, 0.9, 0.4], [0.5, 0.6, 0.4, 0.7, 0.8, 0.3])
    assert t["kind"] == "scores" and t["p"] == round(1 / 64, 4) and t["better"] and t["interval"][0] > 0
    # 3 rows a lot better, 2 a little worse: not enough rows to call it
    t = paired_test([0.9, 0.9, 0.9, 0.4, 0.4], [0.2, 0.2, 0.2, 0.5, 0.5])
    assert not t["better"] and t["p"] > 0.05
    # no change on a few rows is undecided, never "no gain is possible"
    assert paired_test([0.5] * 8, [0.5] * 8)["interval"][1] > 0.05
    assert one_in(0.04) == "about 1 time in 25" and one_in(0.0625) == "about 1 time in 16"


def test_the_coding_gate_uses_the_exact_test_and_the_trainfiles_bar():
    from opentrain.evals.rule import parse

    cur = [S(f"t{i}", i < 10) for i in range(30)]
    four = [S(f"t{i}", i < 14) for i in range(30)]  # 4 fixed, 0 lost: 1 in 16
    d = gate.decide(cur, four, "quality")
    assert not d.promote and "1 time in 16" in d.explain() and d.summary["p"] == 0.0625
    assert gate.decide(cur, four, "quality", rule=parse("chance 1 in 10")).promote  # a lenient Trainfile
    lost = [S(f"t{i}", (i < 20) and i != 0) for i in range(30)]  # 10 fixed, 1 lost
    assert gate.decide(cur, lost, "quality").promote
    d = gate.decide(cur, lost, "quality", rule=parse("no task may regress"))
    assert not d.promote and "no task may regress" in d.explain()


def test_the_prompt_bar_is_picked_on_training_rows_when_it_can_be(tmp_path, monkeypatch):
    """The best of N prompt versions on the sealed rows is partly luck; picked on training rows, it is not."""
    from opentrain.evals.registry import Registry
    from opentrain.kernel.tools.data import best_prompt_version

    monkeypatch.setattr(evals, "prepare", lambda *a, **k: None)
    ds = dsm.Datasets(tmp_path)
    ds.add("d", [{"prompt": f"say {i}", "completion": "done"} for i in range(80)], heldout=0.5)
    ds.update_meta("d", grader={"type": "exact"})
    reg = Registry(tmp_path)
    a = reg.add_prompt("scripted/m", "A", base_model="m", dataset="d", how="hand").version
    b = reg.add_prompt("scripted/m", "B", base_model="m", dataset="d", how="hand").version
    _model(monkeypatch, lambda n: n % 2 == 0)
    evals.run(tmp_path, tmp_path, "d", a)  # luckier on the sealed rows
    evals.run(tmp_path, tmp_path, "d", b, split="train")
    _model(monkeypatch, lambda n: n % 3 == 0)
    evals.run(tmp_path, tmp_path, "d", b)
    assert best_prompt_version(tmp_path, "d") == a  # only one was scored on training rows: held-out decides
    evals.run(tmp_path, tmp_path, "d", a, split="train")  # a, on training rows, at 1 in 3
    assert best_prompt_version(tmp_path, "d") == b


def test_the_prompt_bar_keeps_a_strict_trainfile_strict(tmp_path, monkeypatch):
    """Training must beat the best prompt version by the person's own bar: 'no row may regress' holds there too."""
    from opentrain.evals.registry import Registry
    from opentrain.evals.rule import parse
    from opentrain.kernel.tools.data import gate_and_promote

    _rows(tmp_path, "d", 40)
    reg = Registry(tmp_path)
    prompt = reg.add_prompt("scripted/m", "A", base_model="m", dataset="d", how="hand").version
    trained = reg.update(reg.add(run_id=None, base_model="m", backend="fake", checkpoint="fake://y").version,
                         dataset="d")
    _model(monkeypatch, lambda n: n < 10)
    evals.run(tmp_path, tmp_path, "d", "base")
    _model(monkeypatch, lambda n: n < 20)
    evals.run(tmp_path, tmp_path, "d", prompt)
    _model(monkeypatch, lambda n: n < 32 and n != 0)  # 12 fixed, 1 lost against the prompt version
    evals.run(tmp_path, tmp_path, "d", trained.version)
    d = gate_and_promote(tmp_path, trained, "base")
    assert d["promote"] and d["prompt_bar"]["beaten"]
    d = gate_and_promote(tmp_path, reg.get(trained.version), "base", rule=parse("no row may regress"))
    assert not d["promote"] and not d["prompt_bar"]["beaten"]
    assert any("no row may regress" in r for r in d["reasons"])


def test_the_gate_says_when_training_met_no_prompt_bar_and_when_it_was_a_pick(tmp_path, monkeypatch):
    """With no prompt-only version scored, the gate says training was never compared with a fixed prompt; with
    several versions scored on the same sealed rows, it says the pass is a pick, not an independent confirmation."""
    from opentrain.evals.registry import Registry
    from opentrain.kernel.tools.data import gate_and_promote

    _rows(tmp_path, "d", 40)
    reg = Registry(tmp_path)
    one = reg.update(reg.add(run_id=None, base_model="m", backend="fake", checkpoint="fake://a").version, dataset="d")
    _model(monkeypatch, lambda n: n < 10)
    evals.run(tmp_path, tmp_path, "d", "base")
    _model(monkeypatch, lambda n: n < 30)
    evals.run(tmp_path, tmp_path, "d", one.version)
    d = gate_and_promote(tmp_path, one, "base")
    assert d["promote"]  # a note, not a refusal
    assert d["prompt_bar"]["version"] is None and "prompt_version" in d["prompt_bar"]["note"]
    assert "confirmation" not in d  # one look: nothing was picked
    two = reg.update(reg.add(run_id=None, base_model="m", backend="fake", checkpoint="fake://b").version, dataset="d")
    _model(monkeypatch, lambda n: n < 36)
    evals.run(tmp_path, tmp_path, "d", two.version)
    d = gate_and_promote(tmp_path, two, "base")
    assert d["versions_tried"] == 2 and "independent confirmation" in d["confirmation"]
    assert "heldout=1" in d["confirmation"]
    three = reg.update(reg.add(run_id=None, base_model="m", backend="fake", checkpoint="fake://c").version, dataset="d")
    _model(monkeypatch, lambda n: n < 10)
    evals.run(tmp_path, tmp_path, "d", three.version)
    d = gate_and_promote(tmp_path, three, "base")
    assert not d["promote"] and d["versions_tried"] == 3 and "confirmation" not in d  # a refusal is not a pick
    prompt =reg.add_prompt("scripted/m", "A", base_model="m", dataset="d", how="hand").version
    _model(monkeypatch, lambda n: n < 20)
    evals.run(tmp_path, tmp_path, "d", prompt)
    d = gate_and_promote(tmp_path, reg.get(two.version), "base")
    assert d["prompt_bar"]["version"] == prompt and "note" not in d["prompt_bar"]


def test_the_exact_interval_has_both_ends_right():
    from opentrain.evals.harness.decisions.stats import clopper_pearson

    # each tail 5%; references from the binomial tails by brute force
    for (k, n), (lo, hi) in {(7, 9): (0.4504, 0.9590), (3, 10): (0.0873, 0.6066), (0, 10): (0.0, 0.2589),
                             (10, 10): (0.7411, 1.0), (5, 10): (0.2224, 0.7776)}.items():
        got = clopper_pearson(k, n, 0.05)
        assert abs(got[0] - lo) < 1e-3 and abs(got[1] - hi) < 1e-3, (k, n, got)


def test_a_rung_that_only_loses_rows_stops_the_climb():
    from opentrain.recipes import ladder
    from opentrain.recipes.ledger import paired

    worse = paired({i: 0.0 for i in range(30)}, {i: 1.0 if i < 10 else 0.0 for i in range(30)})
    assert worse["ci"][1] < 0 and worse["decided"]  # 0 fixed, 10 lost: ruled out, not "undecided"
    _, _, stops = ladder.judge("sft", 0.0, worse, "prompt", None)
    assert stops


def test_a_promote_line_the_gate_cannot_read_is_refused_not_read_as_the_default():
    from opentrain.evals.rule import DEFAULT_TEXT, LEGACY_DEFAULT, RuleError, parse

    for bad in ("beats current on held-out, only if every task passes", "never promote", "chance 5%",
                "alpha 0.01"):
        with pytest.raises(RuleError, match="cannot read"):
            parse(bad)
    for ok in (DEFAULT_TEXT, "beats current on held-out, by more than chance", "beats current, no row may regress",
               "beats current, chance 1 in 100 and gain of at least 2 points", "regressions allowed, any gain",
               "beats current, p <= 0.01", "each version on its own"):
        parse(ok)
    assert parse(LEGACY_DEFAULT + ".").regressions == parse(DEFAULT_TEXT).regressions  # the old default, one way
    assert parse(LEGACY_DEFAULT + ", chance 1 in 100").regressions == "none"  # changed by hand: as written
