"""The person's own sessions as coding SFT: one request per example, only verified code changes, each cut to
end at its last verified work; a data check before any GPU; a five-task canary before the sealed eval.

The fixtures follow the shapes of the Dec 10 rehearsal's rows (data/runs/*/train.jsonl, traces/*.jsonl): a chat
request, an investigation, a request that edits, passes its tests and commits, a follow-up that leans on the
chat before it, and one long request that needs windows."""
from __future__ import annotations

import json
import types
from contextlib import contextmanager
from pathlib import Path

import pytest

from opentrain.data.traces import Step, ToolUse, Trace
from opentrain.recipes.data import diagnostics
from opentrain.recipes.data.traces_sft import examples, leans_on_chat, request_rows
from opentrain.recipes.data.windows import split_windows


def _shell(i, cmd, out, code=0):
    return ToolUse(i, "Bash", "shell", {"command": cmd}, out, exit_code=code)


def _session() -> Trace:
    return Trace("s1", "claude-code", "/log", "/repo", None, None, steps=[
        # 0: edits, its tests pass, it is committed, then a long explanation to the person
        Step("user", "Make the config parser accept trailing commas in lists, and add a test for it in "
                     "tests/test_parser.py"),
        Step("agent", "Reading the parser.", [ToolUse("r", "Read", "read", {"path": "/repo/parser.py"}, "def parse(): ...")]),
        Step("agent", "", [ToolUse("e", "Edit", "edit", {"path": "/repo/parser.py", "old": "a", "new": "b"}, "ok")]),
        Step("agent", "", [_shell("t", "uv run pytest -q tests/test_parser.py", "3 passed in 0.1s")]),
        Step("agent", "", [_shell("c", "git commit -am 'trailing commas'", "[main 1a2b3c] trailing commas")]),
        Step("agent", "Done! I changed parse() so a trailing comma ends the list, and added a test. Want me to "
                      "look at dicts too? Let me know."),
        # 1: chat only
        Step("user", "why was it so slow before? can you go deep into it?"),
        Step("agent", "It was slow because the tokenizer is rebuilt on every call."),
        # 2: investigation: commands, no edit
        Step("user", "Find out why the nightly export job takes forty minutes on staging and tell me what is slow"),
        Step("agent", "", [_shell("g", "rg -n export jobs/", "jobs/export.py:12: def run()")]),
        Step("agent", "The export reads every row twice."),
        # 3: a follow-up that edits and ends well, but makes no sense alone
        Step("user", "ok now do the same for dicts"),
        Step("agent", "", [ToolUse("e2", "Edit", "edit", {"path": "/repo/parser.py", "old": "b", "new": "c"}, "ok")]),
        Step("agent", "", [_shell("t2", "uv run pytest -q", "4 passed in 0.1s")]),
        Step("agent", "Dicts take trailing commas now."),
    ])


@pytest.fixture
def rows(monkeypatch):
    monkeypatch.setattr("opentrain.recipes.data.traces_sft.work_root", lambda _: "/repo")
    good, _ = examples(_session(), edits_only=False)
    return good


def test_one_request_per_example_only_verified_code_changes_that_stand_alone(rows):
    kept, dropped = request_rows(rows)
    assert len(kept) == 1
    assert dropped == {"changed no code": 1, "leans on earlier chat (a follow-up that makes no sense alone)": 1}
    assert "so slow" not in json.dumps([r["messages"] for r in kept])  # the chat request is gone, not masked
    ex = kept[0]
    assert ex["meta"]["kind"] == "request" and ex["meta"]["verified"] is True
    msgs = ex["messages"]
    assert [m["role"] for m in msgs[:2]] == ["system", "user"]
    assert "trailing commas" in json.dumps(msgs[1])
    assert "uv run pytest" in json.dumps(msgs[-3])  # ends at the passing check...
    assert msgs[-1] == {"role": "assistant", "content": "Done."}  # ...then finish
    text = json.dumps(msgs)
    assert "git commit" not in text and "Let me know" not in text  # the commit and the talk after are cut
    assert msgs[2]["content"] == "Reading the parser." and msgs[2].get("train", True)  # exploration stays trained
    assert "invented_ending" not in ex


def test_request_that_is_stopped_or_pushed_back_is_dropped(rows):
    ex = next(r for r in rows if r["meta"]["request"] == "0")
    ex["meta"]["outcome"] = {**ex["meta"]["outcome"], "pushback": True}
    kept, dropped = request_rows([ex])
    assert not kept and dropped == {"stopped or pushed back by the person": 1}


def test_edit_that_was_neither_checked_committed_nor_ended_well_is_dropped(rows):
    ex = next(r for r in rows if r["meta"]["request"] == "0")
    ex["meta"]["outcome"] = {"changed_code": True, "checks": "failed", "committed": False, "ended_well": False,
                             "pushback": False, "interrupted": False}
    assert request_rows([ex]) == ([], {"no passing check, commit or good ending": 1})


@pytest.mark.parametrize("prompt,first,leans", [
    ("Make the config parser accept trailing commas in lists and add a test for that case", False, False),
    ("fix it", True, True),
    ("ok now do the same for dicts and then the sets as well please, thanks", False, True),
    ("now?", False, True),
    ("lets go with option a and then cook and figure it out, works? lets do it!!", False, True),
    ("2. and then also update the docs page so the new flag is listed with an example", False, True),
    ("Add a --dry-run flag to the deploy script that prints each step instead of running it", False, False),
    ("as you said, move the retry loop into the client and give it a cap", True, True),
])
def test_follow_ups_that_lean_on_earlier_chat(prompt, first, leans):
    assert leans_on_chat(prompt, first) is leans


def test_shell_edits_inside_the_repo_count_and_temp_files_do_not():
    from opentrain.recipes.data.traces_sft import is_edit

    def bash(cmd):
        return {"name": "bash", "arguments": json.dumps({"command": cmd})}

    assert is_edit(bash("sed -i '' 's/a/b/' app.py"))
    assert is_edit(bash("python3 - <<'EOF'\np='app.py'; s=open(p).read()\nEOF"))
    assert not is_edit(bash("rg -n export jobs/ > /tmp/out.txt"))
    assert not is_edit(bash("ls -la"))
    assert is_edit({"name": "write", "arguments": "{}"})


def test_long_request_windows_never_teach_stopping_mid_request():
    """A request too long for one window: every window before the last has no loss on its final turn; the
    request's real end (its finish) is trained."""
    msgs = [{"role": "system", "content": "s"}, {"role": "user", "content": "fix the importer"}]
    for i in range(6):
        msgs += [{"role": "assistant", "content": f"step {i}", "tool_calls": [{"id": str(i)}]},
                 {"role": "tool", "tool_call_id": str(i), "content": "ok"}]
    msgs.append({"role": "assistant", "content": "Done."})
    windows = split_windows({"messages": msgs}, 7, lambda r: len(r["messages"]))
    assert len(windows) > 1
    for w in windows[:-1]:
        last = [m for m in w["messages"] if m["role"] == "assistant"][-1]
        assert last["train"] is False
    assert windows[-1]["messages"][-1] == {"role": "assistant", "content": "Done."}  # trained: no train flag
    assert all("train" not in m for m in msgs)  # the row itself is not changed


def _row(source, verified=True, edit=True):
    call = {"name": "edit" if edit else "bash", "arguments": json.dumps({"command": "ls"})}
    return {"messages": [{"role": "system", "content": "s"}, {"role": "user", "content": "do it"},
                         {"role": "assistant", "content": "", "tool_calls": [{"id": "1", "function": call}]},
                         {"role": "tool", "tool_call_id": "1", "content": "ok"},
                         {"role": "assistant", "content": "Done."}],
            "meta": {"source": source, "verified": verified}}


def test_build_diagnostics_report_verified_share_loss_split_and_sources():
    rows = [_row("traces"), _row("traces", verified=False), _row("teacher"), _row("public", edit=False)]
    d = diagnostics.report(rows)
    assert d["verified_edits"] == 2 and d["verified_edit_share"] == .5
    assert d["source_groups"] == {"session": 2, "teacher": 1, "other": 1}
    assert d["loss_tokens_approx"]["edit"] > 0 and d["loss_tokens_approx"]["tool"] > 0
    assert d["loss_tokens_approx"]["talk"] > 0
    assert d["assistant_turns_median"] == 2 and d["windowed"] == 0


def test_teacher_rows_count_as_verified_by_a_generic_flag():
    """Teacher traces (another PR: source teacher, marked verified) count; so do the build's own verified passes
    (rows with no meta) and any row marked ``verified: true`` itself."""
    assert diagnostics.verified_edit(_row("teacher"))
    assert diagnostics.verified_edit({**_row("x", verified=None), "verified": True})
    no_meta = {k: v for k, v in _row("x").items() if k != "meta"}
    assert diagnostics.verified_edit(no_meta)
    assert not diagnostics.verified_edit(_row("traces", verified=False))
    assert not diagnostics.verified_edit(_row("teacher", edit=False))


def test_data_check_refuses_too_few_or_unverified_and_takes_an_override():
    few = diagnostics.report([_row("teacher")] * 5)
    assert "only 5 examples" in diagnostics.check(few)
    mostly_talk = diagnostics.report([_row("traces")] * 20 + [_row("traces", verified=False)] * 20)
    why = diagnostics.check(mostly_talk)
    assert "50% of examples end in a verified edit" in why and "override_data_check" in why
    assert diagnostics.check(diagnostics.report([_row("traces")] * 30)) is None
    assert diagnostics.check(few, override="the person wants a format smoke test on 5 rows") is None


def _service(tmp_path, trainer="modal"):
    from opentrain.kernel.record import RunRecord
    from opentrain.recipes.service import RunService

    srv = RunService.__new__(RunService)
    srv.state = tmp_path
    srv.run = RunRecord(tmp_path).open("test", {})
    srv.tf = types.SimpleNamespace(trainer=trainer, base_model="Qwen/Qwen3.5-4B", serve_gpus=None, framework="",
                                   eval_cap=3)
    return srv


def _training_set(srv, rows):
    from opentrain.kernel.runspace import training_set

    data, manifest = training_set(srv.state, srv.run.run_id)
    data.parent.mkdir(parents=True, exist_ok=True)
    data.write_text("".join(json.dumps(r) + "\n" for r in rows))
    manifest.write_text(json.dumps({"tasks": [], "unit": "request", "format": "openai-chat-tools"}))
    return data


def test_training_refuses_a_set_that_fails_the_data_check_before_any_gpu(tmp_path, monkeypatch):
    from opentrain.recipes import backends
    from opentrain.recipes.service import ToolError

    srv = _service(tmp_path)
    _training_set(srv, [_row("traces", verified=False)] * 40)
    asked = []
    monkeypatch.setattr(backends, "get_backend", lambda *a: asked.append(a) or types.SimpleNamespace(
        available=lambda: (False, "stub")))
    with pytest.raises(ToolError, match="fails the data check"):
        srv.t_train_launch()
    assert not asked  # refused before the trainer was even looked up
    with pytest.raises(ToolError, match="unavailable: stub"):  # with a reason, it goes on to the trainer
        srv.t_train_launch(override_data_check="the person asked for a quick format check")
    notes = [e["data"] for e in srv.run.events() if e["kind"] == "note"]
    assert notes and notes[-1]["reason"] == "the person asked for a quick format check"
    # a dataset's training set (run dataset) is not a coding set: the check does not apply
    _training_set(srv, [{"messages": [{"role": "user", "content": "q"}, {"role": "assistant", "content": "a"}]}])
    from opentrain.kernel.runspace import training_set

    training_set(srv.state, srv.run.run_id)[1].write_text(json.dumps({"tasks": [], "dataset": "qa"}))
    with pytest.raises(ToolError, match="unavailable: stub"):
        srv.t_train_launch()


def test_request_sets_train_at_32k_by_default(tmp_path):
    from opentrain.recipes.service import training_token_cap

    srv = _service(tmp_path)
    data = _training_set(srv, [_row("traces")])
    assert training_token_cap("Qwen/Qwen3.5-4B", "modal", data=data) == 32768
    assert training_token_cap("Qwen/Qwen3.5-4B", "modal", 8192, data=data) == 8192
    assert training_token_cap("Qwen/Qwen3.5-4B", "modal") == 16384  # other sets keep the old default


# ---------------------------------------------------------------- canary


def _canary_service(tmp_path, monkeypatch, base_edits, cand_edits, base_calls=12, cand_calls=12):
    from opentrain.evals import sample
    from opentrain.evals.gate import Score

    srv = _service(tmp_path)
    tasks = [types.SimpleNamespace(task_id=f"t{i}", digest=lambda i=i: f"d{i}") for i in range(5)]
    monkeypatch.setattr(sample, "canary_tasks", lambda state: tasks)
    runs = []

    def behave(ts, runner, **_):
        runs.append(runner.name)
        edits, calls = (base_edits, base_calls) if runner.name == "base" else (cand_edits, cand_calls)
        return [Score(t.task_id, False, 10.0, task_digest=t.digest(), tool_calls=calls, edited=i < edits)
                for i, t in enumerate(ts)]

    monkeypatch.setattr(sample, "behave", behave)
    srv._base_runner = lambda: types.SimpleNamespace(name="base")

    @contextmanager
    def serving(runner, what):
        yield [0.0]

    srv._serving = serving
    return srv, runs


def test_canary_stops_a_model_that_quits_before_editing(tmp_path, monkeypatch):
    from opentrain.recipes.service import ToolError

    srv, runs = _canary_service(tmp_path, monkeypatch, base_edits=4, cand_edits=1)
    with pytest.raises(ToolError, match="failed the canary.*20% of attempts.*base 80%"):
        srv._canary(types.SimpleNamespace(name="v1"), "v1")
    probe = [e["data"] for e in srv.run.events() if e["kind"] == "behavior_probe"][-1]
    assert probe["pool"] == "training" and probe["collapsed"] == ["edit_share"]
    assert not [e for e in srv.run.events() if e["kind"] == "eval"]  # no sealed eval used
    # the base's canary is kept: a second version does not serve the base again
    with pytest.raises(ToolError):
        srv._canary(types.SimpleNamespace(name="v2"), "v2")
    assert runs == ["base", "v1", "v2"]


def test_canary_stops_a_model_whose_steps_collapse_and_passes_a_healthy_one(tmp_path, monkeypatch):
    from opentrain.recipes.service import ToolError

    srv, _ = _canary_service(tmp_path, monkeypatch, base_edits=4, cand_edits=4, cand_calls=3)
    with pytest.raises(ToolError, match="median of 3 tool calls"):
        srv._canary(types.SimpleNamespace(name="v1"), "v1")
    srv, _ = _canary_service(tmp_path / "ok", monkeypatch, base_edits=4, cand_edits=3, cand_calls=9)
    assert srv._canary(types.SimpleNamespace(name="v1"), "v1")["continue"]


def test_sealed_eval_of_a_trained_version_is_not_started_when_the_canary_fails(tmp_path, monkeypatch):
    from opentrain.recipes import service
    from opentrain.recipes.service import ToolError

    srv = _service(tmp_path)
    requested = []

    class Ev:
        cap = 3

        def __init__(self, *a, **k):
            pass

        def check_tasks(self):
            pass

        def requests_used(self, run):
            return 0

        def request(self, *a, **k):
            requested.append(a)
            return []

    monkeypatch.setattr(service, "Evaluator", Ev)
    monkeypatch.setattr(service, "Registry", lambda state: types.SimpleNamespace(
        get=lambda v: types.SimpleNamespace(is_prompt=False)))
    monkeypatch.setattr("opentrain.evals.runners.baseline_name", lambda tf, reg: "base")
    srv._runner_for = lambda v: types.SimpleNamespace(name="v1")

    @contextmanager
    def serving(runner, what):
        yield [0.0]

    srv._serving = serving

    def canary(runner, version):
        raise ToolError("v1 failed the canary")

    srv._canary = canary
    with pytest.raises(ToolError, match="failed the canary"):
        srv._scores("v1")
    assert not requested


def test_build_trains_requests_not_sessions_and_reports_the_check(tmp_path, monkeypatch, rows):
    from opentrain.kernel.state import ensure
    from opentrain.kernel.trainfile import Trainfile
    from opentrain.recipes.service import RunService

    state = ensure(tmp_path)
    (state / "traces").mkdir(parents=True, exist_ok=True)
    for r in rows:
        r["meta"]["repo"] = ""
    (state / "traces" / "examples.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    srv = RunService(state, "trainer", None, tf=Trainfile(trainer="fake"))
    built = srv.t_data_build([], traces="all")
    assert built["examples"] == 1 and built["from_traces"] == 1
    assert built["traces_left_out"]["leans on earlier chat (a follow-up that makes no sense alone)"] == 1
    d = built["diagnostics"]
    assert d["verified_edit_share"] == 1 and d["source_groups"]["session"] == 1 and d["windowed"] == 0
    manifest = json.loads(Path(built["file"]).with_name("manifest.json").read_text())
    assert manifest["unit"] == "request"


def _gate_ctx(tmp_path, autonomous):
    from types import SimpleNamespace

    from opentrain.kernel.store import Store

    store = Store(tmp_path / ".opentrain")
    store.create("session", {"id": "ses_a", "title": "a", "metadata": {"autonomous": autonomous}})
    return store, SimpleNamespace(session_id="ses_a", project=SimpleNamespace(
        store=store, session=lambda sid: store.get("session", sid)))


def test_with_the_person_in_the_chat_only_their_word_waives_the_data_check(tmp_path):
    """The set's numbers stop the run once; while the person is there, training anyway waits for their answer."""
    import time as _time

    from opentrain.kernel.tool import ToolError
    from opentrain.kernel.tools.train import _data_check_gate

    store, ctx = _gate_ctx(tmp_path, autonomous=False)
    check = "Not trained: 25% of examples end in a verified edit (needs 60%)."
    with pytest.raises(ToolError, match="25%"):
        _data_check_gate(ctx, check, None)
    with pytest.raises(ToolError, match="ask them"):
        _data_check_gate(ctx, check, "I think it is fine")  # the agent alone cannot waive it here
    store.create("inbox", {"session_id": "ses_a", "text": "train anyway", "synthetic": False,
                           "time": {"created": _time.time() + 1}})
    assert _data_check_gate(ctx, check, "the person said: train anyway") == "the person said: train anyway"


def test_in_autonomous_mode_the_agent_decides_the_data_check_and_its_reason_is_recorded(tmp_path):
    """Nobody is there to ask: the numbers still stop it once, then the agent's own reason goes on, marked as
    the agent's decision."""
    from opentrain.kernel.tool import ToolError
    from opentrain.kernel.tools.train import _data_check_gate

    _, ctx = _gate_ctx(tmp_path, autonomous=True)
    check = "Not trained: 25% of examples end in a verified edit (needs 60%)."
    with pytest.raises(ToolError, match="override_data_check"):
        _data_check_gate(ctx, check, None)
    with pytest.raises(ToolError):
        _data_check_gate(ctx, check, "   ")
    out = _data_check_gate(ctx, check, "a format check: 40 rows are enough to see the output shape")
    assert out.startswith("a format check") and "decided by the agent" in out and "autonomous" in out


def test_the_quick_check_logs_each_attempt_as_it_ends(tmp_path, monkeypatch):
    """The quick check runs for minutes before the sealed eval: each attempt says when it starts and how it went,
    so the job log never sits silent."""
    from opentrain.evals import sample
    from opentrain.kernel.plugs import Attempt

    @contextmanager
    def checkout(task):
        yield tmp_path

    monkeypatch.setattr(sample, "fresh_checkout", checkout)
    runner = types.SimpleNamespace(attempt=lambda *a, **k: Attempt(
        "t1", "v2", None, 12.0, messages=[{"role": "assistant", "tool_calls": [
            {"function": {"name": "edit", "arguments": "{}"}}]}], end_reason="finished"))
    lines: list[str] = []
    task = types.SimpleNamespace(task_id="repo-gen-1", instruction="fix it", digest=lambda: "d")
    sample.behave([task], runner, log=lines.append, who="v2")
    assert lines[0].startswith("quick check · v2 · repo-gen-1: started")
    assert "edited files · 1 tool calls · ended finished · 12s" in lines[1]


def test_the_direct_runner_speaks_pi_when_asked(tmp_path):
    """A model trained on pi's tools is measured with pi's tools: its prompt, read/bash/edit/write and results."""
    from opentrain.evals.runtime.direct import DirectRunner
    from opentrain.kernel.plugs import Endpoint

    (tmp_path / "a.py").write_text("x = 1\n")
    calls = iter([
        {"choices": [{"message": {"content": "", "tool_calls": [{"id": "c1", "function": {
            "name": "edit", "arguments": '{"path":"a.py","edits":[{"oldText":"x = 1","newText":"x = 2"}]}'}}]}}]},
        {"choices": [{"message": {"content": "", "tool_calls": [{"id": "c2", "function": {
            "name": "bash", "arguments": '{"command":"cat a.py"}'}}]}}]},
        {"choices": [{"message": {"content": "Done."}}]},
    ])
    from opentrain.recipes.scaffolds import get

    r = DirectRunner(Endpoint(base_url="http://x", model="m"))
    r.scaffold = get("pi")
    sent = []
    r.complete = lambda messages, left: sent.append(messages[:2]) or next(calls)
    import subprocess
    subprocess.run(["git", "init", "-q"], cwd=tmp_path)
    att = r.attempt("fix it", tmp_path, task_id="t", timeout=60)
    assert "running inside pi" in sent[0][0]["content"]
    assert (tmp_path / "a.py").read_text() == "x = 2\n"
    results = [m["content"] for m in att.messages if m["role"] == "tool"]
    assert results[0] == "Successfully replaced 1 block(s) in a.py." and results[1] == "x = 2\n"
    assert att.end_reason == "stopped"


def test_the_quick_check_picks_solved_tasks_across_repos(tmp_path, monkeypatch):
    """Tasks nobody solved, all from one repo, say nothing about a model: the check takes solved ones, by repo."""
    from opentrain.evals import sample
    from opentrain.kernel.plugs import Attempt

    tasks = {f"a-{i}": types.SimpleNamespace(task_id=f"a-{i}", repo="/r/a") for i in range(6)}
    tasks |= {f"b-{i}": types.SimpleNamespace(task_id=f"b-{i}", repo="/r/b") for i in range(3)}
    monkeypatch.setattr("opentrain.data.tasks.Store", lambda state: types.SimpleNamespace(
        ids=lambda: list(tasks), get=tasks.__getitem__))
    monkeypatch.setattr(sample, "HeldoutStore", lambda state: set())
    solved = ["a-3", "a-4", "b-1", "b-2"]
    monkeypatch.setattr(sample, "load_attempts", lambda state, ids: [Attempt(i, "t", True, 1.0) for i in solved])
    monkeypatch.setattr(sample, "CANARY_TASKS", 3)
    assert [t.task_id for t in sample.canary_tasks(tmp_path)] == ["a-3", "b-1", "a-4"]


def test_the_direct_runner_stops_a_model_stuck_repeating_itself_and_gives_it_the_task_venv(tmp_path):
    """A model sending the same command for the same answer is stuck: it stops after LOOP_REPEATS, not at the
    step cap. Its shell has the task's .venv first, as the teacher and the task's container do."""
    from opentrain.evals.runtime import direct
    from opentrain.evals.runtime.direct import DirectRunner
    from opentrain.kernel.plugs import Endpoint

    venv = tmp_path / "repo" / ".venv" / "bin"
    venv.mkdir(parents=True)
    (venv / "python").write_text("#!/bin/sh\necho venv-python\n")
    (venv / "python").chmod(0o755)
    ws = tmp_path / "repo"
    import subprocess
    subprocess.run(["git", "init", "-q"], cwd=ws)
    step = {"choices": [{"message": {"content": "", "tool_calls": [{"id": "c", "function": {
        "name": "bash", "arguments": '{"command":"python"}'}}]}}]}
    from opentrain.recipes.scaffolds import get

    r = DirectRunner(Endpoint(base_url="http://x", model="m"), max_steps=60)
    r.scaffold = get("pi")
    r.complete = lambda messages, left: step
    att = r.attempt("fix it", ws, task_id="t", timeout=60)
    assert att.end_reason == "looping" and att.tool_calls == direct.LOOP_REPEATS
    assert "venv-python" in [m["content"] for m in att.messages if m["role"] == "tool"][0]
