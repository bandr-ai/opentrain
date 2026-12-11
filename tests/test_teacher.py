"""Good tasks and teacher traces: the person's own request as the instruction, a teacher's passes as training
traces, and tasks no teacher solves kept out of the eval. pi, Harbor, Modal and the model are faked."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from opentrain.data import teacher as teach_mod
from opentrain.data.tasks import Controls, HeldoutStore, Store, Task, read_task, task_toml
from opentrain.evals import harbor

ATIF = {"schema_version": "ATIF-v1.7", "steps": [
    {"step_id": 1, "source": "user", "message": "fix it"},
    {"step_id": 2, "source": "agent", "message": "Looking.", "tool_calls": [
        {"tool_call_id": "call_0", "function_name": "edit", "arguments": {"path": "a.py", "edits": [
            {"oldText": "x - 1", "newText": "x + 1"}]}}],
     "observation": {"results": [{"source_call_id": "call_0", "content": "Successfully replaced 1 block(s) in a.py."}]}},
    {"step_id": 3, "source": "agent", "message": "Fixed the sign."}]}


def _add(state: Path, tid: str, *, day: int = 1, sealed: bool = False, meta: dict | None = None,
         start_patch: str = "") -> None:
    folder = state / "build" / tid
    (folder / "environment").mkdir(parents=True)
    t = Task(task_id=tid, instruction=f"do {tid}", repo="/nowhere/repo", base_commit="a", reference_commit="b",
             test_command="pytest", created_at=f"2026-11-{day:02d}T00:00:00+00:00", instruction_source="commit",
             start_patch=start_patch)
    if start_patch:
        (folder / "environment" / "start.patch").write_text(start_patch)
    (folder / "task.toml").write_text(task_toml(t))
    (folder / "instruction.md").write_text(t.instruction)
    (folder / "meta.json").write_text(json.dumps({"tier": "medium", **(meta or {})}))
    (HeldoutStore(state) if sealed else Store(state)).add(folder, Controls(reference=True, noop=False))


@pytest.fixture
def state(tmp_path):
    s = tmp_path / ".opentrain"
    s.mkdir()
    return s


@pytest.fixture
def key(monkeypatch):
    monkeypatch.setattr(teach_mod, "anthropic_key", lambda: "sk-ant-test-key")


def _fake_harbor(monkeypatch, tmp_path, rewards: dict[str, list[float | None]], seen: list | None = None):
    """harbor.run for pi: each task's attempts get the given rewards and a trajectory in the job's own folder."""
    def run(folders, *, work, attempts, **kw):
        if seen is not None:
            seen.append({"tasks": [Path(f).name for f in folders], "work": work, "attempts": attempts, **kw})
        trials = []
        for f in folders:
            tid = Path(f).name
            for i, r in enumerate(rewards[tid][:attempts]):
                d = work / "job" / "trials" / f"{tid}__{i}"
                (d / "agent").mkdir(parents=True)
                (d / "agent" / "trajectory.json").write_text(json.dumps(ATIF))
                trials.append(harbor.Trial(tid, r, 30.0, trial_dir=d, tokens_in=100, tokens_out=10, cost_usd=0.25,
                                           error=None if r is not None else "box", error_type=None if r is not None
                                           else "SandboxBuildFailedError"))
        return harbor.Run(trials=trials, job_dir=work / "job" / "trials")

    monkeypatch.setattr(harbor, "run", run)


# ---------------------------------------------------------------- instruction: the person's own request


@pytest.mark.parametrize("text,first,leans", [
    ("make the parser accept trailing commas in lists", False, False),
    ("no so why was it so slow? can you go deep into it?", False, True),
    ("yes make the pr", False, True),
    ("fix it", True, False),  # the first request of a session starts the conversation
    ("ok now do the same for the writer module and its tests", False, True),
    ("please do it the way you suggested for the cache layer earlier", False, True),
])
def test_a_request_that_leans_on_the_chat_before_it_is_recognised(text, first, leans):
    from opentrain.data.mine import leans_on_chat

    assert bool(leans_on_chat(text, first)) is leans


def test_instruction_source_is_kept_in_task_toml_and_leaves_the_digest_alone(tmp_path):
    t = Task("t", "do it", "/r", "a", "b", "pytest")
    folder = tmp_path / "t"
    folder.mkdir()
    (folder / "task.toml").write_text(task_toml(Task(**{**t.__dict__, "instruction_source": "session"})))
    (folder / "instruction.md").write_text("do it")
    assert 'instruction_source = "session"' in (folder / "task.toml").read_text()
    back = read_task(folder)
    assert back.instruction_source == "session" and back.digest() == t.digest()


# ---------------------------------------------------------------- teacher: never the sealed eval


def test_the_teacher_refuses_sealed_tasks_loudly(state, key, monkeypatch, tmp_path):
    _add(state, "open", day=1)
    _add(state, "sealed1", day=2, sealed=True)
    called = []
    _fake_harbor(monkeypatch, tmp_path, {"open": [1.0], "sealed1": [1.0]}, called)
    with pytest.raises(teach_mod.TeacherError, match="refusing to run the teacher on sealed tasks.*sealed1"):
        teach_mod.teach(state, ["open", "sealed1"], teach_mod.parse("claude"))
    with pytest.raises(teach_mod.TeacherError, match="sealed"):  # nor as an eval candidate once sealed
        teach_mod.teach(state, [], teach_mod.parse("claude"), eval_candidates=["sealed1"])
    assert called == [] and not (state / "attempts").exists()


def test_teach_tool_refuses_sealed_task_ids(state, key):
    from opentrain.kernel.tool import ToolError
    from opentrain.kernel.tools.train import tasks_teach

    _add(state, "sealed1", sealed=True)
    ctx = SimpleNamespace(project=SimpleNamespace(state=state), session_id="s")
    with pytest.raises(ToolError, match="refusing to run the teacher on sealed tasks"):
        tasks_teach(ctx, task_ids=["sealed1"], estimate=True)


def test_without_an_anthropic_key_the_teacher_says_how_to_set_one(state, monkeypatch, tmp_path):
    _add(state, "open")
    monkeypatch.setattr(teach_mod, "anthropic_key", lambda: None)
    _fake_harbor(monkeypatch, tmp_path, {"open": [1.0]})
    with pytest.raises(teach_mod.TeacherError, match="No Anthropic API key.*ask key.*ANTHROPIC_API_KEY.*modal:"):
        teach_mod.teach(state, ["open"], teach_mod.parse("claude"))


# ---------------------------------------------------------------- teacher on training tasks: traces kept


def test_teacher_passes_become_pi_training_traces_and_each_task_gets_its_solve_rate(state, key, monkeypatch, tmp_path):
    from opentrain.evals.sample import load_attempts
    from opentrain.recipes.data.sft import build_sft

    for i, tid in enumerate(["easy1", "hard1", "box1"], 1):
        _add(state, tid, day=i)
    seen: list = []
    _fake_harbor(monkeypatch, tmp_path, {"easy1": [1.0, 0.0], "hard1": [0.0, 0.0], "box1": [None, None]}, seen)
    r = teach_mod.teach(state, ["easy1", "hard1", "box1"], teach_mod.parse("claude"), k=2)
    # pi in each task's container, on Claude by its own provider, the key passed to Harbor only
    assert seen[0]["agent"] == "pi" and seen[0]["model"] == teach_mod.DEFAULT_CLAUDE and seen[0]["attempts"] == 2
    assert seen[0]["secrets_env"] == {"ANTHROPIC_API_KEY": "sk-ant-test-key"} and not seen[0].get("base_url")
    assert r["per_task"] == {"easy1": "1/2", "hard1": "0/2", "box1": "0/2 (2 ungraded)"}
    assert r["training"]["solved"] == 1 and r["training"]["unsolvable"] == ["hard1"]
    assert r["training"]["unknown"] == ["box1"] and r["training"]["traces_saved"] == 1
    assert r["cost_usd"] == 1.5
    meta = Store(state).get("hard1").meta["teacher"]
    assert (meta["solved"], meta["attempts"], meta["verdict"]) == (0, 2, "unsolvable")
    atts = [a for a in load_attempts(state) if a.passed]
    assert len(atts) == 1 and atts[0].task_id == "easy1" and atts[0].settings["verifier"]["passed"] is True
    assert atts[0].settings["teacher"] == teach_mod.DEFAULT_CLAUDE and atts[0].settings["scaffold"] == "pi"
    m = build_sft(atts, state)  # the SFT build takes it as a pi-scaffold row, with the task's own instruction
    row = json.loads(Path(m["file"]).read_text().splitlines()[0])
    assert m["examples"] == 1 and row["scaffold"] == "pi" and m["tasks"][0]["task_id"] == "easy1"
    assert row["messages"][1]["content"][0]["text"] == "do easy1"


# ---------------------------------------------------------------- eval candidates: graded, never kept


def test_eval_candidates_are_graded_but_no_trace_of_them_is_written(state, key, monkeypatch, tmp_path):
    from opentrain.data.eval_pick import pick

    for i, tid in enumerate(["c1", "c2", "c3"], 1):
        _add(state, tid, day=i)
    seen: list = []
    _fake_harbor(monkeypatch, tmp_path, {"c1": [0.0, 0.0], "c2": [1.0, 1.0], "c3": [0.0, 1.0]}, seen)
    cand = teach_mod.candidates(state, 2)
    assert set(cand) == {"c1", "c2", "c3"}  # the pick's own choice, with a margin
    r = teach_mod.teach(state, [], teach_mod.parse("claude"), eval_candidates=cand)
    assert seen[0]["sealed"] is True  # no line of their output reaches the log
    assert not seen[0]["work"].exists()  # their trajectories were deleted after grading
    assert not (state / "attempts").exists()  # nothing to train on, and still eligible for the eval
    assert r["candidates"]["unsolvable"] == ["c1"] and r["candidates"]["solved"] == 2
    # the fields the eval pick reads
    metas = {t: Store(state).get(t).meta for t in ("c1", "c2", "c3")}
    assert metas["c1"]["unsolvable"] is True and metas["c1"]["teacher_solved"] == "0/2"
    assert metas["c2"]["unsolvable"] is False and metas["c3"]["teacher_solved"] == "1/2"
    pick(state, 2)
    sealed = HeldoutStore(state).ids()
    assert sealed  # once sealed, the teacher never touches them again
    assert teach_mod.candidates(state, 2) == []
    with pytest.raises(teach_mod.TeacherError, match="sealed"):
        teach_mod.teach(state, [sealed[0]], teach_mod.parse("claude"))


def test_teach_tool_estimate_checks_candidates_and_teaches_the_rest(state, key, monkeypatch):
    from opentrain.kernel.tools import train

    for i in range(1, 7):
        _add(state, f"t{i}", day=i)
    _add(state, "done", day=7, meta={"teacher": {"model": teach_mod.DEFAULT_CLAUDE, "verdict": "solved"}})
    monkeypatch.setattr(train, "_where", lambda where, teacher: "docker")
    ctx = SimpleNamespace(project=SimpleNamespace(state=state), session_id="s")
    r = train.tasks_teach(ctx, eval_n=2, k=2, estimate=True)
    # the pick would seal the 3 newest (2, and a margin); "done" is already solved, so 2 are checked, never taught,
    # and the 4 older tasks are taught
    assert r["eval_candidates"] == 2 and r["training_tasks"] == 4 and r["attempts"] == 12
    assert r["estimate_usd"] > 0 and "Anthropic" in r["estimate"] and not (state / "attempts").exists()


def test_a_modal_teacher_is_pi_on_the_served_endpoint_with_its_context(state, monkeypatch, tmp_path):
    from opentrain.kernel.plugs import Endpoint

    _add(state, "open")
    seen: list = []
    _fake_harbor(monkeypatch, tmp_path, {"open": [1.0]}, seen)
    who = teach_mod.parse("modal:Qwen/Qwen3.5-4B")
    assert who.kind == "modal" and who.model == "Qwen/Qwen3.5-4B"
    teach_mod.teach(state, ["open"], who, k=1, endpoint=Endpoint("http://localhost:9/v1", "base"))
    assert seen[0]["base_url"] == "http://host.docker.internal:9/v1" and seen[0]["model"] == "base"
    assert seen[0]["api_key_env"] and seen[0]["agent_kwargs"].get("context_window")
    est = teach_mod.estimate(who, 10)
    assert est["usd"] > 0 and "Modal" in est["basis"]
    with pytest.raises(teach_mod.TeacherError, match="not one OpenTrain can run"):
        teach_mod.parse("gpt-something")


def test_a_generated_task_with_a_start_patch_is_taught_like_any_harbor_task(state, key, monkeypatch, tmp_path):
    _add(state, "gen1", start_patch="--- a/a.py\n+++ b/a.py\n@@ -1 +1 @@\n-x + 1\n+x - 1\n")
    seen: list = []
    _fake_harbor(monkeypatch, tmp_path, {"gen1": [1.0, 1.0]}, seen)
    r = teach_mod.teach(state, ["gen1"], teach_mod.parse("claude"))
    assert seen[0]["tasks"] == ["gen1"] and r["per_task"] == {"gen1": "2/2"}
    assert Store(state).get("gen1").meta["teacher_solved"] == "2/2" and r["training"]["traces_saved"] == 2


# ---------------------------------------------------------------- teacher on a Claude subscription: Claude Code


def _cc_session(edit: bool = True) -> list[dict]:
    """A Claude Code session log as Harbor saves it for a trial: the instruction, a Read, an Edit, a last word.
    Without ``edit`` it starts a subagent instead, which pi's tools cannot express."""
    def rec(kind: str, content, mid: str = "", **kw) -> dict:
        msg = {"role": kind, "content": content, **({"id": mid, "model": "claude-sonnet-5-5"} if mid else {})}
        return {"type": kind, "sessionId": "s1", "cwd": "/app", "timestamp": "2026-12-11T10:00:00Z", "message": msg,
                **kw}

    def use(i: str, name: str, args: dict) -> dict:
        return {"type": "tool_use", "id": i, "name": name, "input": args}

    def result(i: str, text: str) -> list[dict]:
        return [{"type": "tool_result", "tool_use_id": i, "content": text}]

    out = [rec("user", "do cc1"),
           rec("assistant", [{"type": "text", "text": "Looking."}, use("t1", "Read", {"file_path": "/app/a.py"})], "m1"),
           rec("user", result("t1", "def f(x):\n    return x - 1\n"))]
    if edit:
        out += [rec("assistant", [use("t2", "Edit", {"file_path": "/app/a.py", "old_string": "x - 1",
                                                     "new_string": "x + 1"})], "m2"),
                rec("user", result("t2", "The file /app/a.py has been updated."))]
    else:
        out += [rec("assistant", [use("t2", "Task", {"description": "fix", "prompt": "fix a.py"})], "m2"),
                rec("user", result("t2", "Done: fixed."))]
    return out + [rec("assistant", [{"type": "text", "text": "Fixed the sign."}], "m3")]


def _fake_claude_code(monkeypatch, outcomes: dict[str, list], seen: list) -> None:
    """harbor.run for Claude Code: per task, each attempt is (reward, how it ended): "ok" writes a session log,
    "task" one that used a subagent, "limit" ends at the plan's usage limit (Claude Code's own result event)."""
    def run(folders, *, work, attempts, **kw):
        seen.append({"tasks": [Path(f).name for f in folders], "attempts": attempts, **kw})
        trials = []
        for f in folders:
            tid = Path(f).name
            for i, (reward, how) in enumerate(outcomes[tid][:attempts]):
                d = work / f"job{len(seen)}" / "trials" / f"{tid}__{i}"
                logs = d / "agent" / "sessions" / "projects" / "-app"
                logs.mkdir(parents=True)
                (d / "agent" / "sessions" / ".credentials.json").write_text("{}")
                if how == "limit":
                    (d / "agent" / "claude-code.txt").write_text(json.dumps(
                        {"type": "result", "subtype": "success", "is_error": True,
                         "result": "Claude AI usage limit reached|1765450800"}) + "\n")
                else:
                    (logs / "6f1c.jsonl").write_text("\n".join(json.dumps(r) for r in _cc_session(how == "ok")))
                trials.append(harbor.Trial(tid, reward, 60.0, trial_dir=d, tokens_in=5000, tokens_out=300,
                                           cost_usd=0.4))
        return harbor.Run(trials=trials)

    monkeypatch.setattr(harbor, "run", run)


@pytest.fixture
def token(monkeypatch):
    monkeypatch.setattr(teach_mod, "anthropic_key", lambda: None)
    monkeypatch.setattr(teach_mod, "subscription_token", lambda: "sk-ant-oat01-test-token")


def test_auto_picks_the_api_key_then_the_subscription_then_says_how_to_set_either(monkeypatch):
    monkeypatch.setattr(teach_mod, "anthropic_key", lambda: "sk-ant-key")
    monkeypatch.setattr(teach_mod, "subscription_token", lambda: "tok")
    assert teach_mod.parse(None) == teach_mod.Teacher("anthropic", teach_mod.DEFAULT_CLAUDE)
    monkeypatch.setattr(teach_mod, "anthropic_key", lambda: None)
    assert teach_mod.parse("auto") == teach_mod.Teacher("claude-code", "claude-code")
    monkeypatch.setattr(teach_mod, "subscription_token", lambda: None)
    with pytest.raises(teach_mod.NoTeacher, match="service anthropic.*claude setup-token.*claude_subscription.*modal:"):
        teach_mod.parse("auto")
    assert teach_mod.parse("claude-code:claude-opus-5-5").model == "claude-code:claude-opus-5-5"


def test_claude_code_passes_become_pi_rows_on_the_subscription_token(state, token, monkeypatch):
    from opentrain.evals.sample import load_attempts
    from opentrain.recipes.data.diagnostics import verified_edit
    from opentrain.recipes.data.sft import build_sft

    for i, tid in enumerate(["cc1", "cc2"], 1):
        _add(state, tid, day=i)
    seen: list = []
    _fake_claude_code(monkeypatch, {"cc1": [(1.0, "ok"), (0.0, "ok")], "cc2": [(1.0, "task"), (0.0, "ok")]}, seen)
    r = teach_mod.teach(state, ["cc1", "cc2"], teach_mod.parse("claude-code"), k=2)
    # Harbor's claude-code agent, on the token only (forced over any API key), at most 3 at a time
    assert seen[0]["agent"] == "claude-code" and seen[0]["model"] is None and seen[0]["concurrent"] <= 3
    assert seen[0]["secrets_env"] == {"CLAUDE_CODE_OAUTH_TOKEN": "sk-ant-oat01-test-token", "CLAUDE_FORCE_OAUTH": "1"}
    assert "Task" in seen[0]["agent_kwargs"]["disallowed_tools"]
    assert r["per_task"] == {"cc1": "1/2", "cc2": "1/2"} and r["training"]["traces_saved"] == 1
    assert list(r["training"]["passes_not_translated"]) == ["a step cannot be written in pi's tools: uses Task "
                                                            "(task), which the trained model will not have"]
    assert r["cost_usd"] == 0 and "no API charge" in r["cost_source"] and "$1.60" in r["cost_source"]
    assert not list(state.rglob(".credentials.json"))  # the login never stays in the job folder
    passes = [a for a in load_attempts(state) if a.passed]
    good = next(a for a in passes if a.messages)
    names = [c["function"]["name"] for m in good.messages for c in m.get("tool_calls") or []]
    assert names == ["read", "edit"] and good.settings["agent"] == "claude-code"  # Read/Edit as pi's own tools
    assert json.loads(good.messages[2]["tool_calls"][0]["function"]["arguments"])["path"] == "a.py"
    assert next(a for a in passes if not a.messages).settings["not_trainable"].startswith("a step cannot")
    m = build_sft(passes, state)  # run build takes it like any teacher pass: a verified pi row from attempts
    row = json.loads(Path(m["file"]).read_text().splitlines()[0])
    assert m["examples"] == 1 and row["scaffold"] == "pi" and row["messages"][1]["content"][0]["text"] == "do cc1"
    assert verified_edit(row)  # counts as a verified edit in the build diagnostics


def test_a_plan_limit_stops_new_attempts_and_says_how_many_were_done(state, token, monkeypatch):
    ids = [f"t{i}" for i in range(1, 8)]
    for i, tid in enumerate(ids, 1):
        _add(state, tid, day=i)
    seen: list = []
    outcomes = {t: [(1.0, "ok")] for t in ids[:3]}
    outcomes |= {"t4": [(1.0, "ok")], "t5": [(0.0, "limit")], "t6": [(0.0, "limit")], "t7": [(1.0, "ok")]}
    _fake_claude_code(monkeypatch, outcomes, seen)
    r = teach_mod.teach(state, ids, teach_mod.parse("claude-code"), k=1)
    assert [s["tasks"] for s in seen] == [ids[:3], ids[3:6]]  # the third batch never started
    assert r["plan_limit"].startswith("plan limit reached: 4 of 7 tasks done; run `tasks teach` again after the limit")
    assert r["ended"]["plan_limit"] == 2 and set(r["per_task"]) == {"t1", "t2", "t3", "t4"}
    # the limit says nothing about a task: t5-t7 stay undecided, so the next run teaches them
    assert all("teacher" not in Store(state).get(t).meta for t in ("t5", "t6", "t7"))
    who = teach_mod.parse("claude-code")
    assert teach_mod.checked(state, "t4", who) and not teach_mod.checked(state, "t5", who)


def test_a_limit_is_read_from_claude_codes_result_not_from_its_replies(tmp_path):
    d = tmp_path / "trial"
    (d / "agent").mkdir(parents=True)
    log = d / "agent" / "claude-code.txt"
    tr = harbor.Trial("t", 0.0, trial_dir=d)
    log.write_text(json.dumps({"type": "assistant", "message": {"content": [
        {"type": "text", "text": "The client retries on 429 and on rate limit errors."}]}}) + "\n"
        + json.dumps({"type": "result", "subtype": "success", "is_error": False, "result": "Done."}) + "\n")
    assert not teach_mod.plan_limited(tr)
    log.write_text(json.dumps({"type": "result", "is_error": True, "result": "5-hour limit reached ∙ resets 3pm"}))
    assert teach_mod.plan_limited(tr)
    assert teach_mod.plan_limited(harbor.Trial("t", None, error="x", error_type="ApiUsageLimitError"))
    assert not teach_mod.plan_limited(harbor.Trial("t", 1.0))


def test_with_only_a_subscription_the_teach_estimate_is_claude_code_at_no_charge(state, token, monkeypatch):
    from opentrain.kernel.tools import train

    for i in range(1, 5):
        _add(state, f"t{i}", day=i)
    monkeypatch.setattr(train, "_where", lambda where, teacher: "docker")
    ctx = SimpleNamespace(project=SimpleNamespace(state=state), session_id="s")
    r = train.tasks_teach(ctx, eval_n=0, k=2, estimate=True)  # auto: no key, a token -> Claude Code
    assert r["teacher"] == "claude-code" and r["estimate_usd"] == 0
    assert "uses your Claude plan's usage limits, no API charge" in r["estimate"]


def test_with_no_key_and_no_token_the_estimate_prices_both_and_says_how_to_set_them(state, monkeypatch):
    from opentrain.kernel.tool import ToolError
    from opentrain.kernel.tools import train

    monkeypatch.setattr(teach_mod, "anthropic_key", lambda: None)
    monkeypatch.setattr(teach_mod, "subscription_token", lambda: None)
    _add(state, "t1")
    monkeypatch.setattr(train, "_where", lambda where, teacher: "docker")
    ctx = SimpleNamespace(project=SimpleNamespace(state=state), session_id="s")
    r = train.tasks_teach(ctx, eval_n=0, estimate=True)
    assert r["teacher"] is None and "Anthropic API key" in r["estimate"] and "no API charge" in r["estimate"]
    assert "claude setup-token" in r["next"]
    with pytest.raises(ToolError, match="No teacher can run yet"):
        train.tasks_teach(ctx, eval_n=0)


# ---------------------------------------------------------------- the price: sized to the tasks, then measured


def test_the_estimate_scales_with_the_tasks_agent_time_then_uses_what_was_measured(state, key, monkeypatch, tmp_path):
    who = teach_mod.parse("claude")
    mined = teach_mod.estimate(who, 10, seconds=900)
    short = teach_mod.estimate(who, 10, seconds=300)
    assert short["usd"] == pytest.approx(mined["usd"] / 3, rel=0.02) and "5 min tasks" in short["basis"]
    assert teach_mod.estimate(teach_mod.parse("claude-code"), 10)["usd"] == 0
    _add(state, "easy1")
    _fake_harbor(monkeypatch, tmp_path, {"easy1": [1.0, 0.0]})
    teach_mod.teach(state, ["easy1"], who, k=2)  # pi reported $0.25 per attempt
    est = teach_mod.estimate(who, 10, seconds=teach_mod.agent_seconds(state, ["easy1"]), state=state)
    assert est["usd"] == pytest.approx(2.5) and "measured, the average of 2 earlier attempts" in est["basis"]
    half = teach_mod.estimate(who, 10, seconds=teach_mod.agent_seconds(state, ["easy1"]) / 2, state=state)
    assert half["usd"] == pytest.approx(1.25) and "scaled to" in half["basis"]


def test_a_claude_code_teacher_is_never_priced_or_run_as_the_api():
    """`claude-code/<model>` (a slash, as an agent may write it) is Claude Code on the subscription, like `claude-code:`."""
    for spec in ("claude-code", "claude-code:claude-sonnet-5-5", "claude-code/claude-sonnet-5-5"):
        t = teach_mod.parse(spec)
        assert t.kind == "claude-code", spec
        assert not t.model.startswith("anthropic/")
    assert teach_mod.parse("claude-sonnet-5-5").kind == "anthropic"
