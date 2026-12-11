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
         start_patch: str = "", repo: str = "/nowhere/repo", base: str = "a", ref: str = "b",
         test_command: str = "pytest", test_files: tuple[str, ...] = (), instruction: str = "") -> None:
    folder = state / "build" / tid
    (folder / "environment").mkdir(parents=True)
    t = Task(task_id=tid, instruction=instruction or f"do {tid}", repo=repo, base_commit=base, reference_commit=ref,
             test_command=test_command, test_files=test_files, created_at=f"2026-11-{day:02d}T00:00:00+00:00",
             instruction_source="commit", start_patch=start_patch)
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
    monkeypatch.setattr(teach_mod, "claude_cli", lambda: None)  # a key and no Claude Code here: Claude via pi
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
    monkeypatch.setattr(teach_mod, "claude_cli", lambda: None)  # a token and no Claude Code here: claude-code
    monkeypatch.setattr(teach_mod, "anthropic_key", lambda: None)
    monkeypatch.setattr(teach_mod, "subscription_token", lambda: "sk-ant-oat01-test-token")


def test_auto_picks_the_api_key_then_the_subscription_then_says_how_to_set_either(monkeypatch):
    monkeypatch.setattr(teach_mod, "claude_cli", lambda: None)
    monkeypatch.setattr(teach_mod, "anthropic_key", lambda: "sk-ant-key")
    monkeypatch.setattr(teach_mod, "subscription_token", lambda: "tok")
    assert teach_mod.parse(None) == teach_mod.Teacher("anthropic", teach_mod.DEFAULT_CLAUDE)
    monkeypatch.setattr(teach_mod, "anthropic_key", lambda: None)
    assert teach_mod.parse("auto") == teach_mod.Teacher("claude-code", "claude-code")
    monkeypatch.setattr(teach_mod, "subscription_token", lambda: None)
    with pytest.raises(teach_mod.NoTeacher, match="service anthropic.*claude setup-token.*claude_subscription.*modal:"):
        teach_mod.parse("auto")
    assert teach_mod.parse("claude-code:claude-opus-5-5").model == "claude-code:claude-opus-5-5"


def test_auto_prefers_the_local_claude_code_over_a_key_or_a_token(monkeypatch):
    """Hack Hour fast: on Dec 11 the token's Docker teacher took 4.6 min a task, the local one about 25 s."""
    monkeypatch.setattr(teach_mod, "claude_cli", lambda: "/usr/local/bin/claude")
    monkeypatch.setattr(teach_mod, "anthropic_key", lambda: "sk-ant-key")
    monkeypatch.setattr(teach_mod, "subscription_token", lambda: "tok")
    assert teach_mod.parse("auto").kind == "claude-local"
    assert teach_mod.parse("claude-code").kind == "claude-code"  # asked for by name, still the container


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
    monkeypatch.setattr(teach_mod, "claude_cli", lambda: None)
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


def test_a_claude_code_teacher_is_never_priced_or_run_as_the_api(monkeypatch):
    """`claude-code/<model>` (a slash, as an agent may write it) is Claude Code on the subscription, like `claude-code:`."""
    monkeypatch.setattr(teach_mod, "claude_cli", lambda: None)
    for spec in ("claude-code", "claude-code:claude-sonnet-5-5", "claude-code/claude-sonnet-5-5"):
        t = teach_mod.parse(spec)
        assert t.kind == "claude-code", spec
        assert not t.model.startswith("anthropic/")
    assert teach_mod.parse("claude-sonnet-5-5").kind == "anthropic"


# ---------------------------------------------------------------- teacher: the person's own Claude Code, here

FAKE_CLAUDE = r'''#!/usr/bin/env python3
"""A stand-in for `claude -p ... --output-format stream-json`: logs how it was run, keeps a session file as Claude
Code would, then fixes calc.py ("fix"), does nothing ("nofix") or stops at the plan's limit (prompt says LIMIT)."""
import json, os, re, sys
args = sys.argv[1:]
prompt = args[args.index("-p") + 1]
sid = args[args.index("--session-id") + 1]
cwd = os.getcwd()
with open(os.environ["FAKE_CLAUDE_LOG"], "a") as f:
    f.write(json.dumps({"cwd": cwd, "args": args, "api_key": "ANTHROPIC_API_KEY" in os.environ,
                        "stdin": sys.stdin.read()}) + "\n")
proj = os.path.join(os.environ["CLAUDE_CONFIG_DIR"], "projects", re.sub(r"[^A-Za-z0-9]", "-", cwd))
os.makedirs(proj, exist_ok=True)
open(os.path.join(proj, sid + ".jsonl"), "w").write("{}\n")
def say(e):
    print(json.dumps(e), flush=True)
say({"type": "system", "subtype": "init", "session_id": sid, "cwd": cwd})
if "SLOW" in prompt:
    import time
    time.sleep(60)
if "LIMIT" in prompt:
    say({"type": "result", "subtype": "success", "is_error": True, "result": "Claude AI usage limit reached|1765450800",
         "session_id": sid})
    sys.exit(1)
path = os.path.join(cwd, "calc.py")
def use(i, name, inp):
    return {"type": "assistant", "session_id": sid, "message": {"id": "m" + i, "role": "assistant",
            "model": "claude-sonnet-5-5", "content": [{"type": "tool_use", "id": "t" + i, "name": name, "input": inp}]}}
def res(i, text):
    return {"type": "user", "session_id": sid, "message": {"role": "user", "content": [
        {"type": "tool_result", "tool_use_id": "t" + i, "content": text}]}}
say(use("1", "Read", {"file_path": path}))
say(res("1", open(path).read()))
if os.environ.get("FAKE_CLAUDE_MODE") != "nofix":
    fixed = open(path).read().replace("a - b", "a + b")
    open(path, "w").write(fixed)
    say(use("2", "Edit", {"file_path": path, "old_string": "a - b", "new_string": "a + b"}))
    say(res("2", "The file " + path + " has been updated."))
say({"type": "assistant", "session_id": sid, "message": {"id": "m3", "role": "assistant", "model": "claude-sonnet-5-5",
     "content": [{"type": "text", "text": "Fixed add."}]}})
say({"type": "result", "subtype": "success", "is_error": False, "result": "Fixed add.", "session_id": sid,
     "total_cost_usd": 0.12, "usage": {"input_tokens": 10, "cache_read_input_tokens": 900, "output_tokens": 40}})
'''


def _git(repo: Path, *args: str) -> str:
    import subprocess

    return subprocess.run(["git", "-C", str(repo), "-c", "user.name=t", "-c", "user.email=t@t", "-c",
                           "commit.gpgsign=false", *args], capture_output=True, text=True, check=True).stdout.strip()


@pytest.fixture
def local_claude(tmp_path, monkeypatch):
    """No key and no token, a fake `claude` on PATH, its config folder and the teacher's temp root in tmp_path, and
    a tiny repo whose add() subtracts: base (the bug) and reference (the fix) commits."""
    import os
    import stat

    monkeypatch.setattr(teach_mod, "anthropic_key", lambda: None)
    monkeypatch.setattr(teach_mod, "subscription_token", lambda: None)
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    fake = bin_dir / "claude"
    fake.write_text(FAKE_CLAUDE)
    fake.chmod(fake.stat().st_mode | stat.S_IEXEC)
    monkeypatch.setenv("PATH", f"{bin_dir}{os.pathsep}{os.environ['PATH']}")
    monkeypatch.setenv("CLAUDE_CONFIG_DIR", str(tmp_path / "claude-home"))
    monkeypatch.setenv("FAKE_CLAUDE_LOG", str(tmp_path / "claude-calls.jsonl"))
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-not-for-claude-local")  # must not reach the local Claude Code
    root = tmp_path.resolve() / "tmp" / teach_mod.TEACHER_DIR
    monkeypatch.setattr(teach_mod, "teacher_root", lambda: root)
    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "calc.py").write_text("def add(a, b):\n    return a - b\n")
    (repo / "test_calc.py").write_text("from calc import add\nassert add(2, 3) == 5\n")
    _git(repo, "init", "-q", "-b", "main")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", "bug")
    base = _git(repo, "rev-parse", "HEAD")
    (repo / "calc.py").write_text("def add(a, b):\n    return a + b\n")
    _git(repo, "commit", "-qam", "fix")
    task = {"repo": str(repo), "base": base, "ref": _git(repo, "rev-parse", "HEAD"),
            "test_command": "python3 test_calc.py", "test_files": ("test_calc.py",)}
    calls = lambda: [json.loads(x) for x in (tmp_path / "claude-calls.jsonl").read_text().splitlines()] \
        if (tmp_path / "claude-calls.jsonl").exists() else []  # noqa: E731
    return SimpleNamespace(task=task, root=root, calls=calls, home=tmp_path / "claude-home")


def test_with_only_claude_code_installed_auto_is_the_local_claude_code_with_nothing_to_ask(state, local_claude):
    from opentrain.kernel.tools import train

    assert teach_mod.parse("auto") == teach_mod.Teacher("claude-local", "claude-local:sonnet")  # the model shows
    # asked for Claude Code with a model but no token stored: the same model on the person's own login
    assert teach_mod.parse("claude-code:opus") == teach_mod.Teacher("claude-local", "claude-local:opus")
    assert teach_mod.parse("claude-code") == teach_mod.Teacher("claude-local", "claude-local:sonnet")
    assert teach_mod.parse("claude-local:claude-opus-5-5").model == "claude-local:claude-opus-5-5"
    assert teach_mod.parse("claude-local/claude-opus-5-5") == teach_mod.parse("claude-local:claude-opus-5-5")
    for i in range(1, 3):
        _add(state, f"t{i}", day=i, **local_claude.task)
    ctx = SimpleNamespace(project=SimpleNamespace(state=state), session_id="s")
    r = train.tasks_teach(ctx, eval_n=0, k=2, estimate=True)  # no Docker check: it runs on this machine
    assert r["teacher"] == "claude-local:sonnet" and r["where"] == "local" and r["estimate_usd"] == 0
    assert "your own Claude Code on this machine" in r["estimate"] and "no API charge" in r["estimate"]


def test_a_local_claude_code_attempt_is_graded_by_the_tasks_tests_and_a_pass_becomes_a_pi_row(state, local_claude,
                                                                                                monkeypatch):
    from opentrain.evals.sample import load_attempts
    from opentrain.recipes.data.diagnostics import verified_edit
    from opentrain.recipes.data.sft import build_sft

    _add(state, "fix1", day=1, instruction="add() subtracts; make it add", **local_claude.task)
    _add(state, "nofix1", day=2, instruction="add() subtracts; make it add (nofix)", **local_claude.task)
    monkeypatch.setenv("FAKE_CLAUDE_MODE", "fix")
    r = teach_mod.teach(state, ["fix1"], teach_mod.parse("auto"), k=2)
    monkeypatch.setenv("FAKE_CLAUDE_MODE", "nofix")
    r2 = teach_mod.teach(state, ["nofix1"], teach_mod.parse("claude-local"), k=1)
    calls = local_claude.calls()
    assert len(calls) == 3
    for c in calls:  # in a fresh folder under the teacher's root, as a claude -p with pi's tools only
        assert teach_mod.under_teacher_root(c["cwd"]) and c["cwd"].startswith(str(local_claude.root))
        a = c["args"]
        assert a[:2] == ["-p", a[1]] and a[a.index("--model") + 1] == "sonnet"
        assert a[a.index("--permission-mode") + 1] == "bypassPermissions" and "--no-session-persistence" in a
        assert a[a.index("--tools") + 1] == "Read,Edit,Write,Bash,Glob,Grep" and "--strict-mcp-config" in a
        assert {"Task", "Agent", "WebFetch", "WebSearch", "TodoWrite"} <= set(a[a.index("--disallowedTools") + 1]
                                                                              .split(","))
        assert "Edit or Write tool" in a[a.index("--append-system-prompt") + 1]  # passes it can train on
        assert not c["api_key"] and c["stdin"] == ""  # the plan, never the API key; stdin closed
    assert len({c["cwd"] for c in calls}) == 3 and not any(Path(c["cwd"]).exists() for c in calls)
    projects = local_claude.home / "projects"  # Claude Code's record of these runs is gone
    assert projects.is_dir() and not list(projects.iterdir())
    assert r["per_task"] == {"fix1": "2/2"} and r["training"]["traces_saved"] == 2
    assert r2["per_task"] == {"nofix1": "0/1"} and Store(state).get("nofix1").meta["unsolvable"] is True
    assert r["cost_usd"] == 0 and "no API charge" in r["cost_source"] and "$0.24" in r["cost_source"]
    assert r["tokens"] == {"in": 1820, "out": 80}
    passes = [a for a in load_attempts(state) if a.passed]
    assert len(passes) == 2 and all(a.settings["where"] == "local" and a.end_reason == "finished" for a in passes)
    names = [c["function"]["name"] for m in passes[0].messages for c in m.get("tool_calls") or []]
    assert names == ["read", "edit"]
    assert json.loads(passes[0].messages[2]["tool_calls"][0]["function"]["arguments"])["path"] == "calc.py"
    m = build_sft(passes, state)
    row = json.loads(Path(m["file"]).read_text().splitlines()[0])
    assert row["scaffold"] == "pi" and row["messages"][1]["content"][0]["text"] == "add() subtracts; make it add"
    assert verified_edit(row)


def test_the_local_claude_code_never_runs_on_a_sealed_task(state, local_claude):
    _add(state, "open1", **local_claude.task)
    _add(state, "sealed1", sealed=True, **local_claude.task)
    with pytest.raises(teach_mod.TeacherError, match="refusing to run the teacher on sealed tasks"):
        teach_mod.teach(state, ["open1", "sealed1"], teach_mod.parse("claude-local"), k=1)
    assert local_claude.calls() == []


def test_the_local_claude_codes_plan_limit_stops_new_attempts(state, local_claude):
    ids = ["t1", "t2", "t3", "t4"]
    for i, tid in enumerate(ids, 1):
        _add(state, tid, day=i, instruction="fix add" + (" LIMIT" if tid == "t2" else ""), **local_claude.task)
    r = teach_mod.teach(state, ids, teach_mod.parse("claude-local"), k=1, concurrent=1)
    assert len(local_claude.calls()) == 2  # t3 and t4 never started
    assert r["plan_limit"].startswith("plan limit reached: 1 of 4 tasks done")
    assert r["ended"]["plan_limit"] == 1 and r["per_task"] == {"t1": "1/1"}
    assert all("teacher" not in Store(state).get(t).meta for t in ("t2", "t3", "t4"))


def test_stopping_the_local_teacher_ends_its_running_attempts_at_once(state, local_claude):
    """2026-12-11: stopped teacher jobs sat on "Stopping..." for minutes while their attempts ran on. A stop now
    kills the running Claude Code attempts, starts no new one, and counts nothing against the tasks."""
    import threading
    import time

    ids = ["s1", "s2", "s3", "s4"]
    for i, tid in enumerate(ids, 1):
        _add(state, tid, day=i, instruction="fix add SLOW", **local_claude.task)
    stop = threading.Event()
    threading.Timer(1.5, stop.set).start()
    t0 = time.monotonic()
    r = teach_mod.teach(state, ids, teach_mod.parse("claude-local"), k=1, concurrent=2, cancelled=stop.is_set)
    assert time.monotonic() - t0 < 15  # not the 60 s each attempt would take
    assert len(local_claude.calls()) == 2  # only the two that were running; s3 and s4 never started
    assert r["per_task"] == {} and all("teacher" not in Store(state).get(t).meta for t in ids)


def test_traces_import_skips_a_session_run_in_the_teachers_folder(monkeypatch, tmp_path):
    from opentrain.data.traces import Step, Trace
    from opentrain.evals.tracks import is_opentrain

    root = tmp_path / "ot-teacher"
    monkeypatch.setattr(teach_mod, "teacher_root", lambda: root)

    def trace(cwd: str) -> Trace:
        return Trace(trace_id="s", agent="claude-code", path="x", cwd=cwd, started_at=None, ended_at=None,
                     steps=[Step("user", "fix the parser")])

    assert is_opentrain(trace(str(root / "ot-t1-abc" / "repo")))
    assert not is_opentrain(trace(str(tmp_path / "work" / "ot-teacher-notes")))


def test_claude_codes_batches_show_as_one_live_list_and_count_as_they_finish(state, token, monkeypatch):
    import time

    from opentrain.kernel import experiments as ex
    from opentrain.kernel.progress import event, observing

    ids = [f"t{i}" for i in range(1, 8)]
    for i, tid in enumerate(ids, 1):
        _add(state, tid, day=i)
    seen: list = []
    _fake_claude_code(monkeypatch, {t: [(1.0 if t != "t5" else 0.0, "ok")] for t in ids}, seen)
    fake = harbor.run
    sizes: list = []

    def run(folders, **kw):  # as harbor.run reports: its own begin and settled around each batch
        names = [Path(f).name for f in folders]
        event({"event": "begin", "tasks": names, "n": kw["attempts"], "sealed": kw.get("sealed", False)})
        sizes.append(len(observer.data["attempts"]))
        res = fake(folders, **kw)
        for tr in res.trials:
            event({"event": "end", "id": tr.task_id, "task": tr.task_id, "at": time.time(), "reward": tr.reward})
        event({"event": "settled"})
        return res

    monkeypatch.setattr(harbor, "run", run)
    observer, counted = ex.Observer(lambda exp: None), []
    with observing(observer):
        teach_mod.teach(state, ids, teach_mod.parse("claude-code"), k=1, progress=lambda *a: counted.append(a))
    assert sizes == [7, 7, 7]  # every batch fills the one list of all seven tasks
    c = ex.counts(observer.data)
    assert (c["passed"], c["failed"], c["queued"], c["unreported"]) == (6, 1, 0, 0)
    assert counted == [(3, 3), (6, 5), (7, 6)]  # the job's counter moves after each batch


def test_the_local_teacher_fills_the_live_list_and_the_counter_as_each_attempt_ends(state, local_claude,
                                                                                    monkeypatch):
    from opentrain.kernel import experiments as ex
    from opentrain.kernel.progress import observing

    for i in (1, 2):
        _add(state, f"fix{i}", day=i, instruction=f"add() subtracts; make it add ({i})", **local_claude.task)
    monkeypatch.setenv("FAKE_CLAUDE_MODE", "fix")
    observer, counted, seen = ex.Observer(lambda e: None), [], []
    real = ex.Observer.__call__

    def watch(self, event):  # every task listed before the first attempt ends
        if event.get("event") == "end" and self.data:
            seen.append(len(self.data["attempts"]))
        real(self, event)

    monkeypatch.setattr(ex.Observer, "__call__", watch)
    with observing(observer):
        teach_mod.teach(state, ["fix1", "fix2"], teach_mod.parse("claude-local"), k=1,
                        progress=lambda *a: counted.append(a))
    assert seen and all(n == 2 for n in seen)
    c = ex.counts(observer.data)
    assert (c["passed"], c["queued"], c["unreported"]) == (2, 0, 0) and "ended" in observer.data
    assert sorted(counted) == [(1, 1), (2, 2)]


def test_the_local_teacher_runs_with_the_tasks_own_venv_like_its_container(tmp_path):
    """On this machine `python` may not exist and pytest lives only in the task's venv: the local teacher gets
    the venv first on PATH and a `python`, so its passes hold no steps spent on this machine's setup."""
    import os
    import subprocess
    import sys

    from opentrain.data.teacher import _task_env

    ws = tmp_path / "ws"
    sub = ws / "api" / ".venv" / "bin"
    sub.mkdir(parents=True)
    (sub / "python").symlink_to(sys.executable)
    env = _task_env({"PATH": "/usr/bin:/bin"}, ws, tmp_path / "shims")
    assert env["PATH"].split(os.pathsep)[:2] == [str(tmp_path / "shims"), str(sub)]
    assert env["VIRTUAL_ENV"] == str(ws / "api" / ".venv")
    out = subprocess.run(["python", "-c", "print('ok')"], env=env, capture_output=True, text=True)
    assert out.stdout.strip() == "ok"
    assert _task_env({"PATH": "/usr/bin"}, tmp_path / "none", tmp_path / "s2") == {"PATH": "/usr/bin"}
