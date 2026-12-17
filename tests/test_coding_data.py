"""Coding work as data: traces to training examples, moments, history tasks, the model catalog, logins
found on disk, and keeping held-out work out of training."""

from __future__ import annotations

import json
import subprocess
from datetime import UTC, datetime
from pathlib import Path

import pytest

from opentrain.data.history import candidates, strip_leaks
from opentrain.data.traces import Step, ToolUse, Trace
from opentrain.data.traces.signals import moments
from opentrain.kernel.state import state_dir
from opentrain.recipes import models
from opentrain.recipes.data.traces_sft import Skip, examples, patch_calls, translate

T0 = datetime(2026, 11, 20, 10, 0, tzinfo=UTC)


def tu(kind: str, name: str, output: str = "", **args) -> ToolUse:
    return ToolUse(id=f"t{abs(hash((kind, name, str(args)))) % 10**6}", name=name, kind=kind, args=args, output=output)


def trace(*steps: Step, cwd: str = "/repo") -> Trace:
    return Trace(trace_id="tr1", agent="claude-code", path="/x.jsonl", cwd=cwd, started_at=T0, ended_at=T0,
                 steps=list(steps))


# ---------------------------------------------------------------- traces as examples


def test_a_request_becomes_one_example_in_pis_own_format():
    t = trace(
        Step("user", "fix the pager"),
        Step("agent", "", [tu("read", "Read", "     1\tdef page(n): return range(n+1)", path="/repo/pager.py")]),
        Step("agent", "", [tu("edit", "Edit", "ok", path="/repo/pager.py", old="n+1", new="n")]),
        Step("agent", "", [tu("shell", "Bash", "1 passed", command="pytest -q")]),
        Step("agent", "Fixed the off-by-one."),
    )
    good, skipped = examples(t)
    assert not skipped and len(good) == 1
    ex = good[0]
    msgs = ex["messages"]
    assert ex["scaffold"] == "pi" and [x["function"]["name"] for x in ex["tools"]] == ["read", "bash", "edit", "write"]
    assert "running inside pi" in msgs[0]["content"] and "<cwd>\n/app\n</cwd>" in msgs[0]["content"]
    assert msgs[1] == {"role": "user", "content": [{"type": "text", "text": "fix the pager"}]}
    calls = [m["tool_calls"][0]["function"] for m in msgs if m.get("tool_calls")]
    assert [c["name"] for c in calls] == ["read", "edit", "bash"]
    assert calls[0]["arguments"] == '{"path":"pager.py"}'  # relative to the repo, pi's compact JSON
    assert json.loads(calls[1]["arguments"]) == {"path": "pager.py", "edits": [{"oldText": "n+1", "newText": "n"}]}
    tool_out = [m["content"] for m in msgs if m["role"] == "tool"]
    assert tool_out[1] == "Successfully replaced 1 block(s) in pager.py." and tool_out[2] == "1 passed\n"
    assert msgs[-1] == {"role": "assistant", "content": "Fixed the off-by-one."}  # pi ends with a plain reply
    assert ex["meta"]["trace"] == "tr1"


def test_the_direct_runtime_format_is_still_available():
    t = trace(Step("user", "fix the pager"),
              Step("agent", "", [tu("edit", "Edit", "ok", path="/repo/pager.py", old="n+1", new="n")]),
              Step("agent", "", [ToolUse(id="b1", name="Bash", kind="shell", args={"command": "pytest -q"},
                                         output="boom", exit_code=1)]),
              Step("agent", "Fixed."))
    (ex,), _ = examples(t, scaffold="opentrain")
    calls = [m["tool_calls"][0]["function"] for m in ex["messages"] if m.get("tool_calls")]
    assert [c["name"] for c in calls] == ["edit_file", "bash", "finish"]
    assert [m["content"] for m in ex["messages"] if m["role"] == "tool"][1].startswith("exit code 1\n")


def test_requests_without_code_changes_or_with_tools_the_model_lacks_are_left_out_with_a_reason():
    t = trace(
        Step("user", "what does this repo do?"),
        Step("agent", "", [tu("read", "Read", "x", path="/repo/README.md")]),
        Step("user", "now have a helper agent patch it"),
        Step("agent", "", [tu("task", "Agent", "done", prompt="x")]),  # a subagent whose log is missing
        Step("agent", "", [tu("edit", "Edit", "ok", path="/repo/a.py", old="a", new="b")]),
    )
    good, skipped = examples(t)
    assert good == []
    reasons = {s["reason"] for s in skipped}
    assert "changed no code" in reasons
    assert any("Agent" in r for r in reasons)


def test_files_outside_the_repo_cannot_be_learned_from():
    with pytest.raises(Skip):
        translate(tu("write", "Write", "", path="/etc/hosts", content="x"), "/repo")


def test_apply_patch_becomes_the_edits_it_makes():
    patch = """*** Begin Patch
*** Update File: src/a.py
@@ def f():
 def f():
-    return 1
+    return 2
*** Add File: src/b.py
+print('hi')
*** Delete File: old.py
*** End Patch"""
    calls = patch_calls(patch)
    assert calls[0] == ("edit_file", {"path": "src/a.py", "old_string": "def f():\n    return 1",
                                      "new_string": "def f():\n    return 2"})
    assert calls[1] == ("write_file", {"path": "src/b.py", "content": "print('hi')\n"})
    assert calls[2][0] == "bash" and "rm old.py" in calls[2][1]["command"]


def test_searches_become_the_rg_command_that_finds_the_same_thing():
    (name, args, _), = translate(tu("search", "Grep", "a.py:1:x", pattern="def page", path="src"), "/repo")
    assert name == "bash" and args["command"] == "rg -n 'def page' src"
    (name, args, _), = translate(tu("search", "Glob", "a.py", pattern="**/*.py"), "/repo")
    assert args["command"] == "rg --files . -g '**/*.py'"


# ---------------------------------------------------------------- moments


def test_moments_point_at_corrections_interruptions_and_failing_checks():
    fail = ToolUse(id="f", name="Bash", kind="shell", args={"command": "pytest -q"}, output="1 failed", exit_code=1)
    t = trace(
        Step("user", "add retries to the client"),
        Step("agent", "", [fail]), Step("agent", "", [fail]), Step("agent", "", [fail]),
        Step("user", "no, use the backoff helper we already have instead"),
        Step("agent", "", [tu("edit", "Edit", "ok", path="/repo/c.py", old="a", new="b")]),
        Step("user", "[Request interrupted by user]"),
    )
    kinds = {(m.kind, m.request) for m in moments(t)}
    assert ("failing_check", 0) in kinds
    assert ("pushback", 0) in kinds
    assert ("interrupted", 1) in kinds


def test_a_follow_up_request_is_not_a_correction():
    """"Great, now use Postgres instead of SQLite" asks for more work; read as pushback it dropped a good trace."""
    from opentrain.data.traces.signals import CORRECTION

    for follow_up in ("Great, now use Postgres instead of SQLite", "Wait, also add a test for the parser",
                      "Don't use the old client for the new endpoint", "No problem, next add logging",
                      "As I said before, the docs need a section too"):
        assert not CORRECTION.search(follow_up), follow_up
    for pushback in ("no, that's not what I asked", "you broke the build", "it still fails", "revert that"):
        assert CORRECTION.search(pushback), pushback


# ---------------------------------------------------------------- tasks from history


def _git(repo: Path, *a: str) -> None:
    subprocess.run(["git", "-C", str(repo), *a], check=True, capture_output=True)


def test_history_candidates_are_commits_that_change_code_and_tests(tmp_path):
    repo = tmp_path / "r"
    repo.mkdir()
    _git(repo, "init", "-q")
    _git(repo, "config", "user.email", "dev@example.com")
    _git(repo, "config", "user.name", "Dev")
    (repo / "a.py").write_text("x = 1\n")
    _git(repo, "add", ".")
    _git(repo, "commit", "-qm", "start")
    (repo / "a.py").write_text("x = 2\n")
    (repo / "tests").mkdir()
    (repo / "tests" / "test_a.py").write_text("def test(): pass\n")
    _git(repo, "add", ".")
    _git(repo, "commit", "-qm", "Make x two so the totals add up")
    (repo / "a.py").write_text("x = 3\n")
    _git(repo, "commit", "-qam", "bump x without any tests")
    found, skipped = candidates(str(repo), author="dev@example.com")
    assert [c["message"] for c in found] == ["Make x two so the totals add up"]
    assert skipped["no test change"] == 1 and skipped["first commit"] == 1


def test_commit_text_loses_what_would_leak_the_answer():
    text = "Fix pager off-by-one (fixes #12)\n\nSee https://example.com/x 0123456789abcdef0123\nCo-Authored-By: a <b>"
    assert strip_leaks(text) == "Fix pager off-by-one\n\nSee"


# ---------------------------------------------------------------- the model catalog


def test_serving_flags_turn_tool_calls_on_for_known_families():
    assert models.vllm_tool_args("Qwen/Qwen3.5-4B") == ["--enable-auto-tool-choice", "--tool-call-parser",
                                                        "qwen3_coder", "--reasoning-parser", "qwen3",
                                                        "--default-chat-template-kwargs", '{"enable_thinking": false}']
    assert models.vllm_tool_args("Qwen/Qwen2.5-7B-Instruct")[:3] == ["--enable-auto-tool-choice",
                                                                    "--tool-call-parser", "hermes"]
    assert models.vllm_tool_args("some/unknown-model") == []
    assert models.get("thinkingmachines/Inkling-2-Mini").trainers == ("tinker",)
    assert all(m.source for m in models.CATALOG)


def test_tinker_prices_cover_every_tinker_model_in_the_catalog():
    from opentrain.recipes.backends.tinker import TRAIN_USD_PER_MTOK

    missing = [m.id for m in models.CATALOG if "tinker" in m.trainers and m.id not in TRAIN_USD_PER_MTOK]
    assert missing == []


# ---------------------------------------------------------------- logins other tools keep


def test_a_hugging_face_login_is_found_where_the_cli_keeps_it(tmp_path, monkeypatch):
    from opentrain.kernel import integrations

    monkeypatch.setenv("HF_HOME", str(tmp_path))
    monkeypatch.delenv("HF_TOKEN", raising=False)
    monkeypatch.delenv("HF_TOKEN_PATH", raising=False)
    (tmp_path / "token").write_text("hf_abc\n")
    where, key = integrations.found_elsewhere("huggingface")
    assert key == "hf_abc" and str(tmp_path) in where


# ---------------------------------------------------------------- held-out work stays out of training


def test_only_examples_that_touch_a_sealed_task_are_held_back(tmp_path, monkeypatch):
    from opentrain.kernel.tools import coding

    def edit(path):
        return [{"role": "assistant", "tool_calls": [{"function": {"name": "edit_file",
                                                                    "arguments": json.dumps({"path": path})}}]}]

    def bash(cmd):
        return [{"role": "assistant", "tool_calls": [{"function": {"name": "bash",
                                                                    "arguments": json.dumps({"command": cmd})}}]}]

    state = tmp_path / ".opentrain"
    (state / "traces").mkdir(parents=True)
    late = "2026-11-25T00:00:00+00:00"
    rows = [{"messages": edit("api/app.py"), "meta": {"trace": "t1", "request": "0", "at": late, "repo": "/r"}},
            {"messages": edit("web/page.tsx"), "meta": {"trace": "t2", "request": "0", "at": late, "repo": "/r"}},
            {"messages": edit("api/app.py"), "meta": {"trace": "t3", "request": "0",
                                                      "at": "2026-11-01T00:00:00+00:00", "repo": "/r"}},
            {"messages": edit("api/app.py"), "meta": {"trace": "t4", "request": "0", "at": late, "repo": "/other"}},
            {"messages": bash("sed -i 's/a/b/' api/app.py"), "meta": {"trace": "t5", "request": "0", "at": late,
                                                                       "repo": "/r"}},
            {"messages": bash("git diff | git apply -R"), "meta": {"trace": "t6", "request": "0", "at": late,
                                                                  "repo": "/r"}},
            {"messages": bash("pytest -q tests"), "meta": {"trace": "t7", "request": "0", "at": late, "repo": "/r"}}]
    (state / "traces" / "examples.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    since = datetime(2026, 11, 20, tzinfo=UTC).timestamp()
    monkeypatch.setattr(coding, "sealed_footprints", lambda s: [("git:r", {"api/app.py"}, since)])
    monkeypatch.setattr("opentrain.data.tasks.repo_identity", lambda p: "git:r" if p == "/r" else "git:other")
    keep, dropped = coding.trace_examples(state)
    # held back: t1 (an edit of a sealed task's file after its work began), t5 (the same through the shell) and
    # t6 (a shell write whose files cannot be known). Kept: other files, earlier work on that file, the same
    # file in another repo, and a shell command that only runs the tests.
    assert len(keep) == 4 and dropped == {"edits a sealed task's files after its work began": 3}

def test_public_trajectories_in_both_shapes_become_examples():
    from opentrain.data.traces.public import convert_rows

    tool_shape = [{"role": "system", "content": "sys"},
                  {"role": "user", "content": [{"type": "text", "text": "<uploaded_files>\n/testbed\n</uploaded_files> fix it"}]},
                  {"role": "assistant", "content": "look", "tool_calls": [{"id": "a", "function": {
                      "name": "str_replace_editor", "arguments": json.dumps({"command": "view", "path": "/testbed/m.py"})}}]},
                  {"role": "tool", "tool_call_ids": ["a"], "content": [{"type": "text", "text": "OBSERVATION:\n1 x = 1"}]},
                  {"role": "assistant", "content": "", "tool_calls": [{"id": "b", "function": {
                      "name": "str_replace_editor", "arguments": json.dumps(
                          {"command": "str_replace", "path": "/testbed/m.py", "old_str": "x = 1", "new_str": "x = 2"})}}]},
                  {"role": "tool", "tool_call_ids": ["b"], "content": "OBSERVATION:\nedited"},
                  {"role": "assistant", "content": "", "tool_calls": [{"id": "c", "function": {"name": "submit",
                                                                                                "arguments": "{}"}}]}]
    text_shape = [{"role": "user", "content": "Consider the following github issue: in /testbed ..."},
                  {"role": "assistant", "content": "Run it.\n<function=execute_bash>\n<parameter=command>cd /testbed && "
                                                   "python r.py</parameter>\n</function>"},
                  {"role": "user", "content": "Execution output of [execute_bash]:\nTypeError in /testbed/r.py"},
                  {"role": "assistant", "content": "<function=file_editor>\n<parameter=command>str_replace</parameter>\n"
                                                   "<parameter=path>/testbed/r.py</parameter>\n<parameter=old_str>a</parameter>\n"
                                                   "<parameter=new_str>b</parameter>\n</function>"},
                  {"role": "user", "content": "Execution output of [file_editor]:\nok"},
                  {"role": "assistant", "content": "<function=finish>\n<parameter=command>submit</parameter>\n</function>"}]
    one = convert_rows("SWE-bench/SWE-smith-trajectories", [{"messages": json.dumps(tool_shape), "resolved": True},
                                                            {"messages": json.dumps(tool_shape), "resolved": False}])[0]
    two = convert_rows("R2E-Gym/R2EGym-SFT-Trajectories", [{"messages": text_shape}])[0]
    assert len(one) == 1  # unresolved trajectories are left out
    (a,), _ = examples(one[0])
    (b,), _ = examples(two[0])
    names = lambda ex: [c["function"]["name"] for m in ex["messages"] if m["role"] == "assistant"  # noqa: E731
                        for c in m.get("tool_calls", [])]
    assert names(a) == ["read", "edit"]
    assert names(b) == ["bash", "edit"]
    bash = json.loads(b["messages"][2]["tool_calls"][0]["function"]["arguments"])["command"]
    assert bash == "cd . && python r.py"  # the dataset's checkout folder is the repo root
    assert "TypeError in r.py" in b["messages"][3]["content"]


def test_a_trace_started_outside_any_repo_works_in_the_repo_it_edited(tmp_path):
    from opentrain.recipes.data.traces_sft import work_root

    repo = tmp_path / "proj"
    (repo / "src").mkdir(parents=True)
    _git(repo, "init", "-q")
    (repo / "src" / "a.py").write_text("x = 1\n")
    t = trace(Step("user", "change x"),
              Step("agent", "", [tu("edit", "Edit", "ok", path=str(repo / "src" / "a.py"), old="1", new="2")]),
              cwd=str(tmp_path / "scratch"))
    assert Path(work_root(t)).resolve() == repo.resolve()
    (ex,), _ = examples(t)
    edit = json.loads(ex["messages"][2]["tool_calls"][0]["function"]["arguments"])
    assert edit["path"] == "src/a.py"


def test_harness_bookkeeping_calls_are_left_out_not_the_whole_request():
    t = trace(Step("user", "fix it"),
              Step("agent", "", [tu("other", "ToolSearch", "schemas", query="x")]),
              Step("agent", "", [tu("edit", "Edit", "ok", path="/repo/a.py", old="a", new="b")]))
    (ex,), skipped = examples(t)
    names = [c["function"]["name"] for m in ex["messages"] if m["role"] == "assistant" for c in m.get("tool_calls", [])]
    assert names == ["edit"] and not skipped


def test_the_report_holds_counts_not_names(tmp_path, monkeypatch):
    from opentrain.app import report

    monkeypatch.setattr("opentrain.data.traces.readers.scan", lambda: [{"label": "Claude Code", "count": 3}])
    d = state_dir(tmp_path) / "traces"
    d.mkdir(parents=True)
    (d / "index.jsonl").write_text(json.dumps({"agent": "claude-code", "repo": "/work/acme-secret-repo", "edits": 2,
                                               "examples": 1, "moments": {"corrected": 1}}) + "\n")
    (d / "themes.json").write_text(json.dumps([{"name": "uses the acme billing API wrong", "chosen": True}]))
    text = report.render(report.collect(tmp_path))
    assert "acme" not in text
    assert '"changed_code": 1' in text and '"chosen": 1' in text
    assert "acme billing" in report.render(report.collect(tmp_path, names=True))


def test_a_card_lines_up_in_unicode_and_in_ascii():
    from opentrain.app.card import Row, Section, render

    for fancy in (True, False):
        out = render("t", ["sub"], [Section("a", [Row("x", "1", 0.5), Row("y", "2")]), Section("b", [Row("z", "3")])],
                     ["next: do it"], fancy=fancy)
        widths = {len(line) for line in out.splitlines()}
        assert widths == {72}, out


def test_one_shot_runs_are_not_work_and_shell_edits_are():
    one = trace(Step("user", "You are grading one answer."), Step("agent", "8/10"))
    assert one.one_shot
    shell = trace(Step("user", "bump the version"),
                  Step("agent", "", [ToolUse("s", "Bash", "shell", {"command": "sed -i '' 's/0.1/0.2/' pyproject.toml"},
                                             output="", exit_code=0)]))
    assert not shell.one_shot
    (ex,), _ = examples(shell)
    assert ex["meta"]["outcome"]["changed_code"] is True


def test_a_request_ends_well_only_without_pushback_stops_or_a_failing_final_check():
    from opentrain.data.traces.signals import outcomes

    fail = ToolUse(id="f", name="Bash", kind="shell", args={"command": "pytest -q"}, output="1 failed", exit_code=1)
    ok = ToolUse(id="o", name="Bash", kind="shell", args={"command": "pytest -q"}, output="ok", exit_code=0)
    edit = tu("edit", "Edit", "ok", path="/repo/a.py", old="a", new="b")
    t = trace(Step("user", "fix a"), Step("agent", "", [edit]), Step("agent", "", [fail]), Step("agent", "", [ok]),
              Step("user", "great, now fix b"), Step("agent", "", [edit]), Step("agent", "", [fail]),
              Step("user", "no, that broke c"), Step("agent", "", [edit]))
    a, b, c = outcomes(t)
    assert a["ended_well"] and a["checks"] == "passed"
    assert not b["ended_well"] and b["checks"] == "failed" and b["pushback"]
    assert c["ended_well"]


def test_a_judged_task_fails_an_empty_change_and_asks_the_judge_otherwise(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from opentrain.evals import judge

    repo = tmp_path / "r"
    repo.mkdir()
    _git(repo, "init", "-q")
    _git(repo, "config", "user.email", "d@example.com")
    _git(repo, "config", "user.name", "D")
    (repo / "a.py").write_text("x = 1\n")
    _git(repo, "add", ".")
    _git(repo, "commit", "-qm", "start")
    base = subprocess.run(["git", "-C", str(repo), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    task = SimpleNamespace(base_commit=base, instruction="make x two", meta={}, test_command=judge.JUDGE)
    monkeypatch.setattr("opentrain.data.workspace.reference_patch", lambda t: "-x = 1\n+x = 2\n")
    seen = []
    monkeypatch.setattr("opentrain.kernel.complete.complete",
                        lambda model, msgs, **k: seen.append(msgs) or SimpleNamespace(text="PASS: sets x to two"))
    assert not judge.verdict(task, repo).passed and not seen  # nothing changed: no judge needed
    (repo / "a.py").write_text("x = 2\n")
    v = judge.verdict(task, repo)
    assert v.passed and "+x = 2" in seen[0][1]["content"]
    task.meta = {"checks": ["false"]}
    assert not judge.verdict(task, repo).passed  # a check the work must not break failed


def test_a_session_a_sealed_task_came_from_is_hidden_from_the_trace_tools(tmp_path, monkeypatch):
    from types import SimpleNamespace

    import pytest

    from opentrain.kernel.tool import ToolError
    from opentrain.kernel.tools import coding

    state = tmp_path / ".opentrain"
    (state / "traces").mkdir(parents=True)
    row = {"agent": "claude-code", "repo": "/r", "edits": 3, "path": "/x.jsonl", "started_at": "2026-11-01"}
    (state / "traces" / "index.jsonl").write_text(json.dumps({**row, "trace": "open"}) + "\n" +
                                                  json.dumps({**row, "trace": "sealed"}) + "\n")
    (state / "traces" / "moments.jsonl").write_text(
        json.dumps({"trace": "sealed", "kind": "pushback", "prompt": "the sealed task's own words"}) + "\n" +
        json.dumps({"trace": "open", "kind": "pushback", "prompt": "fine"}) + "\n")
    ctx = SimpleNamespace(project=SimpleNamespace(state=state))
    monkeypatch.setattr(coding, "_sealed_sessions", lambda c: {"sealed"})
    assert [r["trace"] for r in coding.traces_list(ctx)["traces"]] == ["open"]
    assert [m["trace"] for m in coding.moments_list(ctx)["moments"]] == ["open"]
    with pytest.raises(ToolError, match="sealed"):
        coding.trace_show(ctx, "sealed")
