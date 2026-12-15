"""Personal eval tracks: rows from a person's traces, OpenTrain's own logs left out, the newest sessions sealed."""

import subprocess
from datetime import UTC, datetime, timedelta

from opentrain.data.datasets import Datasets
from opentrain.data.traces import Step, ToolUse, Trace
from opentrain.evals import tracks
from opentrain.evals.graders import load_reward


def _repo(tmp_path):
    r = tmp_path / "app"
    (r / "src").mkdir(parents=True)
    (r / "src" / "a.py").write_text("x = 1\n")
    subprocess.run(["git", "init", "-q", str(r)], check=True)
    return r


def _trace(i, repo, *, prompt="Make the login page remember the last email used", own=False):
    t0 = datetime(2026, 11, 1, tzinfo=UTC) + timedelta(days=i)
    tools = [ToolUse(f"r{i}", "Read", "read", {"path": str(repo / "src/a.py")}),
             ToolUse(f"e{i}", "Edit", "edit", {"path": str(repo / "src/a.py"), "old": "1", "new": "2"}),
             ToolUse(f"b{i}", "Bash", "shell", {"command": f"cd {repo} && pytest -q tests/test_a.py"})]
    if own:
        tools.append(ToolUse(f"o{i}", "mcp__opentrain__status", "other", {}))
    return Trace(f"t{i}", "claude-code", f"/logs/t{i}.jsonl", str(repo), t0, t0,
                 steps=[Step("user", f"{prompt} ({i})", at=t0), Step("agent", "", tools=tools, at=t0)])


def test_opentrain_logs_are_not_the_persons_work(tmp_path):
    repo = _repo(tmp_path)
    judge = Trace("j", "claude-code", "/l/j.jsonl", str(tmp_path), None, None,
                  steps=[Step("user", "You are grading one answer. Be strict.")])
    assert tracks.is_opentrain(judge) and tracks.is_opentrain(_trace(0, repo, own=True))
    assert not tracks.is_opentrain(_trace(0, repo))


def test_tracks_are_built_and_the_newest_sessions_are_sealed(tmp_path):
    repo = _repo(tmp_path)
    traces = [_trace(i, repo) for i in range(8)] + [_trace(9, repo, own=True)]
    b = tracks.build(traces, sealed=lambda t: t.trace_id in {"t6", "t7"})
    assert b["sessions"] == 8 and b["opentrain_own_skipped"] == 1
    files, cmd = b["tracks"]["files"], b["tracks"]["command"]
    assert files["train"] and files["test"] and files["train"][0]["answer"] == "src/a.py"
    assert cmd["train"][0]["answer"].endswith("pytest -q tests/test_a.py")
    newest = {r["session"] for r in files["test"]}
    assert newest == {"t7", "t6"}  # the two newest of eight sessions
    assert not newest & {r["session"] for r in files["train"]}
    saved = tracks.save(tmp_path / "state", b, {"files": "personal-files", "command": "personal-command"})
    ds = Datasets(tmp_path / "state")
    assert saved["files"]["test"] == 2 and len(ds.heldout_rows("personal-files")) == 2
    assert ds.meta("personal-files")["grader"]["type"] == "python"


def test_rewards_score_what_matters(tmp_path):
    files, cmd = load_reward(tracks.FILES_REWARD), load_reward(tracks.COMMAND_REWARD)
    assert files("", "src/a.py\n./src/b.py", "src/a.py\nsrc/b.py")[0] == 1.0
    assert files("", "- src/a.py", "src/a.py\nsrc/c.py")[0] == 2 * 1 * 0.5 / 1.5
    assert cmd("", "`pytest -q 2>&1 | tail -20`", "pytest -q")[0] == 1.0
    assert cmd("", "git commit -m x", "git commit -am y")[0] == 0.5
    assert cmd("", "", "pytest")[0] == 0.0


def test_a_repo_edited_through_the_shell_is_found(tmp_path):
    from opentrain.recipes.data.traces_sft import work_root

    repo = _repo(tmp_path)
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    t0 = datetime(2026, 11, 1, tzinfo=UTC)
    t = Trace("s", "codex", "/l/s.jsonl", str(scratch), t0, t0, steps=[
        Step("user", "rename the setting in the app config", at=t0),
        Step("agent", "", tools=[ToolUse("c", "exec_command", "shell",
                                         {"command": f"cd {repo} && sed -i '' 's/a/b/' src/a.py"})], at=t0)])
    assert work_root(t) == str(repo.resolve()) or work_root(t) == str(repo)
