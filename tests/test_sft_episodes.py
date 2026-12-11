"""Episodes: one standalone request per training row, with shell reads and writes as the tools they stand for,
long outputs and prose cut back, near duplicates and over-represented sessions out, and a held-out split."""
from __future__ import annotations

import copy
import json

import pytest

from opentrain.data.traces import Step, ToolUse, Trace
from opentrain.recipes.data import recipe as R
from opentrain.recipes.data.traces_sft import (
    episode_examples,
    is_followup,
    py_replace,
    shell_kind,
    strip_line_numbers,
    translate_call,
)


def sh(cmd, out="", code=0, **kw):
    return ToolUse("x", "exec_command", "shell", {"command": cmd, **kw}, out, exit_code=code)


@pytest.fixture(autouse=True)
def repo(monkeypatch):
    monkeypatch.setattr("opentrain.recipes.data.traces_sft.work_root", lambda _: "/repo")


# ---------------------------------------------------------------- shell translation


@pytest.mark.parametrize("cmd,path,offset,limit", [
    ("cat src/a.py", "src/a.py", None, None),
    ("sed -n '10,40p' src/a.py", "src/a.py", 10, 31),
    ("sed -n 1,20p a.py", "a.py", None, 20),
    ("sed -n '30,$p' a.py", "a.py", 30, None),
    ("head -n 20 a.py", "a.py", None, 20),
    ("head -20 a.py", "a.py", None, 20),
    ("nl -ba src/a.py | sed -n '5,9p'", "src/a.py", 5, 5),
    ("cat -n a.py", "a.py", None, None),
])
def test_simple_shell_reads_become_read_file(cmd, path, offset, limit):
    calls, how = translate_call(sh(cmd, "body"), "/repo")
    assert how == "read"
    name, args, _ = calls[0]
    assert name == "read_file" and args["path"] == path
    assert args.get("offset") == offset and args.get("limit") == limit


def test_numbered_reads_lose_their_numbers_like_pis_read():
    calls, _ = translate_call(sh("nl -ba a.py | sed -n '5,6p'", "     5\tfoo\n     6\t    bar"), "/repo")
    assert calls[0][2] == "foo\n    bar"
    assert strip_line_numbers("not\nnumbered") == "not\nnumbered"


def test_absolute_and_workdir_paths_land_in_the_repo():
    calls, how = translate_call(sh("cat /repo/src/a.py", "x"), "/repo")
    assert how == "read" and calls[0][1]["path"] == "src/a.py"
    calls, how = translate_call(sh("sed -n '1,5p' a.py", "x", workdir="/repo/pkg"), "/repo")
    assert calls[0][1]["path"] == "pkg/a.py"
    calls, how = translate_call(sh("cat /etc/hosts", "x"), "/repo")  # outside the repo: stays bash
    assert how == "bash" and calls[0][0] == "bash"


@pytest.mark.parametrize("cmd", ["tail -n 5 a.py", "cat a.py b.py", "sed -n '1,5p' a.py | grep x", "rg foo",
                                 "ls src", "git status", "pytest -q", "find . -name '*.py'"])
def test_everything_else_stays_trained_bash(cmd):
    assert shell_kind(cmd)[0] == "bash"


def test_failed_reads_stay_bash():
    calls, how = translate_call(sh("cat missing.py", "cat: missing.py: No such file", 1), "/repo")
    assert how == "bash" and calls[0][0] == "bash"


def test_heredoc_writes_become_write_file():
    for cmd in ("cat > src/new.py <<'EOF'\nprint('$HOME')\nEOF", "cat <<'EOF' > src/new.py\nprint('$HOME')\nEOF"):
        calls, how = translate_call(sh(cmd), "/repo")
        assert how == "write"
        assert calls == [("write_file", {"path": "src/new.py", "content": "print('$HOME')\n"}, "written")]
    # unquoted delimiter: the shell expands $HOME, so the file is not what the log shows
    assert shell_kind("cat > a.py <<EOF\nprint('$HOME')\nEOF")[0] == "edit"
    assert shell_kind("cat > a.py <<EOF\nprint(1)\nEOF")[0] == "write"


def test_apply_patch_through_the_shell_becomes_edits():
    cmd = "apply_patch <<'EOF'\n*** Begin Patch\n*** Update File: a.py\n@@\n-x = 1\n+x = 2\n*** End Patch\nEOF"
    calls, how = translate_call(sh(cmd, "Success"), "/repo")
    assert how == "patch" and calls[0][0] == "edit_file" and calls[0][1]["path"] == "a.py"


@pytest.mark.parametrize("cmd", [
    "sed -i 's/a/b/' x.py", "sed -i '' -e 's/a/b/' x.py", "perl -pi -e 's/a/b/' x.py", "cat >> a.py <<'EOF'\nx\nEOF",
    "python - <<'PY'\nfrom pathlib import Path\nPath('a.py').write_text('x')\nPY",
    "python3 -c \"open('a.py', 'w').write('x')\"", "node -e \"require('fs').writeFileSync('a.js', 'x')\"",
    "echo x > config.json", "git apply fix.diff",
])
def test_shell_edits_are_context_only_code_changes(cmd):
    calls, how = translate_call(sh(cmd), "/repo")
    assert how == "edit" and calls[0][0] == "bash"


def test_writes_to_scratch_files_are_not_code_changes():
    calls, how = translate_call(sh("pytest -q > /tmp/out.txt"), "/repo")
    assert how == "bash"
    assert translate_call(sh("cat > /tmp/notes.md <<'EOF'\nx\nEOF"), "/repo")[1] == "bash"
    assert translate_call(sh("cat > $S/notes.md <<'EOF'\nx\nEOF"), "/repo")[1] == "bash"
    script = "python3 - <<'PY'\nopen('/tmp/r.json', 'w').write('x')\nif 1 > 0.5: pass\nPY"
    assert translate_call(sh(script), "/repo")[1] == "script"
    assert translate_call(sh("python3 - <<'PY'\nopen(p, 'w').write('x')\nPY"), "/repo")[1] == "edit"  # unknown target
    assert translate_call(sh("cat > /repo/src/a.py <<EOF\nx = $Y\nEOF"), "/repo")[1] == "edit"
    assert translate_call(sh(".venv/bin/python - <<'PY'\nprint(1)\nPY"), "/repo")[1] == "script"


def test_inline_scripts_are_context_unless_they_print_one_file():
    one = "python - <<'PY'\nfrom pathlib import Path\nprint(Path('src/a.py').read_text())\nPY"
    calls, how = translate_call(sh(one, "body\n"), "/repo")
    assert how == "read" and calls[0][1] == {"path": "src/a.py"} and calls[0][2] == "body"
    assert shell_kind("python3 -c \"print(open('a.py').read())\"")[0] == "read"
    assert shell_kind("python - <<'PY'\nimport json\nprint(json.load(open('a.json'))['x'])\nPY")[0] == "script"
    assert shell_kind("node -e \"console.log(1)\"")[0] == "script"


# ---------------------------------------------------------------- follow-ups


@pytest.mark.parametrize("prompt", ["yes do it", "continue", "ok", "now that too", "same for the tests",
                                    "do what you suggested", "option 2", "go with the second one", "Yes, please.",
                                    "fix it", "and the other one?"])
def test_followups_are_detected(prompt):
    assert is_followup(prompt)


@pytest.mark.parametrize("prompt", ["fix the crash in parser.py when the input is empty",
                                    "Add a --dry-run flag to the CLI so it prints what it would delete",
                                    "why is test_load_config failing?", "rename getUser to fetchUser everywhere",
                                    "The upload page returns a 500 when the file is larger than 10MB; find out why "
                                    "and fix it, with a test"])
def test_standalone_prompts_are_kept(prompt):
    # one rule with the request build (traces_sft.leans_on_chat): a short prompt stands alone only as the first
    # request of its session
    assert not is_followup(prompt, first=True)


# ---------------------------------------------------------------- the builder


def _work(n_reads=5, test_out=("3 passed", 0), commit=False, final="Fixed the empty-input crash."):
    steps = [Step("agent", "", [sh(f"sed -n '1,20p' src/m{i}.py", f"line {i}")]) for i in range(n_reads)]
    steps.append(Step("agent", "Patching.", [ToolUse("p", "apply_patch", "patch", {
        "patch": "*** Begin Patch\n*** Update File: src/p.py\n@@\n-x = 1\n+x = 2\n*** End Patch"}, "ok")]))
    if test_out:
        steps.append(Step("agent", "", [sh("pytest -q", test_out[0], test_out[1])]))
    if commit:
        steps.append(Step("agent", "", [sh("git commit -am fix", "[main abc] fix")]))
    if final:
        steps.append(Step("agent", final))
    return steps


def test_each_request_is_its_own_standalone_row():
    trace = Trace("t1", "codex", "/log", "/repo", None, None, steps=[
        Step("user", "fix the crash in parser.py when the input is empty"), *_work(),
        Step("user", "yes do it"), *_work(),
        Step("user", "rename getUser to fetchUser everywhere in the client code and keep the old name as an alias"),
        *_work(test_out=None, commit=True),
    ])
    skipped = []
    rows = episode_examples(trace, skipped=skipped)
    assert [r["meta"]["request"] for r in rows] == [0, 1, 2]  # the follow-up comes with its context
    assert not skipped and "follows" not in rows[0]["meta"] and rows[1]["meta"]["follows"] == [0]
    first, _, second = rows
    users = [m for m in first["messages"] if m["role"] == "user"]
    assert len(users) == 1 and first["messages"][0]["role"] == "system"
    assert "rename" not in json.dumps(first["messages"]) and "parser.py" not in json.dumps(second["messages"])
    meta = first["meta"]
    assert meta["kind"] == "request" and meta["calls"] == 7 and meta["edits"] is True and meta["verified"]
    assert meta["tier"] == "verified" and meta["outcome"]["checks"] == "passed"
    assert meta["shell"] == {"read": 5, "bash": 1}
    assert second["meta"]["tier"] == "verified" and second["meta"]["outcome"]["committed"]
    assert first["messages"][-1] == {"role": "assistant", "content": "Fixed the empty-input crash."}
    names = [c["function"]["name"] for m in first["messages"] for c in m.get("tool_calls") or []]
    assert names == ["read"] * 5 + ["edit", "bash"]
    assert meta["requests"][0]["start"] == 1 and meta["requests"][0]["end"] == len(first["messages"])


def test_tiers_outcomes_and_shell_edits():
    trace = Trace("t2", "codex", "/log", "/repo", None, None, steps=[
        Step("user", "fix the crash in parser.py when the input is empty"), *_work(test_out=None),
        Step("user", "make load_config accept a missing file and return the default settings when the file is absent"),
        *_work(test_out=("1 failed", 1)),
        Step("user", "bump the version in pyproject.toml to 2.0 and update the changelog with the new entries"),
        Step("agent", "", [sh("sed -n '1,5p' pyproject.toml", "x")]),
        Step("agent", "Bumping.", [sh("sed -i 's/1.0/2.0/' pyproject.toml")]),
        Step("agent", "Done."),
        Step("user", "no, that's wrong, revert it"),
    ])
    rows = episode_examples(trace)
    unverified, failing, shell_edit = rows
    assert unverified["meta"]["tier"] == "unverified" and unverified["meta"]["outcome"]["ended_well"]
    assert failing["meta"]["outcome"]["checks"] == "failed" and not failing["meta"]["outcome"]["ended_well"]
    assert shell_edit["meta"]["edits"] is True  # a sed -i is a code change
    assert shell_edit["meta"]["outcome"]["pushback"] and not shell_edit["meta"]["outcome"]["ended_well"]
    act = [m for m in shell_edit["messages"] if m.get("tool_calls")]
    assert act[0].get("train", True) is True and act[1]["train"] is False  # the sed -i turn is context only


def test_a_read_only_python_heredoc_is_not_an_edit():
    trace = Trace("t3", "codex", "/log", "/repo", None, None, steps=[
        Step("user", "explain what load_config does with a missing file"),
        Step("agent", "", [sh("python - <<'PY'\nimport json\nprint(json.load(open('c.json')))\nPY", "{}")]),
        Step("agent", "It returns defaults."),
    ])
    row = episode_examples(trace)[0]
    assert row["meta"]["edits"] is False and row["meta"]["shell"] == {"script": 1}
    assert row["messages"][2]["train"] is False


def test_requests_without_a_reply_or_tools_are_left_out():
    trace = Trace("t4", "codex", "/log", "/repo", None, None, steps=[
        Step("user", "what does the parser in parser.py do with empty input?"), Step("agent", "It raises."),
        Step("user", "fix the crash in parser.py when the input is empty, and add a test for that case"),
        *_work(final=None),
    ])
    skipped = []
    assert episode_examples(trace, skipped=skipped) == []
    assert [s["reason"] for s in skipped] == ["no tool use", "ends without a reply"]


# ---------------------------------------------------------------- the recipe's episode steps


def _episode(trace="t", request=0, calls=6, tier="verified", prompt="fix parser.py so quoted fields keep their commas",
             first="a", ended_well=True,
             edits=True, prose="ok"):
    msgs = [{"role": "system", "content": "s"}, {"role": "user", "content": [{"type": "text", "text": prompt}]}]
    for i in range(calls):
        cid = f"c{i}"
        name = "edit" if edits and i == calls - 1 else "bash"  # the change is made with the edit tool, as pi does
        msgs += [{"role": "assistant", "content": "", "tool_calls": [{"id": cid, "type": "function", "function": {
            "name": name, "arguments": json.dumps({"command": f"{first} {i}"})}}]},
                 {"role": "tool", "tool_call_id": cid, "content": "out"}]
    msgs.append({"role": "assistant", "content": prose})
    return ("traces", {"messages": msgs, "meta": {"kind": "episode", "trace": trace, "request": request, "calls": calls,
                                                  "tier": tier, "edits": edits, "in_repo": True,
                                                  "outcome": {"ended_well": ended_well}}})


def test_default_recipe_keeps_good_episodes_short_or_long_verified_first():
    """Dec 12: no minimum number of calls; a clean three-call fix is good data."""
    rows = [_episode(request=0, tier="unverified", first="u"), _episode(request=1, calls=3, first="s"),
            _episode(request=2, first="v"), _episode(request=3, ended_well=False, first="b"),
            _episode(request=4, edits=False, first="n")]
    kept, report = R.apply(R.DataRecipe.parse(None), rows)
    assert [ex["meta"]["request"] for _, ex in kept] == [1, 2, 0]
    assert all(ex["meta"]["split"] == "train" for _, ex in kept)  # fewer than 20 episodes: none held out
    only, _ = R.apply(R.DataRecipe.parse({"filters": [*R.DEFAULT_FILTERS[:-2], "tiers:verified"]}), [
        _episode(request=0, tier="unverified", first="u"), _episode(request=2, first="v")])
    assert [ex["meta"]["request"] for _, ex in only] == [2]
    assert R.DataRecipe.parse({"filters": ["min_calls:10"]}).filters == ["min_calls:10"]
    with pytest.raises(ValueError):
        R.DataRecipe.parse({"filters": ["min_calls"]}, kind="dataset")


def test_sessions_pass_the_episode_steps_untouched():
    msgs = [{"role": "system", "content": "s"}, {"role": "user", "content": "r"},
            {"role": "assistant", "content": "x" * 2000}, {"role": "tool", "tool_call_id": "a", "content": "y" * 9000}]
    row = ("traces", {"messages": msgs, "meta": {"kind": "session", "requests": []}})
    before = copy.deepcopy(row)
    for f in ("min_calls", "dedup_episodes", "max_per_trace", "clip_outputs", "max_prose", "tiers", "heldout_split"):
        kept, _ = R.FILTERS[f]([row], None, {})
        assert kept == [before]


def test_near_identical_episodes_keep_the_verified_one():
    a = _episode(request=0, tier="unverified", prompt="Fix  parser.py")
    b = _episode(request=1, tier="verified", prompt="fix parser.py")
    c = _episode(request=2, prompt="fix parser.py", first="other")
    kept, _ = R.dedup_episodes([a, b, c], None, {})
    assert [ex["meta"]["request"] for _, ex in kept] == [1, 2]


def test_at_most_n_per_session_verified_then_longest():
    rows = [_episode(request=i, calls=5 + i, tier="verified" if i in (0, 1) else "unverified", first=str(i))
            for i in range(6)] + [_episode(trace="other", request=0, first="o")]
    kept, _ = R.max_per_trace(rows, "3", {})
    assert [(ex["meta"]["trace"], ex["meta"]["request"]) for _, ex in kept] == [("t", 0), ("t", 1), ("t", 5),
                                                                                 ("other", 0)]


def test_clip_outputs_keeps_head_and_tail():
    text = "\n".join(f"line {i:04d}" for i in range(1000))
    out = R.trim_output(text, 1800)
    assert len(out) <= 1850 and out.startswith("line 0000") and out.endswith("line 0999")
    assert "lines cut ...]" in out
    assert R.trim_output("short", 1800) == "short"
    one = R.trim_output("x" * 5000, 1800)
    assert "characters cut" in one and len(one) < 1900
    row = _episode()
    row[1]["messages"][3]["content"] = text
    R.clip_outputs([row], "100", {})
    assert len(row[1]["messages"][3]["content"]) <= 400


def test_a_request_whose_edits_are_all_context_only_is_not_an_edit():
    """Laxman's review of #125: a shell edit marked the row as changing code while its turn was context only, so
    the model learned "read, run things, stop". Only an edit a trained reply makes counts, and a long note never
    hides a reply that edits."""
    from opentrain.recipes.data.traces_sft import edited

    shell_only = _episode()
    edit = next(m for m in shell_only[1]["messages"] if (m.get("tool_calls") or [{}])[0].get("function", {})
                .get("name") == "edit")
    edit["train"] = False  # a sed -i, kept as context only
    kept, report = R.apply(R.DataRecipe.parse({"filters": ["edits_only"]}), [shell_only, _episode(request=1)])
    assert [ex["meta"]["request"] for _, ex in kept] == [1] and not edited(shell_only[1])
    long_edit = _episode()
    edit = next(m for m in long_edit[1]["messages"] if m.get("tool_calls") and
                m["tool_calls"][0]["function"]["name"] == "edit")
    edit["content"] = "n" * 900
    R.max_prose([long_edit], "550", {})
    assert edit.get("train", True) is not False and edited(long_edit[1])


def test_clip_outputs_keeps_file_reads_whole():
    """A file the model read is the code its next edit changes: cutting it trains edits to lines it never saw."""
    text = "\n".join(f"line {i:04d}" for i in range(1000))
    row = _episode()
    row[1]["messages"][2]["tool_calls"][0]["function"]["name"] = "read"
    row[1]["messages"][3]["content"] = text  # c0's output: a read
    row[1]["messages"][5]["content"] = text  # c1's output: a bash command
    R.clip_outputs([row], "100", {})
    assert row[1]["messages"][3]["content"] == text
    assert len(row[1]["messages"][5]["content"]) <= 400


def test_long_prose_is_context_only():
    row = _episode(prose="p" * 900)
    row[1]["messages"][2]["content"] = "Checking the parser first."
    kept, _ = R.max_prose([row], None, {})
    msgs = kept[0][1]["messages"]
    # the closing reply may run to 3x the cap, so the model still learns to finish
    assert msgs[-1].get("train", True) is True and msgs[2].get("train", True) is True
    row = _episode(prose="p" * 1700)
    row[1]["messages"][2]["content"] = "c" * 600  # a long note between actions
    kept, _ = R.max_prose([row], None, {})
    msgs = kept[0][1]["messages"]
    assert msgs[-1]["train"] is False and msgs[2]["train"] is False


def test_heldout_split_is_by_whole_session_and_deterministic():
    rows = [_episode(trace=f"t{i // 2}", request=i % 2, first=str(i)) for i in range(60)]
    R.heldout_split(rows, "0.2", {})
    split = {(ex["meta"]["trace"], ex["meta"]["request"]): ex["meta"]["split"] for _, ex in rows}
    held = [k for k, v in split.items() if v == "heldout"]
    assert held and len(held) < 60
    for t in {k[0] for k in held}:
        assert split[(t, 0)] == split[(t, 1)] == "heldout"
    again = [_episode(trace=f"t{i // 2}", request=i % 2, first=str(i)) for i in range(60)]
    R.heldout_split(list(reversed(again)), "0.2", {})
    assert {(ex["meta"]["trace"], ex["meta"]["request"]): ex["meta"]["split"] for _, ex in again} == split
    few = [_episode(trace=f"t{i}", first=str(i)) for i in range(19)]
    R.heldout_split(few, "0.5", {})
    assert all(ex["meta"]["split"] == "train" for _, ex in few)
    twenty = [_episode(trace=f"t{i}", first=str(i)) for i in range(20)]
    R.heldout_split(twenty, "0.0001", {})
    assert sum(ex["meta"]["split"] == "heldout" for _, ex in twenty) == 1


# ---------------------------------------------------------------- the coding path


def _decided(state, review=None, out=(), **kw):
    """``trace_examples`` with every imported request decided: kept, or left out when its key is in ``out``."""
    d = state / "traces"
    rows = [json.loads(ln) for f in ("episodes.jsonl", "sessions.jsonl") if (d / f).exists()
            for ln in (d / f).read_text().splitlines()]
    for k in {r["key"] for row in rows for r in row["meta"]["requests"]}:
        if review is not None:
            review.append({"ex": {"meta": {}}, "key": k, "quality": {"score": 1.0}, "choice": None,
                           "out": "you left it out" if k in out else None, "sealed": False})
    return [], {}


def test_import_writes_episodes_and_training_uses_them(tmp_path, monkeypatch):
    from opentrain.data.tasks import HeldoutStore
    from opentrain.kernel.tools import coding

    trace = Trace("t9", "codex", "/log", "/repo", None, None, steps=[
        Step("user", "fix the crash in parser.py when the input is empty"), *_work(),
        Step("user", "continue"), *_work(),
    ])
    monkeypatch.setattr("opentrain.data.traces.readers.read_all", lambda *a, **k: ([trace], []))
    monkeypatch.setattr("opentrain.evals.tracks.is_opentrain", lambda t: False)
    monkeypatch.setattr(coding, "rescore", lambda state: {})
    HeldoutStore(tmp_path)
    summary = coding.import_traces(tmp_path)
    assert summary["episodes"] == 2 and summary["verified_episodes"] == 2  # "continue" comes with its context
    assert (tmp_path / "traces" / "sessions.jsonl").exists()  # still written: tasks link to the prompts in it
    monkeypatch.setattr(coding, "trace_examples", _decided)
    rows, _ = coding.session_training_examples(tmp_path)
    assert len(rows) == 2 and rows[0]["meta"]["kind"] == "request"
    assert sum(m["role"] == "user" for m in rows[0]["messages"]) == 1
    assert sum(m["role"] == "user" for m in rows[1]["messages"]) == 2 and rows[1]["meta"]["follows"] == [0]
    sessions, _ = coding.session_training_examples(tmp_path, unit="session")
    assert sessions[0]["meta"]["kind"] == "session"
    (tmp_path / "traces" / "episodes.jsonl").unlink()  # imported before episodes: sessions, with a warning
    rows, dropped = coding.session_training_examples(tmp_path)
    assert rows[0]["meta"]["kind"] == "session" and "re-import" in dropped["warning"]


def test_scratch_paths_become_tmp_and_stay_trainable():
    from opentrain.recipes.data.traces_sft import reaches_outside, relative_command

    cmd = relative_command("pytest -q > /private/tmp/claude-501/-Users-x-proj/abc/scratchpad/log.txt", "/r")
    assert cmd == "pytest -q > /tmp/log.txt"
    assert relative_command("cat /var/folders/ab/cd12/T/out", "/r") == "cat /tmp/out"
    msg = {"role": "assistant", "tool_calls": [{"function": {"name": "bash", "arguments": {"command": cmd}}}]}
    assert not reaches_outside(msg)
    far = {"role": "assistant", "tool_calls": [{"function": {"name": "bash",
                                                             "arguments": {"command": "ls /Users/me/other"}}}]}
    assert reaches_outside(far)


def test_failed_shell_edit_is_not_a_code_change():
    from opentrain.recipes.data.traces_sft import work_outcome

    bad = sh("sed -i 's/a/b/' src/x.py", "sed: can't read src/x.py", code=2)
    assert work_outcome([(bad, "edit")])["changed_code"] is False
    good = sh("sed -i 's/a/b/' src/x.py")
    assert work_outcome([(good, "edit")])["changed_code"] is True


def test_commit_before_a_later_edit_does_not_verify():
    from opentrain.recipes.data.traces_sft import work_outcome

    edit, commit = sh("sed -i 's/a/b/' src/x.py"), sh("git commit -am fix")
    assert work_outcome([(edit, "edit"), (commit, "bash")])["committed"] is True
    later = sh("sed -i 's/b/c/' src/x.py")
    out = work_outcome([(edit, "edit"), (commit, "bash"), (later, "edit")])
    assert out["committed"] is False and out["checks"] is None


def test_an_episode_too_long_is_left_out_not_split_cold():
    from opentrain.recipes.backends.gpu_train import too_long_note, trace_tokens

    class Tok:  # one token per character, ChatML-like render
        def apply_chat_template(self, messages, tokenize=True, add_generation_prompt=False, **kw):
            text = "".join(f"<|im_start|>{m['role']}\n{m.get('content') or ''}<|im_end|>\n" for m in messages)
            return [ord(c) % 250 for c in text] if tokenize else text

        def __call__(self, text, add_special_tokens=False, **kw):
            return {"input_ids": [ord(c) % 250 for c in text]}

        def encode(self, text, add_special_tokens=False):
            return [ord(c) % 250 for c in text]

    msgs = [{"role": "system", "content": "s"}, {"role": "user", "content": "fix it"},
            {"role": "assistant", "content": "a" * 300}, {"role": "user", "content": "more"},
            {"role": "assistant", "content": "b" * 300}]
    skipped: list = []
    row = {"messages": msgs, "meta": {"kind": "episode", "trace": "t1"}}
    assert trace_tokens(Tok(), row, 400, skipped) == []
    assert skipped and skipped[0]["episode"]
    assert "never split" in too_long_note(skipped, 400)


def test_modal_trains_whole_episodes_at_32k_by_default(tmp_path):
    from opentrain.recipes.service import training_token_cap

    data = tmp_path / "train.jsonl"  # a set of requests (manifest unit: request), as run build writes for traces
    data.write_text("")
    data.with_name("manifest.json").write_text(json.dumps({"unit": "request"}))
    assert training_token_cap("Qwen/Qwen3.5-4B", "modal", data=data) == 32768
    assert training_token_cap("Qwen/Qwen3.5-4B", "modal", 16384, data=data) == 16384


# ---------------------------------------------------------------- merged with the request build (feat/trace-cut)


def test_calls_after_the_last_work_that_only_commit_are_cut_and_the_reply_kept():
    trace = Trace("t5", "codex", "/log", "/repo", None, None, steps=[
        Step("user", "fix the crash in parser.py when the input is empty and add a regression test for it"),
        *_work(commit=True, final="Fixed it and committed."),
    ])
    row = episode_examples(trace)[0]
    names = [c["function"]["name"] for m in row["messages"] for c in m.get("tool_calls") or []]
    assert names == ["read"] * 5 + ["edit", "bash"]  # ends at the passing check: the commit is cut
    assert row["messages"][-1] == {"role": "assistant", "content": "Fixed it and committed."}
    meta = row["meta"]
    assert meta["cut_after_work"] == 1 and meta["calls"] == 7 and meta["verified"] and meta["outcome"]["committed"]


def test_a_failed_check_or_edit_after_the_work_keeps_the_ending():
    steps = _work(final=None)
    steps += [Step("agent", "", [sh("sed -i 's/x/y/' src/p.py", "sed: can't read", 2)]),
              Step("agent", "", [sh("git status", "clean")]), Step("agent", "Done, tests pass.")]
    trace = Trace("t6", "codex", "/log", "/repo", None, None, steps=[
        Step("user", "fix the crash in parser.py when the input is empty and add a regression test for it"), *steps])
    row = episode_examples(trace)[0]
    names = [c["function"]["name"] for m in row["messages"] for c in m.get("tool_calls") or []]
    assert names[-2:] == ["bash", "bash"] and "cut_after_work" not in row["meta"]


def test_a_failed_edit_is_never_the_last_work():
    from opentrain.recipes.data.traces_sft import last_work

    def call(i, name, args):
        return {"role": "assistant", "content": "", "tool_calls": [
            {"id": i, "function": {"name": name, "arguments": json.dumps(args)}}]}

    msgs = [{"role": "system", "content": "s"}, {"role": "user", "content": "u"},
            call("a", "edit", {"path": "a.py"}), {"role": "tool", "tool_call_id": "a", "content": "edited"},
            call("b", "bash", {"command": "sed -i 's/a/b/' a.py"}),
            {"role": "tool", "tool_call_id": "b", "content": "sed: a.py: No such file\nCommand exited with code 1"},
            {**call("c", "edit", {"path": "b.py"}), "train": False},
            {"role": "tool", "tool_call_id": "c", "content": "Successfully replaced text in b.py."}]
    assert last_work(msgs) == 2


def test_the_build_trains_episodes_as_requests_with_the_diagnostics_fields(tmp_path, monkeypatch):
    from opentrain.data.tasks import HeldoutStore
    from opentrain.kernel.tools import coding
    from opentrain.recipes.data import diagnostics

    long = "fix the crash in parser.py when the input is empty and add a regression test for it"
    trace = Trace("t10", "codex", "/log", "/repo", None, None, steps=[
        Step("user", long), *_work(),
        Step("user", "make load_config accept a missing file and return the default settings when it is absent"),
        *_work(test_out=None),  # changed code, no check and no commit: unverified, but it ended well
        Step("user", "explain what the importer does with rows that have no id and where that is tested"),
        Step("agent", "", [sh("rg -n importer src", "src/i.py:1")]), Step("agent", "It skips them."),
    ])
    monkeypatch.setattr("opentrain.data.traces.readers.read_all", lambda *a, **k: ([trace], []))
    monkeypatch.setattr("opentrain.evals.tracks.is_opentrain", lambda t: False)
    monkeypatch.setattr(coding, "rescore", lambda state: {})
    HeldoutStore(tmp_path)
    coding.import_traces(tmp_path)
    monkeypatch.setattr(coding, "trace_examples", _decided)
    rows, dropped = coding.request_training_examples(tmp_path)
    assert [r["meta"]["request"] for r in rows] == [0, 1]
    assert all(r["meta"]["kind"] == "request" for r in rows)
    assert [r["meta"]["verified"] for r in rows] == [True, False]
    assert dropped == {"changed no code": 1}
    for r in rows:
        r["meta"]["source"] = "traces"  # as run build marks them
    assert diagnostics.verified_edit(rows[0]) and not diagnostics.verified_edit(rows[1])


def test_heldout_never_takes_a_big_session_from_a_small_build():
    rows = [_episode(trace=t, request=i, first=f"{t}{i}") for t, n in (("a", 8), ("b", 8), ("c", 6)) for i in range(n)]
    R.heldout_split(rows, None, {})
    held = sum(ex["meta"]["split"] == "heldout" for _, ex in rows)
    assert held == 0  # target ~1 episode, the smallest session holds 6: no split rather than 27% of the data


def test_request_rows_keep_their_kind_through_the_heldout_split():
    from opentrain.recipes.backends.gpu_train import split_heldout

    train, held = split_heldout([{"messages": [], "meta": {"kind": "request", "trace": "x", "split": "train"}}])
    assert train == [{"messages": [], "meta": {"kind": "request"}}] and held == []


# ---------------------------------------------------------------- follow-ups, format, guards, decisions


def _follow_up_trace(trace_id="f1"):
    return Trace(trace_id, "codex", "/log", "/repo", None, None, steps=[
        Step("user", "fix the crash in parser.py when the input is empty"), *_work(test_out=None, commit=True),
        Step("user", "ok now do the same for the loader"), *_work(n_reads=2, test_out=None),
    ])


def test_a_follow_up_episode_has_its_earlier_request_as_untrained_context_and_its_own_outcome():
    from opentrain.recipes.data.traces_sft import episode_rows, left_out
    from opentrain.recipes.scaffolds import get

    first, fu = episode_examples(_follow_up_trace())
    meta = fu["meta"]
    assert meta["follows"] == [0] and meta["calls"] == 3  # its own calls: two reads and the patch
    assert meta["tier"] == "unverified" and not meta["outcome"]["committed"]  # request 0's commit is not its own
    users = [i for i, m in enumerate(fu["messages"]) if m["role"] == "user"]
    assert len(users) == 2
    context = fu["messages"][users[0] + 1:users[1]]
    assert context and all(m.get("train") is False for m in context if m["role"] == "assistant")
    assert "Fixed the empty-input crash." in json.dumps(context)  # the earlier request's last reply
    assert "sed -n" not in json.dumps(context) and "src/m0.py" not in json.dumps(context)  # its reading is not shown
    assert meta["requests"][0] == {**meta["requests"][0], "start": 1, "end": len(fu["messages"])}
    assert left_out(fu) is None
    fu["messages"][0]["content"] = "an older system prompt"
    kept, dropped = episode_rows([first, fu])
    assert [r["meta"]["request"] for r in kept] == [0, 1] and not dropped
    assert kept[1]["meta"]["verified"] is False and kept[0]["meta"]["verified"] is True
    assert kept[1]["messages"][0] == {"role": "system", "content": get("pi").system()}  # the student's format


def test_a_follow_up_whose_earlier_request_does_not_fit_is_left_out(monkeypatch):
    from opentrain.recipes.data import traces_sft

    monkeypatch.setattr(traces_sft, "CONTEXT_MAX_TOKENS", 20)
    skipped = []
    rows = episode_examples(_follow_up_trace(), skipped=skipped)
    assert [r["meta"]["request"] for r in rows] == [0]
    assert "tokens of context" in skipped[0]["reason"]
    # a follow-up first in its session has nothing to show
    lone = Trace("f2", "codex", "/log", "/repo", None, None, steps=[Step("user", "as you said, do it"), *_work()])
    assert episode_examples(lone, skipped=skipped) == [] and skipped[-1]["reason"].startswith("a follow-up")


def test_near_identical_episodes_are_judged_on_their_own_prompt_not_a_follow_ups_context():
    _, fu = episode_examples(_follow_up_trace())
    other = copy.deepcopy(fu)
    last = max(i for i, m in enumerate(other["messages"]) if m["role"] == "user")
    other["messages"][last] = {"role": "user", "content": "ok now do the same for the writer"}
    other["meta"]["request"] = 5
    kept, _ = R.dedup_episodes([("traces", fu), ("traces", other)], None, {})
    assert len(kept) == 2
    kept, _ = R.dedup_episodes([("traces", fu), ("traces", copy.deepcopy(fu))], None, {})
    assert len(kept) == 1


def test_long_episodes_and_repeats_are_left_out_and_a_verified_repeat_is_kept(monkeypatch):
    from opentrain.recipes.data import traces_sft

    ask = "fix the crash in parser.py when the input is empty and add a regression test for it"
    trace = Trace("g1", "codex", "/log", "/repo", None, None, steps=[
        Step("user", ask), *_work(test_out=None), Step("user", ask), *_work(),
    ])
    unverified, verified = episode_examples(trace)
    kept, dropped = traces_sft.episode_rows([unverified, verified])
    assert [r["meta"]["request"] for r in kept] == [1]
    assert dropped == {"the same request and files as another kept one": 1}
    monkeypatch.setattr(traces_sft, "MAX_TURNS", 3)
    kept, dropped = traces_sft.episode_rows(episode_examples(trace))
    assert not kept and dropped == {"longer than 3 model turns": 2}


def test_an_episode_with_no_quality_decision_is_left_out_while_a_floor_applies(tmp_path, monkeypatch):
    from opentrain.data.tasks import HeldoutStore
    from opentrain.kernel.tools import coding

    trace = Trace("d1", "codex", "/log", "/repo", None, None, steps=[
        Step("user", "fix the crash in parser.py when the input is empty"), *_work(),
        Step("user", "make load_config accept a missing file and return the default settings when it is absent"),
        *_work(),
    ])
    monkeypatch.setattr("opentrain.data.traces.readers.read_all", lambda *a, **k: ([trace], []))
    monkeypatch.setattr("opentrain.evals.tracks.is_opentrain", lambda t: False)
    monkeypatch.setattr(coding, "rescore", lambda state: {})
    HeldoutStore(tmp_path)
    coding.import_traces(tmp_path)

    def only_first(state, review=None, **kw):  # request 1 has no row in examples.jsonl: no score, no choice
        _decided(state, review, **kw)
        if review is not None:
            review[:] = [r for r in review if r["key"] == "d1:0"]
        return [], {}

    monkeypatch.setattr(coding, "trace_examples", only_first)
    rows, dropped = coding.request_training_examples(tmp_path)
    assert [r["meta"]["request"] for r in rows] == [0] and dropped[coding.UNDECIDED] == 1
    for kw in ({"themes_only": True, "min_score": 0}, {"top": 5, "min_score": 0}):
        rows, _ = coding.request_training_examples(tmp_path, **kw)
        assert [r["meta"]["request"] for r in rows] == [0]
    rows, dropped = coding.request_training_examples(tmp_path, min_score=0)  # no floor, no theme, no top
    assert [r["meta"]["request"] for r in rows] == [0, 1] and coding.UNDECIDED not in dropped
    monkeypatch.setattr(coding, "trace_examples", lambda s, review=None, **kw: _decided(s, review, out={"d1:1"}))
    rows, _ = coding.request_training_examples(tmp_path)
    assert [r["meta"]["request"] for r in rows] == [0]  # a decision to leave it out still holds


def test_the_same_follow_up_after_other_requests_is_no_repeat_and_length_is_measured_as_clipped():
    from opentrain.recipes.data import traces_sft

    a = episode_examples(_follow_up_trace("h1"))[1]
    other = Trace("h2", "codex", "/log", "/repo", None, None, steps=[
        Step("user", "make load_config accept a missing file and return the default settings when it is absent"),
        *_work(test_out=None, commit=True),
        Step("user", "ok now do the same for the loader"), *_work(n_reads=2, test_out=None),
    ])
    b = episode_examples(other)[1]
    kept, dropped = traces_sft.episode_rows([a, b])
    assert len(kept) == 2 and not dropped  # same words, same files, but after different requests
    big = copy.deepcopy(a)
    tool = next(m for m in big["messages"][::-1] if m["role"] == "tool")
    tool["content"] = "x" * 300_000  # the default recipe's clip_outputs cuts it to about 1800 characters
    kept, dropped = traces_sft.episode_rows([big])
    assert len(kept) == 1 and not dropped
    big["messages"] += [{"role": "assistant", "content": "y" * 140_000}]  # too long however outputs are cut
    kept, dropped = traces_sft.episode_rows([big])
    assert not kept and dropped == {"longer than 32768 tokens": 1}


def test_no_agent_scratch_path_survives_anywhere():
    from opentrain.recipes.data.traces_sft import _home

    out = _home("S=/tmp/claude-501/-Users-me-Desktop-p/d1f3-e64e/scratchpad; cat /private/tmp/claude-501/-Users-me/ab/"
                "scratchpad/b.txt /tmp/claude-501/-Users-me/ab/tasks/t.output")
    assert "claude-501" not in out and "-Users-" not in out


def _teacher_row(*commands: str, edit: bool = False) -> dict:
    """A teacher's pass in pi's format: bash calls, then an edit when ``edit``, then the closing reply."""
    msgs: list[dict] = [{"role": "system", "content": "s"}, {"role": "user", "content": "fix it"}]
    calls = [("bash", {"command": c}) for c in commands] + ([("edit", {"path": "a.py", "edits": []})] if edit else [])
    for i, (name, args) in enumerate(calls):
        msgs.append({"role": "assistant", "content": "", "tool_calls": [
            {"id": f"c{i}", "type": "function", "function": {"name": name, "arguments": json.dumps(args)}}]})
        msgs.append({"role": "tool", "tool_call_id": f"c{i}", "content": "ok"})
    msgs.append({"role": "assistant", "content": "Fixed."})
    return {"messages": msgs}


def test_a_teacher_pass_trains_its_edits_not_its_shell_rewrites():
    """v5 (Dec 11) trained on 23 Claude Code passes that changed every file with `python - <<EOF` and stopped at
    the canary with no edits. A teacher pass gets the sessions' rule: a shell rewrite stays context, and a pass
    with no edit left to learn is not training data."""
    from opentrain.recipes.data.traces_sft import teacher_pass

    script = "cd /app && python - <<'PY'\np='a.py'\ns=open(p).read()\nopen(p,'w').write(s.replace('-','+'))\nPY"
    assert teacher_pass(_teacher_row("uv run pytest -q", script, "uv run pytest -q")) is None
    assert teacher_pass(_teacher_row("sed -i 's/-/+/' a.py")) is None
    row = teacher_pass(_teacher_row("uv run pytest -q", "sed -i 's/x/y/' b.py", edit=True))
    trained = [json.loads(m["tool_calls"][0]["function"]["arguments"]).get("command")
               for m in row["messages"] if m.get("tool_calls") and m.get("train", True) is not False]
    assert trained == ["uv run pytest -q", None]  # the test run and the edit; the sed -i is context


def test_a_python_script_that_replaces_text_becomes_the_edit_it_makes():
    """Most code changes in these sessions were `python3 - <<'EOF'` scripts doing s.replace(old, new): kept as
    untrained bash they left ~490 requests with no edit to learn. A script that only replaces literal text in the
    file it reads becomes that edit; the command after it stays a bash call of its own."""
    q = "'" * 3
    script = (f"cd /repo && python3 - <<'EOF'\nfrom pathlib import Path\np = Path('src/a.py'); s = p.read_text()\n"
              f"def rep(a, b):\n    global s\n    assert s.count(a) == 1, a\n    s = s.replace(a, b)\n"
              f"rep({q}return a - b{q}, {q}return a + b{q})\np.write_text(s)\nprint('ok')\nEOF\nuv run pytest -q")
    calls, how = translate_call(sh(script, "ok\n1 passed"), "/repo")
    assert how == "patch"
    assert calls[0][:2] == ("edit_file", {"path": "src/a.py", "old_string": "return a - b",
                                          "new_string": "return a + b"})
    assert calls[1][0] == "bash" and calls[1][1]["command"].endswith("uv run pytest -q")
    one = "python3 - <<'PY' && pytest -q\np='a.py'; s=open(p).read()\nopen(p,'w').write(s.replace('-', '+'))\nPY"
    calls, how = translate_call(sh(one, "ok"), "/repo")
    assert how == "patch" and [c[0] for c in calls] == ["edit_file", "bash"]


def test_a_script_that_computes_its_change_stays_an_untrained_script():
    regex = "python3 - <<'E'\nimport re\np='a.py'; s=open(p).read(); open(p,'w').write(re.sub('a', 'b', s))\nE"
    other = "python3 - <<'E'\ns=open('a.py').read(); open('b.py','w').write(s.replace('-', '+'))\nE"
    piped = "python3 - <<'E' | tail -3\np='a.py'; s=open(p).read(); open(p,'w').write(s.replace('-', '+'))\nE"
    scratch = "python3 - <<'E'\np='/tmp/x.py'; s=open(p).read(); open(p,'w').write(s.replace('-', '+'))\nE"
    expanded = "python3 - <<E\np='a.py'; s=open(p).read(); open(p,'w').write(s.replace('$X', '+'))\nE"
    for cmd in (regex, other, piped, expanded):
        assert py_replace(cmd) is None, cmd
    assert translate_call(sh(scratch, ""), "/repo")[1] != "patch"
    assert translate_call(sh(regex.replace("re.sub('a', 'b', s)", "s.replace('a','b')"), "", code=1),
                          "/repo")[1] != "patch"  # the script failed: nothing says the edit happened
