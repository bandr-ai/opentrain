"""Picking the best trace examples: a score with evidence (survived in the repo, checks, the next message,
churn), the opt-in judge, repairing a corrected request, the person's in/out choices, and the recipe knob."""

from __future__ import annotations

import json
import subprocess
from datetime import UTC, datetime
from pathlib import Path

import pytest

from opentrain.data.traces import Step, ToolUse, Trace
from opentrain.data.traces.quality import (
    Repos,
    added_lines,
    judge_next_turns,
    key,
    read_overrides,
    score,
    set_override,
    survival,
)
from opentrain.kernel.state import state_dir
from opentrain.kernel.tools.coding import rescore, trace_examples
from opentrain.recipes.data.recipe import DataRecipe
from opentrain.recipes.data.traces_sft import examples

T0 = datetime(2026, 11, 20, 10, 0, tzinfo=UTC)

KEPT = "def page(items, size):\n    return [items[i:i + size] for i in range(0, len(items), size)]\n"


def _git(repo: Path, *args: str) -> None:
    subprocess.run(["git", "-C", str(repo), "-c", "user.email=t@t", "-c", "user.name=t", *args], check=True,
                   capture_output=True)


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    r = tmp_path / "repo"
    r.mkdir()
    (r / "pager.py").write_text("import math\n\n" + KEPT)
    _git(r, "init", "-q")
    _git(r, "add", "-A")
    _git(r, "commit", "-qm", "c")
    return r


def _ex(repo: str, new: str, *, checks=None, pushback=False, interrupted=False, committed=False,
        trace="tr1", request="0", next_prompt="", path="pager.py", **meta) -> dict:
    """A trace example in pi's format whose one edit adds ``new`` to ``path``."""
    args = {"path": path, "edits": [{"oldText": "import math", "newText": "import math\n" + new}]}
    return {"messages": [
        {"role": "system", "content": "pi"},
        {"role": "user", "content": [{"type": "text", "text": "paginate the list"}]},
        {"role": "assistant", "content": "", "tool_calls": [
            {"id": "call_0", "type": "function", "function": {"name": "edit", "arguments": json.dumps(args)}}]},
        {"role": "tool", "tool_call_id": "call_0", "content": "Successfully replaced 1 block(s) in pager.py."},
        {"role": "assistant", "content": "Done."}],
        "meta": {"trace": trace, "request": request, "agent": "claude-code", "repo": repo, "at": "2026-11-20T10:00:00+00:00",
                 "request_at": "2026-01-01T00:00:00+00:00", "next_prompt": next_prompt,
                 "outcome": {"changed_code": True, "committed": committed, "checks": checks, "pushback": pushback,
                             "interrupted": interrupted}, **meta}}


# ---------------------------------------------------------------- evidence and the score


def test_added_lines_are_what_the_edit_put_there_minus_trivia():
    ex = _ex("", KEPT + "}\n")
    assert added_lines(ex) == {"pager.py": ["def page(items, size):",
                                            "return [items[i:i + size] for i in range(0, len(items), size)]"]}


def test_heredoc_writes_count_as_added_lines():
    cmd = ("cd /repo && cat > src/util.py <<'EOF'\ndef helper(value):\n    return value * 2\nEOF\n"
           "tee -a notes.md <<EOF\nremember the cache invalidation\nEOF\n"
           "sed -i 's/a/b/' x.py && cat <<'X' > $D/tmp.sh\necho skipped because the path is a variable\nX")
    ex = {"messages": [{"role": "assistant", "content": "", "tool_calls": [
        {"id": "c", "type": "function", "function": {"name": "bash", "arguments": json.dumps({"command": cmd})}}]}]}
    assert added_lines(ex) == {"src/util.py": ["def helper(value):", "return value * 2"],
                               "notes.md": ["remember the cache invalidation"]}


def test_work_still_in_the_repo_scores_high_and_work_that_is_gone_scores_low(repo):
    repos = Repos()
    kept = _ex(str(repo), KEPT)
    gone = _ex(str(repo), "def paginate(xs, n):\n    return list(chunked(xs, n, strict=True))\n")
    sv = survival(kept, repos)
    assert sv["share"] == 1.0 and sv["lines"] == 2
    hi, lo = score(kept, repos=repos), score(gone, repos=repos)
    assert hi["score"] == 0.75 and any("still in the repo" in r for r in hi["reasons"])
    assert lo["score"] < 0.5 and any("gone from the repo" in r for r in lo["reasons"])


def test_no_repo_is_unknown_not_penalised():
    q = score(_ex("", KEPT))
    assert q["score"] == 0.5 and q["signals"]["survived"]["share"] is None
    assert any("survival unknown" in r for r in q["reasons"])


def test_kept_anywhere_counts_and_files_git_never_had_prove_nothing(repo):
    # uncommitted work in the working copy is kept work
    new = "def fresh_helper(x):\n    return x * 2  # uncommitted\n"
    (repo / "pager.py").write_text((repo / "pager.py").read_text() + new)
    assert survival(_ex(str(repo), new), Repos())["share"] == 1.0
    # a scratch file git never had (or a path relative to some other folder): unknown, not "gone"
    sv = survival(_ex(str(repo), "print('probe the endpoint once')\n", path="probe.py"), Repos())
    assert sv["share"] is None and "git never had" in sv["why"]
    # a file that was committed and then deleted: gone
    (repo / "old.py").write_text("def legacy_entry_point():\n    pass\n")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-qm", "add old")
    _git(repo, "rm", "-q", "old.py")
    _git(repo, "commit", "-qm", "drop old")
    gone = survival(_ex(str(repo), "def legacy_entry_point():\n", path="old.py"), Repos())
    assert gone["share"] == 0.0
    # work merged to the default branch counts even when this checkout is on another branch
    _git(repo, "branch", "-M", "main")
    _git(repo, "checkout", "-q", "-b", "side", "HEAD~2")
    (repo / "pager.py").write_text("import math\n\n" + KEPT + new)  # keep the working copy matching HEAD's file
    _git(repo, "checkout", "-q", "--", "pager.py")
    assert survival(_ex(str(repo), "def legacy_entry_point():\n", path="old.py"), Repos())["share"] == 0.0
    _git(repo, "checkout", "-q", "main")
    (repo / "feature.py").write_text("def merged_feature_flag():\n    return True\n")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-qm", "feature")
    _git(repo, "checkout", "-q", "side")
    assert not (repo / "feature.py").exists()
    sv = survival(_ex(str(repo), "def merged_feature_flag():\n    return True\n", path="feature.py"), Repos())
    assert sv["share"] == 1.0


def test_checks_passed_beats_none_beats_failed():
    s = [score(_ex("", KEPT, checks=c))["score"] for c in ("passed", None, "failed")]
    assert s[0] > s[1] > s[2] and s[2] < 0.5


def test_pushback_and_the_judge():
    regex = score(_ex("", KEPT, pushback=True))
    # a keyword match is weak evidence: -0.1, where the judge saying corrected is -0.35
    assert regex["score"] == 0.4 and any("reads like a correction" in r for r in regex["reasons"])
    # the judge's verdict replaces the keyword prior
    assert score(_ex("", KEPT, pushback=True), verdict="accepted")["score"] == 0.6
    assert score(_ex("", KEPT), verdict="corrected")["score"] < 0.5


def test_churn_and_failing_checks_cost():
    ms = [{"kind": "churn", "detail": "edited pager.py 6 times"}, {"kind": "tool_errors", "detail": "5 tool calls errored"}]
    q = score(_ex("", KEPT), moments=ms)
    assert q["score"] == 0.35 and "edited pager.py 6 times" in " ".join(q["reasons"])


def test_the_judge_is_batched_and_parsed_by_number():
    exs = [_ex("", KEPT, request=str(i), next_prompt=p) for i, p in enumerate(["thanks, next", "no that's wrong", "hm"])]
    exs.append(_ex("", KEPT, request="9"))  # no next message: never sent
    calls = []

    def fake(model, msgs):
        calls.append(msgs[1]["content"])
        n = msgs[1]["content"].count("Next message:")
        return "\n".join(f"{i + 1}: " + ["ACCEPTED", "CORRECTED", "UNCLEAR"][(len(calls) - 1) * 2 + i] for i in range(n))

    v = judge_next_turns(exs, complete=fake, batch=2)
    assert len(calls) == 2 and "paginate the list" in calls[0]
    assert v == {"tr1:0": "accepted", "tr1:1": "corrected", "tr1:2": "unclear"}


# ---------------------------------------------------------------- choosing: threshold, order, the person's picks


def _state(tmp_path: Path, rows: list[dict]) -> Path:
    state = tmp_path / "state" / ".opentrain"
    (state / "traces").mkdir(parents=True)
    (state / "traces" / "examples.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    return state


def test_trace_examples_keep_the_best_first_and_say_why_the_rest_are_out(tmp_path, repo):
    rows = [_ex(str(repo), KEPT, request="0", checks="passed"),            # 0.9
            _ex("", KEPT, request="1"),                                     # 0.5
            _ex("", KEPT, request="2", pushback=True)]                      # 0.4
    state = _state(tmp_path, rows)
    review: list[dict] = []
    keep, dropped = trace_examples(state, review=review)
    assert [r["meta"]["key"] for r in keep] == ["tr1:0", "tr1:1"] and keep[0]["meta"]["quality"] == 0.9
    assert dropped == {"scored below 0.5 (weak evidence it was good work)": 1}
    assert {r["key"]: r["out"] for r in review}["tr1:2"].startswith("scored below")

    keep, dropped = trace_examples(state, top=1)
    assert [r["meta"]["key"] for r in keep] == ["tr1:0"] and dropped["past the top 1 by score"] == 1
    assert len(trace_examples(state, min_score=0.0)[0]) == 3

    set_override(state, "tr1:2", "in")
    set_override(state, "tr1:0", "out")
    keep, dropped = trace_examples(state)
    assert [r["meta"]["key"] for r in keep] == ["tr1:2", "tr1:1"]  # chosen first, whatever its score
    assert dropped == {"you left it out": 1}
    set_override(state, "tr1:0", None)
    assert read_overrides(state) == {"tr1:2": "in"}


def test_rescore_saves_scores_and_the_judge_verdicts(tmp_path):
    rows = [_ex("", KEPT, request="0", next_prompt="no, wrong file"), _ex("", KEPT, request="1", next_prompt="great")]
    state = _state(tmp_path, rows)
    out = rescore(state, judge=True, complete=lambda m, msgs: "1: CORRECTED\n2: ACCEPTED")
    assert out["judged"] == 2 and out["examples"] == 2
    saved = json.loads((state / "traces" / "quality.json").read_text())
    assert saved["tr1:0"]["score"] < 0.5 < saved["tr1:1"]["score"]
    assert [r["meta"]["key"] for r in trace_examples(state)[0]] == ["tr1:1"]


def test_the_recipe_sets_the_trace_floor_and_keeps_old_hashes():
    assert DataRecipe.parse({}).hash() == DataRecipe.parse({"traces": {}}).hash()
    r = DataRecipe.parse({"traces": {"min_score": 0.7, "top": 50}})
    assert r.traces == {"min_score": 0.7, "top": 50} and r.hash() != DataRecipe.parse({}).hash()
    for bad in ({"min_score": 2}, {"top": 0}, {"nope": 1}):
        with pytest.raises(ValueError):
            DataRecipe.parse({"traces": bad})


# ---------------------------------------------------------------- repair


def tu(kind: str, name: str, output: str = "", **args) -> ToolUse:
    return ToolUse(id=f"t{abs(hash((kind, name, str(args)))) % 10**6}", name=name, kind=kind, args=args, output=output)


def _trace(*steps: Step) -> Trace:
    return Trace(trace_id="tr9", agent="claude-code", path="/x.jsonl", cwd="/repo", started_at=T0, ended_at=T0,
                 steps=list(steps))


def test_a_corrected_request_is_repaired_with_the_path_that_worked():
    t = _trace(
        Step("user", "add a retry to the fetcher", at=T0),
        Step("agent", "", [tu("edit", "Edit", "ok", path="/repo/net.py", old="def get(u):", new="def get(u):\n    sleep_forever()  # wrong idea")]),
        Step("user", "no, that's wrong: use the backoff helper in retry.py"),
        Step("agent", "", [tu("read", "Read", "def backoff(n): ...", path="/repo/retry.py")]),
        Step("agent", "", [tu("edit", "Edit", "ok", path="/repo/fetch.py", old="return get(u)", new="return backoff_call(get, u)")]),
        Step("agent", "", [tu("shell", "Bash", "3 passed", command="pytest -q")]),
        Step("agent", "Wired the fetcher through backoff."),
        Step("user", "perfect, thanks"),
    )
    good, skipped = examples(t)
    rep = [g for g in good if g["meta"].get("repaired")]
    assert len(rep) == 1
    ex = rep[0]
    m = ex["meta"]
    assert m["request"] == "0" and key(m) == "tr9:0:repaired" and m["repaired"]["fix_request"] == 1
    assert "backoff helper" in m["repaired"]["correction"] and m["outcome"]["pushback"] is False
    assert m["next_prompt"] == "perfect, thanks"
    msgs = ex["messages"]
    assert msgs[1]["content"][0]["text"] == "add a retry to the fetcher"  # the original request
    text = json.dumps(msgs)
    assert "sleep_forever" not in text and "no, that's wrong" not in text and "backoff_call" in text
    calls = [c["id"] for mm in msgs for c in mm.get("tool_calls") or []]
    results = [mm["tool_call_id"] for mm in msgs if mm["role"] == "tool"]
    assert calls == results and len(calls) == 3  # every call has its result, in order
    q = score(ex)
    assert q["score"] >= 0.5 and any("repaired" in r for r in q["reasons"])
    # the wrong attempt itself is still there, and scores low
    wrong = next(g for g in good if g["meta"]["request"] == "0" and not g["meta"].get("repaired"))
    assert score(wrong)["score"] < 0.5 and wrong["meta"]["next_prompt"].startswith("no, that's wrong")


def test_no_repair_when_the_fix_rewrites_what_the_wrong_turn_added():
    t = _trace(
        Step("user", "add a retry to the fetcher"),
        Step("agent", "", [tu("edit", "Edit", "ok", path="/repo/net.py", old="def get(u):", new="def get(u):\n    sleep_forever()  # wrong idea")]),
        Step("user", "no, that's wrong"),
        Step("agent", "", [tu("edit", "Edit", "ok", path="/repo/net.py", old="    sleep_forever()  # wrong idea", new="    backoff()")]),
        Step("user", "ok good"),
    )
    good, skipped = examples(t)
    assert not any(g["meta"].get("repaired") for g in good)
    assert any(s["reason"].startswith("repair: the fix edits what the wrong turn added") for s in skipped)


def test_the_data_tab_api_lists_scores_and_takes_the_persons_choice(live):
    state = state_dir(live.proj)
    (state / "traces").mkdir(parents=True, exist_ok=True)
    rows = [_ex("", KEPT, request="0", checks="passed"), _ex("", KEPT, request="1", pushback=True)]
    (state / "traces" / "examples.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    c = live.client(live.proj)
    r = c.get("/api/traces/examples")
    assert r["total"] == 2 and r["kept"] == 1 and [x["key"] for x in r["rows"]] == ["tr1:0", "tr1:1"]
    low = r["rows"][1]
    assert not low["in"] and low["why_out"].startswith("scored below") and low["ask"] == "paginate the list"
    assert c.post("/api/traces/override", {"key": "tr1:1", "choice": "in"}) == {"key": "tr1:1", "choice": "in"}
    r = c.get("/api/traces/examples")
    assert r["kept"] == 2 and r["rows"][1]["choice"] == "in" and r["rows"][1]["in"]
    one = c.get("/api/traces/examples/tr1:1")
    assert one["score"] < 0.5 and one["messages"][1]["role"] == "user"
