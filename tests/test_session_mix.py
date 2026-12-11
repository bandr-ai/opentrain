"""More of the person's own requests, without moving what the student is scored on.

A follow-up ("ok now do the same for dicts") that changed code and ended well comes back with the requests it
follows as context nobody trains on; investigation and chat still never come in. Every request row is in the
student's exact format, long ones and repeats are left out, the person's requests are at most half of a set that
has teacher passes, and the eval's seen-in-training checks see the context too.

The fixture follows a real session of the Dec 10 rehearsal: a request that edits, passes and commits; a short
follow-up that edits and passes; an investigation; a "yes do that" that edits with no check after it."""
from __future__ import annotations

import json
import types
from pathlib import Path

import pytest

from opentrain.data.traces import Step, ToolUse, Trace
from opentrain.recipes.data import diagnostics, traces_sft
from opentrain.recipes.data.traces_sft import LEANS, examples, request_rows, session_examples


def _shell(i, cmd, out, code=0):
    return ToolUse(i, "Bash", "shell", {"command": cmd}, out, exit_code=code)


def _edit(i, path, old, new):
    return ToolUse(i, "Edit", "edit", {"path": f"/repo/{path}", "old": old, "new": new}, "ok")


def _trace(trace_id="s1") -> Trace:
    return Trace(trace_id, "claude-code", "/log", "/repo", None, None, steps=[
        Step("user", "Make the config parser accept trailing commas in lists, and add a test for it in "
                     "tests/test_parser.py"),
        Step("agent", "Reading the parser.", [ToolUse("r", "Read", "read", {"path": "/repo/parser.py"},
                                                      "def parse(): ...")]),
        Step("agent", "", [_edit("e", "parser.py", "items = split(text)", "items = split(text.rstrip(','))")]),
        Step("agent", "", [_shell("t", "uv run pytest -q tests/test_parser.py", "3 passed in 0.1s")]),
        Step("agent", "", [_shell("c", "git commit -am 'trailing commas'", "[main 1a2b3c] trailing commas")]),
        Step("agent", "Done: parse() drops a trailing comma before splitting a list. Want dicts too?"),
        # 1: a follow-up that edits and passes its tests
        Step("user", "ok now do the same for dicts"),
        Step("agent", "", [_edit("e2", "parser.py", "pairs = split(text)", "pairs = split(text.rstrip(','))")]),
        Step("agent", "", [_shell("t2", "uv run pytest -q", "4 passed in 0.1s")]),
        Step("agent", "Dicts take trailing commas now."),
        # 2: investigation, no edit
        Step("user", "Find out why the nightly export job takes forty minutes on staging and tell me what is slow"),
        Step("agent", "", [_shell("g", "rg -n export jobs/", "jobs/export.py:12: def run()")]),
        Step("agent", "The export reads every row twice: once to count and once to write. I can stream it."),
        # 3: "yes do that": edits, no check after, ended well
        Step("user", "yes do that"),
        Step("agent", "<thinking>stream rows</thinking>Streaming the rows.",
             [_edit("e3", "jobs/export.py", "rows = list(read())", "rows = read()")]),
        Step("agent", "Done, it streams now."),
    ])


@pytest.fixture
def built(monkeypatch):
    monkeypatch.setattr("opentrain.recipes.data.traces_sft.work_root", lambda _: "/repo")
    t = _trace()
    rows, _ = examples(t, edits_only=False)
    return rows, session_examples(t)


def _user_texts(ex):
    return [traces_sft._text(m["content"]) for m in ex["messages"] if m["role"] == "user"]


def test_follow_ups_come_back_with_the_requests_they_follow_as_untrained_context(built):
    rows, sessions = built
    kept, dropped = request_rows(rows, sessions)
    assert dropped == {"changed no code": 1}  # the investigation stays out
    by = {r["meta"]["request"]: r for r in kept}
    assert set(by) == {"0", "1", "3"}
    assert "follows" not in by["0"]["meta"]
    fu = by["1"]
    assert fu["meta"]["follows"] == [0]
    assert _user_texts(fu)[0].startswith("Make the config parser") and _user_texts(fu)[-1] == "ok now do the same for dicts"
    second = max(i for i, m in enumerate(fu["messages"]) if m["role"] == "user")
    context = fu["messages"][2:second]
    assert all(m.get("train") is False for m in context if m["role"] == "assistant")
    text = json.dumps(context)
    assert "text.rstrip(',')" in text  # the earlier request's edit, as context
    assert "Want dicts too?" in text  # and its last reply to the person
    assert "Reading the parser" not in text and "pytest" not in text  # reading around and tests are left out
    work = fu["messages"][second + 1:]
    assert all(m.get("train", True) for m in work if m["role"] == "assistant")
    assert "pairs = split" in json.dumps(work) and work[-1] == {"role": "assistant", "content": "Done."}
    # "yes do that" follows the investigation and, before it, the dicts request (three at most)
    yes = by["3"]
    assert yes["meta"]["follows"] == [0, 1, 2]
    assert "reads every row twice" in json.dumps(yes["messages"])
    assert "rg -n export" not in json.dumps(yes["messages"])  # the investigation's commands are not shown


def test_a_follow_up_counts_as_verified_only_on_its_own_work(built):
    rows, sessions = built
    kept, _ = request_rows(rows, sessions)
    by = {r["meta"]["request"]: r for r in kept}
    assert by["1"]["meta"]["verified"] is True  # its own tests passed
    assert by["3"]["meta"]["verified"] is False  # ended well, but nothing checked it; request 0's commit is not its
    for r in kept:
        r["meta"]["source"] = "traces"  # as run build marks them
    assert not diagnostics.verified_edit(by["3"]) and diagnostics.verified_edit(by["1"])
    # its edits are its own: the context's edit (request 0, masked) does not make a follow-up an edit
    own = by["1"]["messages"]
    second = max(i for i, m in enumerate(own) if m["role"] == "user")
    no_edit = {**by["1"], "messages": [*own[:second + 1], {"role": "assistant", "content": "Done."}]}
    assert not diagnostics.verified_edit(no_edit)


def test_without_sessions_follow_ups_stay_out_as_before(built):
    rows, _ = built
    kept, dropped = request_rows(rows)
    assert [r["meta"]["request"] for r in kept] == ["0"]
    assert dropped == {"changed no code": 1, LEANS: 2}


def test_a_follow_up_whose_earlier_request_is_missing_or_too_long_is_dropped(built, monkeypatch):
    rows, sessions = built
    first = sessions[0]
    trimmed = {**first, "meta": {**first["meta"], "requests": [r for r in first["meta"]["requests"]
                                                              if r["request"] != 2]}}
    kept, dropped = request_rows(rows, [trimmed])
    assert {r["meta"]["request"] for r in kept} == {"0", "1"}
    assert any("left out of its session" in k for k in dropped)
    monkeypatch.setattr(traces_sft, "CONTEXT_MAX_TOKENS", 20)
    kept, dropped = request_rows(rows, sessions)
    assert {r["meta"]["request"] for r in kept} == {"0"}
    assert sum(n for k, n in dropped.items() if "tokens of context" in k) == 2


def test_a_first_request_that_points_back_has_nothing_to_show_and_stays_out(monkeypatch):
    monkeypatch.setattr("opentrain.recipes.data.traces_sft.work_root", lambda _: "/repo")
    t = Trace("s2", "claude-code", "/log", "/repo", None, None, steps=[
        Step("user", "as you said, move the retry loop into the client"),
        Step("agent", "", [_edit("e", "client.py", "a", "b")]),
        Step("agent", "", [_shell("t", "uv run pytest -q", "1 passed")]),
    ])
    rows, _ = examples(t, edits_only=False)
    assert request_rows(rows, session_examples(t)) == ([], {LEANS: 1})


def test_request_rows_are_in_the_students_exact_format(built):
    """Same system prompt and tools as a teacher's pi pass and as pi at eval; no reasoning text; tool output
    clipped as the runtime clips it; stale system prompts and tools from an older import replaced."""
    from opentrain.evals.runtime.direct import MAX_OUTPUT
    from opentrain.recipes.data.sft import _pi_example
    from opentrain.recipes.scaffolds import get

    rows, sessions = built
    rows[0]["messages"][0]["content"] = "an older pi system prompt"
    rows[0]["tools"] = []
    rows[0]["messages"][3]["content"] = "x" * (3 * MAX_OUTPUT)  # the read's result, as an old import kept it
    rows[0]["messages"][2]["reasoning_content"] = "let me think"
    kept, _ = request_rows(rows, sessions)
    teacher, _ = _pi_example([{"role": "user", "content": "t"}, {"role": "assistant", "content": "",
                              "tool_calls": [{"id": "1", "function": {"name": "bash", "arguments": "{}"}}]}], "t")
    sc = get("pi")
    for ex in kept:
        assert ex["messages"][0] == teacher["messages"][0] == {"role": "system", "content": sc.system()}
        assert ex["tools"] == teacher["tools"] == sc.tools and ex["scaffold"] == "pi"
        names = {c["function"]["name"] for m in ex["messages"] for c in m.get("tool_calls") or []}
        assert names <= sc.tool_names
        for m in ex["messages"]:
            assert not {"reasoning_content", "reasoning", "thinking"} & set(m)
            assert "<thinking>" not in json.dumps(m)
            if m["role"] == "tool":
                assert len(traces_sft._text(m["content"])) <= MAX_OUTPUT + 200
    yes = next(r for r in kept if r["meta"]["request"] == "3")
    assert any(m.get("content") == "Streaming the rows." for m in yes["messages"])


def test_long_requests_and_repeats_are_left_out(built, monkeypatch):
    rows, sessions = built
    twin = json.loads(json.dumps(rows[0]))
    twin["meta"]["trace"] = "s9"  # the same request, edits to the same file, in another session
    kept, dropped = request_rows([rows[0], twin], sessions)
    assert len(kept) == 1 and dropped == {"the same request and files as another kept one": 1}
    monkeypatch.setattr(traces_sft, "MAX_TURNS", 2)
    kept, dropped = request_rows([rows[0]], sessions)
    assert not kept and dropped == {"longer than 2 model turns": 1}


def _row(source, verified=True, size=1):
    call = {"name": "edit", "arguments": json.dumps({"path": "a.py", "edits": [{"oldText": "a", "newText": "b" * size}]})}
    return {"messages": [{"role": "system", "content": "s"}, {"role": "user", "content": "do it"},
                         {"role": "assistant", "content": "", "tool_calls": [{"id": "1", "function": call}]},
                         {"role": "tool", "tool_call_id": "1", "content": "ok"},
                         {"role": "assistant", "content": "Done."}],
            "meta": {"source": source, "verified": verified}}


def test_requests_are_at_most_half_of_a_set_with_teacher_passes():
    teacher = [("attempts", _row("attempts")) for _ in range(4)]
    mine = [("traces", _row("traces", verified=False)) for _ in range(3)] + \
           [("traces", _row("traces")) for _ in range(5)]
    out, left = diagnostics.cap_sessions(teacher + mine)
    assert left == 4 and sum(s == "traces" for s, _ in out) == 4
    assert all(diagnostics.verified_edit(ex) for s, ex in out if s == "traces")  # verified ones first
    d = diagnostics.report([ex for _, ex in out])
    assert d["mix"]["traces"]["examples"] == d["mix"]["attempts"]["examples"] == 4
    assert d["mix"]["traces"]["loss_tokens"] <= d["mix"]["attempts"]["loss_tokens"]
    # by loss tokens too: one long request may not outweigh the teacher's passes
    out, left = diagnostics.cap_sessions(teacher + [("traces", _row("traces", size=4000))])
    assert left == 1 and not [s for s, _ in out if s == "traces"]
    # no teacher passes: nothing capped; a share of 1 turns the cap off
    assert diagnostics.cap_sessions(mine) == (mine, 0)
    assert diagnostics.cap_sessions(teacher + mine, 1.0) == (teacher + mine, 0)


def test_recipe_sets_the_share():
    from opentrain.recipes.data.recipe import DataRecipe

    assert DataRecipe.parse({"traces": {"max_share": 0.3}}).traces == {"max_share": 0.3}
    with pytest.raises(ValueError, match="max_share"):
        DataRecipe.parse({"traces": {"max_share": 0}})
    assert DataRecipe.parse({}).hash() == DataRecipe.parse(None).hash()  # the default keeps old recipes' hash


def _state(tmp_path, built):
    from opentrain.kernel.state import ensure

    rows, sessions = built
    state = ensure(tmp_path)
    (state / "traces").mkdir(parents=True, exist_ok=True)
    for r in rows:
        r["meta"]["repo"] = ""
    (state / "traces" / "examples.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    (state / "traces" / "sessions.jsonl").write_text("".join(json.dumps(r) + "\n" for r in sessions))
    return state


def test_build_brings_follow_ups_back_reports_the_mix_and_the_eval_sees_their_context(tmp_path, built):
    from opentrain.data.eval_pick import seen, training_index
    from opentrain.kernel.integrity import ngrams
    from opentrain.kernel.trainfile import Trainfile
    from opentrain.recipes.service import RunService

    state = _state(tmp_path, built)
    srv = RunService(state, "trainer", None, tf=Trainfile(trainer="fake"))
    out = srv.t_data_build([], traces="all")
    assert out["examples"] == 3 and out["from_traces"] == 3
    assert out["traces_left_out"] == {"changed no code": 1}
    d = out["diagnostics"]
    assert d["follow_ups"] == 2 and d["mix"]["traces"]["examples"] == 3 and d["mix"]["traces"]["loss_tokens"] > 0
    assert d["session_cap"] == {"max_share": 0.5, "left_out": 0}  # no teacher passes: no cap
    assert d["verified_edits"] == 2
    # the eval's seen check reads the context: an answer only request 0 wrote counts as seen, by its lines too
    data = Path(out["file"])
    follow_up = next(json.loads(ln) for ln in data.read_text().splitlines() if '"follows": [0]' in ln)
    data.write_text(json.dumps(follow_up) + "\n")
    sessions, text = training_index(state)
    assert "s1" in sessions
    task = types.SimpleNamespace(source_session=None, meta={}, start_patch="--- a\n+++ b\n-        items = split(text.rstrip(','))\n",
                                 repo="", base_commit="", reference_commit="", test_files=[])
    assert seen(task, set(), text).startswith("1 of 1")
    # and the held-out overlap check reads every byte of the file, context included
    assert ngrams("Make the config parser accept trailing commas in lists, and add a test") & ngrams(data.read_text())


def test_a_follow_up_whose_context_holds_a_sealed_answer_is_held_back(tmp_path, built, monkeypatch):
    from opentrain.kernel.tools import coding

    state = _state(tmp_path, built)

    class Held:  # parser.py is a sealed task's file; only the follow-ups' context shows request 0 editing it
        def reason(self, trace, repo, when, ex):
            context = [m for m in ex["messages"] if m.get("train") is False]
            return "edits a sealed task's files after its work began" if "parser.py" in json.dumps(context) else None

    kept, dropped = coding.request_training_examples(state, min_score=0.0, held=Held())
    assert [r["meta"]["request"] for r in kept] == ["0"]
    assert dropped["follow-up context: edits a sealed task's files after its work began"] == 2


def test_decontamination_reads_every_user_turn_of_a_follow_up(built):
    from opentrain.recipes.data.recipe import decontaminate

    rows, sessions = built
    kept, _ = request_rows(rows, sessions)
    fu = next(r for r in kept if r["meta"].get("follows") == [0])
    sealed = ["Make the config parser accept trailing commas in lists, and add a test for it"]
    out, _ = decontaminate([("traces", fu)], None, {"sealed_texts": sealed})
    assert out == []  # the sealed instruction is only in the context, and it still takes the row out
