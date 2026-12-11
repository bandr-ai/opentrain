"""Data recipes: each step says what it dropped and why; the mix samples sources to their weights."""

from __future__ import annotations

import json

import pytest

from opentrain.recipes.data.recipe import DataRecipe, apply


def ex(user: str, calls: list[tuple[str, dict, str]] | None = None, turns: int = 1) -> dict:
    msgs = [{"role": "system", "content": "s"}, {"role": "user", "content": [{"type": "text", "text": user}]}]
    for i, (name, args, result) in enumerate(calls or [("edit", {"path": "a.py"}, "ok")]):
        msgs.append({"role": "assistant", "content": "", "tool_calls": [
            {"id": f"c{i}", "type": "function", "function": {"name": name, "arguments": json.dumps(args)}}]})
        msgs.append({"role": "tool", "tool_call_id": f"c{i}", "content": result})
    msgs += [{"role": "assistant", "content": "done"}] * (turns - 1)
    return {"messages": msgs}


def test_each_filter_drops_what_it_names_and_reports_it():
    loop = [("bash", {"command": "pytest"}, "1 failed")] * 3
    rows = [("traces", ex("fix the parser")), ("traces", ex("fix the parser")),  # a duplicate
            ("attempts", ex("make the retry idempotent in the payments webhook handler today")),  # sealed twin
            ("traces", ex("speed up the cache", loop)),  # a loop
            ("public", ex("long one", turns=200)),  # too many turns
            ("public", ex("read only", [("read", {"path": "a.py"}, "x")]))]
    recipe = DataRecipe.parse({"filters": ["dedup", "decontaminate", "drop_tool_loops", "max_turns:80", "edits_only"]})
    kept, report = apply(recipe, rows, {"sealed_texts": [
        "Please make the retry idempotent in the payments webhook handler today so it stops double charging"]})
    assert [r[1]["messages"][1]["content"][0]["text"] for r in kept] == ["fix the parser"]
    dropped = {s["step"]: s["dropped"] for s in report["steps"][1:]}
    assert dropped == {"dedup": 1, "decontaminate": 1, "drop_tool_loops": 1, "max_turns:80": 1, "edits_only": 1}
    assert report["out"] == {"traces": 1} and len(report["recipe_hash"]) == 12


def test_generated_tasks_opening_sentence_alone_does_not_make_a_pass_repeat_a_sealed_task():
    from opentrain.data.synth import instruction

    sealed = [instruction([f"tests/test_eval.py::test_balance_is_set_through_the_focus_step_{i}"], "")
              for i in ("one", "two", "three")]
    other = ("attempts", ex(instruction(["tests/test_cache.py::test_entries_expire_after_their_time_to_live"], "")))
    twin = ("attempts", ex(instruction(["tests/test_eval.py::test_balance_is_set_through_the_focus_step_two"], "")))
    kept, report = apply(DataRecipe.parse({"filters": ["decontaminate"]}), [other, twin], {"sealed_texts": sealed})
    # the shared opening matches every generated task; only the task's own failing tests can repeat a sealed one
    assert kept == [other] and report["steps"][1]["dropped"] == 1


def test_the_mix_samples_each_source_to_its_weight():
    rows = [("traces", ex(f"t{i}")) for i in range(40)] + [("public", ex(f"p{i}")) for i in range(100)]
    kept, report = apply(DataRecipe.parse({"filters": [], "mix": {"traces": 0.8, "public": 0.2}}), rows)
    assert report["out"] == {"traces": 40, "public": 10}  # traces cap the total: 40 / 0.8 = 50


def test_a_bad_recipe_is_refused_with_what_is_allowed():
    with pytest.raises(ValueError, match="unknown filter"):
        DataRecipe.parse({"filters": ["shuffle"]})
    with pytest.raises(ValueError, match="mix weights"):
        DataRecipe.parse({"mix": {"web": 1}})
    assert DataRecipe.parse(None).hash() == DataRecipe.parse({}).hash()


def test_decontaminate_ignores_the_line_every_generated_task_shares_but_still_drops_a_sealed_twin():
    from opentrain.data.synth import instruction

    def task(test, err):
        return instruction([f"tests/{test}"], f"E   {err}")

    sealed = [task("test_store.py::test_head_returns_latest", "AssertionError: assert None == 3"),
              task("test_replay.py::test_norm_strips_spaces", "AssertionError: assert 'a b' == 'ab'"),
              task("test_cost.py::test_cost_settings_default", "KeyError: 'gpu'")]
    own = task("test_loop.py::test_resume_after_crash", "AssertionError: assert 0 == 2")
    twin = task("test_store.py::test_head_returns_latest", "AssertionError: assert None == 3")
    rows = [("attempts", ex(own)), ("attempts", ex(twin))]
    kept, report = apply(DataRecipe.parse({"filters": ["decontaminate"]}), rows, {"sealed_texts": sealed})
    assert [r[1]["messages"][1]["content"][0]["text"] for r in kept] == [own]
    kept, _ = apply(DataRecipe.parse({"filters": ["decontaminate"]}), rows[:1], {"sealed_texts": sealed[:1]})
    assert len(kept) == 1   # one sealed task: its opening line alone still matches nothing


def test_a_build_can_keep_one_teach_rounds_passes_by_model_and_time(tmp_path):
    """A second teach round after a fix must be trainable on its own: `attempts.models` and `attempts.since`
    keep only that round's passes; an older attempt without a saved time counts by its file's time."""
    import json
    import os

    from opentrain.evals.sample import load_attempts, save_attempt
    from opentrain.kernel.plugs import Attempt

    old = save_attempt(tmp_path, Attempt("t1", "teacher:claude-local", True, 1.0), 0)
    raw = json.loads(old.read_text())
    raw.pop("created")  # written before attempts kept their time
    old.write_text(json.dumps(raw))
    os.utime(old, (1000.0, 1000.0))
    save_attempt(tmp_path, Attempt("t1", "teacher:claude-local:sonnet", True, 1.0, created=5000.0), 1)
    save_attempt(tmp_path, Attempt("t2", "teacher:claude-local:sonnet", True, 1.0, created=9000.0), 0)
    atts = load_attempts(tmp_path)
    assert [a.created for a in atts] == [1000.0, 5000.0, 9000.0]
    r = DataRecipe.parse({"attempts": {"models": "teacher:claude-local:sonnet", "since": 6000}})
    assert [(a.task_id, a.created) for a in atts if r.keeps(a)] == [("t2", 9000.0)]
    assert all(DataRecipe.parse({}).keeps(a) for a in atts)
    assert DataRecipe.parse({}).hash() == DataRecipe.parse({"attempts": {}}).hash()  # old recipes keep their hash
    assert DataRecipe.parse({"attempts": {"since": "2026-12-11T21:30"}}).attempts["since"] > 0
    with pytest.raises(ValueError, match="attempts takes"):
        DataRecipe.parse({"attempts": {"job": "x"}})


def _request(prompt, *turns, tier="verified", edits=True):
    msgs = [{"role": "system", "content": "pi"}, {"role": "user", "content": prompt}]
    for i, (name, args, out) in enumerate(turns):
        msgs.append({"role": "assistant", "content": "", "tool_calls": [
            {"id": f"c{i}", "type": "function", "function": {"name": name, "arguments": json.dumps(args)}}]})
        msgs.append({"role": "tool", "tool_call_id": f"c{i}", "content": out})
    msgs.append({"role": "assistant", "content": "Done."})
    return ("traces", {"id": prompt[:10], "messages": msgs, "meta": {"kind": "request", "tier": tier, "edits": edits}})


def test_a_request_that_leans_on_an_unseen_chat_is_left_out():
    from opentrain.recipes.data.recipe import self_contained

    real = _request("The slug helper keeps double spaces; make it squash them and add a test for it")
    rows = [_request("yes do it"), _request("[assistant-quote-1] like wtf\n\n<assistant_citations>a long quoted "
                                            "earlier reply that says a great many things</assistant_citations>"),
            _request('bro see this [Attached image "Screenshot.png" is saved at: ~/x.png] fix it now'), real]
    kept, _ = self_contained(rows, None, {})
    assert kept == [real]


def test_a_command_that_only_works_on_this_machine_is_context_not_learned():
    from opentrain.recipes.data.recipe import host_only

    row = _request("The slug helper keeps double spaces; make it squash them please",
                   ("bash", {"command": "gh pr view 12"}, "..."),
                   ("bash", {"command": "cat /tmp/scratch/notes.txt"}, "..."),
                   ("bash", {"command": "uv run pytest tests/test_slug.py"}, "1 passed"))
    (_, ex), = host_only([row], None, {})[0]
    trained = [m["tool_calls"][0]["function"]["arguments"] for m in ex["messages"]
               if m["role"] == "assistant" and m.get("tool_calls") and m.get("train", True) is not False]
    assert trained == [json.dumps({"command": "uv run pytest tests/test_slug.py"})]


def test_an_edit_of_text_the_row_never_shows_is_context_and_a_row_left_without_an_edit_goes():
    from opentrain.recipes.data.recipe import seen_edits

    edit = ("edit", {"path": "slug.py", "edits": [{"oldText": "return text.strip().lower()",
                                                   "newText": "return ' '.join(text.split()).lower()"}]}, "ok")
    seen = _request("The slug helper keeps double spaces; make it squash them please",
                    ("read", {"path": "slug.py"}, "def slug(text):\n    return text.strip().lower()\n"), edit)
    blind = _request("The slug helper keeps double spaces; make it squash them please", edit)
    kept, _ = seen_edits([seen, blind], None, {})
    assert kept == [seen]
    assert all(m.get("train", True) is not False for m in seen[1]["messages"] if m["role"] == "assistant")
