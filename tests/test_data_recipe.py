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


def test_the_mix_samples_each_source_to_its_weight():
    rows = [("traces", ex(f"t{i}")) for i in range(40)] + [("public", ex(f"p{i}")) for i in range(100)]
    kept, report = apply(DataRecipe.parse({"filters": [], "mix": {"traces": 0.8, "public": 0.2}}), rows)
    assert report["out"] == {"traces": 40, "public": 10}  # traces cap the total: 40 / 0.8 = 50


def test_a_mix_one_source_caps_says_which_and_can_repeat_that_source_instead():
    rows = [("attempts", ex(f"a{i}")) for i in range(5)] + [("traces", ex(f"t{i}")) for i in range(200)]
    mix = {"attempts": 0.5, "traces": 0.5}
    kept, report = apply(DataRecipe.parse({"filters": [], "mix": mix}), rows)
    assert report["out"] == {"attempts": 5, "traces": 5}
    said = next(w for w in report["warnings"] if w.startswith("mix"))
    assert "mix kept 10 of 205 rows; source attempts capped it" in said and "upsample: true" in said
    up = DataRecipe.parse({"filters": [], "mix": mix, "upsample": True})
    kept, report = apply(up, rows)
    assert report["out"] == {"attempts": 200, "traces": 200}
    assert len({id(ex) for s, ex in kept if s == "attempts"}) == 5  # every attempt in, then drawn again
    mixed = report["steps"][-1]
    assert mixed["repeated"] == {"attempts": 195} and not any(w.startswith("mix") for w in report.get("warnings", []))
    assert up.hash() != DataRecipe.parse({"filters": [], "mix": mix}).hash()
    assert "upsample" not in DataRecipe.parse({"filters": [], "mix": mix}).to_dict()  # older hashes kept
    with pytest.raises(ValueError, match="upsample is true"):
        DataRecipe.parse({"upsample": "yes"})


def test_a_bad_recipe_is_refused_with_what_is_allowed():
    with pytest.raises(ValueError, match="unknown filter"):
        DataRecipe.parse({"filters": ["shuffle"]})
    with pytest.raises(ValueError, match="'web' is not one of them"):
        DataRecipe.parse({"mix": {"web": 1}})
    assert DataRecipe.parse(None).hash() == DataRecipe.parse({}).hash()


@pytest.mark.parametrize("mix, said", [
    # what all four recipe agents wrote first: a dataset's name as a key, so the refusal says keys are sources
    ({"swe-smith-trajectories": 0.25, "traces": 0.75}, "'swe-smith-trajectories' is not one of them"),
    ({"project:coding-sessions": 0.5}, "A public dataset is not a key"),
    # a split, rows and filter written as the share: refused saying where those go, never a TypeError
    ({"public": {"rows": 2000, "split": "tool"}}, "is a share, a number such as 0.5"),
    ({"public": "lots"}, "set when it is imported"),
    ({"public": True}, "is a share"),
    ({"traces": -1}, "a share is 0 or more"),
    ({"traces": 0, "public": 0}, "every share in the mix is 0"),
])
def test_a_bad_mix_is_refused_with_the_one_thing_wrong(mix, said):
    with pytest.raises(ValueError, match=said):
        DataRecipe.parse({"mix": mix})


def test_a_dataset_mix_weighs_datasets_by_name():
    assert DataRecipe.parse({"mix": {"qa": 0.7, "faq": "0.3"}}, "dataset").mix == {"qa": 0.7, "faq": 0.3}
    with pytest.raises(ValueError, match=r"mix\['qa'\] is a share"):
        DataRecipe.parse({"mix": {"qa": [1]}}, "dataset")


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


def test_a_phrase_any_traceback_shares_does_not_take_a_trace_out():
    """One shared 6-word run used to drop a row: "Traceback (most recent call last): File" in a sealed task's error
    took out every trace that pasted a traceback."""
    sealed = ["The importer crashes on an empty CSV. Traceback (most recent call last): File \"loader.py\", line 12, "
              "in read_rows: IndexError: list index out of range when the header row is missing entirely"]
    trace = ("my server dies on start. Traceback (most recent call last): File \"app.py\", line 3, in main: "
             "KeyError: 'PORT' because the env var is not set")
    kept, report = apply(DataRecipe.parse({"filters": ["decontaminate"]}), [("traces", ex(trace))],
                         {"sealed_texts": sealed})
    assert len(kept) == 1 and report["steps"][1]["dropped"] == 0


def test_a_sentence_generated_tasks_share_on_both_sides_is_not_a_copy_but_a_twin_still_is():
    """Teacher passes on generated training tasks were all dropped because every task, sealed or not, carried the
    generator's own sentence. Runs most requests on both sides share are the template, learned from both."""
    line = "Run the whole suite with pytest from the repository root and make each listed test pass again."

    def task(name, err):
        return f"{line}\n- tests/{name}\n{err}"

    sealed = [task("test_store.py::test_head_returns_latest", "AssertionError: assert None == 3 in the head lookup"),
              task("test_cost.py::test_cost_settings_default", "KeyError: 'gpu' raised by the cost settings loader")]
    own = [task(f"test_m{i}.py::test_case_{i}", f"ValueError: bad value {i} from the parser module") for i in range(6)]
    twin = task("test_store.py::test_head_returns_latest", "AssertionError: assert None == 3 in the head lookup")
    rows = [("attempts", ex(t)) for t in own] + [("attempts", ex(twin))]
    kept, _ = apply(DataRecipe.parse({"filters": ["decontaminate"]}), rows, {"sealed_texts": sealed})
    assert [r[1]["messages"][1]["content"][0]["text"] for r in kept] == own


WRAPS = ["Please fix this for me: {}", "Can you help? {} Thanks a lot.", "Our CI is red again.\n{}",
         "Another try at the same task.\n\n{}\n\nKeep the diff small.", "Task: {} (second attempt)",
         "From the issue tracker, assigned to you:\n{}\nPlease add a test."]


def test_requests_that_each_wrap_one_sealed_task_do_not_make_it_a_template():
    """Six mined attempts at one sealed task, each in its own words, once made that task's text common enough on
    the training side to read as template, so none of them was dropped. Training-side text is a template only when
    two or more sealed tasks have it too."""
    sealed = ["The billing export writes totals in cents while the dashboard reads dollars, so every invoice total "
              "on the monthly report is a hundred times too large; make the export write dollars with two decimals",
              "The webhook retry handler charges a customer twice when the payment provider times out after the "
              "charge went through; make the retry idempotent by keying it on the provider's own charge id"]
    own = ["speed up the importer so a ten thousand row spreadsheet loads in under a second on the laptop",
           "add a dark mode toggle to the settings page and remember the choice in local storage for next time"]
    rows = [("attempts", ex(w.format(sealed[0]))) for w in WRAPS] + [("traces", ex(t)) for t in own]
    kept, report = apply(DataRecipe.parse({"filters": ["decontaminate"]}), rows, {"sealed_texts": sealed})
    assert [r[1]["messages"][1]["content"][0]["text"] for r in kept] == own and report["steps"][1]["dropped"] == 6


def test_a_sentence_every_sealed_task_and_many_requests_share_still_drops_nothing():
    """The old false positive stays fixed under the two-sealed-tasks rule: the generator's sentence is in every
    sealed task, so it is the template, and requests that only share it stay."""
    line = "Run the whole suite with pytest from the repository root and make each listed test pass again."
    sealed = [f"{line}\n- tests/test_s{i}.py::test_case_{i}\nAssertionError: sealed value {i} wrong in module {i}"
              for i in range(4)]
    own = [f"{line}\n- tests/test_m{i}.py::test_other_{i}\nValueError: bad value {i} from the parser module"
           for i in range(8)]
    kept, report = apply(DataRecipe.parse({"filters": ["decontaminate"]}), [("attempts", ex(t)) for t in own],
                         {"sealed_texts": sealed})
    assert len(kept) == 8 and report["steps"][1]["dropped"] == 0


def test_a_request_quoting_a_small_part_of_a_sealed_task_stays():
    sealed = ["The billing export writes totals in cents while the dashboard reads dollars, so every invoice "
              "total on the monthly report is a hundred times too large; make the export write dollars with two "
              "decimals and keep the old cents column for the ledger sync that still reads it"]
    quote = "fix the dashboard: the export writes totals in cents while the dashboard reads dollars"
    kept, _ = apply(DataRecipe.parse({"filters": ["decontaminate"]}), [("traces", ex(quote))],
                    {"sealed_texts": sealed})
    assert len(kept) == 1


def test_a_recipe_written_as_a_name_or_a_list_parses_and_any_other_shape_is_said_back():
    # `recipe set data={recipe: "dedup"}` reached the agent as "'str' object has no attribute 'get'"
    assert DataRecipe.parse("clean", "dataset").filters == DataRecipe.parse({"preset": "clean"}, "dataset").filters
    assert DataRecipe.parse("dedup", "dataset").filters == ["dedup"]
    assert DataRecipe.parse(["dedup", "format"], "dataset").filters == ["dedup", "format"]
    with pytest.raises(ValueError, match="a data recipe is"):
        DataRecipe.parse(3, "dataset")
