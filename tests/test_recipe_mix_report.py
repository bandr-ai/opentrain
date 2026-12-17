"""The mix says what it asked for, what it got, which source held it back, and how to fix that without repeating
a row. The report only describes the sampling; the rows taken are the same as without it."""

from opentrain.recipes.data.recipe import DataRecipe, apply, manifest_fields


def _rows(src: str, n: int) -> list:
    return [(src, {"id": f"{src}{i}", "messages": [{"role": "user", "content": f"{src} ask {i}"},
                                                  {"role": "assistant", "content": f"answer {i}"}]})
            for i in range(n)]


def _run(mix: dict, rows: list):
    return apply(DataRecipe.parse({"filters": [], "mix": mix}), rows)


def test_limiting_source_named_with_rows_needed_and_no_repeats():
    rows = _rows("attempts", 10) + _rows("traces", 100)
    out, report = _run({"attempts": 0.5, "traces": 0.5}, rows)
    m = report["mix"]
    assert m["limited_by"] == "attempts"
    assert m["sources"]["attempts"] == {"requested": 0.5, "achieved": 0.5, "available": 10, "taken": 10}
    assert m["sources"]["traces"]["taken"] == 10 and m["unused"] == {"traces": 90}
    assert m["repeats_rows"] is False and len({id(ex) for _, ex in out}) == len(out) == 20
    assert any("add about 90 attempts rows" in f for f in m["fixes"])
    assert any("0.091" in f and "0.909" in f for f in m["fixes"])  # the shares the data supports


def test_three_sources_top_up_every_tight_source_not_only_the_limit():
    rows = _rows("attempts", 10) + _rows("traces", 20) + _rows("public", 100)
    _, report = _run({"attempts": 1, "traces": 1, "public": 1}, rows)
    m = report["mix"]
    assert m["limited_by"] == "attempts" and m["unused"] == {"traces": 10, "public": 90}
    adds = [f for f in m["fixes"] if f.startswith("add ")]
    assert adds == ["add about 90 attempts rows and about 80 traces rows to use every row of the other sources "
                    "at these shares"]


def test_empty_source_is_short_and_says_why():
    _, report = _run({"attempts": 0.5, "traces": 0.5}, _rows("traces", 8))
    m = report["mix"]
    assert m["sources"]["traces"]["achieved"] == 1.0
    assert [s["source"] for s in m["short"]] == ["attempts"]
    assert "no attempts rows" in m["short"][0]["why"]
    assert any("set its share to 0" in f for f in m["fixes"])


def test_source_outside_the_mix_is_called_out():
    _, report = _run({"attempts": 1}, _rows("attempts", 5) + _rows("public", 5))
    m = report["mix"]
    assert m["sources"]["public"] == {"requested": 0.0, "achieved": 0.5, "available": 5, "taken": 5}
    assert m["short"][0]["source"] == "attempts"
    assert any("public" in f and "comes in whole" in f for f in m["fixes"])


def test_balanced_mix_has_nothing_to_fix_and_reaches_the_manifest():
    _, report = _run({"attempts": 0.5, "traces": 0.5}, _rows("attempts", 10) + _rows("traces", 10))
    m = report["mix"]
    assert m["short"] == [] and m["fixes"] == [] and "unused" not in m
    assert manifest_fields(report)["mix"] == m


def test_sampling_unchanged_and_no_mix_no_report():
    rows = _rows("attempts", 7) + _rows("traces", 30)
    a, _ = _run({"attempts": 0.3, "traces": 0.7}, rows)
    b, _ = _run({"attempts": 0.3, "traces": 0.7}, rows)
    assert [ex["id"] for _, ex in a] == [ex["id"] for _, ex in b]
    _, plain = apply(DataRecipe.parse({"filters": []}), rows)
    assert "mix" not in plain
