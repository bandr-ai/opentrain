"""Datasets, graders, evals and the dataset gate: the general (non-coding) path."""

from __future__ import annotations

import json
import time

import pytest

from opentrain.data import datasets as dsm
from opentrain.evals import datasets as evals
from opentrain.evals import graders
from opentrain.evals.registry import Registry
from opentrain.evals.rule import Rule
from opentrain.kernel.engines.scripted import ScriptedProvider


def test_a_function_calling_row_keeps_its_calls_results_and_tools():
    """The calls are what such a row teaches: once stripped, the assistant turn was left empty."""
    call = {"id": "c1", "type": "function", "function": {"name": "weather", "arguments": '{"city": "Oslo"}'}}
    tools = [{"type": "function", "function": {"name": "weather", "parameters": {"type": "object"}}}]
    r = dsm.normalize({"messages": [
        {"role": "user", "content": "Weather in Oslo?"},
        {"role": "assistant", "content": None, "tool_calls": [call]},
        {"role": "tool", "tool_call_id": "c1", "name": "weather", "content": "4 C, rain"},
        {"role": "assistant", "content": "4 C and raining."}], "tools": json.dumps(tools)})
    assert [m["role"] for m in r["messages"]] == ["user", "assistant", "tool", "assistant"]
    assert r["messages"][1]["tool_calls"] == [call] and r["messages"][2]["tool_call_id"] == "c1"
    assert r["tools"] == tools and "tools" not in r.get("meta", {})
    assert dsm.answered(r) and dsm.reference_of(r) == "4 C and raining."
    plain = dsm.normalize({"messages": [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "yo"}]})
    assert "tools" not in plain and all(set(m) == {"role", "content"} for m in plain["messages"])


def test_normalize_shapes():
    a = dsm.normalize({"question": "2+2?", "answer": "4"})
    assert [m["role"] for m in a["messages"]] == ["user", "assistant"] and a["messages"][1]["content"] == "4"
    b = dsm.normalize({"messages": [{"role": "system", "content": "be terse"}, {"role": "user", "content": "hi"},
                                    {"role": "assistant", "content": "hello"}]})
    assert dsm.reference_of(b) == "hello" and dsm.prompt_text(b) == "hi"
    c = dsm.normalize({"conversations": [{"from": "human", "value": "q"}, {"from": "gpt", "value": "a"}]})
    assert dsm.reference_of(c) == "a"
    d = dsm.normalize({"body": "x", "reply": "y"}, input_key="body", output_key="reply", system="sys")
    assert d["messages"][0] == {"role": "system", "content": "sys"} and dsm.reference_of(d) == "y"
    f = dsm.normalize({"ticket": "my card was charged twice", "category": "billing"})
    assert dsm.prompt_text(f).startswith("my card") and dsm.reference_of(f) == "billing"
    g = dsm.normalize({"Frage": "wie?", "Antwort": "so"})  # unknown names, two columns: first is the prompt
    assert dsm.prompt_text(g) == "wie?" and dsm.reference_of(g) == "so"
    h = dsm.normalize({"Question": "q", "Answer": "a"})
    assert dsm.reference_of(h) == "a"
    e = dsm.normalize({"prompt": "unlabelled"})
    assert dsm.reference_of(e) is None
    with pytest.raises(dsm.DatasetError):
        dsm.normalize({"nothing": 1})


def test_parse_csv_json_jsonl():
    assert dsm.parse_bytes(b"prompt,completion\na,b\n", "x.csv") == [{"prompt": "a", "completion": "b"}]
    assert dsm.parse_bytes(b'[{"prompt":"a"}]', "x.json") == [{"prompt": "a"}]
    assert dsm.parse_bytes(b'{"prompt":"a"}\n{"prompt":"b"}\n', "x.jsonl") == [{"prompt": "a"}, {"prompt": "b"}]
    assert dsm.parse_bytes(b'{"data":[{"prompt":"a"}]}', "x.json") == [{"prompt": "a"}]


def _rows(n):
    return [{"prompt": f"what is {i} plus {i}?", "completion": str(2 * i)} for i in range(n)]


def test_split_is_deterministic_and_sealed(tmp_path):
    ds = dsm.Datasets(tmp_path)
    r = ds.add("math", _rows(100), heldout=0.3)
    assert r["added_train"] + r["added_heldout"] == 100 and 15 < r["added_heldout"] < 45
    again = ds.add("math", _rows(100))
    assert again["duplicates"] == 100 and again["added_train"] == 0
    train_ids = {x["id"] for x in ds.rows("math")}
    assert not train_ids & set(ds.heldout_ids("math"))
    assert (tmp_path / "heldout" / "datasets" / "math.jsonl").exists()
    assert "heldout" not in str(tmp_path / "datasets" / "math" / "train.jsonl").split("datasets")[1]
    other = dsm.Datasets(tmp_path / "b")
    other.add("math", _rows(100), heldout=0.3)
    assert set(other.heldout_ids("math")) == set(ds.heldout_ids("math"))


def test_label_remove_and_training_file(tmp_path):
    ds = dsm.Datasets(tmp_path)
    ds.add("q", [{"prompt": f"p{i}"} for i in range(10)], heldout=0.0)
    with pytest.raises(dsm.DatasetError, match="no labelled"):
        ds.training_file("q", tmp_path / "t.jsonl")
    first = ds.rows("q")[0]["id"]
    ds.label("q", first, "answer")
    m = ds.training_file("q", tmp_path / "t.jsonl")
    assert m["examples"] == 1 and json.loads((tmp_path / "t.jsonl").read_text())["messages"][-1]["content"] == "answer"
    assert ds.remove_rows("q", [first]) == 1 and ds.meta("q")["counts"]["train"] == 9


def test_bad_names(tmp_path):
    with pytest.raises(dsm.DatasetError):
        dsm.Datasets(tmp_path).add("../x", _rows(2))


def test_read_hf_pages():
    calls = []

    def fetch(url):
        calls.append(url)
        if "/splits?" in url:
            return {"splits": [{"config": "main", "split": "test"}, {"config": "main", "split": "train"}]}
        off = int(url.split("offset=")[1].split("&")[0])
        n = int(url.split("length=")[1])
        return {"rows": [{"row": {"question": f"q{off + i}", "answer": "a"}} for i in range(min(n, 250 - off))],
                "num_rows_total": 250}

    rows, src = dsm.read_hf("org/set", limit=1000, fetch=fetch)
    assert len(rows) == 250 and src == {"hf": "org/set", "config": "main", "split": "train"}
    with pytest.raises(dsm.DatasetError, match="available"):
        dsm.read_hf("org/set", split="nope", fetch=fetch)


def test_read_hf_samples_a_sorted_split_across_its_length():
    calls = []

    def fetch(url):  # 25,000 rows sorted by label, as imdb's train split is
        calls.append(url)
        if "/splits?" in url:
            return {"splits": [{"config": "plain", "split": "train"}]}
        off = int(url.split("offset=")[1].split("&")[0])
        n = int(url.split("length=")[1])
        return {"rows": [{"row": {"text": f"r{i}", "label": int(i >= 12_500)}} for i in range(off, off + n)],
                "num_rows_total": 25_000}

    rows, src = dsm.read_hf("org/imdb", limit=2000, fetch=fetch)
    assert len(rows) == 2000 and {r["label"] for r in rows} == {0, 1}
    assert src["rows_total"] == 25_000 and len(calls) <= 22  # one look, then 20 pages
    pos = [int(r["text"][1:]) for r in rows]
    assert pos == sorted(pos) and len(set(pos)) == 2000 and max(pos) > 20_000
    assert dsm.read_hf("org/imdb", limit=2000, fetch=fetch)[0] == rows  # importing again takes the same rows
    assert dsm.read_hf("org/imdb", limit=150, fetch=fetch)[0].__len__() == 150


def test_spread_draws_across_everything_in_order():
    got, total = dsm.spread(iter(range(10_000)), 100, seed="x")
    assert total == 10_000 and len(got) == 100 and got == sorted(got) and max(got) > 9000 and min(got) < 1000
    assert dsm.spread(range(10_000), 100, seed="x")[0] == got
    assert dsm.spread(range(5), 100) == ([0, 1, 2, 3, 4], 5)


@pytest.mark.parametrize("spec,answer,ref,ok", [
    ({"type": "exact"}, "  Paris ", "paris", True),
    ({"type": "exact"}, "Lyon", "Paris", False),
    ({"type": "contains"}, "The answer is Paris.", "paris", True),
    ({"type": "regex", "pattern": r"\byes\b"}, "Yes, it is", None, True),
    ({"type": "json"}, '```json\n{"a": 1, "b": [2]}\n```', '{"b":[2],"a":1}', True),
    ({"type": "json"}, "{bad", '{"a":1}', False),
    ({"type": "number"}, "so the total is 1,234.", "#### 1234", True),
    ({"type": "number"}, "42", "41", False),
])
def test_graders(spec, answer, ref, ok):
    assert graders.grade(graders.check(spec), "p", answer, ref).passed is ok


def test_grader_needs_reference_and_validates():
    with pytest.raises(graders.GraderError):
        graders.grade({"type": "exact"}, "p", "a", None)
    with pytest.raises(graders.GraderError):
        graders.check({"type": "vibes"})
    with pytest.raises(graders.GraderError):
        graders.check({"type": "regex", "pattern": "("})


def test_command_grader(tmp_path):
    spec = {"type": "command", "command": "python3 -c \"import json,sys; d=json.load(sys.stdin); "
                                         "print(1.0 if d['answer'].strip()==d['reference'] else 0.0)\""}
    assert graders.grade(spec, "p", "ok ", "ok", directory=tmp_path).passed
    assert not graders.grade(spec, "p", "no", "ok", directory=tmp_path).passed


def test_judge_grader_uses_model():
    ScriptedProvider.register("judge", [["SCORE: 8 | close enough"], ["nonsense"]])
    g = graders.grade({"type": "judge", "model": "scripted/judge"}, "p", "a", "b")
    assert g.passed and g.score == pytest.approx(0.8) and "close" in g.reason
    with pytest.raises(graders.GraderError, match="no score"):  # no verdict: ungraded, not a 0
        graders.grade({"type": "judge", "model": "scripted/judge"}, "p", "a", "b")


def test_eval_run_and_gate(tmp_path):
    ds = dsm.Datasets(tmp_path)
    ds.add("echo", [{"prompt": f"say {i}", "completion": "done"} for i in range(40)], heldout=0.5)
    ds.update_meta("echo", grader={"type": "exact"})
    n = len(ds.heldout_ids("echo"))
    ScriptedProvider.register("good", [])        # answers "done" to everything
    ScriptedProvider.register("bad", [["nope"]] * n)
    good = evals.run(tmp_path, tmp_path, "echo", "scripted/good")
    bad = evals.run(tmp_path, tmp_path, "echo", "scripted/bad")
    assert good["summary"]["passed"] == n and bad["summary"]["passed"] == 0
    assert all("answer" not in r for r in good["rows"])  # content stays sealed
    with pytest.raises(dsm.DatasetError, match="sealed"):
        evals.answers(tmp_path, good["id"])
    assert evals.answers(tmp_path, good["id"], sealed_ok=True)[0]["answer"].strip() == "done"
    d = evals.decide(tmp_path, "echo", "scripted/good", "scripted/bad", min_rows=5)
    assert d["promote"] and len(d["fixed"]) == n
    d = evals.decide(tmp_path, "echo", "scripted/bad", "scripted/good", min_rows=5)
    assert not d["promote"] and any("no gain" in r for r in d["reasons"])
    d = evals.decide(tmp_path, "echo", "scripted/bad", "scripted/good", min_rows=5, rule=Rule(regressions="none"))
    assert any("no row may regress" in r for r in d["reasons"])
    assert not evals.decide(tmp_path, "echo", "scripted/good", "scripted/bad", min_rows=10_000)["promote"]


def test_contamination(tmp_path):
    ds = dsm.Datasets(tmp_path)
    ds.add("c", [{"prompt": " ".join(f"word{i}_{j}" for j in range(40)), "completion": "x"} for i in range(20)],
           heldout=0.5)
    held = ds.heldout_rows("c")[0]
    f = tmp_path / "train.jsonl"
    f.write_text(json.dumps({"messages": held["messages"]}))
    assert evals.contamination(tmp_path, "c", f)[0]["id"] == held["id"]


def test_registry_dataset_field_is_backward_compatible(tmp_path):
    reg = Registry(tmp_path)
    v = reg.add(run_id=None, base_model="b", backend="fake", checkpoint="fake://1")
    assert v.dataset is None
    assert reg.update(v.version, dataset="echo").dataset == "echo"


# ---------------------------------------------------------------------- through the engine


def _tool_call(live, name, tool, args):
    from test_tools import call

    return call(live, name, tool, args)


def test_dataset_tools_end_to_end(live, monkeypatch):
    monkeypatch.setenv("XDG_CONFIG_HOME", str(live.proj / "xdg"))
    (live.proj / "qa.jsonl").write_text("".join(json.dumps({"q": f"capital {i}", "a": "done"}) + "\n" for i in range(30)))
    t, _ = _tool_call(live, "dt1", "dataset_import", {"name": "qa", "path": "qa.jsonl", "input_key": "q",
                                                      "output_key": "a"})
    assert t["state"] == "completed", t
    out = json.loads(t["output"])
    assert out["counts"]["train"] + out["counts"]["heldout"] == 30
    t, _ = _tool_call(live, "dt2", "dataset_edit", {"name": "qa", "grader": {"type": "exact"}})
    assert json.loads(t["output"])["grader"] == "exact match"
    t, _ = _tool_call(live, "dt3", "dataset_show", {"name": "qa", "limit": 2})
    shown = json.loads(t["output"])
    assert len(shown["rows"]) == 2 and "sealed" in shown["note"]
    ScriptedProvider.register("answerer", [])
    t, sid = _tool_call(live, "dt4", "dataset_eval", {"name": "qa", "model": "scripted/answerer"})
    assert t["state"] == "completed" and "Started job" in t["output"]
    c = live.client(live.proj)
    for _ in range(100):
        jobs = [j for j in c.get("/api/job") if j["kind"] == "eval"]
        if jobs and jobs[0]["state"] != "running":
            break
        time.sleep(0.1)
    assert jobs[0]["state"] == "succeeded", jobs[0]
    assert jobs[0]["result"]["passed"] == jobs[0]["result"]["rows"]
    t, _ = _tool_call(live, "dt5", "read", {"path": ".opentrain/heldout/datasets/qa.jsonl"})
    assert t["state"] == "error" and "sealed" in t["error"]


def test_an_eval_stops_at_once_when_the_models_server_never_starts(tmp_path, monkeypatch):
    """2026-12-08: a crashed vLLM server made every request wait out its own 25-minute cold start, 4 rows at a
    time. The first failure to start now ends the eval, and other requests to that server fail at once."""
    import types

    from opentrain.kernel import complete as cm

    starts = []

    def wait_ready(ep, **_):
        starts.append(ep.base_url)
        raise RuntimeError("the server's last lines: EngineCore failed")

    fake = types.SimpleNamespace(endpoint=lambda base, gpu=None: types.SimpleNamespace(base_url="https://x", model=base,
                                                                            api_key_env=None),
                                 wait_ready=wait_ready)
    monkeypatch.setattr(cm, "_host", lambda name: fake)
    monkeypatch.setattr(cm, "_down", {})
    ds = dsm.Datasets(tmp_path)
    ds.add("d", _rows(60), heldout=0.5)
    t0 = time.time()
    with pytest.raises(cm.CompletionError, match="did not start.*stopped instead of waiting on every row"):
        evals.run(tmp_path, tmp_path, "d", "modal/org/base", batched=False)
    assert len(starts) == 1 and time.time() - t0 < 5  # one readiness check for the job, not one per row
    with pytest.raises(cm.ServerDown):  # the next eval does not wait again either
        cm.complete("modal/org/base", [{"role": "user", "content": "hi"}])
    assert len(starts) == 1


def test_bench_bugs_dates_grade_exactly_max_tokens_is_kept_and_a_dataset_has_a_card(tmp_path):
    from opentrain.app import artifacts as art
    from opentrain.kernel.tools.data import suggest_grader

    dates = [{"prompt": f"meet on {i}/03", "answer": f"2026-03-{i:02d}"} for i in range(1, 9)]
    assert suggest_grader([dsm.normalize(r) for r in dates])["type"] == "exact"  # it said "number"
    assert suggest_grader([dsm.normalize({"prompt": "2+2", "answer": f"#### {i}"}) for i in range(9)])["type"] == "number"
    ds = dsm.Datasets(tmp_path)
    ds.add("dates", dates * 4, heldout=0.25)
    card = art.data_card(tmp_path)  # no traces: the one dataset's card, not "no traces imported yet"
    assert card["kind"] == "data_card" and "dates" in card["title"]
    assert any(b["type"] == "samples" for b in card["blocks"])


# ---------------------------------------------------------------------- honest scores


def _answers(monkeypatch, right=lambda n: True, broken=lambda n: False):
    """Completions per row number: an error where ``broken`` (the model never answered), else right or wrong."""
    from opentrain.kernel.complete import Completion, CompletionError

    def complete(target, messages, **kw):
        n = int(messages[-1]["content"].split()[-1])
        if broken(n):
            raise CompletionError("HTTP 503 from the endpoint")
        return Completion("done" if right(n) else "nope", 0.1)

    monkeypatch.setattr(evals, "complete", complete)


def _say(tmp_path, name, n=40):
    ds = dsm.Datasets(tmp_path)
    ds.add(name, [{"prompt": f"say {i}", "completion": "done"} for i in range(n)], heldout=0.5)
    ds.update_meta(name, grader={"type": "exact"})
    return ds


def test_rows_that_errored_are_ungraded_and_left_out_of_the_score(tmp_path, monkeypatch):
    _say(tmp_path, "e")
    _answers(monkeypatch, broken=lambda n: n % 3 == 0)
    rec = evals.run(tmp_path, tmp_path, "e", "m")
    s, bad = rec["summary"], [r for r in rec["rows"] if r["error"]]
    assert bad and all(r["score"] is None and r["passed"] is None for r in bad)
    assert (s["errors"], s["graded"], s["rows"]) == (len(bad), len(rec["rows"]) - len(bad), len(rec["rows"]))
    assert s["mean_score"] == 1.0 and s["pass_rate"] == 1.0  # every row the model answered was right
    assert s["grader_errors"] == 0 and "left out of both" in s["errors_note"]


def test_rows_the_grader_failed_on_are_left_out_counted_apart_with_the_error(tmp_path, monkeypatch):
    """A model whose answers crash a script grader on a third of the rows reported its pass rate on the rest."""
    from opentrain.evals.graders import GraderError

    _say(tmp_path, "g")
    _answers(monkeypatch)
    real = evals.grade

    def grade(spec, prompt, answer, ref, **kw):
        if int(prompt.split()[-1]) % 3 == 0:
            raise GraderError("the scoring script crashed on this answer")
        return real(spec, prompt, answer, ref, **kw)

    monkeypatch.setattr(evals, "grade", grade)
    s = evals.run(tmp_path, tmp_path, "g", "m")["summary"]
    # no verdict either way (the crash may be the grader's own setup): left out of both, counted apart, error kept
    assert s["grader_errors"] == s["errors"] > 0 and s["graded"] == s["rows"] - s["errors"]
    assert s["mean_score"] == s["pass_rate"] == 1.0
    assert "rows the grader failed on, left out of both scores" in s["errors_note"]
    assert "the scoring script crashed on this answer" in s["errors_note"]


def test_a_cancelled_eval_is_not_saved_and_an_old_one_never_speaks_for_a_model(tmp_path):
    from opentrain.kernel.progress import Cancelled

    _say(tmp_path, "c")
    ScriptedProvider.register("cx", [])
    with pytest.raises(Cancelled):
        evals.run(tmp_path, tmp_path, "c", "scripted/cx", cancelled=lambda: True)
    assert evals.list_evals(tmp_path) == []
    full = evals.run(tmp_path, tmp_path, "c", "scripted/cx")
    old = {**full, "id": full["id"] + "z", "rows": [{**r, "score": None, "passed": None, "error": "cancelled"}
                                                    for r in full["rows"]]}
    (tmp_path / "evals" / f"{old['id']}.json").write_text(json.dumps(old))  # saved by an older version, newer
    assert evals.latest(tmp_path, "c", "scripted/cx")["id"] == full["id"]


def test_the_dataset_gate_refuses_a_candidate_that_errored_where_the_baseline_was_graded(tmp_path, monkeypatch):
    """Promoting on the rows a candidate happened to answer could select away its hardest inputs."""
    _say(tmp_path, "g")
    _answers(monkeypatch, right=lambda n: n % 2 == 0)  # the baseline answers every row, half right
    evals.run(tmp_path, tmp_path, "g", "base")
    _answers(monkeypatch, broken=lambda n: n % 2 == 1)  # the candidate is right where it answers, errors elsewhere
    evals.run(tmp_path, tmp_path, "g", "cand")
    d = evals.decide(tmp_path, "g", "cand", "base", min_rows=1)
    assert not d["promote"] and d["ungraded_for_candidate"]
    assert any("no grade on" in r for r in d["reasons"])


def test_rows_only_the_baseline_could_not_grade_are_left_out_and_said(tmp_path, monkeypatch):
    n = len(_say(tmp_path, "h").heldout_ids("h"))
    _answers(monkeypatch, right=lambda n: False, broken=lambda n: n % 2 == 0)
    evals.run(tmp_path, tmp_path, "h", "base")
    _answers(monkeypatch)
    evals.run(tmp_path, tmp_path, "h", "cand")
    d = evals.decide(tmp_path, "h", "cand", "base", min_rows=1)
    assert d["promote"] and d["errored"] > 0 and d["rows"] + d["errored"] == n
    d = evals.decide(tmp_path, "h", "cand", "base", min_rows=n)
    assert not d["promote"] and any("graded for both" in r and "errored" in r for r in d["reasons"])


def test_one_more_row_right_is_noise_by_default_and_under_a_size_the_person_set(tmp_path, monkeypatch):
    ds = _say(tmp_path, "t", 200)
    first = int(ds.heldout_rows("t")[0]["messages"][0]["content"].split()[-1])
    _answers(monkeypatch, right=lambda n: False)
    evals.run(tmp_path, tmp_path, "t", "base")
    _answers(monkeypatch, right=lambda n: n == first)  # one more row right out of about a hundred
    evals.run(tmp_path, tmp_path, "t", "cand")
    d = evals.decide(tmp_path, "t", "cand", "base", min_rows=5)
    assert not d["promote"] and d["candidate_score"] > d["baseline_score"] and d["min_gain"] == 0.0
    assert any("it may be noise" in r for r in d["reasons"])  # no hidden size rule: chance decides
    sized = evals.decide(tmp_path, "t", "cand", "base", min_rows=5, rule=Rule(min_gain=0.05, gain_set=True))
    assert any("gain under 0.05" in r for r in sized["reasons"])


def test_contains_rejects_a_blank_reference_and_a_short_one_must_stand_alone():
    spec = {"type": "contains"}
    with pytest.raises(graders.GraderError, match="non-empty"):
        graders.grade(spec, "p", "anything at all", "  ")
    assert graders.grade(spec, "p", "The answer is (B).", "B").passed
    assert not graders.grade(spec, "p", "Because it is A", "B").passed
    assert not graders.grade(spec, "p", "about 4.5 apples", "4").passed
    assert not graders.grade(spec, "p", "it is 42", "4").passed
    assert graders.grade(spec, "p", "Paris is the capital", "paris").passed


def test_a_command_grader_that_fails_gives_no_credit_whatever_it_printed(tmp_path):
    g = graders.grade({"type": "command", "command": "echo 1.0; exit 3"}, "p", "a", "a", directory=tmp_path)
    assert not g.passed and g.score == 0.0
    assert graders.grade({"type": "command", "command": "echo 0.9"}, "p", "a", "a", directory=tmp_path).passed


def test_subagents_adding_to_one_dataset_at_once_lose_nothing(tmp_path, monkeypatch):
    """Subagents run side by side and add to the same dataset. Each add reads what is there and writes meta.json
    (and, when a row moves or is labelled, train.jsonl) back whole: without a lock one writer's rows or sources go."""
    import threading

    slow_write = dsm._write

    def write(p, rows):  # widen the window between reading the files and writing them back
        time.sleep(0.01)
        slow_write(p, rows)

    monkeypatch.setattr(dsm, "_write", write)
    ds = dsm.Datasets(tmp_path)
    ds.add("d", [{"prompt": "seed", "completion": "x"}], heldout=0)
    seed_id = ds.rows("d")[0]["id"]

    def adder(k):
        for b in range(5):
            ds.add("d", [{"prompt": f"w{k} b{b} r{i}", "completion": "y"} for i in range(10)], heldout=0,
                   source={"agent": f"w{k}"})

    def labeller():
        for i in range(20):
            ds.label("d", seed_id, f"answer {i}")

    threads = [threading.Thread(target=adder, args=(k,)) for k in range(6)] + [threading.Thread(target=labeller)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    rows = ds.rows("d")
    assert len(rows) == 1 + 6 * 5 * 10
    assert len({r["id"] for r in rows}) == len(rows)
    assert len(ds.meta("d")["sources"]) == 6 * 5
    assert ds.meta("d")["counts"]["train"] == len(rows)


def test_several_answers_to_one_training_question_are_all_kept_and_held_out_keeps_one(tmp_path):
    """27,000 sampled solutions with several per problem lost 10,672 on import: a training row is a duplicate
    only when the whole row (question and answer) repeats. The held-out side keeps one row per question, and a
    question that is held out is never trained on."""
    from opentrain.data.datasets import Datasets, prompt_key

    ds = Datasets(tmp_path / "state")
    rows = [{"prompt": f"q{q}", "completion": f"solution {a} of {q}"} for q in range(20) for a in range(3)]
    rows += [{"prompt": "q0", "completion": "solution 0 of 0"}]  # the same whole row again
    r = ds.add("gsm", rows, heldout=0.3)
    train, held = ds.rows("gsm"), ds.heldout_rows("gsm")
    assert sum(r["dropped"].values()) == r["duplicates"] == len(r["dropped_rows"])
    assert r["dropped"].get("same_row_in_training") == 1  # the rest: more answers to a held-out input
    held_q = {prompt_key(x) for x in held}
    assert len(held) == len(held_q)  # one row per held-out question
    assert not held_q & {prompt_key(x) for x in train}  # never both sides
    per_q = {}
    for x in train:
        per_q[prompt_key(x)] = per_q.get(prompt_key(x), 0) + 1
    assert per_q and all(n == 3 for n in per_q.values())  # every answer to a training question kept
    assert len(train) + len(held) + r["duplicates"] == len(rows)
    # ids taken by a different row are kept under their own id
    again = ds.add("gsm", [{"id": train[0]["id"], "prompt": "q-new", "completion": "x"}], heldout=0)
    assert again["added_train"] == 1 and again["duplicates"] == 0


def test_answers_that_differ_only_in_case_are_two_rows(tmp_path):
    ds = dsm.Datasets(tmp_path)
    out = ds.add("a", [{"prompt": "name the var", "completion": "Foo"}, {"prompt": "name the var", "completion": "foo"},
                       {"prompt": "  NAME the var ", "completion": "Foo"}], heldout=0.0)
    assert out["added_train"] == 2 and out["dropped"] == {"same_row_in_training": 1}  # the question normalized, never the answer


def test_a_second_import_with_another_split_share_never_puts_a_question_on_both_sides(tmp_path):
    ds = dsm.Datasets(tmp_path)
    ds.add("b", [{"prompt": f"q{i}", "completion": "x"} for i in range(100)], heldout=0.3)
    ds.add("b", [{"prompt": f"q{i}", "completion": "y"} for i in range(100)], heldout=0.6)
    keys = lambda rs: {dsm.prompt_key(r) for r in rs}  # noqa: E731
    assert not keys(ds.rows("b")) & keys(ds.heldout_rows("b"))
    assert len(ds.rows("b")) == 2 * len(keys(ds.rows("b")))  # every new answer joined its question's side


def test_a_training_set_is_built_clear_of_an_evaluation_only_datasets_rows(tmp_path):
    """R7 trl: trl-1.18.2-eval was never in the mix, so v3's build checked nothing ("split": {"heldout": 0},
    overlap_check ran false) and v3 trained on rows of its sealed test."""
    words = "alpha bravo charlie delta echo foxtrot golf hotel india juliet kilo lima mike november oscar".split()
    prompts = [" ".join(f"{w}{i}" for w in words) for i in range(6)]
    ds = dsm.Datasets(tmp_path)
    ds.add("eval-only", [{"prompt": p, "completion": "x"} for p in prompts], heldout=1.0)
    ds.add("train", [{"prompt": prompts[0], "completion": "x"},  # the same prompt
                     {"prompt": "Fix this: " + prompts[1] + " please", "completion": "x"},  # a near copy
                     *({"prompt": f"other task {i} " + " ".join(words[:5]), "completion": "y"} for i in range(5))],
           heldout=0.0)
    out = tmp_path / "train.jsonl"
    m = ds.training_file("train", out)
    text = out.read_text()
    assert prompts[0] not in text and prompts[1] not in text and m["examples"] == 5
    assert evals.contamination(tmp_path, "eval-only", out) == []
