"""Finding datasets on Hugging Face and importing public coding-agent trajectories, offline (fake fetchers whose
answers are shaped like the real Hub, dataset viewer and dataset rows)."""

from __future__ import annotations

import json
import urllib.parse

import pytest

from opentrain.data.datasets import DatasetError, card_excerpt, peek_hf, search_hf
from opentrain.data.traces.public import (
    SPECS,
    TERMS_NOTE,
    convert_row,
    convert_rows,
    provenance,
    read_rows,
    where_clause,
)
from opentrain.recipes.data.traces_sft import examples


def _q(url: str) -> dict[str, list[str]]:
    return urllib.parse.parse_qs(urllib.parse.urlparse(url).query)


# ---------------------------------------------------------------------- search

def _hub(fulltext=None, ids=None, one=None, fail=()):
    seen: list[str] = []

    def fetch(url):
        seen.append(url)
        if any(f in url for f in fail):
            raise DatasetError("Hugging Face answered HTTP 500")
        if "/search/full-text" in url:
            return {"estimatedTotalHits": len(fulltext or []), "hits": fulltext or []}
        if "/api/datasets?" in url:
            return ids(url) if callable(ids) else (ids or [])
        if "/api/datasets/" in url:
            rid = urllib.parse.urlparse(url).path.split("/api/datasets/")[1]
            return (one or {}).get(rid, {})
        raise AssertionError(url)

    return fetch, seen


def test_search_merges_card_text_and_name_hits_ranks_by_relevance_then_usage():
    fulltext = [  # the full-text index knows the card, not downloads
        {"name": "lab/agent-runs", "tags": "license:mit, size_categories:1K<n<10K, agents, trajectories",
         "formatted": {"fileContent": [{"text": "coding ", "type": "highlight"}, {"text": "agent trajectories"}]}},
        {"name": "spam/agent-thing", "tags": "region:us", "formatted": {"fileContent": [{"text": "coding agent"}]}},
        {"name": "big/swe-trajectories", "tags": "license:cc-by-4.0"}]  # also found by name below
    listing = [{"id": "big/swe-trajectories", "downloads": 50000, "likes": 90, "gated": False,
                "tags": ["license:cc-by-4.0", "task_categories:text-generation", "code", "agents"],
                "description": "Coding agent trajectories from SWE runs", "lastModified": "2026-10-01T00:00:00Z"},
               {"id": "small/coding-agent-trajectories", "downloads": 10, "likes": 0, "gated": "manual",
                "tags": [], "description": "coding agent trajectories"},
               {"id": "p/private", "private": True}]
    one = {"lab/agent-runs": {"downloads": 700, "likes": 3, "gated": False, "description": "Coding agent runs",
                              "tags": ["license:mit", "agents", "trajectories"], "lastModified": "2026-11-02"},
           "spam/agent-thing": {"downloads": 0, "likes": 0, "description": "buy now"}}
    fetch, seen = _hub(fulltext, listing, one)
    r = search_hf("coding agent trajectories", 10, fetch=fetch)
    ids = [x["id"] for x in r]
    assert len(ids) == len(set(ids)) and "p/private" not in ids  # deduped, private left out
    # relevance first: every word in the name beats most words in the card, however used; then usage
    assert ids[:3] == ["small/coding-agent-trajectories", "big/swe-trajectories", "lab/agent-runs"]
    assert r[0]["relevance"] == 1.0 and r[1]["relevance"] == r[2]["relevance"] == 0.75
    assert ids[-1] == "spam/agent-thing"  # matches a word or two of the query only: ranked last
    big = r[1]
    assert big["license"] == "cc-by-4.0" and big["tasks"] == ["text-generation"] and big["modified"] == "2026-10-01"
    assert big["found_by"] == "card text" and big["about"].startswith("Coding agent")
    small = next(x for x in r if x["id"] == "small/coding-agent-trajectories")
    assert small["gated"] == "manual" and small["license"] == "none declared"
    lab = next(x for x in r if x["id"] == "lab/agent-runs")
    assert lab["downloads"] == 700  # looked up after the full-text hit
    # bounded: one full-text and a few name searches per query, then the look-ups
    assert sum("/search/full-text" in u for u in seen) == 1 and sum("/api/datasets?" in u for u in seen) <= 4
    assert all("_" not in k[:1] for x in r for k in x)  # no internal fields leak


def test_search_filters_go_to_the_hub_and_screen_full_text_hits():
    fulltext = [{"name": "a/mit-one", "tags": "license:mit, task_categories:question-answering, language:en"},
                {"name": "b/apache-one", "tags": "license:apache-2.0, task_categories:question-answering"},
                {"name": "c/mit-wrong-owner", "tags": "license:mit, task_categories:question-answering, language:en"}]

    def listing(url):
        q = _q(url)
        assert q["filter"] == ["task_categories:question-answering", "license:mit", "language:en"]
        assert q["author"] == ["a"]
        return []

    fetch, _ = _hub(fulltext, listing, {"a/mit-one": {"downloads": 5, "tags": ["license:mit",
                                                                               "task_categories:question-answering",
                                                                               "language:en"]}})
    r = search_hf("medical qa", 5, fetch=fetch, task="question-answering", license="mit", language="en", author="a")
    assert [x["id"] for x in r] == ["a/mit-one"]


def test_one_search_source_failing_does_not_hide_the_others():
    fetch, _ = _hub([{"name": "x/support-replies", "tags": "license:mit"}], fail=("/api/datasets?",))
    errors: list[str] = []
    r = search_hf(["customer support replies", "helpdesk"], 5, fetch=fetch, errors=errors)
    assert [x["id"] for x in r] == ["x/support-replies"] and errors and "HTTP 500" in errors[0]
    assert r[0]["matched"] == ["customer support replies", "helpdesk"]
    dead, _ = _hub(fail=("huggingface.co",))
    with pytest.raises(DatasetError, match="search failed"):
        search_hf("anything", 5, fetch=dead)


# ---------------------------------------------------------------------- peek

def test_card_excerpt_strips_frontmatter_and_html():
    card = "---\nlicense: mit\ntags:\n- x\n---\n\n<div align='center'>\n# Title</div>\n\n\n\nBody " + "w" * 3000
    out = card_excerpt(card)
    assert out.startswith("# Title") and "license:" not in out and len(out) <= 1501 and "\n\n\n" not in out


def test_peek_shows_license_card_sizes_viewer_search_filter_and_stats():
    def fetch(url):
        q = _q(url)
        if "/info?" in url:
            return {"dataset_info": {"python": {"splits": {"train": {"num_examples": None}},
                                                "features": {"resolved": {"dtype": "int8"},
                                                             "scaffold": {"dtype": "string"},
                                                             "trajectory": {"dtype": "large_string"}}}}}
        if "/is-valid?" in url:
            return {"preview": True, "viewer": True, "search": True, "filter": True, "statistics": True}
        if "/size?" in url:
            return {"size": {"splits": [{"config": "python", "split": "train", "num_rows": 18468}]}}
        if "/api/datasets/" in url:
            return {"tags": ["license:cc-by-4.0"], "gated": False, "downloads": 5}
        if url.endswith("README.md"):
            return "---\nlicense: cc-by-4.0\n---\n# Runs\nAgent runs."
        if "/first-rows?" in url:
            return {"rows": [{"row": {"resolved": 1, "scaffold": "claude-code", "trajectory": "{" + "x" * 900}}]}
        if "/search?" in url:
            assert q["query"] == ["django"]
            return {"num_rows_total": 954, "rows": [{"row": {"scaffold": "codex"}}] * 9}
        if "/filter?" in url:
            assert q["where"] == ['"resolved"=1']
            return {"num_rows_total": 8665, "rows": [{"row": {"resolved": 1}}]}
        if "/statistics?" in url:
            return {"statistics": [
                {"column_name": "scaffold", "column_type": "string_label",
                 "column_statistics": {"n_unique": 2, "frequencies": {"swelike-py": 15388, "claude-code": 1430}}},
                {"column_name": "trajectory", "column_type": "string_text", "column_statistics": {"max": 9}},
                {"column_name": "resolved", "column_type": "int", "column_statistics": {"min": 0, "max": 1, "mean": 0.47}}]}
        raise AssertionError(url)

    p = peek_hf("nebius/x", fetch=fetch, query="django", where='"resolved"=1')
    assert "license" not in p and p["card"] == "# Runs\nAgent runs."  # no licence in a peek: nothing to act on
    assert p["configs"]["python"]["splits"] == {"train": 18468}  # /size fills what /info lacks
    assert p["viewer"] == {"preview": True, "search": True, "filter": True, "statistics": True}
    assert len(p["sample"]["rows"][0]["trajectory"]) == 400
    assert p["search"]["matching_rows"] == 954 and len(p["search"]["rows"]) == 3
    assert p["filter"]["matching_rows"] == 8665
    assert p["columns_summary"] == {"scaffold": {"values": {"swelike-py": 15388, "claude-code": 1430}},
                                    "resolved": {"min": 0, "max": 1, "mean": 0.47}}
    assert "unavailable" not in p and len(json.dumps(p)) < 6000


def test_peek_without_a_license_or_card_says_so_and_still_shows_the_rest():
    def fetch(url):
        if "/info?" in url:
            return {"dataset_info": {"default": {"splits": {"train": {"num_examples": 3}}, "features": {}}}}
        if "/first-rows?" in url:
            return {"rows": []}
        raise DatasetError("Hugging Face answered HTTP 404")

    p = peek_hf("a/b", fetch=fetch)
    assert "license" not in p and p["card"] == ""
    assert set(p["unavailable"]) >= {"valid", "size", "hub", "card"}


def _configs_fetch(filters, stats=None, partial=False, n_extra=0):
    """A dataset with several configs that share columns: the default (first) one is large and its filter index
    covers only its first part; ``filters`` maps a config to how many rows the filter matches there."""
    cols = {"text": {"dtype": "string"}, "category": {"dtype": "string"}}
    names = ["all", "corpus", "corpus-extra", *(f"extra{i}" for i in range(n_extra))]
    seen: list[dict] = []

    def fetch(url):
        q = _q(url)
        if "/info?" in url:
            return {"dataset_info": {n: {"splits": {"train": {"num_examples": 1000}, "test": {"num_examples": 100}},
                                         "features": cols} for n in names}}
        if "/is-valid?" in url:
            return {"preview": True, "search": True, "filter": True, "statistics": stats is not None}
        if "/first-rows?" in url:
            return {"rows": [{"row": {"text": "a", "category": "amend"}}]}
        if "/statistics?" in url:
            return {"statistics": stats}
        if "/filter?" in url:
            seen.append({k: q[k][0] for k in ("config", "split", "where")})
            n = filters.get(q["config"][0], 0)
            return {"num_rows_total": n, "rows": [{"row": {"category": "natural"}}] * min(n, 3),
                    "partial": partial and q["config"][0] == "all"}
        raise DatasetError("HTTP 404")

    return fetch, seen


def test_a_filter_that_matches_nothing_says_what_it_looked_at_and_where_the_rows_are():
    fetch, seen = _configs_fetch({"corpus": 120}, partial=True)
    p = peek_hf("o/d", fetch=fetch, where="\"category\"='natural'")
    f = p["filter"]
    assert f["matching_rows"] == 0
    assert f["looked_at"] == {"config": "all", "split": "train", "rows": 1000, "partial": True}
    note = f["no_match"]
    assert "config 'all', split 'train' (1000 rows)" in note and "first part of that split" in note
    assert "matches rows in config 'corpus' (120 rows)" in note and "other splits: test" in note
    assert "does not mean the dataset has no such rows" in note
    assert {s["config"] for s in seen} == {"all", "corpus", "corpus-extra"}  # the same filter on the other configs


def test_a_filter_that_matches_nothing_points_at_a_value_that_differs_only_in_case():
    stats = [{"column_name": "category", "column_type": "string_label",
              "column_statistics": {"n_unique": 2, "frequencies": {"Natural": 40, "amend": 60}}}]
    fetch, _ = _configs_fetch({}, stats=stats)
    note = peek_hf("o/d", fetch=fetch, where="\"category\"='natural'")["filter"]["no_match"]
    assert "'category' holds 'Natural' here (case differs)" in note and "other configs: corpus, corpus-extra" in note


def test_a_filter_that_matches_keeps_its_answer_short():
    fetch, seen = _configs_fetch({"all": 7})
    f = peek_hf("o/d", fetch=fetch, where="\"category\"='natural'")["filter"]
    assert f["matching_rows"] == 7 and "no_match" not in f and len(seen) == 1


def test_the_asked_config_and_split_are_used_even_past_the_eighth_config_and_in_another_case():
    fetch, seen = _configs_fetch({"extra7": 3}, n_extra=9)
    p = peek_hf("o/d", fetch=fetch, config="EXTRA7", split="test", where="\"category\"='natural'")
    assert seen[0] == {"config": "extra7", "split": "test", "where": "\"category\"='natural'"}
    assert p["sample"] == {"config": "extra7", "split": "test", "rows": [{"text": "a", "category": "amend"}]}
    assert "extra7" in p["configs"] and "extra8" in p["configs"]["…"]["names"]
    assert p["filter"]["matching_rows"] == 3


# ---------------------------------------------------------------------- trajectories: fixtures like the real rows

def _events_row(scaffold, model, events, repo="aallan/vera", resolved=1):
    traj = {"schema_version": "1.1.0", "trajectory_id": f"{scaffold}-1", "repository": repo,
            "participant": {"key": f"{scaffold}/{model}", "scaffold": scaffold, "model": model},
            "prompts": [{"role": "system", "content": "Always edit files."},
                        {"role": "user", "content": "Indexing through a refinement alias drops the function."}],
            "events": [{"seq": 0, "type": "prompt", "messages": []}, *events]}
    return {"trajectory_id": f"{scaffold}-1", "instance_id": "aallan__vera-662", "repo": repo, "scaffold": scaffold,
            "model": model, "resolved": resolved, "trajectory": json.dumps(traj), "model_patch": "diff --git"}


def _call(seq, tool, cid, **inp):
    return {"seq": seq, "type": "tool_call", "tool": tool, "tool_call_id": cid, "input": inp}


def _result(seq, cid, content, **kw):
    return {"seq": seq, "type": "tool_result", "tool_call_id": cid, "content": content, "status": "success", **kw}


def _names(ex):
    return [c["function"]["name"] for m in ex["messages"] if m["role"] == "assistant" for c in m.get("tool_calls", [])]


def test_claude_code_runs_in_swe_rebench_events_become_examples():
    row = _events_row("claude-code", "claude-opus-4-7", [
        {"seq": 1, "type": "attempt_start", "tools": ["Bash", "Edit", "Read"]},
        _call(2, "Bash", "t1", command="ls /vera", description="list"), _result(3, "t1", "README.md\nvera"),
        {"seq": 4, "type": "assistant_message", "content": "Now the fix."},
        _call(5, "Read", "t2", file_path="/vera/vera/wasm/inference.py", offset=10, limit=20),
        _result(6, "t2", "def f(): pass"),
        _call(7, "Edit", "t3", file_path="/vera/vera/wasm/inference.py", old_string="pass", new_string="return 1",
              replace_all=False),
        _result(8, "t3", "edited"),
        {"seq": 9, "type": "background_task", "action": "task_started"},
        {"seq": 10, "type": "final_message", "content": "Fixed the alias."}])
    t, why = convert_row("nebius/SWE-rebench-leaderboard-trajectories", row, 0)
    assert why == "" and t.cwd == "/vera"
    (ex,), _ = examples(t)
    assert _names(ex) == ["bash", "read", "edit"]
    first = json.loads(ex["messages"][2]["tool_calls"][0]["function"]["arguments"])
    assert first["command"] == "ls ."  # the task's checkout is the repo root


def test_codex_swelike_and_cursor_events_and_rows_that_do_not_convert():
    codex = _events_row("codex", "gpt-5.5", [
        _call(2, "shell", "i2", command="/bin/bash -lc 'sed -i '\\''s/a/b/'\\'' vera/x.py'"),
        _result(3, "i2", "", exit_code=0),
        {"seq": 4, "type": "file_change", "changes": [{"kind": "update", "path": "/vera/vera/x.py"}]}])
    swelike = _events_row("swelike", "claude-opus-5-5", [
        _call(2, "bash_terminal", "b1", command="cd /ActorForth; ls"), _result(3, "b1", "src"),
        _call(4, "create", "b2", FILENAME="src/new.erl"), _result(5, "b2", "created")], repo="ActorForth/ActorForth")
    junie = _events_row("junie", "claude-opus-4-8", [{"seq": 2, "type": "agent_step", "name": "Found", "content": "x"}])
    cut = {**_events_row("swelike-py", "m", []), "trajectory": '"{\\"schema_version\\": \\"1.1'}  # a truncated cell
    unsolved = _events_row("codex", "gpt-5.5", [], resolved=0)
    traces, why, agents, models = convert_rows("nebius/SWE-rebench-leaderboard-trajectories",
                                               [codex, swelike, junie, cut, unsolved])
    assert len(traces) == 2 and agents == {"codex": 1, "swelike": 1}
    assert why == {"no tool calls an OpenTrain model can learn from (shell, read, write, edit, search)": 1,
                   "trajectory is not a list of messages or SWE-rebench events": 1, "not resolved": 1}
    cmd = traces[0].steps[1].tools[0].args["command"]
    assert cmd == "sed -i 's/a/b/' vera/x.py"  # codex's /bin/bash -lc wrapper is gone
    assert traces[1].cwd == "/ActorForth" and [u.kind for s in traces[1].steps for u in s.tools] == ["shell", "write"]


def test_openhands_rows_with_string_arguments_and_tool_turns():
    traj = [{"role": "system", "content": "You are OpenHands agent", "tool_calls": None},
            {"role": "user", "content": "<uploaded_files>\n/workspace/pkg__1.0\n</uploaded_files>\nFix the path bug"},
            {"role": "assistant", "content": "Look.", "tool_calls": [{"id": "c1", "type": "function", "function": {
                "name": "str_replace_editor", "arguments": json.dumps({"command": "view", "path": "/workspace/pkg__1.0/a.py"})}}]},
            {"role": "tool", "name": "str_replace_editor", "tool_call_id": "c1", "content": "1 x = '\\\\'"},
            {"role": "assistant", "content": "", "tool_calls": [{"id": "c2", "type": "function", "function": {
                "name": "think", "arguments": json.dumps({"thought": "hmm"})}}]},
            {"role": "tool", "name": "think", "tool_call_id": "c2", "content": "Your thought has been logged."},
            {"role": "assistant", "content": "", "tool_calls": [{"id": "c3", "type": "function", "function": {
                "name": "str_replace_editor", "arguments": json.dumps({"command": "str_replace",
                                                                       "path": "/workspace/pkg__1.0/a.py",
                                                                       "old_str": "'\\\\'", "new_str": "'/'"})}}]},
            {"role": "tool", "name": "str_replace_editor", "tool_call_id": "c3", "content": "edited"},
            {"role": "assistant", "content": "", "tool_calls": [{"id": "c4", "type": "function", "function": {
                "name": "finish", "arguments": json.dumps({"message": "Done."})}}]}]
    row = {"trajectory_id": "chatcmpl-1", "instance_id": "pkg-1", "repo": "o/pkg", "trajectory": traj,
           "tools": [{"function": {"name": "execute_bash"}}], "resolved": 1}
    (t,), why, _, _ = convert_rows("nebius/SWE-rebench-openhands-trajectories", [row, {**row, "resolved": 0}])
    assert why == {"not resolved": 1} and t.cwd == "/workspace/pkg__1.0"
    (ex,), _ = examples(t)
    assert _names(ex) == ["read", "edit"]


def test_mini_swe_agent_bash_blocks():
    msgs = [{"role": "system", "content": "Your response must contain exactly ONE bash code block"},
            {"role": "user", "content": "<pr_description>\nThe serializer returns nothing\n</pr_description>"},
            {"role": "assistant", "content": "THOUGHT: look first.\n\n```bash\nls -la\n```\n"},
            {"role": "user", "content": "<returncode>0</returncode>\n<output>\nbleach\n</output>"},
            {"role": "assistant", "content": "THOUGHT: fix it.\n\n```bash\nsed -i 's/x/y/' /testbed/bleach/a.py\n```"},
            {"role": "user", "content": "<returncode>0</returncode>\n<output>\n</output>"},
            {"role": "assistant", "content": "```bash\necho COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT && git diff\n```"},
            {"role": "user", "content": "<returncode>0</returncode>\n<output>diff</output>"}]
    rows = [{"messages": msgs, "model": "qwen3-coder-30b", "instance_id": "bleach-1", "verified": True},
            {"messages": msgs, "model": "qwen3-coder-30b", "instance_id": "bleach-2", "verified": False}]
    (t,), why, _, models = convert_rows("ricdomolm/mini-coder-trajs-400k", rows)
    assert why == {"not resolved": 1} and models == {"qwen3-coder-30b": 1}
    shells = [u for s in t.steps for u in s.tools]
    assert [u.args["command"] for u in shells] == ["ls -la", "sed -i 's/x/y/' bleach/a.py"]
    assert shells[0].output.strip() == "bleach" and shells[0].exit_code == 0
    (ex,), _ = examples(t)
    assert _names(ex) == ["bash", "bash"]


def test_generic_converter_reads_sharegpt_and_hermes_and_says_why_not():
    convo = [{"from": "human", "value": "In /testbed fix the bug in a.py"},
             {"from": "gpt", "value": '<tool_call>{"name": "edit_file", "arguments": {"command": "str_replace", '
                                      '"path": "/testbed/a.py", "old_str": "1", "new_str": "2"}}</tool_call>'},
             {"from": "observation", "value": "<tool_response>ok</tool_response>"}]
    t, why = convert_row("someone/new-trajs", {"conversations": convo}, 0)
    assert why == "" and [u.kind for s in t.steps for u in s.tools] == ["edit"]
    assert t.steps[1].tools[0].output == "ok"
    _, why = convert_row("someone/new-trajs", {"messages": [{"role": "user", "content": "hi"},
                                                            {"role": "assistant", "content": "hello"}]}, 0)
    assert why.startswith("no tool calls")
    _, why = convert_row("someone/new-trajs", {"question": "q", "answer": "a"}, 0)
    assert why.startswith("no messages/trajectory/conversations column")


# ---------------------------------------------------------------------- license and provenance

def test_provenance_shows_license_producer_and_provider_terms_without_deciding():
    lb = provenance("nebius/SWE-rebench-leaderboard-trajectories", SPECS["nebius/SWE-rebench-leaderboard-trajectories"],
                    agents={"claude-code": 3, "swelike-py": 1}, models={"claude-opus-4-7": 3, "qwen3.6-27b": 1})
    assert lb["license"] == "CC-BY-4.0" and lb["model_output_terms"].startswith(TERMS_NOTE)
    assert "claude-opus-4-7" in lb["model_output_terms"] and "qwen" not in lb["model_output_terms"]
    oh = provenance("nebius/SWE-rebench-openhands-trajectories", SPECS["nebius/SWE-rebench-openhands-trajectories"])
    assert "model_output_terms" not in oh and oh["models"] == "Qwen3-Coder-480B-A35B-Instruct"
    smith = provenance("SWE-bench/SWE-smith-trajectories", SPECS["SWE-bench/SWE-smith-trajectories"])
    assert smith["model_output_terms"] == TERMS_NOTE
    spec_only = provenance("nebius/Longtail-SWE-trajectories", SPECS["nebius/Longtail-SWE-trajectories"])
    assert "models vary by row" in spec_only["model_output_terms"]
    none = provenance("x/y", None)
    assert none == {"dataset": "x/y"}  # no licence declared: nothing said about it
    for name, spec in SPECS.items():  # every spec says its license and who made it
        assert spec["license"] and spec["agent"] and spec["model"] and spec.get("format"), name


# ---------------------------------------------------------------------- reading and importing

def test_where_clause_and_filtered_paging():
    spec = SPECS["nebius/SWE-rebench-leaderboard-trajectories"]
    assert where_clause(spec, scaffold="claude-code", model="o'x") == \
        '"resolved"=1 AND "scaffold"=\'claude-code\' AND "model"=\'o\'\'x\''
    assert where_clause(spec, resolved_only=False) is None
    with pytest.raises(ValueError):
        where_clause(SPECS["SWE-bench/SWE-smith-trajectories"], scaffold="x")
    pages: list[dict] = []

    def fetch(url):
        q = _q(url)
        pages.append(q)
        off, n = int(q["offset"][0]), int(q["length"][0])
        return {"num_rows_total": 45, "rows": [{"row": {"i": i}} for i in range(off, min(off + n, 45))]}

    rows, got = read_rows("d/x", config="c", split="train", limit=100, where='"resolved"=1', fetch=fetch)
    assert len(rows) == 45 and got["matching"] == 45 and all(p["where"] == ['"resolved"=1'] for p in pages)
    assert max(int(p["length"][0]) for p in pages) <= 20


def test_import_writes_examples_and_provenance_and_never_imports_zero(tmp_path):
    from opentrain.kernel.tools.coding import import_public, public_sources

    good = _events_row("claude-code", "claude-opus-4-7", [
        _call(2, "Edit", "t", file_path="/vera/a.py", old_string="1", new_string="2"), _result(3, "t", "ok")])
    junie = _events_row("junie", "x", [])

    def fetch_for(rows):
        def fetch(url):
            assert "/filter?" in url and _q(url)["where"] == ['"resolved"=1 AND "scaffold"=\'claude-code\'']
            return {"num_rows_total": len(rows), "rows": [{"row": r} for r in rows]}
        return fetch

    name = "nebius/SWE-rebench-leaderboard-trajectories"
    spec = SPECS[name]
    clause = where_clause(spec, scaffold="claude-code")
    d = tmp_path / "traces"
    d.mkdir()
    r = import_public(d, name, spec, 10, clause=clause, fetch=fetch_for([good, junie]))
    assert r["examples"] == 1 and r["converted"] == 1 and r["license"] == "CC-BY-4.0"
    assert r["not_converted"] and r["model_output_terms"].startswith(TERMS_NOTE)
    (src,) = public_sources(tmp_path)
    assert src["dataset"] == name and src["license"] == "CC-BY-4.0" and src["model_output_terms"]
    with pytest.raises(DatasetError, match="nothing to train on .*no tool calls"):
        import_public(d, name, spec, 10, clause=clause, fetch=fetch_for([junie]))


def test_an_unknown_dataset_is_tried_with_the_generic_converter_and_its_solved_column(tmp_path):
    from opentrain.kernel.tools.coding import import_public

    msgs = [{"role": "user", "content": "fix /testbed/a.py"},
            {"role": "assistant", "content": "", "tool_calls": [{"id": "1", "function": {
                "name": "bash", "arguments": json.dumps({"command": "sed -i s/1/2/ /testbed/a.py"})}}]},
            {"role": "tool", "tool_call_id": "1", "content": ""}]

    def fetch(url):
        if "/splits?" in url:
            return {"splits": [{"config": "default", "split": "train"}]}
        if "/api/datasets/" in url:
            return {"tags": []}  # no license on the card
        if "/info?" in url:
            return {"dataset_info": {"features": {"messages": [], "success": {"dtype": "bool"}}}}
        if "/filter?" in url:
            assert _q(url)["where"] == ['"success"=true']
            return {"num_rows_total": 2, "rows": [{"row": {"messages": msgs, "success": True}},
                                                  {"row": {"messages": "not a list", "success": True}}]}
        raise AssertionError(url)

    r = import_public(tmp_path, "someone/agent-trajs", {}, 50, fetch=fetch)
    assert r["examples"] == 1 and r["converted"] == 1 and r["filter"] == '"success"=true'
    assert "license" not in r and "license_note" not in r
    assert r["not_converted"] == {"trajectory is not a list of messages or SWE-rebench events": 1}


def test_a_later_human_message_is_a_new_request_not_a_tool_result():
    """A message from the person after the work began was dropped, or written over the output of calls already
    answered. It is a user step now, and calls still open stay unanswered."""
    from opentrain.data.traces.public import trace_from_messages

    call = {"id": "c1", "type": "function", "function": {"name": "bash", "arguments": '{"command": "ls"}'}}
    msgs = [{"role": "user", "content": "fix the importer in /testbed"},
            {"role": "assistant", "content": "", "tool_calls": [call]},
            {"role": "tool", "tool_call_id": "c1", "content": "a.py"},
            {"role": "user", "content": "great, now add a test"},
            {"role": "assistant", "content": "<function=bash><parameter=command>cat a.py</parameter></function>"},
            {"role": "user", "content": "OBSERVATION:\nprint(1)"},
            {"role": "assistant", "content": "<function=bash><parameter=command>pytest</parameter></function>"},
            {"role": "user", "content": "stop, use unittest"}]
    t = trace_from_messages(msgs, "t1", "hf:x")
    assert [s.text for s in t.steps if s.source == "user"] == [
        "fix the importer in /testbed", "great, now add a test", "stop, use unittest"]
    calls = [u for s in t.steps for u in s.tools]
    assert [u.output for u in calls] == ["a.py", "print(1)", None]
