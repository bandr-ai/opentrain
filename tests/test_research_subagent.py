"""Research as a subagent: it reads within a budget, files a checked table of recipes that lands on the chat's
Live tab, cannot spend, and hands the rows back for the main agent to cite in the plan."""

from __future__ import annotations

import json

import pytest

from opentrain.kernel.engines.scripted import ScriptedProvider
from opentrain.recipes import research as R
from opentrain.recipes import research_recipes as RR


def _row(**over):
    row = {"source": "Agent traces SFT (2025)", "url": "https://arxiv.org/abs/2501.00001",
           "result": "pass rate 7.0% to 20.6% on a 500-task coding benchmark",
           "data": "491 passing agent trajectories with tool calls", "format_match": "yes",
           "method": "LoRA SFT, rank 32, lr 1e-4, 2 epochs, 16k tokens",
           "why": "their ablation: passing trajectories only; failures added nothing",
           "run_as": {"method": "sft", "rank": 32, "lr": 1e-4, "epochs": 2, "max_tokens": 16384},
           "evidence": "strong"}
    row.update(over)
    return row


REPORT = {"question": "SFT a 4B coding agent on a few hundred traces: what settings moved pass rate?",
          "rows": [_row(), _row(source="Keep what passes (2025)", url="https://arxiv.org/abs/2502.00002",
                                result="11% to 20% after one round of 10 samples per task",
                                run_as={"method": "rejection", "rank": 32}, evidence="medium")],
          "try_first": "R1: it matches our data (agent traces with tool calls) and fits the budget.",
          "thin": "No source trained a 4B; the closest is 7B.", "dropped": "Two surveys and one 70B-only method."}


# ------------------------------------------------------------------ the report


def test_a_report_ties_each_result_to_its_recipe_and_renders_as_a_table():
    r = RR.check_report(REPORT)
    assert [x.run_as["method"] for x in r.rows] == ["sft", "rejection"]
    text = RR.render(r)
    lines = text.splitlines()
    assert lines[2].startswith("| # | Source | Result") and lines[4].startswith("| R1 | [Agent traces")
    assert lines[2].count("|") == lines[4].count("|") and "Try first: R1" in text
    assert "Evidence is thin" in text
    p = RR.page(r)
    table = next(b for b in p["blocks"] if b["type"] == "table")
    assert table["rows"][0][0] == "R1" and table["rows"][0][1].startswith("[Agent traces SFT (2025)](https://")
    assert p["kind"] == "research_recipes" and "first pick R1" in p["summary"]


@pytest.mark.parametrize("bad, why", [
    ({"url": "arxiv 2501"}, "url"),
    ({"result": "it got much better"}, "number"),
    ({"run_as": {"method": "magic"}}, "run_as.method"),
    ({"format_match": "maybe"}, "format_match"),
    ({"evidence": "great"}, "evidence"),
])
def test_a_row_without_a_link_a_number_or_a_mapping_is_refused(bad, why):
    with pytest.raises(RR.ReportError, match=why):
        RR.check_report({**REPORT, "rows": [_row(**bad)]})


def test_a_report_stays_short():
    with pytest.raises(RR.ReportError, match="at most 6"):
        RR.check_report({**REPORT, "rows": [_row()] * 7})
    with pytest.raises(RR.ReportError, match="why is too long"):
        RR.check_report({**REPORT, "rows": [_row(why="word " * 700)]})
    wordy = _row(data="w " * 190, method="w " * 190, why="w " * 190)  # each cell fits; six such rows do not
    with pytest.raises(RR.ReportError, match="under 800"):
        RR.check_report({**REPORT, "rows": [wordy] * 6})
    with pytest.raises(RR.ReportError, match="try_first"):
        RR.check_report({**REPORT, "try_first": ""})


def test_measured_here_only_where_our_runs_gained():
    assert RR.measured("label", "Qwen/Qwen2.5-0.5B-Instruct")["measured"]
    m = RR.measured("label", "Qwen/Qwen3.5-4B")
    assert not m["measured"] and any("76%" in n for n in m["nearby"])  # the MCQ run that did not gain
    assert not RR.measured("coding", "Qwen/Qwen3.5-4B")["measured"]


# ------------------------------------------------------------------ the reading budget


def test_budget_warns_then_refuses_and_never_reads_the_same_thing_twice():
    b = RR.Budget()
    args = {"paper": "2501.00001", "sections": None}
    assert b.refuse("paper_read", args) is None
    assert b.charge("paper_read", args, 100) == ""
    assert "already read" in b.refuse("paper_read", args)
    notes = [b.charge("research_search", {"queries": [f"q{i}"]}, 10) for i in range(b.MAX_CALLS)]
    assert any("quarter" in n for n in notes) and any("10%" in n for n in notes)
    assert "spent" in b.refuse("page_read", {"url": "https://x"})
    assert RR.Budget.load({"research_budget": b.dump()}).calls == b.calls
    big = RR.Budget()
    big.charge("page_read", {"url": "https://a"}, RR.Budget.MAX_CHARS)
    assert "spent" in big.refuse("page_read", {"url": "https://b"})


# ------------------------------------------------------------------ the subagent end to end


ALLOW = [{"action": "*", "resource": "*", "effect": "allow"}]


def test_research_subagent_reads_files_the_table_and_the_main_agent_gets_the_rows(live, monkeypatch):
    searched, read = [], []
    monkeypatch.setattr(R, "search", lambda qs, sources, n, since: searched.append(qs) or
                        {"papers": [{"title": "Agent traces SFT", "id": "2501.00001", "tldr": "SFT on passing traces."}],
                         "practice": [], "unavailable": []})
    monkeypatch.setattr(R, "read", lambda paper, sections: read.append((paper, sections)) or
                        {"title": "Agent traces SFT", "sections": {"method": "LoRA rank 32, lr 1e-4, 2 epochs."}})
    c = live.client(live.proj)
    ScriptedProvider.register("rs", [
        # the main agent hands the question over
        [{"tool": "research_recipes", "input": {"question": REPORT["question"]}}],
        # the research subagent, in its own session
        [{"tool": "research_search", "input": {"queries": ["sft agent traces small model", "rejection sampling"]}}],
        [{"tool": "paper_read", "input": {"paper": "2501.00001", "sections": ["method"]}}],
        [{"tool": "paper_read", "input": {"paper": "2501.00001", "sections": ["method"]}}],  # the same read twice
        [{"tool": "job_start", "input": {}}],  # a spend tool: not its to use
        [{"tool": "recipes_report", "input": {**REPORT, "rows": [_row(url="not a link")]}}],  # refused: fix it
        [{"tool": "recipes_report", "input": REPORT}],
        ["R1 first: it matches our traces. Watch pass rate on sealed tasks. Evidence is thin: no 4B source."],
        # back in the main agent
        ["R1 first: SFT rank 32, lr 1e-4, 2 epochs. It goes in the training step's note."],
    ])
    s = c.post("/api/session", {"model": "scripted/rs", "permissions": ALLOW})
    c.post(f"/api/session/{s['id']}/prompt", {"text": "find recipes"})
    c.post(f"/api/session/{s['id']}/wait", {"timeout": 30})

    parent = [p["tool"] for m in c.get(f"/api/session/{s['id']}/message") for p in m["parts"] if p["type"] == "tool"]
    assert parent[0]["name"] == "research_recipes" and parent[0]["state"] == "completed", parent[0]
    out = json.loads(parent[0]["output"])
    assert [r["cite"] for r in out["rows"]] == ["R1", "R2"] and out["rows"][0]["run_as"]["method"] == "sft"
    assert out["measured_here"] is False and "note" in out["next"]

    child = next(x for x in c.get("/api/session", children="1") if x.get("parent_id") == s["id"])
    assert child["agent"] == "research"
    tools = [p["tool"] for m in c.get(f"/api/session/{child['id']}/message") for p in m["parts"]
             if p["type"] == "tool"]
    by = [(t["name"], t["state"]) for t in tools]
    assert by[0] == ("research_search", "completed") and by[1] == ("paper_read", "completed")
    assert by[2] == ("paper_read", "error") and "already read" in tools[2]["error"]
    assert by[3] == ("job_start", "error") and "research agent cannot use" in tools[3]["error"]
    assert by[4] == ("recipes_report", "error") and "url" in tools[4]["error"]
    assert by[5] == ("recipes_report", "completed")
    assert len(read) == 1 and searched  # the repeat never reached the network

    brief = c.get(f"/api/session/{child['id']}/message")[0]["parts"][0]["text"]
    assert "Research brief (before the first paid run)" in brief and "Measured here: nothing" in brief

    pages = [a for a in c.get("/api/artifacts") if a.get("kind") == "research_recipes"]
    assert len(pages) == 1 and pages[0]["session_id"] == s["id"] and pages[0]["tab"] == "live"


def test_only_the_research_subagent_files_reports_and_the_main_agent_does_not_see_its_tools(live):
    c = live.client(live.proj)
    ScriptedProvider.register("rs2", [[{"tool": "recipes_report", "input": REPORT}], ["ok"]])
    s = c.post("/api/session", {"model": "scripted/rs2", "permissions": ALLOW})
    c.post(f"/api/session/{s['id']}/prompt", {"text": "go"})
    c.post(f"/api/session/{s['id']}/wait", {"timeout": 20})
    t = [p["tool"] for m in c.get(f"/api/session/{s['id']}/message") for p in m["parts"] if p["type"] == "tool"][0]
    assert t["state"] == "error" and "only the research subagent" in t["error"]
    offered = {x["name"] for x in c.get(f"/api/session/{s['id']}/tools")}
    assert "recipes_report" not in offered and "page_read" not in offered


def test_the_research_agent_can_only_read():
    from opentrain.kernel.agent import Agents

    class P:
        def __init__(self, d):
            self.directory = d

    import tempfile
    from pathlib import Path

    a = Agents(P(Path(tempfile.mkdtemp()))).find("research")
    assert a is not None and a.subagent and not a.primary and a.steps <= 40
    allowed = {r["action"] for r in a.permissions if r["effect"] == "allow"}
    assert allowed == {"research_search", "paper_read", "page_read", "recipes_report", "todo", "*_help"}
    assert {"action": "*", "resource": "*", "effect": "deny"} in a.permissions
