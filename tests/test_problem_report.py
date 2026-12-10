"""The agent reports a problem with OpenTrain itself (`status report`) instead of working around it."""

from __future__ import annotations

from test_autonomous import _run, _session, _tools, isolated  # noqa: F401 - its config folder, per test


def test_a_problem_with_opentrain_is_reported_not_worked_around(live):
    """The agent says what broke (a tool that fails silently, a contract that does not say what it needs)
    instead of reading OpenTrain's code; each report is recorded and listed in `opentrain report`."""
    from opentrain.app.report import collect

    call = {"tool": "status", "input": {"action": "report", "kind": "contract", "tool": "eval dataset",
                                        "seen": "eval dataset refused `limit` but its description lists it"}}
    c, s = _session(live, "a13", [[call], ["Reported; carrying on."]])
    _run(c, s["id"], "go")
    t = _tools(c, s["id"])[0]
    assert t["state"] == "completed" and "Carry on" in t["output"]
    p = live.hub.project(live.proj)
    (rec,) = p.store.find("problem")
    assert rec["kind"] == "contract" and rec["tool"] == "eval dataset" and rec["session_id"] == s["id"]
    assert any("contract eval dataset: eval dataset refused" in r for r in collect(p.directory)["agent_reports"])
