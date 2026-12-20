"""Data, eval and research code records facts and leaves the judgment to the agent: no refusal that enforces a
method, no silent cap, no size the agent did not state."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from opentrain.evals import graders
from opentrain.kernel.integrity import leaks
from opentrain.kernel.tool import ToolError


def _msgs(prompt: str, answer: str = "ok") -> list[dict[str, str]]:
    return [{"role": "user", "content": prompt}, {"role": "assistant", "content": answer}]


def test_a_held_out_prompt_that_appears_twice_is_still_checked_for_copies_and_the_rule_is_named():
    """A short held-out prompt was exempt from the copy check when two held-out rows held it: a duplicated held-out
    prompt is exactly where a copy matters most. All three copies are caught."""
    q = "What is the capital of Burkina Faso?"
    held = [(q, "Ouagadougou"), (q, "Ouagadougou"), ("Name a prime above ten", "11")]
    train = [_msgs(f"Quiz: {q.lower()} Answer briefly."), _msgs("Warm-up: name a prime above ten, quickly.")]
    assert leaks(held, train) == [(0, "prompt"), (1, "prompt"), (2, "prompt")]
    own = [("What is the capital of France?", "Paris"), ("Name a prime above ten", "11")]
    rules: dict = {}
    found = leaks(own, [_msgs("Quiz: what is the capital of France? Answer briefly.")], rules=rules)
    assert found == [(0, "prompt")] and rules == {(0, "prompt"): "short-copy"}  # a real copy, and which rule
    rules = {}
    assert leaks(own, [_msgs("What is the capital of France?")], rules=rules) == [(0, "prompt")]
    assert rules == {(0, "prompt"): "prompt-equal"}


def test_a_price_is_quoted_at_the_numbers_the_agent_states_never_at_assumed_ones(tmp_path):
    from opentrain.kernel.tools.research import research_price

    ctx = SimpleNamespace(project=SimpleNamespace(state=tmp_path), session_id=None)
    with pytest.raises(ToolError, match="give tokens_per_row, epochs"):
        research_price(ctx, base_model="Qwen/Qwen3-4B", rows=1000)
    with pytest.raises(ToolError, match="give max_tokens"):
        research_price(ctx, teacher="fake/x", generate_rows=100)


def test_a_search_runs_its_cap_of_queries_and_names_the_ones_it_dropped(tmp_path, monkeypatch):
    """Each query fans out to every source, so one call runs ``MAX_QUERIES``; the fifth and sixth were dropped
    silently before, and now the result names them."""
    from opentrain.recipes import research as R

    asked: list[str] = []

    def fetch(q, n):
        asked.append(q)
        return []

    out = R.search([f"query {i}" for i in range(6)], ["hf"], 5, fetch={"hf": fetch}, chase=lambda *a, **k: [])
    assert sorted(asked) == [f"query {i}" for i in range(R.MAX_QUERIES)]
    assert out["queries_dropped"] == {"count": 2, "queries": ["query 4", "query 5"]}


def test_grader_controls_report_what_they_saw_and_only_a_failed_reference_is_wrong():
    cases = [("r1", "q1", "SELECT 1"), ("r2", "q2", "SELECT 2")]
    any_valid = {"type": "command", "command": "echo 1"}  # passes any answer: right for some tasks
    found = graders.control_findings(any_valid, cases)
    assert set(found) == {"passes an empty answer", "passes another row's reference answer",
                          "passes the prompt echoed back as the answer"}
    assert not any(k.startswith(graders.OWN_REFERENCE) for k in found)
    assert any(k.startswith(graders.OWN_REFERENCE) for k in graders.control_findings({"type": "command",
                                                                                       "command": "echo 0"}, cases))


def test_a_grader_says_its_pass_threshold_and_whether_it_is_the_default():
    assert "passes at score >= 0.7 (OpenTrain's default" in graders.describe({"type": "judge"})
    assert "passes at score >= 0.9" in graders.describe({"type": "command", "command": "x", "threshold": 0.9})
    assert "passes at" not in graders.describe({"type": "exact"})
