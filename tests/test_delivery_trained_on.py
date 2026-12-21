"""The deliverable's "Trained on" comes from training evidence (the job's frozen set, declared files), never from
the dataset a version is linked to; an import keeps every key a message came with."""

from __future__ import annotations

from opentrain.app import delivery
from opentrain.data.datasets import Datasets, normalize
from opentrain.evals.registry import Registry


def test_a_version_registered_on_a_test_says_what_it_was_trained_on_not_the_test(tmp_path):
    """R7 search-picks: README said "Trained on: dataset search-picks-test" for weights declared from
    build/train.jsonl; trl's prompt version v1 said "Trained on: dataset trl-1.18.2-eval"."""
    proj = tmp_path / "proj"
    proj.mkdir()
    state = proj / ".opentrain"
    reg = Registry(state)
    v = reg.add(run_id=None, base_model="org/base", backend="local", checkpoint=str(tmp_path / "a"),
                dataset="picks-test", origin={"source": "a", "kind": "adapter",
                                              "data": {"rows": 18302, "files": ["build/train.jsonl"]}})
    p = reg.add_prompt("modal/org/base", "Be brief.", base_model="org/base", dataset="picks-eval")
    o = reg.add(run_id=None, base_model="org/base", backend="local", checkpoint=str(tmp_path / "b"),
                dataset="picks-test", origin={"source": "b", "kind": "adapter"})
    readme = (proj / "opentrain-delivery" / "README.md").read_text()
    assert "Trained on: dataset picks-test" not in readme and "Trained on: dataset picks-eval" not in readme
    assert "Trained on: 18302 rows declared from build/train.jsonl" in readme
    assert "Trained on: no training: a prompt version, written on dataset picks-eval" in readme
    assert "not declared" in delivery.trained_on(state, o)


def test_a_message_keeps_its_reasoning_content(tmp_path):
    """R7 trl: rows with reasoning_content imported with it dropped and "dropped": {} said."""
    raw = {"messages": [{"role": "user", "content": "q"},
                        {"role": "assistant", "content": "a", "reasoning_content": "because"}]}
    assert normalize(raw)["messages"][1]["reasoning_content"] == "because"
    ds = Datasets(tmp_path / ".opentrain")
    ds.add("r", [raw, {"messages": [{"role": "user", "content": "q2"},
                                    {"role": "assistant", "content": "b", "reasoning_content": "r2"}]}])
    kept = [m for r in ds.rows("r") + ds.heldout_rows("r") for m in r["messages"] if m["role"] == "assistant"]
    assert {m.get("reasoning_content") for m in kept} == {"because", "r2"}
