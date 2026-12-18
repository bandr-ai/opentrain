"""A recipe carries the choices only a measurement settles, and a trained version says what it really is: the model
it was trained on, the prompt it learned under, and whether its run finished."""

from __future__ import annotations

from types import SimpleNamespace

from test_recipe_design import RECIPE

from opentrain.recipes import design as D


def test_a_recipe_keeps_its_open_choices_and_shows_them():
    r = D.check({**RECIPE, "options": [
        {"choice": "base model", "values": ["Qwen/Qwen3.5-4B", "Qwen/Qwen3.5-9B"], "why": "size vs quality",
         "compare": "best prompt on 50 dev rows"},
        {"what": "teacher style", "candidates": ["short replies", "long replies", "steps first"]},
        {"choice": "framework", "values": ["unsloth"]},  # one candidate is no choice
        "not an object"]})
    assert [o["choice"] for o in r.options] == ["base model", "teacher style"]
    assert r.options[1]["values"] == ["short replies", "long replies", "steps first"]
    text = D.render(r)
    assert "Open choices" in text and "Qwen/Qwen3.5-4B · Qwen/Qwen3.5-9B" in text and "Compare: best prompt" in text
    assert D.check(r.public()).options == r.options  # what is saved reads back the same
    html = str(D.page(r))
    assert "Open choices" in html


def test_a_run_cut_short_is_never_a_finished_run():
    """Decided from what the run recorded (steps done against planned, its trainer's stop flags, what it logged),
    with no fixed list of reasons."""
    from opentrain.recipes.backends.modal_backend import partial_run

    assert partial_run({"step": 200}, {"total_steps": 200}) is None  # finished
    cap = partial_run({"step": 80}, {"total_steps": 200, "stop_note": "reached the $3.00 left under the limit"})
    assert cap["progress"] == 0.4 and cap["note"] == "stopped at step 80/200 (reached the $3.00 left under the limit)"
    flagged = partial_run({"step": 50, "stopped_at_cap": True}, {"last_note": "stopped at the time cap"})
    assert flagged["why"] == "stopped at the time cap" and flagged["of"] is None
    assert partial_run({"step": 30}, {"total_steps": 40})["why"] is None  # short, with nothing said about why


BASE = "Qwen/Qwen3.5-9B"


def _status(tmp_path, monkeypatch, launched, record=None):
    from opentrain.evals.registry import Registry
    from opentrain.kernel import trainfile
    from opentrain.recipes.backends import JobStatus
    from opentrain.recipes.service import RunService

    state = tmp_path / ".opentrain"
    state.mkdir()
    # the chat's model was switched to a 4B after this 9B job launched
    srv = RunService(state, "trainer", None, trainfile.parse("trainer  modal\nbase model  Qwen/Qwen3.5-4B"))
    rid = srv.ledger.reserve(1.0, "training", srv.run.run_id)

    class B:
        def status(self, jid):
            return JobStatus(job_id=jid, state="succeeded", cost_usd=0.5, checkpoint="modal://job1",
                             detail="done in 3 min")

    class Store:
        def __init__(self, st):
            pass

        def load(self, jid):
            return record or {}

    monkeypatch.setattr(srv, "_job_event", lambda jid: {"backend": "modal", "estimate_usd": 1.0, "reservation": rid,
                                                         **launched})
    monkeypatch.setattr("opentrain.recipes.backends.get_backend", lambda name, st: B())
    monkeypatch.setattr("opentrain.recipes.backends.JobStore", Store)
    out = srv.t_train_status("j")
    return out, Registry(state).get(out["version"])


def test_a_version_is_the_model_its_job_trained_with_the_prompt_it_learned_under(tmp_path, monkeypatch):
    out, v = _status(tmp_path, monkeypatch, {"spec": {"lora_rank": "16", "base_model": BASE},
                                            "dataset": "tickets", "trained_system": "You are the helpdesk."})
    assert v.base_model == BASE  # not the chat's model now: an adapter on the wrong base is scored wrong
    assert v.dataset == "tickets" and v.serving["trained_system"] == "You are the helpdesk."
    assert "partial" not in out and "partial" not in v.serving


def test_a_partial_run_says_so_and_its_version_is_marked(tmp_path, monkeypatch):
    part = {"step": 80, "of": 200, "why": "reached the spend limit"}
    out, v = _status(tmp_path, monkeypatch, {"spec": {"lora_rank": "16", "base_model": BASE}}, {"partial": part})
    assert out["partial"] == part and out["detail"].startswith("PARTIAL: stopped at step 80/200 (reached the spend limit)")
    assert v.serving["partial"] == part


def test_a_trained_version_is_served_with_its_training_prompt_unless_the_caller_sends_one():
    from opentrain.serve.serving import with_system

    v = SimpleNamespace(system_prompt=None, serving={"trained_system": "You are the helpdesk."})
    body = with_system(v, {"messages": [{"role": "user", "content": "hi"}]})
    assert body["messages"][0] == {"role": "system", "content": "You are the helpdesk."}
    own = {"messages": [{"role": "system", "content": "mine"}, {"role": "user", "content": "hi"}]}
    assert with_system(v, own) == own
    assert with_system(v, {"system": "mine", "messages": []}, anthropic=True)["system"] == "mine"
    assert with_system(v, {"messages": []}, anthropic=True)["system"] == "You are the helpdesk."
    plain = SimpleNamespace(system_prompt=None, serving={})
    assert with_system(plain, {"messages": []}) == {"messages": []}


def test_the_job_records_the_dataset_and_its_system_prompt(tmp_path):
    from opentrain.data.datasets import Datasets
    from opentrain.recipes.service import _trained_with

    Datasets(tmp_path).add("tickets", [{"prompt": "q", "completion": "a"}], heldout=0.0, system="Be the helpdesk.")
    assert _trained_with(tmp_path, {"dataset": "tickets"}) == {"dataset": "tickets",
                                                              "trained_system": "Be the helpdesk."}
    assert _trained_with(tmp_path, {}) == {}
