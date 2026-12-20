"""Measured costs: what finished jobs cost here, what the chat's room buys at those rates, a first batch's rate
extrapolated to the recipe's full size, and read-only prices for research. Information only, never a refusal."""

from __future__ import annotations

import time
from types import SimpleNamespace

from opentrain.kernel import costs
from opentrain.kernel.spend import Ledger, set_limit


def _project(tmp_path, run_id="run1"):
    from opentrain.kernel.project import Project

    project = Project(tmp_path, state=tmp_path / "state")
    sid = project.create_session()["id"]
    project.store.update("session", sid, {"metadata": {"run_id": run_id}})
    return project, sid


def _job(project, sid, kind, usd, minutes, **fields):
    t = time.time()
    return project.store.create("job", {"session_id": sid, "kind": kind, "title": fields.pop("title", kind),
                                        "state": fields.pop("state", "succeeded"), "cost_usd": usd,
                                        "time": {"created": t, "started": t, "ended": t + minutes * 60}, **fields})


M4, M9 = "Qwen/Qwen3-4B", "Qwen/Qwen3-8B"


def _run(project, sid, usd, minutes, model=M4, gpu="NVIDIA L40S", **fields):
    return _job(project, sid, "train", usd, minutes, base_model=model, runtime={"device": gpu}, **fields)


def _pick(project, sid, model):
    project.store.update("session", sid, {"metadata": {"model": {"base_model": model}}})


def test_run_rates_are_kept_per_base_model_and_gpu(tmp_path):
    project, sid = _project(tmp_path)
    _run(project, sid, 0.40, 20)
    _run(project, sid, 0.50, 24)
    _run(project, sid, 6.0, 90, model=M9, gpu="NVIDIA H100 80GB HBM3")  # another model: never averaged in
    _run(project, sid, 9.0, 90, state="failed")  # a failed run is no rate
    _job(project, sid, "label", 0.20, 4, result={"rows_added": 4000, "into": "gen"})
    rates = costs.measured(project)
    assert rates[costs.run_unit(M4, "L40S")] == {"usd": 0.45, "minutes": 22.0, "jobs": 2}
    assert rates[costs.run_unit(M9, "H100")]["usd"] == 6.0
    assert rates["rows:generated"]["usd"] == 0.05 and rates["rows:generated"]["minutes"] == 1.0


def test_more_runs_are_counted_only_from_the_chats_model_on_each_gpu(tmp_path):
    project, sid = _project(tmp_path)
    _run(project, sid, 0.45, 22)
    _run(project, sid, 6.0, 90, model=M9, gpu="NVIDIA H100 80GB HBM3")
    _job(project, sid, "label", 0.20, 4, result={"rows_added": 4000})
    set_limit(project.state, "run1", 14.0)
    Ledger(project.state).charge(2.24, "earlier work", run_id="run1")
    _pick(project, sid, M4)
    line = costs.buys_line(project, sid)
    assert line.startswith(costs.MARK)
    assert f"a training run (sft) of {M4} on L40S ≈ $0.45, 22 min" in line and "1k generated rows ≈ $0.05" in line
    assert f"$11.76 left ≈ 26 more (sft) on L40S (runs of {M4})" in line  # not a median with the 8B run
    _pick(project, sid, "Qwen/Qwen3-1.7B")
    assert "a run of Qwen/Qwen3-1.7B: not measured here" in costs.buys_line(project, sid)


def test_with_no_limit_it_says_what_the_next_run_costs(tmp_path):
    project, sid = _project(tmp_path)
    _run(project, sid, 0.45, 22)
    _pick(project, sid, M4)
    assert f"No spend limit; the next training run (sft) of {M4} on L40S ≈ $0.45" in costs.buys_line(project, sid)
    assert costs.buys_line(_project(tmp_path / "empty")[0], sid) == ""  # nothing measured: nothing to say


def _scored(project, sid, score, kind="eval", **fields):
    return _job(project, sid, kind, 0.1, 2, dataset="d", split="dev", result={"mean_score": score, "graded": 10},
                **fields)


def test_a_one_setting_sweep_whose_best_is_at_the_edge_is_named(tmp_path):
    project, sid = _project(tmp_path)
    for epochs, score in ((4, 0.50), (8, 0.61), (12, 0.70)):
        _scored(project, sid, score, settings={"epochs": epochs})
    assert costs.edge_note(project, sid) == "best is at the edge (epochs 12 tried; higher untested)"
    _scored(project, sid, 0.65, settings={"epochs": 16})
    assert costs.edge_note(project, sid) == ""  # the best is inside the range now


def test_a_lower_is_better_metric_takes_its_best_from_the_low_scores(tmp_path):
    project, sid = _project(tmp_path)
    for lr, err in ((1, 0.30), (2, 0.20), (3, 0.10)):
        _job(project, sid, "eval", 0.1, 2, dataset="d", split="dev", settings={"lr": lr},
             result={"mean_score": err, "metric": "wer", "lower_is_better": True})
    assert costs.edge_note(project, sid) == "best is at the edge (lr 3 tried; higher untested)"
    for lr, err in ((1, 0.10), (2, 0.20), (3, 0.30)):
        _job(project, sid, "eval", 0.1, 2, dataset="e", split="dev", settings={"lr": lr},
             result={"mean_score": err, "metric": "wer", "lower_is_better": True})
    assert costs.edge_note(project, sid) == "best is at the edge (lr 1 tried; lower untested)"


def test_titles_are_never_read_as_settings_and_unknown_direction_says_nothing(tmp_path):
    project, sid = _project(tmp_path)
    for i, score in enumerate((0.5, 0.6, 0.7), 1):
        _scored(project, sid, score, title=f"Qwen3-4B rank 16 run {i}")  # "run 3" is not a setting
    assert costs.edge_note(project, sid) == ""
    p2, s2 = _project(tmp_path / "p2")
    for lr, score in ((1, 0.5), (2, 0.6), (3, 0.7)):
        _job(p2, s2, "eval", 0.1, 2, dataset="d", split="dev", settings={"lr": lr},
             result={"mean_score": score, "metric": "ms"})  # no field says which way is better
    assert costs.edge_note(p2, s2) == ""


def test_a_sweep_over_two_settings_says_nothing(tmp_path):
    project, sid = _project(tmp_path)
    for i, (lr, rank) in enumerate(((1, 8), (2, 16), (3, 32))):
        _scored(project, sid, 0.5 + i / 10, settings={"lr": lr, "rank": rank})
    assert costs.edge_note(project, sid) == ""


def test_the_first_batch_extrapolates_to_the_recipes_full_size(tmp_path):
    project, sid = _project(tmp_path)
    project.store.update("session", sid, {"metadata": {"recipe_design": {"recipe": {"datasets": [
        {"name": "gen", "size": 50_000, "use": "train"}]}}}})
    j = _job(project, sid, "label", 0.20, 3, result={"rows_added": 4400, "into": "gen"})
    line = costs.batch_line(project, j)
    assert line == "Measured rate: 4.4k rows: 3 min, $0.20 → the planned 50k ≈ 34 min, $2.27."
    later = _job(project, sid, "label", 0.20, 3, result={"rows_added": 4400, "into": "gen"})
    assert costs.batch_line(project, later) == ""  # only the first batch


def test_with_no_stated_size_the_batch_gives_its_rate(tmp_path):
    project, sid = _project(tmp_path)
    j = _job(project, sid, "label", 0.10, 2, title="label d with m", result={"labelled": 500})
    assert costs.batch_line(project, j) == "Measured rate: 500 rows: 2 min, $0.10."


def test_a_size_written_as_text_is_not_parsed(tmp_path):
    project, sid = _project(tmp_path)
    project.store.update("session", sid, {"metadata": {"recipe_design": {"recipe": {"datasets": [
        {"name": "gen", "size": "5-10k rows", "use": "train"}]}}}})
    j = _job(project, sid, "label", 0.20, 3, result={"rows_added": 4400, "into": "gen"})
    assert costs.batch_line(project, j) == "Measured rate: 4.4k rows: 3 min, $0.20."  # not "the planned 5"


def test_a_job_result_gets_the_line_once_however_much_is_spent(tmp_path):
    project, sid = _project(tmp_path)
    j = _run(project, sid, 0.45, 22)
    assert any(costs.MARK in x for x in costs.job_lines(project, j))
    assert not any(costs.MARK in x for x in costs.job_lines(project, j, queued=["...\n" + costs.buys_line(project, sid)]))
    set_limit(project.state, "run1", 1.0)
    Ledger(project.state).charge(0.6, "most of it", run_id="run1")
    assert any(costs.MARK in x for x in costs.job_lines(project, j))  # past half the limit it matters most
    cmd = _job(project, sid, "import", 0.0, 1)
    assert costs.job_lines(project, cmd) == []  # not a scored or training job


def test_a_finished_jobs_news_carries_the_measured_line(tmp_path):
    from opentrain.kernel.jobs import Jobs

    project, sid = _project(tmp_path)
    told: list[str] = []
    project.services["runner"] = SimpleNamespace(prompt=lambda s, text, **k: told.append(text))
    jobs = Jobs(project)
    try:
        j = _run(project, sid, 0.45, 22)
        jobs._notify(j["id"], None)
        assert f"Measured: a training run (sft) of {M4} on L40S ≈ $0.45, 22 min" in told[0]
    finally:
        jobs.close()


def test_research_price_is_read_only_and_needs_no_recipe(tmp_path):
    from opentrain.kernel.tools.research import research_price

    project, sid = _project(tmp_path)
    _run(project, sid, 0.45, 22)
    ctx = SimpleNamespace(project=project, session_id=sid, agent=SimpleNamespace(name="lead"))
    small = research_price(ctx, base_model="Qwen/Qwen3-4B", rows=1000, tokens_per_row=1000, epochs=2)
    big = research_price(ctx, base_model="Qwen/Qwen3-4B", rows=50_000, tokens_per_row=1000, epochs=2,
                         generate_rows=1000, teacher="fake/x", max_tokens=2048)
    assert small["train"]["options"] and big["train"]["scaled_from_rows"] == 20_000
    a, b = small["train"]["options"][0], next(o for o in big["train"]["options"] if o["gpu"] == small["train"]["options"][0]["gpu"])
    assert b["usd"] > a["usd"] and b["minutes"] > a["minutes"]
    assert big["generate"]["usd"] == 0.0 and big["gpu_usd_per_hour"]["H100"] > 0
    assert big["measured_here"][costs.name(costs.run_unit(M4, "L40S"))]["usd"] == 0.45
    assert project.store.find("job", session_id=sid) and len(project.store.find("job")) == 1  # nothing started
