"""The graphs of a job are the agent's: it designs them at launch, sees them, and redraws them from every row the job
printed. OpenTrain keeps the rows, never joins what does not follow, and says what the numbers show as facts."""

import json
import struct
import time
from pathlib import Path
from types import SimpleNamespace

import pytest
from harness import told

from opentrain.kernel import rows, views
from opentrain.kernel.jobs import JobContext, Jobs
from opentrain.kernel.project import Project
from opentrain.kernel.tool import ToolError
from opentrain.kernel.tools.command import _Progress, _tail_file, job_command, read_new
from opentrain.kernel.tools.train import job_charts, job_status

BAKE = [f"OPENTRAIN_METRIC phase=generate step={i} total=120 secs={i % 7 + 1} audio_s={(i % 5 + 1) * k} model={m} "
        f"file={m}/new_{i:02d}.flac" for m, k in (("voxcpm2", 2), ("moss_va", 9)) for i in range(1, 121)]
"""Two models in one job, each counting 1 to 120: the voice bake-off whose graph was wrong."""


@pytest.fixture
def env(tmp_path):
    p = Project(tmp_path, state=tmp_path / "state")
    sid = p.create_session()["id"]
    told_: list[str] = []
    p.services["runner"] = SimpleNamespace(prompt=lambda s, text, **k: told_.append(text))
    p.services["jobs"] = jobs = Jobs(p)
    ctx = SimpleNamespace(project=p, session_id=sid, agent=SimpleNamespace(name="train"))
    yield SimpleNamespace(project=p, jobs=jobs, ctx=ctx, told=told_, sid=sid)
    jobs.close()


def _printed(env, lines, title="job", **rec):
    now = time.time()
    job = env.project.store.create("job", {"session_id": env.sid, "kind": "command", "title": title,
                                           "state": "running", "time": {"created": now, "started": now}, **rec})
    prog = _Progress(JobContext(env.jobs, job["id"]), Path(env.project.directory), None, None, None).follow()
    for line in lines:
        prog.line(line)
    prog.tick()
    return job["id"], prog


def _drawn(env, jid, *view):
    return views.resolve(env.project, env.jobs.get(jid), views.check(list(view)))["graphs"]


def test_every_field_of_every_line_is_kept_text_and_paths_too(env):
    jid, _ = _printed(env, [*BAKE, 'OPENTRAIN_METRIC note="two words" loss=nan big=1e3', 'OPENTRAIN_METRIC {"a": "b c", "n": 2}'])
    got = rows.read(env.jobs.dir, jid)
    assert len(got) == 242
    assert got[0]["f"] == {"phase": "generate", "step": 1, "secs": 2, "audio_s": 4, "model": "voxcpm2",
                           "file": "voxcpm2/new_01.flac"}
    assert got[240]["f"] == {"note": "two words", "loss": "nan", "big": 1000.0} and got[241]["f"] == {"a": "b c", "n": 2}
    assert job_status(env.ctx, jid)["fields"]["model"] == "240 rows: voxcpm2, moss_va"


def test_a_line_never_joins_two_models_or_runs_back(env):
    jid, _ = _printed(env, BAKE)
    one, two = _drawn(env, jid, {"kind": "line", "x": "step", "y": "audio_s"},
                      {"kind": "line", "x": "step", "y": "audio_s", "color_by": "model"})
    segs = one["panels"][0]["series"][0]["segs"]
    assert [len(s) for s in segs] == [120, 120]
    assert all(a[0] <= b[0] for s in segs for a, b in zip(s, s[1:]))
    assert any("went back 1 time" in f for f in one["facts"])
    assert [s["name"] for s in two["panels"][0]["series"]] == ["voxcpm2", "moss_va"] and two["facts"] == []


def test_the_second_loop_is_not_shown_as_a_job_at_100_percent(env):
    """The bar stood at 100%, "120/120", from the first model's end until the last model's."""
    jid, prog = _printed(env, BAKE[:120])
    assert env.jobs.get(jid)["progress"] == 1.0
    for line in BAKE[120:123]:
        prog.line(line)
    prog.run.flush()
    j = env.jobs.get(jid)
    assert j.get("progress") is None and j["detail"] == "generate step 3/120, count 2"
    assert "seconds_left" not in (j.get("observed") or {}) and not j["runtime"]["clock"]["total"]


def test_steps_that_arrive_out_of_order_are_one_count(env):
    _, prog = _printed(env, [f"OPENTRAIN_METRIC step={i} total=20 a=1" for i in (1, 2, 5, 4, 3, 7, 6)])
    assert prog.run.counts == 1 and prog.run.step == 7


def test_layers_panels_a_second_scale_and_another_jobs_rows(env):
    old, _ = _printed(env, [f"OPENTRAIN_METRIC step={i} loss={5 - i / 100}" for i in range(1, 101)], "sft")
    new, _ = _printed(env, [f"OPENTRAIN_METRIC step={i} loss={5 - i / 100} lr={1 / i} val={4 if i % 50 else 3.9}"
                            for i in range(90, 201)], "sft")
    g, split = _drawn(env, new, {
        "kind": "line", "x": "step", "jobs": [old], "marks": [{"x": 100, "label": "crashed"}],
        "layers": [{"y": "loss", "color_by": "job"}, {"kind": "points", "y": "val", "label": "validation", "jobs": []},
                   {"y": "lr", "axis": "right", "jobs": []}]},
        {"kind": "histogram", "y": "loss", "jobs": [old], "split_by": "job"})
    s = g["panels"][0]["series"]
    assert [(x["name"], x["kind"], x["axis"]) for x in s] == [
        ("sft", "line", "left"), ("sft (2)", "line", "left"), ("validation", "points", "left"), ("lr", "line", "right")]
    assert s[0]["segs"][0][0][0] == 1 and s[1]["segs"][0][0][0] == 90 and g["y2"]["range"][1] < 1
    assert [p["title"] for p in split["panels"]] == ["sft", "sft (2)"]
    assert sum(b[2] for p in split["panels"] for x in p["series"] for b in x["bins"]) == 211


def test_a_container_run_again_starts_a_new_line_and_shows_the_agent_its_graph_again(env, monkeypatch):
    monkeypatch.setattr(views, "FIRST_S", 0.0)
    view = [{"kind": "line", "x": "step", "y": "loss", "color_by": "start", "title": "Is it learning?"}]
    jid, prog = _printed(env, [f"OPENTRAIN_METRIC step={i} loss=1.{i}" for i in range(1, 9)], views=view)
    assert len([t for t in env.told if "First rows of this running job" in t]) == 1
    prog.tick()
    for line in ("Worker disappeared, in-progress inputs will be re-scheduled",
                 "OpenTrain: container start 2 for this job", *[f"OPENTRAIN_METRIC step={i} loss=2.{i}" for i in range(4, 12)]):
        prog.line(line)
    prog.tick()
    prog.tick()
    assert {r["start"] for r in rows.read(env.jobs.dir, jid)} == {1, 2}  # two provider lines, one new start
    again = [t for t in env.told if "ran this job again (start 2)" in t]
    assert len(again) == 1 and "Is it learning?" in again[0] and ".view.png" in again[0]
    s = _drawn(env, jid, view[0])[0]["panels"][0]["series"]
    assert [(x["name"], x["n"]) for x in s] == [("1", 8), ("2", 8)]


def test_what_the_numbers_show_is_said_as_facts(env):
    jid, _ = _printed(env, [f"OPENTRAIN_METRIC take={i} voice_s=0 secs={i}s" for i in range(16)])
    zeros, unit, missing, none = _drawn(
        env, jid, {"kind": "points", "x": "take", "y": "voice_s"}, {"kind": "bars", "x": "take", "y": "secs"},
        {"kind": "line", "x": "words", "y": "voice_s"}, {"kind": "bars", "x": "take", "where": {"take": 99}})
    assert zeros["facts"] == ["all 16 values of `voice_s` are 0"]
    assert unit["facts"] == [] and unit["panels"][0]["series"][0]["bars"][3][1] == 3.0  # 3s is 3
    assert missing["facts"][0] == "`words` was never printed (printed: take, voice_s, secs)"
    assert none["facts"] == ["no row matches where take=99"]


def test_a_spike_is_never_thinned_away_and_the_rows_stay_whole(env):
    jid, _ = _printed(env, [])
    for i in range(20_000):
        rows.append(env.jobs.dir, jid, {"step": i, "loss": 99.0 if i == 7777 else 1.0})
    g = _drawn(env, jid, {"kind": "line", "x": "step", "y": "loss"})[0]
    pts = g["panels"][0]["series"][0]["segs"][0]
    assert len(pts) <= views.POINTS_MAX and max(p[1] for p in pts) == 99.0 and (pts[0][0], pts[-1][0]) == (0, 19_999)
    assert g["n"] == 20_000


@pytest.mark.parametrize("bad, said", [
    ([], "at least one graph"), ([{"kind": "none"}], "needs `note`"), ([{"kind": "line", "x": "step"}], "needs x and y"),
    ([{"kind": "line", "x": "a", "y": "b", "jobs": ["job_gone"]}], "no job job_gone"),
    ([{"kind": "line", "x": "a", "y": "b", "layers": [{}, {"kind": "table"}]}], "graph of its own"),
    ([{"kind": "points", "x": "a", "y": "b", "colors": {"m": "red"}}], "#rrggbb"),
    ([{"kind": "points", "x": "a", "y": "b", "y_range": [5, 1]}], "[low, high]")])
def test_only_a_graph_that_cannot_be_drawn_is_refused(bad, said):
    with pytest.raises(ToolError) as e:
        views.check(bad, lambda j: False)
    assert said in str(e.value)


def test_the_agent_redraws_a_running_job_and_gets_the_picture(env):
    jid, _ = _printed(env, BAKE, views=[{"kind": "line", "x": "step", "y": "secs"}])
    r = job_charts(env.ctx, jid)
    assert "Shown now, from 240 rows" in r.output and "went back" in r.output
    r = job_charts(env.ctx, jid, view=[
        {"kind": "points", "title": "Length against time", "x": "audio_s", "y": "secs", "color_by": "model"},
        {"kind": "spread", "x": "model", "y": "audio_s"}, {"kind": "bars", "x": "model", "agg": "count"},
        {"kind": "area", "x": "step", "y": "secs", "split_by": "model", "smooth": True, "y_log": True},
        {"kind": "table", "columns": ["model", "file"]}])
    assert "Redrawn, from 240 rows" in r.output and len(env.jobs.get(jid)["views"]) == 5
    png = Path(r.metadata["image"]["path"]).read_bytes()
    w, h = struct.unpack(">II", png[16:24])
    assert png.startswith(b"\x89PNG") and w == 1100 and h > 1500


def test_a_job_from_before_rows_were_kept_can_still_be_redrawn(env):
    jid = env.project.store.create("job", {
        "session_id": env.sid, "kind": "train", "title": "sft", "state": "succeeded",
        "curve": [[i / 9, 2 - i / 9, {"step": i, "t": i}] for i in range(10)],
        "series": {"val_loss": [[5 / 9, 1.9, {"step": 5, "t": 5}]]}})["id"]
    g = _drawn(env, jid, {"kind": "line", "x": "step", "y": ["loss", "val_loss"]})[0]
    assert [(s["name"], s["n"]) for s in g["panels"][0]["series"]] == [("loss", 10), ("val_loss", 1)]


def test_a_trainers_own_log_lines_are_rows_once(env):
    jid, _ = _printed(env, ["step 1/10 loss: 0.9", "{'loss': 0.8, 'step': 2}", "OPENTRAIN_METRIC step=3 loss=0.7",
                            json.dumps({"metric": "dev_acc", "value": 0.7})])
    assert [r["f"] for r in rows.read(env.jobs.dir, jid)] == [
        {"step": 1, "loss": 0.9}, {"step": 2, "loss": 0.8}, {"step": 3, "loss": 0.7}, {"metric": "dev_acc", "value": 0.7}]


def _metric(*rows_):
    return ["OPENTRAIN_METRIC " + " ".join(f"{k}={v}" for k, v in r.items()) for r in rows_]


def test_an_odd_value_costs_its_row_at_most_and_a_key_is_never_kept(env):
    key = "hf_" + "a1B2" * 9
    jid, _ = _printed(env, ['OPENTRAIN_METRIC {"step": 1, "out": "\\ud83d"}', 'OPENTRAIN_METRIC {"a": ' + "9" * 400 + "}",
                            f"OPENTRAIN_METRIC step=2 said={key} v=2", "OPENTRAIN_METRIC loss=0.4,step=3,lr=1e-4"])
    got = [r["f"] for r in rows.read(env.jobs.dir, jid)]
    assert got[0] == {"step": 1, "out": "?"} and len(got) == 4
    assert got[3] == {"loss": 0.4, "step": 3, "lr": 1e-4}
    assert key not in json.dumps(env.jobs.get(jid)) and key not in json.dumps(got)


def test_a_graph_that_cannot_be_worked_out_says_so_and_leaves_the_others(env, monkeypatch):
    jid, _ = _printed(env, _metric({"a": 1, "b": 2}))
    draw = views.draw
    monkeypatch.setattr(views, "draw", lambda p, j, v, f: 1 / 0 if v.get("title") == "bad" else draw(p, j, v, f))
    bad, good = _drawn(env, jid, {"kind": "points", "x": "a", "y": "b", "title": "bad"}, {"kind": "points", "x": "a", "y": "b"})
    assert "could not be worked out" in bad["note"] and good["panels"][0]["series"]
    assert views.picture(env.project, env.jobs.get(jid), {"graphs": [bad, good]})


def test_a_number_the_script_did_not_have_leaves_the_scale_a_scale(env):
    jid, _ = _printed(env, _metric(*({"step": i or "nan", "y": i} for i in range(200))))
    g = _drawn(env, jid, {"kind": "line", "x": "step", "y": "y"})[0]
    assert g["x"]["cats"] is None and g["panels"][0]["series"][0]["n"] == 199


def test_a_histogram_counts_a_value_on_an_edge_in_the_bin_that_starts_there(env):
    jid, _ = _printed(env, _metric(*({"v": i / 10} for i in range(11) for _ in range(10)), {"v": 2}))
    bins = _drawn(env, jid, {"kind": "histogram", "y": "v"})[0]["panels"][0]["series"][0]["bins"]
    assert [n for a, _, n in bins if a <= 1] == [10] * 11
    tiny, _ = _printed(env, _metric(*({"v": i * 1e-14} for i in range(1, 9))))
    assert sum(b[2] for b in _drawn(env, tiny, {"kind": "histogram", "y": "v"})[0]["panels"][0]["series"][0]["bins"]) == 8


def test_a_log_scale_says_what_it_leaves_out_and_shows_the_rest(env):
    jid, _ = _printed(env, _metric(*({"m": "a", "step": i, "y": v} for i, v in enumerate((0, 1, 5, 9)))))
    line = _drawn(env, jid, {"kind": "line", "x": "step", "y": "y", "x_log": True})[0]
    assert line["x"]["range"] == [1, 3] and any("1 points are left out" in f for f in line["facts"])
    box, bars = _drawn(env, jid, {"kind": "spread", "x": "m", "y": "y", "y_log": True},
                       {"kind": "bars", "x": "step", "y": "y", "y_log": True})
    assert box["y"]["range"][0] <= 1 and bars["y"]["range"][0] < 1
    assert all(any("left out" in f for f in g["facts"]) for g in (box, bars))


def test_bars_sort_by_what_they_show_and_the_newest_steps_stay(env):
    jid, _ = _printed(env, _metric(*({"m": "a", "v": 0.1} for _ in range(10)), {"m": "b", "v": 0.9}))
    assert _drawn(env, jid, {"kind": "bars", "x": "m", "y": "v", "agg": "mean", "sort": "value"})[0]["x"]["cats"] == ["b", "a"]
    jid, _ = _printed(env, _metric(*({"step": i, "v": i} for i in range(100))))
    assert _drawn(env, jid, {"kind": "bars", "x": "step", "y": "v"})[0]["x"]["cats"][-1] == "99"


def test_two_layers_of_one_number_on_other_rows_are_two_series_and_colours_go_by_value(env):
    jid, _ = _printed(env, _metric(*({"step": i, "wer": i, "cer": 1, "model": m} for m in "xy" for i in range(3))))
    a, b = _drawn(env, jid, {"kind": "line", "x": "step", "y": "wer",
                             "layers": [{"where": {"model": "x"}}, {"where": {"model": "y"}}]},
                  {"kind": "line", "x": "step", "y": ["wer", "cer"], "color_by": "model", "colors": {"x": "#112233", "z": "#112233"}})
    assert {(s["name"], s["color"]) for s in a["panels"][0]["series"]} == {("model x", 0), ("model y", 1)}
    assert sum(s.get("hue") == "#112233" for s in b["panels"][0]["series"]) == 2 and any("called z" in f for f in b["facts"])


def test_different_units_are_said(env):
    jid, _ = _printed(env, _metric({"i": 1, "s": "900ms"}, {"i": 2, "s": "1.2s"}))
    assert any("different units (ms, s)" in f for f in _drawn(env, jid, {"kind": "points", "x": "i", "y": "s"})[0]["facts"])


def test_what_goes_to_the_browser_stays_small(env):
    jid, _ = _printed(env, [])
    for i in range(12000):
        rows.append(env.jobs.dir, jid, {"x": (i * 7919) % 12000, "y": i, "b": i % 60, "m": i % 24, "t": "z" * 300})
    line, spread, points = _drawn(env, jid, {"kind": "line", "x": "x", "y": "y"},
                                  {"kind": "spread", "x": "b", "y": "y", "color_by": "m"}, {"kind": "points", "x": "x", "y": "y"})
    assert all(len(json.dumps(g)) < 2_500_000 for g in (line, spread, points))
    assert any("pieces" in f for f in line["facts"]) and any("of 12000 points" in f for f in points["facts"])


def test_a_line_read_twice_is_one_row(env):
    """`| tee` with that file as log_path, and a server that reads again a little of what the last one had read."""
    lines = _metric(*({"step": i} for i in range(6)))
    jid, prog = _printed(env, lines[:2])
    env.jobs.store.update("job", jid, prog.reached(10))
    for text in lines[2:4]:
        prog.line(text)
    again = _Progress(JobContext(env.jobs, jid), Path(env.project.directory), None, None, None).follow()
    again.rows.reread()
    for text in lines[2:]:
        again.line(text)
    assert [r["f"]["step"] for r in rows.read(env.jobs.dir, jid)] == [0, 1, 2, 3, 4, 5]


def test_a_trainer_line_read_again_after_a_restart_takes_no_other_row_with_it(env):
    said = [f"{{'loss': {i / 2}, 'step': {i}}}" for i in range(1, 6)]
    jid, prog = _printed(env, said[:2])
    env.jobs.store.update("job", jid, prog.reached(10))
    prog.line(said[2])
    prog.tick()
    prog.run.flush()
    again = _Progress(JobContext(env.jobs, jid), Path(env.project.directory), None, None, None).follow()
    again.rows.reread()
    for text in said[2:]:
        again.line(text)
    assert [r["f"]["step"] for r in rows.read(env.jobs.dir, jid)] == [1, 2, 3, 4, 5]


@pytest.mark.parametrize("lines", [_metric(*({"step": i, "loss": 1 / i} for i in range(1, 7))),
                                   [f"{{'loss': {i / 2}, 'step': {i}}}" for i in range(1, 7)],
                                   [f" {i}%|##| {i}/6\rOPENTRAIN_METRIC step={i} loss={i}" for i in range(1, 7)]])
def test_a_line_teed_to_the_log_file_is_one_row(env, tmp_path, lines):
    jid, prog = _printed(env, [])
    prog.has_log = True
    log, out = tmp_path / "log.txt", tmp_path / "out.txt"
    text, at, seen = ("\n".join(lines) + "\n").encode(), 0, 0
    for i in range(0, len(text), 17):  # both grow in pieces that end in the middle of a line
        for p in (log, out):
            with open(p, "ab") as f:
                f.write(text[i:i + 17])
        at = _tail_file(log, at, prog.job, prog)
        seen = read_new(out, seen, prog.line)
    assert [r["f"]["step"] for r in rows.read(env.jobs.dir, jid)] == [1, 2, 3, 4, 5, 6]
    prog.line("OPENTRAIN_METRIC passed=1")  # another number, from the output alone
    assert rows.read(env.jobs.dir, jid)[-1]["f"] == {"passed": 1}


def test_numbers_no_scale_can_hold_never_break_the_page_or_the_picture(env):
    jid, _ = _printed(env, _metric(*({"x": i, "y": v} for i, v in enumerate(("1e400", "1.7e308", "-1.7e308", 3, 1e-320, 1e20)))))
    seen = {"graphs": _drawn(env, jid, {"kind": "line", "x": "x", "y": "y"}, {"kind": "histogram", "y": "y", "y_log": True},
                             {"kind": "bars", "x": "x", "y": "y", "agg": "sum"}, {"kind": "points", "x": "x", "y": "y", "y_log": True})}
    json.dumps(seen, allow_nan=False)
    assert views.picture(env.project, env.jobs.get(jid), seen)


def test_a_phase_that_comes_back_goes_on_or_starts_a_new_count(env):
    def run(phase, steps, total):
        return [f"OPENTRAIN_METRIC phase={phase} step={i} total={total}" for i in steps]

    jid, _ = _printed(env, [*run("train", range(1, 4), 5), *run("eval", (1, 2), 2), *run("train", (4,), 5)])
    assert env.jobs.get(jid)["progress"] == 0.8
    jid, _ = _printed(env, [*run("train", range(1, 6), 5), *run("eval", (1, 2), 2), *run("train", range(1, 6), 5)])
    assert env.jobs.get(jid).get("progress") is None and "count 2" in env.jobs.get(jid)["detail"]
    jid, prog = _printed(env, [*run("train", range(1, 51), 100), *run("eval", range(1, 10), 9)])
    prog.line(run("train", (50,), 100)[0])  # read again after a server restart: the same step, the same count
    prog.tick()
    assert env.jobs.get(jid)["progress"] == 0.5
    prog.run.restarted()
    prog.line(run("train", (1,), 100)[0])
    prog.tick()
    assert env.jobs.get(jid)["progress"] == 0.01


def test_a_launch_says_what_the_person_sees_and_its_end_shows_it(env):
    view = [{"kind": "bars", "title": "Which model is faster?", "x": "model", "y": "secs"}]
    jid = job_command(env.ctx, title="bench", view=view,
                      command="echo 'OPENTRAIN_METRIC model=a secs=2'; echo 'OPENTRAIN_METRIC model=b secs=3'; exit 1"
                      ).metadata["job_id"]
    said = told(env, "Its graphs at the end", timeout=30)
    assert '"Which model is faster?": 2 values' in said and f'jobs: ["{jid}"]' in said
    assert env.jobs.get(jid)["views"] == view


def test_the_tool_requires_a_graph_and_live_gets_what_it_draws(live):
    c = live.client(live.proj)
    r = c.post("/api/outside/call", {"name": "job_command", "input": {"title": "x", "command": "true"}})
    assert r["is_error"] and "view" in r["output"]
    r = c.post("/api/outside/call", {"name": "job_command", "input": {
        "title": "x", "command": "echo OPENTRAIN_METRIC a=1 b=2", "view": [{"kind": "points", "x": "a", "y": "b"}]}})
    jid = r["output"].split("job ")[1].split(" ")[0]
    c.post("/api/outside/call", {"name": "job_wait", "input": {"job_id": jid, "timeout": 30}})
    got = c.get(f"/api/job/{jid}/graphs")
    assert got["rows"] == 1 and got["graphs"][0]["panels"][0]["series"][0]["segs"] == [[[1.0, 2.0, 0]]]
