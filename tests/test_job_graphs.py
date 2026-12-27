"""The graphs of a job are the agent's: it designs them at launch, sees them, and redraws them from every row the job
printed. OpenTrain keeps the rows, never joins what does not follow, and says what the numbers show as facts."""

import gc
import json
import struct
import time
import tracemalloc
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import pytest
from harness import told

from opentrain.kernel import rows, views
from opentrain.kernel.jobs import JobContext, Jobs
from opentrain.kernel.project import Project
from opentrain.kernel.tool import ToolError
from opentrain.kernel.tools import command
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
    assert [(x["name"], x["n"]) for x in s] == [("start 1", 8), ("start 2", 8)]


def test_what_the_numbers_show_is_said_as_facts(env):
    jid, _ = _printed(env, [f"OPENTRAIN_METRIC take={i} voice_s=0 secs={i}s" for i in range(16)])
    zeros, unit, missing, none = _drawn(
        env, jid, {"kind": "points", "x": "take", "y": "voice_s"}, {"kind": "bars", "x": "take", "y": "secs"},
        {"kind": "line", "x": "words", "y": "voice_s"}, {"kind": "bars", "x": "take", "where": {"take": 99}})
    assert zeros["facts"] == ["all 16 values of `voice_s` are 0"]
    assert unit["facts"] == [] and unit["panels"][0]["series"][0]["bars"][3][1] == 3.0  # 3s is 3
    assert missing["facts"][0] == "`words` was never printed (printed: take, voice_s, secs)"
    assert none["facts"] == ["no row matches where take=99"]


def test_a_total_beside_a_step_is_not_said_to_be_never_printed(env):
    jid, _ = _printed(env, [f"OPENTRAIN_METRIC step={i} tax=1 total=10.5" for i in range(1, 4)])
    kept_out, = _drawn(env, jid, {"kind": "line", "x": "step", "y": "total"})
    assert "never printed" not in " ".join(kept_out["facts"]) and "another name" in kept_out["facts"][0]
    jid, _ = _printed(env, ["OPENTRAIN_METRIC step=1 tax=1"])
    never, = _drawn(env, jid, {"kind": "line", "x": "step", "y": "words"})
    assert never["facts"][0].startswith("`words` was never printed")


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


def test_bars_in_panels_sort_by_the_heights_drawn(env):
    def tops(g):
        got = {c: 0.0 for c in g["x"]["cats"]}
        for x, v, *_ in (b for p in g["panels"] for s in p["series"] for b in s["bars"]):
            got[g["x"]["cats"][int(x)]] += v
        return got

    view = {"kind": "bars", "x": "m", "y": "v", "agg": "mean", "color_by": "c", "split_by": "k", "stack": True, "sort": "value"}
    said = [{"m": "b", "v": 6, "k": "p", "c": "x"}, {"m": "a", "v": 1, "k": "p", "c": "x"}, {"m": "a", "v": 9, "k": "q", "c": "x"},
            {"m": "b", "v": 90, "c": "x"}]  # the last is on no panel
    assert list(tops(_drawn(env, _printed(env, _metric(*said))[0], view)[0]).items()) == [("a", 10), ("b", 6)]
    jid = _starts(env, [{"m": "a", "v": 100, "k": "p", "c": "x"}, {"m": "b", "v": 50, "k": "p", "c": "x"}],
                  [{"m": "a", "v": 1, "k": "q", "c": "x"}])
    assert list(tops(_drawn(env, jid, view)[0]).items()) == [("b", 50), ("a", 1)]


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


class _Files:
    """A job whose output and log file are read by one server, then by the next."""

    def __init__(self, env, tmp_path, log=False):
        self.env, self.out, self.log = env, tmp_path / "out.txt", tmp_path / "log.txt" if log else None
        self.out.write_text("")
        self.jid, self.prog = _printed(env, [])
        self.prog.has_log, self.at = log, (0, 0)
        if log:
            self.log.write_text("")

    def write(self, *lines, to="out"):
        with open(getattr(self, to), "a") as f:
            f.writelines(x + "\n" for x in lines)

    def read(self, save=False):
        if self.log:
            self.at = self.at[0], _tail_file(self.log, self.at[1], self.prog.job, self.prog)
        self.at = read_new(self.out, self.at[0], self.prog.line, prog=self.prog), self.at[1]
        if save:
            self.prog.job.note(out_pos=self.at[0], log_pos=self.at[1])
        self.prog.tick()

    def next_server(self):
        self.prog.run.flush()
        self.prog = _Progress(JobContext(self.env.jobs, self.jid), Path(self.env.project.directory), None, None, None).follow()
        self.at = self.prog.take_over(self.env.jobs.get(self.jid), self.out, self.log)

    def rows(self):
        return [r["f"] for r in rows.read(self.env.jobs.dir, self.jid)]


@pytest.mark.parametrize("said", [_metric(*({"step": i} for i in range(1, 7))),
                                  [f"{{'loss': {i / 2}, 'step': {i}}}" for i in range(1, 7)],
                                  [f"OPENTRAIN_METRIC step={i} loss=nan" for i in range(1, 7)]])
@pytest.mark.parametrize("log", [False, True])
def test_the_next_server_reads_on_from_the_last_row(env, tmp_path, said, log):
    """The position is saved every few seconds: rows kept after it are not read again, and none is lost."""
    f = _Files(env, tmp_path, log)
    to = ("out", "log") if log else ("out",)
    for lines, save in ((said[:2], True), (said[2:5], False)):
        for t in to:
            f.write(*lines, to=t)
        f.read(save)
    for t in to:  # while no server runs
        f.write(said[5], to=t)
    f.next_server()
    f.read()
    assert [r["step"] for r in f.rows()] == [1, 2, 3, 4, 5, 6]


def test_the_next_server_knows_which_lines_the_log_file_gave_first(env, tmp_path):
    """The output of `| tee` can come late, in blocks: what the log gave is not read again from it, the rest is."""
    f, said = _Files(env, tmp_path, log=True), _metric(*({"step": i} for i in range(1, 7)))
    f.write(*said[:3], to="log")
    f.read(save=True)
    f.write(*said[3:], to="log")
    f.next_server()
    f.write(*said)
    f.read()
    assert [r["step"] for r in f.rows()] == [1, 2, 3, 4, 5, 6]


def test_lines_only_one_file_has_given_yet_never_push_out_their_copies(env, tmp_path, monkeypatch):
    monkeypatch.setattr(command, "AHEAD_MAX", 10)
    f, said = _Files(env, tmp_path, log=True), _metric(*({"step": i} for i in range(1, 101)))
    f.write(*said[:95])
    f.write(*said[:95], to="log")
    f.at = f.prog.take_over({"out_pos": f.out.stat().st_size, "log_pos": f.log.stat().st_size}, f.out, f.log)
    assert not f.prog.ahead


def test_a_job_from_before_the_log_position_was_kept_reads_on_from_its_output(env, tmp_path):
    f, said = _Files(env, tmp_path, log=True), _metric(*({"step": i} for i in range(1, 7)))
    f.write(*said[:3])
    f.read()
    f.prog.job.note(out_pos=f.at[0])
    for to in ("out", "log"):
        f.write(*said[3:], to=to)
    f.next_server()
    f.read()
    assert [r["step"] for r in f.rows()] == [1, 2, 3, 4, 5, 6]


def test_a_log_file_its_writer_begins_again_is_read_again(env, tmp_path):
    f = _Files(env, tmp_path, log=True)
    f.write(*_metric(*({"step": i, "loss": i} for i in range(1, 9))), to="log")
    f.read(save=True)
    f.log.write_text("OPENTRAIN_METRIC step=9\n")  # while no server runs
    f.next_server()
    f.read()
    f.log.write_text("OPENTRAIN_METRIC a=1\n")  # while one does
    f.read()
    assert f.rows()[-2:] == [{"step": 9}, {"a": 1}] and len(f.rows()) == 10


def test_a_trainers_line_with_the_time_before_it_in_the_log_file_is_one_row(env, tmp_path):
    f = _Files(env, tmp_path, log=True)
    f.write(*(f"step {i}/9 loss={i / 2}" for i in range(1, 5)))
    f.write(*(f"2026-12-26 10:00:0{i} INFO step {i}/9 loss={i / 2}" for i in range(1, 5)), to="log")
    f.read()
    assert [(r["step"], r["loss"]) for r in f.rows()] == [(1, 0.5), (2, 1.0), (3, 1.5), (4, 2.0)]


def test_a_restart_across_two_phases_counts_neither_again(env, tmp_path):
    f = _Files(env, tmp_path)
    f.write(*(f"OPENTRAIN_METRIC phase=train step={i} total=10" for i in range(1, 6)))
    f.read(save=True)
    f.write(*(f"OPENTRAIN_METRIC phase=eval step={i} total=3" for i in range(1, 4)))
    f.read()
    f.next_server()
    f.read()
    f.prog.run.flush()
    assert f.prog.run.counts == 1 and env.jobs.get(f.jid)["progress"] == 1.0 and len(f.rows()) == 8


def test_two_programs_that_print_the_same_fields_keep_all_their_rows(env, tmp_path):
    """`python a.py & python b.py > b.log`: only a line that both files hold is one line."""
    f = _Files(env, tmp_path, log=True)
    for to in ("out", "log"):
        f.write(*(f"OPENTRAIN_METRIC model={to} step={i} loss={i}" for i in range(3)), to=to)
        f.write('{"metric": "acc", "value": 0.5}', to=to)
    f.read()
    assert sorted(r["model"] for r in f.rows() if "model" in r) == ["log"] * 3 + ["out"] * 3 and len(f.rows()) == 7


def test_a_bar_redrawn_past_a_megabyte_does_not_hold_up_what_follows(env, tmp_path):
    f = _Files(env, tmp_path)
    f.write("\r".join(f" {i}/100000 [00:00]" for i in range(80_000)) + "\r", "OPENTRAIN_METRIC step=1 loss=2")
    f.read()
    assert f.rows() == [{"step": 1, "loss": 2}]


def test_commas_between_fields_separate_them():
    assert rows.fields_of("step=1,train/loss=0.3,eval/loss=0.4") == {"step": 1, "train/loss": 0.3, "eval/loss": 0.4}
    assert rows.fields_of("step=1,file=out/a.wav,loss=0.3") == {"step": 1, "file": "out/a.wav", "loss": 0.3}
    assert rows.fields_of('file="out/t=1,p=2.wav" loss=3') == {"file": "out/t=1,p=2.wav", "loss": 3}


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
    jid, _ = _printed(env, [*run("train", range(1, 4), 3), *run("eval", (1,), 1)] * 2)
    assert env.jobs.get(jid).get("progress") is None and "count 2" in env.jobs.get(jid)["detail"]
    jid, prog = _printed(env, [*run("train", range(1, 51), 100), *run("eval", range(1, 10), 9)])
    prog.line(run("train", (50,), 100)[0])  # the last step said once more: the same count
    prog.tick()
    assert env.jobs.get(jid)["progress"] == 0.5
    prog.run.restarted()
    prog.line(run("train", (1,), 100)[0])
    prog.tick()
    assert env.jobs.get(jid)["progress"] == 0.01


def test_rows_after_the_provider_ran_the_job_again_are_the_new_starts_though_the_server_restarted_first(tmp_path):
    """The provider's line is read once. The new container then loads its model for minutes: a server that restarted
    before its first row filed every row of it under the old start, and a line joined the two runs."""
    rec = {"id": "j1", "time": {"started": 1.0}}

    class Job:
        job_id = "j1"
        jobs = SimpleNamespace(dir=tmp_path, store=SimpleNamespace(get=lambda kind, jid: rec))

        def note(self, **k):
            rec.update(k)

        def __getattr__(self, name):
            return lambda *a, **k: None

    def server():
        return _Progress(Job(), tmp_path, None, None, None)

    prog = server()
    prog.line("OPENTRAIN_METRIC step=1 loss=2")
    rec.update(prog.rows.record())
    prog.line("OpenTrain: container start 2 for this job")
    prog = server()
    prog.line("OPENTRAIN_METRIC step=1 loss=3")
    rec.update(prog.rows.record())
    prog = server()  # and the start it is on is counted once
    prog.line("OPENTRAIN_METRIC step=2 loss=1")
    assert [r["start"] for r in rows.read(tmp_path, "j1")] == [1, 2, 2]


def test_a_launch_says_what_the_person_sees_and_its_end_shows_it(env):
    view = [{"kind": "bars", "title": "Which model is faster?", "x": "model", "y": "secs"}]
    jid = job_command(env.ctx, title="bench", view=view,
                      command="echo 'OPENTRAIN_METRIC model=a secs=2'; echo 'OPENTRAIN_METRIC model=b secs=3'; exit 1"
                      ).metadata["job_id"]
    said = told(env, "Its graphs at the end", timeout=30)
    assert '"Which model is faster?": 2 values' in said and f'jobs: ["{jid}"]' in said
    assert env.jobs.get(jid)["views"] == view


@pytest.mark.parametrize("given, said", [
    ({}, "no `view` was given"), ({"view": []}, "holds no graph"), ({"view": "a line"}, "`view` is a string"),
    ({"view": '[{"kind": "points", "x": "a", "y": "b"}]'}, "give a list of graphs"),
    ({"view": [{"kind": "none"}]}, "kind none has no `note`"),
    ({"view": [{"kind": "pie", "x": "a", "y": "b"}]}, "`view[0].kind` must be one of"),
    ({"view": [{"kind": "line", "x": "a"}]}, "line needs x and y")])
def test_a_job_starts_whatever_is_wrong_with_how_it_is_drawn(live, given, said):
    """`pip list` was refused for having no graph: a turn lost over how something is drawn."""
    c = live.client(live.proj)
    good = {"kind": "points", "x": "a", "y": "b"}
    if isinstance(given.get("view"), list) and given["view"]:
        given = {"view": [*given["view"], good]}  # one that cannot be drawn does not take the others along
    r = c.post("/api/outside/call", {"name": "job_command", "input": {
        "title": "x", "command": "echo OPENTRAIN_METRIC a=1 b=2", **given}})
    assert not r["is_error"] and said in r["output"] and "charts" in r["output"]
    jid = r["output"].split("job ")[1].split(" ")[0]
    assert c.post("/api/outside/call", {"name": "job_wait", "input": {"job_id": jid, "timeout": 30}})["output"].count("succeeded")
    drawn = [g for g in c.get(f"/api/job/{jid}/graphs")["graphs"] if g["kind"] != "none"]
    assert len(drawn) == ("view" in given and given["view"][-1:] == [good])
    r = c.post("/api/outside/call", {"name": "job_charts", "input": {"job_id": jid, "view": [good]}})
    assert not r["is_error"] and len(c.get(f"/api/job/{jid}/graphs")["graphs"]) == 1


def test_live_gets_what_a_launch_draws(live):
    c = live.client(live.proj)
    r = c.post("/api/outside/call", {"name": "job_command", "input": {
        "title": "x", "command": "echo OPENTRAIN_METRIC a=1 b=2", "view": [{"kind": "points", "x": "a", "y": "b"}]}})
    jid = r["output"].split("job ")[1].split(" ")[0]
    c.post("/api/outside/call", {"name": "job_wait", "input": {"job_id": jid, "timeout": 30}})
    got = c.get(f"/api/job/{jid}/graphs")
    assert got["rows"] == 1 and got["graphs"][0]["panels"][0]["series"][0]["segs"] == [[[1.0, 2.0, 0]]]


def _twice(env, title="bench", **rec):
    """A job whose provider ran it again: the second start prints the first one's rows once more."""
    said = [f"OPENTRAIN_METRIC model={m} step={i} secs={i}" for m in "ab" for i in range(1, 6)]  # 15 a model, 30 in all
    return _printed(env, [*said, "OpenTrain: container start 2 for this job", *said], title, **rec)[0]


def _panel(g):
    return g["panels"][0]["series"]


def test_a_job_the_provider_ran_again_is_not_counted_twice(env):
    jid = _twice(env)
    bars, line, spread, hist, raw = _drawn(
        env, jid, {"kind": "bars", "y": "secs", "agg": "sum"}, {"kind": "line", "x": "step", "y": "secs", "agg": "sum"},
        {"kind": "spread", "x": "model", "y": "secs"}, {"kind": "histogram", "y": "secs"},
        {"kind": "line", "x": "step", "y": "secs", "color_by": "model"})
    assert _panel(bars)[0]["bars"] == [[0.0, 30, 10]]
    assert [p[1] for p in _panel(line)[0]["segs"][0]] == [2, 4, 6, 8, 10]
    assert [b["n"] for b in _panel(spread)[0]["boxes"]] == [5, 5] and sum(b[2] for b in _panel(hist)[0]["bins"]) == 10
    for g, said in ((bars, "the latest start only: 10 rows"), (hist, "the latest start only: 10 rows"),
                    (line, "each `step` is of the latest start that printed it: 10 rows"),
                    (spread, "each `model` is of the latest start that printed it: 10 rows")):
        assert g["made_of"].startswith(said) and g["made_of"] in g["facts"]  # the person reads it under the graph
        assert '`where: {"start": [1, 2]}` counts them too' in g["made_of"]
    assert "made_of" not in raw and _panel(raw)[0]["n"] == 10  # a line of its own for each start, as before


def _starts(env, *starts, **rec):
    """A job the provider ran again after each of ``starts`` but the last: what each printed."""
    lines = [x for i, rows_ in enumerate(starts, 1)
             for x in ([f"OpenTrain: container start {i} for this job"] if i > 1 else []) + _metric(*rows_)]
    return _printed(env, lines, **rec)[0]


def test_a_start_that_went_on_keeps_what_the_one_before_it_printed(env):
    """Start 1 printed epochs 1 to 5, start 2 went on from its checkpoint with 6 and 7: only 6 and 7 were drawn."""
    jid = _starts(env, [{"epoch": e, "val": e} for e in range(1, 6)], [{"epoch": e, "val": e} for e in (6, 7)])
    bars, line, spread = _drawn(env, jid, {"kind": "bars", "x": "epoch", "y": "val"},
                                {"kind": "line", "x": "epoch", "y": "val", "agg": "mean"},
                                {"kind": "spread", "x": "epoch", "y": "val"})
    assert bars["x"]["cats"] == list("1234567") and [b[1] for b in _panel(bars)[0]["bars"]] == [1, 2, 3, 4, 5, 6, 7]
    assert [p[:2] for p in _panel(line)[0]["segs"][0]] == [[e, e] for e in range(1, 8)]
    assert [b["mid"] for b in _panel(spread)[0]["boxes"]] == [1, 2, 3, 4, 5, 6, 7]
    assert all(g["made_of"].endswith("(starts 1, 2); none is left out") for g in (bars, line, spread))


def test_a_place_two_starts_printed_is_the_later_ones_for_each_job(env):
    def epochs(k, *es, ms="ab"):
        return [{"epoch": e, "m": m, "val": k * e} for e in es for m in ms]

    first = _starts(env, epochs(100, 1, 2, 3))
    jid = _starts(env, epochs(1, 1, 2, 3), epochs(10, 3, 4, ms="a"), epochs(1000, 4, ms="a"), title="rerun")
    view = {"kind": "bars", "x": "epoch", "y": "val", "agg": "sum"}
    by_m, joined, best, every = _drawn(env, jid, {**view, "color_by": "m"}, {**view, "jobs": [first], "where": {"m": "a"}},
                                       {**view, "where": {"m": "a"}, "sort": "value"},
                                       {**view, "where": {"m": "a", "start": [1, 2, 3]}})
    assert [[b[1] for b in s["bars"]] for s in _panel(by_m)] == [[1, 2, 30, 4000], [1, 2]]
    assert "3 rows of earlier starts are not counted" in by_m["made_of"] and '{"start": [1, 2, 3]}' in by_m["made_of"]
    assert [b[1] for b in _panel(joined)[0]["bars"]] == [101, 202, 330, 4000]
    assert best["x"]["cats"] == ["4", "3", "2", "1"]
    assert [b[1] for b in _panel(every)[0]["bars"]] == [1, 2, 33, 4040]


def _scored(*outcomes):
    return [{"m": "A", "item": i, "res": r} for i, r in enumerate(outcomes)]


def test_work_done_again_counts_once_though_it_came_out_otherwise(env):
    """Five items, scored 3 P and 2 F, then run again and all P: seven outcomes were drawn for them."""
    jid = _starts(env, _scored(*"PPPFF"), _scored(*"PPPPP"))
    view = {"kind": "bars", "x": "m", "agg": "count"}
    colours, panels, failed, one = _drawn(env, jid, {**view, "color_by": "res", "stack": True}, {**view, "split_by": "res"},
                                          {**view, "where": {"res": "F"}}, {"kind": "bars", "agg": "count", "color_by": "res"})
    said = "each `m` is of the latest start that printed it: {} (`where: {{\"start\": [1, 2]}}` counts them too)"
    for g in (colours, one):
        assert [(s["name"], s["bars"][0][1]) for s in _panel(g)] == [("P", 5)]
    assert [p["title"] for p in panels["panels"]] == ["P"]
    assert colours["made_of"] == panels["made_of"] == said.format("5 rows of earlier starts are not counted")
    assert not _panel(failed) and failed["made_of"] == said.format("2 rows of earlier starts are not counted")
    assert not any("no row matches" in f for f in failed["facts"])
    odd, = _drawn(env, jid, {**view, "y": "note", "where": {"res": "F"}})  # it has no number to leave out
    assert not any("no row matches" in f for f in odd["facts"])


def test_a_graph_of_only_an_earlier_starts_rows_says_so(env):
    jid = _starts(env, _scored(*"PF"), [{"m": "B", "res": "P"}])
    g, = _drawn(env, jid, {"kind": "bars", "x": "m", "agg": "count", "where": {"res": "F"}})
    assert _panel(g)[0]["bars"][0][1] == 1
    assert g["made_of"] == "each `m` is of the latest start that printed it (starts 1, 2); none is left out"


def test_what_a_start_that_went_on_within_a_place_leaves_out_is_said_with_the_way_back(env):
    """Start 1 stopped in epoch 2 after items 1 to 3 and start 2 went on with 4 and 5, then with another model."""
    def items(e, m, *ns):
        return [{"epoch": e, "m": m, "n_ok": n} for n in ns]

    jid = _starts(env, items(1, "a", 1, 2) + items(2, "a", 1, 2, 3), items(2, "a", 4, 5) + items(1, "b", 9))
    view = {"kind": "bars", "x": "epoch", "y": "n_ok", "agg": "count", "color_by": "m"}
    g, every = _drawn(env, jid, view, {**view, "where": {"start": [1, 2]}})
    assert {s["name"]: [b[:2] for b in s["bars"]] for s in _panel(g)} == {"a": [[1, 2]], "b": [[0, 1]]}
    assert g["made_of"] == ("each `epoch` is of the latest start that printed it: 5 rows of earlier starts are not "
                            "counted (`where: {\"start\": [1, 2]}` counts them too)")
    assert {s["name"]: [b[:2] for b in s["bars"]] for s in _panel(every)} == {"a": [[0, 2], [1, 5]], "b": [[0, 1]]}


def test_only_rows_that_would_be_drawn_are_said_to_be_left_out(env):
    first = _starts(env, [{"e": 1, "v": 1}], [{"e": 1}])
    jid = _starts(env, [{"e": 1, "v": 5, "m": "a"}, {"e": 1, "m": "a"}, {"e": 1, "v": 5}], [{"e": 1, "v": 7, "m": "a"}])
    view = {"kind": "bars", "x": "e", "y": "v", "agg": "sum"}
    g, joined = _drawn(env, jid, {**view, "color_by": "m"}, {**view, "jobs": [first]})
    assert "1 row of an earlier start is not counted (`where: {\"start\": [1, 2]}` counts it too)" in g["made_of"]
    assert _panel(joined)[0]["bars"][0][1] == 7 and "3 rows of earlier starts" in joined["made_of"]


def test_the_way_back_to_every_start_is_not_named_where_start_is_the_scripts_own(env):
    jid = _starts(env, [{"epoch": 1, "val": 1, "start": 7}], [{"epoch": 1, "val": 1, "start": 7}])
    g, = _drawn(env, jid, {"kind": "bars", "x": "epoch", "y": "val", "agg": "sum"})
    assert _panel(g)[0]["bars"][0][1] == 1 and g["made_of"].endswith("1 row of an earlier start is not counted") and "where" not in g["made_of"]


@pytest.mark.parametrize("text", ["nan", "none"])
def test_a_job_that_has_printed_no_number_for_x_yet_has_no_marks(env, text):
    jid, _ = _printed(env, _metric(*({"step": text, "loss": i} for i in range(3))))
    bars, spread, both = _drawn(env, jid, {"kind": "bars", "x": "step", "y": "loss"}, {"kind": "spread", "x": "step", "y": "loss"},
                                {"kind": "bars", "x": "step", "y": "loss", "layers": [{}, {"kind": "line", "agg": "mean"}]})
    for g in (bars, spread, both):
        assert not _panel(g) and not any("could not be worked out" in f for f in g["facts"])


def test_starts_and_jobs_drawn_together_on_purpose_say_so(env):
    first, jid = _twice(env), _twice(env, "rerun")
    both, one, apart, jobs, by_job = _drawn(
        env, jid, {"kind": "bars", "y": "secs", "agg": "sum", "where": {"start": [1, 2]}},
        {"kind": "bars", "y": "secs", "agg": "sum", "where": {"start": 1}},
        {"kind": "bars", "y": "secs", "agg": "sum", "color_by": "start"},
        {"kind": "bars", "y": "secs", "agg": "sum", "jobs": [first]},
        {"kind": "bars", "x": "job", "y": "secs", "agg": "sum", "jobs": [first]})
    assert _panel(both)[0]["bars"][0][1] == 60 and both["made_of"] == "starts 1, 2 are counted together"
    assert _panel(one)[0]["bars"][0][1] == 30 and "made_of" not in one
    assert [(s["name"], s["bars"][0][1]) for s in _panel(apart)] == [("start 1", 30), ("start 2", 30)]
    assert _panel(jobs)[0]["bars"][0][1] == 60 and "rows of bench and rerun are counted together" in jobs["made_of"]
    assert [b[1] for b in _panel(by_job)[0]["bars"]] == [30, 30] and "together" not in by_job["made_of"]


FOUR = [{"kind": "line", "x": "step", "y": "loss", "color_by": "m", "smooth": True}, {"kind": "histogram", "y": "loss"},
        {"kind": "bars", "x": "m", "y": "loss", "agg": "median", "sort": "value"},
        {"kind": "spread", "x": "m", "y": "loss", "split_by": "k"}, {"kind": "line", "x": "k", "y": "loss"},
        {"kind": "line", "x": "step", "y": "loss", "agg": "mean"}, {"kind": "table"}]


def _grow(env, jid, a, b, start=1):
    for i in range(a, b):
        rows.append(env.jobs.dir, jid, {"step": i % 700, "loss": (i * 7919) % 101, "m": "abc"[i % 3], "k": f"k{i % 5}"},
                    start=start)


def test_a_graph_is_drawn_once_for_all_who_look_until_a_row_comes(env, monkeypatch):
    """Every viewer asks every 4 s: with 400,000 rows each ask took seconds, also when no row had come."""
    monkeypatch.setattr(views, "SPARE", 0)
    jid, _ = _printed(env, [])
    _grow(env, jid, 0, 3000)
    read, number = [], views.number
    monkeypatch.setattr(views, "number", lambda v: read.append(v) or number(v))
    one = _drawn(env, jid, *FOUR)
    once = len(read)
    assert once and _drawn(env, jid, *FOUR) == one and len(read) == once
    _grow(env, jid, 3000, 3002)
    read.clear()
    with ThreadPoolExecutor(6) as many:
        seen = list(many.map(lambda _: _drawn(env, jid, *FOUR), range(6)))
    assert seen[0][1]["n"] == 3002 and all(s == seen[0] for s in seen) and once < len(read) < 2 * once


def test_graphs_drawn_as_rows_come_are_the_ones_drawn_at_once(env, monkeypatch):
    monkeypatch.setattr(views, "SPARE", 0)
    jid, _ = _printed(env, [])
    at = 0
    for n, start in ((1, 1), (50, 1), (900, 1), (3, 2), (400, 2)):  # the provider runs it again on the way
        _grow(env, jid, at, at + n, start)
        at += n
        as_they_came = _drawn(env, jid, *FOUR)
        views._KEPT.clear()
        assert as_they_came == _drawn(env, jid, *FOUR)
    rows.append(env.jobs.dir, jid, {"step": "end", "loss": 1, "m": "a", "k": "k0"})  # its scale of numbers has a text now
    as_they_came = _drawn(env, jid, *FOUR)
    views._KEPT.clear()
    assert as_they_came == _drawn(env, jid, *FOUR) and as_they_came[0]["x"]["cats"]


def test_a_big_running_job_is_drawn_again_only_after_a_rest_and_an_ended_one_at_once(env, monkeypatch):
    """Each new row drew a running job again: 12 s for seven graphs of 400,000 rows, asked for every 4 s."""
    jid, _ = _printed(env, [])
    _grow(env, jid, 0, 3000)
    now = [1000.0]
    monkeypatch.setattr(views.time, "time", lambda: now[0])
    first = _drawn(env, jid, *FOUR)
    for kept in views._KEPT.values():
        kept[4] = 3.0  # each drawing took 3 s
    _grow(env, jid, 3000, 3010)
    assert _drawn(env, jid, *FOUR) == first  # within 4 x 3 s: the graphs drawn are kept
    now[0] += 12
    assert _drawn(env, jid, *FOUR)[1]["n"] == 3010
    _grow(env, jid, 3010, 3020)
    env.jobs.store.update("job", jid, {"state": "succeeded"})
    assert _drawn(env, jid, *FOUR)[1]["n"] == 3020  # it ended: its last rows at once


def _held(dropped, seen):
    """The bytes still held after ``seen()``, once ``dropped()`` let go of what others keep."""
    gc.collect()
    tracemalloc.start()
    seen()
    dropped()
    gc.collect()
    n = tracemalloc.get_traced_memory()[0]
    tracemalloc.stop()
    return n


def test_a_job_looked_at_once_does_not_keep_its_rows_in_memory(env):
    """`rows` keeps those of 8 jobs. The names of the fields of 64 kept the rows of all of them."""
    jid, _ = _printed(env, [])
    _grow(env, jid, 0, 5000)
    views._KEPT.clear()
    rows._CACHE.clear()
    assert _held(rows._CACHE.clear, lambda: _drawn(env, jid, {"kind": "histogram", "y": "loss"})) < 500_000


def test_graphs_kept_are_bounded(env, monkeypatch):
    jid, _ = _printed(env, [])
    _grow(env, jid, 0, 50)
    monkeypatch.setattr(views, "KEPT_MAX", 3)
    line = {"kind": "line", "x": "step", "y": "loss"}
    _drawn(env, jid, *({**line, "title": str(i)} for i in range(12)))
    assert len(views._KEPT) == 3
    read, number = [], views.number
    monkeypatch.setattr(views, "number", lambda v: read.append(v) or number(v))
    _drawn(env, jid, {**line, "title": "11"})  # the one looked at last is still there
    assert not read


def test_a_mark_whose_x_is_no_place_on_x_keeps_its_y_line_and_the_graphs_are_shown(env):
    """`{"x": "warmup", "y": 2}` on a scale of steps: drawing it broke the picture of every graph of the job."""
    jid, _ = _printed(env, _metric(*({"step": i, "loss": 3 - i / 2} for i in range(4))), views=[
        {"kind": "line", "x": "step", "y": "loss", "marks": [{"x": "warmup", "y": 2, "label": "a"}, {"x": "2.5"},
                                                             {"x": "warmup"}]},
        {"kind": "bars", "x": "step", "y": "loss"}])
    line, bars = views.resolve(env.project, env.jobs.get(jid))["graphs"]
    assert line["marks"] == [{"y": 2, "label": "a"}, {"x": 2.5}]
    assert 'the mark at x "warmup" is not a place on this x axis: its x line is left out' in line["facts"]
    said = views.look(env.project, env.jobs.get(jid), "Shown now:")
    assert "open it with `read`" in said and _panel(bars)


def test_a_provider_that_says_the_same_each_time_it_runs_the_job_again_starts_it_again_each_time(env):
    """Three restarts in the same words filed the rows under starts 1, 2, 2, 2: a sum of 1 was drawn as 3."""
    said = "Worker disappeared, in-progress inputs will be rescheduled"
    jid, _ = _printed(env, [x for i in range(4) for x in ([said] if i else []) + _metric({"step": 1, "secs": 1})])
    assert [r["start"] for r in rows.read(env.jobs.dir, jid)] == [1, 2, 3, 4]
    bars, = _drawn(env, jid, {"kind": "bars", "y": "secs", "agg": "sum"})
    assert _panel(bars)[0]["bars"][0][1] == 1
    assert len(env.jobs.get(jid)["provider_events"]) == 1  # the chat is told once what it says
