"""A sampling or scoring job's attempts are seen while they run: facts per attempt, the model server's own load,
and a wake-up the agent chooses (the first wave by default), so a broken setup shows after one wave, not hours."""
import threading
import time
from types import SimpleNamespace

import pytest

from opentrain.kernel import experiments as ex
from opentrain.serve import load

VLLM = """# HELP vllm:num_requests_running Number of requests in model execution batches.
# TYPE vllm:num_requests_running gauge
vllm:num_requests_running{{engine="0",model_name="base"}} {running}
vllm:num_requests_waiting{{engine="0",model_name="base"}} {waiting}
vllm:kv_cache_usage_perc{{engine="0",model_name="base"}} 0.93
vllm:prompt_tokens_total{{engine="0",model_name="base"}} {prompt}
vllm:generation_tokens_total{{engine="0",model_name="base"}} {gen}
vllm:prefix_cache_queries_total{{engine="0",model_name="base"}} {queries}
vllm:prefix_cache_hits_total{{engine="0",model_name="base"}} {hits}
"""


def page(running=12, waiting=16, prompt=0, gen=0, queries=0, hits=0):
    return VLLM.format(running=running, waiting=waiting, prompt=prompt, gen=gen, queries=queries, hits=hits)


def ev(kind, task, ident, **extra):
    return {"event": kind, "task": task, "id": ident, "at": time.time(), **extra}


# ------------------------------------------------------------------------------------------- the server's numbers

def test_two_readings_give_the_rates_the_server_ran_at():
    a = load.reading(load.parse(page(prompt=1_000_000, gen=10_000, queries=1_000_000, hits=400_000)), 100.0)
    b = load.reading(load.parse(page(prompt=1_229_000, gen=13_780, queries=1_229_000, hits=510_000)), 130.0)
    f = load.facts(b, a)
    assert f["running"] == 12 and f["waiting"] == 16 and f["kv_cache_used"] == 0.93
    assert f["output_tokens_per_s"] == 126.0 and f["prompt_tokens_per_s"] == 7633.3
    assert f["prefix_cache_hit_rate"] == 0.48 and f["over_s"] == 30.0
    assert "output_tokens_per_s" not in load.facts(a, None)  # one reading: no rate yet, nothing made up


def test_a_restarted_server_gives_no_rate_rather_than_a_negative_one():
    a = load.reading(load.parse(page(gen=50_000)), 100.0)
    b = load.reading(load.parse(page(gen=200)), 130.0)
    assert "output_tokens_per_s" not in load.facts(b, a)


def test_label_sets_are_summed_and_older_names_are_read():
    text = ('vllm:num_requests_running{engine="0"} 3\nvllm:num_requests_running{engine="1"} 4\n'
            "vllm:gpu_cache_usage_perc 0.5\n")
    r = load.reading(load.parse(text), 1.0)
    assert r["running"] == 7 and r["kv_cache_used"] == 0.5


def test_a_page_that_is_not_vllms_is_no_reading():
    assert load.reading(load.parse("<html>not found</html>"), 1.0) is None
    assert load.metrics_url("https://x.modal.run/v1") == "https://x.modal.run/metrics"
    assert load.metrics_url("http://127.0.0.1:8000/v1/") == "http://127.0.0.1:8000/metrics"


def test_the_watch_publishes_and_stops_asking_a_server_without_numbers():
    got = []
    pages = iter([page(gen=0), page(gen=300)])
    w = load.Watch("https://x/v1", None, got.append, get=lambda url, key: next(pages))
    assert w.once() and w.once()
    assert len(got) == 2 and "output_tokens_per_s" in got[1]

    import urllib.error

    def no_page(url, key):
        raise urllib.error.HTTPError(url, 404, "not found", {}, None)
    w = load.Watch("https://x/v1", None, got.append, get=no_page)
    assert [w.once() for _ in range(load.GIVE_UP)][-1] is False  # it answered: there is no such page
    assert load.Watch(None, None, got.append).once() is False  # no server named: nothing is read


def test_a_server_that_does_not_answer_is_asked_again_less_often_not_given_up():
    import urllib.error

    def blip(url, key):
        raise urllib.error.URLError("connection reset")
    w = load.Watch("https://x/v1", None, lambda f: None, every=30.0, get=blip)
    assert all(w.once() for _ in range(10))  # never given up while the attempts run
    assert w.wait() == load.BACKOFF_MAX
    w.get = lambda url, key: page()
    assert w.once() and w.wait() == 30.0  # an answer resets the pace


def test_nothing_is_read_before_an_attempt_starts_working():
    calls = []
    w = load.Watch("https://x/v1", None, lambda f: None, every=0.01,
                   get=lambda url, key: calls.append(1) or page())
    with w:
        time.sleep(0.3)
        assert calls == []  # boxes still building: the server is not touched
        w.saw({"event": "start"})
        time.sleep(0.2)
        assert calls == []
        w.saw({"event": "agent-start"})
        deadline = time.monotonic() + 3
        while not calls and time.monotonic() < deadline:
            time.sleep(0.02)
    assert calls


# ------------------------------------------------------------------------------------------------ attempt facts

def _observed(n_tasks=4, concurrent=2, limit=900.0):
    seen = []
    obs = ex.Observer(seen.append)
    tasks = [f"t{i}" for i in range(n_tasks)]
    obs({"event": "begin", "tasks": tasks, "n": 1, "agent_seconds": limit, "concurrent": concurrent})
    return obs, seen, tasks


def test_summary_says_how_attempts_ended_against_the_limit_and_their_sizes():
    obs, seen, _ = _observed()
    t0 = time.time()  # times run forward from the job's start: the tracker refuses anything dated before it
    obs({**ev("start", "t0", "a"), "at": t0 + 1})
    obs({**ev("start", "t1", "b"), "at": t0 + 1})
    obs({**ev("end", "t1", "b", reward=1.0, tokens_in=600_000, tokens_out=8_000), "at": t0 + 601})
    obs({**ev("start", "t2", "c"), "at": t0 + 800})
    obs({**ev("end", "t0", "a", reward=0.0, error_type="AgentTimeoutError", tokens_in=1_500_000, tokens_out=10_000),
         "at": t0 + 1081})
    obs({"event": "server", "running": 12, "waiting": 16, "output_tokens_per_s": 126.0,
         "prefix_cache_hit_rate": 0.48, "label": "not a number: dropped"})
    s = ex.summary(seen[-1], now=t0 + 1100)
    assert s["finished"] == 2 and s["passed"] == 1 and s["failed"] == 1 and s["running"] == 1 and s["queued"] == 1
    assert s["ended"] == {"timed_out": 1, "verifier": 1} and s["attempt_limit_s"] == 900.0 and s["at_once"] == 2
    assert s["finished_minutes"] == {"median": 14.0, "max": 18.0}
    assert s["tokens_in_median"] == 1_050_000 and s["tokens_out_median"] == 9_000
    assert s["running_longest_minutes"] == 5.0
    assert s["server"] == {"running": 12, "waiting": 16, "output_tokens_per_s": 126.0, "prefix_cache_hit_rate": 0.48}
    line = ex.summary_line(s)
    for fact in ("2 of 4 attempts finished: 1 passed, 1 failed", "1 timed_out", "900 s", "median 14.0 min",
                 "1,050,000 tokens in", "126 output tokens/s", "16 waiting", "prefix cache served 48%"):
        assert fact in line, fact


def test_the_finalized_files_fill_in_sizes_the_live_hook_did_not_send():
    obs, seen, _ = _observed(n_tasks=1)
    obs(ev("start", "t0", "a"))
    obs(ev("end", "t0", "a", reward=0.0))
    obs({**ev("end", "t0", "a", reward=0.0, tokens_in=42, tokens_out=7, seconds=61.0), "reconcile": True})
    row = seen[-1]["attempts"][0]
    assert (row["tokens_in"], row["tokens_out"], row["seconds"]) == (42, 7, 61.0)


def test_sealed_summaries_carry_counts_and_sizes_but_no_task_identity():
    seen = []
    obs = ex.Observer(seen.append)
    obs({"event": "begin", "tasks": ["secret-task"], "n": 1, "sealed": True, "concurrent": 1})
    obs(ev("start", "secret-task", "x"))
    obs(ev("end", "secret-task", "x", reward=1.0, tokens_in=5, tokens_out=3))
    assert "secret-task" not in repr(ex.summary(seen[-1]))


def test_no_attempts_no_summary():
    assert ex.summary(None) is None and ex.summary({"attempts": []}) is None


# --------------------------------------------------------------------------------------------------- waking up

class _Run:
    """A sampling job in a live server whose attempts the test moves along one event at a time."""

    def __init__(self, live, n_tasks=6, concurrent=2, wake=None):
        from opentrain.kernel.progress import event

        self.event = event
        self.client = live.client(live.proj)
        self.sid = self.client.post("/api/session", {"title": "wake"})["id"]
        self.project = live.hub.project(live.proj)
        self.jobs = self.project.services["jobs"]
        self.news: list[str] = []
        self.jobs.report = lambda jid, text: self.news.append(text)
        self.go: list[threading.Event] = [threading.Event() for _ in range(n_tasks + 1)]
        self.done: list[threading.Event] = [threading.Event() for _ in range(n_tasks + 1)]
        tasks = [f"t{i}" for i in range(n_tasks)]

        def work(job):
            if wake is not None:
                job.note(wake_on_attempts=wake)
            event({"event": "begin", "tasks": tasks, "n": 1, "agent_seconds": 900.0, "concurrent": concurrent})
            for i, t in enumerate(tasks):
                event(ev("start", t, f"id{i}"))
            for i, t in enumerate(tasks):
                assert self.go[i].wait(5)
                event(ev("end", t, f"id{i}", reward=0.0, error_type="AgentTimeoutError"))
                self.done[i].set()
            return {"attempts": n_tasks, "passed": 0, "ungraded": 0}

        self.job = self.jobs.start_local(self.sid, "sample", "wake fixture", work)

    def finish(self, i):
        self.go[i].set()
        assert self.done[i].wait(5)

    def end(self):
        for g in self.go:
            g.set()
        deadline = time.monotonic() + 5
        while self.jobs.get(self.job["id"])["state"] == "running" and time.monotonic() < deadline:
            time.sleep(.01)


def test_the_first_wave_wakes_the_agent_once_with_the_facts(live):
    run = _Run(live, n_tasks=6, concurrent=2, wake="first")  # what sampling and scoring record by default
    try:
        run.finish(0)
        assert run.news == []  # one of a wave of two: not yet
        run.finish(1)
        assert len(run.news) == 1
        assert "a wave of attempts finished" in run.news[0] and "2 timed_out" in run.news[0]
        assert "the attempt limit is 900 s" in run.news[0]
        run.finish(2)
        run.finish(3)
        assert len(run.news) == 1  # first: once
    finally:
        run.end()


def test_every_n_wakes_each_time_another_n_finish_and_none_never(live):
    run = _Run(live, n_tasks=7, concurrent=2, wake=3)
    try:
        for i in range(6):
            run.finish(i)
        assert len(run.news) == 2 and "another 3 attempts finished" in run.news[-1]
    finally:
        run.end()
    quiet = _Run(live, n_tasks=4, concurrent=2, wake="none")
    try:
        for i in range(3):
            quiet.finish(i)
        assert quiet.news == []
    finally:
        quiet.end()


def test_a_job_that_recorded_no_wake_setting_never_wakes_before_its_end(live):
    run = _Run(live, n_tasks=6, concurrent=2)  # a teacher pass: it records no wake_on_attempts
    try:
        for i in range(4):
            run.finish(i)
        assert run.news == []
    finally:
        run.end()


def test_the_last_attempt_is_left_to_the_end_report(live):
    run = _Run(live, n_tasks=2, concurrent=2)
    run.end()
    assert run.news == []  # the wave is the whole job: its end says it, once


def test_job_status_and_jobs_watch(live):
    from opentrain.kernel.tools import train

    run = _Run(live, n_tasks=8, concurrent=2, wake="first")
    ctx = SimpleNamespace(project=run.project, session_id=run.sid)
    try:
        run.finish(0)
        run.finish(1)
        status = train.job_status(ctx, run.job["id"])
        assert status["attempts"]["finished"] == 2 and status["attempts"]["ended"] == {"timed_out": 2}
        assert status["wake_on_attempts"] == "first"
        out = train.job_watch(ctx, run.job["id"], "2")
        assert out["wake_on_attempts"] == 2
        run.finish(2)
        assert len(run.news) == 1  # counted from the watch: 1 more is not 2
        run.finish(3)
        assert len(run.news) == 2 and "another 2 attempts finished" in run.news[-1]
        train.job_watch(ctx, run.job["id"], "first")
        run.finish(4)
        assert len(run.news) == 2
        run.finish(5)
        assert len(run.news) == 3  # one more wave of two, counted from the change
        with pytest.raises(train.ToolError):
            train.job_watch(ctx, run.job["id"], "sometimes")
    finally:
        run.end()
    with pytest.raises(train.ToolError):
        train.job_watch(ctx, run.job["id"], 2)  # ended: nothing more wakes from it


@pytest.mark.parametrize("given,want", [(None, "first"), ("", "first"), ("first", "first"), ("NONE", "none"),
                                        (5, 5), ("12", 12)])
def test_wake_setting_reads_what_the_agent_gave(given, want):
    from opentrain.kernel.tools.train import wake_setting

    assert wake_setting(given) == want


@pytest.mark.parametrize("bad", [0, "0", -3, True, "often"])
def test_wake_setting_refuses_what_it_cannot_follow(bad):
    from opentrain.kernel.tools.train import ToolError, wake_setting

    with pytest.raises(ToolError):
        wake_setting(bad)


def test_the_start_message_says_what_wakes_it_and_that_status_shows_attempts():
    from opentrain.kernel.tools.train import _started

    text = _started({"id": "job_1"}, "sampling", None, attempts="first").output
    assert "once its first wave of attempts has finished" in text and "`jobs status`" in text
    assert "you will get a system reminder" in text  # an outside agent's rewrite still finds the sentence
    plain = _started({"id": "job_2"}, "training", None).output
    assert "poll" not in (text + plain).lower()  # facts about what wakes it; no rule on when to look


def test_tokens_from_the_harbor_hook_reach_the_attempt_row(tmp_path, monkeypatch):
    """The live hook's signed end event carries its sizes; the row has them before the job ends."""
    import sys

    from opentrain.evals import harbor
    from opentrain.kernel.progress import observing

    script = tmp_path / "child.py"
    script.write_text('''import hashlib, hmac, json, os, sys, time
secret = os.environ.pop("OPENTRAIN_EVENT_SECRET")
def emit(record):
 payload = json.dumps(record)
 signature = hmac.new(secret.encode(), payload.encode(), hashlib.sha256).hexdigest()
 print("OPENTRAIN_EVENT " + json.dumps({"payload": payload, "signature": signature}), file=sys.stderr, flush=True)
emit({"event":"start", "id":"t", "task":"t1", "at":time.time()})
emit({"event":"end", "id":"t", "task":"t1", "at":time.time(), "reward":0, "error_type":"AgentTimeoutError",
      "tokens_in":1505941, "tokens_out":10598})
''')
    monkeypatch.setattr(harbor, "_stream_command", lambda _: [sys.executable, "-u", str(script)])
    seen = []
    obs = ex.Observer(seen.append)
    obs({"event": "begin", "tasks": ["t1"], "n": 1, "agent_seconds": 900.0, "concurrent": 1})
    with observing(obs):
        code, _ = harbor._execute([], tmp_path, 5)
    assert code == 0
    row = seen[-1]["attempts"][0]
    assert row["outcome"] == "failed" and row["reason"] == "timed_out"
    assert (row["tokens_in"], row["tokens_out"]) == (1505941, 10598)


def test_harbor_run_reads_the_server_only_while_its_attempts_run(tmp_path, monkeypatch):
    """The watch is opened around Harbor's process and closed with it, on the address this machine reaches."""
    from opentrain.evals import harbor
    from opentrain.serve import load as load_mod

    opened = []

    class Spy:
        def __init__(self, url, key_env, publish, **kw):
            opened.append({"url": url, "key_env": key_env, "open": False})

        def __enter__(self):
            opened[-1]["open"] = True
            return self

        def __exit__(self, *exc):
            opened[-1]["open"] = False

        def saw(self, record):
            pass

    def fake_execute(*a, **k):
        assert opened and opened[-1]["open"]  # reading while the attempts run
        return 0, ""

    monkeypatch.setattr(load_mod, "Watch", Spy)
    monkeypatch.setattr(harbor, "_execute", fake_execute)
    monkeypatch.setattr(harbor, "read_job", lambda *a, **k: [])
    monkeypatch.setattr(harbor.shutil, "which", lambda name: "/usr/bin/" + name)
    task = tmp_path / "task"
    (task / "tests").mkdir(parents=True)
    (task / "task.toml").write_text("[agent]\ntimeout_sec = 900\n[verifier]\ntimeout_sec = 120\n")
    (task / "instruction.md").write_text("fix it")
    monkeypatch.setattr(harbor, "materialize", lambda f, root: (root / f.name).mkdir(parents=True) or root / f.name)
    harbor.run([task], env="modal", work=tmp_path / "work", base_url="https://box-sees/v1",
               load_url="https://this-machine-sees/v1", api_key_env="KEY")
    assert opened == [{"url": "https://this-machine-sees/v1", "key_env": "KEY", "open": False}]


def test_readings_from_two_servers_behind_one_url_never_make_one_rate(monkeypatch):
    clock = iter([100.0, 130.0, 160.0])
    monkeypatch.setattr(load.time, "time", lambda: next(clock))

    def on(process, gen, prompt):
        return page(gen=gen, prompt=prompt) + f"process_start_time_seconds {process}\n"
    pages = iter([on(1000.0, 10_000, 100_000), on(2000.0, 900_000, 9_000_000), on(1000.0, 13_000, 130_000)])
    got = []
    w = load.Watch("https://x/v1", None, got.append, get=lambda url, key: next(pages))
    assert w.once() and w.once() and w.once()
    assert "output_tokens_per_s" not in got[1]  # another container's totals: no rate across the two
    assert got[1]["servers_seen"] == 2
    assert got[2]["output_tokens_per_s"] == 50.0 and got[2]["over_s"] == 60.0  # reading 1 to 3: the same process


def test_a_refused_key_is_not_asked_again_and_again():
    import urllib.error

    def refused(url, key):
        raise urllib.error.HTTPError(url, 401, "unauthorized", {}, None)
    w = load.Watch("https://x/v1", None, lambda f: None, get=refused)
    assert [w.once() for _ in range(load.GIVE_UP)][-1] is False


def test_a_bad_runpod_idle_setting_never_breaks_anything(monkeypatch):
    from opentrain.recipes.backends import runpod_backend as rb
    from opentrain.serve import gpus

    for bad in ("15m", "", "-5", "0", "nan", "1e999"):
        monkeypatch.setenv("OPENTRAIN_RUNPOD_IDLE", bad)
        assert rb.idle_seconds() == 900 and gpus._runpod_idle_minutes() == 15.0
    monkeypatch.setenv("OPENTRAIN_RUNPOD_IDLE", "1200.0")
    assert rb.idle_seconds() == 1200 and gpus._runpod_idle_minutes() == 20.0


def test_the_server_is_not_read_once_every_agent_has_finished():
    calls = []
    w = load.Watch("https://x/v1", None, lambda f: None, every=0.01,
                   get=lambda url, key: calls.append(1) or page())
    with w:
        w.saw({"event": "agent-start", "id": "a"})
        w.saw({"event": "agent-start", "id": "b"})
        deadline = time.monotonic() + 3
        while not calls and time.monotonic() < deadline:
            time.sleep(0.02)
        w.saw({"event": "agent-end", "id": "a"})
        assert w.working.is_set()  # b still works
        w.saw({"event": "verification-start", "id": "b"})  # only the tests run now: the server can scale down
        assert not w.working.is_set()
        time.sleep(0.1)
        before = len(calls)
        time.sleep(0.3)
        assert len(calls) == before
    assert calls


def test_every_n_counts_across_a_jobs_batches(live):
    from opentrain.kernel.progress import event

    client = live.client(live.proj)
    sid = client.post("/api/session", {"title": "batches"})["id"]
    jobs = live.hub.project(live.proj).services["jobs"]
    news: list[str] = []
    jobs.report = lambda jid, text: news.append(text)

    def work(job):
        job.note(wake_on_attempts=3)
        for b in range(2):  # two batches of 2 attempts, each its own begin (as a teacher pass runs them)
            tasks = [f"b{b}t{i}" for i in range(4)]
            event({"event": "begin", "tasks": tasks, "n": 1, "agent_seconds": 900.0, "concurrent": 2})
            for i, t in enumerate(tasks):
                event(ev("start", t, f"b{b}id{i}"))
            for i, t in enumerate(tasks[:2]):
                event(ev("end", t, f"b{b}id{i}", reward=1.0))
            time.sleep(0.05)
        return {"attempts": 4, "passed": 4, "ungraded": 0}

    job = jobs.start_local(sid, "sample", "batches", work)
    deadline = time.monotonic() + 5
    while jobs.get(job["id"])["state"] == "running" and time.monotonic() < deadline:
        time.sleep(.01)
    assert len(news) == 1 and "another 3 attempts finished" in news[0]  # 2 in the first batch + 1 in the second
