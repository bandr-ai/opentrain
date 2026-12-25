"""A script job (``job_command``) gets what the built-in trainer gets: the kernel packages its base model can use,
its metric lines as job events the agent can read (and be woken by, when it asks), transformers' kernel fallbacks
as facts, and what it wrote. Nothing here reaches Modal: the Modal app runs against a stand-in ``modal``."""

from __future__ import annotations

import importlib.util
import json
import sys
import time
import types
from pathlib import Path

import pytest
from harness import NO_GRAPH

from opentrain.kernel import job_facts as jf
from opentrain.kernel import managed_job as mj

FALLBACK = ("`causal_conv1d_fn` is falling back to its reference PyTorch implementation because `causal-conv1d` is "
            "not installed. This is correct but much slower; install `causal-conv1d` for the optimized kernel.")


def _call(c, tool, **inp):
    return c.post("/api/outside/call", {"name": tool, "input": inp})


def _job_id(r):
    assert not r["is_error"], r["output"]
    return r["output"].split("job ")[1].split(" ")[0]


def _status(c, jid):
    return json.loads(_call(c, "job_status", job_id=jid)["output"])


def _wait(c, jid, timeout=30):
    return json.loads(_call(c, "job_wait", job_id=jid, timeout=timeout)["output"])


# ---------------------------------------------------------------------------------------------- end to end


def test_a_script_jobs_metrics_fallbacks_and_what_it_wrote_are_facts_on_the_job(live):
    c = live.client(live.proj)
    script = live.proj / "prep.py"
    script.write_text(
        "import json, os\n"
        f"print({FALLBACK!r}, flush=True)\n"
        "print('OPENTRAIN_METRIC step=10 loss=0.5', flush=True)\n"
        "print(json.dumps({'metric': 'dev_acc', 'value': 0.7}), flush=True)\n"
        "out = os.environ['OT_OUT']\n"
        "open(os.path.join(out, 'train.jsonl'), 'w').write('{}\\n{}\\n{}\\n')\n"
        "open(os.path.join(out, 'empty.csv'), 'w').write('a,b\\n')\n")
    jid = _job_id(_call(c, "job_command", view=NO_GRAPH, title="prep", command="python3 prep.py"))
    job = _wait(c, jid)
    assert job["state"] == "succeeded", job
    st = _status(c, jid)
    rows = {f["path"]: f.get("rows") for p in st["wrote"]["places"] for f in p["files"]}
    assert rows == {"train.jsonl": 3, "empty.csv": 0}
    assert [e["kind"] for e in st["metric_events"]] == ["metric", "result"]
    assert st["metric_events"][0]["values"] == {"step": 10.0, "loss": 0.5}
    assert st["metric_events"][1]["metric"] == "dev_acc"
    assert st["kernel_fallbacks"][0]["function"] == "causal_conv1d_fn"
    assert "causal-conv1d is not installed" in st["kernel_fallbacks"][0]["because"]
    assert "train.jsonl (9 B, 3 rows)" in jf.wrote_line(st["wrote"]) and "empty.csv" in jf.wrote_line(st["wrote"])


def test_a_job_that_writes_nothing_says_so(live):
    c = live.client(live.proj)
    jid = _job_id(_call(c, "job_command", view=NO_GRAPH, title="noop", command="true"))
    assert _wait(c, jid)["state"] == "succeeded"
    st = _status(c, jid)
    assert st["wrote"]["files"] == 0
    assert jf.wrote_line(st["wrote"]).startswith("Wrote (files created or changed since it began, in the folders named; no other "
                                                "folder was looked at): 0 files (0 B)")


# ---------------------------------------------------------------------------------------------- pieces


class _Store:
    def __init__(self):
        self.rec: dict = {}

    def get(self, kind, jid):
        return self.rec

    def update(self, kind, jid, patch):
        self.rec.update(patch)


class _Jobs:
    def __init__(self):
        self.store, self.reports = _Store(), []

    def report(self, jid, text):
        self.reports.append(text)


class _Job:
    def __init__(self, wake=None):
        self.jobs, self.job_id = _Jobs(), "j1"
        if wake is not None:
            self.jobs.store.rec["wake_on_metrics"] = wake

    def note(self, **kw):
        self.jobs.store.update("job", self.job_id, kw)


def test_metric_lines_wake_the_agent_only_for_the_names_it_asked_for():
    job = _Job(wake=["dev_acc"])
    facts = jf.JobFacts(job)
    facts.line("OPENTRAIN_METRIC loss=0.4", {"loss": 0.4})
    facts.flush()
    assert job.jobs.reports == [] and job.jobs.store.rec["metric_events_n"] == 1
    facts.line("OPENTRAIN_METRIC dev_acc=0.61 loss=0.3", {"dev_acc": 0.61, "loss": 0.3})
    facts.line('{"metric": "dev_acc", "value": 0.62}', None, {"metric": "dev_acc", "value": 0.62})
    facts.flush()
    assert len(job.jobs.reports) == 1  # one wake-up for what was new since the last flush
    assert "dev_acc=0.61" in job.jobs.reports[0] and "dev_acc=0.62 (result line)" in job.jobs.reports[0]


def test_by_default_no_metric_line_wakes_the_agent():
    job = _Job()
    facts = jf.JobFacts(job)
    facts.line("OPENTRAIN_METRIC dev_acc=0.5", {"dev_acc": 0.5})
    facts.flush()
    assert job.jobs.reports == [] and len(job.jobs.store.rec["metric_events"]) == 1


def test_the_early_check_says_which_kernels_fell_back():
    from opentrain.kernel.script_run import early_note

    t = time.time()
    job = {"runtime": {"clock": {"first": [t - 60, 1, 0], "last": [t, 6, 0], "recent": [], "total": 100}},
           "steps_seen": {"first": [t - 60, 1], "last": [t, 6], "total": 100},
           "kernel_fallbacks": [jf.fallback_of(FALLBACK)]}
    note = early_note(job, now=t)
    assert note and ("causal_conv1d_fn runs on its PyTorch reference implementation because causal-conv1d is not "
                     "installed") in note


def test_kernel_spec_reads_the_mode_the_model_and_what_an_earlier_check_found(tmp_path):
    from opentrain.recipes.backends import fastpath

    assert mj.kernel_spec(tmp_path, "off", "m/x", True, None, None, ["torch"], [])["mode"] == "off"
    assert mj.kernel_spec(tmp_path, None, None, False, None, None, ["torch"], [])["mode"] == "none"
    k = mj.kernel_spec(tmp_path, None, "m/x", False, None, None, ["torch==2.16"], [])
    assert k["mode"] == "auto" and k["from"] == "the filed recipe" and "known" not in k
    out = tmp_path / "out"
    out.mkdir()
    (out / "kernels.json").write_text(json.dumps({
        "mode": "auto", "base_model": "m/x", "model_type": "qwen3_5", "image": "torch2.16.0-cu130-py312",
        "packages": ["causal_conv1d"], "have": {"causal_conv1d": None}, "built": {"causal_conv1d": "1.6.0"},
        "installed": {"causal_conv1d": "1.6.0"}, "into": "/usr/bin/python"}))
    got = mj.record_kernels(tmp_path, out, k)
    assert "installed: causal_conv1d 1.6.0" in mj.kernels_line(got)
    again = mj.kernel_spec(tmp_path, None, "m/x", True, None, None, ["torch==2.16"], [])
    assert again["known"]["packages"] == ["causal_conv1d"] and again["from"] == "job"
    assert mj.kernel_spec(tmp_path, "refresh", "m/x", True, None, None, ["torch==2.16"], []).get("known") is None
    other = mj.kernel_spec(tmp_path, None, "m/x", True, None, None, ["torch==2.17"], [])
    assert "known" not in other  # another image is checked again
    assert fastpath.known(str(tmp_path), "m/x", k["signature"])


# ---------------------------------------------------------------------------------------------- the Modal app


def _load_app(tmp_path, monkeypatch, kernels, image=None):
    from test_managed_job import FAKE_MODAL

    fake = types.ModuleType("modal")
    exec(FAKE_MODAL, fake.__dict__)
    monkeypatch.setitem(sys.modules, "modal", fake)
    local = tmp_path / "local"
    local.mkdir()
    spec = mj.modal_spec("k1", "echo hi", tmp_path, local, gpu="L4", image=image, pip=["torch"], apt=[],
                         python=None, mounts=[], parent=None, secrets=None, timeout=60, state=tmp_path / ".ot",
                         env={}, kernels=kernels)
    path = local / "modal_job.py"
    path.write_text(mj.modal_app(spec))
    loaded = importlib.util.spec_from_file_location("job_app_k", path)
    mod = importlib.util.module_from_spec(loaded)
    loaded.loader.exec_module(mod)
    mod.S["remote_out"] = str(tmp_path / "container" / "out")
    mod.S["remote_workdir"] = str(tmp_path)
    return mod, fake, local


def _back_from_the_volume(tmp_path, local):
    """What the server does once Modal says the job stopped: the container's kernel record comes back with the small
    files and is merged into the launch's (``managed_job.merge_kernels``)."""
    import shutil

    shutil.copy(tmp_path / "container" / "out" / mj.KERNELS_FILE, local / mj.KERNELS_FILE)
    mj.merge_kernels(local)


def _probe(info):
    return types.SimpleNamespace(remote=lambda model, refresh: dict(info))


INFO = {"python": "/usr/bin/python3", "torch": "2.16.0", "cuda": "13.0", "transformers": "5.22.2",
        "model_type": "qwen3_5", "image": "torch2.16.0-cu130-py312", "packages": ["causal_conv1d", "fla"],
        "have": {"causal_conv1d": None, "fla": "0.4.0"}, "kept": {}, "missing": ["causal_conv1d"], "nvcc": False}


def test_the_app_builds_what_is_missing_and_installs_it_before_the_entry(tmp_path, monkeypatch):
    kspec = mj.kernel_spec(tmp_path, None, "m/x", True, None, None, ["torch"], [])
    mod, fake, local = _load_app(tmp_path, monkeypatch, kspec)
    mod.kernels_probe = _probe(INFO)
    built = []
    mod._build = lambda info, need: built.append(need) or {p: "1.6.0" for p in need}
    installed = []
    mod._fp = lambda: types.SimpleNamespace(install=lambda root, pk, say: installed.append(pk) or {p: "1.6.0" for p in pk})
    fake.App.entry()
    _back_from_the_volume(tmp_path, local)
    k = json.loads((local / "kernels.json").read_text())
    assert built == [["causal_conv1d"]] and installed == [["causal_conv1d"]]  # fla already imports
    assert k["installed"] == {"causal_conv1d": "1.6.0"} and k["built"]["fla"] == "0.4.0"
    line = mj.kernels_line(k)
    assert "fla 0.4.0" in line and "causal_conv1d 1.6.0" in line


def test_a_custom_image_without_a_compiler_says_why_its_kernel_is_not_available(tmp_path, monkeypatch):
    kspec = mj.kernel_spec(tmp_path, None, "m/x", True, "my/image:1", None, ["torch"], [])
    mod, fake, local = _load_app(tmp_path, monkeypatch, kspec, image="my/image:1")
    mod.kernels_probe = _probe(INFO)
    mod._fp = lambda: types.SimpleNamespace(install=lambda root, pk, say: {p: None for p in pk})
    fake.App.entry()
    _back_from_the_volume(tmp_path, local)
    line = mj.kernels_line(json.loads((local / "kernels.json").read_text()))
    assert "not available: causal_conv1d (the job image has no CUDA compiler (nvcc)" in line


def test_kernels_off_runs_no_check(tmp_path, monkeypatch):
    kspec = mj.kernel_spec(tmp_path, "off", "m/x", True, None, None, ["torch"], [])
    mod, fake, local = _load_app(tmp_path, monkeypatch, kspec)
    mod.kernels_probe = types.SimpleNamespace(remote=lambda *a: pytest.fail("checked with kernels off"))
    fake.App.entry()
    assert mj.kernels_line(json.loads((local / "kernels.json").read_text())) == "Kernels: not checked (kernels: off)."


def test_wrote_reads_a_modal_jobs_volume_listing(tmp_path):
    out = tmp_path / "out"
    out.mkdir()
    (out / "preds.jsonl").write_text("{}\n{}\n")
    (out / "remote_files.json").write_text(json.dumps({"volume": "opentrain", "path": "/vol/jobs/k",
                                                       "files": [["preds.jsonl", 6], ["model/w.bin", 9000]]}))
    w = jf.wrote(out, None, tmp_path, time.time() - 5)
    assert w["files"] == 2 and w["places"][0]["folder"] == "/vol/jobs/k on the opentrain Modal volume"
    assert {f["path"]: f.get("rows") for f in w["places"][0]["files"]} == {"preds.jsonl": 2, "model/w.bin": None}
    assert Path(w["places"][0]["folder"]).name != "out"



def test_the_kernel_build_container_finds_its_build_function(tmp_path, monkeypatch):
    """Modal's container imports the app file again with only the environment its image declares, not the client's;
    the build half of the file is chosen by OT_KERNEL_BUILD_CUDA, so the build image has to declare it."""
    from test_managed_job import FAKE_MODAL

    fake = types.ModuleType("modal")
    exec(FAKE_MODAL, fake.__dict__)
    declared = {}
    fake._Image.env = lambda self, d: fake._Image.calls.append("env") or declared.update(d) or self
    fake._Image.calls = []
    monkeypatch.setitem(sys.modules, "modal", fake)
    local = tmp_path / "local"
    local.mkdir()
    spec = mj.modal_spec("k1", "echo hi", tmp_path, local, gpu="L4", image=None, pip=["torch"], apt=[], python=None,
                         mounts=[], parent=None, secrets=None, timeout=60, state=tmp_path / ".ot", env={},
                         kernels=mj.kernel_spec(tmp_path, None, "m/x", True, None, None, ["torch"], []))
    path = local / "modal_job.py"
    path.write_text(mj.modal_app(spec))

    def load():
        loaded = importlib.util.spec_from_file_location("job_app_k", path)
        mod = importlib.util.module_from_spec(loaded)
        loaded.loader.exec_module(mod)
        return mod

    monkeypatch.setenv("OT_KERNEL_BUILD_CUDA", "13.0")  # the client: ``_build`` runs ``modal run`` with it set
    assert hasattr(load(), "build")
    steps = fake._Image.calls
    local_at = min(i for i, c in enumerate(steps) if c.startswith("add_local"))
    assert all(c.startswith("add_local") for c in steps[local_at:]), steps  # Modal: no build step after a local file
    monkeypatch.delenv("OT_KERNEL_BUILD_CUDA")
    for k, v in declared.items():  # the container: what the image declares, nothing from the client
        monkeypatch.setenv(k, v)
    assert hasattr(load(), "build"), "the build container imports the app file without its build function"
