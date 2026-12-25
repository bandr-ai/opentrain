"""A job for the agent's own script: any model kind, on a GPU it picks, in an image it names, as a job OpenTrain
owns. Its output folder, its predictions file and its lineage are recorded on the job. Nothing here reaches
Modal: the Modal path runs the app OpenTrain writes against a stand-in ``modal`` package."""

from __future__ import annotations

import json
import time
from pathlib import Path

import pytest
from harness import NO_GRAPH

from opentrain.kernel import managed_job as mj

FAKE_MODAL = '''
import types


class _Image:
    calls = []

    def __getattr__(self, name):
        def call(*a, **k):
            _Image.calls.append(name)
            return self
        return call


class Image:
    @staticmethod
    def debian_slim(**k):
        return _Image()

    @staticmethod
    def from_registry(*a, **k):
        return _Image()


class _Volume:
    def commit(self):
        pass


class Volume:
    @staticmethod
    def from_name(*a, **k):
        return _Volume()


class Secret:
    @staticmethod
    def from_dict(d):
        return d


class _Fn:
    def __init__(self, fn):
        self.fn = fn

    def remote(self, *a, **k):
        return self.fn(*a, **k)

    def spawn(self, *a, **k):  # here the container's work runs at once; on Modal it goes on after the client exits
        self.fn(*a, **k)
        return types.SimpleNamespace(object_id="fc-fake01")


class App:
    entry = None
    app_id = "ap-fake01"

    def __init__(self, name):
        self.name = name

    def function(self, **k):
        App.function_kw = k
        return _Fn

    def local_entrypoint(self):
        def keep(fn):
            App.entry = fn
            return fn
        return keep
'''

FAKE_MAIN = '''
import importlib.util
import os
import sys

import modal

assert sys.argv[1] == "run"
args = [a for a in sys.argv[2:] if not a.startswith("-")]
assert "--detach" in sys.argv  # OpenTrain's app outlives its client
spec = importlib.util.spec_from_file_location("job_app", args[0])
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
root = os.environ["FAKE_MODAL_ROOT"]  # the container's folders, here
mod.S["remote_out"] = os.path.join(root, mod.S["remote_out"].lstrip("/"))
mod.S["remote_workdir"] = mod.S["workdir"]
print("gpu", modal.App.function_kw["gpu"], "timeout", modal.App.function_kw["timeout"], flush=True)
modal.App.entry()
'''


def _call(c, tool, **inp):
    return c.post("/api/outside/call", {"name": tool, "input": inp})


def _job_id(r):
    assert not r["is_error"], r["output"]
    return r["output"].split("job ")[1].split(" ")[0]


def _wait(c, jid, timeout=60):
    return json.loads(_call(c, "job_wait", job_id=jid, timeout=timeout)["output"])


def _status(c, jid):
    return json.loads(_call(c, "job_status", job_id=jid)["output"])


PREDICT = ("import json, os\n"
           "out = os.environ['OT_OUT']\n"
           "open(os.path.join(out, 'predictions.jsonl'), 'w').write("
           "''.join(json.dumps({'id': i, 'prediction': i % 2}) + '\\n' for i in range(4)))\n"
           "os.makedirs(os.path.join(out, 'model'), exist_ok=True)\n"
           "open(os.path.join(out, 'model', 'weights.bin'), 'wb').write(b'x')\n"
           "print('step 1/1 loss=0.5', flush=True)\n")


def test_a_job_writes_to_its_output_folder_and_its_predictions_and_lineage_are_recorded(live):
    c = live.client(live.proj)
    (live.proj / "predict.py").write_text(PREDICT)
    (live.proj / "rows.jsonl").write_text('{"id": 0}\n')
    jid = _job_id(_call(c, "job_command", view=NO_GRAPH, title="classifier", command="python3 predict.py",
                        inputs=["rows.jsonl", "org/some-dataset"], parent="org/base-model"))
    job = _wait(c, jid)
    assert job["state"] == "succeeded", job
    st = _status(c, jid)
    out = Path(st["outputs"])
    assert (out / "predictions.jsonl").is_file()
    assert st["predictions"] == {"path": str(out / "predictions.jsonl"), "rows": 4, "ids": 4, "ok": True,
                                 "problems": []}
    lin = st["lineage"]
    assert lin["inputs"][0]["path"].endswith("rows.jsonl") and len(lin["inputs"][0]["sha256"]) == 16
    assert lin["inputs"][1] == {"id": "org/some-dataset"}
    assert lin["parent_checkpoint"] == "org/base-model" and lin["code"]["fingerprint"]
    assert lin["output_checkpoint"] == str(out) and lin["eval_ids"] == []


def test_the_predictions_check_says_what_is_wrong_and_never_scores(tmp_path):
    p = tmp_path / "predictions.jsonl"
    assert mj.check_predictions(p) is None
    p.write_text('{"id": 1, "prediction": "a"}\n{"id": 1, "prediction": "b"}\nnot json\n{"prediction": 3}\n')
    r = mj.check_predictions(p)
    assert not r["ok"] and r["rows"] == 4
    assert r["problems"] == ["line 2 repeats id 1", "line 3 is not JSON", "line 4 has no id or no answer"]
    assert "not in the fixed format" in mj.predictions_line(r)
    assert "score" not in json.dumps(r)


def test_an_eval_is_added_to_a_jobs_lineage(tmp_path):
    from types import SimpleNamespace

    rec = {"lineage": {"eval_ids": []}}
    store = SimpleNamespace(get=lambda kind, i: rec, update=lambda kind, i, patch: rec.update(patch))
    project = SimpleNamespace(store=store)
    mj.add_eval(project, "job_1", "eval_9")
    mj.add_eval(project, "job_1", "eval_9")
    assert rec["lineage"]["eval_ids"] == ["eval_9"]


def test_sealed_inputs_are_refused(live):
    c = live.client(live.proj)
    r = _call(c, "job_command", view=NO_GRAPH, title="x", command="true", inputs=[".opentrain/heldout/t1"])
    assert r["is_error"] and "sealed" in r["output"]
    r = _call(c, "job_command", view=NO_GRAPH, title="x", command="true", inputs=["./missing.jsonl"])
    assert r["is_error"] and "no such file" in r["output"]


@pytest.fixture
def fake_modal(tmp_path, monkeypatch):
    pkg = tmp_path / "fakemods" / "modal"
    pkg.mkdir(parents=True)
    (pkg / "__init__.py").write_text(FAKE_MODAL)
    (pkg / "__main__.py").write_text(FAKE_MAIN)
    monkeypatch.setenv("PYTHONPATH", str(pkg.parent))
    monkeypatch.setenv("FAKE_MODAL_ROOT", str(tmp_path / "container"))
    from opentrain.kernel.tools import data, train  # data keeps its own _plan_step: imported before it is patched
    from opentrain.recipes import backends
    from opentrain.recipes.backends import modal_backend
    from opentrain.serve import gpus

    monkeypatch.setattr(backends, "missing_modules", lambda *n: [])
    monkeypatch.setattr(modal_backend, "configured", lambda: (True, "test"))
    monkeypatch.setattr(gpus, "_modal_apps", lambda *a, **k: None)
    monkeypatch.setattr(train, "_plan_step", lambda *a, **k: "")  # the plan rule has its own tests
    assert data._plan_step is not train._plan_step
    from opentrain.kernel import remote

    # Modal's side, here: the spawned call has returned, and the volume is the stand-in container's folder
    root = tmp_path / "container" / "vol"
    monkeypatch.setattr(remote, "call_state", lambda fc: remote.Seen("stopped", said=f"call {fc} returned"))

    def vol_list(path):
        base = root / path
        return [(str(p.relative_to(root)), p.stat().st_size if p.is_file() else 0, p.is_dir())
                for p in sorted(base.rglob("*"))] if base.exists() else []

    monkeypatch.setattr(mj, "_vol_list", vol_list)
    monkeypatch.setattr(mj, "_vol_read", lambda path: (root / path).read_bytes())
    return tmp_path / "container"


def test_an_entry_point_runs_on_modal_in_the_image_it_names_with_its_outputs_brought_back(live, fake_modal):
    c = live.client(live.proj)
    work = live.proj / "ce"
    work.mkdir()
    (work / "predict.py").write_text(PREDICT)
    data = live.proj.parent / "pairs.jsonl"  # outside the shipped folder: mounted under /root/inputs
    data.write_text('{"q": "a"}\n')
    r = _call(c, "job_command", view=NO_GRAPH, title="cross-encoder pilot", command="python3 predict.py", workdir="ce",
              gpu="L40S", pip=["sentence-transformers==5.1.0"], expected_minutes=10, inputs=[str(data)])
    jid = _job_id(r)
    assert "$OT_OUT" in r["output"] and "/vol/jobs/" in r["output"]
    job = _wait(c, jid)
    assert job["state"] == "succeeded", (job, _call(c, "job_logs", job_id=jid)["output"])
    st = _status(c, jid)
    out = Path(st["outputs"])
    app = (out / "modal_job.py").read_text()
    spec = json.loads(json.loads(app.split("S = json.loads(", 1)[1].split(")\n", 1)[0]))
    assert spec["gpu"] == "L40S" and spec["pip"] == ["sentence-transformers==5.1.0"]
    assert spec["entry"] == "python3 predict.py" and spec["mounts"] == [[str(data.resolve()), "/root/inputs/pairs.jsonl"]]
    assert spec["timeout"] == 3600 and "VLLM_USE_FLASHINFER_SAMPLER" in spec["env"]
    assert ".opentrain" in spec["ignore"]
    # small files came back; weights stayed on the volume
    assert st["predictions"]["ok"] and st["predictions"]["path"] == str(out / "predictions.jsonl")
    assert not (out / "model").exists()
    listing = json.loads((out / "remote_files.json").read_text())
    assert ["model/weights.bin", 1] in listing["files"]
    lin = st["lineage"]
    assert lin["environment"]["gpu"] == "L40S" and lin["output_checkpoint"].startswith("/vol/jobs/")
    assert st["estimate_usd"] == pytest.approx(0.36, abs=0.01)  # its GPU's price times expected_minutes
    logs = _call(c, "job_logs", job_id=jid)["output"]
    assert "gpu L40S" in logs


def test_a_modal_entry_point_is_refused_for_an_unknown_gpu_or_without_an_entry(live, fake_modal):
    c = live.client(live.proj)
    r = _call(c, "job_command", view=NO_GRAPH, title="x", command="python3 x.py", gpu="RTX9090", expected_minutes=5)
    assert r["is_error"] and "no Modal GPU" in r["output"]
    r = _call(c, "job_command", view=NO_GRAPH, title="x", attach_pid=1, gpu="L4")
    assert r["is_error"] and "entry point" in r["output"]


def test_two_jobs_run_at_once_and_each_end_is_pushed_to_the_chat(live, monkeypatch, tmp_path):
    from opentrain.kernel import jobs as jobs_mod

    told: list[str] = []
    real = jobs_mod.Jobs._notify

    def notify(self, job_id, summary):
        told.append(job_id)
        return real(self, job_id, summary)

    monkeypatch.setattr(jobs_mod.Jobs, "_notify", notify)
    c = live.client(live.proj)
    # each ends only once the other has begun: side by side, however slow the machine is
    meet = "touch {0}; for i in $(seq 300); do [ -e {1} ] && exit 0; sleep 0.1; done; exit 1"
    here, there = tmp_path / "a-began", tmp_path / "b-began"
    a = _job_id(_call(c, "job_command", view=NO_GRAPH, title="pilot a", command=meet.format(here, there)))
    b = _job_id(_call(c, "job_command", view=NO_GRAPH, title="pilot b", command=meet.format(there, here)))
    assert _wait(c, a)["state"] == "succeeded" and _wait(c, b)["state"] == "succeeded"
    for _ in range(50):
        if {a, b} <= set(told):
            break
        time.sleep(0.1)
    assert {a, b} <= set(told)
