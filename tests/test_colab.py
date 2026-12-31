"""Google Colab as a trainer, without the network: a ``colab`` command that prints what Google's 0.8.1 prints, and
runs its cells on this machine."""

import json
import os
import sys
import tarfile
import time
from pathlib import Path

import pytest

from opentrain.kernel.plugs import TrainSpec
from opentrain.recipes.backends import JobStore, caps, check, colab_agent, get_backend
from opentrain.recipes.backends import colab_backend as cb
from opentrain.serve import gpus

CLI = '''#!{python}
import json, os, shutil, subprocess, sys
home = {home!r}
state = os.path.join(home, "sessions.json")
have = json.load(open(state)) if os.path.exists(state) else {{}}
def save(): json.dump(have, open(state, "w"))
def here(p): return home + p
args = sys.argv[1:]
config = args[1] if args[0] == "--config" else None
if config: args = args[2:]
open(os.path.join(home, "calls"), "a").write(" ".join(args) + "\\n")
cmd, opt = args[0], dict(zip(args[1:], args[2:]))
if os.path.exists(os.path.join(home, "signed-out")):
    print("\\nTo authorize colab-cli, visit this URL in any browser:\\n", file=sys.stderr)
    print("Aborted.", file=sys.stderr); sys.exit(1)
name = opt.get("-s")
fault = os.path.join(home, "fault")  # one failure, once: what the test wrote
fault = open(fault).read() if os.path.exists(fault) else ""
def once(what):
    if fault != what: return False
    os.remove(os.path.join(home, "fault")); return True
if config and name in json.load(open(config)):  # reached by a record of the run's own
    name = next(n for n, s in have.items() if s["endpoint"] == json.load(open(config))[name]["endpoint"])
if cmd == "sessions":
    if not have: print("[colab] No active sessions found on server.")
    for n, s in have.items():
        print(f"[{{n}}] {{s['endpoint']}} | Hardware: {{s['gpu']}} | Shape: Standard | Variant: GPU")
elif cmd == "usage":
    rate = sum(s["rate"] for s in have.values())
    print(f"Current balance: 100.00 compute units\\nUsage rate: {{rate:.2f}}/hr\\nActive assignments: {{len(have)}}")
elif cmd == "new":
    print(f"[colab] Creating session '{{name}}'...")
    if opt["--gpu"] != "T4":
        print(f"[colab] Backend rejected accelerator '{{opt['--gpu']}}'. You may not have quota or entitlement for this "
              "accelerator on your account. Try a different one (e.g. --gpu T4) or omit --gpu/--tpu for a CPU runtime.",
              file=sys.stderr); sys.exit(1)
    slow = once("slow new")
    lost = slow or once("lost new")
    have["?" if lost else name] = {{"endpoint": "gpu-t4-s-abc", "gpu": "T4", "rate": 2.0}}; save()
    if slow:
        import time; time.sleep(60)
    if lost:
        print("[colab] Allocation request for T4 timed out. Run `colab sessions` to check if an assignment succeeded on "
              "the server, or set COLAB_CLI_REQUEST_TIMEOUT to allow a longer wait.", file=sys.stderr); sys.exit(1)
    print("[colab] Session READY.")
elif cmd == "stop":
    hit = next((n for n, s in have.items() if name in (n, s["endpoint"])), None)
    if not hit: print(f"[colab] Session '{{name}}' not found.", file=sys.stderr); sys.exit(1)
    del have[hit]; save()
    print(f"[colab] Stopping session '{{name}}'...\\n[colab] Session terminated.")
elif name not in have:
    print(f"[colab] Session '{{name}}' not found.", file=sys.stderr if cmd == "status" else sys.stdout); sys.exit(1)
elif cmd == "status":
    print(f"[{{name}}] gpu-t4-s-abc | Hardware: T4 | Shape: Standard | Variant: GPU | Status: BUSY")
elif cmd == "upload":
    shutil.copy(args[3], here(args[4])); print(f"[colab] Uploaded '{{args[3]}}' to '{{args[4]}}'")
elif cmd == "download" and once("lost download"):
    print("[colab] Download failed: Connection aborted."); sys.exit(1)
elif cmd == "exec" and "follow(" in open(opt["-f"]).read() and once("forgotten"):  # a passing 404: the name is dropped
    have["?"] = have.pop(name); save()
    print(f"[colab] Session '{{name}}' appears to be lost (404/401). Cleaning up."); sys.exit(1)
elif cmd == "download":
    shutil.copy(here(args[3]), args[4]); print(f"[colab] Downloaded '{{args[3]}}' to '{{args[4]}}'")
elif cmd == "exec":
    code = open(opt["-f"]).read().replace("/content", here("/content"))
    drop = os.path.join(home, "drop")
    if "follow(" in code and os.path.exists(drop):  # the connection drops after the first event
        os.remove(drop)
        p = subprocess.Popen([sys.executable, "-c", code], stdout=subprocess.PIPE, text=True)
        print(p.stdout.readline(), end="", flush=True)
        print("RuntimeError: Connection was lost.", file=sys.stderr); sys.exit(1)
    sys.exit(subprocess.run([sys.executable, "-c", code]).returncode)
'''

TRAINER = '''
import json, os, sys, time
job = json.load(open(sys.argv[1])); out = sys.argv[2]
say = lambda **e: print(json.dumps(e), flush=True)
print("a library's chatter")
say(event="started", gpu="Tesla T4", versions={"torch": "2"}, memory_gb=15)
if job["spec"]["extra"].get("fail"):
    print("CUDA out of memory", flush=True); say(event="error", error="OutOfMemoryError: no memory"); sys.exit(1)
if job["spec"]["extra"].get("die"):
    print("Killed", flush=True); os._exit(9)
for i in (1, 2, 3):
    time.sleep(float(job["spec"]["extra"].get("pace", 0)))
    say(event="step", step=i, total=3, loss=1.0 / i, seconds=i, tokens=10 * i)
os.makedirs(out + "/checkpoints")
open(out + "/checkpoints/big", "w").write("x")
json.dump({"r": 8, "rows": len(job["rows"]), "cap": float(os.environ["OT_TIME_CAP_S"]), "hf": os.environ.get("HF_TOKEN")},
          open(out + "/adapter_config.json", "w"))
say(event="done", adapter=out, step=3, total=3)
'''


@pytest.fixture
def account(tmp_path, monkeypatch):
    """A signed-in ``colab`` with 100 units, that gives a T4 and nothing bigger; its VM's files are in a folder."""
    home = tmp_path / "google"
    (home / "content").mkdir(parents=True)
    exe = home / "colab"
    exe.write_text(CLI.format(python=sys.executable, home=str(home)))
    exe.chmod(0o755)
    monkeypatch.setenv("OPENTRAIN_COLAB_CLI", str(exe))
    monkeypatch.setenv("OPENTRAIN_GPUS_FILE", str(tmp_path / "gpus.json"))
    monkeypatch.setattr(cb, "_seen", {})
    real = cb.bundle

    def bundle(jid, spec, rows, gpu, left):
        """The real upload, with a stand-in for the trainer and nothing to install."""
        import io

        src, buf = tarfile.open(fileobj=io.BytesIO(real(jid, spec, rows, gpu, left))), io.BytesIO()
        with tarfile.open(fileobj=buf, mode="w:gz") as t:
            for m in src.getmembers():
                raw = src.extractfile(m).read()
                if m.name == "gpu_train.py":
                    raw = TRAINER.encode()
                if m.name == "colab.json":
                    raw = json.dumps({**json.loads(raw), "packages": [], "venv": False, "needs_gpu": False,
                                      "leave_after_s": 0.01}).encode()
                m.size = len(raw)
                t.addfile(m, io.BytesIO(raw))
        return buf.getvalue()

    monkeypatch.setattr(cb, "bundle", bundle)
    monkeypatch.setattr("opentrain.recipes.backends.adapter_names.align", lambda *a, **k: {"ok": True, "note": "layers match"})
    monkeypatch.setattr(cb.time, "sleep", lambda s, real=time.sleep: real(min(s, 0.05)))
    return home


def job(tmp_path, gpu=None, **extra):
    data = tmp_path / "t.jsonl"
    data.write_text("\n".join(json.dumps({"messages": [{"role": "user", "content": "q"},
                                                       {"role": "assistant", "content": "a"}]}) for _ in range(4)))
    store = JobStore(tmp_path / ".opentrain")
    spec = TrainSpec(base_model="Qwen/Qwen3-1.7B", data=data, extra=extra)
    return store, store.new("colab", spec, state="running", pid=os.getpid(), gpu=gpu or ["T4"])


def open_sessions(home):
    p = home / "sessions.json"
    return json.loads(p.read_text()) if p.exists() else {}


def test_a_run_trains_downloads_its_adapter_and_stops_the_session(account, tmp_path, monkeypatch):
    monkeypatch.setenv("HF_TOKEN", "hf_secret")
    store, j = job(tmp_path, gpu=["H100", "T4"])
    cb.run(store, j)
    got, log = store.load(j["job_id"]), "\n".join(store.logs(j["job_id"]))
    assert got["state"] == "succeeded" and got["progress"] == 1.0
    adapter = Path(got["checkpoint"])
    cfg = json.loads((adapter / "adapter_config.json").read_text())
    assert cfg["rows"] == 4 and cfg["hf"] == "hf_secret" and 3600 < cfg["cap"] <= 12 * 3600
    assert not (adapter / "checkpoints").exists()  # resumable saves stay behind
    assert "no H100: [colab] Backend rejected accelerator 'H100'" in log and "step 3/3" in log
    assert "2 compute units an hour (as Colab reports it)" in log
    assert got["runtime"]["device"] == "Tesla T4" and got["runtime"]["clock"]["last"][1] == 3
    assert not open_sessions(account) and got["release"]["state"] == "released" and not gpus.registry()
    assert "hf_secret" not in log and "hf_secret" not in (account / "calls").read_text()
    assert not list((account / "content").glob("*/colab.json"))


def test_a_dropped_connection_goes_on_where_it_stopped(account, tmp_path):
    (account / "drop").touch()
    store, j = job(tmp_path, pace=0.3)
    cb.run(store, j)
    log = store.logs(j["job_id"])
    assert store.load(j["job_id"])["state"] == "succeeded"
    assert any("lost the connection to Colab (RuntimeError: Connection was lost.)" in ln for ln in log)
    assert [sum(f"step {i}/3" in ln for ln in log) for i in (1, 2, 3)] == [1, 1, 1]  # each event once


@pytest.mark.parametrize("how,why", [("fail", "OutOfMemoryError: no memory"), ("die", "trainer exited with")])
def test_a_failed_run_says_why_and_stops_the_session(account, tmp_path, how, why):
    store, j = job(tmp_path, **{how: True})
    with pytest.raises(RuntimeError, match=why):
        cb.run(store, j)
    assert not open_sessions(account)
    assert store.load(j["job_id"])["release"]["state"] == "released"
    if how == "fail":
        assert any("CUDA out of memory" in ln for ln in store.logs(j["job_id"]))


def test_a_cancel_stops_the_session(account, tmp_path):
    import threading

    store, j = job(tmp_path, pace=5)
    threading.Timer(1.5, lambda: store.request_cancel(j["job_id"])).start()
    cb.run(store, j)
    assert store.load(j["job_id"])["state"] == "cancelled" and not open_sessions(account)


def test_a_session_colab_ended_is_not_waited_for(account, tmp_path):
    (account / "sessions.json").write_text("{}")
    with pytest.raises(cb.ColabError, match="Colab ended the session"):
        list(cb.follow("opentrain-x", "/content/x", tmp_path, endpoint="e", cancelled=lambda: False, log=lambda s: None))


def test_a_start_colab_did_not_confirm_is_said_and_never_called_released(account, tmp_path, monkeypatch):
    monkeypatch.setattr(gpus, "_modal_apps", lambda *a: None)
    monkeypatch.setattr(gpus, "_runpod_pods", lambda: None)
    monkeypatch.setattr(gpus, "_processes", lambda: [])
    (account / "fault").write_text("lost new")
    store, j = job(tmp_path, gpu=["T4", "T4"])
    with pytest.raises(cb.ColabError, match="did not say whether it opened a session"):
        cb.run(store, j)
    assert (account / "calls").read_text().count("new -s") == 1  # not asked again: that could open a second
    rel = store.load(j["job_id"])["release"]
    assert rel["state"] == "failed" and "colab stop -s gpu-t4-s-abc" in rel["evidence"]
    assert list(open_sessions(account)) == ["?"]  # it may be the person's notebook: said, not stopped
    store.update(j["job_id"], state="failed")
    gpus.reconcile()
    items, _ = gpus.inventory()
    assert [i.state for i in items] == ["unknown"] and "gpu-t4-s-abc" in items[0].detail
    (account / "sessions.json").write_text("{}")  # the person stopped it
    gpus.reconcile()
    assert not gpus.registry() and store.load(j["job_id"])["release"]["state"] == "released"


def test_a_worker_stopped_while_colab_answers_says_what_may_be_left(account, tmp_path):
    import signal
    import subprocess

    (account / "fault").write_text("slow new")
    store, j = job(tmp_path)
    w = subprocess.Popen([sys.executable, "-m", "opentrain.recipes.backends.colab_backend", str(store.path(j["job_id"]))],
                         stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True)
    end = time.time() + 40
    while not open_sessions(account) and time.time() < end:
        time.sleep(0.05)
    assert list(open_sessions(account)) == ["?"]  # Google opened it; the worker has not heard
    w.send_signal(signal.SIGTERM)
    assert w.wait(40) == 143
    got = store.load(j["job_id"])
    assert got["state"] == "cancelled" and got["release"]["state"] == "failed"
    assert "colab stop -s gpu-t4-s-abc" in got["release"]["evidence"] and gpus.registry()


def test_a_session_the_command_line_forgot_is_reached_again(account, tmp_path, monkeypatch):
    (account / "fault").write_text("forgotten")
    monkeypatch.setattr(cb, "saved_session", lambda name: {"name": name, "endpoint": "gpu-t4-s-abc", "token": "t"})
    store, j = job(tmp_path)
    cb.run(store, j)
    assert store.load(j["job_id"])["state"] == "succeeded" and not open_sessions(account) and not cb._restored


def test_a_download_that_drops_is_tried_again(account, tmp_path):
    (account / "fault").write_text("lost download")
    store, j = job(tmp_path)
    cb.run(store, j)
    assert store.load(j["job_id"])["state"] == "succeeded"
    assert any("Connection aborted" in ln and "trying again" in ln for ln in store.logs(j["job_id"]))


def test_a_session_named_by_the_person_is_not_ours():
    items = gpus._colab_items([{"name": "opentrain-notes", "endpoint": "e", "gpu": "T4"}], {})
    assert items == []


def test_every_refusal_is_said(account):
    with pytest.raises(cb.ColabError, match="H100: .*quota.*; G4: "):
        cb.open_session("opentrain-x", ["H100", "G4"], log=lambda s: None)


def test_available_says_what_is_missing(account, tmp_path, monkeypatch):
    backend = get_backend("colab", tmp_path)
    assert backend.available()[0]
    monkeypatch.setattr(cb, "_seen", {})
    (account / "signed-out").touch()
    ok, why = backend.available()
    assert not ok and "sign in to Google" in why and "colab sessions" in why
    monkeypatch.setenv("OPENTRAIN_COLAB_CLI", "/nonexistent/colab")
    ok, why = backend.available()
    assert not ok and cb.INSTALL in why


def test_the_dead_workers_session_is_stopped_and_the_persons_notebook_is_not(account, tmp_path, monkeypatch):
    monkeypatch.setattr(gpus, "_modal_apps", lambda *a: None)
    monkeypatch.setattr(gpus, "_runpod_pods", lambda: None)
    monkeypatch.setattr(gpus, "_processes", lambda: [])
    store, j = job(tmp_path)
    name = f"opentrain-{j['job_id']}"
    (account / "sessions.json").write_text(json.dumps({
        name: {"endpoint": "e1", "gpu": "T4", "rate": 2.0}, "?": {"endpoint": "e2", "gpu": "A100", "rate": 7.0}}))
    gpus.remember("colab", "training", name, name=name, job_id=j["job_id"], state_dir=str(store.root.parent), endpoint="e1")
    items, _ = gpus.inventory()
    assert [i.id for i in items] == [name] and not items[0].orphan  # its worker (this test) is alive
    store.update(j["job_id"], pid=999999, colab_session=name, colab_endpoint="e1")
    assert store.status(j["job_id"]).state == "failed"
    assert list(open_sessions(account)) == ["?"]
    assert store.load(j["job_id"])["release"]["state"] == "released" and not gpus.registry()


def test_a_session_is_found_by_its_endpoint_when_its_name_is_lost(account):
    (account / "sessions.json").write_text(json.dumps({"?": {"endpoint": "e1", "gpu": "T4", "rate": 2.0}}))
    assert cb.stop_session("opentrain-x", "e1") == (True, "Colab session opentrain-x stopped")
    assert cb.stop_session("opentrain-x", "e1") == (True, "Colab session opentrain-x is gone")


def test_a_stop_that_could_not_be_asked_is_not_a_release(account, monkeypatch):
    (account / "signed-out").touch()
    ok, msg = cb.stop_session("opentrain-x")
    assert not ok and "sign in to Google" in msg


def test_the_quote_says_units_and_the_gpus_colab_has(account, tmp_path):
    store, j = job(tmp_path)
    data = tmp_path / "t.jsonl"
    q = get_backend("colab", tmp_path).quote(TrainSpec(base_model="Qwen/Qwen3-1.7B", data=data))
    assert set(q["gpus"]) <= set(cb.GPUS) and q["gpus"][0] == "H100"
    assert q["colab_units"] > 0 and "compute units" in q["note"]
    assert q["usd"] == pytest.approx(q["colab_units"] * cb.USD_PER_UNIT, abs=0.02)
    with pytest.raises(ValueError, match="Colab has no L40S"):
        get_backend("colab", tmp_path).quote(TrainSpec(base_model="Qwen/Qwen3-1.7B", data=data, extra={"gpu": ["L40S"]}))


def test_a_run_that_samples_brings_vllm_except_on_a_t4(tmp_path):
    import io

    def sent(gpu, method="rl"):
        spec = TrainSpec(base_model="Qwen/Qwen3-1.7B", data=tmp_path / "x", method=method)
        t = tarfile.open(fileobj=io.BytesIO(cb.bundle("j", spec, [], gpu, 60)))
        return [json.loads(t.extractfile(n).read()) for n in ("colab.json", "job.json")]

    colab, spec = sent("L4")
    assert colab["venv"] and any(p.startswith("vllm==") for p in colab["packages"]) and "no_vllm" not in spec["spec"]["extra"]
    colab, spec = sent("T4")
    assert not colab["venv"] and spec["spec"]["extra"]["no_vllm"] is True
    assert not sent("L4", "sft")[0]["venv"]


def test_what_colab_cannot_do_is_refused_before_it_starts(tmp_path):
    spec = TrainSpec(base_model="Qwen/Qwen3-1.7B", data=tmp_path / "x", extra={"resume_from": "colab-1"})
    with pytest.raises(ValueError, match="cannot resume"):
        check("colab", spec)
    assert caps.cap_seconds("colab", "sft") == 12 * 3600


def test_the_meter_reads_only_this_sessions_rate_and_stops_before_the_units_run_out(monkeypatch):
    seen = iter([{"balance": 10.0, "rate": 7.0}])
    monkeypatch.setattr(cb, "usage", lambda: next(seen))
    m = cb.Meter("T4", {"balance": 10.0, "rate": 5.0})  # another notebook was using 5 an hour already
    assert m.rate == 2.0 and m.reported
    assert m.seconds_left() == pytest.approx(10 / 7 * 3600 * 0.95, abs=5)  # both use the balance


def test_the_adapter_travels_in_checked_parts(tmp_path, monkeypatch):
    monkeypatch.setattr(colab_agent, "PART", 1000)
    src = tmp_path / "adapter"
    src.mkdir()
    (src / "adapter_config.json").write_text("{}")
    (src / "adapter_model.safetensors").write_bytes(os.urandom(5000))
    parts = colab_agent.pack(str(src), str(tmp_path))["parts"]
    assert len(parts) > 4
    asked = []

    def colab(cmd, _s, _n, remote, local, timeout=0):
        if cmd == "upload":  # the lease that keeps the VM waiting
            return 0, ""
        asked.append(remote)
        raw = (tmp_path / Path(remote).name).read_bytes()
        Path(local).write_bytes(raw[:10] if len(asked) == 1 else raw)  # the first one arrives cut short
        return 0, ""

    monkeypatch.setattr(cb, "colab", colab)
    monkeypatch.setattr(cb, "sessions", lambda: [{"name": "s", "endpoint": "e"}])
    monkeypatch.setattr(cb.time, "sleep", lambda s: None)
    (tmp_path / "tmp").mkdir()
    cb.fetch("s", "/content/x", parts, tmp_path / "got", tmp_path / "tmp")
    assert (tmp_path / "got" / "adapter_model.safetensors").read_bytes() == (src / "adapter_model.safetensors").read_bytes()
    assert len(asked) == len(parts) + 1
