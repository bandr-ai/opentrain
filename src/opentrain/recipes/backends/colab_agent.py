"""What OpenTrain runs inside a Google Colab session: install, train with ``gpu_train``, pack the adapter.

Standard library only. ``colab_backend`` uploads it with the trainer, the rows and ``colab.json`` into one folder on
the VM, then runs cells in the session's kernel (``colab exec``):

* ``start(folder)`` starts ``python colab_agent.py <folder>`` as a process of its own, once.
* ``follow(folder, me, after)`` prints that process's events until it ends, each on a line of its own:
  ``@ot <number> <json>``. Colab keeps a VM while its kernel is busy, so the cell lasts as long as the run does. The
  numbers let a client that lost its connection go on where it stopped: it writes its own id to ``follower`` (the
  files API answers while the kernel is busy), which ends the old cell, and follows from the last number it saw.

The process writes ``events.jsonl``. After the trainer it packs the adapter into ``adapter.tar.gz`` parts with their
checksums and says ``packed``. If nobody has stopped the session ``leave_after_s`` after that, or after the last part
collected (the client writes ``lease``), it releases the VM itself.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import sys
import tarfile
import time

MARK = "@ot"
PART = 24 * 1024 * 1024
BEAT_S = 20


def _write(folder: str, ev: dict) -> None:
    with open(os.path.join(folder, "events.jsonl"), "a") as f:
        f.write(json.dumps(ev) + "\n")


def start(folder: str) -> None:
    """Start the run, once: a second call (the client was not sure the first arrived) does nothing."""
    try:
        os.close(os.open(os.path.join(folder, "started"), os.O_CREAT | os.O_EXCL))
    except FileExistsError:
        return
    open(os.path.join(folder, "events.jsonl"), "a").close()
    with open(os.path.join(folder, "agent.log"), "a") as log:
        p = subprocess.Popen([sys.executable, os.path.join(folder, "colab_agent.py"), folder], cwd=folder,
                             stdin=subprocess.DEVNULL, stdout=log, stderr=log, start_new_session=True)
    with open(os.path.join(folder, "pid"), "w") as f:
        f.write(str(p.pid))


def _running(folder: str) -> bool:
    try:
        pid = int(open(os.path.join(folder, "pid")).read())
    except (OSError, ValueError):
        return False
    try:  # the kernel is its parent: a finished process stays a zombie until it is waited for
        if os.waitpid(pid, os.WNOHANG)[0] == pid:
            return False
    except (ChildProcessError, OSError):
        pass
    try:
        os.kill(pid, 0)
    except OSError:
        return False
    return True


def _follower(folder: str) -> str:
    try:
        return open(os.path.join(folder, "follower")).read().strip()
    except OSError:
        return ""


def follow(folder: str, me: str, after: int = 0) -> None:
    """Print the events past number ``after`` until the run is over or another client follows it."""
    n, beat = 0, time.time()
    with open(os.path.join(folder, "events.jsonl")) as f:
        rest = ""
        while True:
            up = _running(folder)  # read before the file: what a process wrote before it ended is then in it
            rest += f.read()
            *lines, rest = rest.split("\n")
            for line in lines:
                n += 1
                if n > after:
                    print(MARK, n, line, flush=True)
                    beat = time.time()
                if json.loads(line).get("event") in ("packed", "error"):
                    return
            if not up:
                try:
                    tail = open(os.path.join(folder, "agent.log")).read()[-2000:]
                except OSError:
                    tail = ""
                print(MARK, n + 1, json.dumps({"event": "error", "error": "the run's process on the Colab VM is gone",
                                               "trace": tail}), flush=True)
                return
            if _follower(folder) not in ("", me):
                return
            if time.time() - beat > BEAT_S:  # a silent line tells the client the connection still works
                print(MARK, "alive", flush=True)
                beat = time.time()
            time.sleep(1)


def _install(job: dict, folder: str) -> str:
    """The Python that trains: this one with the pinned packages added, or, for a job that samples with vLLM, one of
    its own (vLLM pins its torch, which is not the one Colab ships)."""
    pins = job["packages"]
    if job.get("venv"):
        env = os.path.join(folder, "env")
        py = os.path.join(env, "bin", "python")
        cmds = [["uv", "venv", "-q", "--python", "3.12", env], ["uv", "pip", "install", "-q", "--python", py, *pins]]
        if not shutil.which("uv"):
            cmds.insert(0, [sys.executable, "-m", "pip", "install", "-q", "uv"])
    else:
        py = sys.executable
        cmds = [[py, "-m", "pip", "install", "-q", *pins]] if pins else []
    for cmd in cmds:
        p = subprocess.run(cmd, capture_output=True, text=True, stdin=subprocess.DEVNULL)
        if p.returncode:
            raise RuntimeError(f"could not install the training packages: {(p.stderr or p.stdout).strip()[-1500:]}")
    return py


def _gpu() -> str:
    try:
        p = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"],
                           capture_output=True, text=True, timeout=30)
        return p.stdout.strip().splitlines()[0] if p.returncode == 0 and p.stdout.strip() else ""
    except (OSError, subprocess.TimeoutExpired):
        return ""


def pack(src: str, folder: str) -> dict:
    """``src`` as ``adapter.tar.gz`` in parts small enough for one request each. Resumable saves stay behind."""
    whole = os.path.join(folder, "adapter.tar.gz")
    with tarfile.open(whole, "w:gz", compresslevel=1) as t:  # weights hardly compress: do not spend minutes on it
        for name in sorted(os.listdir(src)):
            if name != "checkpoints":
                t.add(os.path.join(src, name), arcname=name)
    parts = []
    with open(whole, "rb") as f:
        while chunk := f.read(PART):
            name = f"adapter.tar.gz.{len(parts):04d}"
            with open(os.path.join(folder, name), "wb") as out:
                out.write(chunk)
            parts.append({"name": name, "sha256": hashlib.sha256(chunk).hexdigest(), "bytes": len(chunk)})
    os.remove(whole)
    return {"event": "packed", "parts": parts}


def _train(folder: str, job: dict) -> None:
    t0 = time.time()
    gpu = _gpu()
    if not gpu and job.get("needs_gpu", True):
        raise RuntimeError("this Colab session has no GPU")
    _write(folder, {"event": "log", "note": f"Colab gave {gpu or 'no GPU'}; installing the training packages"})
    py = _install(job, folder)
    out = os.path.join(folder, "adapter")
    env = {**os.environ, **job.get("env", {}), "VLLM_ENABLE_V1_MULTIPROCESSING": "0",
           "OT_TIME_CAP_S": str(max(60, int(job["seconds_left"] - (time.time() - t0))))}
    # the notebook's own plotting backend is for its kernel: a plain process cannot load it
    env.pop("MPLBACKEND", None)
    proc = subprocess.Popen([py, os.path.join(folder, "gpu_train.py"), os.path.join(folder, "job.json"), out],
                            cwd=folder, env=env, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, text=True, errors="replace")
    tail: list[str] = []
    last = ""
    for line in proc.stdout:
        line = line.rstrip("\n")
        try:
            ev = json.loads(line)
            if not isinstance(ev, dict) or "event" not in ev:
                raise ValueError
        except ValueError:
            tail = (tail + [line[-2000:]])[-40:]
            continue
        last = ev["event"]
        if last == "error":
            ev["trace"] = "\n".join(tail)
        _write(folder, ev)
    code = proc.wait()
    if last == "error":
        return
    if last != "done":
        raise RuntimeError(f"trainer exited with {code}\n" + "\n".join(tail))
    _write(folder, pack(out, folder))


def release() -> None:
    """Give the VM back, as ``google.colab.runtime.unassign`` does (that one also talks to a notebook page)."""
    import urllib.request

    if addr := os.environ.get("TBE_RUNTIME_ADDR"):
        urllib.request.urlopen(urllib.request.Request(f"http://{addr}/unassign", method="POST"), timeout=30)  # noqa: S310


def main(folder: str) -> int:
    path = os.path.join(folder, "colab.json")
    with open(path) as f:
        job = json.load(f)
    os.remove(path)  # it can carry a Hugging Face token: read once, not left on the VM
    try:
        _train(folder, job)
    except Exception as e:  # noqa: BLE001 - every failure must reach the client as an event
        _write(folder, {"event": "error", "error": f"{type(e).__name__}: {e}"})
    wait, since = float(job.get("leave_after_s") or 3600), time.time()
    while time.time() - since < wait:
        time.sleep(min(30.0, wait))
        try:
            since = max(since, os.path.getmtime(os.path.join(folder, "lease")))
        except OSError:
            pass
    release()
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1]))
