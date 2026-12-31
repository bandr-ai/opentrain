"""Trainer backends and the job store they share.

A training job outlives the CLI call that launched it: ``opentrain train`` returns, and later
``opentrain job ps`` (a different process) must still answer. So every backend keeps its job state
in one place on disk, not in memory:

    .opentrain/jobs/<job_id>.json     the job: spec, state, progress, cost so far, checkpoint
    .opentrain/jobs/<job_id>.log      what the worker printed
    .opentrain/jobs/<job_id>.cancel   present once someone asked to cancel

Only the worker process writes the job file while it runs; anyone else asks it to stop by
creating the cancel flag, so there is never a second writer. When the worker dies without
reporting (machine slept, OOM kill), ``status`` notices the dead pid and says so instead of
showing "running" forever.

Backends are registered by name in ``BACKENDS``; each factory imports its module lazily so
listing backends never imports torch or the tinker SDK.
"""

from __future__ import annotations

import importlib.util
import json
import os
import subprocess
import sys
import uuid
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from opentrain import jsonl
from opentrain.kernel.plugs import JobStatus, TrainerBackend, TrainSpec

_DONE = ("succeeded", "failed", "cancelled")


def _now() -> str:
    return datetime.now(UTC).isoformat()


def missing_modules(*names: str) -> list[str]:
    """Which of these importable top-level packages are not installed (without importing them)."""
    out = []
    for n in names:
        try:
            found = importlib.util.find_spec(n) is not None
        except (ImportError, ValueError):
            found = False
        if not found:
            out.append(n)
    return out


def serving_key_for(env: str, key_id: str) -> str:
    """The key an OpenTrain serving endpoint requires: ``env`` if set, else generated once and kept in the auth
    store under ``key_id``; exported to ``env`` either way."""
    import secrets

    from opentrain.kernel import credentials

    key = os.environ.get(env) or credentials.get_or_create(key_id, lambda: "ot-" + secrets.token_urlsafe(24))
    os.environ[env] = key
    return key


@contextmanager
def answering_on(lock: Any, inflight: dict[str, int], cost_of: Callable[[float], float]) -> Iterator[Callable[[], float]]:
    """Count an answer in flight on a server (``inflight["n"]``, under ``lock``); yields a function giving this
    answer's share of the server's price: ``cost_of(seconds so far)`` over the answers in flight when it began."""
    import time

    with lock:
        inflight["n"] += 1
    t0 = time.time()
    peak = [inflight["n"]]
    try:
        yield lambda: round(cost_of(time.time() - t0) / max(1, peak[0]), 6)
    finally:
        with lock:
            inflight["n"] -= 1


def pid_alive(pid: int | None) -> bool:
    if not pid:
        return False
    try:  # a worker this process spawned and that exited stays a zombie (still "alive") until reaped
        os.waitpid(pid, os.WNOHANG)
    except (ChildProcessError, OSError):
        pass
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def is_agent_trace(row: dict[str, Any]) -> bool:
    """A row only a trace-capable SFT keeps whole: tool specs, tool calls or results, or several answers."""
    msgs = row.get("messages") or [*(row.get("prompt") or []), *(row.get("completion") or [])]
    return bool(row.get("tools") or any(m.get("tool_calls") or m.get("role") == "tool" for m in msgs)
                or sum(1 for m in msgs if m.get("role") == "assistant") > 1)


def whole_session(row: dict[str, Any]) -> bool:
    """A row only a loop that honours masks and windows long conversations trains as written: a whole session, or
    one with turns marked ``train: false`` (context, never a target)."""
    return (row.get("meta") or {}).get("kind") == "session" or any(
        m.get("train", True) is False for m in row.get("messages") or [])


def trains_whole_sessions(trainer: str, framework: str) -> bool:
    """Whether the loop honours ``train: false`` and splits a session longer than ``max_tokens`` into windows:
    Tinker's, Fireworks', and OpenTrain's own on a GPU (``gpu_train.trace_tokens``). Any other would train the masked turns and
    cut the session short."""
    return trainer in ("tinker", "fireworks", "fake") or (
        trainer in ("modal", "runpod", "colab") and framework == "own")


def check(trainer: str, spec: TrainSpec) -> None:
    """Refuse, before anything is priced or billed, a job the training loop on ``trainer`` would not run as
    asked: a method it does not have, or a recipe option it would not apply (``opentrain.recipes.frameworks``);
    a catalog model this trainer does not tune, or one its pinned vLLM cannot serve (``models.refusal``)."""
    from opentrain.recipes.frameworks import check as framework_check
    from opentrain.recipes.models import refusal

    why = refusal(spec.base_model, trainer)
    if why:
        raise ValueError(why)
    if trainer == "runpod" and (spec.extra or {}).get("resume_from"):
        raise ValueError("RunPod runs cannot resume: a run's saves are on its pod, which is deleted when the run "
                         "ends. Start the run again, or train on modal, which keeps saves on a volume")
    if trainer == "colab" and (spec.extra or {}).get("resume_from"):
        raise ValueError("Colab runs cannot resume: a run's saves are on its Colab machine, which goes away when the run "
                         "ends. Start the run again, or train on modal, which keeps saves on a volume")
    cap = framework_check(spec, trainer)
    if trainer == "tinker" and (spec.extra or {}).get("thinking") and spec.base_model.startswith("thinkingmachines/"):
        raise ValueError("Inkling trains and samples as tml-renderers renders it, with no thinking switch: leave "
                         "thinking out (set the dataset's inference.thinking off), or train another model")
    if trainer in ("modal", "runpod", "colab") and spec.method != "sft":
        from opentrain.recipes.backends.gpu_train import sampler_len, settings

        s = settings({"method": spec.method, "extra": spec.extra})
        limit = sampler_len({"max_tokens": spec.max_tokens}, s)
        if int(s.get("max_new_tokens") or 0) >= limit:
            raise ValueError(f"max_new_tokens {s['max_new_tokens']} leaves no room for a prompt in the sampler's "
                             f"{limit}-token context (max_tokens); raise max_tokens or lower max_new_tokens")
    if not trains_whole_sessions(trainer, cap.framework) and spec.method == "sft" and Path(spec.data).is_file():
        for line in jsonl.lines(Path(spec.data).read_text()):
            if not line.strip():
                continue
            row = json.loads(line)
            if not cap.traces and is_agent_trace(row):
                from opentrain.recipes.frameworks import NATIVE, everywhere

                there = sorted({c.trainer if c.framework == NATIVE.get(c.trainer) else f"{c.framework}@{c.trainer}"
                                for c in everywhere() if c.traces})
                raise ValueError(f"{cap.framework} on {trainer} cannot train coding agents: its SFT drops tool calls "
                                 f"and keeps one answer per example. Agent traces train on: {', '.join(there)}")
            if whole_session(row):
                raise ValueError(f"{cap.framework} on {trainer} cannot train whole sessions: it would train the turns "
                                 "marked train: false and cut sessions longer than max_tokens. Train them on modal, "
                                 "runpod or colab (OpenTrain's own loop) or tinker")


def spec_to_dict(spec: TrainSpec) -> dict[str, Any]:
    d = asdict(spec)
    d["data"] = str(spec.data)
    return d


def spec_from_dict(d: dict[str, Any]) -> TrainSpec:
    return TrainSpec(**{**d, "data": Path(d["data"])})


class JobStore:
    """The on-disk job folder. Safe to use from the CLI and from a detached worker at once."""

    def __init__(self, state: Path):
        self.root = Path(state) / "jobs"

    def path(self, job_id: str) -> Path:
        return self.root / f"{job_id}.json"

    def log_path(self, job_id: str) -> Path:
        return self.root / f"{job_id}.log"

    def cancel_path(self, job_id: str) -> Path:
        return self.root / f"{job_id}.cancel"

    def new(self, backend: str, spec: TrainSpec, **fields: Any) -> dict[str, Any]:
        stamp = datetime.now(UTC).strftime("%Y%m%d%H%M%S")
        job = {
            "job_id": f"{backend}-{stamp}-{uuid.uuid4().hex[:6]}",
            "backend": backend,
            "state": "queued",
            "spec": spec_to_dict(spec),
            "created_at": _now(),
            "updated_at": _now(),
            "pid": None,
            "progress": 0.0,
            "cost_usd": 0.0,
            "checkpoint": None,
            "detail": "",
            **fields,
        }
        if Path(spec.data).is_file():
            import hashlib

            with Path(spec.data).open("rb") as stream:
                job["data_hash"] = hashlib.file_digest(stream, "sha256").hexdigest()
        self.save(job)
        return job

    def save(self, job: dict[str, Any]) -> None:
        job["updated_at"] = _now()
        p = self.path(job["job_id"])
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_suffix(f".{os.getpid()}.tmp")
        tmp.write_text(json.dumps(job, indent=2, default=str))
        tmp.replace(p)

    def load(self, job_id: str) -> dict[str, Any]:
        p = self.path(job_id)
        if not p.exists():
            matches = [q for q in self.root.glob(f"{job_id}*.json")]
            if len(matches) != 1:
                raise KeyError(f"no single run matches {job_id!r}")
            p = matches[0]
        return json.loads(p.read_text())

    def update(self, job_id: str, **fields: Any) -> dict[str, Any]:
        """Load, change and save the job under its file's lock: the worker, the server's status check,
        reconcile and ``gpus --stop`` all write job files, and none may lose another's fields."""
        return self.update_with(job_id, lambda job: fields)

    def update_with(self, job_id: str, change: Callable[[dict[str, Any]], dict[str, Any]]) -> dict[str, Any]:
        """``change(job)`` returns the fields to set, read and written under the job file's lock."""
        from opentrain.serve.gpus import locked

        full = self.load(job_id)["job_id"]  # a prefix names the job too: lock its one real file
        with locked(self.path(full)):
            job = self.load(full)
            job.update(change(job))
            self.save(job)
            return job

    def jobs(self) -> list[dict[str, Any]]:
        out = [json.loads(p.read_text()) for p in self.root.glob("*.json")]
        return sorted(out, key=lambda j: j["created_at"], reverse=True)

    def log(self, job_id: str, line: str) -> None:
        self.root.mkdir(parents=True, exist_ok=True)
        with self.log_path(job_id).open("a") as fh:
            fh.write(f"{_now()}  {line}\n")

    def logs(self, job_id: str, tail: int | None = 200) -> list[str]:
        p = self.log_path(self.load(job_id)["job_id"])
        if not p.exists():
            return []
        lines = p.read_text().splitlines()
        from opentrain.kernel.jobs import hidden  # a trainer's log can echo a key from its environment

        return hidden(lines[-tail:] if tail else lines)

    def request_cancel(self, job_id: str) -> None:
        job = self.load(job_id)
        if job["state"] in _DONE:
            return
        self.cancel_path(job["job_id"]).write_text(_now())
        self.log(job["job_id"], "cancel requested")

    def cancel_requested(self, job_id: str) -> bool:
        return self.cancel_path(job_id).exists()

    def status(self, job_id: str) -> JobStatus:
        """The job as last reported, corrected for a worker that is gone."""
        job = self.load(job_id)
        jid = job["job_id"]
        if job["state"] not in _DONE and not pid_alive(job.get("pid")):
            # a dead worker cannot stop its GPU: do it here, once, as the job is marked over
            if self.cancel_requested(jid):
                held = self._release(job)
                job = self.update(jid, state="cancelled", detail=(job.get("detail") or "") + " cancelled" + held)
            elif job.get("pid"):
                held = self._release(job)
                job = self.update(jid, state="failed",
                                  detail=f"worker (pid {job['pid']}) exited without reporting; see jobs logs {jid}"
                                         + held)
        return JobStatus(job_id=jid, state=job["state"], cost_usd=float(job.get("cost_usd") or 0.0),
                         checkpoint=job.get("checkpoint"), progress=job.get("progress"),
                         detail=job.get("detail") or "", logs=self.logs(jid, tail=20),
                         loss=job.get("loss") if isinstance(job.get("loss"), (int, float)) else None,
                         reward=job.get("reward") if isinstance(job.get("reward"), (int, float)) else None,
                         metrics={k: v for k, v in (job.get("metrics") or {}).items()
                                  if isinstance(v, (int, float)) and not isinstance(v, bool)},
                         runtime=dict(job.get("runtime") or {}))

    def _release(self, job: dict[str, Any]) -> str:
        """Stop the Modal app, RunPod pod or Colab session a job whose worker is gone still holds, write the job's ``release``
        record, and return a note for its detail."""
        if not (job.get("modal_app") or job.get("pod") or job.get("colab_session")):
            return ""
        from opentrain.serve.gpus import release_job, write_release

        rec = release_job(job, log=lambda line: self.log(job["job_id"], line))
        write_release(self, job["job_id"], rec)
        rec = self.load(job["job_id"])["release"]  # another process may have confirmed it meanwhile
        if rec["state"] == "failed":
            return "; " + rec["evidence"] + " (it may still be billing: opentrain gpus --stop)"
        if rec["state"] == "pending":
            return "; its GPU's stop was asked but not confirmed (the next reconcile checks it)"
        return "; its GPU was released" if rec["state"] == "released" else ""

    def spawn(self, module: str, job_id: str, *, python: list[str] | None = None,
              env: dict[str, str] | None = None) -> int:
        """Start ``python -m <module> <job.json>`` detached, so the job survives this process exiting.

        ``python`` replaces the interpreter (a backend whose SDK needs another Python passes a
        ``uv run ... python`` prefix). The child inherits the environment plus ``env`` (that is how
        API keys reach it); keys are never written to the job file.
        """
        log = self.log_path(job_id).open("a")
        proc = subprocess.Popen([*(python or [sys.executable]), "-m", module, str(self.path(job_id))],
                                stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                                start_new_session=True, close_fds=True,
                                env={**os.environ, **env} if env else None)
        log.close()
        self.update(job_id, pid=proc.pid)
        return proc.pid


class Stopped(BaseException):
    """The worker got SIGTERM (``opentrain gpus --stop``, a shutdown). A BaseException, so ``except
    Exception`` handlers that keep a job going do not swallow it, while every ``finally`` (stopping a
    Modal app, deleting a pod, closing a remote session) still runs."""


def _exit_on_sigterm() -> None:
    import signal

    def handler(signum, frame):  # noqa: ARG001
        raise Stopped()

    try:
        signal.signal(signal.SIGTERM, handler)
    except ValueError:  # not the main thread (tests): leave the default
        pass


def worker_main(argv: list[str], run: Callable[[JobStore, dict[str, Any]], None]) -> int:
    """Shared entry for detached workers: load the job, run it, record any crash as ``failed``."""
    if len(argv) != 1:
        print("usage: python -m <worker> <.opentrain/jobs/<job_id>.json>", file=sys.stderr)
        return 2
    path = Path(argv[0])
    store = JobStore(path.parent.parent)
    job = json.loads(path.read_text())
    jid = job["job_id"]
    store.update(jid, state="running", pid=os.getpid())
    _exit_on_sigterm()
    # Every provider's job log opens and closes the same way, whatever the provider writes in between.
    spec = job.get("spec") or {}
    store.log(jid, f"started on {job.get('backend', '?')}: {spec.get('method', 'sft')} on {spec.get('base_model', '?')}")
    try:
        run(store, store.load(jid))
    except Stopped:
        rel = (store.load(jid).get("release") or {}).get("state")
        store.log(jid, "the worker was told to stop (SIGTERM); " + {
            "released": "its GPU was released on the way out",
            "failed": "stopping its GPU failed, so it may still be billing: opentrain gpus --stop",
            "not_needed": "it held no GPU"}.get(rel or "", "its GPU's release was not recorded"))
        if store.load(jid)["state"] not in _DONE:
            store.update(jid, state="cancelled", detail="stopped: the worker was told to stop")
        return 143
    except Exception as e:  # noqa: BLE001 - every failure must land in the job file, not just stderr
        store.log(jid, f"failed: {type(e).__name__}: {e}")
        store.update(jid, state="failed", detail=f"{type(e).__name__}: {e}")
        raise
    end = store.load(jid)
    cost = end.get("cost_usd")
    store.log(jid, f"finished: {end.get('state', '?')}" + (f" · ${cost:.2f} so far by estimate" if
                                                           isinstance(cost, (int, float)) else "")
              + (f" · {end['detail']}" if end.get("detail") else ""))
    return 0


# ---------------------------------------------------------------- registry


def _tinker(state: Path) -> TrainerBackend:
    from opentrain.recipes.backends.tinker import TinkerBackend

    return TinkerBackend(state)


def _river(state: Path) -> TrainerBackend:
    from opentrain.recipes.backends.river import RiverBackend

    return RiverBackend(state)


def _local(state: Path) -> TrainerBackend:
    from opentrain.recipes.backends.local import LocalBackend

    return LocalBackend(state)


def _fireworks(state: Path) -> TrainerBackend:
    from opentrain.recipes.backends.fireworks import FireworksBackend

    return FireworksBackend(state)


def _modal(state: Path) -> TrainerBackend:
    from opentrain.recipes.backends.modal_backend import ModalBackend

    return ModalBackend(state)


def _runpod(state: Path) -> TrainerBackend:
    from opentrain.recipes.backends.runpod_backend import RunPodBackend

    return RunPodBackend(state)


def _colab(state: Path) -> TrainerBackend:
    from opentrain.recipes.backends.colab_backend import ColabBackend

    return ColabBackend(state)


def _fake(state: Path) -> TrainerBackend:
    from opentrain.recipes.backends.fake import FakeBackend

    return FakeBackend(state)


BACKENDS: dict[str, Callable[[Path], TrainerBackend]] = {
    "tinker": _tinker,
    "river": _river,
    "modal": _modal,
    "runpod": _runpod,
    "colab": _colab,
    "local": _local,
    "fireworks": _fireworks,
    "fake": _fake,
}


def get_backend(name: str, state: Path) -> TrainerBackend:
    try:
        factory = BACKENDS[name]
    except KeyError:
        raise KeyError(f"no trainer backend {name!r}; known: {', '.join(BACKENDS)}") from None
    return factory(Path(state))


def list_backends(state: Path | None = None) -> list[tuple[str, bool, str]]:
    """Every backend with whether it can run here and, if not, what to install or set."""
    from opentrain.kernel.state import state_dir

    st = Path(state) if state else state_dir()
    out = []
    for name in BACKENDS:
        ok, why = get_backend(name, st).available()
        out.append((name, ok, why))
    return out
