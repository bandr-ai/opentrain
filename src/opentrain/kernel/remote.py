"""Work a provider holds, followed by its reference, never by a local process.

A job whose work runs on a provider is not a local process. Its life is the provider's: OpenTrain stopping (a
restart, a crash, a laptop asleep) does not stop it, and only an explicit stop (the person, the agent, a timeout)
does. So each such job keeps, from its launch, a ``provider_ref`` on its record, and everything after the launch
asks the provider by that ref:

- ``launch``: a local command that exits once the provider holds the work, leaving the ref as JSON in a file
  (``launch_file``). Its output goes to a file, never a pipe into the server, so a server that dies cannot kill it;
- ``state(ref)``: ``running``, ``stopped`` (with what it left: its exit record) or ``unknown`` (the provider
  could not be asked), with when it was asked;
- ``logs(ref)``: the provider's own log stream, as a process to read lines from (None when there is none);
- ``stop(ref)``: the provider's stop.

``follow`` is the one follower, used right after the launch and again by a server that starts while the work
runs: the same code either way, so behaviour after a restart is the normal behaviour. Modal (OpenTrain's own job
app, ``managed_job``) implements it here; other launches keep their own ways until they implement it.
"""

from __future__ import annotations

import json
import subprocess
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

from opentrain.kernel.jobs import JobCancelled, JobContext

POLL = 60.0
"""Seconds between looks at the provider's state (free calls)."""


@dataclass
class Seen:
    """One look at the provider: what it said, and when."""

    state: str  # running | stopped | unknown
    at: float = field(default_factory=time.time)
    said: str = ""
    exit: dict[str, Any] | None = None  # how the work ended, when the provider recorded it

    def record(self) -> dict[str, Any]:
        return {"by": "provider", "at": self.at, "state": self.state, **({"said": self.said} if self.said else {})}


class Remote(Protocol):
    provider: str
    launch_file: str

    def launched(self, local_out: Path) -> dict[str, Any] | None: ...

    def state(self, ref: dict[str, Any]) -> Seen: ...

    def logs(self, ref: dict[str, Any]) -> subprocess.Popen | None: ...

    def stop(self, ref: dict[str, Any]) -> tuple[bool, str]: ...


# ---------------------------------------------------------------------------------------------------- Modal


class ModalJob:
    """OpenTrain's own Modal job app (``managed_job.MODAL_APP``): launched by ``modal run --detach``, whose local
    entrypoint spawns ``run`` and writes the call's ids; the call's state from Modal; its exit record from the
    volume."""

    provider = "modal"

    def __init__(self, key: str):
        from opentrain.kernel import managed_job as mj

        self.key = key
        self.launch_file = mj.LAUNCH_FILE

    def launched(self, local_out: Path) -> dict[str, Any] | None:
        """The ref the launch left (``launch.json``), None when it left none (it failed before Modal held the
        work, or is an older app that did not write one)."""
        try:
            ref = json.loads((Path(local_out) / self.launch_file).read_text())
        except (OSError, ValueError):
            return None
        return ref if isinstance(ref, dict) and ref.get("provider") == self.provider else None

    def state(self, ref: dict[str, Any]) -> Seen:
        if ref.get("function_call_id"):
            seen = call_state(str(ref["function_call_id"]))
            if seen.state != "unknown":
                return seen
        return self._app_state(ref)

    def _app_state(self, ref: dict[str, Any]) -> Seen:
        from opentrain.kernel import managed_job as mj
        from opentrain.serve.gpus import modal_stopped

        apps = mj.apps_of(self.key, [a for a in [ref.get("app_id")] if a])
        if apps is None:
            return Seen("unknown", said="Modal could not be asked for the app list")
        if not apps:
            return Seen("stopped", said=f"Modal lists no app {ref.get('app_id') or mj.app_name(self.key)}")
        a = apps[0]
        if a.get("app_id") and not ref.get("app_id"):  # found by the job's name: followed by its id from here on
            ref["app_id"] = str(a["app_id"])
        st = str(a.get("state") or "").lower()
        return Seen("stopped" if modal_stopped(st) else "running", said=f"app {a.get('app_id')} is {st or 'listed'}")

    def logs(self, ref: dict[str, Any]) -> subprocess.Popen | None:
        if not ref.get("app_id"):
            return None
        from opentrain.kernel.tools.command import app_logs

        try:
            return app_logs(str(ref["app_id"]))
        except OSError:
            return None

    def stop(self, ref: dict[str, Any]) -> tuple[bool, str]:
        from opentrain.kernel import managed_job as mj

        ok, said = mj.stop_apps(self.key)
        return ok, "; ".join(said)


def call_state(function_call_id: str) -> Seen:
    """A spawned Modal call's state: running, stopped (it returned, or failed on Modal, with Modal's words) or
    unknown (Modal could not be asked: the network, the SDK). The return value is plain data (``_wire``)."""
    try:
        import modal
        import modal.exception as me
    except ImportError:
        return Seen("unknown", said="the modal package does not import here")
    from opentrain.recipes.backends.modal_backend import _remote_failure

    try:
        value = modal.FunctionCall.from_id(function_call_id).get(timeout=0)
    except me.TimeoutError as exc:
        if type(exc) is me.TimeoutError:  # not done yet (FunctionTimeoutError, a subclass, is the call's own)
            return Seen("running", said=f"call {function_call_id} has not returned")
        return Seen("stopped", said=f"{type(exc).__name__}: {str(exc)[:300]}")
    except Exception as exc:  # noqa: BLE001 - the SDK raises several types; Modal's words are kept
        if _remote_failure(exc):
            return Seen("stopped", said=f"{type(exc).__name__}: {str(exc)[:300]}")
        return Seen("unknown", said=f"{type(exc).__name__}: {str(exc)[:200]}")
    code = value.get("code") if isinstance(value, dict) else None
    return Seen("stopped", said=f"call {function_call_id} returned" + (f" exit {code}" if code is not None else ""),
                exit={"code": code} if code is not None else None)


BACKENDS: dict[str, Callable[[str], Remote]] = {"modal": ModalJob}


def backend_for(j: dict[str, Any]) -> Remote | None:
    """The backend that follows a job by its ref: its ``provider_ref``'s provider, or (an OpenTrain Modal job
    launched before refs were kept) Modal by the job's key."""
    ref = j.get("provider_ref") if isinstance(j.get("provider_ref"), dict) else {}
    make = BACKENDS.get(str(ref.get("provider") or ("modal" if j.get("run_key") and j.get("entry") else "")))
    key = j.get("run_key")
    return make(key) if make and key else None


def keep_ref(job: JobContext, ref: dict[str, Any]) -> None:
    """The ref on the job, once Modal holds the work: ``provider_ref``, and its app id in ``modal_apps`` (what the
    spend meter and the bill read)."""
    rec = job.jobs.store.get("job", job.job_id) or {}
    apps = list(rec.get("modal_apps") or [])
    if ref.get("app_id") and ref["app_id"] not in apps:
        apps.append(ref["app_id"])
    job.note(provider_ref={k: ref.get(k) for k in ("provider", "app_id", "function_call_id")}, modal_apps=apps)


# ---------------------------------------------------------------------------------------------------- the follower


def follow(job: JobContext, remote: Remote, ref: dict[str, Any], *, on_line: Callable[[str], None],
           tick: Callable[[], None], on_cancel: Callable[[], None] | None = None, poll: float = POLL,
           sleep: float = 1.0) -> Seen:
    """Follow the provider's work until it stops: its state every ``poll`` seconds (the first look at once), kept
    on the job as ``seen`` (by the provider, when); its log stream into ``on_line``; ``tick`` each second (spend,
    late notes, a timeout's ``job.stop``). A cancel (or a timeout) runs ``on_cancel`` (default: the provider's own
    stop) and ends the job cancelled. The server shutting down parks here (``JobContext.park``): the work runs on.
    Returns the look that saw it stopped."""
    logs: subprocess.Popen | None = None
    looked = 0.0
    seen = Seen("unknown")

    def pump(proc: subprocess.Popen) -> None:
        assert proc.stdout is not None
        for raw in proc.stdout:
            on_line(raw.decode(errors="replace").rstrip("\n") if isinstance(raw, bytes) else str(raw).rstrip("\n"))

    try:
        while True:
            job.follow_point()
            if job.cancel_event.is_set():
                if on_cancel is not None:
                    on_cancel()
                else:
                    ok, said = remote.stop(ref)
                    job.log(f"stopped on {remote.provider}: {said}" if ok else
                            f"the stop on {remote.provider} did not confirm ({said}); its work may still be running",
                            own=True)
                raise JobCancelled()
            tick()
            if time.time() - looked >= poll:
                looked = time.time()
                seen = remote.state(ref)
                job.note(seen=seen.record(), provider_state={"state": seen.state, "at": seen.at, "said": seen.said,
                                                             **({"app": ref["app_id"]} if ref.get("app_id") else {})})
                if seen.state == "stopped":
                    job.log(f"{remote.provider} says the work stopped: {seen.said}", own=True)
                    break
                if logs is None and seen.state == "running":
                    logs = remote.logs(ref)
                    if logs is not None:
                        threading.Thread(target=pump, args=(logs,), daemon=True).start()
            time.sleep(sleep)
    finally:
        if logs is not None and logs.poll() is None:
            try:
                logs.terminate()
            except OSError:
                pass
    return seen
