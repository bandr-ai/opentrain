"""Plain progress lines from deep inside a job (a model starting on Modal, an attempt finishing) to the
job's log, without threading a callback through every function in between.

A job sets ``reporting(job.log)`` around its work; code anywhere below calls ``say("...")``. With nobody
listening, ``say`` does nothing. Threads started inside the job get the listener through ``carry``.
"""

from __future__ import annotations

import contextlib
import contextvars
import time
from collections.abc import Callable, Iterator
from typing import Any

_listener: contextvars.ContextVar[Callable[[str], None] | None] = contextvars.ContextVar("opentrain_say",
                                                                                         default=None)
_cancelled: contextvars.ContextVar[Callable[[], bool] | None] = contextvars.ContextVar("opentrain_cancelled",
                                                                                       default=None)
_servers: contextvars.ContextVar[list[str] | None] = contextvars.ContextVar("opentrain_servers", default=None)
_session: contextvars.ContextVar[str | None] = contextvars.ContextVar("opentrain_session", default=None)
_job: contextvars.ContextVar[str | None] = contextvars.ContextVar("opentrain_job", default=None)
_events: contextvars.ContextVar[Any] = contextvars.ContextVar("opentrain_events", default=None)
_apps: contextvars.ContextVar[Callable[[str], None] | None] = contextvars.ContextVar("opentrain_apps", default=None)
_KEEP: Any = object()


def current_session() -> str | None:
    """The chat the running job works for, so what it records (attempts, scores) shows in that chat."""
    return _session.get()


def current_job() -> str | None:
    """The job this code runs in: spend recorded here is tagged with it."""
    return _job.get()


@contextlib.contextmanager
def working_for(session_id: str | None, job_id: str | None = None) -> Iterator[None]:
    token, jtoken = _session.set(session_id), _job.set(job_id)
    try:
        yield
    finally:
        _session.reset(token)
        _job.reset(jtoken)


def note_server(line: str) -> None:
    """Record that this job used a model server that outlives it (a Modal app idling until it scales to
    zero, a RunPod pod until it deletes itself), so the job's log can end by saying so."""
    notes = _servers.get()
    if notes is not None and line not in notes:
        notes.append(line)


def note_app(app: str) -> None:
    """Record that this job sends requests to the model server ``app`` (a Modal app name), so the job carries it
    (``serving_apps``) and the server's bill is split among the jobs that used it (``billing.reconcile``)."""
    fn = _apps.get()
    if fn is not None and app:
        try:
            fn(app)
        except Exception:  # noqa: BLE001 - a record beside the work, never why it fails
            pass


@contextlib.contextmanager
def serving_apps(fn: Callable[[str], None] | None) -> Iterator[None]:
    """``note_app`` calls ``fn`` inside the block (threads included, through ``carry``)."""
    token = _apps.set(fn)
    try:
        yield
    finally:
        _apps.reset(token)


@contextlib.contextmanager
def serving_notes() -> Iterator[list[str]]:
    """Collect ``note_server`` lines from everything below (threads included, through ``carry``)."""
    notes: list[str] = []
    token = _servers.set(notes)
    try:
        yield notes
    finally:
        _servers.reset(token)


class Cancelled(Exception):
    """The job was cancelled while code deep inside it was waiting (``check`` raises it)."""


def cancelled() -> bool:
    """True once the job this code runs in has been asked to stop."""
    fn = _cancelled.get()
    return bool(fn and fn())


def check() -> None:
    """Raise ``Cancelled`` if the job was asked to stop: call it in any loop that waits."""
    if cancelled():
        raise Cancelled()


def say(line: str) -> None:
    """One line for the job log, stamped with the time (UTC)."""
    fn = _listener.get()
    if fn is not None:
        try:
            fn(f"{time.strftime('%H:%M:%S', time.gmtime())}  {line}")
        except Exception:  # noqa: BLE001 - a log line must never break the work
            pass


@contextlib.contextmanager
def reporting(fn: Callable[[str], None] | None, cancelled: Callable[[], bool] | None = _KEEP) -> Iterator[None]:
    """``say`` goes to ``fn`` inside the block; ``cancelled`` (kept from outside when not given) answers
    ``check``."""
    token = _listener.set(fn)
    ctoken = _cancelled.set(cancelled) if cancelled is not _KEEP else None
    try:
        yield
    finally:
        _listener.reset(token)
        if ctoken is not None:
            _cancelled.reset(ctoken)


def event(data: dict[str, Any]) -> None:
    """Content-free lifecycle evidence for the current job."""
    listener = _events.get()
    if listener is not None:
        listener(data)


@contextlib.contextmanager
def observing(listener: Any) -> Iterator[None]:
    token = _events.set(listener)
    try:
        yield
    finally:
        _events.reset(token)


def carry(fn: Callable[..., Any]) -> Callable[..., Any]:
    """``fn`` wrapped to run with the current listener, from any thread (for a thread pool)."""
    listener, stop, servers, sid, job = _listener.get(), _cancelled.get(), _servers.get(), _session.get(), _job.get()
    observer, apps = _events.get(), _apps.get()

    def run(*a: Any, **k: Any) -> Any:
        token = _servers.set(servers)
        try:
            with reporting(listener, stop), working_for(sid, job), observing(observer), serving_apps(apps):
                return fn(*a, **k)
        finally:
            _servers.reset(token)

    return run


LOG_PREFIX = "OPENTRAIN_LOG "


def log_line(text: str) -> None:
    """A content-free line for the running job's log from the evaluator process (training-task ids and counts,
    never a sealed task's content): the server copies lines with this prefix into the job log as they come."""
    import sys

    print(LOG_PREFIX + " ".join(str(text).split())[:300], file=sys.stderr, flush=True)
