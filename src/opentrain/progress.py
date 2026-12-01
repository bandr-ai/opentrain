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


def say(line: str) -> None:
    """One line for the job log, stamped with the time (UTC)."""
    fn = _listener.get()
    if fn is not None:
        try:
            fn(f"{time.strftime('%H:%M:%S', time.gmtime())}  {line}")
        except Exception:  # noqa: BLE001 - a log line must never break the work
            pass


@contextlib.contextmanager
def reporting(fn: Callable[[str], None] | None) -> Iterator[None]:
    token = _listener.set(fn)
    try:
        yield
    finally:
        _listener.reset(token)


def carry(fn: Callable[..., Any]) -> Callable[..., Any]:
    """``fn`` wrapped to run with the current listener, from any thread (for a thread pool)."""
    listener = _listener.get()

    def run(*a: Any, **k: Any) -> Any:
        with reporting(listener):
            return fn(*a, **k)

    return run
