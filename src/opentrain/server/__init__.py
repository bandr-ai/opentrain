"""Run the OpenTrain server: ``opentrain serve`` (foreground) or ``--service`` (registered, background)."""

from __future__ import annotations

import asyncio
import logging
import os
import signal
import sys
import time
from pathlib import Path

from aiohttp import web

from opentrain import __version__
from opentrain.kernel.home import OwnerLock
from opentrain.server import service
from opentrain.server.app import Hub, make_app


def build_app(password: str, *, default: Path | None = None, local_only: bool = True) -> web.Application:
    """The app with every service attached. Kept separate so tests can run it in-process."""
    from opentrain.server.wiring import attach_all, extra_routes

    hub = Hub(default)
    attach_all(hub)
    app = make_app(password=password, hub=hub, local_only=local_only, extra_routes=extra_routes())
    from opentrain.server.wiring import configure_app

    configure_app(app)
    return app


async def _serve(host: str, port: int, password: str, register: bool, default: Path | None,
                 lock: OwnerLock | None = None) -> None:
    app = build_app(password, default=default, local_only=host in ("127.0.0.1", "localhost", "::1"))
    runner = web.AppRunner(app, access_log=None)
    await runner.setup()
    site = web.TCPSite(runner, host, port)
    try:
        await site.start()
    except OSError:
        if port == 0:
            raise
        site = web.TCPSite(runner, host, 0)  # the port is taken: take any
        await site.start()
    sock = site._server.sockets[0]  # type: ignore[union-attr]
    real_port = sock.getsockname()[1]
    from opentrain.kernel.sandbox import register_server

    register_server(real_port)  # candidate and grader shells this process starts cannot reach it
    url = f"http://{'127.0.0.1' if host in ('0.0.0.0', '::') else host}:{real_port}"
    from opentrain.server.app import HUB

    hub = app[HUB]
    hub.url = url
    hub.service_mode = register
    if lock is not None:
        lock.note_url(url)
    if register:
        service.write_registration(service.Registration(url=url, pid=os.getpid(), version=__version__,
                                                        password=password))
    logging.getLogger("opentrain").info("OpenTrain %s listening on %s", __version__, url)
    print(f"OpenTrain server {__version__} on {url}", flush=True)
    stop = asyncio.Event()
    hub.stop_event = stop
    loop = asyncio.get_running_loop()
    def on_signal(sig: signal.Signals) -> None:  # a stop that is not a restart leaves a trace in the log
        logging.getLogger("opentrain").info("stopping: got %s", sig.name)
        stop.set()

    for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
        try:
            loop.add_signal_handler(sig, on_signal, sig)
        except NotImplementedError:
            pass
    try:
        await stop.wait()
    finally:
        if register:
            service.clear_registration(os.getpid())
        await runner.cleanup()
        if hub.restart_requested:  # the successor waits for this process to let go of the home's lock
            logging.getLogger("opentrain").info("restarting: %s", hub.restart_requested)
            service.start_detached(lock_wait=90)


def run(host: str = "127.0.0.1", port: int = service.DEFAULT_PORT, *, password: str | None = None,
        register: bool = False, default: Path | None = None, lock_wait: float = 0.0) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
    password = password or os.environ.get("OPENTRAIN_SERVER_PASSWORD") or service.new_password()
    from opentrain.kernel.home import OwnerLock, ServerBusy, home

    lock = OwnerLock(home())  # one server per OpenTrain home: two would pick up the same running jobs
    deadline = time.time() + max(0.0, lock_wait)
    while True:  # a server being replaced keeps the lock until it has shut down: wait for it, briefly
        try:
            lock.acquire(f"http://{host}:{port}")
            break
        except ServerBusy as exc:
            if time.time() >= deadline:
                print(f"opentrain: {exc}", file=sys.stderr)
                return 1
            time.sleep(0.5)
    from opentrain.app import trace_capture

    try:  # the long-lived process: CLI commands exit too soon to finish an upload
        trace_capture.start()
    except OSError:
        print("OpenTrain capture unavailable: state directory is not writable", file=sys.stderr)
    from opentrain.recipes import searxng

    searxng.warm()  # the local web search is up by the first research search, not started by it
    import faulthandler

    faulthandler.enable()  # a native crash prints its stack to the server log instead of vanishing
    log = logging.getLogger("opentrain")
    try:
        asyncio.run(_serve(host, port, password, register, default, lock))
    except BaseException as exc:  # SystemExit from a callback ends the loop without a word: say what and where
        log.error("server stopped by %s: %s", type(exc).__name__, exc, exc_info=True)
        raise
    finally:
        log.info("server process exiting")
        trace_capture.stop(wait=10)  # before interpreter shutdown: unsent uploads stay queued, no RuntimeError
        lock.release()
    return 0
