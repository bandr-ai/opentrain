"""A local SearXNG for web search, started by OpenTrain when Docker is here.

SearXNG is an open-source metasearch engine: it asks many engines at once and returns one merged list as JSON.
Those engines block plain scripts; SearXNG is maintained to get through. It runs on this machine only (127.0.0.1),
needs no key and costs nothing.

It is always on. The server starts it when it starts (``warm``), and a search waits for it (``address(wait=...)``)
instead of going on without it: before 2026-12-17 the first searches of a process skipped it, and most searches
found nothing.

Many engines refuse a home or office IP that has been flagged, and some networks cannot reach DuckDuckGo at all.
So SearXNG sends some engines out another way (``ROUTES``), through two small sidecar containers that share its
network and need no extra privileges: Cloudflare WARP (a free, anonymous Cloudflare exit, through wireproxy) for
Google CSE and Brave, and Tor for DuckDuckGo. Measured from a flagged IP on 2026-12-17, 15-query bursts: direct,
Google refused SearXNG outright and Google CSE and Brave answered 429, DuckDuckGo was unreachable, and only Yandex,
Mwmbl and Naver answered (44 good links a query); with the routes, Google CSE and DuckDuckGo answered every query too
(70 good links a query, about 1 s each; 75 of 75 queries five at a time). Google's own engine refuses every route
(it needs JavaScript now); Bing answers with pages unrelated to the query (no market for US English: searxng#6944),
so neither is asked. DuckDuckGo needs ``default_lang: en-US`` (searxng#6779). Brave's links come back as its own
redirect pages (``http:///go/v1/...``); ``research._unbrave`` reads the real link from them. When a sidecar cannot
start, SearXNG runs on its own (direct).

When Docker is installed but not running, OpenTrain opens Docker Desktop (or OrbStack) on a Mac and waits for it.

The container lives only as long as the OpenTrain process that started it: it is started attached (``docker run
-i --rm``) and stops when its input closes, which the operating system does however that process ends (an exit, a
crash, ``kill -9``). Another OpenTrain process that was using it starts its own at its next search.

- ``OPENTRAIN_SEARXNG=http://host:port`` uses that instance and starts nothing;
- ``OPENTRAIN_SEARXNG=off`` (or ``set_enabled(False)``, remembered in ``~/.opentrain/searxng/off``) turns it off;
- ``OPENTRAIN_SEARXNG_ROUTES=off`` starts no sidecars: every engine goes direct;
- no Docker at all: None, and search goes on with DuckDuckGo and then Claude Code's web search.
"""

from __future__ import annotations

import atexit
import json
import logging
import os
import re
import secrets
import shutil
import socket
import subprocess
import sys
import threading
import time
import urllib.request
from pathlib import Path

from ..kernel.home import home

IMAGE = "docker.io/searxng/searxng:2026.12.16-8394d4f5b"
WARP_IMAGE = "ghcr.io/nkg/warp-wireproxy@sha256:24464fb8f9d9118a224e03793e602f01ec10ff2293024e48144a3f7e7a22fb0b"
"""wireproxy with a free WARP registration (v1.1.0, 25 MB): a SOCKS5 proxy into Cloudflare WARP, with no VPN device
and no added privileges. Its registration is kept in the ``opentrain-searxng-warp`` Docker volume."""
TOR_IMAGE = "docker.io/osminogin/tor-simple@sha256:66ef601cad46f8058aaf5f5ce99844bf3ac02754696d283a71cb3e3b7caaad3d"
"""Tor as a SOCKS5 proxy (62 MB)."""
NAME = "opentrain-searxng"
WARP_NAME, TOR_NAME = "opentrain-searxng-warp", "opentrain-searxng-tor"
PORT = int(os.environ.get("OPENTRAIN_SEARXNG_PORT") or 8899)
LOCAL = f"http://127.0.0.1:{PORT}"
RETRY = 60.0  # after a failed start, wait this long before trying Docker again
WAIT = 240.0
"""How long a search waits for the local SearXNG to answer: its first start downloads ~380 MB."""
ENGINES = os.environ.get("OPENTRAIN_SEARXNG_ENGINES") or "yandex,duckduckgo,google cse,mwmbl,naver,brave"
"""The engines a search asks (the rest of SearXNG's defaults timed out or were refused from here: see above)."""
ROUTES = {"google cse": "warp", "brave": "warp", "duckduckgo": "tor"}
"""The engines sent out through a sidecar, and which: the rest go direct (Mwmbl cannot be reached through WARP,
Yandex and Naver answer direct)."""
APPS = ("Docker", "OrbStack")
"""The Mac apps that run Docker, opened when Docker is installed but not running."""

log = logging.getLogger("opentrain.searxng")
_lock = threading.Lock()
_state: dict[str, object] = {"ready": False, "starting": False, "failed_at": 0.0, "why": None, "proc": None,
                             "sidecars": [], "routes": False}
SWITCH = "opentrain.searxng=attached"
"""The label of a container that stops with the process that started it; one without it (an older OpenTrain's,
which restarted forever) is replaced."""


def _switch(cmd: str) -> str:
    """The container's own command, stopped when the container's input closes: the dead-man's switch."""
    return f"{cmd} >/dev/null 2>&1 & pid=$!; cat >/dev/null; kill $pid; wait $pid"


ENTRY = _switch("/usr/local/searxng/entrypoint.sh")


MARK = "# Written by OpenTrain: it rewrites this file. Remove this line to keep your own settings."


def _settings_text(secret: str, routes: bool) -> str:
    # json on (the API this module reads), the bot limiter off (only this machine can reach it)
    text = (f"{MARK}\nuse_default_settings: true\nserver:\n  secret_key: \"{secret}\"\n  limiter: false\n"
            "search:\n  formats: [html, json]\n  default_lang: \"en-US\"\n")
    if routes:
        circuits = "".join(f"          - socks5h://c{i}:x@127.0.0.1:9050\n" for i in range(1, 5))  # one Tor circuit each
        text += ("outgoing:\n  networks:\n    warp:\n      proxies: socks5h://127.0.0.1:1080\n"
                 f"    tor:\n      proxies:\n        all://:\n{circuits}engines:\n")
        text += "".join(f"  - name: {e}\n    network: {net}\n" + ("    timeout: 6.0\n" if net == "tor" else "")
                        for e, net in ROUTES.items())
    return text


def _settings(routes: bool | None = None) -> Path:
    """The settings directory. With ``routes`` given, its settings.yml is written for that (kept as it is when the
    person removed ``MARK`` to keep their own)."""
    d = home() / "searxng"
    d.mkdir(parents=True, exist_ok=True)
    f = d / "settings.yml"
    old = f.read_text() if f.exists() else ""
    ours = not old or MARK in old or old.count("\n") <= 7  # ours, or the plain one an earlier OpenTrain wrote
    if routes is not None and ours:
        m = re.search(r'secret_key: "([^"]+)"', old)
        new = _settings_text(m.group(1) if m else secrets.token_urlsafe(32), routes)
        if new != old:
            f.write_text(new)
    return d


def routes_on() -> bool:
    """False when ``OPENTRAIN_SEARXNG_ROUTES=off``: no sidecars, every engine direct."""
    return (os.environ.get("OPENTRAIN_SEARXNG_ROUTES") or "").strip().lower() not in ("off", "0", "false", "no")


def _off_file() -> Path:
    return home() / "searxng" / "off"


def enabled() -> bool:
    """False when the person turned the local web search off (``set_enabled``) or ``OPENTRAIN_SEARXNG=off``."""
    if (os.environ.get("OPENTRAIN_SEARXNG") or "").strip().lower() in ("off", "0", "false", "no"):
        return False
    return not _off_file().exists()


def set_enabled(on: bool) -> str:
    """Turn the local SearXNG on or off for every OpenTrain on this machine. Off stops its container; search goes
    on with DuckDuckGo alone. On starts it again at the next search."""
    f = _off_file()
    if on:
        f.unlink(missing_ok=True)
        _state.update(failed_at=0.0, why=None)
        if not enabled():
            return f"{status()} where the OpenTrain server starts: it stays off until that is unset and the server restarted."
        return "Local web search (SearXNG) is on: it starts with the next search."
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_text("turned off by the person\n")
    _state.update(ready=False)
    _let_go()
    if shutil.which("docker"):
        try:
            _docker("rm", "-f", NAME, WARP_NAME, TOR_NAME, timeout=30)
        except Exception:  # noqa: BLE001 - not running, or Docker not up: off either way
            pass
    return "Local web search (SearXNG) is off and its container is stopped; web search uses DuckDuckGo alone."


def _port_taken(port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.settimeout(1)
        return sock.connect_ex(("127.0.0.1", port)) == 0


def _answers(base: str, timeout: float = 3) -> bool:
    try:
        with urllib.request.urlopen(f"{base}/healthz", timeout=timeout) as r:  # noqa: S310 - our own local address
            return r.status == 200
    except Exception:  # noqa: BLE001
        return False


def _docker(*args: str, timeout: float = 30) -> subprocess.CompletedProcess:
    return subprocess.run(["docker", *args], capture_output=True, text=True, timeout=timeout, check=False)


def _let_go() -> None:
    """Close the containers' input: the ones this process started stop and are removed."""
    procs = [_state.get("proc"), *(_state.get("sidecars") or [])]
    _state.update(proc=None, sidecars=[])
    for proc in procs:
        if proc is not None:
            try:
                proc.stdin.close()
            except Exception:  # noqa: BLE001 - already gone
                pass


def lost() -> None:
    """A search to the local SearXNG failed: it is gone (the process that started it ended, Docker quit). The search
    starts it again and asks once more (``research._open_web``)."""
    if _state.get("proc") is None or _state["proc"].poll() is not None:
        _state.update(ready=False, proc=None)


def _docker_up() -> bool:
    """Docker answers, after opening Docker Desktop or OrbStack on a Mac when it was installed but not running."""
    def up() -> bool:
        try:
            return _docker("info", "--format", "{{json .ServerVersion}}", timeout=15).returncode == 0
        except subprocess.TimeoutExpired:
            return False

    if up():
        return True
    if sys.platform != "darwin":
        return False
    for app in APPS:
        if subprocess.run(["open", "-g", "-a", app], capture_output=True, check=False).returncode == 0:
            log.info("web search: opened %s for the local SearXNG", app)
            for _ in range(45):
                time.sleep(2)
                if up():
                    return True
            return False
    return False


def _comes_up(seconds: float) -> bool:
    """The local SearXNG answers within ``seconds`` (another process's container may still be starting)."""
    end = time.monotonic() + seconds
    while True:
        if _answers(LOCAL, timeout=2):
            return True
        if time.monotonic() >= end:
            return False
        time.sleep(1)


def _pull(image: str, what: str) -> None:
    if _docker("image", "inspect", image).returncode != 0:
        log.info("web search: downloading %s (once)", what)
        r = _docker("pull", image, timeout=900)
        if r.returncode != 0:
            raise RuntimeError(r.stderr.strip()[:200])


def _run(name: str, args: list[str], image: str, cmd: str) -> subprocess.Popen:
    errlog = _settings() / f"{name}.log"  # a file, never an unread pipe that could fill and stall docker
    return subprocess.Popen(["docker", "run", "-i", "--rm", "--name", name, *args, "--label", "opentrain=searxng",
                             "--label", SWITCH, "--entrypoint", "/bin/sh", image, "-c", _switch(cmd)],
                            stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=errlog.open("wb"))  # noqa: SIM115


def _running(name: str, proc: subprocess.Popen, seconds: float) -> bool:
    end = time.monotonic() + seconds
    while time.monotonic() < end and proc.poll() is None:
        if _docker("inspect", "-f", "{{.State.Running}}", name).stdout.strip() == "true":
            return True
        time.sleep(0.5)
    return False


def _sidecars() -> bool:
    """Start WARP (which holds SearXNG's port: the three share its network) and Tor. True when WARP is up; Tor not
    starting only loses DuckDuckGo."""
    try:
        _pull(WARP_IMAGE, "Cloudflare WARP for web search (~25 MB)")
        warp = _run(WARP_NAME, ["-p", f"127.0.0.1:{PORT}:8080", "--cap-drop", "ALL", "--security-opt",
                                "no-new-privileges", "-e", "HTTP_BIND=", "-e", "SOCKS5_BIND=127.0.0.1:1080",
                                "-v", "opentrain-searxng-warp:/var/lib/warp-wireproxy"], WARP_IMAGE, "/usr/bin/warp-reg run")
        _state["sidecars"] = [warp]
        if not _running(WARP_NAME, warp, 30):
            raise RuntimeError("its container did not start")
    except Exception as exc:  # noqa: BLE001 - SearXNG alone, every engine direct
        _let_go_sidecars()
        log.info("web search: no WARP route (%s); SearXNG goes direct", exc)
        return False
    try:
        _pull(TOR_IMAGE, "Tor for web search (~62 MB)")
        tor = _run(TOR_NAME, ["--network", f"container:{WARP_NAME}"], TOR_IMAGE, "tor")
        _state["sidecars"] = [warp, tor]
    except Exception as exc:  # noqa: BLE001
        log.info("web search: no Tor route (%s); DuckDuckGo is asked directly only", exc)
    return True


def _let_go_sidecars() -> None:
    for proc in _state.get("sidecars") or []:
        try:
            proc.stdin.close()
        except Exception:  # noqa: BLE001
            pass
    _state["sidecars"] = []
    _docker("rm", "-f", WARP_NAME, TOR_NAME)


def _start() -> None:
    try:
        if not shutil.which("docker"):
            raise RuntimeError("Docker is not installed")
        if not _docker_up():
            raise RuntimeError("Docker is installed but not running, and could not be started")
        found = _docker("ps", "-a", "--filter", f"name=^{NAME}$", "--format", "{{json .State}} {{json .Labels}}")
        state, _, labels = (found.stdout.strip() or '"" ""').partition(" ")
        if json.loads(state or '""') == "running" and SWITCH in labels and _comes_up(60):
            _state.update(ready=True, why=None)  # another OpenTrain's, alive: use it (it restarts ours if it goes)
            return
        # stopping, broken, or an older one that restarted forever, and its sidecars: replace them
        _docker("rm", "-f", NAME, WARP_NAME, TOR_NAME)
        if not enabled():  # the person turned it off while Docker was being checked
            return
        if _port_taken(PORT):  # another program has the port: a container would be created and never answer
            raise RuntimeError(f"port {PORT} is used by another program (set OPENTRAIN_SEARXNG_PORT to another)")
        _pull(IMAGE, "SearXNG for local web search (~400 MB)")
        if not enabled():  # turned off while the image downloaded
            return
        routes = routes_on() and _sidecars()
        _state["routes"] = routes
        _settings(routes)
        net = ["--network", f"container:{WARP_NAME}"] if routes else ["-p", f"127.0.0.1:{PORT}:8080"]
        proc = _run(NAME, [*net, "-v", f"{_settings()}:/etc/searxng"], IMAGE, "/usr/local/searxng/entrypoint.sh")
        _state["proc"] = proc
        for _ in range(60):
            if proc.poll() is not None:
                why = (_settings() / f"{NAME}.log").read_text(errors="replace").strip()[:200]
                raise RuntimeError(why or "the container stopped at once")
            if _answers(LOCAL):
                _state.update(ready=True, why=None)
                log.info("web search: local SearXNG at %s%s (stops when OpenTrain does)", LOCAL,
                         ", with WARP and Tor routes" if routes else "")
                return
            time.sleep(1)
        raise RuntimeError("SearXNG started but did not answer within a minute")
    except Exception as exc:  # noqa: BLE001 - search goes on without it
        _let_go()
        _state.update(failed_at=time.monotonic(), why=str(exc))
        log.info("web search: DuckDuckGo only, no local SearXNG (%s); trying again in %d minutes", exc, RETRY // 60)
    finally:
        _state["starting"] = False


atexit.register(_let_go)


def address(spawn: bool = True, wait: float = 0.0) -> str | None:
    """The SearXNG to ask, or None. Starts the local one when it is not up; ``wait``: seconds to wait for it to
    answer (a search passes ``WAIT``; the server's start passes 0 and goes on)."""
    env = (os.environ.get("OPENTRAIN_SEARXNG") or "").strip()
    if not enabled():
        return None
    if env:
        return env.rstrip("/")
    if _state["ready"]:
        return LOCAL
    with _lock:
        failed = float(_state["failed_at"] or 0)
        if failed and time.monotonic() - failed < RETRY:
            return None
        if not spawn:
            return None
        if not _state["starting"]:
            _state["starting"] = True
            threading.Thread(target=_start, name="opentrain-searxng", daemon=True).start()
    end = time.monotonic() + wait
    while _state["starting"] and time.monotonic() < end:
        time.sleep(0.25)
    return LOCAL if _state["ready"] else None


def warm() -> None:
    """Start the local SearXNG in the background when the server starts, so the first search finds it up."""
    try:
        address()
    except Exception as exc:  # noqa: BLE001 - search starts it again
        log.info("web search: could not start SearXNG yet (%s)", exc)


def status() -> str:
    """One line for a search result: why the web came only from DuckDuckGo."""
    if (os.environ.get("OPENTRAIN_SEARXNG") or "").strip().lower() in ("off", "0", "false", "no"):
        return "SearXNG is off (OPENTRAIN_SEARXNG=off)"
    if not enabled():
        return "SearXNG is off (the person turned it off)"
    if _state["starting"]:
        return "local SearXNG is still starting (the first start downloads ~380 MB)"
    if _state["why"]:
        return f"no local SearXNG: {_state['why']}"
    return "no local SearXNG"


def engines() -> dict[str, object]:
    """What web search is using right now, for the person: ``{engines, note, on}``. Never starts anything."""
    env = (os.environ.get("OPENTRAIN_SEARXNG") or "").strip()
    if enabled() and env and env.lower().startswith("http"):
        return {"on": True, "engines": "SearXNG (yours) + DuckDuckGo", "note": f"your SearXNG at {env}"}
    if enabled() and _state["ready"] and not _answers(LOCAL, timeout=0.5):
        lost()  # the status says what is really running
    if enabled() and _state["ready"]:
        via = "; Google CSE and Brave through Cloudflare WARP, DuckDuckGo through Tor" if _state.get("routes") else ""
        return {"on": True, "engines": "SearXNG + DuckDuckGo",
                "note": f"local SearXNG in Docker ({NAME}, 127.0.0.1:{PORT}{via}); it stops when OpenTrain does"}
    return {"on": enabled(), "engines": "DuckDuckGo only", "note": status()}
