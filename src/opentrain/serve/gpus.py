"""Everything OpenTrain has running on a GPU or a paid session, on every connected provider, and a clean
way to stop it.

Three pieces:

* A registry (``<data home>/gpus.json``) of what OpenTrain itself started: a Modal training app, a
  RunPod pod, a deployed serving app. It is written when the thing starts and cleared when OpenTrain
  stops it, so after a crash it says what may still be running and which job it belonged to.
* ``inventory``: what is running now, asked of each provider (free calls: ``modal app list``, RunPod's
  ``GET /v2/pods``) plus local processes (training workers, local servers, samplers), with the price
  per hour where it is known.
* ``stop`` / ``reconcile``: stop one item, or, at server start, stop the training GPUs whose job is
  over (finished, failed, cancelled, or its worker is gone). Serving apps are never stopped on their
  own: they scale to zero (Modal) or delete themselves when idle (RunPod); ``opentrain gpus --stop``
  stops them on request.

Nothing here starts anything. Provider facts and lifecycles: docs/providers/.
"""

from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import threading
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

_lock = threading.Lock()
TERMINAL = ("succeeded", "failed", "cancelled")


@dataclass
class Running:
    provider: str  # modal | runpod | fireworks | tinker | local
    kind: str  # training | serving | sampler | worker
    id: str  # provider id (Modal app id, RunPod pod id) or "pid:<n>"
    name: str
    state: str  # running | idle (scaled to zero, costs nothing) | starting
    usd_per_hour: float | None = None  # None: billed per token, or unknown
    job_id: str | None = None
    tracked: bool = False  # OpenTrain started it and remembers doing so
    orphan: bool = False  # tracked, and its job is over: nothing should be using it
    detail: str = ""
    extra: dict[str, Any] = field(default_factory=dict)

    @property
    def billing(self) -> bool:
        return self.state != "idle"

    def public(self) -> dict[str, Any]:
        return {**asdict(self), "billing": self.billing}


# ---------------------------------------------------------------- registry


def _path() -> Path:
    from opentrain.server.service import data_home

    return Path(os.environ.get("OPENTRAIN_GPUS_FILE") or data_home() / "gpus.json")


def registry() -> dict[str, dict[str, Any]]:
    try:
        return json.loads(_path().read_text())
    except (OSError, ValueError):
        return {}


def _write(d: dict[str, dict[str, Any]]) -> None:
    p = _path()
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(f"{p.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    tmp.write_text(json.dumps(d, indent=1))
    tmp.replace(p)


def remember(provider: str, kind: str, rid: str, **info: Any) -> None:
    """Record that OpenTrain started ``rid`` (before anything can go wrong with it)."""
    if not rid:
        return
    with _lock:
        d = registry()
        d[rid] = {"provider": provider, "kind": kind, "since": time.time(), **info}
        _write(d)


def forget(rid: str | None) -> None:
    if not rid:
        return
    with _lock:
        d = registry()
        if d.pop(rid, None) is not None:
            _write(d)


# ---------------------------------------------------------------- stopping, per provider


def modal_stop(app_id: str, *, retries: int = 2) -> tuple[bool, str]:
    """``modal app stop -y``: without ``-y`` the CLI asks for confirmation and, with no terminal (a
    detached worker), aborts without stopping anything. An app already stopped counts as stopped."""
    last = ""
    for attempt in range(retries + 1):
        try:
            p = subprocess.run([sys.executable, "-m", "modal", "app", "stop", "-y", app_id], capture_output=True,
                               text=True, timeout=120, stdin=subprocess.DEVNULL)
        except (OSError, subprocess.TimeoutExpired) as exc:
            last = f"{type(exc).__name__}: {exc}"
        else:
            out = (p.stdout + p.stderr).strip()
            if p.returncode == 0 or "already stopped" in out.lower():
                return True, f"Modal app {app_id} stopped"
            if "no app with name" in out.lower() or "not found" in out.lower():
                return True, f"Modal app {app_id} is gone"
            last = out[-300:]
        if attempt < retries:
            time.sleep(3 * (attempt + 1))
    return False, f"could not stop Modal app {app_id}: {last}"


def runpod_terminate(pod_id: str, *, retries: int = 2) -> tuple[bool, str]:
    """``DELETE /v2/pods/{id}`` terminates the pod (stopping would keep billing its disk). 204: deleted;
    404: already gone. Anything else is retried, then reported."""
    from opentrain.recipes.backends import runpod_backend as rp

    last = ""
    for attempt in range(retries + 1):
        try:
            code, out = rp._api("DELETE", f"/pods/{pod_id}")
        except Exception as exc:  # noqa: BLE001 - offline or no key: say so, do not pretend
            code, out = 0, {"error": f"{type(exc).__name__}: {exc}"}
        if code in (200, 202, 204):
            return True, f"RunPod pod {pod_id} terminated"
        if code == 404:
            return True, f"RunPod pod {pod_id} is gone"
        last = f"HTTP {code} {str(out)[:200]}"
        if attempt < retries:
            time.sleep(3 * (attempt + 1))
    return False, f"could not terminate RunPod pod {pod_id}: {last}"


def kill_group(pid: int, *, grace: float = 10.0) -> tuple[bool, str]:
    """SIGTERM a detached worker's process group (it was started in its own session, so the group id is
    its pid), wait, then SIGKILL. The worker's own cleanup (closing a remote session) runs on SIGTERM."""
    from opentrain.recipes.backends import pid_alive  # reaps a child of ours first, so an exited one is not "alive"

    if not pid_alive(pid):
        return True, f"process {pid} is not running"
    for sig in (signal.SIGTERM, signal.SIGKILL):
        try:
            os.killpg(pid, sig)
        except ProcessLookupError:
            return True, f"process {pid} stopped"
        except PermissionError:
            try:
                os.kill(pid, sig)
            except OSError as exc:
                return False, f"could not signal process {pid}: {exc}"
        end = time.time() + (grace if sig == signal.SIGTERM else 3)
        while time.time() < end:
            if not pid_alive(pid):
                return True, f"process {pid} stopped"
            time.sleep(0.2)
    return (not pid_alive(pid)), f"process {pid} {'stopped' if not pid_alive(pid) else 'did not stop'}"


def modal_gone(app_id: str, timeout: float = 30.0) -> bool | None:
    """True once Modal lists the app as stopped (or no longer lists it); False if it is still up after
    ``timeout``; None when Modal could not be asked. Stopping one container is not this: the app stays
    deployed and Modal starts another."""
    deadline = time.time() + timeout
    while True:
        apps = _modal_apps()
        if apps is None:
            return None
        app = next((a for a in apps if a.get("app_id") == app_id or a.get("description") == app_id), None)
        if app is None or app.get("state") in ("stopped", "stopping"):
            return True
        if time.time() >= deadline:
            return False
        time.sleep(3)


def stop(item: Running, *, how: str = "stopped on request") -> tuple[bool, str]:
    if item.provider == "modal":
        ok, msg = modal_stop(item.id)
        if ok:
            gone = modal_gone(item.id)
            if gone is False:
                ok, msg = False, f"asked Modal to stop app {item.id}, but it is still listed as running"
            elif gone is None:
                msg += " (Modal could not be asked to confirm)"
        if ok and item.kind == "serving":
            from opentrain.recipes.backends.modal_backend import serving_stopped

            serving_stopped(item.name, how)  # no job deploys it again unless the person asks
    elif item.provider == "runpod":
        ok, msg = runpod_terminate(item.id)
    elif item.id.startswith("pid:"):
        ok, msg = kill_group(int(item.id[4:]))
    else:
        return False, f"nothing to stop for {item.provider} {item.id} (billed per token; no machine is held)"
    if ok:
        forget(item.id)
    return ok, msg


def release_job(job: dict[str, Any], log: Callable[[str], None] | None = None) -> list[str]:
    """Stop whatever GPU a training job still holds (its Modal app or RunPod pod). For a job whose worker
    died or that was cancelled while nothing was following it. Returns what happened, one line each."""
    out = []
    if job.get("modal_app"):
        out.append(modal_stop(job["modal_app"])[1])
        forget(job["modal_app"])
    if job.get("pod") and not str(job.get("checkpoint") or "").startswith("runpod://"):
        out.append(runpod_terminate(job["pod"])[1])
        forget(job["pod"])
    for line in out:
        if log:
            log(line)
    return out


# ---------------------------------------------------------------- what is running


def _modal_apps() -> list[dict[str, Any]] | None:
    """Every app in the Modal workspace in use (a free listing call); None when Modal is not set up here."""
    from opentrain.recipes.backends.modal_backend import configured

    if not configured()[0]:
        return None
    try:
        p = subprocess.run([sys.executable, "-m", "modal", "app", "list", "--json"], capture_output=True, text=True,
                           timeout=60, stdin=subprocess.DEVNULL)
        return json.loads(p.stdout) if p.returncode == 0 else None
    except (OSError, subprocess.TimeoutExpired, ValueError):
        return None


def _runpod_pods() -> list[dict[str, Any]] | None:
    from opentrain.recipes.backends import runpod_backend as rp

    if not rp.api_key():
        return None
    pods, cursor = [], None
    for _ in range(20):
        try:
            code, out = rp._api("GET", "/pods" + (f"?cursor={cursor}" if cursor else ""), timeout=30)
        except Exception:  # noqa: BLE001
            return None
        if code != 200 or not isinstance(out, dict):
            return None
        pods += out.get("pods") or []
        page = out.get("pagination") or {}
        if not page.get("hasNextPage") or not page.get("nextCursor"):
            break
        cursor = page["nextCursor"]
    return pods


def _job_over(entry: dict[str, Any]) -> bool | None:
    """True when the job a registry entry belongs to is over (or its worker is gone); None if unknown."""
    from opentrain.recipes.backends import JobStore, pid_alive

    state, jid = entry.get("state_dir"), entry.get("job_id")
    if not state or not jid:
        return None
    try:
        job = JobStore(Path(state)).load(jid)
    except (KeyError, OSError, ValueError):
        return True  # the job file is gone: nothing follows this GPU any more
    return job.get("state") in TERMINAL or not pid_alive(job.get("pid"))


def _modal_items(apps: list[dict[str, Any]], reg: dict[str, dict[str, Any]]) -> list[Running]:
    from opentrain.recipes.backends import modal_backend as mb

    by_slug = {f"opentrain-serve-{mb._slug(base)}": base for base in mb._deployments()}
    items = []
    for a in apps:
        name = a.get("description") or ""
        if not name.startswith("opentrain-") or a.get("state") in ("stopped", "stopping"):
            continue
        try:
            tasks = int(a.get("tasks") or 0)
        except (TypeError, ValueError):
            tasks = 0
        entry = reg.get(a.get("app_id", ""), {})
        serving = name.startswith("opentrain-serve-")
        if serving:
            base = by_slug.get(name)
            per_h = round(tasks * mb.rate(mb.serving_gpu(base)) * 3600, 2) if (base and tasks) else (0.0 if not tasks else None)
            state = "running" if tasks else "idle"
            detail = (f"{base or name}: {tasks} container(s) up" if tasks else
                      f"{base or name}: scaled to zero (deployed, costs nothing until a request)")
        else:
            per_h = entry.get("usd_per_hour")
            state = "running" if tasks else "starting"
            detail = f"training app, {tasks} container(s)"
        item = Running("modal", "serving" if serving else "training", a.get("app_id", ""), name, state,
                       usd_per_hour=per_h, job_id=entry.get("job_id"), tracked=bool(entry), detail=detail,
                       extra={"created_at": a.get("created_at"), "modal_state": a.get("state")})
        if entry and not serving and _job_over(entry):
            item.orphan = True
        items.append(item)
    return items


def _runpod_items(pods: list[dict[str, Any]], reg: dict[str, dict[str, Any]]) -> list[Running]:
    items = []
    for p in pods:
        name = p.get("name") or ""
        if not name.startswith("opentrain-") or p.get("status") in ("TERMINATED", "EXITED"):
            continue
        entry = reg.get(p.get("id", ""), {})
        serving = name.startswith("opentrain-serve-") or entry.get("kind") == "serving"
        per_h = p.get("cost") if isinstance(p.get("cost"), (int, float)) else entry.get("usd_per_hour")
        status = str(p.get("status") or "?")
        item = Running("runpod", "serving" if serving else "training", p.get("id", ""), name,
                       "running" if status == "RUNNING" else ("idle" if status in ("STOPPED", "PAUSED") else "starting"),
                       usd_per_hour=per_h, job_id=entry.get("job_id"), tracked=bool(entry),
                       detail=f"{(p.get('gpu') or {}).get('id', '?')} · {status}"
                              + (" · deletes itself after 15 idle minutes" if serving else ""),
                       extra={"created_at": p.get("createdAt")})
        if entry and not serving and _job_over(entry):
            item.orphan = True
        items.append(item)
    return items


def _processes() -> list[tuple[int, str]]:
    try:
        p = subprocess.run(["ps", "-axo", "pid=,command="], capture_output=True, text=True, timeout=10)
    except (OSError, subprocess.TimeoutExpired):
        return []
    out = []
    for line in p.stdout.splitlines():
        pid, _, cmd = line.strip().partition(" ")
        if pid.isdigit():
            out.append((int(pid), cmd))
    return out


WORKERS = {"opentrain.recipes.backends.local": ("local", "training"), "opentrain.recipes.backends.tinker_worker": ("tinker", "training"),
           "opentrain.recipes.backends.fireworks_worker": ("fireworks", "training"),
           "opentrain.recipes.backends.fireworks_sampler": ("fireworks", "sampler"),
           "opentrain.recipes.backends.modal_backend": ("modal", "worker"), "opentrain.recipes.backends.runpod_backend": ("runpod", "worker")}


def _local_items(procs: list[tuple[int, str]]) -> list[Running]:
    items = []
    for pid, cmd in procs:
        for mod, (provider, kind) in WORKERS.items():
            if f"-m {mod} " in cmd + " " or cmd.rstrip().endswith(f"-m {mod}"):
                job = Path(cmd.split()[-1]).stem if cmd.split()[-1].endswith(".json") else None
                note = {"local": "this machine's GPU or CPU", "tinker": "billed per token while it trains",
                        "fireworks": "billed per token; its remote session closes when it exits",
                        "modal": "follows a Modal app (listed separately)",
                        "runpod": "follows a RunPod pod (listed separately)"}[provider]
                items.append(Running(provider if provider != "local" else "local", kind if kind != "worker" else "worker",
                                     f"pid:{pid}", mod.rsplit(".", 1)[-1], "running", usd_per_hour=None,
                                     job_id=job, tracked=True, detail=note))
                break
        else:
            if ("vllm" in cmd and "serve" in cmd and "opentrain-" in cmd) or ("mlx_lm.server" in cmd and "--adapter-path" in cmd):
                items.append(Running("local", "serving", f"pid:{pid}", cmd.split()[0].rsplit("/", 1)[-1], "running",
                                     detail="a local model server OpenTrain started (opentrain model serve)"))
    return items


def inventory(*, providers: tuple[str, ...] = ("modal", "runpod", "local")) -> tuple[list[Running], list[str]]:
    """What is running now, and a note per provider that could not be asked (offline, not connected)."""
    reg = registry()
    items: list[Running] = []
    notes: list[str] = []
    unasked: set[str] = set()  # providers that could not be asked (their notes start with the name)
    if "modal" in providers:
        apps = _modal_apps()
        if apps is None:
            notes.append("modal: not signed in here, or the listing failed")
            unasked.add("modal")
        else:
            items += _modal_items(apps, reg)
    if "runpod" in providers:
        pods = _runpod_pods()
        if pods is None:
            notes.append("runpod: no key connected, or the listing failed")
            unasked.add("runpod")
        else:
            items += _runpod_items(pods, reg)
    if "local" in providers:
        items += _local_items(_processes())
    for rid, entry in reg.items():  # remembered, but its provider could not be asked: show it as unknown
        if entry.get("provider") in unasked:
            items.append(Running(entry["provider"], entry.get("kind", "?"), rid, entry.get("name", rid), "unknown",
                                 usd_per_hour=entry.get("usd_per_hour"), job_id=entry.get("job_id"), tracked=True,
                                 detail="started by OpenTrain; its provider could not be asked just now"))
    return items, notes


def reconcile(*, stop_orphans: bool = True, log: Callable[[str], None] = lambda _: None) -> list[str]:
    """At server start: stop the training GPUs whose job is over (they bill for nothing), drop registry
    entries the provider no longer has, and say what else is up. Never stops a serving app."""
    lines: list[str] = []
    items, notes = inventory()
    seen = {i.id for i in items}
    for rid, entry in registry().items():
        if entry.get("provider") in ("modal", "runpod") and rid not in seen and not any(
                n.startswith(entry["provider"]) for n in notes):
            forget(rid)  # the provider says it is gone
    for it in items:
        if it.orphan and stop_orphans:
            ok, msg = stop(it)
            lines.append(f"stopped a leftover {it.provider} training GPU (job {it.job_id} is over): {msg}" if ok else msg)
        elif it.billing and it.state != "unknown" and it.kind in ("training", "serving") and it.provider in ("modal", "runpod"):
            price = f" (${it.usd_per_hour:.2f}/h)" if isinstance(it.usd_per_hour, (int, float)) else ""
            lines.append(f"{it.provider} {it.kind} {it.name} is up{price}: {it.detail}")
    for line in lines:
        log(line)
    return lines


# ---------------------------------------------------------------- the command


def format_table(items: list[Running], notes: list[str]) -> str:
    if not items:
        body = "Nothing OpenTrain started is running."
    else:
        rows = []
        for it in items:
            price = (f"${it.usd_per_hour:.2f}/h" if isinstance(it.usd_per_hour, (int, float))
                     else ("per token" if it.provider in ("tinker", "fireworks") else "?"))
            flag = " LEFTOVER" if it.orphan else ""
            rows.append(f"  {it.provider:<9} {it.kind:<9} {it.state:<8} {price:>10}  {it.name} [{it.id}]"
                        f"{' job ' + it.job_id if it.job_id else ''}{flag}\n      {it.detail}")
        billing = [i for i in items if i.billing and isinstance(i.usd_per_hour, (int, float))]
        total = sum(i.usd_per_hour or 0 for i in billing)
        body = "\n".join(rows) + (f"\n\n  about ${total:.2f}/hour across what is up now" if billing else "")
    return body + ("".join(f"\n  ({n})" for n in notes) if notes else "")


def cmd(args: Any) -> int:
    items, notes = inventory()
    print(format_table(items, notes))
    if getattr(args, "json", False):
        print(json.dumps({"items": [i.public() for i in items], "notes": notes}, indent=1))
    if not getattr(args, "stop", False):
        if any(i.billing for i in items):
            print("\nStop all of it: opentrain gpus --stop")
        return 0
    targets = [i for i in items if i.billing or i.provider in ("modal", "runpod")]
    if not targets:
        return 0
    print()
    failed = 0
    for it in targets:
        if it.kind == "worker":
            continue  # its machine is listed on its own line and stopped there
        ok, msg = stop(it, how="stopped with `opentrain gpus --stop`")
        failed += not ok
        print(("  ok    " if ok else "  FAILED ") + msg)
    if failed:
        print("\nSome could not be stopped. Check the provider's console; docs/providers/ says how.")
    return 1 if failed else 0
