"""Everything OpenTrain has running on a GPU or a paid session, on every connected provider, and a clean
way to stop it.

Three pieces:

* A registry (``<data home>/gpus.json``) of what OpenTrain itself started: a Modal training app, a
  RunPod pod, a Colab session, a deployed serving app, and a Modal app an agent's command job started (``ModalWatch``),
  each with its job and project. It is written when the thing starts and cleared when OpenTrain
  stops it, so after a crash it says what may still be running and which job it belonged to. Servers
  of every OpenTrain process on this machine write it, so each change is made under a file lock.
* ``inventory``: what is running now, asked of each provider (free calls: ``modal app list``, RunPod's
  ``GET /v2/pods``, ``colab sessions``) plus local processes (training workers, local servers, samplers), with the price
  per hour where it is known.
* ``stop`` / ``reconcile``: stop one item, or, at server start, stop the training GPUs whose job is
  over (finished, failed, cancelled, or its worker is gone). Serving apps are never stopped on their
  own: they scale to zero (Modal) or delete themselves when idle (RunPod); ``opentrain gpus --stop``
  stops them on request.

Nothing here starts anything. Provider facts and lifecycles: docs/providers/.
"""

from __future__ import annotations

import contextlib
import json
import os
import re
import signal
import subprocess
import sys
import threading
import time
from collections.abc import Callable, Iterable, Iterator
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

TERMINAL = ("succeeded", "failed", "cancelled")



def _runpod_idle_minutes() -> float:
    """The idle time a RunPod serving pod deletes itself after (``OPENTRAIN_RUNPOD_IDLE`` seconds, default 900),
    as this machine sets it for the pods it starts."""
    from opentrain.recipes.backends.runpod_backend import idle_seconds

    return round(idle_seconds() / 60, 1)

@dataclass
class Running:
    provider: str  # modal | runpod | colab | fireworks | tinker | local
    kind: str  # training | serving | command | sampler | worker | app (a Modal app no record here explains)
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

    @property
    def owner_known(self) -> bool:
        """False for a Modal app no record here explains: listed, in no job's cost, not among what a stop of all takes.
        (``opentrain gpus --stop`` does take one named opentrain-*: another home on this account started it.)"""
        return self.tracked or self.provider != "modal"

    def public(self) -> dict[str, Any]:
        return {**asdict(self), "billing": self.billing, "owner_known": self.owner_known}


# ---------------------------------------------------------------- registry


def _path() -> Path:
    """The registry of GPUs this OpenTrain started. A home of its own (``OPENTRAIN_HOME``: a benchmark, a test
    run, a second install) keeps its own, so its server never prunes or lists another install's GPUs; the
    default home keeps the machine-wide file it always had."""
    from opentrain.server.service import data_home

    if os.environ.get("OPENTRAIN_GPUS_FILE"):
        return Path(os.environ["OPENTRAIN_GPUS_FILE"])
    if os.environ.get("OPENTRAIN_HOME"):
        from opentrain.kernel.home import home

        return home() / "gpus.json"
    return data_home() / "gpus.json"


@contextlib.contextmanager
def locked(path: Path) -> Iterator[None]:
    """One writer at a time for a small state file, across threads and processes (two servers on one
    machine): flock is per open file, so it keeps two threads of one process apart too."""
    from opentrain.kernel.filelock import lock, unlock

    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path.with_name(path.name + ".lock"), "w") as fh:
        lock(fh)
        try:
            yield
        finally:
            unlock(fh)


def registry() -> dict[str, dict[str, Any]]:
    try:
        return json.loads(_path().read_text())
    except (OSError, ValueError):
        return {}


def _registry_known() -> dict[str, dict[str, Any]] | None:
    """The registry, or None when it is missing or could not be read: an absence there is then no evidence (a
    worker that started a GPU wrote it, so a missing file means something else is wrong)."""
    p = _path()
    if not p.exists():
        return None
    try:
        return json.loads(p.read_text())
    except (OSError, ValueError):
        return None


def _write(d: dict[str, dict[str, Any]]) -> None:
    p = _path()
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(f"{p.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    tmp.write_text(json.dumps(d, indent=1))
    tmp.replace(p)


def modal_env() -> str:
    """The Modal environment this process uses ("": the workspace's default)."""
    return os.environ.get("MODAL_ENVIRONMENT", "")


def remember(provider: str, kind: str, rid: str, **info: Any) -> None:
    """Record that OpenTrain started ``rid`` (before anything can go wrong with it). A Modal app keeps the
    environment and the profile it was started in: a server running with others must still list and stop it there."""
    if not rid:
        return
    if provider == "modal":
        from opentrain.serve.modal_account import current

        info.setdefault("environment", modal_env())
        info.setdefault("modal_profile", current())
    with locked(_path()):
        d = registry()
        d[rid] = {"provider": provider, "kind": kind, "since": time.time(), **info}
        _write(d)


def _env_of(app: str) -> str | None:
    """The Modal environment an app was started in, from its registry entry (None: not recorded)."""
    entry = registry().get(app) or {}
    return entry.get("environment") if entry.get("provider") == "modal" else None


def _in_account_of(app: str) -> contextlib.AbstractContextManager[None]:
    """Modal calls about an app go to the account it was started in: the caller's (``using``), else its registry
    entry's. Another account has no such app, which reads as stopped."""
    from opentrain.serve.modal_account import pinned, using

    return using(pinned() or (registry().get(app) or {}).get("modal_profile"))


def _modal(args: list[str], environment: str | None, timeout: float) -> subprocess.CompletedProcess:
    """``python -m modal <args>`` in ``environment``: None, this process's; "", the workspace's default (the
    CLI is run without MODAL_ENVIRONMENT); else that one. In the account of the job it is for (``modal_account``)."""
    from opentrain.serve.modal_account import cli_env

    env = None
    if environment:
        args = [*args, "-e", environment]
    elif environment == "" and "MODAL_ENVIRONMENT" in os.environ:
        env = {k: v for k, v in os.environ.items() if k != "MODAL_ENVIRONMENT"}
    return subprocess.run([sys.executable, "-m", "modal", *args], capture_output=True, text=True, timeout=timeout,
                          stdin=subprocess.DEVNULL, env=cli_env(env))


def forget(rid: str | None) -> None:
    if not rid:
        return
    with locked(_path()):
        d = registry()
        if d.pop(rid, None) is not None:
            _write(d)


def _mark(rid: str, **info: Any) -> None:
    with locked(_path()):
        d = registry()
        if rid in d:
            d[rid].update(info)
            _write(d)


def modal_stopped(state: Any) -> bool:
    """Whether a state from ``modal app list`` means the app is stopped or on its way there: Modal prints
    "stopped" and "stopping..." (with the dots, so a check for exactly "stopping" never matches)."""
    return str(state or "").strip().lower().startswith("stop")


MODAL_APP_REF = re.compile(r"\b(ap-[A-Za-z0-9]{6,})\b|/deployed/([\w.-]+)")
"""How Modal names an app in what it prints: its id (``View run at .../ap-…``) or its deployed name
(``.../deployed/<name>``)."""

def own_work(app_id: str, name: str, reg: dict[str, dict[str, Any]]) -> bool:
    """An app OpenTrain started for its own work, billed to the job that started it where it starts: a training or
    eval app (registered under its id when it started, as another kind than a command's) or a model server
    (recorded under its name when deployed). Told by those records, never by the app's name."""
    entry = reg.get(app_id) or {}
    if entry and entry.get("kind") != "command":
        return True
    from opentrain.recipes.backends import modal_backend as mb

    try:
        return name in {mb.app_name(base) for base in mb._deployments()}
    except Exception:  # noqa: BLE001 - no deployments record: no server deployed from here
        return False


MODAL_APP_PAGE = re.compile(r"modal\.com/apps/[^/\s]+/[^/\s]+/(?:(ap-[A-Za-z0-9]{6,})|deployed/([\w.-]+))")
"""The page Modal's client prints for an app it has just started (its id) or deployed (its name). An id in any other
words, such as a listing's, may be one the job only looked up."""


def app_pages(text: str) -> set[str]:
    """The app ids and deployed names in the pages Modal's client printed in ``text``."""
    return {app_id or name for app_id, name in MODAL_APP_PAGE.findall(text)}


def linked(app: dict[str, Any], launched: Iterable[str], printed: set[str]) -> bool:
    """Whether a job started this app of Modal's list: it has a name OpenTrain's launcher made for that job alone
    (``managed_job.app_names``), or the job's output has its page. Modal's client folds a long line, so an id may be
    printed without its end."""
    aid, name = app.get("app_id") or "", app.get("description") or ""
    return name in launched or name in printed or any(p.startswith("ap-") and aid.startswith(p) for p in printed)


class ModalWatch:
    """The Modal apps a command job starts, by what links them to it (``linked``), never by when they appeared or what
    else ran then. The workspace's app list (a free call) is read before the command runs, so a page the job prints of
    an app that was already there is not taken for one it started. Never an app another job claimed first, nor one
    OpenTrain started for its own work (``own_work``). An app with no link is no job's: ``inventory`` lists it as
    "owner not known"."""

    EVERY = 60.0

    def __init__(self, job_id: str, state_dir: str, usd_per_hour: float | None = None,
                 log: Callable[[str], None] = lambda _: None, on_claim: Callable[[list[str]], None] | None = None,
                 meter: Any = None, launched: Iterable[str] = (), taken: Callable[[], set[str]] = set):
        from opentrain.kernel.metering import Meter

        self.job_id, self.state_dir, self.usd_per_hour, self.log = job_id, state_dir, usd_per_hour, log
        self.on_claim = on_claim  # told the apps claimed so far, as soon as one is (a restart then knows them)
        self.before: set[str] | None = None
        self.claimed: list[str] = []
        self.launched = tuple(launched)  # the names OpenTrain's launcher gave this job's apps
        self.taken = taken  # the apps other jobs have on their record, stopped ones too (the registry drops those)
        self.printed: set[str] = set()  # the app pages the job's own output printed
        self.checked = 0.0
        self.meter = meter or Meter()  # the claimed apps' containers, from Modal's own start times (kernel.metering)

    def start(self) -> ModalWatch:
        apps = _modal_apps()
        self.before = {a.get("app_id") for a in apps} if apps is not None else None
        self.checked = time.time()
        return self

    def line(self, text: str) -> None:
        """A line of the job's own output."""
        self.printed |= app_pages(text)

    def check(self, force: bool = False) -> list[str]:
        """Claim the apps linked to this job since the last look (at most once a minute unless ``force``)."""
        if not (self.launched or self.printed or self.claimed) or (
                not force and time.time() - self.checked < self.EVERY):
            return []
        self.checked = time.time()
        apps = _modal_apps() or []
        reg, taken = registry(), self.taken()
        new = []
        for a in apps:
            aid, name = a.get("app_id") or "", a.get("description") or ""
            if not aid or aid in self.claimed or aid in taken or own_work(aid, name, reg):
                continue
            if name not in self.launched and (self.before is None or aid in self.before
                                              or not linked(a, (), self.printed)):
                continue
            if reg.get(aid, {}).get("job_id") not in (None, self.job_id):
                continue  # another job's command started it
            self.claimed.append(aid)
            new.append(aid)
            if not modal_stopped(a.get("state")):
                remember("modal", "command", aid, name=name, job_id=self.job_id, state_dir=self.state_dir,
                         usd_per_hour=self.usd_per_hour)
            self.log(f"Modal app {name or aid} [{aid}] was started by this run: `opentrain gpus` lists it, and its "
                     "real bill replaces the estimate")
        for aid in new:
            self.meter.add(aid)
        if new and self.on_claim is not None:
            self.on_claim(list(self.claimed))
        if self.claimed:  # every container of every claimed app, from the start Modal reports for it
            self.meter.sample()
        return new

    def finish(self) -> list[str]:
        """The job ended: claim what is left, and say which of its apps still run (leftovers until stopped)."""
        self.check(force=True)
        if not self.claimed:
            return []
        apps = {a.get("app_id"): a for a in _modal_apps() or []}
        up = [aid for aid in self.claimed if aid in apps and not modal_stopped(apps[aid].get("state"))]
        for aid in self.claimed:
            _mark(aid, ended=time.time())
        if up:
            self.log(f"the run ended, but Modal app(s) it started are still up and bill to this run until they stop: {', '.join(up)}. "
                     "Stop them with gpu_stop (or `opentrain gpus --stop`) unless they should keep running")
        return up


# ---------------------------------------------------------------- stopping, per provider


def _tasks(app: dict[str, Any]) -> int:
    try:
        return int(str(app.get("tasks") or 0).strip() or 0)
    except ValueError:
        return 0


def app_not_found(out: str, app_id: str) -> bool:
    """Modal's own word that this app does not exist: "No App with name '<name>' found" for a name, or a
    not-found error naming the app id. Any other "not found" (an environment, a profile, a token) says nothing
    about the app, and taking it for "gone" would leave a GPU billing."""
    if re.search(r"no app with name '[^']*' found", out, re.I):
        return True
    return any(app_id in line and re.search(r"\bnot found\b", line, re.I) and "environment" not in line.lower()
               for line in out.splitlines())


def modal_stop(app_id: str, *, environment: str | None = None, retries: int = 2) -> tuple[bool, str]:
    """``modal app stop -y``: without ``-y`` the CLI asks for confirmation and, with no terminal (a
    detached worker), aborts without stopping anything. An app already stopped counts as stopped.
    ``environment``: the Modal environment it runs in (default: the one its registry entry recorded)."""
    env = environment if environment is not None else _env_of(app_id)
    last = ""
    for attempt in range(retries + 1):
        try:
            with _in_account_of(app_id):
                p = _modal(["app", "stop", "-y", app_id], env, 120)
        except (OSError, subprocess.TimeoutExpired) as exc:
            last = f"{type(exc).__name__}: {exc}"
        else:
            out = (p.stdout + p.stderr).strip()
            if p.returncode == 0 or "already stopped" in out.lower():
                return True, f"Modal app {app_id} stopped"
            if app_not_found(out, app_id):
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


def colab_stop(name: str, endpoint: str | None = None, before: list[str] | None = None) -> tuple[bool, str]:
    """``colab stop -s``: the session is over when Colab says so, or no longer knows it."""
    from opentrain.recipes.backends import colab_backend

    return colab_backend.stop_session(name, endpoint, before)


def kill_group(pid: int, *, grace: float = 10.0) -> tuple[bool, str]:
    """SIGTERM the process group ``pid`` is in (a detached worker leads its own; a server ``uv run`` started is in
    uv's), wait, then SIGKILL. The worker's own cleanup (closing a remote session) runs on SIGTERM. A process in
    this one's own group is signalled alone."""
    from opentrain.recipes.backends import pid_alive  # reaps a child of ours first, so an exited one is not "alive"

    if not pid_alive(pid):
        return True, f"process {pid} is not running"
    try:
        group = os.getpgid(pid)
    except ProcessLookupError:
        return True, f"process {pid} stopped"
    for sig in (signal.SIGTERM, signal.SIGKILL):
        try:
            if group == os.getpgrp():
                os.kill(pid, sig)
            else:
                os.killpg(group, sig)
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


def modal_gone(app_id: str, timeout: float = 30.0, environment: str | None = None) -> bool | None:
    """True once Modal lists the app as stopped (or no longer lists it); False if it is still up after
    ``timeout``; None when Modal could not be asked. Stopping one container is not this: the app stays
    deployed and Modal starts another. Listed in the app's own environment."""
    env = environment if environment is not None else _env_of(app_id)
    deadline = time.time() + timeout
    while True:
        with _in_account_of(app_id):
            apps = _modal_apps(env) if env not in (None, modal_env()) else _modal_apps()
        if apps is None:
            return None
        app = next((a for a in apps if a.get("app_id") == app_id or a.get("description") == app_id), None)
        if app is None or modal_stopped(app.get("state")):
            return True
        if time.time() >= deadline:
            return False
        time.sleep(3)


def confirm_modal_stopped(app_id: str, msg: str, environment: str | None = None) -> tuple[bool, str, bool]:
    """After ``modal app stop`` said yes: ``(ok, msg, confirmed)``. Stopping can leave the app deployed, so a
    yes alone is not a release: still listed as running is a failure. When Modal cannot be asked, the stop
    counts but is not confirmed, and the caller keeps its registry entry so the next ``reconcile`` checks it."""
    gone = modal_gone(app_id, **({"environment": environment} if environment is not None else {}))
    if gone is False:
        return False, f"asked Modal to stop app {app_id}, but it is still listed as running", False
    if gone is None:
        return True, msg + " (Modal could not be asked to confirm; the next reconcile checks)", False
    return True, msg, True


def stop(item: Running, *, how: str = "stopped on request") -> tuple[bool, str]:
    if item.provider == "modal":
        from opentrain.serve.modal_account import pinned, using

        env = item.extra.get("environment")  # listed in another environment: stopped there
        kw = {"environment": env} if env is not None else {}
        with using(pinned() or item.extra.get("modal_profile")):  # and in the account it was listed in
            ok, msg = modal_stop(item.id, **kw)
            confirmed = ok
            if ok:
                ok, msg, confirmed = confirm_modal_stopped(item.id, msg, **kw)
        if ok and item.kind == "serving":
            from opentrain.recipes.backends.modal_backend import serving_stopped

            serving_stopped(item.name, how)  # no job deploys it again unless the person asks
    elif item.provider == "runpod":
        ok, msg = runpod_terminate(item.id)
        confirmed = ok
    elif item.provider == "colab":
        ok, msg = colab_stop(item.id, item.extra.get("endpoint"), item.extra.get("before"))
        confirmed = ok
    elif item.id.startswith("pid:"):
        ok, msg = kill_group(int(item.id[4:]))
        confirmed = ok
    else:
        return False, f"nothing to stop for {item.provider} {item.id} (billed per token; no machine is held)"
    entry = registry().get(item.id)
    if confirmed:
        forget(item.id)
    if entry and item.provider in ("modal", "runpod", "colab"):
        _record_on_job(entry, release_record(stopped_state(ok, confirmed), f"{msg} ({how})"))
    return ok, msg


RELEASE_STATES = ("released", "failed", "pending", "not_needed")


def stopped_state(ok: bool, confirmed: bool) -> str:
    """A stop's release state: released only when the provider confirmed it; asked but unconfirmed stays
    pending (its registry entry is kept, and the next reconcile settles it); refused is failed."""
    return "failed" if not ok else ("released" if confirmed else "pending")


def release_record(state: str, evidence: str) -> dict[str, Any]:
    """What a training job's file says about the GPU it held: ``{state, at, evidence}``, shown in Live's runs.

    ``pending``: the job holds it now. ``released``: the provider said it is stopped or gone. ``failed``: the
    stop was refused or could not be confirmed, so it may still bill; its registry entry is kept, so the next
    ``reconcile`` tries again. ``not_needed``: the job never held one, or handed it to serving."""
    if state not in RELEASE_STATES:
        raise ValueError(f"release state {state!r} is not one of {RELEASE_STATES}")
    return {"state": state, "at": time.time() if state in ("released", "failed") else None, "evidence": evidence}


def record_release(store: Any, jid: str, rid: str, rec: dict[str, Any]) -> None:
    """A worker writing its own job's release record after stopping ``rid``. A failure is not written over a
    release, and when ``rid`` is no longer in the registry someone else stopped it meanwhile and confirmed it
    (``gpus --stop``, ``reconcile``): released, not failed."""
    if rec["state"] == "failed":
        known = _registry_known()
        if known is not None and rid not in known:
            rec = release_record("released", f"stopped from outside this run ({rec['evidence']} here)")
    write_release(store, jid, rec)


def write_release(store: Any, jid: str, rec: dict[str, Any], **fields: Any) -> None:
    """Write a job's release record (and ``fields`` with it) under the job file's lock, never turning a
    confirmed release back into failed or pending: whoever confirmed the stop first wins."""
    def change(job: dict[str, Any]) -> dict[str, Any]:
        prior = job.get("release") or {}
        keep = prior.get("state") == "released" and rec["state"] in ("failed", "pending")
        return {"release": prior if keep else rec, **fields}

    store.update_with(jid, change)  # under the job file's lock, as every job write is


def _record_on_job(entry: dict[str, Any], rec: dict[str, Any]) -> None:
    """Write ``rec`` on the training job a registry entry belongs to, when that job is over (or its worker is
    gone) and not already released. A job with a live worker is left alone: the worker is the file's writer and
    records its own stop. Best effort: the stop already happened, and a record that cannot be written must not
    undo that."""
    if entry.get("kind") != "training" or not entry.get("state_dir") or not entry.get("job_id"):
        return
    from opentrain.recipes.backends import JobStore

    try:
        js = JobStore(Path(entry["state_dir"]))
        job = js.load(entry["job_id"])
        from opentrain.recipes.backends import pid_alive

        if job.get("state") not in TERMINAL and pid_alive(job.get("pid")):
            return  # its worker is alive and writes the file: it records its own stop (record_release)
        write_release(js, job["job_id"], rec)
    except (KeyError, OSError, ValueError):
        pass


def release_job(job: dict[str, Any], log: Callable[[str], None] | None = None) -> dict[str, Any]:
    """Stop whatever GPU a training job still holds (its Modal app, RunPod pod or Colab session). For a job whose worker
    died or that was cancelled while nothing was following it. Returns its ``release_record`` for the caller to
    write on the job. A stop that failed keeps its registry entry, so ``reconcile`` tries it again; a job
    already released is not stopped twice."""
    if (job.get("release") or {}).get("state") == "released":
        return job["release"]
    from opentrain.serve.modal_account import using

    lines, ok_all, confirmed_all, held = [], True, True, False
    targets = []
    if job.get("modal_app"):
        targets.append((job["modal_app"], modal_stop))
    if job.get("pod") and not str(job.get("checkpoint") or "").startswith("runpod://"):
        targets.append((job["pod"], runpod_terminate))
    if job.get("colab_session"):
        targets.append((job["colab_session"], lambda name: colab_stop(name, job.get("colab_endpoint"), job.get("colab_before"))))
    for rid, stop_fn in targets:
        held = True
        with using(job.get("modal_profile")):  # another account has no such app, and the GPU would bill on
            ok, msg = stop_fn(rid)
            confirmed = ok
            if ok and stop_fn is modal_stop:
                ok, msg, confirmed = confirm_modal_stopped(rid, msg)
        lines.append(msg)
        ok_all &= ok
        confirmed_all &= confirmed
        if confirmed:
            forget(rid)  # only once it is known stopped: otherwise it stays listed for the next reconcile
    for line in lines:
        if log:
            log(line)
    if not held:
        return release_record("not_needed", "the run held no Modal app, RunPod pod or Colab session")
    return release_record(stopped_state(ok_all, confirmed_all), "; ".join(lines))


# ---------------------------------------------------------------- what is running


def _modal_apps(environment: str | None = None) -> list[dict[str, Any]] | None:
    """Every app in the Modal workspace in use (a free listing call), in ``environment`` (default: this process's);
    None when Modal is not set up here."""
    from opentrain.recipes.backends.modal_backend import configured

    if not configured()[0]:
        return None
    try:
        p = _modal(["app", "list", "--json"], environment, 60)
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

    if entry.get("ended"):
        return True
    state, jid = entry.get("state_dir"), entry.get("job_id")
    if not state or not jid:
        return None
    if entry.get("kind") == "command":  # a job of the project's own record, not a trainer's job file
        return _project_job_over(Path(state), jid)
    try:
        job = JobStore(Path(state)).load(jid)
    except (KeyError, OSError, ValueError):
        return True  # the job file is gone: nothing follows this GPU any more
    return job.get("state") in TERMINAL or not pid_alive(job.get("pid"))


def _project_job_over(state: Path, jid: str) -> bool | None:
    """Whether a job in a project's record is over (read-only; the server may have it open)."""
    import sqlite3

    db = state / "opentrain.db"
    if not db.exists():
        return True
    try:
        con = sqlite3.connect(f"file:{db}?mode=ro", uri=True, timeout=5)
        try:
            row = con.execute("SELECT data FROM object WHERE kind='job' AND id=?", (jid,)).fetchone()
        finally:
            con.close()
    except sqlite3.Error:
        return None
    return row is None or json.loads(row[0]).get("state") in TERMINAL


def _modal_items(apps: list[dict[str, Any]], reg: dict[str, dict[str, Any]]) -> list[Running]:
    from opentrain.recipes.backends import modal_backend as mb

    deployments = mb._deployments()
    by_name = {mb.app_name(base): base for base in deployments}
    items = []
    for a in apps:
        name = a.get("description") or ""
        entry = reg.get(a.get("app_id", ""), {})
        if modal_stopped(a.get("state")):
            continue
        try:
            tasks = int(a.get("tasks") or 0)
        except (TypeError, ValueError):
            tasks = 0
        unknown = not name.startswith("opentrain-") and not entry
        if unknown and not tasks and a.get("state") == "deployed":
            continue  # scaled to zero: not running, and not OpenTrain's
        serving = name.startswith("opentrain-serve-")
        command = entry.get("kind") == "command"
        extra: dict[str, Any] = {"created_at": a.get("created_at"), "modal_state": a.get("state")}
        if serving:
            base = by_name.get(name)
            per_h = round(tasks * mb.rate(mb.serving_gpu(base)) * 3600, 2) if (base and tasks) else (0.0 if not tasks else None)
            state = "running" if tasks else "idle"
            detail = (f"{base or name}: {tasks} container(s) up" if tasks else
                      f"{base or name}: scaled to zero (deployed, costs nothing until a request)")
            extra["projects"] = mb.users(name)
        elif command:
            per_h = entry.get("usd_per_hour") if tasks else 0.0
            state = "running" if tasks else "idle"
            detail = (f"started by run {entry.get('job_id')}'s command, {tasks} container(s) up"
                      + ("" if per_h is not None else "; its rate is unknown (the run's bill shows what it cost)"))
        elif unknown:
            per_h, state = None, "running" if tasks else "starting"
            detail = f"no record here says who started it, so it is in no run's cost; {tasks} container(s) up"
        else:
            per_h = entry.get("usd_per_hour")
            state = "running" if tasks else "starting"
            detail = f"training app, {tasks} container(s)"
        if entry.get("state_dir"):
            extra["project"] = entry["state_dir"]
        item = Running("modal", "serving" if serving else "command" if command else "app" if unknown else "training",
                       a.get("app_id", ""), name, state, usd_per_hour=per_h, job_id=entry.get("job_id"),
                       tracked=bool(entry) or (serving and name in by_name), detail=detail, extra=extra)
        if entry and not serving and _job_over(entry):
            item.orphan = True
            if command:
                item.detail += "; its run is over, so nothing should be using it"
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
                              + (f" · deletes itself after {_runpod_idle_minutes():g} idle minutes" if serving else ""),
                       extra={"created_at": p.get("createdAt"),
                              **({"project": entry["state_dir"]} if entry.get("state_dir") else {})})
        if entry and not serving and _job_over(entry):
            item.orphan = True
        items.append(item)
    return items


COLAB_NAME = re.compile(r"opentrain-colab-\d{14}-[0-9a-f]{6}")
"""A session a run started: ``opentrain-`` and the job's id."""


def _colab_sessions(reg: dict[str, dict[str, Any]]) -> list[dict[str, str]] | None:
    """Colab's sessions; none, unasked, where its command line is not installed and no run here used it; None when
    it could not be asked."""
    from opentrain.recipes.backends import colab_backend as cb

    if not cb.cli() and not any(e.get("provider") == "colab" for e in reg.values()):
        return []
    try:
        return cb.sessions()
    except cb.ColabError:
        return None


def _colab_items(sessions: list[dict[str, str]], reg: dict[str, dict[str, Any]]) -> list[Running]:
    """The sessions OpenTrain started. The person's own notebooks are on the same list, and are left alone."""
    ours = {e.get("endpoint"): rid for rid, e in reg.items() if e.get("provider") == "colab" and e.get("endpoint")}
    items = []
    for s in sessions:
        name = s["name"] if COLAB_NAME.fullmatch(s["name"]) else ours.get(s["endpoint"])
        if not name:
            continue
        entry = reg.get(name, {})
        items.append(Running("colab", "training", name, name, "running", usd_per_hour=entry.get("usd_per_hour"),
                             job_id=entry.get("job_id"), tracked=bool(entry), orphan=bool(entry and _job_over(entry)),
                             detail=f"{s['gpu']} on Google Colab, billed in compute units",
                             extra={"endpoint": s["endpoint"],
                                    **({"project": entry["state_dir"]} if entry.get("state_dir") else {})}))
    for rid, e in reg.items():  # asked for, never confirmed, and a session nobody named has appeared since
        if e.get("provider") != "colab" or e.get("endpoint") or e.get("before") is None or rid in {i.id for i in items}:
            continue
        if found := [s["endpoint"] for s in sessions if s["name"] == "?" and s["endpoint"] not in e["before"]]:
            items.append(Running("colab", "training", rid, rid, "unknown", job_id=e.get("job_id"), tracked=True,
                                 detail=f"Colab never confirmed it; it may be {' or '.join(found)}. If that is not a "
                                        f"notebook of yours: colab stop -s {found[0]}", extra={"before": e["before"]}))
    return items


def _processes() -> list[tuple[int, str]]:
    try:
        p = subprocess.run(["ps", "-ww", "-axo", "pid=,command="], capture_output=True, text=True, timeout=10)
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
           "opentrain.recipes.backends.modal_backend": ("modal", "worker"), "opentrain.recipes.backends.runpod_backend": ("runpod", "worker"),
           "opentrain.recipes.backends.colab_backend": ("colab", "worker")}


def _local_items(procs: list[tuple[int, str]]) -> list[Running]:
    items = []
    for pid, cmd in procs:
        for mod, (provider, kind) in WORKERS.items():
            if f"-m {mod} " in cmd + " " or cmd.rstrip().endswith(f"-m {mod}"):
                job = Path(cmd.split()[-1]).stem if cmd.split()[-1].endswith(".json") else None
                note = {"local": "this machine's GPU or CPU", "tinker": "billed per token while it trains",
                        "fireworks": "billed per token; its remote session closes when it exits",
                        "modal": "follows a Modal app (listed separately)",
                        "runpod": "follows a RunPod pod (listed separately)",
                        "colab": "follows a Colab session (listed separately)"}[provider]
                items.append(Running(provider if provider != "local" else "local", kind if kind != "worker" else "worker",
                                     f"pid:{pid}", mod.rsplit(".", 1)[-1], "running", usd_per_hour=None,
                                     job_id=job, tracked=True, detail=note))
                break
        else:
            launcher = bool(cmd.split()) and cmd.split()[0].rsplit("/", 1)[-1] == "uv"  # `uv run` and its server: one
            if not launcher and (("vllm" in cmd and "serve" in cmd and ("opentrain-" in cmd or "/models/local/" in cmd))
                                 or (("mlx_lm.server" in cmd or "llama-server" in cmd) and "/models/local/" in cmd)):
                items.append(Running("local", "serving", f"pid:{pid}", cmd.split()[0].rsplit("/", 1)[-1], "running",
                                     detail="a local model server OpenTrain started (opentrain model run)"))
    return items


def inventory(*, providers: tuple[str, ...] = ("modal", "runpod", "colab", "local")) -> tuple[list[Running], list[str]]:
    """What is running now, and a note per provider that could not be asked (offline, not connected)."""
    from opentrain.serve.modal_account import active, using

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
            # apps started in another Modal environment or account (the server ran with another MODAL_ENVIRONMENT, the
            # profile was switched) are listed there: missing from this one's listing is no sign they stopped
            here = (active(), modal_env())

            def place(e: dict[str, Any]) -> tuple[str | None, str]:
                env = e.get("environment")
                return e.get("modal_profile") or here[0], here[1] if env is None else env

            for at in sorted({place(e) for e in reg.values() if e.get("provider") == "modal"} - {here}, key=str):
                account, env = at
                with using(account):
                    more = _modal_apps(env)
                where = f"environment {env or 'default'}" + (f", profile {account}" if account != here[0] else "")
                if more is None:  # the note keeps reconcile from forgetting them; they show as unknown
                    notes.append(f"modal ({where}): the listing failed")
                    items += [Running("modal", e.get("kind", "?"), rid, e.get("name", rid), "unknown",
                                      usd_per_hour=e.get("usd_per_hour"), job_id=e.get("job_id"), tracked=True,
                                      detail=f"started by OpenTrain in Modal {where}, which "
                                             "could not be asked just now", extra={"environment": env})
                              for rid, e in reg.items() if e.get("provider") == "modal" and place(e) == at
                              and rid not in {i.id for i in items}]
                    continue
                known = {i.id for i in items}  # two profiles, or a profile and a token, can be one workspace
                for it in _modal_items(more, reg):
                    it.extra.update(environment=env, modal_profile=account)
                    # elsewhere, only what was started here (its entry says where) and what nothing explains
                    if it.id not in known and (it.id in reg or account == here[0] or it.kind == "app"):
                        items.append(it)
    if "runpod" in providers:
        pods = _runpod_pods()
        if pods is None:
            notes.append("runpod: no key connected, or the listing failed")
            unasked.add("runpod")
        else:
            items += _runpod_items(pods, reg)
    if "colab" in providers:
        found = _colab_sessions(reg)
        if found is None:
            notes.append("colab: not signed in here, or the listing failed")
            unasked.add("colab")
        else:
            items += _colab_items(found, reg)
    if "local" in providers:
        items += _local_items(_processes())
    for rid, entry in reg.items():  # remembered, but its provider could not be asked: show it as unknown
        if entry.get("provider") in unasked:
            items.append(Running(entry["provider"], entry.get("kind", "?"), rid, entry.get("name", rid), "unknown",
                                 usd_per_hour=entry.get("usd_per_hour"), job_id=entry.get("job_id"), tracked=True,
                                 detail="started by OpenTrain; its provider could not be asked just now"))
    return items, notes


def _still_orphan(it: Running) -> bool:
    """Read again just before stopping it: listing the providers takes up to a minute, and in that time a RunPod
    job can finish and hand its pod to serving (its checkpoint is then ``runpod://``, and its entry says serving)."""
    entry = registry().get(it.id)
    if not entry or entry.get("kind") != "training":
        return False
    if entry.get("provider") == "runpod" and entry.get("state_dir") and entry.get("job_id"):
        from opentrain.recipes.backends import JobStore

        try:
            job = JobStore(Path(entry["state_dir"])).load(entry["job_id"])
        except (KeyError, OSError, ValueError):
            return True
        if str(job.get("checkpoint") or "").startswith("runpod://"):
            return False
    return True


def reconcile(*, stop_orphans: bool = True, log: Callable[[str], None] = lambda _: None) -> list[str]:
    """At server start: stop the training GPUs whose job is over (they bill for nothing), drop registry
    entries the provider no longer has, and say what else is up. Never stops a serving app, nor an app an
    agent's command started (it is flagged as a leftover instead: the agent may have meant it to stay up)."""
    lines: list[str] = []
    listed_at = time.time()
    items, notes = inventory()
    seen = {i.id for i in items}
    for rid, entry in registry().items():
        if float(entry.get("since") or 0) >= listed_at:
            continue  # started while the providers were being listed: not in that listing, not gone
        if entry.get("provider") in ("modal", "runpod", "colab") and rid not in seen and not any(
                n.startswith(f"{entry['provider']}:") for n in notes):  # one place not asked: its entries are in seen
            forget(rid)  # the provider says it is gone
            _record_on_job(entry, release_record("released", f"{entry['provider']} no longer lists {rid} as running"))
    for it in items:
        if it.orphan and it.kind == "command":  # an agent's own app: flagged, never stopped behind its back
            lines.append(f"LEFTOVER: Modal app {it.name} [{it.id}] was started by run {it.job_id}, which is over, "
                         f"and is still {it.state}. `opentrain gpus --stop` stops it")
        elif it.orphan and stop_orphans and not _still_orphan(it):
            continue  # it changed hands while the providers were listed (a pod now serving its adapter)
        elif it.orphan and stop_orphans:
            ok, msg = stop(it)
            lines.append(f"stopped a leftover {it.provider} training GPU (run {it.job_id} is over): {msg}" if ok else msg)
        elif it.billing and it.state != "unknown" and it.kind in ("training", "serving", "command") and it.provider in ("modal", "runpod", "colab"):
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
            flag = " LEFTOVER" if it.orphan else "" if it.owner_known else " (owner not known)"
            shared = it.extra.get("projects") or []
            flag += f" (serves {len(shared)} projects)" if len(shared) > 1 else ""
            rows.append(f"  {it.provider:<9} {it.kind:<9} {it.state:<8} {price:>10}  {it.name} [{it.id}]"
                        f"{' run ' + it.job_id if it.job_id else ''}{flag}\n      {it.detail}")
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
        if any(i.billing and i.kind != "app" for i in items):
            print("\nStop all of it: opentrain gpus --stop")
        return 0
    targets = [i for i in items if i.kind != "app" and (i.billing or i.provider in ("modal", "runpod", "colab"))]
    if not targets:
        return 0
    print()
    failed = 0
    for it in targets:
        if it.kind == "worker":
            continue  # its machine is listed on its own line and stopped there
        cut = {}
        if it.kind == "serving" and it.provider == "modal":
            from opentrain.recipes.backends.modal_backend import leases

            cut = leases(it.name)
        ok, msg = stop(it, how="stopped with `opentrain gpus --stop`")
        failed += not ok
        if ok and cut:
            print(f"  note  {len(cut)} running eval(s) were using it and will fail: {', '.join(sorted(set(cut.values())))}")
        shared = it.extra.get("projects") or []
        print(("  ok    " if ok else "  FAILED ") + msg
              + (f" (it served {len(shared)} projects: {', '.join(shared)})" if len(shared) > 1 else ""))
    if failed:
        print("\nSome could not be stopped. Check the provider's console; docs/providers/ says how.")
    return 1 if failed else 0
