"""What a job's Modal work cost, measured from what Modal reports, before its bill can be read.

Modal says, for free, which containers run in the environment and when each started (``modal container list
--json``), and which GPU type and count each function of an app runs on (``modal app info --json``). A job's
metered cost is the sum, over every container of every app the job started, of that container's wall seconds
(from the start Modal reports to the last look that still saw it) times its GPUs times the GPU's list price
(``modal_backend.RATES``). So time before the first look counts, several containers count as several, and a
container that idles before scaling down counts while it is up.

What it cannot see it does not guess: an app whose hardware Modal has not said yet, or whose functions run on
different GPUs (a container's own GPU is then not reported), is *unmetered*; its cost waits for the provider's
bill (``billing.reconcile``) and is never filled in from a quote. A container that started and stopped between
two looks is not seen at all, so an app with no container seen is unmetered too (its run time at its quote holds
the spend until the bill), and a container is counted to its last sighting, not to when it stopped: the metered
figure is a floor the bill replaces. CPU and memory are counted only for OpenTrain's own apps, whose
functions ask for a known size (``modal_backend.CPU_RATE``); other apps' are in the bill.
"""

from __future__ import annotations

import datetime as dt
import json
import threading
import time
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from typing import Any

NONE_SEEN = "no container of it was seen running (one may have started and stopped between two looks)"
UNMETERED_MIXED = "its functions run on different hardware ({}), and Modal does not say which a container runs"


def gpu_name(gpu_type: str) -> str | None:
    """Modal's GPU type as ``RATES`` names it (``A10G`` -> ``A10``, ``H100!`` -> ``H100``); None when unpriced."""
    from opentrain.recipes.backends.modal_backend import RATES

    g = str(gpu_type or "").strip().upper().rstrip("!")
    alias = {"A10G": "A10", "A100": "A100-40GB", "A100-40G": "A100-40GB", "A100-80G": "A100-80GB"}
    g = alias.get(g, g)
    return next((k for k in RATES if k.upper() == g), None)


@dataclass(frozen=True)
class Hardware:
    """What one container of an app runs on: ``gpu`` (``RATES`` name, None for CPU only) times ``count``."""

    gpu: str | None
    count: int = 1

    @property
    def label(self) -> str:
        return f"{self.gpu}:{self.count}" if self.gpu and self.count > 1 else (self.gpu or "CPU")


def hardware_of(info: dict[str, Any]) -> tuple[Hardware | None, str]:
    """An app's container hardware from ``modal app info --json``: one ``Hardware`` when every function and server
    runs on the same, else None with the reason."""
    seen: set[Hardware] = set()
    unknown: list[str] = []
    for group in ("functions", "servers"):
        for name, f in (info.get(group) or {}).items():
            cfg = ((f or {}).get("summary") or {}).get("gpu_config") or []
            if not cfg:
                seen.add(Hardware(None, 0))
                continue
            if len(cfg) > 1:  # a list of fallbacks: the GPU a container got is not reported
                return None, f"{name} may run on any of {', '.join(str(c.get('gpu_type')) for c in cfg)}"
            g = gpu_name(cfg[0].get("gpu_type"))
            if g is None:
                unknown.append(str(cfg[0].get("gpu_type")))
                continue
            seen.add(Hardware(g, int(cfg[0].get("count") or 1)))
    if unknown:
        return None, f"no list price here for GPU {', '.join(unknown)}"
    if not seen:
        return None, "Modal lists no functions for it"
    if len(seen) > 1:
        return None, UNMETERED_MIXED.format(", ".join(sorted(h.label for h in seen)))
    return seen.pop(), ""


def _when(v: Any) -> float | None:
    try:
        t = dt.datetime.fromisoformat(str(v))
    except ValueError:
        return None
    return (t if t.tzinfo else t.replace(tzinfo=dt.UTC)).timestamp()


def container_rows(environment: str | None = None) -> list[dict[str, Any]] | None:
    """The containers running now (``modal container list --json``): id, app id, app name, start time. None when
    Modal cannot be asked."""
    from opentrain.recipes.backends.modal_backend import configured
    from opentrain.serve.gpus import _modal

    if not configured()[0]:
        return None
    try:
        p = _modal(["container", "list", "--json"], environment, 60)
        rows = json.loads(p.stdout or "[]") if p.returncode == 0 else None
    except Exception:  # noqa: BLE001 - a CLI timeout or a bad line: no look this time
        return None
    if not isinstance(rows, list):
        return None
    # the keys Modal's CLI writes: each column's name in snake case (``modal.cli.utils._col_name_to_json_key``)
    return [{"id": r.get("container_id"), "app_id": r.get("app_id"), "app": r.get("app_name"),
             "started": _when(r.get("start_time"))} for r in rows if isinstance(r, dict)]


def app_info(app_id: str, environment: str | None = None) -> dict[str, Any] | None:
    """``modal app info <id> --json``, or None when Modal cannot be asked (an older client has no such command)."""
    from opentrain.serve.gpus import _modal

    try:
        p = _modal(["app", "info", app_id, "--json"], environment, 60)
        return json.loads(p.stdout) if p.returncode == 0 else None
    except Exception:  # noqa: BLE001 - offline, or an older client without the command
        return None


@dataclass
class Container:
    id: str
    app: str
    started: float
    seen: float


@dataclass
class Reading:
    """What the containers seen so far cost. ``usd`` counts metered apps only; ``unmetered`` names each app whose
    cost waits for the bill, with why. ``complete``: every app was metered."""

    usd: float = 0.0
    seconds: dict[str, float] = field(default_factory=dict)  # hardware label -> container seconds
    containers: int = 0
    unmetered: dict[str, str] = field(default_factory=dict)
    gpu_only: bool = False  # an app not OpenTrain's ran: its CPU and memory are not counted here

    @property
    def complete(self) -> bool:
        return not self.unmetered

    @property
    def gpu(self) -> str | None:
        """The hardware that ran longest, as ``RATES`` names it (``H100:2``), or None."""
        gpus = {k: v for k, v in self.seconds.items() if k != "CPU"}
        return max(gpus, key=gpus.__getitem__) if gpus else None

    def how(self) -> str:
        parts = [f"{secs / 60:.1f} container-min on {hw}" for hw, secs in sorted(self.seconds.items())]
        text = (f"{self.containers} container{'s' if self.containers != 1 else ''} Modal reported "
                f"({'; '.join(parts) or 'none running yet'}) at list price"
                + ("; GPU time only, its CPU and memory come with the bill" if self.gpu_only else ""))
        if self.unmetered:
            text += "; not metered: " + "; ".join(f"{a} ({why})" for a, why in self.unmetered.items())
        return text


class Meter:
    """The containers of a set of Modal apps, followed look by look (``sample``). Thread-safe."""

    def __init__(self, apps: Iterable[str] = (), *, rows: Callable[[], list[dict[str, Any]] | None] | None = None,
                 info: Callable[[str], dict[str, Any] | None] | None = None):
        self.apps: list[str] = list(dict.fromkeys(apps))
        self.containers: dict[str, Container] = {}
        self.hardware: dict[str, Hardware] = {}
        self.why: dict[str, str] = {}  # an app whose hardware is not known yet: why
        self.names: dict[str, str] = {}
        self._rows = rows or container_rows
        self._info = info or app_info
        self._lock = threading.Lock()
        self.looked = False  # Modal answered at least one look for these apps

    def none_up(self) -> bool:
        """Modal was asked about these apps, and no container of theirs was seen running."""
        with self._lock:
            return self.looked and not self.containers

    def add(self, app_id: str) -> None:
        with self._lock:
            if app_id and app_id not in self.apps:
                self.apps.append(app_id)

    def sample(self, rows: list[dict[str, Any]] | None = None, now: float | None = None) -> bool:
        """One look: every container of the apps that is running now is recorded from the start Modal gives it,
        and each app's hardware is asked for until Modal has said it (a failed ask is asked again next look,
        never kept). False when Modal could not be asked."""
        if not self.apps:
            return True
        now = now or time.time()
        rows = self._rows() if rows is None else rows
        for aid in [a for a in self.apps if a not in self.hardware]:
            info = self._info(aid)
            if info is None:
                self.why[aid] = "Modal has not said what it runs on"
                continue
            hw, why = hardware_of(info)
            if hw is None:
                self.why[aid] = why
            else:
                self.hardware[aid] = hw
                self.why.pop(aid, None)
        if rows is None:
            return False
        with self._lock:
            self.looked = True
            for r in rows:
                aid, cid = r.get("app_id"), r.get("id")
                if aid not in self.apps or not cid or r.get("started") is None:
                    continue  # not this meter's, or still pending (not started: not billed)
                self.names.setdefault(aid, r.get("app") or "")
                c = self.containers.get(cid)
                if c is None:
                    self.containers[cid] = Container(cid, aid, float(r["started"]), now)
                else:
                    c.seen = now
        return True

    def _own(self, aid: str) -> bool:
        """OpenTrain's own app (``opentrain-*``): its functions ask for ``modal_backend``'s CPU and memory."""
        return (self.names.get(aid) or "").startswith("opentrain-")

    def _per_s(self, aid: str, hw: Hardware) -> float:
        from opentrain.recipes.backends.modal_backend import CPU_RATE, RATES

        gpu = RATES[hw.gpu] * hw.count if hw.gpu else 0.0
        return gpu + (CPU_RATE if self._own(aid) else 0.0)

    def reading(self) -> Reading:
        out = Reading()
        with self._lock:
            for aid in self.apps:
                hw = self.hardware.get(aid)
                mine = [c for c in self.containers.values() if c.app == aid]
                if hw is None:
                    out.unmetered[aid] = self.why.get(aid) or "Modal has not said what it runs on"
                    continue
                if not mine:  # a short job can start and stop between two looks: none seen is not $0
                    out.unmetered[aid] = NONE_SEEN
                    continue
                out.gpu_only = out.gpu_only or (bool(mine) and not self._own(aid))
                for c in mine:
                    secs = max(0.0, c.seen - c.started)
                    out.usd += secs * self._per_s(aid, hw)
                    out.seconds[hw.label] = out.seconds.get(hw.label, 0.0) + secs
                    out.containers += 1
        out.usd = round(out.usd, 4)
        return out
