"""How many task containers this machine can run at once without making it lag.

Every attempt, proof and score runs a container that installs a repo and runs its tests: about a core and
a gigabyte and a half each. Started blindly (6 to 16 at a time) on a laptop that is already busy, they
swap and heat it until the person's own apps stall. So before containers start, OpenTrain reads the
machine (cores, how busy they are, free memory) and what Docker may use (its CPUs and memory, which on a
Mac is Docker Desktop's own limit), keeps a quarter of the cores and some memory for the person, and runs
no more containers than fit. ``OPENTRAIN_MAX_CONTAINERS`` overrides the guess.
"""

from __future__ import annotations

import os
import platform
import re
import subprocess
from dataclasses import dataclass

GB = 1024 ** 3
PER_CONTAINER_GB = 1.5
"""Memory one task container needs: a repo, its dependencies and a test run."""
KEEP_FOR_PERSON = 0.25
"""Share of the cores left free for the person's own work."""
DOCKER_OVERHEAD_GB = 1.0
"""Docker's own daemon and VM, out of the memory it is given."""
LOW_MEMORY_GB = 2.0
"""Below this much free memory the machine is already swapping: one container at a time."""


@dataclass(frozen=True)
class Machine:
    cores: int
    load: float
    """Processes running or waiting for a core, averaged over the last minute."""
    total_gb: float | None
    free_gb: float | None
    """Memory free now, counting what the system gives back on demand (cache)."""
    docker_cpus: int | None = None
    docker_gb: float | None = None

    def describe(self) -> str:
        mem = (f"{self.free_gb:.0f} of {self.total_gb:.0f} GB free" if self.free_gb is not None and self.total_gb
               else "memory unknown")
        docker = (f"; Docker may use {self.docker_cpus} CPUs and {self.docker_gb:.0f} GB"
                  if self.docker_cpus and self.docker_gb else "")
        return f"{self.cores} cores (load {self.load:.1f}), {mem}{docker}"


def _sysctl(name: str) -> str | None:
    try:
        out = subprocess.run(["sysctl", "-n", name], capture_output=True, text=True, timeout=5)
    except (OSError, subprocess.TimeoutExpired):
        return None
    return out.stdout.strip() if out.returncode == 0 else None


def _memory_gb() -> tuple[float | None, float | None]:
    """(total, free now) in GB, or None where the system does not say."""
    if platform.system() == "Linux":
        try:
            info = dict(re.findall(r"^(\w+):\s+(\d+) kB", open("/proc/meminfo").read(), re.M))
            return int(info["MemTotal"]) * 1024 / GB, int(info["MemAvailable"]) * 1024 / GB
        except (OSError, KeyError, ValueError):
            return None, None
    if platform.system() == "Darwin":
        total = _sysctl("hw.memsize")
        try:
            out = subprocess.run(["vm_stat"], capture_output=True, text=True, timeout=5).stdout
        except (OSError, subprocess.TimeoutExpired):
            out = ""
        page = re.search(r"page size of (\d+) bytes", out)
        pages = {k.strip().lower(): int(v) for k, v in re.findall(r"^Pages ([^:]+):\s+(\d+)\.", out, re.M)}
        free = None
        if page and pages:
            free = sum(pages.get(k, 0) for k in ("free", "inactive", "speculative", "purgeable")) * int(page.group(1)) / GB
        return (int(total) / GB if total and total.isdigit() else None), free
    return None, None


def _docker_limits() -> tuple[int | None, float | None]:
    """The CPUs and memory Docker's containers may use (Docker Desktop's VM limits on a Mac)."""
    try:
        out = subprocess.run(["docker", "info", "--format", "{{.NCPU}} {{.MemTotal}}"],
                             capture_output=True, text=True, timeout=15)
        cpus, mem = out.stdout.split()
        return int(cpus), int(mem) / GB
    except (OSError, ValueError, subprocess.TimeoutExpired):
        return None, None


def read(docker: bool = True) -> Machine:
    try:
        load = os.getloadavg()[0]
    except OSError:
        load = 0.0
    total, free = _memory_gb()
    cpus, mem = _docker_limits() if docker else (None, None)
    return Machine(cores=os.cpu_count() or 1, load=load, total_gb=total, free_gb=free, docker_cpus=cpus,
                   docker_gb=mem)


def fit(requested: int, m: Machine) -> tuple[int, str]:
    """How many containers to run at once, and one line saying why. A set limit wins: the environment's
    OPENTRAIN_MAX_CONTAINERS, else ``max_containers`` in the global opentrain.json, read at each job so
    changing it needs no restart."""
    source, override = "OPENTRAIN_MAX_CONTAINERS", os.environ.get("OPENTRAIN_MAX_CONTAINERS")
    if not override:
        try:
            from opentrain.kernel.config import global_dir, load_global

            override = load_global().get("max_containers")
            source = f"max_containers in {global_dir() / 'opentrain.json'}"
        except Exception:  # noqa: BLE001 - an unreadable config falls back to measuring the machine
            override = None
    if override:
        try:
            n = max(1, min(requested, int(override)))
            return n, f"{n} containers at a time ({source})"
        except (TypeError, ValueError):
            pass
    limits = {"requested": requested}
    idle = max(0.0, m.cores - m.load)
    limits["free cores"] = int(idle * (1 - KEEP_FOR_PERSON))
    if m.docker_cpus:
        limits["Docker's CPUs"] = m.docker_cpus
    if m.docker_gb:
        limits["Docker's memory"] = int((m.docker_gb - DOCKER_OVERHEAD_GB) / PER_CONTAINER_GB)
    if m.free_gb is not None:
        limits["free memory"] = 1 if m.free_gb < LOW_MEMORY_GB else int(m.free_gb / PER_CONTAINER_GB)
    why, n = min(limits.items(), key=lambda kv: kv[1])
    n = max(1, n)
    line = f"{n} container{'s' if n != 1 else ''} at a time on this machine: {m.describe()}"
    if n < requested:
        line += f" (held to {n} by {why}, so the machine stays usable)"
    return n, line


def containers(requested: int, docker: bool = True) -> tuple[int, str]:
    """``fit`` on this machine as it is right now."""
    return fit(requested, read(docker))
