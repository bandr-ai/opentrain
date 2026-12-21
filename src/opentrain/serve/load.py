"""How busy a model server is, read from its own numbers while a job sends it attempts.

vLLM serves Prometheus metrics at ``/metrics`` beside its OpenAI routes (``--api-key`` guards only ``/v1``). Two
readings a little apart give rates: output and prompt tokens per second, and the share of prompt tokens the prefix
cache served. These are facts for the agent (``job_status``, the first-wave wake-up); nothing here decides anything.

Only a job whose attempts are working reads it: ``Watch`` reads only while at least one attempt's agent is
working (between its agent-start and its agent-end or end), so a reading never wakes a server that has scaled to
zero while the attempts are still building or only the tests run. A server that answers with no
such page (a hosted API, a local proxy) is not asked again; one that does not answer (a network blip, a restart)
is asked again later, less often, for as long as the attempts run. One that refuses the key (401, 403) is
not asked again either: asking again does not change a refusal.

A URL can stand for several servers (Modal starts more containers under load and sends each request to one of
them). Each reading names the server process it came from (``process_start_time_seconds``, which prometheus_client
gives every process), so a rate is only ever the change between two readings of the same process, and
``servers_seen`` says how many processes have answered. A reading's running and waiting requests and KV cache are
that one process's. A server whose page has no process start time is read as one server; a counter that goes down
between readings still gives no rate.
"""

from __future__ import annotations

import os
import re
import threading
import time
import urllib.error
import urllib.request
from collections.abc import Callable
from typing import Any

EVERY = 30.0
"""Seconds between readings."""
GIVE_UP = 3
"""Answers in a row that are not a vLLM metrics page after which the server is not asked again in this job."""
BACKOFF_MAX = 300.0
"""Longest wait between readings while the server does not answer."""

GAUGES = {"running": ("vllm:num_requests_running",), "waiting": ("vllm:num_requests_waiting",),
          "kv_cache_used": ("vllm:kv_cache_usage_perc", "vllm:gpu_cache_usage_perc")}
"""Point-in-time numbers, by the names vLLM has used for them (newest first)."""
COUNTERS = {"generation_tokens": ("vllm:generation_tokens_total",), "prompt_tokens": ("vllm:prompt_tokens_total",),
            "cache_queries": ("vllm:prefix_cache_queries_total", "vllm:gpu_prefix_cache_queries_total"),
            "cache_hits": ("vllm:prefix_cache_hits_total", "vllm:gpu_prefix_cache_hits_total")}
"""Running totals; a rate is the change between two readings of the same process."""
PROCESS = ("process_start_time_seconds",)
"""When the server process started: which process a reading came from."""

_LINE = re.compile(r"^([A-Za-z_:][\w:]*)(\{[^}]*\})?\s+(-?[\d.eE+-]+|NaN|\+Inf|-Inf)(\s+\d+)?\s*$")


def parse(text: str) -> dict[str, float]:
    """Prometheus text as ``{metric name: value summed over its label sets}``."""
    out: dict[str, float] = {}
    for line in text.splitlines():
        if not line or line.startswith("#"):
            continue
        m = _LINE.match(line.strip())
        if not m:
            continue
        try:
            value = float(m.group(3))
        except ValueError:
            continue
        if value != value or value in (float("inf"), float("-inf")):
            continue
        out[m.group(1)] = out.get(m.group(1), 0.0) + value
    return out


def _first(values: dict[str, float], names: tuple[str, ...]) -> float | None:
    return next((values[n] for n in names if n in values), None)


def reading(values: dict[str, float], at: float) -> dict[str, Any] | None:
    """One reading's gauges and counters, or None when the page is not a vLLM server's."""
    out: dict[str, Any] = {"at": at}
    for key, names in {**GAUGES, **COUNTERS}.items():
        if (v := _first(values, names)) is not None:
            out[key] = v
    if (started := _first(values, PROCESS)) is not None:
        out["process"] = started
    return out if "running" in out or "generation_tokens" in out else None


def facts(now: dict[str, Any], before: dict[str, Any] | None) -> dict[str, Any]:
    """What the agent is shown: requests running and waiting, KV cache in use, and the rates since the reading
    before (``None`` when there is none yet, the server restarted between them, or the two readings came from
    different server processes)."""
    out: dict[str, Any] = {"at": round(now["at"], 1)}
    for key in ("running", "waiting"):
        if key in now:
            out[key] = int(now[key])
    if "kv_cache_used" in now:
        out["kv_cache_used"] = round(float(now["kv_cache_used"]), 3)
    if before and before.get("process") == now.get("process"):
        dt = now["at"] - before["at"]
        delta = {k: now[k] - before[k] for k in COUNTERS if k in now and k in before}
        if dt > 0 and all(v >= 0 for v in delta.values()):  # a counter that went down: the server restarted
            if "generation_tokens" in delta:
                out["output_tokens_per_s"] = round(delta["generation_tokens"] / dt, 1)
            if "prompt_tokens" in delta:
                out["prompt_tokens_per_s"] = round(delta["prompt_tokens"] / dt, 1)
            if delta.get("cache_queries"):
                out["prefix_cache_hit_rate"] = round(delta.get("cache_hits", 0.0) / delta["cache_queries"], 3)
            out["over_s"] = round(dt, 1)
    return out


def metrics_url(base_url: str) -> str:
    """``https://host/v1`` → ``https://host/metrics``."""
    root = base_url.rstrip("/")
    root = re.sub(r"/v1$", "", root)
    return root + "/metrics"


def fetch(url: str, key: str | None = None, timeout: float = 5.0) -> str:
    req = urllib.request.Request(url, headers={"Authorization": f"Bearer {key}"} if key else {})
    with urllib.request.urlopen(req, timeout=timeout) as r:  # noqa: S310 - the job's own model server
        return r.read(2_000_000).decode("utf-8", "replace")


class Watch:
    """Reads the server every ``every`` seconds in a thread and hands each fact set to ``publish``; stops after
    ``GIVE_UP`` failures in a row or when the block ends. Never raises into the job."""

    def __init__(self, base_url: str | None, api_key_env: str | None, publish: Callable[[dict[str, Any]], None],
                 every: float = EVERY, get: Callable[[str, str | None], str] | None = None):
        self.url = metrics_url(base_url) if base_url else None
        self.key = os.environ.get(api_key_env) if api_key_env else None
        self.publish, self.every = publish, every
        self.get = get or (lambda url, key: fetch(url, key))
        self.stop = threading.Event()
        self.working = threading.Event()  # at least one attempt's agent is working: the server is in use
        self.agents: set[Any] = set()  # the attempts whose agent is working
        self.before: dict[Any, dict[str, Any]] = {}  # the last reading of each server process
        self.failures = 0  # answers that were not a metrics page
        self.misses = 0  # readings with no answer at all
        self.thread: threading.Thread | None = None

    def saw(self, record: dict[str, Any]) -> None:
        """A lifecycle record from Harbor: readings run while any attempt's agent is working."""
        kind, who = record.get("event"), record.get("id") or record.get("task")
        if kind == "agent-start":
            self.agents.add(who)
        elif kind in ("agent-end", "verification-start", "end", "cancel"):
            self.agents.discard(who)
        if self.agents:
            self.working.set()
        else:
            self.working.clear()

    def once(self) -> bool:
        """One reading; False once the server is not to be asked again."""
        if not self.url:
            return False
        try:
            now = reading(parse(self.get(self.url, self.key)), time.time())
        except urllib.error.HTTPError as exc:  # it answered, with no metrics page there
            now = None
            if exc.code in (401, 403, 404, 405, 410, 501):  # no page, or the key refused: asking again won't help
                self.failures += 1
                return self.failures < GIVE_UP
            self.misses += 1
            return True
        except (OSError, urllib.error.URLError):  # no answer: asked again later
            self.misses += 1
            return True
        except Exception:  # noqa: BLE001 - a reading is never why a job fails
            self.misses += 1
            return True
        if now is None:  # an answer that is not vLLM's metrics
            self.failures += 1
            return self.failures < GIVE_UP
        self.failures = self.misses = 0
        try:
            out = facts(now, self.before.get(now.get("process")))
            if now.get("process") is not None:
                out["servers_seen"] = len({*self.before, now["process"]} - {None})
            self.publish(out)
        except Exception:  # noqa: BLE001 - as above
            pass
        self.before[now.get("process")] = now
        return True

    def wait(self) -> float:
        """Seconds to the next reading: ``every``, doubled for each reading in a row with no answer."""
        return min(BACKOFF_MAX, self.every * (2 ** min(self.misses, 8)))

    def _loop(self) -> None:
        while not self.stop.is_set():
            if not self.working.is_set():  # no agent working: the server is not touched
                self.stop.wait(1.0)
                continue
            if self.stop.wait(self.wait()):
                return
            if self.working.is_set() and not self.once():
                return

    def __enter__(self) -> Watch:
        if self.url:
            from opentrain.kernel.progress import carry

            self.thread = threading.Thread(target=carry(self._loop), daemon=True, name="server-load")
            self.thread.start()
        return self

    def __exit__(self, *exc: Any) -> None:
        self.stop.set()
