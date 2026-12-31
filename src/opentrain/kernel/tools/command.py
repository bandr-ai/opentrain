"""Any command as a job: the way work in the user's own environment becomes a run.

OpenTrain's own tools cover its recipes (sampling coding tasks, scoring, training on a trainer). Post-training
work is wider than that: a rollout in the user's RL environment, an eval harness of theirs, a training script
on their cluster, a Modal app they launched. ``job_command`` runs such a command in a directory as a server
job, so it is like any other run: it shows in Live and Runs with its log, progress and cost, it can be
cancelled (the whole process group), its cost counts in the chat's spend, a paid one is a plan step,
and the agent is woken when it ends. ``attach_pid`` follows something already running the same way.

``shell`` waits for one command; when a command leaves processes running in the background (``nohup … &``),
``follow_leftovers`` turns them into a job here, so nothing the agent starts is invisible.
"""

from __future__ import annotations

import contextvars
import hashlib
import json
import logging
import os
import re
import signal
import subprocess
import threading
import time
from collections import OrderedDict
from collections.abc import Callable, Iterator
from glob import glob
from itertools import zip_longest
from pathlib import Path
from typing import Any

from opentrain.kernel import cost
from opentrain.kernel.billing import claimed_apps
from opentrain.kernel.failures import SAFE_ENV, SAFE_ENV_CODE, where
from opentrain.kernel.jobs import JobCancelled, JobContext
from opentrain.kernel.tool import ToolContext, ToolError, ToolResult
from opentrain.serve.gpus import MODAL_APP_REF as _MODAL_APP
from opentrain.serve.gpus import ModalWatch, stop_modal_apps
from opentrain.serve.modal_account import active, shell_env, using

TAIL = 15  # log lines handed to the agent when the job ends
REMOTE_POLL = 60.0  # seconds between looks at what a detached launch left running on the provider
REMOTE_UP = "remote_up"
"""The warning kind for a finished command whose app is still up on the provider (said once)."""


def _alive(pid: int, group: bool) -> bool:
    try:
        (os.killpg if group else os.kill)(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True


def _stop(pid: int, group: bool) -> None:
    for sig in (signal.SIGTERM, signal.SIGKILL):
        try:
            (os.killpg if group else os.kill)(pid, sig)
        except (ProcessLookupError, PermissionError):
            return
        for _ in range(20):
            if not _alive(pid, group):
                return
            time.sleep(0.25)


AHEAD_MAX = 200_000
"""Lines remembered while only one of a job's output and its log file has given them."""
METRIC = re.compile(r"\bOPENTRAIN_METRIC\s+(.*)")
"""A log line ``OPENTRAIN_METRIC model=a loss=0.42 file=out/a1.flac`` is one row of the job, every field kept
(``kernel.rows``): what its graphs are drawn from. Its numbers also go on the job's record as series. With ``step=``
(and ``total=``) it is the job's declared progress, tagged with its ``phase=`` (prep, train, eval...)."""
_PHASE = re.compile(r"\bphase=([A-Za-z][\w.-]{0,40})")
PROVIDER_LINE = re.compile(r"Worker disappeared|in-progress inputs will be re-?scheduled|inputs? (?:was|were|will be) "
                           r"re-?scheduled|\b(?:was|been|being) preempted\b|OpenTrain: container start \d+ for this (?:job|run)",
                           re.IGNORECASE)
"""What a provider prints when it runs a function's input again in a new container (Modal: "Worker disappeared,
in-progress inputs will be re-scheduled"; OpenTrain's own job app: "container start N"): machine output."""
RESCHEDULED = ("When Modal re-schedules an input, the function runs again from its start in a new container, and "
               "what the run showed before (its steps, its progress) restarts with it")


def _provider_event(job: JobContext, line: str) -> None:
    """A provider lifecycle line in a job's output: kept on the job (``provider_events``) and told to the chat once."""
    get = getattr(job.jobs.store, "get", None)
    rec = (get("job", job.job_id) or {}) if get else {}
    events = [*(rec.get("provider_events") or []), {"kind": "provider", "at": time.time(), "text": line}][-20:]
    job.note(provider_events=events)
    more = (" OpenTrain's job app keeps $OT_OUT on the volume across starts and sets $OT_ATTEMPT to the start's "
            "number" if rec.get("entry") and rec.get("run_key") else "")
    job.warn(f"provider_{len(events) - 1}", f"the provider reported: \u201c{line}\u201d. {RESCHEDULED}.{more}")


class _Progress:
    """Progress read from the work itself: a regex on its log lines, or a count of files it writes."""

    def __init__(self, job: JobContext, cwd: Path, regex: str | None, files: str | None, total: int | None,
                 on_line: Callable[[str], None] | None = None):
        self.job, self.cwd, self.files, self.total, self.on_line = job, cwd, files, total, on_line
        try:
            self.regex = re.compile(regex) if regex else None
        except re.error as exc:
            raise ToolError(f"progress_regex does not compile: {exc}") from None
        self.last, self.kept = 0.0, 0
        self.has_log = False  # a log file is read beside the output
        self.ahead: OrderedDict[str, int] = OrderedDict()  # {a line that gives numbers: times the log file is ahead with it; below 0: the output}
        self.end: int | None = None  # where the line being read ends in its file (``read_new``)
        self.at: float | None = None  # when the lines being read were read (``read_new``)
        self.run: Any = None  # a ScriptRun: steps, loss and memory read from the output (kernel/script_run.py)
        self.scored: list[str] = []  # metric lines the script printed itself (``frozen.metric_of``): self-scored
        self.facts: Any = None  # kernel fallbacks and metric events kept on the job (kernel/job_facts.py)
        if job is not None:
            from opentrain.kernel.job_facts import JobFacts
            from opentrain.kernel.rows import Log
            from opentrain.kernel.views import Looks

            self.facts = JobFacts(job)
            self.rows = Log(job)
            self.looks = Looks(job, self.rows)
        self.provider_seen: set[str] = set()  # provider lines already recorded (a log replayed after a restart)
        try:
            rec = job.jobs.store.get("job", job.job_id) or {} if job is not None else {}
            self.provider_seen = {str(e.get("text")) for e in rec.get("provider_events") or []}
        except Exception:  # noqa: BLE001 - a stand-in store (tests) may not read
            pass

    def follow(self, own_progress: bool = False, usd_per_hour: float | None = None) -> _Progress:
        from opentrain.kernel.script_run import ScriptRun

        self.run = ScriptRun(self.job, own_progress=own_progress, usd_per_hour=usd_per_hour)
        return self

    def line(self, text: str, from_log: bool = False, at: float | None = None) -> None:
        """One line of the job's output, or (``from_log``) of the log file it names (``log_path``). ``at``: when it was
        printed, where the provider says; else when it was read, one time for all the lines read in one go."""
        at = at or self.at
        if self._twice(text, from_log):
            return
        if self.on_line is not None:
            self.on_line(text)
        heard = None
        if self.run is not None:
            self.run.line(text, at)
            heard, self.run.heard = self.run.heard, None
        result = None
        if '"metric"' in text:
            from opentrain.evals.frozen import metric_of

            if result := metric_of(text):
                self.scored = [*self.scored[-199:], text]
        if self.job is not None and PROVIDER_LINE.search(text):
            said = text.strip()[:300]
            if said not in self.provider_seen:  # the chat is told once what the provider says, however often
                self.provider_seen.add(said)
                _provider_event(self.job, said)
            self.rows.restarted()  # and every time it says it, the work starts again
            if self.run is not None:
                self.run.restarted()  # the steps read from here on are the new start's
        m = METRIC.search(text)
        vals: dict[str, float] = {}
        fields: dict[str, Any] = {}
        if m and self.job is not None:  # the script's own numbers, by name
            from opentrain.kernel.rows import fields_of

            fields = fields_of(m.group(1))
            if "step" in fields:
                fields.pop("total", None)  # where the count ends is no result
            self._row(fields, from_log)
            vals = {k: float(v) for k, v in re.findall(r"([A-Za-z_][\w.]{0,40})=(-?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?)",
                                                         m.group(1))}
            if vals := {k: v for k, v in vals.items() if not ("step" in vals and k == "total")}:  # a total is no series
                self.job.metrics(vals)
            if "step" in vals and self.run is not None:  # progress the job declares, with its phase
                phase = _PHASE.search(m.group(1))
                total = re.search(r"\btotal=(\d+)", m.group(1))
                self.run.declared(int(vals["step"]), int(total.group(1)) if total else None,
                                  phase.group(1) if phase else None, at)
        elif result:
            self._row({"metric": result["metric"], "value": result["value"]}, from_log)
        elif heard:  # a trainer's own log line, in its own words
            self._row(heard, from_log)
        if self.facts is not None:  # each metric line a job event; transformers' kernel fallbacks a fact
            self.facts.line(text, {**vals, **{k: v for k, v in fields.items() if isinstance(v, str)}} or None, result)
        if not self.regex:
            return
        m = self.regex.search(text)
        if not m:
            return
        try:
            nums = [float(g) for g in m.groups() if g is not None]
        except ValueError:
            return
        if len(nums) >= 2 and nums[1] > 0:
            self.job.progress(nums[0] / nums[1], f"{int(nums[0])} of {int(nums[1])}")
        elif len(nums) == 1 and self.total:
            self.job.progress(nums[0] / self.total, f"{int(nums[0])} of {self.total}")
        elif len(nums) == 1:
            self.job.progress(nums[0] if nums[0] <= 1 else nums[0] / 100)

    def _twice(self, text: str, from_log: bool) -> bool:
        """Whether a line that gives numbers is the output's copy of a line the log file gave, or the other way round
        (``| tee`` writes each line to both): the first of the two is read. A line only one of them has is its own. A
        trainer's line is known by its numbers: a logger may put the time before it in one of the two."""
        if not self.has_log:
            return False
        from opentrain.kernel.script_run import parse

        m = METRIC.search(text)
        said = None if m or '"metric"' in text else [r for r in map(parse, text.split("\r")) if r]
        if said == []:
            return False
        key = str(said) if said else m.group(1).strip() if m else text[text.find("{"):].strip()
        by = 1 if from_log else -1
        had = self.ahead.pop(key, 0)
        if had + by:
            self.ahead[key] = had + by
            if len(self.ahead) > AHEAD_MAX:
                self.ahead.popitem(last=False)
        return had * by < 0

    def take_over(self, j: dict[str, Any], out_file: Path | None, log_file: Path | None = None) -> tuple[int, int]:
        """Where a server that takes over job ``j`` reads its output and its log file on from: where the last one said
        it was, or past the last row it kept when that is later. Which lines the two hold both is counted again."""

        def lines(path: Path | None, upto: int) -> Iterator[bytes]:
            try:
                with open(path or os.devnull, "rb") as f:
                    while f.tell() < upto and (raw := f.readline()):
                        yield raw
            except OSError:
                return

        out = max(int(j.get("out_pos") or 0), self.rows.ends(False))
        log = 0
        if log_file is not None:
            self.has_log = True
            known = j.get("log_pos") is not None  # a job from before it was kept: read on from what the file holds now
            log = max(int(j["log_pos"]), self.rows.ends(True)) if known else _size(log_file)
            if log > _size(log_file):  # begun again by its writer
                log = 0
            for pair in zip_longest(lines(out_file, out), lines(log_file, log if known else 0)):
                for raw, from_log in zip(pair, (False, True)):
                    if raw is not None:
                        self._twice(raw.decode(errors="replace"), from_log)
        return out, log

    def _row(self, fields: dict[str, Any], from_log: bool) -> None:
        try:
            self.rows.add(fields, from_log, self.end)
        except Exception:  # noqa: BLE001 - a full disk or an odd value loses the row, never the job
            logging.getLogger("opentrain").warning("could not keep a row of %s", self.job.job_id, exc_info=True)

    def tick(self) -> None:
        if self.facts is not None:
            self.facts.flush()
            if self.rows.count != self.kept:
                self.kept = self.rows.count
                self.job.note(**self.rows.record())
            self.looks.tick()
        if self.run is not None:
            self.run.flush()
        if not self.files or time.time() - self.last < 5:
            return
        self.last = time.time()
        n = len(glob(str(self.cwd / self.files), recursive=True))
        if self.total:
            self.job.progress(n / self.total, f"{n} of {self.total}")
        else:
            self.job.progress(None, f"{n} written")


def _tail_file(path: Path, pos: int, job: JobContext, prog: _Progress, project: Any = None,
               final: bool = False) -> int:
    """New whole lines of a log file (``final``: and a last one with no newline). Resolved again on every read (a
    symlink may change), never a sealed file, only a regular file."""
    from opentrain.kernel.tools.paths import sealed

    def line(text: str) -> None:
        job.log(text)
        prog.line(text, from_log=True)

    try:
        real = path.resolve()
        if (project is not None and sealed(project, real)) or not real.is_file():
            return pos
        if real.stat().st_size < pos:  # its writer began it again
            pos = 0
    except OSError:
        return pos
    return read_new(real, pos, line, final, prog)


def client_log(jobs: Any, job_id: str) -> Path:
    """Where a command job's process writes its output: a file, never a pipe into the server, so the server dying
    cannot end it (a pipe's reader gone kills the writer at its next line)."""
    jobs.dir.mkdir(parents=True, exist_ok=True)
    return jobs.dir / f"{job_id}.out"


_KEEP_EXIT = 'bash -lc "$1"; c=$?; printf %s "$c" > "$2.tmp" && mv -f "$2.tmp" "$2"; exit "$c"'
"""Runs a job's command and writes its exit code beside its output, so how it ended outlives the server that
started it: only a parent process is told an exit code, and after a restart that parent is gone."""


def exit_file(out_file: Path) -> Path:
    return out_file.with_suffix(".exit")


def kept_exit(out_path: str | None) -> tuple[int, float] | None:
    """``(exit code, when it ended)`` a command job's process left on disk; None when it left none (it still runs,
    or it was killed before it could)."""
    if not out_path:
        return None
    p = exit_file(Path(out_path))
    try:
        return int(p.read_text()), p.stat().st_mtime
    except (OSError, ValueError):
        return None


def read_new(path: Path, pos: int, line: Callable[[str], None], final: bool = False,
             prog: _Progress | None = None) -> int:
    """The lines written to ``path`` past ``pos`` (whole lines only, at most 1 MB a read), each to ``line``;
    ``final``: the writer has ended, so everything left, a last line with no newline too. Returns the new position:
    the job keeps it (``out_pos``) so a server that follows it again starts there. ``prog`` is told where each line
    ends, which its rows keep, and when they were read."""
    now = time.time()
    while True:
        try:
            with open(path, "rb") as f:
                f.seek(pos)
                data = f.read(1 << 20)
        except OSError:
            return pos
        if not data:
            return pos
        more = len(data) == 1 << 20
        if final and not more:
            chunk, step = (data[:-1] if data.endswith(b"\n") else data), len(data)
        else:
            end = data.rfind(b"\n")
            if end < 0 and not more:
                return pos
            if end < 0:  # 1 MB with no newline, a progress bar redrawn in place: read up to a redraw
                end = data.rfind(b"\r") if b"\r" in data else len(data) - 1
            chunk, step = data[:end], end + 1
        at = pos
        for raw in chunk.split(b"\n"):
            at += len(raw) + 1
            if prog is not None:
                prog.end, prog.at = min(at, pos + step), now
            line(raw.decode(errors="replace"))
        if prog is not None:
            prog.end = prog.at = None
        pos += step
        if not more:
            return pos


_DOLLARS = re.compile(r"-?\d+(?:\.\d+)?")
PAID = {"modal": [["run"], ["deploy"], ["serve"], ["launch"]], "runpodctl": [["create"], ["start"]],
        "sky": [["launch"], ["exec"], ["start"], ["serve", "up"], ["jobs", "launch"]],
        "gcloud": [["compute", "instances", "create"]], "aws": [["ec2", "run-instances"]], "vastai": [["create"]],
        "prime": [["pods", "create"]]}
"""Programs and subcommands that start work a provider bills (a GPU, a cluster): never run as if they were free."""


def _launches(command: str | None) -> Iterator[tuple[str, list[str]]]:
    """The billed launches ``command`` runs, each as (program and subcommand, its argv), from the programs the shell
    would run (``ops.programs``): a launch named inside quotes or a search pattern is not one."""
    from opentrain.kernel.tools.ops import programs, words_of

    for argv in programs(command or ""):
        words = words_of(argv)
        for sub in PAID.get(argv[0], []):
            if words[:len(sub)] == sub:
                yield " ".join([argv[0], *sub]), argv


def _launch(command: str | None) -> tuple[str, list[str]] | None:
    """The first of ``_launches``, or None."""
    return next(_launches(command), None)


def attached_modal(command: str | None) -> bool:
    """Whether ``command`` starts a Modal app that lives only as long as its local client (``modal run`` without
    ``--detach``)."""
    found = _launch(command)
    return bool(found) and found[0] == "modal run" and not {"--detach", "-d"} & set(found[1])


ATTACHED = (" This `modal run` is attached: if this machine's connection to Modal drops, Modal stops the app and what "
            "it has not saved is lost. With `--detach` the app goes on without this machine; "
            "results written as each batch finishes survive either way.")
"""Said at the launch, when it can still be changed for nothing."""


def leaves_remote(command: str | None) -> bool:
    """Whether ``command`` starts provider work that outlives its own process: stopping the local process does
    not stop it. An attached ``modal run`` stops its app when it ends by itself."""
    return _launch(command) is not None and not attached_modal(command)


def cancel_remote(cancel_command: str | None, cwd: Path) -> str:
    """Run the job's ``cancel_command`` (the provider's own stop). Returns why it failed, or ""."""
    if not cancel_command:
        return ""
    from opentrain.kernel.sandbox import wrap

    try:
        r = subprocess.run(wrap(["bash", "-lc", cancel_command]), cwd=str(cwd), timeout=120, capture_output=True,
                           text=True, env=shell_env())
        failed = f"cancel_command exited {r.returncode}: {(r.stdout + r.stderr).strip()[-300:]}" if r.returncode else ""
    except (OSError, subprocess.SubprocessError) as exc:
        failed = f"cancel_command failed ({exc})"
    return failed and f"{failed}; the provider's resources may still be running"


def stop_work(command: str | None, cancel_command: str | None, cwd: Path, log: Callable[[str], None],
              kill: Callable[[], None], apps: Callable[[], tuple[list[str], set[str], list[str]]]) -> str:
    """Stop everything a job started: what its ``cancel_command`` reaches, its local processes (``kill``), then its Modal
    apps by id (``apps``: ``ModalWatch.started``). Only a command that itself launches on Modal has its apps stopped: any
    other may have printed the page of an app someone else started, so those are named and left alone. Returns, in words,
    what failed and what may still be running."""
    try:
        failed = cancel_remote(cancel_command, cwd)
    finally:
        kill()
    known, unsure, over = apps()
    if not any(name.startswith("modal ") for name, _ in _launches(command)):
        known, unsure = [], {*known, *unsure}
    not_stopped = stop_modal_apps(known)
    left = not_stopped + [
        f"this run printed the page of Modal app {name}, and it is not known whether it started it: it may still be up and "
        "billing (`gpus` lists what is up, `gpu_stop` stops it)" for name in sorted(unsure)]
    if failed:
        log(failed)
        if stopped := [*([] if not_stopped else known), *over]:
            failed += f". Confirmed stopped: {', '.join(stopped)}"
        left.insert(0, failed)
    elif _launch(command) and not (cancel_command or known or unsure or over):
        left.append("no page of a Modal app it started was seen in its output, so one could not be looked for: if it "
                    "started one, that may still be up and billing")
    return "; ".join(left)


def _watch(job: JobContext, project: Any, usd_per_hour: float | None, j: dict[str, Any]) -> ModalWatch:
    """The watch of a job (``j``: its record) for the Modal apps it starts: listed in `gpus` and billed to it when
    OpenTrain's launcher named them or its output has their page."""
    from opentrain.kernel.managed_job import app_names

    return ModalWatch(job.job_id, str(project.state), usd_per_hour, lambda text: job.log(text, own=True),
                      on_claim=lambda apps: job.note(modal_apps=apps), launched=app_names(j),
                      taken=lambda: claimed_apps(project.store, job.job_id))


def paid_launch(command: str | None) -> str | None:
    """The part of ``command`` that starts billed provider work, or None."""
    found = _launch(command)
    return found[0] if found else None


def read_cost(command: str, cwd: Path) -> float | None:
    """Dollars spent so far, as the biller reports them: the last number ``command`` prints. None when it fails."""
    from opentrain.kernel.sandbox import wrap

    try:
        r = subprocess.run(wrap(["bash", "-lc", command]), cwd=str(cwd), capture_output=True, text=True, timeout=60,
                           env=shell_env())
    except (OSError, subprocess.SubprocessError):
        return None
    nums = _DOLLARS.findall((r.stdout or "").replace(",", "").replace("$", ""))
    if r.returncode != 0 or not nums:
        return None
    v = float(nums[-1])
    return v if v >= 0 else None


def _record(ctx: ToolContext, cost_usd: float | None, what: str) -> tuple[Any, str | None]:
    """Record the job's estimate as running work in the chat's spend; it settles to the real cost."""
    if not cost_usd or cost_usd <= 0:
        return None, None
    from opentrain.kernel.spend import Ledger
    from opentrain.kernel.tools.train import _server

    srv = _server(ctx)
    ledger = Ledger(ctx.project.state)
    return ledger, ledger.reserve(float(cost_usd), what, srv.run.run_id)


def remote_state(command: str | None, lines: list[str],
                 started: list[str] | tuple[str, ...] = ()) -> tuple[str, str] | None:
    """What a detached launch left on the provider: ``(apps, state)``. The state is "stopped" once every app the
    launch printed (its app id, or its deployed name) and every app in ``started`` (those the job's watch saw it
    start) has stopped on the provider, else that of one still up ("deployed", "ephemeral (detached)"...). None
    when it cannot be told. Modal only, through ``modal app list --json``. Modal gives no exit status for a
    detached app, so "stopped" says it ended, not that it succeeded."""
    if not (paid_launch(command) or "").startswith("modal"):
        return None
    ids, names = set(started), set()
    for line in lines:
        for app_id, name in _MODAL_APP.findall(line):
            if app_id:
                ids.add(app_id)
            else:
                names.add(name)
    if not ids and not names:
        return None
    from opentrain.serve.gpus import _modal_apps, modal_stopped

    mine = [x for x in _modal_apps() or [] if isinstance(x, dict)
            and (x.get("app_id") in ids or x.get("description") in names)]
    if not mine:
        return None
    live = [x for x in mine if not modal_stopped(x.get("state"))]
    if live:
        return str(live[0].get("app_id") or live[0].get("description")), str(live[0].get("state") or "").lower()
    return ", ".join(dict.fromkeys(str(x.get("app_id") or x.get("description")) for x in mine)), "stopped"


def _ended_remote(rem: dict[str, Any], seconds: float) -> str:
    """How a job that stood for detached work ended: the work stopped on the provider, unverified."""
    first = rem["app"].split(", ")[0]
    return (f"The launch exited 0 and {rem['app']} then stopped on the provider ({seconds:.0f}s in all). Modal "
            "gives no exit status for a detached app, so whether that work succeeded was not seen here (an "
            f"unverified end): read its own output (`modal app logs {first}`, or the files it wrote) before "
            "relying on it")


def _log_ends_in(jobs: Any, job_id: str) -> dict[str, str]:
    """For the result of a job that did not fail by its exit code: the error its log ends in, when it ends in one. A
    script can catch its own error, or lose one part of its work, and exit 0. What the job wrote stands either way, so
    this is a fact of its own beside the state: the plan does not count the step done until someone looked
    (``plan.unverified``)."""
    from opentrain.kernel.failures import crash_in_log

    crash = crash_in_log(jobs.logs(job_id, 2000))
    return {"log_ends_in": crash} if crash else {}


def _log_ends_in_line(r: dict[str, Any]) -> str:
    return (f", but its log ends in an error: {r['log_ends_in']} (whether that lost any of its work was not seen here: "
            "what it wrote says, and `plan item` with its plan step's id records what you found)") if r.get("log_ends_in") else ""


def _reading(watch: ModalWatch) -> Any:
    """What the job's watch metered of the apps it claimed; None before it claimed one."""
    return watch.meter.reading() if watch.claimed else None


def _seen_alive(j: dict[str, Any], log_mtime: float) -> tuple[float, str]:
    """The last moment a managed job's app was seen alive, and how that is known: when Modal says the app stopped,
    else the job log's last line before the restart, else now."""
    from opentrain.kernel import managed_job as mj
    from opentrain.kernel.billing import _ts

    apps = mj.apps_of(j["run_key"], list(j.get("modal_apps") or [])) or []
    if stopped := next((_ts(a.get("stopped_at")) for a in apps if a.get("stopped_at")), None):
        return stopped, "to when Modal says its app stopped"
    if log_mtime:
        return log_mtime, "to its log's last line before the restart"
    return time.time(), "to when it was seen ended"


WROTE_EVERY = 30.0
"""Seconds between looks at the files a running job writes."""

VOLUME_EVERY = 300.0
"""Seconds between looks at the files a job on Modal has saved to its volume folder (a free listing)."""


def _size(path: Path) -> int:
    try:
        return path.stat().st_size
    except OSError:
        return 0


def _outputs(job: JobContext, key: str | None, local_out: Path | None, log_file: Path | None = None,
             output_dir: str | None = None, cwd: Path | None = None, began: float | None = None) -> Any:
    """What looks at a running job's saves (``job_facts.Outputs``): the volume folder of an OpenTrain Modal job
    (``key``), else its local output folder or the ``output_dir`` it was given (what changed there since it
    ``began``), whichever changed last; None for a process OpenTrain did not start, which was never given one."""
    from opentrain.kernel import managed_job as mj
    from opentrain.kernel.job_facts import Outputs, folder_now

    if key:
        return Outputs(job, lambda: mj.saved_now(key), VOLUME_EVERY, first=VOLUME_EVERY,
                       apart=True)
    if local_out is None:
        return Outputs(job, None, WROTE_EVERY, log_file)

    def look() -> dict[str, Any]:
        seen = folder_now(local_out)
        if output_dir and "://" not in output_dir:
            told = folder_now(((cwd or Path()) / output_dir).expanduser(), since=began)
            if told.get("newest_at", 0) > seen.get("newest_at", 0):
                return told
        return seen

    return Outputs(job, look, WROTE_EVERY, log_file)


def _remote_up(job: JobContext, apps: str, seconds: float, cancel_command: str | None) -> None:
    """The command finished but what it started on the provider is still up: said once, in plain words."""
    stop = (f"`jobs stop {job.job_id}` (runs its cancel_command)" if cancel_command else f"`jobs stop {job.job_id}`")
    job.warn(REMOTE_UP, f"its command finished after {seconds / 60:.0f} min; {apps} it started is still up on the "
                        f"provider and bills until it stops. {stop} or `opentrain gpus --stop` ends it")


def _late(job: JobContext, expected_minutes: Any, seconds: float, paid: bool = True) -> None:
    """Past its expected run time (and 2x, 4x): the agent and the person are told once each. Never a stop."""
    from opentrain.kernel.failures import over_time

    for w in over_time(expected_minutes, seconds, paid=paid):
        job.warn(w["kind"], w["text"] + _fallbacks_said(job))


def _fallbacks_said(job: JobContext) -> str:
    """The kernel fallbacks transformers named in the job's output, beside a speed or run-time note."""
    from opentrain.kernel.job_facts import fallback_note

    try:
        note = fallback_note(job.jobs.get(job.job_id))
    except Exception:  # noqa: BLE001 - a fact beside a note never loses the note
        return ""
    return f". In its output, {note}" if note else ""


def command_checks(ctx: ToolContext, command: str | None, workdir: str | None = None, cost_usd: float | None = None,
                   usd_per_hour: float | None = None, progress_regex: str | None = None, log_path: str | None = None,
                   cancel_command: str | None = None, cost_command: str | None = None,
                   expected_minutes: float | None = None, attach_pid: int | None = None) -> tuple[Path, Path | None]:
    """What ``job_command`` refuses before it starts anything, and where it runs and logs: also checked by a ladder's
    custom rung when the ladder starts, before any rung spends."""
    from opentrain.kernel.tools.general import resolve
    from opentrain.kernel.tools.paths import guard

    if bool(command) == bool(attach_pid):
        raise ToolError("give either command (to run) or attach_pid (to follow something already running)")
    cwd = resolve(ctx.project, workdir) if workdir else ctx.project.directory
    if not cwd.is_dir():
        raise ToolError(f"no such directory: {workdir}")
    if command and any(f"{d}/{s}" in command for d in (ctx.project.state.name, ".opentrain")
                       for s in ("heldout", "opentrain.db")):
        raise ToolError("this command reads held-out tasks or the run record, which are sealed so scores stay "
                        "honest; score a model with eval_request or dataset_eval instead")
    log_file = (cwd / log_path) if log_path else None
    if log_file is not None:
        guard(ctx.project, log_file)
    if (usd_per_hour or cost_command) and not cost_usd:  # billed either way: priced and approved before it runs
        raise ToolError("a billed run (usd_per_hour or cost_command) needs cost_usd too: what you expect it to cost "
                        "in all, the estimate the person approves. The meter shows what it has spent as it runs")
    if (launch := paid_launch(command)) and not (cost_usd and expected_minutes):
        raise ToolError(f"`{launch}` starts work a provider bills, so it cannot run as free or open-ended: give "
                        "cost_usd (what you expect it to cost; it needs an approved plan step of kind `command`) and "
                        "expected_minutes (how long you expect it to run: past it, and at 2x and 4x, you and the "
                        "person are told; it is never stopped for it). Add usd_per_hour or cost_command so its spend "
                        "is seen as it runs")
    if leaves_remote(command) and paid_launch(command) != "modal run" and not cancel_command:
        raise ToolError(f"`{paid_launch(command)}` starts work that keeps running (and billing) after this run's own "
                        "process stops, so stopping the run alone cannot stop it: give cancel_command, the provider's "
                        "own stop (e.g. `modal app stop -y <deployed name>`, `runpodctl remove pod <id>`). It runs at "
                        "the timeout and on cancel")
    _Progress(None, cwd, progress_regex, None, None)  # a bad regex fails here, before anything starts
    return cwd, log_file


def job_command(ctx: ToolContext, title: str, command: str | None = None, workdir: str | None = None,
                cost_usd: float | None = None, usd_per_hour: float | None = None, cost_source: str | None = None,
                progress_regex: str | None = None, progress_files: str | None = None, total: int | None = None,
                attach_pid: int | None = None, log_path: str | None = None, cancel_command: str | None = None,
                cost_command: str | None = None, kind: str = "command",
                timeout_minutes: float | None = None, expected_minutes: float | None = None,
                env: dict[str, str] | None = None, output_dir: str | None = None, gpu: str | None = None,
                image: str | None = None, pip: list[str] | None = None, apt: list[str] | None = None,
                python: str | None = None, inputs: list[str] | None = None, parent: str | None = None,
                secrets: list[str] | None = None, base_model: str | None = None, kernels: str | None = None,
                wake_on_metrics: list[str] | None = None, method: str | None = None,
                view: list[dict[str, Any]] | None = None, until_stopped: bool = False) -> ToolResult:
    """``env``: more environment for the command (a ladder's custom rung: where its rows are); not an argument the
    agent sees. ``gpu``, ``image``, ``pip`` or ``apt``: the command is an entry point run on Modal in that
    image (``managed_job``); OpenTrain writes the Modal app. Every run gets an output folder (``OT_OUT``), its
    predictions file checked and recorded, and its lineage. ``base_model`` and ``kernels`` (a Modal job): the kernel
    check (``managed_job.kernel_spec``). ``wake_on_metrics``: metric names whose new lines wake the agent
    (``job_facts``). ``view``: the graphs the agent designed for it (``kernel.views``); what
    is wrong with them, or that there are none, is a note in the result."""
    from opentrain.kernel import managed_job as mj
    from opentrain.kernel import views
    from opentrain.kernel.jobs import fingerprint
    from opentrain.kernel.tools.data import filed_design
    from opentrain.kernel.tools.train import _jobs, _plan_link, _plan_step, _started

    graphs, undrawn = views.drawable(view, lambda j: ctx.project.store.get("job", j) is not None)
    key = mj.new_key()
    managed = bool(gpu or image or pip or apt)
    if kernels and str(kernels).strip().lower() not in mj.KERNEL_MODES:
        raise ToolError(f"kernels: one of {', '.join(mj.KERNEL_MODES)}")
    design = filed_design(ctx) or {}
    design_base = design.get("base_model")
    design_method = (design.get("training") or {}).get("method")
    kspec: dict[str, Any] | None = None
    entry = command
    found: list[dict[str, Any]] = []
    # the Modal profile the job is launched on, and stays with: its own command's `modal` calls too
    account = None if (env or {}).get("MODAL_TOKEN_ID") else (env or {}).get("MODAL_PROFILE") or active()
    if not managed and ((env or {}).get("MODAL_CONFIG_PATH")
                        or re.search(r"\bmodal\s+profile\s+activate\b|\bMODAL_(PROFILE|CONFIG_PATH|TOKEN_ID)=", command or "")):
        account = None  # it picks its account itself
    if managed:
        if not command or attach_pid:
            raise ToolError("gpu, image, pip and apt run a command (your entry point, e.g. `python train.py`) on "
                            "Modal; they do not apply to attach_pid")
        cwd0, _ = command_checks(ctx, command, workdir)  # the entry point itself: sealed data, its folder
        found = _inputs(ctx, inputs, cwd0)
        kspec = mj.kernel_spec(ctx.project.state, kernels, base_model or design_base, bool(base_model), image,
                               python, pip, apt)
        command, usd_per_hour, cost_usd = _managed(ctx, key, command, cwd0, gpu, image, pip, apt, python, found,
                                                   parent, secrets, usd_per_hour, cost_usd, expected_minutes,
                                                   timeout_minutes, kspec)
        output_dir = output_dir or f"{mj.REMOTE_ROOT}/{key}"  # a path in the container, on the volume
        cancel_command = cancel_command or mj.stop_command(key, account)  # the detached app is stopped on Modal by name
    cwd, log_file = command_checks(ctx, command, workdir, cost_usd, usd_per_hour, progress_regex, log_path,
                                   cancel_command, cost_command, expected_minutes, attach_pid)
    if not managed:
        found = _inputs(ctx, inputs, cwd)
    local_out = mj.out_dir(ctx.project, key)
    fp = fingerprint(entry or f"pid {attach_pid}", cwd)
    where_ = {"where": "modal", "gpu": gpu, "image": image, "pip": pip, "apt": apt, "python": python} \
        if managed else None
    if managed:  # the same script in another image or on another GPU is another run
        fp = hashlib.sha256((fp + json.dumps(where_, sort_keys=True)).encode()).hexdigest()[:16]
    env = {**(env or {}), "OT_OUT": str(local_out), "OT_JOB_KEY": key, **({"OT_PARENT": parent} if parent else {}),
           **({"MODAL_PROFILE": account} if account else {})}
    lin = mj.lineage(cwd, fp, found, parent, where_)
    remote_ckpt = f"{output_dir} on the {mj.VOLUME} Modal volume" if managed else None
    paid = bool((cost_usd or 0) > 0 or (usd_per_hour or 0) > 0 or cost_command)
    step = _plan_step(ctx, "command", command=command, cwd=cwd) if paid else _named_free(ctx)
    if method or _trains(ctx, step):  # free training (a local run) waits for the research too
        from opentrain.kernel.tools.train import research_first

        research_first(ctx, "a training run" + (f" ({method})" if method else ""))
    ledger, rid = _record(ctx, cost_usd, title)

    def run(job: JobContext) -> Any:
        from opentrain.recipes.defaults import canonical

        job.note(output_dir=output_dir, design_base_model=design_base, design_method=design_method,
                 **({"method": canonical(method)} if method else {}),
                 **({"views": graphs} if graphs else {}),
                 outputs=str(local_out), run_key=key, lineage=lin, **({"entry": entry} if managed else {}),
                 **({"modal_profile": account} if account else {}),
                 **({"wake_on_metrics": [str(w) for w in wake_on_metrics]} if wake_on_metrics else {}))
        job.note(command=command, workdir=str(cwd), pid=attach_pid, log_path=str(log_file) if log_file else None,
                 usd_per_hour=usd_per_hour, provider=cost_source or None,
                 estimate_usd=cost_usd, reservation=rid, began=time.time(), cancel_command=cancel_command,
                 cost_command=cost_command, expected_minutes=expected_minutes, **({"until_stopped": True} if until_stopped else {}),
                 deadline=time.time() + timeout_minutes * 60 if timeout_minutes else None)  # a restart keeps it
        watch = _watch(job, ctx.project, usd_per_hour, _jobs(ctx).get(job.job_id))
        if command:  # what an attached process started before now cannot be told from what was there
            watch.start()
            job.note(modal_before=sorted(watch.before) if watch.before is not None else None)
        prog = _Progress(job, cwd, progress_regex, progress_files, total, watch.line) \
            .follow(own_progress=bool(progress_regex or progress_files), usd_per_hour=usd_per_hour)
        prog.has_log = log_file is not None
        billed: list[float] = []  # the latest real cost cost_command reported
        checked = [0.0]

        def _bill(final: bool = False) -> None:
            if not cost_command or (not final and time.time() - checked[0] < 60):
                return
            checked[0] = time.time()
            v = read_cost(cost_command, cwd)
            if v is not None:
                billed[:] = [v]
                job.cost(v, cost_source or "billed", final=final)
        t0, code, pos = time.time(), None, 0
        remote: tuple[str, str] | None = None
        done_at: float | None = None

        def _so_far() -> tuple[float, str] | None:
            """The job's cost while it runs: its apps' containers so far once they are seen and metered, else its
            run time at the rate given; None with neither."""
            began = (_jobs(ctx).get(job.job_id) or {}).get("work_began")
            usd, kind = cost.booked({cost.METERED: cost.metered(_reading(watch)), cost.ACCRUED: cost.accrued(
                {"usd_per_hour": usd_per_hour, "began": t0, "work_began": began}, time.time(), "so far", up=_up())})
            return None if kind == cost.QUOTE else (usd, kind)

        def _up() -> bool:
            """Whether a container of the job may be running: False only for a job OpenTrain put on Modal while Modal,
            asked, has shown none. Anything else is counted from its start, as nobody can say it is not running."""
            return not (managed and watch.claimed and watch.meter.none_up())

        # with cost_command the biller's own figure is shown instead
        stop_meter = job.meter(_so_far) if not cost_command else (lambda: None)
        outputs = _outputs(job, key if managed else None, local_out if command else None, log_file,
                           output_dir, cwd, t0)

        def _stop_all(kill: Callable[[], None] = lambda: None) -> str:
            # OpenTrain's own app (``managed``) is found and stopped by its cancel_command
            return stop_work(None if managed else command, cancel_command, cwd, job.log, kill,
                             (lambda: ([], set(), [])) if managed else watch.started)

        def _check() -> None:
            """Keep the spend current (the biller's figure; past the estimate the agent and the person are told,
            and the job goes on), say when it runs past its expected time (it goes on), and stop the job at its
            timeout, a failure that says so."""
            _bill()
            watch.check()
            outputs.check()
            if done_at is None:  # once the command finished, it is not running late: what it left up is said apart
                _late(job, expected_minutes, time.time() - t0, paid)
            if timeout_minutes and time.time() - t0 >= timeout_minutes * 60 and not job.cancel_event.is_set():
                job.stop(f"stopped at its timeout ({timeout_minutes:g} min) {where(job.jobs.get(job.job_id))}.")
        client: _Client | None = None
        try:
            if command:
                from opentrain.kernel import procs
                from opentrain.kernel.sandbox import wrap

                # pipefail: `train.py | tee log` or `| tail` must not turn a crash into exit 0, also inside a
                # script it runs (`bash run.sh`): SHELLOPTS carries the option to every bash started under it.
                # SAFE_ENV turns off known crashes (FlashInfer's sampler, hub kernels) unless the user set them.
                out_file = client_log(_jobs(ctx), job.job_id)
                exit_file(out_file).unlink(missing_ok=True)
                with open(out_file, "ab") as out_fh:  # a file, not a pipe: the process outlives a server that dies
                    proc = subprocess.Popen(wrap(["bash", "-c", _KEEP_EXIT, "job",
                                                  "set -o pipefail; export SHELLOPTS\n" + command,
                                                  str(exit_file(out_file))]), cwd=str(cwd), stdout=out_fh, stderr=subprocess.STDOUT,
                                            stdin=subprocess.DEVNULL, start_new_session=True,
                                            env={**SAFE_ENV, **os.environ, "OPENTRAIN_AGENT": ctx.agent.name,
                                                 "OPENTRAIN_JOB": job.job_id, **(env or {})})
                job.note(pid=proc.pid, out_path=str(out_file), out_pos=0, log_pos=0, keeps_exit=True)
                procs.record(ctx.project.state, proc.pid, owner=job.job_id, what=f"run {job.job_id}: {command}",
                             log_path=str(out_file), resumable=True)
                out_pos, out_saved, out_seen = 0, time.time(), 0

                def _line(text: str) -> None:
                    if managed:
                        _note_up(job, text)
                    job.log(text)
                    prog.line(text)

                if managed:
                    client = _Client(job, _line, out_file)
                take = client.take if client is not None else _line
                # the shell may exit while workers it started still run: follow the whole group
                while proc.poll() is None or _alive(proc.pid, True):
                    job.follow_point()  # the server going away leaves the process running: the next one follows it
                    if job.cancel_event.is_set():
                        def _kill(pid: int = proc.pid, pos: int = out_pos) -> None:
                            _stop(pid, True)
                            read_new(out_file, pos, take, final=True, prog=prog)  # the page of an app just started

                        raise JobCancelled(_stop_all(_kill))
                    _check()
                    out_pos = read_new(out_file, out_pos, take, prog=prog)
                    if (size := _size(out_file)) > out_seen:  # any output is the job moving, also a progress
                        out_seen = size                       # bar redrawn in place that gives no whole line
                        job.touch()
                    if time.time() - out_saved >= 5:
                        out_saved = time.time()
                        job.note(out_pos=out_pos, log_pos=pos)
                    if log_file:
                        pos = _tail_file(log_file, pos, job, prog, ctx.project)
                    prog.tick()
                    time.sleep(1)
                out_pos = read_new(out_file, out_pos, take, final=True, prog=prog)
                job.note(out_pos=out_pos, log_pos=pos)
                procs.forget_owner(ctx.project.state, job.job_id)
                code = proc.returncode
                if managed and not code:  # the client only launched: the work is followed on Modal by its ref
                    code = _follow_managed(job, key, local_out, cancel_command, cwd, prog, _check)
                if not code and leaves_remote(command) and not managed:  # OpenTrain's app: its client waits for it
                    # `modal deploy` and the like return at once while what they started bills on: the job
                    # stands for it until it stops on the provider, the timeout or a cancel (which stops it). Only the
                    # first ends it well, and only when it can be seen.
                    job.log("the command finished; what it started keeps running until it stops on the provider, "
                            "the timeout or a cancel (which stops it)", own=True)
                    done_at = time.time()
                    job.note(command_done_at=done_at)  # not "running" any more: no quiet or late warnings
                    looked = time.time()
                    while not job.cancel_event.is_set():
                        job.follow_point()
                        _check()
                        if time.time() - looked >= REMOTE_POLL:
                            looked = time.time()
                            st = remote_state(command, _jobs(ctx).logs(job.job_id, 200),
                                              watch.claimed)
                            if st and st[1] == "stopped":
                                remote = st
                                job.log(f"{st[0]} is {st[1]} on the provider", own=True)
                                break
                            if st:
                                _remote_up(job, f"Modal app {st[0]} ({st[1]})", done_at - t0, cancel_command)
                        time.sleep(1)
                    if job.cancel_event.is_set():
                        raise JobCancelled(_stop_all())
            else:
                assert attach_pid is not None
                try:
                    group = os.getpgid(attach_pid) == attach_pid
                except ProcessLookupError:
                    raise RuntimeError(f"no process {attach_pid} is running") from None
                job.log(f"following process {attach_pid}{' and its group' if group else ''}", own=True)
                saved = 0.0
                while _alive(attach_pid, group):
                    job.follow_point()
                    if job.cancel_event.is_set():
                        raise JobCancelled(_stop_all(lambda: _stop(attach_pid, group)))
                    _check()
                    if log_file:
                        pos = _tail_file(log_file, pos, job, prog, ctx.project)
                    if time.time() - saved >= 5:
                        saved = time.time()
                        job.note(log_pos=pos)
                    prog.tick()
                    time.sleep(2)
            if log_file:
                _tail_file(log_file, pos, job, prog, ctx.project, final=True)
            prog.tick()
        finally:
            if client is not None:
                client.unread()
            stop_meter()
            _bill(final=True)
            watch.finish()
            if watch.claimed:
                job.note(modal_apps=watch.claimed)  # the billing reconcile replaces the estimate with their bill
                if g := watch.meter.reading().gpu:
                    job.note(metered_gpu=g)  # the GPU Modal says it ran on: its measured cost is kept per GPU
            spent = 0.0
            if billed:  # what the biller says; the agent's cost_source names who reports cost_command's figure
                spent, _, _ = cost.book(ctx.project, job.job_id, billed={
                    "usd": round(billed[0], 4), "source": cost_source or "billed", "through": time.time()})
            elif paid or _reading(watch) is not None:  # until the provider's bill is read (billing.reconcile)
                up = _up() or bool((_jobs(ctx).get(job.job_id) or {}).get("work_began"))
                if not up:  # a short run can come and go between two looks: what it left says whether it ran
                    up, _ = _note_ran(job, key)
                spent, kind, how = cost.book(ctx.project, job.job_id, metered=cost.metered(_reading(watch)),
                                             accrued=cost.accrued(_jobs(ctx).get(job.job_id), time.time(), "to its end",
                                                                  up=up))
                job.log(f"booked ${spent:.2f} for now ({kind}): {how}. The provider's bill replaces it once it can "
                        "be read", own=True)
        prog.tick()
        _end_facts(job, ctx.project.state, local_out, None if managed else output_dir, cwd, t0, kspec)
        from opentrain.kernel.failures import ExitError, passed_errors

        if code:
            raise ExitError(_with_report(f"exit code {code}. Last log lines:\n"
                                         + "\n".join(_jobs(ctx).logs(job.job_id, TAIL)),
                                         _jobs(ctx).get(job.job_id), cwd, ctx.project),
                            code, _jobs(ctx).logs(job.job_id))

        pred = mj.check_predictions(local_out / mj.PREDICTIONS)
        job.note(predictions=pred, lineage={**lin, "output_checkpoint": remote_ckpt or _checkpoint(output_dir,
                                                                                                    local_out, cwd)})
        try:  # scores it printed itself: kept as self-scored (not frozen), with the call that freezes the script
            from opentrain.evals.frozen import record_self_scored

            own = record_self_scored(ctx.project.state, job.job_id, prog.scored, command=entry or command,
                                     files=[i["path"] for i in found if i.get("path")], outputs=local_out,
                                     directory=cwd, session_id=ctx.session_id)
            if own:
                job.note(self_scored=own)
        except Exception:  # noqa: BLE001 - a note about the result, never a reason to lose it
            logging.getLogger("opentrain").exception("self-scored lines of %s", job.job_id)
        passed = passed_errors(_jobs(ctx).logs(job.job_id, 2000))
        return {"exit": code, "seconds": round(time.time() - t0, 1), "cost_usd": spent or None,
                **_log_ends_in(_jobs(ctx), job.job_id),
                **({"errors_on_the_way": passed} if passed else {}),
                "outputs": str(local_out), **({"predictions": pred["path"]} if pred else {}),
                **({"remote": {"app": remote[0], "state": remote[1], "verified": False}} if remote else {})}

    # model folders it wrote, however it ends: candidates the deliverable lists until one is a version
    work = _on_account(_keeps_written(run, ctx.project, local_out, None if managed else output_dir, cwd,
                                      key=key if managed else None), account)

    def summary(r: Any) -> str:
        tail = _jobs(ctx).logs(job["id"], TAIL)
        j = _jobs(ctx).get(job["id"])
        out_line = f"Outputs: {r.get('outputs')}" + (f" (what it saved stays at {remote_ckpt})" if managed else "") + "."
        if p := mj.predictions_line(j.get("predictions")):
            out_line += " " + p
        if own := j.get("self_scored"):
            from opentrain.evals.frozen import self_scored_line

            slug = re.sub(r"[^a-z0-9]+", "-", title.lower()).strip("-")[:40] or "my"
            out_line += " " + self_scored_line(own, f"{slug}-score")
        if rem := r.get("remote"):
            head = _ended_remote(rem, r["seconds"])
        else:
            head = (f"Exit code {r.get('exit')}" if r.get("exit") is not None else "The process ended") + \
                f" after {r['seconds']:.0f}s"
        head += _log_ends_in_line(r)
        if errs := r.get("errors_on_the_way"):
            head += (f". It went on after {len(errs)} error{'s' if len(errs) != 1 else ''} in its log and finished, so "
                     f"check what was skipped: {'; '.join(errs[:3])}" + (f"; and {len(errs) - 3} more" if len(errs) > 3 else ""))
        return _with_report(head + ". " + out_line + " Last log lines:\n" + "\n".join(tail), j, cwd, ctx.project)

    try:
        job = _jobs(ctx).start_local(ctx.session_id, kind or "command", title[:120], work, summarize=summary,
                                     fingerprint=fp)
    except Exception:
        if ledger is not None and rid:
            ledger.release(rid)
        raise
    _plan_link(ctx, step, job, hint=entry or "")  # the item it names (or is named for), paid or not
    started = _started(job, title[:80])
    started.output += (f" Its output folder ($OT_OUT) is {remote_ckpt}; small files come back to {local_out} when "
                       "it ends." if managed else f" Its output folder ($OT_OUT) is {local_out}.")
    if kspec and kspec.get("mode") in ("auto", "refresh"):
        started.output += (f" Kernels: before the entry runs, the kernel packages {kspec['base_model']}'s modeling "
                           f"code can run its fast paths on (base model from {kspec['from']}) are "
                           + ("installed from the wheels an earlier check on this image found" if kspec.get("known")
                              else "found on a CPU container of this image, any missing one built once for its torch, "
                                   "CUDA and Python and kept on the volume, and installed")
                           + "; the result is in job_status `kernels` (kernels: \"off\" skips this).")
    elif kspec:
        started.output += f" {mj.kernels_line(kspec)}"
    if attached_modal(command):
        started.output += ATTACHED
    if missing := unsafe_image(command, cwd):
        started.output += " " + missing
    if paid and (builtin := builtin_note(ctx)):
        started.output += " " + builtin
    started.output += views.notes_text(undrawn)
    return started


def _trains(ctx: ToolContext, step: str | None) -> bool:
    """The plan step a free script was named for trains (``review.trains``: its kind, method or what it implements)."""
    if not step:
        return False
    from opentrain.kernel import review
    from opentrain.kernel.plan import show

    try:
        s = next((s for s in (show(ctx.project, ctx.session_id) or {}).get("steps") or [] if s.get("id") == step), None)
    except Exception:  # noqa: BLE001 - a plan that cannot be read names no training step
        return False
    return bool(s) and review.trains(s)


def _named_free(ctx: ToolContext) -> str | None:
    """A free script is on a plan step only when its call named one: a helper script is no step's work by itself."""
    from opentrain.kernel import plan, worklist

    prefer = worklist.step_for(ctx.project, ctx.session_id, getattr(ctx, "for_item", None))
    if not prefer or getattr(ctx, "under_ladder", False):
        return None
    return plan.attach(ctx.project, ctx.session_id, "command", None, prefer) or None


def _managed(ctx: ToolContext, key: str, entry: str, cwd: Path, gpu: str | None, image: str | None,
             pip: list[str] | None, apt: list[str] | None, python: str | None, found: list[dict[str, Any]],
             parent: str | None, secrets: list[str] | None, usd_per_hour: float | None, cost_usd: float | None,
             expected_minutes: float | None, timeout_minutes: float | None,
             kernels: dict[str, Any] | None = None) -> tuple[str, float, float | None]:
    """The entry point as a Modal run: the app written to the job's output folder, the command that runs it,
    its price per hour and (from expected_minutes, when no estimate was given) its estimate."""
    import shlex
    import sys

    from opentrain.install import add_extra
    from opentrain.kernel import managed_job as mj
    from opentrain.recipes.backends import missing_modules
    from opentrain.recipes.backends.modal_backend import CPU_RATE, RATES, configured, rate

    if gpu and gpu.split(":")[0] not in RATES:
        raise ToolError(f"no Modal GPU {gpu!r}; one of {', '.join(RATES)} (`H100:2` for two)")
    if missing_modules("modal"):
        raise ToolError(f"this runs on Modal, and the modal package is missing: {add_extra('modal')}")
    ok, how = configured()
    if not ok:
        raise ToolError(f"this runs on Modal, which is not set up here: {how}")
    here = cwd.resolve()
    mounts = [(item["path"], f"/root/inputs/{Path(item['path']).name}") for item in found
              if "path" in item and here not in Path(item["path"]).parents and Path(item["path"]) != here]
    per_hour = usd_per_hour or round((rate(gpu) if gpu else CPU_RATE) * 3600, 4)
    if not cost_usd and expected_minutes:
        cost_usd = max(0.01, round(per_hour * float(expected_minutes) / 60, 2))
    local_out = mj.out_dir(ctx.project, key)
    spec = mj.modal_spec(key, entry, cwd, local_out, gpu=gpu, image=image, pip=pip, apt=apt, python=python,
                         mounts=mounts, parent=parent, secrets=secrets,
                         timeout=mj.timeout_s(timeout_minutes, expected_minutes), state=ctx.project.state,
                         env=dict(SAFE_ENV), kernels=kernels)
    app = local_out / "modal_job.py"
    app.write_text(mj.modal_app(spec))
    # detached: the app goes on when this client ends (a server restart), and the job is followed again on Modal
    return f"{shlex.quote(sys.executable)} -m modal run --detach {shlex.quote(str(app))}", per_hour, cost_usd


def _end_facts(job: JobContext, state: Path, local_out: Path, output_dir: str | None, cwd: Path, began: float,
               kspec: dict[str, Any] | None) -> None:
    """Facts the ended job leaves on its record: what it wrote (``job_facts.wrote``) and what its kernel check
    found (``managed_job.record_kernels``). A failed look loses only that fact."""
    from opentrain.kernel import managed_job as mj
    from opentrain.kernel.job_facts import wrote

    try:
        job.note(wrote=wrote(local_out, output_dir, cwd, began, in_workdir=kspec is None, state=state,
                             left=(job.jobs.get(job.job_id).get("left_on_volume") if kspec is not None else None)))
    except Exception:  # noqa: BLE001 - a fact about the result, never a reason to lose it
        logging.getLogger("opentrain").exception("what job %s wrote", job.job_id)
    if kspec is None:
        return
    try:
        got = mj.record_kernels(state, local_out, kspec)
        job.note(kernels=got or {k: kspec.get(k) for k in ("mode", "base_model", "from", "why") if kspec.get(k)})
    except Exception:  # noqa: BLE001
        logging.getLogger("opentrain").exception("kernels of job %s", job.job_id)


def _ended_as(job: JobContext, exc: BaseException | None) -> str:
    """How the job is ending, for what it wrote: succeeded, timed_out (it stopped at its timeout), cancelled, or
    failed (a crash, an exit code, or another limit of its own)."""
    from opentrain.kernel.progress import Cancelled

    if exc is None:
        return "succeeded"
    if isinstance(exc, (JobCancelled, Cancelled)):
        if not job.stopped:
            return "cancelled"
        return "timed_out" if "timeout" in str(job.stopped) else "failed"
    return "failed"


def _on_account(work: Callable[[JobContext], Any], profile: str | None) -> Callable[[JobContext], Any]:
    """``work`` with every call to Modal going to the profile the job was launched on."""

    def run(job: JobContext) -> Any:
        with using(profile):
            return work(job)

    return run


def _keeps_written(work: Callable[[JobContext], Any], project: Any, local_out: Path, output_dir: str | None,
                   cwd: Path, key: str | None = None) -> Callable[[JobContext], Any]:
    """``work`` with the model folders it wrote recorded as candidates (``candidates.from_job``) whatever its
    end: a job that saved weights and then crashed, timed out or was cancelled still wrote them. Its ``wrote``
    record is taken first when the end it reached did not take it; for OpenTrain's Modal job (``key``) that is read
    from the volume (``_left_by_stopped``). A failed record never changes how the job ends."""

    def run(job: JobContext) -> Any:
        exc: BaseException | None = None
        started = time.time()
        result: Any = None
        try:
            result = work(job)
            return result
        except BaseException as e:
            exc = e
            raise
        finally:
            try:
                j = job.jobs.get(job.job_id) or {}
                unread = bool(key) and ((j.get("left_on_volume") or {}).get("at") or 0) < started
                if unread:
                    _left_by_stopped(job, key, local_out)
                    j = job.jobs.get(job.job_id) or j
                if unread or j.get("wrote") is None:
                    from opentrain.kernel.job_facts import wrote

                    job.note(wrote=wrote(local_out, output_dir, cwd, float(j.get("began") or time.time()),
                                         in_workdir=key is None, state=project.state,
                                         left=j.get("left_on_volume") if key else None))
                    j = job.jobs.get(job.job_id) or j
                from opentrain.evals.candidates import from_job

                from_job(project.state, j, project.directory, job_state=_ended_as(job, exc),
                         log_ends_in=(result or {}).get("log_ends_in"))
            except Exception:  # noqa: BLE001 - a record beside the result, never a reason to lose it
                logging.getLogger("opentrain").exception("model folders written by %s", job.job_id)

    return run


def _inputs(ctx: ToolContext, inputs: list[str] | None, cwd: Path) -> list[dict[str, Any]]:
    """The inputs a job names, each identified for its lineage: a local file or folder (with its hash), else an
    id (a Hugging Face dataset, a version). Sealed data is refused: it never reaches a job."""
    from opentrain.kernel import managed_job as mj
    from opentrain.kernel.tools.paths import sealed

    out = []
    for raw in inputs or []:
        s = str(raw).strip()
        if not s:
            continue
        p = Path(s).expanduser()
        p = (p if p.is_absolute() else cwd / p).resolve()
        if sealed(ctx.project, p):
            raise ToolError(f"input {s} is sealed (held-out tasks or the run record), so scores stay honest; score "
                            "a model with eval_request or dataset_eval instead")
        if p.exists():
            out.append(mj.identify(p))
        elif s.startswith(("/", "./", "../", "~")):
            raise ToolError(f"input {s}: no such file or folder")
        else:
            out.append({"id": s})
    return out


def _checkpoint(output_dir: str | None, local_out: Path, cwd: Path) -> str | None:
    """Where the job's output checkpoint is: the folder it was told to save to, else its output folder when it
    wrote anything there."""
    if output_dir:
        return output_dir if "://" in output_dir else str((cwd / output_dir).expanduser().resolve())
    try:
        return str(local_out) if any(local_out.iterdir()) else None
    except OSError:
        return None


NOTE_KEY = "builtin_trainer_note"
"""Session metadata: the recipe the built-in-trainer note was last given for, so a chat hears it once per recipe."""


def _built_in(ctx: ToolContext, method: Any, settings: dict[str, Any] | None = None) -> tuple[str, Any, Any] | None:
    """``(framework, its capabilities, the chat's Trainfile)`` when `run dataset` trains ``method`` on this chat's
    trainer, else None."""
    from opentrain.kernel.tools.data import _tf, designed_framework
    from opentrain.recipes import frameworks as F

    tf = _tf(ctx)
    fw = designed_framework({"settings": settings or {}}) or str(getattr(tf, "framework", "") or "") \
        or F.NATIVE.get(tf.trainer, "own")
    try:
        cap = F.capabilities(fw, tf.trainer)
    except ValueError:  # a framework OpenTrain has no spec for: run dataset cannot train it
        return None
    return (fw, cap, tf) if cap is not None and method in cap.methods else None


def built_in_steps(ctx: ToolContext, steps: Any) -> tuple[Any, str | None]:
    """The plan's steps with training on the built-in trainer by default, and what to tell the agent about it. A
    ``command`` step that trains (it names a ``method``, or ``implements`` the method of the chat's recipe) with a
    method `run dataset` has here becomes a ``train`` step, unless it says why it needs its own script
    (``script_why``) or its script already ran. A default the agent overrides in a line, never a refusal."""
    try:
        return _built_in_steps(ctx, steps)
    except Exception:  # noqa: BLE001 - a default for the plan is never why it cannot be set
        return steps, None


def _built_in_steps(ctx: ToolContext, steps: Any) -> tuple[Any, str | None]:
    from opentrain.kernel.plan import _record
    from opentrain.kernel.tools.data import chat_training
    from opentrain.recipes.defaults import canonical

    if not isinstance(steps, list):
        return steps, None
    t = chat_training(ctx)
    ran = {s["id"] for s in (_record(ctx.project, ctx.session_id) or {}).get("steps") or [] if s.get("job_id")}
    out, moved, used = [], [], None
    for i, s in enumerate(steps):
        parts = s.get("implements") if isinstance(s, dict) else None
        if (isinstance(s, dict) and s.get("kind") == "command" and s.get("about") != "base"
                and not str(s.get("script_why") or "").strip() and str(s.get("id") or f"s{i + 1}") not in ran):
            parts = [parts] if isinstance(parts, str) else parts or []
            # a step that says it runs other parts (the data, the eval) does not train, whatever method it names
            named = (s.get("method") or t.get("method")) if "method" in parts else None if parts else s.get("method")
            method = canonical(named)
            if method and method != "prompt" and (found := _built_in(ctx, method, t.get("settings"))):
                used = found
                s = {**{k: v for k, v in s.items() if k != "implements"}, "kind": "train", "method": method}
                moved.append((str(s.get("label") or s.get("title") or s.get("id") or f"step {i + 1}"), method))
        out.append(s)
    if not moved or used is None:
        return steps, None
    from opentrain.recipes import frameworks as F

    fw, cap, tf = used
    pick = F.DEFAULT.get(tf.trainer)
    if pick and fw == F.NATIVE.get(tf.trainer) and (dc := F.capabilities(pick, tf.trainer)) and moved[0][1] in dc.methods:
        fw = f"{pick} (own loop as fallback)"
    return out, ("Planned on the built-in trainer: " + "; ".join(f"{label} ({m})" for label, m in moved)
                 + f". Run each with `run dataset` ({fw} on {tf.trainer}): it has the crash settings, pinned versions, "
                 "smoke runs and adapters that serve. The rows go in with `data import` and are graded by the dataset's "
                 "grader. One stage after another (SFT then RL) is two train steps, the second with settings "
                 "{\"init_from\": <the first's version>}; `eval pick` compares versions and averages the best. If a step "
                 "needs something this cannot do, set the plan again with `script_why` on it saying what, and your "
                 "script runs as you wrote it.")


def builtin_note(ctx: ToolContext) -> str | None:
    """Paid script work in a chat whose recipe (designed, or set by hand) ``run dataset`` trains on this trainer: what the built-in
    trainer already handles, once per chat and recipe. A fact beside the result, never a refusal: the script runs."""
    try:
        return _builtin_note(ctx)
    except Exception:  # noqa: BLE001 - a note beside a result is never why the result fails
        return None


def _builtin_note(ctx: ToolContext) -> str | None:
    from opentrain.kernel.plan import root_session
    from opentrain.kernel.tools.data import chat_training, designed_framework, filed_design
    from opentrain.recipes import frameworks as F
    from opentrain.recipes.defaults import canonical

    design = filed_design(ctx)
    if not design:  # a recipe written with `recipe set` alone is this chat's recipe just as well
        own = chat_training(ctx)
        if not own:
            return None
        design = {"id": str(own.get("name") or "set"), "training": own, "base_model": own.get("base_model")}
    t = design.get("training") or {}
    method = str(canonical(t.get("method") or design.get("method")) or "").lower()
    if not (found := _built_in(ctx, method, t.get("settings"))):
        return None
    fw, cap, tf = found
    base = str(design.get("base_model") or tf.base_model or "")
    key = "|".join((str(design.get("id") or ""), method, base, fw, tf.trainer))
    root = root_session(ctx.project, ctx.session_id)
    meta = (ctx.project.session(root) or {}).get("metadata") or {}
    if meta.get(NOTE_KEY) == key:
        return None
    ctx.project.store.update("session", root, {"metadata": {NOTE_KEY: key}})
    opts = [o for o in cap.options.get(method, ()) if o not in ("packages", "kernels")]
    every = F.EVERY_RUN.get(tf.trainer, ())
    handles = [f"the known-crash settings (`{SAFE_ENV_CODE}`)",
               "a LoRA adapter the evaluator and vLLM load",
               "a smoke run first (`smoke: true`: seconds per step and memory, for cents)"]
    if every:
        handles.append("pinned package versions and the kernel check")
    pick = F.DEFAULT.get(tf.trainer)
    if pick and not (designed_framework(t) or getattr(tf, "framework", "")) and (dc := F.capabilities(pick, tf.trainer)) and method in dc.methods:
        handles.append(f"{pick} as the default framework, set up as its docs say, with the own loop as fallback")
    if opts:
        handles.append("the recipe settings " + ", ".join(opts))
    who = f", framework {fw}" if fw != F.NATIVE.get(tf.trainer) else ""
    from opentrain.recipes.models import turn_end_fact

    fact = turn_end_fact(base, tf.trainer) if base else None  # measured on the base model's own weights
    return (f"Note: this recipe's method ({method} on {base or 'the chat model'}{who}) runs on trainer {tf.trainer} "
            f"with `run dataset`, which already handles {'; '.join(handles)}. A script has to do these itself; if it "
            f"does, put the same settings in its image and check its adapter loads on the served model. The script "
            "runs as asked." + (f" {fact}" if fact else ""))


def _report(j: dict[str, Any], cwd: Path, project: Any) -> str:
    """The end-of-job report of a script job (kernel/script_run.py); a failed look loses only the report."""
    from opentrain.kernel.script_run import report

    try:
        return report(j, cwd, project=project)
    except Exception as exc:  # noqa: BLE001 - the job's result stands without it
        return f"(the end-of-run report could not be made: {type(exc).__name__}: {exc})"


def _with_report(text: str, j: dict[str, Any], cwd: Path, project: Any) -> str:
    """``text`` with the end-of-job report after it, when there is one (not for a command that trains nothing),
    and the facts the job left: what it wrote, its kernels, the kernel fallbacks its output named."""
    from opentrain.kernel import managed_job as mj
    from opentrain.kernel.job_facts import fallback_note, wrote_line

    r = _report(j, cwd, project)
    facts = [x for x in (wrote_line(j.get("wrote")), mj.kernels_line(j.get("kernels")),
                         (_upper(fallback_note(j)) + ".") if j.get("kernel_fallbacks") else "") if x]
    out = f"{text}\n{r}" if r else text
    return out + ("\n" + "\n".join(facts) if facts else "")


def _upper(text: str) -> str:
    return text[:1].upper() + text[1:]


def unsafe_image(command: str | None, cwd: Path) -> str | None:
    """A Modal app whose image runs vLLM or transformers without SAFE_ENV: what to add. The command's own
    environment does not reach a Modal container, so known crashes there must be turned off in the image."""
    if not (paid_launch(command) or "").startswith("modal"):
        return None
    m = re.search(r"modal\s+(?:run|deploy|serve)\s+(?:-\S+\s+)*([^\s:]+\.py)", command or "")
    try:
        src = (cwd / m.group(1)).read_text(errors="replace") if m else ""
    except OSError:
        return None
    if "Image" not in src or not re.search(r"vllm|transformers|trl|unsloth", src, re.IGNORECASE):
        return None
    if all(k in src for k in SAFE_ENV):
        return None
    return (f"Note: {m.group(1)} builds a Modal image for vLLM or transformers without OpenTrain's known-crash "
            f"settings, and this run's environment does not reach the container. Add `{SAFE_ENV_CODE}` to the "
            "image (FlashInfer's sampler and hub kernels crashed runs on Modal GPUs before).")


_REDIRECT = re.compile(r">>?\s*([^\s;&|]+)")


def follow_leftovers(ctx: ToolContext, pgid: int, command: str, cwd: Path) -> str | None:
    """``shell`` left processes running in the background: follow them as a job. Returns the job id."""
    if not _alive(pgid, True):
        return None
    logs = [m for m in _REDIRECT.findall(command) if m not in ("/dev/null", "&1", "&2")]
    log_path = logs[-1] if logs else None
    jobs = ctx.project.services.get("jobs")
    if jobs is None:
        return None

    def work(job: JobContext) -> Any:
        job.note(command=command, workdir=str(cwd), pid=pgid, log_path=str(cwd / log_path) if log_path else None,
                 log_pos=0)
        job.log(f"following what this command left running in the background: {command[:300]}", own=True)
        watch = _watch(job, ctx.project, None, {})
        prog = _Progress(job, cwd, None, None, None, watch.line).follow()
        pos, t0, saved = 0, time.time(), time.time()
        while _alive(pgid, True):
            job.follow_point()
            if job.cancel_event.is_set():
                raise JobCancelled(stop_work(command, None, cwd, job.log, lambda: _stop(pgid, True), watch.started))
            if log_path:
                pos = _tail_file(cwd / log_path, pos, job, prog, ctx.project)
            if time.time() - saved >= 5:
                saved = time.time()
                job.note(log_pos=pos)
            prog.tick()
            time.sleep(2)
        if log_path:
            _tail_file(cwd / log_path, pos, job, prog, ctx.project, final=True)
        prog.tick()
        return {"exit": None, "seconds": round(time.time() - t0, 1)}

    def summary(r: Any) -> str:
        return _with_report(f"The background processes ended after {r['seconds']:.0f}s. Last log lines:\n"
                            + "\n".join(jobs.logs(job["id"], TAIL)), jobs.get(job["id"]), cwd, ctx.project)

    job = jobs.start_local(ctx.session_id, "command", f"background: {command[:80]}", work, summarize=summary)
    return job["id"]


def _meter_again(job: JobContext, j: dict[str, Any], workdir: Path, reading: Any = lambda: None) -> Any:
    """Keep a followed job's cost current from its own start, not from the restart: what it cost before counts toward
    the person's limit too. Its biller's figure when it named one, else its containers (``reading``), else its run
    time at its rate. Returns what stops it."""
    asked = [0.0]

    def so_far() -> tuple[float, str] | None:
        if j.get("cost_command"):
            if time.time() - asked[0] < 60:
                return None
            asked[0] = time.time()
            v = read_cost(j["cost_command"], workdir)
            return None if v is None else (v, "billed")
        usd, kind = cost.booked({cost.METERED: cost.metered(reading()),
                                 cost.ACCRUED: cost.accrued(j, time.time(), "so far")})
        return None if kind == cost.QUOTE else (usd, kind)

    return job.meter(so_far)


def resume(jobs: Any, j: dict[str, Any]) -> bool:
    """The server restarted while this command job's processes ran on: follow them again under the same job,
    with its log, its meter and its spend entry, instead of marking it failed. One that ended while the server was
    down ends as it did, by the exit code it left (``kept_exit``)."""
    from opentrain.kernel import procs

    pid = int(j["pid"])
    try:
        group = os.getpgid(pid) == pid
        alive = _alive(pid, group)
    except ProcessLookupError:
        group, alive = False, False
    if alive and procs.reused(jobs.project.state, j["id"], pid):  # another program has that pid now: not ours to
        group, alive = False, False                               # follow, and never ours to stop
    ours = alive
    if j.get("entry") and j.get("run_key"):
        # OpenTrain's own Modal app runs detached: what it does is asked of Modal, not of its local client (whose
        # output went to the server that is gone)
        return resume_managed(jobs, j)
    per_hour, deadline = j.get("usd_per_hour"), j.get("deadline")
    estimate = j.get("estimate_usd")
    t0 = float(j.get("began") or time.time())
    workdir = Path(j.get("workdir") or ".")
    # what the command started on a provider bills on after its process ended: keep standing for it (not for one that
    # ``shell`` left running, which only ever stood for its processes: it has neither)
    holding = leaves_remote(j.get("command")) and bool(j.get("cancel_command") or j.get("run_key"))
    if not alive and not holding and kept_exit(j.get("out_path")) is None:  # it ended while the server was down: booked when it is marked failed
        try:  # what the provider says of the apps its output named: a fact on the failed job
            with using(j.get("modal_profile")):
                st = remote_state(j.get("command"), jobs.logs(j["id"], 400), j.get("modal_apps") or ())
        except Exception:  # noqa: BLE001 - the job is marked failed either way
            st = None
        if st:
            jobs.store.update("job", j["id"], {"restart_note": (
                f"its local process had ended; Modal app {st[0]} it started was {st[1]} when the server came back"
                + (" (an attached `modal run` app stops when its client ends; `--detach` keeps it running)"
                   if st[1] != "stopped" and "--detach" not in (j.get("command") or "") else ""))})
        return False
    log_file = Path(j["log_path"]) if j.get("log_path") else None
    project = jobs.project

    out_file = Path(j["out_path"]) if j.get("out_path") else None  # the process's own output, past what was read

    def work(job: JobContext) -> Any:
        if ours:
            job.log(f"the server restarted; following process {pid} again", own=True)
            job.note(seen={"by": "local process", "at": time.time(), "state": "running",
                           "said": f"process {pid} is running"})
        else:
            job.log(f"process {pid} ended while the server was down", own=True)
        watch = _watch(job, project, per_hour, j)  # carried on from where the earlier server's was
        watch.before = None if j.get("modal_before") is None else set(j["modal_before"])
        for aid in j.get("modal_apps") or []:
            watch.claimed.append(aid)
            watch.meter.add(aid)
        watch.line("\n".join(jobs.logs(j["id"], 400)))
        prog = _Progress(job, workdir, None, None, None, watch.line).follow(usd_per_hour=per_hour)

        def up() -> bool:
            return ours and _alive(pid, group)

        def ended() -> float:
            """When it ended: when it left its exit code, unless what it started ran on after that."""
            kept = None if holding else kept_exit(j.get("out_path"))
            return kept[1] if kept else time.time()

        (out_pos, pos), out_saved = prog.take_over(j, out_file, log_file), time.time()

        def _line(text: str) -> None:
            job.log(text)
            prog.line(text)

        remote: tuple[str, str] | None = None
        looked = 0.0  # it may have stopped on the provider while the server was down: the first look says
        outputs = _outputs(job, None, Path(j["outputs"]) if j.get("outputs") and j.get("command") else None, log_file,
                           j.get("output_dir"), workdir, t0)
        stop_meter = _meter_again(job, j, workdir, lambda: _reading(watch))
        try:
            while up() or holding:
                job.follow_point()
                outputs.check()
                out_pos = read_new(out_file, out_pos, _line, prog=prog) if out_file else out_pos
                if time.time() - out_saved >= 5:
                    out_saved = time.time()
                    job.note(out_pos=out_pos, log_pos=pos)
                watch.check()
                if holding and time.time() - looked >= REMOTE_POLL and not up():
                    looked = time.time()
                    st = remote_state(j.get("command"), jobs.logs(j["id"], 200), watch.claimed)
                    if st and st[1] == "stopped":
                        remote = st
                        job.log(f"{st[0]} is {st[1]} on the provider", own=True)
                        break
                    if st:
                        job.note(command_done_at=j.get("command_done_at") or time.time())
                        _remote_up(job, f"Modal app {st[0]} ({st[1]})", time.time() - t0, j.get("cancel_command"))
                if up():  # a finished command whose app is still up is not running late
                    _late(job, j.get("expected_minutes"), time.time() - t0,
                          bool(estimate or per_hour or j.get("cost_command")))
                if deadline and time.time() >= float(deadline) and not job.cancel_event.is_set():
                    # also when it passed while the server was down: the first look stops it
                    job.stop(f"stopped at its timeout {where(j)}.")
                if job.cancel_event.is_set():
                    def _kill(pos: int = out_pos) -> None:
                        if up():
                            _stop(pid, group)
                        if out_file:
                            read_new(out_file, pos, _line, final=True, prog=prog)

                    raise JobCancelled(stop_work(j.get("command"), j.get("cancel_command"), workdir, job.log, _kill,
                                                 watch.started))
                if log_file:
                    pos = _tail_file(log_file, pos, job, prog, project)
                prog.tick()
                time.sleep(2)
            if log_file:
                pos = _tail_file(log_file, pos, job, prog, project, final=True)
            if out_file:
                out_pos = read_new(out_file, out_pos, _line, final=True, prog=prog)
                job.note(out_pos=out_pos, log_pos=pos)
            procs.forget_owner(project.state, j["id"])
            prog.tick()
        finally:
            stop_meter()
            watch.finish()
            spent = 0.0
            if j.get("reservation") or watch.claimed:  # paid, or it started Modal apps
                spent, _, _ = cost.book(project, j["id"], metered=cost.metered(_reading(watch)),
                                        accrued=cost.accrued(j, ended(), "to its end, followed after a restart"))
        code = (kept_exit(j.get("out_path")) or (None, 0.0))[0]
        # it writes its exit code last, whatever the code: with none, it was killed
        killed = code is None and bool(j.get("keeps_exit")) and not remote
        if code or killed:
            from opentrain.kernel.failures import ExitError

            why = f"exit code {code}" if code else "the process was killed before it could finish (it left no exit code)"
            message = _with_report(f"{why}. Last log lines:\n" + "\n".join(jobs.logs(j["id"], TAIL)),
                                   jobs.get(j["id"]), workdir, project)
            raise ExitError(message, code, jobs.logs(j["id"])) if code else RuntimeError(message)
        return {"exit": code, "seconds": round(ended() - t0, 1), "cost_usd": spent or None,
                **_log_ends_in(jobs, j["id"]),
                **({"remote": {"app": remote[0], "state": remote[1], "verified": False}} if remote else {})}

    def summary(r: Any) -> str:
        head = (_ended_remote(r["remote"], r["seconds"]) if r.get("remote") else
                (f"Exit code {r['exit']}" if r.get("exit") is not None else "The process ended")
                + f" after {r['seconds']:.0f}s")
        return _with_report(f"{head} (followed again after a server restart){_log_ends_in_line(r)}. Last log lines:\n"
                            + "\n".join(jobs.logs(j["id"], TAIL)), jobs.get(j["id"]), workdir, project)

    out_dir = Path(j["outputs"]) if j.get("outputs") else workdir / ".no-outputs"
    jobs.start_local(j.get("session_id"), "command", j.get("title") or "command",
                     _on_account(_keeps_written(work, project, out_dir, j.get("output_dir"), workdir),
                                 j.get("modal_profile")),
                     summarize=summary, job_id=j["id"])
    return True


def app_logs(app_id: str) -> subprocess.Popen:
    """``modal app logs <app> -f --timestamps``: the app's own output (a free call), each line prefixed with the time
    Modal logged it, as a process to read lines from until the app stops. Without ``-f`` it prints what is there and
    exits; without ``-u`` its lines wait in a buffer. Modal sends the app's earlier lines too (``LogCursor``)."""
    import sys

    from opentrain.serve.modal_account import cli_env

    return subprocess.Popen([sys.executable, "-u", "-m", "modal", "app", "logs", app_id, "-f", "--timestamps"],
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                            start_new_session=True, env=cli_env())



def _ended_on_volume(job: JobContext, key: str, local_out: Path, seen: Any) -> tuple[int | None, dict[str, Any], int]:
    """What OpenTrain's Modal job left once Modal says it stopped: how its entry exited and what it saved (read
    from the volume, ``managed_job.left_on_volume``), its small files copied back, and the kernel packages its
    container installed merged into ``kernels.json``. Returns (exit code or None when no end was recorded,
    the facts, how many files came back). Nothing here depends on a local client having lived to the end."""
    from opentrain.kernel import managed_job as mj

    facts = {"at": time.time(), **mj.left_on_volume(key)}
    job.note(left_on_volume=facts)
    try:
        copied = mj.fetch_small(key, local_out, facts)
    except OSError:
        copied = 0
    mj.merge_kernels(local_out)
    job.log(f"outputs on the {mj.VOLUME} volume at {mj.REMOTE_ROOT}/{key}; {copied} small files copied to "
            f"{local_out}", own=True)
    ended = facts.get("exit") if isinstance(facts.get("exit"), dict) else None
    if ended is None and getattr(seen, "exit", None):
        ended = seen.exit  # the call's own return: the volume could not say
    code = ended.get("code") if ended else None
    try:
        return (int(code) if code is not None else None), facts, copied
    except (TypeError, ValueError):
        return None, facts, copied


def _reader(key: str) -> str:
    """The name of the thread that reads a stopped job's folder."""
    return f"read {key}"


def _read_stopped(key: str, launched: str | None, local_out: Path, wait: bool) -> dict[str, Any]:
    """What a stopped Modal job left on the volume, with where its app stood when it was read (``app``, ``mj.APP_END``).
    The volume is read before the app list is asked, so a slow list costs no file, and again once Modal lists the app as
    stopped: a container being stopped may still save. ``wait``: ask again while the app is stopping. It has
    ``LOOK_SECONDS`` in all, in a thread of its own; then the last read is what is known."""
    from opentrain.kernel import managed_job as mj

    got = {"at": time.time(), "path": f"{mj.REMOTE_ROOT}/{key}", "error": f"no answer from Modal in {mj.LOOK_SECONDS:g} s"}
    over = threading.Event()

    def read(app: str) -> None:
        nonlocal got
        facts = {"at": time.time(), "app": app, **mj.left_on_volume(key)}
        if got.get("error") or not facts.get("error"):
            got = facts
        mj.fetch_small(key, local_out, facts)

    def look() -> None:
        nonlocal got
        read("not asked")
        while not over.is_set():
            app = mj.app_end(key, launched)
            got = {**got, "app": "running" if app == "stopped" else app}  # what is read so far was read before it stopped
            if app == "stopped":
                return read(app)
            if app != "running" or not wait:
                return
            over.wait(2)

    reader = threading.Thread(target=contextvars.copy_context().run, args=(look,), daemon=True,  # the job's Modal account
                              name=_reader(key))
    reader.start()
    reader.join(mj.LOOK_SECONDS)
    over.set()
    return got


def _left_by_stopped(job: JobContext, key: str, local_out: Path) -> None:
    """What OpenTrain's Modal job left when it did not end by itself (stopped, past its timeout, cut at its launch): the
    same record ``_ended_on_volume`` keeps, with ``app``. The stop was sent before this, and the job ends whatever Modal
    answers."""
    from opentrain.kernel import managed_job as mj

    launched = ((job.jobs.get(job.job_id) or {}).get("provider_ref") or {}).get("app_id")
    facts = _read_stopped(key, launched, local_out, wait=True)
    job.note(left_on_volume=facts)
    job.log(mj.left_line(facts), own=True)


def look_again(jobs: Any, job_id: str) -> None:
    """Read an ended Modal job's folder once more, when its record says what it saved is not known (``left_on_volume``
    could not be read, or was read before its app had stopped): called when someone asks how the job stands. Once the
    app was stopped, or a second look found no app of it listed, there is no more to learn."""
    from opentrain.evals.candidates import from_job
    from opentrain.kernel.job_facts import wrote

    j = jobs.get(job_id)
    left = j.get("left_on_volume") or {}
    if j["state"] not in ("succeeded", "failed", "cancelled") or not j.get("run_key") or left.get("last") or not (
            left.get("error") or left.get("app", "stopped") != "stopped"):
        return
    if any(t.name == _reader(j["run_key"]) for t in threading.enumerate()):  # Modal has not answered the last look yet
        return
    local_out, project = Path(j["outputs"]), jobs.project
    with using(j.get("modal_profile")):
        facts = _read_stopped(j["run_key"], (j.get("provider_ref") or {}).get("app_id"), local_out, wait=False)
    if facts.get("error"):
        return
    facts["last"] = facts["app"] == "not listed"
    jobs.store.update("job", job_id, {"left_on_volume": {**{k: None for k in left}, **facts}, "wrote": wrote(
        local_out, None, Path(j["workdir"]), float(j.get("began") or 0), state=project.state, left=facts)})
    from_job(project.state, jobs.get(job_id), project.directory, job_state=j["state"],
             log_ends_in=(j.get("result") or {}).get("log_ends_in"))


def _note_up(job: JobContext, text: str) -> None:
    """The first line OpenTrain's Modal job prints (``managed_job.STARTED``): its container is up, so its GPU time
    counts from here (``cost.accrued``). Only the first start is kept."""
    from opentrain.kernel.managed_job import up_at

    if (at := up_at(text)) and not (job.jobs.store.get("job", job.job_id) or {}).get("work_began"):
        job.note(work_began=at)


def _note_ran(job: JobContext, key: str) -> tuple[bool, float | None]:
    """At a job's end, what the volume says of its run (``managed_job.ran``): whether it ran, and when it ended. When
    its container came up is kept, unless its own line said so already."""
    from opentrain.kernel import managed_job as mj

    ran, up, ended = mj.ran(key)
    if up and not (job.jobs.store.get("job", job.job_id) or {}).get("work_began"):
        job.note(work_began=up)
    return ran, ended


class _Client:
    """What the local client of OpenTrain's Modal job prints, to its file ``out``. Up to its launch line it is the launch
    (the image build, an error), passed on to ``line``. After it the client shows the app's first seconds until it exits,
    and the app's log, followed next, sends them again from its first line: they stay in the file, so none is counted
    twice, and are read from it at the end only when that log never was (``unread``)."""

    def __init__(self, job: JobContext, line: Callable[[str], None], out: Path):
        self.job, self.line, self.out = job, line, out
        self.launched = bool(self._kept().get("client_held"))  # an earlier server read the launch line

    def _kept(self) -> dict[str, Any]:
        return self.job.jobs.store.get("job", self.job.job_id) or {}

    def take(self, text: str) -> None:
        from opentrain.kernel.managed_job import LAUNCHED

        if self.launched:
            return
        self.line(text)
        if text.startswith(LAUNCHED):
            self.launched = True
            self.job.note(client_held=True)  # a server that follows it again reads the app's log from its start

    def unread(self) -> None:
        """The work is over here, however it ended: what was left in the file is shown if nothing else showed it."""
        if not self.launched or self._kept().get("log_cursor"):
            return
        from opentrain.kernel.managed_job import LAUNCHED

        lines: list[str] = []
        read_new(self.out, 0, lines.append, final=True)
        for text in lines[next((n + 1 for n, x in enumerate(lines) if x.startswith(LAUNCHED)), len(lines)):]:
            self.line(text)
        self.launched = False  # once


def _follow_managed(job: JobContext, key: str, local_out: Path, cancel_command: str | None, cwd: Path,
                    prog: _Progress, tick: Callable[[], None]) -> int:
    """After the launch exited 0: the job's ref kept, its work followed on Modal (``remote.follow``) until Modal says
    it stopped, then how it ended read from the volume. Returns the entry's exit code; raises when no end of the
    entry was recorded."""
    from opentrain.kernel import managed_job as mj
    from opentrain.kernel import remote as rm

    backend = rm.ModalJob(key)
    ref = backend.launched(local_out)
    if ref is None:
        job.log(f"the launch exited 0 but left no {mj.LAUNCH_FILE}; the run is followed by its app's name on Modal",
                own=True)
        ref = {"provider": "modal", "app_id": None, "function_call_id": None}
    else:
        rm.keep_ref(job, ref)

    def line(text: str, at: float | None = None) -> None:
        _note_up(job, text)
        job.log(text)
        prog.line(text, at=at)

    def each() -> None:
        tick()
        prog.tick()

    seen = rm.follow(job, backend, ref, on_line=line, tick=each, poll=REMOTE_POLL,
                     on_cancel=lambda: cancel_remote(cancel_command, cwd))
    code, facts, _ = _ended_on_volume(job, key, local_out, seen)
    if code is None:
        from opentrain.kernel.failures import JobFailure

        left = mj.left_line(facts)
        raise JobFailure(f"Modal says the work stopped ({seen.said}), and no record of its entry ending was found. {left}",
                         kind="provider_stopped", facts={"app": ref.get("app_id"), "provider_state": seen.state,
                                                         "left_on_volume": left})
    return code


def resume_managed(jobs: Any, j: dict[str, Any]) -> bool:
    """The server (re)started while OpenTrain's Modal app for this job was launched or running. The work is Modal's:
    the job is followed by its ref (``provider_ref``, kept at launch) with the same follower the launch uses
    (``remote.follow``). A launch the earlier server left running (its client still building the image) is
    followed to its end first, from its own output file. Once Modal says the work stopped, how its entry ended and
    what it left are read from its output folder on the volume, and its small files come back here. It succeeds
    only when its entry is recorded to have exited 0."""
    from opentrain.kernel import managed_job as mj
    from opentrain.kernel import procs
    from opentrain.kernel import remote as rm

    key = j["run_key"]
    per_hour, deadline = j.get("usd_per_hour"), j.get("deadline")
    t0 = float(j.get("began") or time.time())
    workdir = Path(j.get("workdir") or ".")
    local_out = Path(j.get("outputs") or mj.out_dir(jobs.project, key))
    project = jobs.project
    backend = rm.backend_for(j) or rm.ModalJob(key)

    log_file = jobs.dir / f"{j['id']}.log"
    read_to = log_file.stat().st_mtime if log_file.exists() else 0.0  # the log's last line before the restart

    def work(job: JobContext) -> Any:
        prog = _Progress(job, workdir, None, None, None).follow(usd_per_hour=per_hour)
        outputs = _outputs(job, key, None)

        def line(text: str, at: float | None = None) -> None:
            _note_up(job, text)
            job.log(text)
            prog.line(text, at=at)

        def each() -> None:
            outputs.check()
            if deadline and time.time() >= float(deadline) and not job.cancel_event.is_set():
                # also when it passed while the server was down: the first look stops it
                job.stop(f"stopped at its timeout {where(j)}.")
            _late(job, j.get("expected_minutes"), time.time() - t0)
            prog.tick()

        out = Path(j.get("out_path") or client_log(jobs, j["id"]))
        client = _Client(job, line, out)
        pid = j.get("pid")
        ref = j.get("provider_ref") if isinstance(j.get("provider_ref"), dict) else None
        if ref is None and isinstance(pid, int) and _alive(pid, True):  # the launch itself is still running
            job.log(f"the server restarted while this run's launch (process {pid}) ran; following it again", own=True)
            job.note(seen={"by": "local process", "at": time.time(), "state": "launching"})
            pos, _ = prog.take_over(j, out)
            while _alive(pid, True):
                job.follow_point()
                if job.cancel_event.is_set():
                    _stop(pid, True)
                    client.unread()
                    raise JobCancelled(cancel_remote(j.get("cancel_command"), workdir))
                each()
                pos = read_new(out, pos, client.take, prog=prog)
                job.note(out_pos=pos)
                time.sleep(1)
            pos = read_new(out, pos, client.take, final=True, prog=prog)
            job.note(out_pos=pos)
            procs.forget_owner(project.state, j["id"])
        if ref is None and (ref := backend.launched(local_out)) is not None:
            rm.keep_ref(job, ref)
        ref = ref or {"provider": "modal", "app_id": None, "function_call_id": None}
        first = backend.state(ref)
        job.note(seen=first.record(), provider_state={"app": ref.get("app_id"), "state": first.state,
                                                      "said": first.said, "at": first.at})
        # Modal could not be asked: it may well still run, so it is followed until Modal says otherwise
        live = first.state != "stopped"
        job.log(f"the server restarted; Modal says: {first.said or first.state}"
                + ("; following it there again" if live else ""), own=True)
        stop_meter = _meter_again(job, j, workdir) if live else (lambda: None)
        seen = first
        try:
            if live:
                # an app whose first lines were held was never shown here: its log is read from its start
                shown = 0.0 if (jobs.get(j["id"]) or {}).get("client_held") else read_to
                seen = rm.follow(job, backend, ref, on_line=line, tick=each, poll=REMOTE_POLL, read_to=shown,
                                 on_cancel=lambda: cancel_remote(j.get("cancel_command"), workdir))
            prog.tick()
        finally:
            client.unread()
            stop_meter()
            # its run time at its rate, to the last moment it was seen alive; the provider's bill replaces it
            to, why = _seen_alive(j, time.time() if live else read_to)
            _, ended = _note_ran(job, key)
            now = jobs.get(j["id"])
            if ended and ended > to:  # it ran on after the last sign of it here
                to, why = ended, "to when its entry ended"
            if to <= float(now.get("work_began") or 0.0):  # it came up after that sign, and its end is not known
                to, why = time.time(), "to when it was seen ended"
            spent, _, _ = cost.book(project, j["id"], accrued=cost.accrued(now, to, why))
        code, facts, copied = _ended_on_volume(job, key, local_out, seen)
        pred = mj.check_predictions(local_out / mj.PREDICTIONS)
        job.note(predictions=pred)
        said = mj.left_line(facts)
        if code != 0:
            how = f"its entry exited {code}" if code is not None else "no record of its entry ending was found"
            message = f"followed after a server restart: {how}. {said} Last log lines:\n" + "\n".join(
                jobs.logs(j["id"], TAIL))
            from opentrain.kernel.failures import ExitError, JobFailure

            if code is not None:  # its own code's exit: what it printed says why
                raise ExitError(message, code, jobs.logs(j["id"]))
            raise JobFailure(message, kind="provider_stopped" if live else "restart_lost",
                             facts={"app": ref.get("app_id"), "provider_state": seen.state, "left_on_volume": said})
        return {"exit": 0, "seconds": round(time.time() - t0, 1), "cost_usd": spent or None,
                "outputs": str(local_out), "copied": copied, "left_on_volume": facts, **_log_ends_in(jobs, j["id"]),
                **({"predictions": pred["path"]} if pred else {})}

    def summary(r: Any) -> str:
        return _with_report(f"Its entry exited 0 on Modal (followed again after a server restart; {r['seconds']:.0f}s "
                            f"since it began){_log_ends_in_line(r)}. {mj.left_line(r.get('left_on_volume'))} {r.get('copied', 0)} small "
                            f"files came back to {r.get('outputs')}. Last log lines:\n"
                            + "\n".join(jobs.logs(j["id"], TAIL)), jobs.get(j["id"]), workdir, project)

    jobs.start_local(j.get("session_id"), "command", j.get("title") or "command",
                     _on_account(_keeps_written(work, project, local_out, None, workdir, key=key),
                                 j.get("modal_profile")),
                     summarize=summary, job_id=j["id"])
    return True
