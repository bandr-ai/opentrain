"""What the agent's own training script says about its run, read from its output: the same safety net the built-in
trainer has.

A script started with ``run command`` prints its progress in its own words. This reads the common ones without a
case per framework: a step counter ("step 10/200", "Step: 10 of 200", a training progress bar "25/200 [00:30<"),
a loss ("loss=0.31", "loss: 0.31", "'loss': 0.31"), memory ("peak_memory_gb=21.3", "mem: 900MB"), and dict or
JSON lines ({'loss': 0.41, 'epoch': 0.5}, {"step": 3, "loss": 1.2}). Validation and eval losses are not the
training loss and are left out; a run's closing summary (its mean ``train_loss``) is not a reading.

What it reads goes on the job in the fields the built-in path uses (``curve``, ``steps_seen``, ``runtime.clock``,
``progress``), so the running-job warnings (quiet, NaN loss) and the forecast work the
same. Once the first steps are timed the agent gets an early check (``early_note``: speed, memory, loss, the
forecast to finish), so a bad run is caught for cents; and when the job ends, a report (``report``): steps done
against planned, loss start to end, the warnings it raised, and whether the saved weights it claims are there and
are of the intended base model. Nothing here stops or refuses anything: it says what the output shows, and what
it could not see.
"""

from __future__ import annotations

import ast
import json
import logging
import math
import re
import threading
import time
from pathlib import Path
from typing import Any

from opentrain.kernel.charts import keep
from opentrain.kernel.failures import SMOKE_STEPS, observe

log = logging.getLogger("opentrain.script_run")

_NUM = r"(nan|[-+]?inf|[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:e[-+]?\d+)?)"
_STEP = re.compile(r"(?<![\w.])step\b['\"]?\s*[:=]?\s*(\d+)(?:\s*(?:/|of)\s*(\d+))?", re.IGNORECASE)
_BUILD = re.compile(r"^\s*(?:=>|#\d+\b|-->|\[\d+/\d+\]\s*(?:RUN|FROM|COPY))|^\s*Step\s+\d+\s*/\s*\d+\s*:\s*[A-Z]{3,}\b")
"""An image build's own steps ("=> Step 3: RUN pip install", "#5 [2/4] RUN ..."): not training."""
_TRAINING_WORDS = re.compile(r"\b(?:loss|lr|learning[_ ]rate|grad[_ ]?norm)\b", re.IGNORECASE)
_BAR = re.compile(r"^\s*(?:(train\w*|epoch[\s\d/]*|step\w*)\s*:?\s*)?\d+%\|[^|]*\|\s*(\d+)/(\d+)\s*\[", re.IGNORECASE)
"""A progress bar with no label, or one labelled as training: a data loader's "Map: 45%|...|" is not a step."""
RANK = {"declared": 4, "dict": 3, "text": 3, "bar_loss": 3, "bar_label": 2, "bar": 1}
"""How much a source of step readings is trusted: progress the job declares (``OPENTRAIN_METRIC step=… total=…
phase=…``) over a step said with its loss or total, over a training-labelled bar, over a bare bar (which may count
data rows or an eval). Only declared progress is the job's progress; the rest is text read from its output."""
DECLARED = "declared"
CRASH_GAP_S = 5.0
"""Crashes this close together are one crash (chained tracebacks, every rank of one launch failing at once):
separate restarts are seconds apart at least."""
_PREFIX = re.compile(r"^\s*(?:\[(?:rank|default)?\d+\]:?|rank\s*\d+\s*[:|]|\(\w+ pid=\d+\))\s*", re.IGNORECASE)
"""A rank or worker prefix ("[rank0]: ", "[default1]:", "(Worker pid=12)") before a log line."""
_CHAINED = re.compile(r"During handling of the above exception|The above exception was the direct cause|"
                      r"ChildFailedError|torch\.distributed\.elastic", re.IGNORECASE)
_LOSS = re.compile(r"(?<![\w.-])(?:train[/_ ]?)?loss\b['\"]?\s*[:=]?\s*['\"]?" + _NUM + r"(?![\w.])", re.IGNORECASE)
_NOT_TRAIN = re.compile(r"(?:eval|val|valid|validation|test|dev)[\s_/-]*$", re.IGNORECASE)
_MEM = re.compile(r"(?<![\w.])(?:peak[_ ]?)?(?:gpu[_ ]?)?mem(?:ory)?(?:[_ ](?:allocated|reserved|used|max))?(?:[_ ]?(gb|gib|mb|mib))?"
                  r"['\"]?\s*[:=]\s*" + _NUM + r"\s*(GB|GiB|MB|MiB)?", re.IGNORECASE)
_DICT = re.compile(r"\{[^{}]*\}")
_WHAT = r"\b(?:model|adapter|checkpoint|weights|lora)s?\b"
_SAVED = re.compile(r"(?:\b(?:sav(?:ed|ing)|wrote|writing)\b[^\n]{0,40}?" + _WHAT + r"|" + _WHAT
                    + r"[^\n]{0,30}?\b(?:saved|written)\b)[^\n]{0,30}?\b(?:to|in|at|into)\s+['\"]?([^\s'\"]+)",
                    re.IGNORECASE)
"""Where a script says it saved its model ("Saving model checkpoint to out/checkpoint-200", "adapter saved to x")."""
_OUT_FLAG = re.compile(r"--(?:output[_-]?dir|output[_-]?path|save[_-]?dir|out[_-]?dir|output)[= ]['\"]?([^\s'\"]+)")

_TB = re.compile(r"Traceback \(most recent call last\)")
_EXC_LINE = re.compile(r"^(?:[\w.]+\.)?[A-Z]\w*(?:Error|Exception|Exit|Interrupt|Fault)\b:?.*")
_RUNNER = re.compile(r"Runner failed with exit code|Runner terminated|container (?:exited|crashed|failed)|"
                     r"exited with (?:exit )?code [1-9]|restarting (?:the )?container|Worker (?:died|crashed)",
                     re.IGNORECASE)
"""A container or worker ending in failure, as providers print it while a remote function is retried."""
CRASH_LOOP = 3
"""Crashes seen in a script's output before the agent is told it is crash-looping: the count at which a trainer's
own startup watch calls it (``STARTUP_CRASHES`` in recipes/backends/modal_backend.py). Said once, never a stop."""

STEP_KEYS = ("step", "global_step", "train/global_step", "iteration", "iter")
TOTAL_KEYS = ("total_steps", "max_steps", "total")  # a bare "total" only beside a step key
LOSS_KEYS = ("loss", "train/loss", "train_loss")
RECENT = 12
FLUSH_S = 2.0


def _num(x: str) -> float | None:
    try:
        return float(x)
    except ValueError:
        return None


def _gb(value: float, unit: str | None) -> float:
    return round(value / 1024, 3) if (unit or "").lower() in ("mb", "mib") else value


def _from_dict(text: str) -> dict[str, Any]:
    """A reading from a dict or JSON object on the line, or nothing."""
    out: dict[str, Any] = {}
    for m in _DICT.finditer(text):
        raw = m.group(0)
        try:
            d = json.loads(raw)
        except ValueError:
            try:
                d = ast.literal_eval(raw)
            except (ValueError, SyntaxError, MemoryError, RecursionError):
                continue
        if not isinstance(d, dict) or "train_runtime" in d:  # the run's closing summary: a mean, not a reading
            continue
        nums = {str(k): v for k, v in d.items() if isinstance(v, (int, float)) and not isinstance(v, bool)
                and math.isfinite(v) or (isinstance(v, float) and str(k) in LOSS_KEYS)}
        for k in STEP_KEYS:
            if k in nums:
                out["step"] = int(nums[k])
                break
        for k in TOTAL_KEYS:
            if k in nums and "step" in out:  # a planned total only with the step it belongs to
                out["total"] = int(nums[k])
                break
        for k in LOSS_KEYS:
            if k in nums:
                out["loss"] = float(nums[k])
                break
        mem = [float(v) for k, v in nums.items() if "mem" in k.lower()]
        if mem:
            out["memory_gb"] = _gb(max(mem), "mb" if any("mb" in k.lower() for k in nums if "mem" in k.lower())
                                   else None)
    return out


def parse(line: str) -> dict[str, Any] | None:
    """One output line read for a step, a planned total, a training loss and memory: ``{step, total, loss,
    memory_gb}``, only the keys found; None when the line says none of them. Tolerant, never a guess: a number
    with no word for what it is is left alone."""
    text = (line or "").strip()
    if not text or len(text) > 4000:
        return None
    out = _from_dict(text) if "{" in text else {}
    if "step" in out:
        out["source"] = "dict"
    elif not _BUILD.search(text):
        if m := _BAR.search(text):
            out.update(step=int(m.group(2)), total=int(m.group(3)),
                       source="bar_loss" if _LOSS.search(text) else "bar_label" if m.group(1) else "bar")
        elif (m := _STEP.search(text)) and (m.group(2) or _TRAINING_WORDS.search(text)):
            # "Step 1: load model" is a script's own stage, not a training step: only one with its total or
            # with a loss or learning rate beside it counts
            out.update(step=int(m.group(1)), source="text")
            if m.group(2):
                out["total"] = int(m.group(2))
    if "loss" not in out and "train_runtime" not in text:
        for m in _LOSS.finditer(text):
            if _NOT_TRAIN.search(text[max(0, m.start() - 12):m.start()]):
                continue
            v = _num(m.group(1))
            if v is not None:
                out["loss"] = v
                break
    if "memory_gb" not in out and (m := _MEM.search(text)):
        v = _num(m.group(2))
        if v is not None and math.isfinite(v):
            out["memory_gb"] = _gb(v, m.group(3) or m.group(1))
    if out.get("total") is not None and out["total"] <= 0:
        out.pop("total")
    return out or None


def output_from_command(command: str | None) -> str | None:
    """The output folder a command names with a common flag (``--output_dir out``), or None."""
    found = _OUT_FLAG.findall(command or "")
    return found[-1] if found else None


class ScriptRun:
    """Follows one script job's output and keeps its record current (at most every ``FLUSH_S`` seconds)."""

    def __init__(self, job: Any, own_progress: bool = False, usd_per_hour: float | None = None):
        self.job, self.own_progress, self.usd_per_hour = job, own_progress, usd_per_hour
        self.lock = threading.Lock()
        rec = self._record()
        self.losses: list[float] = [p[1] for p in rec.get("curve") or [] if isinstance(p[1], (int, float))]
        self.loss_first: float | None = rec.get("loss_first", self.losses[0] if self.losses else None)
        clock = dict((rec.get("runtime") or {}).get("clock") or {})
        self.first, self.last = clock.get("first"), clock.get("last")
        self.recent: list[list[Any]] = list(clock.get("recent") or [])
        self.total = int(clock.get("total") or 0) or None
        self.step: int | None = self.last[1] if self.last else None
        self.memory: float | None = (rec.get("runtime") or {}).get("peak_memory_gb")
        self.saved: str | None = rec.get("saved_to")
        self.curve: list[list[Any]] = list(rec.get("curve") or [])
        self.readings = int(rec.get("loss_readings") or len(self.losses))  # the curve keeps a spread of them
        self.heard: dict[str, Any] | None = None  # the loss the last line gave, for the job's rows
        self.dirty, self.flushed, self.seen = False, 0.0, bool(self.losses or self.last)
        self.crashes, self.crash_first, self.in_tb, self.paired = 0, "", False, True
        self.crash_at = -1e18
        self.source: str | None = rec.get("step_source")
        self.offset = 0  # steps of earlier passes of a progress bar that restarts each epoch
        self.bar_total: int | None = None
        self.bar_step = 0
        self.series_losses = 0  # losses read while the current step series ran
        self.counts = int((rec.get("steps_seen") or {}).get("counts") or 1)  # times its phase counted from the start
        self.phases = dict((rec.get("steps_seen") or {}).get("phases") or {})  # {phase left: [its last step, its counts, its first step]}
        self.phase: str | None = rec.get("step_phase")  # the phase declared progress names (prep, train, ...)

    def _record(self) -> dict[str, Any]:
        try:
            return self.job.jobs.store.get("job", self.job.job_id) or {}
        except Exception:  # noqa: BLE001 - a stand-in job (tests) may have no store
            return {}

    def line(self, raw: str, now: float | None = None) -> None:
        """Read one raw output line (a progress bar's redraws, split on ``\\r``, are each read). Never raises: a
        line it cannot read is skipped, and the job it follows goes on."""
        try:
            self._line(raw, time.time() if now is None else now)
        except Exception:  # noqa: BLE001 - reading the output is a help; it must never fail the job
            log.debug("could not read a line of job %s", getattr(self.job, "job_id", "?"), exc_info=True)

    def _line(self, raw: str, now: float) -> None:
        loop = None
        with self.lock:
            for seg in (raw or "").split("\r"):
                if m := _SAVED.search(seg):
                    self.saved, self.dirty = m.group(1).rstrip(".,;:)"), True
                r = parse(seg)
                if r and "OPENTRAIN_METRIC" in seg:  # its step is declared progress (``declared``), read there
                    r = {k: v for k, v in r.items() if k not in ("step", "total", "source")} or None
                if r:
                    self._take(r, now)
                loop = self._crash(seg, now) or loop
        if loop:
            self.job.warn("crash_loop", loop)
        if self.dirty and now - self.flushed >= FLUSH_S:
            self.flush()

    def _crash(self, seg: str, now: float) -> str | None:
        """Count crashes in the output (a traceback with its exception, or a provider's line that a container
        failed: one crash, not two, when both show; chained tracebacks and every rank failing together are one,
        by ``CRASH_GAP_S``). Returns the note once ``CRASH_LOOP`` separate crashes are seen."""
        text = _PREFIX.sub("", seg).strip()
        if _CHAINED.search(text):  # the same crash told again (a chained cause, the launcher's summary)
            return None
        if _TB.search(text):
            self.in_tb = True
            return None
        counted = False
        if self.in_tb and _EXC_LINE.match(text):
            self.in_tb, self.paired, counted = False, False, True
            self.crash_first = self.crash_first or text[:200]
        elif _RUNNER.search(text):
            if self.paired:  # no traceback came before it: a crash of its own
                counted = True
                self.crash_first = self.crash_first or text[:200]
            self.paired = True
        if not counted:
            return None
        if now - self.crash_at < CRASH_GAP_S:  # the same crash, told again (chained, or by every rank)
            self.crash_at = now
            return None
        self.crash_at = now
        self.crashes += 1
        if self.crashes != CRASH_LOOP:
            return None
        if self.step is None:
            return (f"it crashed {self.crashes} times and keeps being restarted, with no step lines seen, so nothing "
                    f"is training: {self.crash_first}. A remote container that crashes at start is retried (and "
                    "billed) until it is stopped")
        return (f"the same kind of crash showed {self.crashes} times after step {self.step}: {self.crash_first}")

    def declared(self, step: int, total: int | None, phase: str | None, now: float | None = None) -> None:
        """Progress the job declared itself (an ``OPENTRAIN_METRIC step=… total=… phase=…`` line): over any step
        read from its text. A new phase starts a new count, and so does a step back at or before the one its count
        began with (the same loop run again for the next model): one loop's 120/120 is not the job done. A phase that
        comes back (train, eval, train) goes on with its count when its step does, and starts another when it does not."""
        try:
            with self.lock:
                back = self.first is not None and self.step is not None and step <= self.first[1] < self.step
                if self.source == DECLARED and (phase != self.phase or back):
                    if phase != self.phase and self.step is not None:
                        self.phases[self.phase or ""] = [self.step, self.counts, self.first[1] if self.first else self.step]
                    was, n, began = (0, self.counts, 0) if phase == self.phase else self.phases.get(phase or "", (0, 0, 0))
                    self.counts = n if was and (step > was or step == was > began) else n + 1
                    self._restart(DECLARED)
                self.phase = phase
                self._take({"step": step, **({"total": total} if total else {}), "source": DECLARED},
                           time.time() if now is None else now)
        except Exception:  # noqa: BLE001 - reading the output is a help; it must never fail the job
            log.debug("could not read declared progress of job %s", getattr(self.job, "job_id", "?"), exc_info=True)

    def restarted(self) -> None:
        """The provider started the work again in a new container: the steps read from here on are that start's."""
        with self.lock:
            self._restart(self.source)
            self.phases, self.counts = {}, 1
            self.dirty = True

    def _restart(self, source: str | None) -> None:
        self.source, self.first, self.last, self.recent = source, None, None, []
        self.step, self.total, self.offset, self.series_losses = None, None, 0, 0
        self.bar_total: int | None = None
        self.bar_step = 0

    def _take(self, r: dict[str, Any], now: float) -> None:
        self.seen = self.dirty = True
        step, src, total = r.get("step"), r.get("source"), r.get("total")
        if isinstance(step, int):
            step = self._accept(step, src, total)
        if step is not None and (self.step is None or step > self.step):
            self.step = step
            pt = [now, step, None]
            self.first = self.first or pt
            self.last = pt
            self.recent = [p for p in self.recent if p[1] < step][-(RECENT - 1):] + [pt]
        if isinstance(r.get("memory_gb"), (int, float)):
            self.memory = max(float(r["memory_gb"]), float(self.memory or 0))
        loss = r.get("loss")
        if isinstance(loss, (int, float)):
            if self.loss_first is None:
                self.loss_first = loss
            at = {"step": self.step} if self.step is not None else {}
            prog = self.step / self.total if self.step is not None and self.total else 0.0
            pt = [float(prog), loss, at] if at else [float(prog), loss]
            if not self.curve or self.curve[-1][:2] != pt[:2] or self.curve[-1][2:] != pt[2:]:
                self.curve = keep(self.curve, pt)
                self.readings += 1
                self.heard = {**at, "loss": loss}
                self.losses.append(loss)
                self.series_losses += 1

    def _accept(self, step: int, src: str | None, total: int | None) -> int | None:
        """The step a reading moves the run's clock to, or None when it belongs to another count: a less trusted
        source than the one being followed (``RANK``), or another bar (an eval's 16/16) while training runs. A
        bare bar that finished with no loss read during it (a pass over the data before training) gives way to
        the next bar; a bar that starts again at the same total (a new epoch) carries on from where it ended.
        The planned total is taken only with a step it came with."""
        rank, mine = RANK.get(src or "", 0), RANK.get(self.source or "", 0)
        if self.source is None or rank > mine:
            self._restart(src)
        elif rank < mine:
            return None
        bar = bool(src and src.startswith("bar"))
        if bar and self.bar_total:
            if total != self.bar_total:
                if self.bar_step >= self.bar_total and not self.series_losses:
                    self._restart(src)  # a pass over the data before training ended: this bar is the run
                else:
                    return None  # another bar (an eval) beside the run's
            elif step < self.bar_step:
                if self.bar_step >= self.bar_total and step <= 1 + self.bar_total // 10:  # the next epoch
                    self.offset += self.bar_total
                    self.total = None  # the whole run's total is not on the bar
                else:
                    return None
        if bar:
            self.bar_total, self.bar_step = total, step
            if not self.offset:
                self.total = total
        elif total:
            self.total = total
        return step + self.offset

    def flush(self) -> None:
        """Write what was read onto the job, then give the early check once its first steps are timed. Never
        raises: a failed write is tried again with the next reading."""
        try:
            self._flush()
        except Exception:  # noqa: BLE001 - the job goes on; its record catches up next time
            self.dirty = True
            log.debug("could not record job %s's progress", getattr(self.job, "job_id", "?"), exc_info=True)

    def _flush(self) -> None:
        with self.lock:
            if not self.dirty:
                return
            self.dirty, self.flushed = False, time.time()
            rec = self._record()
            patch: dict[str, Any] = {}
            if self.curve:
                patch.update(curve=list(self.curve), loss=self.curve[-1][1], loss_first=self.loss_first,
                             loss_readings=self.readings)
            if self.last:
                rt = dict(rec.get("runtime") or {})
                rt["clock"] = {"first": self.first, "last": self.last, "recent": list(self.recent),
                               "total": self.total or 0 if self.counts == 1 else 0}  # one loop's end is not the job's
                if self.memory is not None:
                    rt["peak_memory_gb"] = self.memory
                if self.usd_per_hour and not rt.get("usd_per_hour"):
                    rt["usd_per_hour"] = self.usd_per_hour
                patch["runtime"] = rt
                patch["steps_seen"] = {"first": self.first[:2], "last": self.last[:2], "total": self.total or 0}
            elif self.memory is not None:
                patch["runtime"] = {**(rec.get("runtime") or {}), "peak_memory_gb": self.memory}
            if self.saved:
                patch["saved_to"] = self.saved
            if self.source:
                patch["step_source"] = self.source
            if self.last and self.source == DECLARED:
                patch["steps_seen"]["declared"] = True
                patch["steps_seen"].update(counts=self.counts, phases=dict(self.phases))
                if self.phase:
                    patch["steps_seen"]["phase"] = patch["step_phase"] = self.phase
            step, total, declared, phase = self.step, self.total, self.source == DECLARED, self.phase
            again = self.counts
        if not patch:
            return
        store = self.job.jobs.store
        if "curve" in patch:
            from opentrain.kernel.charts import recommend

            patch["charts_auto"] = recommend({**rec, **patch})
        store.update("job", self.job.job_id, patch)
        if step is not None and not self.own_progress:  # the agent gave no progress_regex
            at = f"{step}/{total}" if total else f"{step}"
            if declared and again > 1:  # the same count once more (the next model, say): how many come, nobody said
                self.job.note(progress=None)
                self.job.progress(None, f"{phase + ' ' if phase else ''}step {at}, count {again}")
            elif declared:  # what the job declared: its progress, in its phase
                self.job.progress(step / total if total else None, f"{phase + ' ' if phase else ''}step {at}")
            else:  # a step line in its text may count anything (a prep loop, a filter): shown, not taken as done
                self.job.progress(None, f"step {at} (read from its output, not declared progress)")
        self._early()

    def _early(self) -> None:
        rec = self._record()
        if "early_check" in (rec.get("warned") or []):
            return
        if text := early_note(rec):
            self.job.warn("early_check", text)


def early_note(job: dict[str, Any], now: float | None = None) -> str | None:
    """The early check once a script has run its first steps (``SMOKE_STEPS`` timed steps, or a minute of at
    least two): its speed, memory when it logs it, the loss so far, and the forecast to finish. Information, not a
    gate. None until then."""
    seen = observe(job, now) or {}
    if seen.get("basis") != "steps":
        return None
    n, secs = seen.get("steps_measured", 0), seen.get("seconds_measured", 0)
    if not (n >= SMOKE_STEPS or (secs >= 60 and n >= 2)):
        return None
    declared = bool((job.get("steps_seen") or {}).get("declared"))
    parts = [f"early check after {n} timed steps: {seen['seconds_per_step']} s/step"
             + ("" if declared else " (steps read from step lines in its output, not declared progress)")]
    mem = (job.get("runtime") or {}).get("peak_memory_gb") or seen.get("peak_memory_gb")
    parts.append(f"peak memory {mem:g} GB" if mem else "memory not logged")
    losses = [p[1] for p in job.get("curve") or [] if isinstance(p[1], (int, float))]
    first = job.get("loss_first", losses[0] if losses else None)
    parts.append(f"loss {first:.4g} → {losses[-1]:.4g} over {job.get('loss_readings') or len(losses)} readings" if losses
                 else "no loss lines seen yet")
    if seen.get("steps_total"):
        left = seen["seconds_left"]
        rate = (job.get("runtime") or {}).get("usd_per_hour") or job.get("usd_per_hour")
        money = f" (≈ ${left / 3600 * rate:.2f} more at ${rate:g}/h)" if isinstance(rate, (int, float)) and rate else ""
        mins = f"{left / 60:.0f} min" if left < 5400 else f"{left / 3600:.1f} h"
        parts.append(f"{seen['steps_total'] - seen['step']:,} of {seen['steps_total']:,} steps left ≈ {mins} more"
                     + money)
    else:
        parts.append("the planned total of steps is not in its output, so no finish time")
    from opentrain.kernel.job_facts import fallback_note

    if said := fallback_note(job):  # what its speed is measured on: transformers' own words, read from the log
        parts.append(said)
    return "; ".join(parts)


# ------------------------------------------------------------------ when the job ends

_CACHE_REPO = re.compile(r"models--([^/]+?)--([^/]+)")


def _model_id(name: str) -> str | None:
    """The model a name stands for: a repo id as given, a local Hugging Face cache snapshot
    (``…/models--org--name/snapshots/<hash>``) as its repo id, or a local folder's own name; None when a path
    says nothing about the model (a snapshot outside the cache layout)."""
    name = name.strip().rstrip("/")
    if m := _CACHE_REPO.search(name):
        return f"{m.group(1)}/{m.group(2)}".lower()
    if "/snapshots/" in name:
        return None
    return name.lower()


def _same_model(a: str, b: str) -> bool | None:
    """Whether two names are one model (the same repo id, or a local folder named after it); None when it
    cannot be told from the names."""
    x, y = _model_id(a), _model_id(b)
    if x is None or y is None:
        return None
    return x == y or x.rsplit("/", 1)[-1] == y.rsplit("/", 1)[-1]


# ------------------------------------------------------------------ will the served model use the adapter?

def adapter_match(adapter_dir: Path, base: str, fetch: Any = None) -> str:
    """Whether a LoRA adapter's layers name modules the base checkpoint has: an adapter whose names do not
    match the checkpoint the serving engine loads is skipped there without an error, and the shipped model
    scores like the base. Compared by name only, for any architecture (``adapter_names``: the same check every
    GPU run makes at save, where it also renames a prefix that differs)."""
    from opentrain.recipes.backends.adapter_names import match

    r = match(adapter_dir, base, fetch)
    if not r.get("checked"):
        if r.get("of"):
            return (f"whether its layer names match {base}'s checkpoint was not checked (its tensor names could not "
                    "be read here)")
        return f"whether its layer names match the base model was not checked ({r['why']})"
    if r["matched"] == r["of"]:
        return f"all {r['of']} adapter layers match {base}'s checkpoint names"
    return (f"only {r['matched']} of {r['of']} adapter layers match {base}'s checkpoint names (e.g. {r['miss']} is "
            "not in it): the rest will be ignored when it is served, and the served model will score like the base "
            "where they are missing. Rename the adapter's keys to the checkpoint's module paths before shipping")


def _weights_dir(path: Path) -> Path | None:
    """The folder with the saved model: ``path`` itself, else its newest checkpoint folder."""
    if (path / "adapter_config.json").is_file() or (path / "config.json").is_file():
        return path
    subs = [p for p in path.iterdir() if p.is_dir()
            and ((p / "adapter_config.json").is_file() or (p / "config.json").is_file())]
    return max(subs, key=lambda p: p.stat().st_mtime) if subs else None


def check_weights(where: str | None, cwd: Path, base_model: str | None, began: float | None = None,
                  project: Any = None, fetch: Any = None) -> str:
    """One line on the weights a script says it saved: there or not, adapter or full model, which base model
    it names against the recipe's, and whether this run wrote it. Read from local files only (nothing paid);
    what cannot be read here is said plainly."""
    if not where:
        return ("Saved weights: not checked, no output folder was given (output_dir) or named in the command or "
                "its log.")
    if "://" in where:
        return f"Saved weights: {where} is remote, not readable here without paid compute, so not checked."
    path = Path(where).expanduser()
    path = path if path.is_absolute() else cwd / path
    if path.is_file():
        path = path.parent
    if project is not None:
        from opentrain.kernel.tools.paths import sealed

        if sealed(project, path):
            return f"Saved weights: {where} is inside sealed data, not checked."
    if not path.is_dir():
        return (f"Saved weights: {where} is not on this machine (a remote volume or container?), so it was not "
                "checked.")
    found = _weights_dir(path)
    if found is None:
        return f"Saved weights: {where} has no adapter_config.json or config.json, in it or a checkpoint folder in it."
    adapter = (found / "adapter_config.json").is_file()
    cfg_file = found / ("adapter_config.json" if adapter else "config.json")
    try:
        cfg = json.loads(cfg_file.read_text())
    except (OSError, ValueError):
        return f"Saved weights: {cfg_file} could not be read."
    files = [p.name for p in found.iterdir() if p.suffix in (".safetensors", ".bin")
             and p.name.startswith("adapter_model" if adapter else ("model", "pytorch_model"))]
    named = str(cfg.get("base_model_name_or_path" if adapter else "_name_or_path") or "")
    what = "a LoRA adapter" if adapter else "a full model"
    parts = [f"Saved weights: {what} at {found}"]
    parts.append(f"weights file {files[0]}" if files else "but no weights file next to its config")
    if began is not None and cfg_file.stat().st_mtime < began - 1:
        parts.append("written before this run started (not by it)")
    same = _same_model(named, base_model) if named and base_model else None
    if not named:
        parts.append("its config names no base model")
    elif not base_model:
        parts.append(f"base {named} (no recipe base model filed to compare it with)")
    elif same is None:
        parts.append(f"base {named}: could not tell from the name whether it is the recipe's base model "
                     f"{base_model}")
    elif same:
        parts.append(f"base {named}, the recipe's base model")
    else:
        parts.append(f"base {named}, NOT the recipe's base model {base_model}")
    if adapter and (base_model or named):
        parts.append(adapter_match(found, base_model or named, fetch))
    return "; ".join(parts) + "."


def report(job: dict[str, Any], cwd: Path, output_dir: str | None = None, project: Any = None,
           fetch: Any = None) -> str:
    """What a finished (or failed) script job did, from its own output: steps done against planned, loss start to
    end, the warnings it raised, and its saved weights. What could not be seen is said, not guessed. Empty for a
    command that showed no training and names no output folder."""
    from opentrain.recipes.backends.modal_backend import partial_run

    seen = job.get("steps_seen") or {}
    step = (seen.get("last") or [None, None])[1]
    total = int(seen.get("total") or 0) or None
    losses = [p[1] for p in job.get("curve") or [] if isinstance(p[1], (int, float))]
    where = output_dir or job.get("output_dir") or output_from_command(job.get("command")) or job.get("saved_to")
    lines = []
    if step is None and not losses:
        if not where:  # not a training script, or one that prints nothing: nothing to report
            return ""
        lines.append("Training read from its output: no step/loss lines seen, so steps and loss are unknown.")
    else:
        declared = bool(seen.get("declared"))
        phase = seen.get("phase")
        if step is None:
            steps = "steps: none seen in its output"
        elif not declared:  # a "step n/N" in its text may count a prep loop or a filter, not training
            steps = (f"step lines in its text reached {step}" + (f" of {total}" if total else "")
                     + " (not declared with OPENTRAIN_METRIC step=… total=… phase=…, so not read as training steps "
                       "done)")
        elif total:
            part = partial_run({"step": step, "total": total}, {})
            steps = (f"{phase + ' ' if phase else ''}steps it declared: {part['note']} ({step} of {total} planned)"
                     if part else f"{phase + ' ' if phase else ''}steps it declared: {step} of {total} planned, all "
                                  "done")
        else:
            steps = f"{phase + ' ' if phase else ''}steps it declared: reached step {step} (no planned total declared)"
        first = job.get("loss_first", losses[0] if losses else None)
        loss = (f"loss {first:.4g} → {losses[-1]:.4g} over {job.get('loss_readings') or len(losses)} readings" if losses
                else "no loss lines seen")
        lines.append(f"Read from its output: {steps}; {loss}.")
    said = [k for k in job.get("warned") or [] if not k.startswith(("forecast_", "early_check", "provider_"))]
    if said:
        lines.append("Warnings while it ran: " + ", ".join(k.replace("_", " ") for k in said) + ".")
    if events := [str(e.get("text")) for e in job.get("provider_events") or [] if e.get("text")]:
        lines.append("The provider reported: " + "; ".join(events[-5:]) + ".")
    lines.append(check_weights(where, cwd, job.get("design_base_model"), job.get("began"), project, fetch))
    return "\n".join(lines)
