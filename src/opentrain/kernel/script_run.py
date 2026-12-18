"""What the agent's own training script says about its run, read from its output: the same safety net the built-in
trainer has.

A script started with ``run command`` prints its progress in its own words. This reads the common ones without a
case per framework: a step counter ("step 10/200", "Step: 10 of 200", a training progress bar "25/200 [00:30<"),
a loss ("loss=0.31", "loss: 0.31", "'loss': 0.31"), memory ("peak_memory_gb=21.3", "mem: 900MB"), and dict or
JSON lines ({'loss': 0.41, 'epoch': 0.5}, {"step": 3, "loss": 1.2}). Validation and eval losses are not the
training loss and are left out; a run's closing summary (its mean ``train_loss``) is not a reading.

What it reads goes on the job in the fields the built-in path uses (``curve``, ``steps_seen``, ``runtime.clock``,
``progress``), so the running-job warnings (quiet, NaN, rising, flat or near-zero loss) and the forecast work the
same. Once the first steps are timed the agent gets an early check (``early_note``: speed, memory, loss, the
forecast to finish), so a bad run is caught for cents; and when the job ends, a report (``report``): steps done
against planned, loss start to end, the warnings it raised, and whether the saved weights it claims are there and
are of the intended base model. Nothing here stops or refuses anything: it says what the output shows, and what
it could not see.
"""

from __future__ import annotations

import ast
import json
import math
import re
import threading
import time
from pathlib import Path
from typing import Any

from opentrain.kernel.failures import SMOKE_STEPS, observe, teaches_little

_NUM = r"(nan|[-+]?inf|[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:e[-+]?\d+)?)"
_STEP = re.compile(r"(?<![\w.])step\b['\"]?\s*[:=]?\s*(\d+)(?:\s*(?:/|of)\s*(\d+))?", re.IGNORECASE)
_BAR = re.compile(r"^\s*(?:(?:train\w*|epoch[\s\d/]*|step\w*)\s*:?\s*)?\d+%\|[^|]*\|\s*(\d+)/(\d+)\s*\[", re.IGNORECASE)
"""A progress bar with no label, or one labelled as training: a data loader's "Map: 45%|...|" is not a step."""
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
TOTAL_KEYS = ("total", "total_steps", "max_steps")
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
        nums = {str(k): v for k, v in d.items() if isinstance(v, (int, float)) and not isinstance(v, bool)}
        for k in STEP_KEYS:
            if k in nums:
                out["step"] = int(nums[k])
                break
        for k in TOTAL_KEYS:
            if k in nums:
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
    if "step" not in out:
        m = _BAR.search(text) or _STEP.search(text)
        if m:
            out["step"] = int(m.group(1))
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
        self.dirty, self.flushed, self.seen = False, 0.0, bool(self.losses or self.last)
        self.crashes, self.crash_first, self.in_tb, self.paired = 0, "", False, True

    def _record(self) -> dict[str, Any]:
        try:
            return self.job.jobs.store.get("job", self.job.job_id) or {}
        except Exception:  # noqa: BLE001 - a stand-in job (tests) may have no store
            return {}

    def line(self, raw: str) -> None:
        """Read one raw output line (a progress bar's redraws, split on ``\\r``, are each read)."""
        now = time.time()
        loop = None
        with self.lock:
            for seg in (raw or "").split("\r"):
                if m := _SAVED.search(seg):
                    self.saved, self.dirty = m.group(1).rstrip(".,;:)"), True
                r = parse(seg)
                if r:
                    self._take(r, now)
                loop = self._crash(seg) or loop
        if loop:
            self.job.warn("crash_loop", loop)
        if self.dirty and now - self.flushed >= FLUSH_S:
            self.flush()

    def _crash(self, seg: str) -> str | None:
        """Count crashes in the output (a traceback with its exception, or a provider's line that a container
        failed: one crash, not two, when both show). Returns the note once ``CRASH_LOOP`` are seen."""
        text = seg.strip()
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
        self.crashes += 1
        if self.crashes != CRASH_LOOP:
            return None
        if self.step is None:
            return (f"it crashed {self.crashes} times and keeps being restarted, with no step lines seen, so nothing "
                    f"is training: {self.crash_first}. A remote container that crashes at start is retried (and "
                    "billed) until it is stopped")
        return (f"the same kind of crash showed {self.crashes} times after step {self.step}: {self.crash_first}")

    def _take(self, r: dict[str, Any], now: float) -> None:
        self.seen = self.dirty = True
        if r.get("total"):
            self.total = r["total"]
        step = r.get("step")
        if isinstance(step, int) and (self.step is None or step > self.step):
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
                self.curve = (self.curve + [pt])[-200:]
                self.losses.append(loss)

    def flush(self) -> None:
        """Write what was read onto the job, then give the early check once its first steps are timed."""
        with self.lock:
            if not self.dirty:
                return
            self.dirty, self.flushed = False, time.time()
            rec = self._record()
            patch: dict[str, Any] = {}
            if self.curve:
                patch.update(curve=list(self.curve), loss=self.curve[-1][1], loss_first=self.loss_first)
            if self.last:
                rt = dict(rec.get("runtime") or {})
                rt["clock"] = {"first": self.first, "last": self.last, "recent": list(self.recent),
                               "total": self.total or 0}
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
            step, total = self.step, self.total
        if not patch:
            return
        store = self.job.jobs.store
        if "curve" in patch:
            from opentrain.kernel.charts import recommend

            patch["charts_auto"] = recommend({**rec, **patch})
        store.update("job", self.job.job_id, patch)
        if step is not None and not self.own_progress:  # the agent gave no progress_regex: the steps are its progress
            self.job.progress(step / total if total else None, f"step {step}/{total}" if total else f"step {step}")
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
    parts = [f"early check after {n} timed steps: {seen['seconds_per_step']} s/step"]
    mem = (job.get("runtime") or {}).get("peak_memory_gb") or seen.get("peak_memory_gb")
    parts.append(f"peak memory {mem:g} GB" if mem else "memory not logged")
    losses = [p[1] for p in job.get("curve") or [] if isinstance(p[1], (int, float))]
    first = job.get("loss_first", losses[0] if losses else None)
    parts.append(f"loss {first:.4g} → {losses[-1]:.4g} over {len(losses)} readings" if losses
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
    parts += [w["text"] for w in teaches_little(losses, job.get("method"))]
    return "; ".join(parts)


# ------------------------------------------------------------------ when the job ends

def _same_model(a: str, b: str) -> bool:
    """Whether two names are one model: the same repo id, or a local folder named after it."""
    x, y = a.strip().rstrip("/").lower(), b.strip().rstrip("/").lower()
    return x == y or x.rsplit("/", 1)[-1] == y.rsplit("/", 1)[-1]


def _weights_dir(path: Path) -> Path | None:
    """The folder with the saved model: ``path`` itself, else its newest checkpoint folder."""
    if (path / "adapter_config.json").is_file() or (path / "config.json").is_file():
        return path
    subs = [p for p in path.iterdir() if p.is_dir()
            and ((p / "adapter_config.json").is_file() or (p / "config.json").is_file())]
    return max(subs, key=lambda p: p.stat().st_mtime) if subs else None


def check_weights(where: str | None, cwd: Path, base_model: str | None, began: float | None = None,
                  project: Any = None) -> str:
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
    if not named:
        parts.append("its config names no base model")
    elif not base_model:
        parts.append(f"base {named} (no recipe base model filed to compare it with)")
    elif _same_model(named, base_model):
        parts.append(f"base {named}, the recipe's base model")
    else:
        parts.append(f"base {named}, NOT the recipe's base model {base_model}")
    return "; ".join(parts) + "."


def report(job: dict[str, Any], cwd: Path, output_dir: str | None = None, project: Any = None) -> str:
    """What a finished (or failed) script job did, from its own output: steps done against planned, loss start to
    end, the warnings it raised, and its saved weights. What could not be seen is said, not guessed."""
    from opentrain.recipes.backends.modal_backend import partial_run

    seen = job.get("steps_seen") or {}
    step = (seen.get("last") or [None, None])[1]
    total = int(seen.get("total") or 0) or None
    losses = [p[1] for p in job.get("curve") or [] if isinstance(p[1], (int, float))]
    where = output_dir or job.get("output_dir") or output_from_command(job.get("command")) or job.get("saved_to")
    lines = []
    if step is None and not losses:
        lines.append("Training read from its output: no step/loss lines seen, so steps and loss are unknown.")
        if not where:  # not a training script, or one that prints nothing: nothing more to say
            return lines[0]
    else:
        if step is None:
            steps = "steps: none seen in its output"
        elif total:
            part = partial_run({"step": step, "total": total}, {})
            steps = (f"steps: {part['note']} ({step} of {total} planned)" if part else
                     f"steps: {step} of {total} planned, all done")
        else:
            steps = f"steps: reached step {step} (the planned total is not in its output)"
        first = job.get("loss_first", losses[0] if losses else None)
        loss = (f"loss {first:.4g} → {losses[-1]:.4g} over {len(losses)} readings" if losses
                else "no loss lines seen")
        lines.append(f"Training read from its output: {steps}; {loss}.")
    said = [k for k in job.get("warned") or [] if not k.startswith(("forecast_", "early_check"))]
    if said:
        lines.append("Warnings while it ran: " + ", ".join(k.replace("_", " ") for k in said) + ".")
    lines.append(check_weights(where, cwd, job.get("design_base_model"), job.get("began"), project))
    return "\n".join(lines)
