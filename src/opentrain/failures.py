"""Why a job failed, what to do about it, and when a full run must wait for a smoke run.

A failed training, sampling or eval job is read once, from its own log and error: the newest line that
matches a known sign names the kind of failure, and each kind has one fixed note (what to change, and to
reproduce cheaply before paying for the full run again). Nothing here guesses past the evidence: a log that
matches no sign is ``other``, with the generic note.

``SMOKE_STEPS``: a smoke run is the real run with only its length cut (same GPU, batch and sequence length),
so out-of-memory, a bad column or a wrong package shows in a few cents instead of a full run. After two
failed full runs in a chat, the next full run waits until a smoke run has passed (``smoke_gate``).
"""

from __future__ import annotations

import math
import re
import time
from typing import Any

SMOKE_STEPS = 5
"""Optimizer steps in a smoke run: enough to see memory, speed and the first losses."""

QUIET_MINUTES = 15
"""A running job with no new step, loss or progress for this long gets a warning."""

# Newest matching line wins; within a line, the first kind listed here does. Patterns are case-insensitive.
SIGNS: list[tuple[str, str]] = [
    # known crashes with a known fix: listed first so they win over the generic kinds below
    ("flashinfer", r"flashinfer.*(?:error|fail|jit|compile|abort)|(?:error|fail).*flashinfer|"
                   r"sampling_from_probs|top_k_top_p_sampling_from_probs"),
    ("hub_kernels", r"hub kernels?|kernels-community/|get_kernel\(|use_kernels|"
                    r"(?:untrusted|not trusted).*kernel|kernel.*(?:untrusted|not trusted|429|rate.?limit)"),
    ("server_crash", r"crashed while starting|failed during startup|Runner failed with exception"),
    ("oom", r"out of memory|OutOfMemoryError|CUBLAS_STATUS_ALLOC_FAILED|exit(?:ed)? (?:with )?code 137|"
            r"\bOOM\b|Killed.*memory|memory limit"),
    ("refused", r"BudgetExceeded|over (?:the )?budget|budget (?:is )?(?:spent|exceeded)|budget's? .*(?:spent|limit)|"
                r"refused by the (?:server|plan|budget|gate)|plan is waiting|removed this step|sealed (?:task|row)"),
    ("auth", r"\b40[13]\b|unauthori[sz]ed|forbidden|permission denied|invalid (?:api )?key|authentication|"
             r"error code: 1010|gated repo|access to model .* is restricted"),
    ("import", r"ModuleNotFoundError|ImportError|cannot import name|has no attribute|unexpected keyword argument|"
               r"No matching distribution|version (?:conflict|mismatch)|requires [\w.-]+\s*[<>=]="),
    ("data", r"KeyError|JSONDecodeError|no training (?:set|rows|examples)|empty (?:dataset|training set)|"
             r"column|could not render|missing (?:field|key|messages)|ValueError: .*(?:format|shape|field)"),
    ("timeout", r"timed? ?out|Timeout|FunctionTimeoutError|time cap|deadline exceeded|max(?:imum)? runtime"),
    ("cold_start", r"did not come up|waiting for the model|never answered|cold start|no attempt reached the model|"
                   r"not among \["),
    ("infrastructure", r"connection (?:reset|refused|aborted)|ECONNRESET|Name or service not known|"
                       r"\b50[234]\b|Service Unavailable|preempt|container (?:exited|failed)|worker (?:died|lost)|"
                       r"server restarted"),
]
_SIGNS = [(kind, re.compile(rx, re.IGNORECASE)) for kind, rx in SIGNS]

OOM_LADDER = [
    "halve `device_batch` in the run's settings (4 → 2 → 1): accumulation keeps the effective batch the same",
    "keep gradient checkpointing on (OpenTrain's loops turn it on; a custom command must too)",
    "for rejection, OPD and RL: lower the sampler's share, `vllm_memory` (0.3 → 0.25 → 0.2), and `max_model_len` "
    "only down to the longest prompt plus the answer cap",
    "the next GPU up in the trainer's list (`gpu` in the settings, e.g. L40S → A100-80GB → H100)",
]
"""In order; stop at the first that fits. Never shorten the inputs or the answer cap, never switch the method:
each would make the run that succeeds a run of something else."""

FIXES: dict[str, str] = {
    "flashinfer": "vLLM's FlashInfer sampler crashed (it compiles on first use and fails on some GPUs). Set "
                  "VLLM_USE_FLASHINFER_SAMPLER=0 in the job's environment and run again; OpenTrain's own images "
                  "already set it, so this came from a custom script or image.",
    "hub_kernels": "transformers tried to fetch Hugging Face \"hub kernels\" at model load and was rate-limited or "
                   "refused one as untrusted. They are not needed: set USE_HUB_KERNELS=0 and HF_HUB_DISABLE_KERNELS=1 "
                   "in the job's environment and run again; OpenTrain's own images already set both.",
    "oom": "Out of memory. Work down the ladder, one rung per smoke run: " + "; then ".join(OOM_LADDER) + ".",
    "refused": "The server refused it (budget, the plan, sealed data). A refusal does not change on retry: say what "
               "was refused and why, and change the plan with the person if the work needs it.",
    "auth": "A key or permission was refused. It does not change on retry: check which service, endpoint and key "
            "the job used (`status`), fix that, then try once more.",
    "import": "The trainer's packages do not match what the code calls. Read the failing line and the versions the "
              "job logged at start, pin or bump that package, then a smoke run before the full run.",
    "data": "The rows do not have the shape the method needs. Check them against the method (messages for SFT, "
            "prompts and a grader that runs in the loop for RL), rebuild with `data_build`, then a smoke run.",
    "timeout": "The run hit its time cap. Estimate its wall clock with the cold start; resume from its last save, "
               "pick a faster GPU, or ask for a longer cap. Do not cut the data or the inputs to make it fit.",
    "server_crash": "The model server's own code failed while starting, before the model ran. A retry or a longer "
                    "wait runs the same code and fails the same way. Read the traceback in the error (the server's "
                    "last lines): it names the file and line. Fix that, or say plainly that it is a bug in "
                    "OpenTrain's serving with that traceback.",
    "cold_start": "The model server never answered in time. Read the server's last lines in the error before "
                  "choosing: steady progress (downloading, loading weights, capturing graphs) means it was slow, so "
                  "retry once with a longer wait or a warm server; an error or traceback there means it broke, and "
                  "waiting longer will not help; no lines at all means nothing is known yet, so say that.",
    "infrastructure": "The provider or the network failed, not the run. Retry once; if it fails the same way again, "
                      "check the provider's status and say so.",
    "other": "Read the failing line in the log before changing anything.",
}
CHEAP_FIRST = " Reproduce it cheaply (a smoke run) before paying for the full run again."


def classify(lines: list[str], error: str | None = None) -> dict[str, str]:
    """``{kind, evidence, fix}`` for a failed job: the newest log line (or the error) that matches a sign."""
    for line in [*(error or "").splitlines()[::-1], *lines[::-1]]:
        for kind, rx in _SIGNS:
            if line.strip() and rx.search(line):
                return {"kind": kind, "evidence": line.strip()[:300], "fix": _fix(kind)}
    tail = next((ln.strip() for ln in [*(error or "").splitlines()[::-1], *lines[::-1]] if ln.strip()), "")
    return {"kind": "other", "evidence": tail[:300], "fix": _fix("other")}


def _fix(kind: str) -> str:
    return FIXES[kind] + ("" if kind in ("refused", "auth", "server_crash", "flashinfer", "hub_kernels")
                          else CHEAP_FIRST)


def note(failure: dict[str, str] | None) -> str | None:
    """The lines the agent gets with a failed job's reminder."""
    if not failure:
        return None
    return f"Failure: {failure['kind'].replace('_', ' ')}. Evidence: {failure['evidence']}\nFix: {failure['fix']}"


# ------------------------------------------------------------------ smoke runs

def is_smoke(job: dict[str, Any]) -> bool:
    return bool(job.get("smoke"))


def smoke_passed(job: dict[str, Any]) -> bool:
    return is_smoke(job) and job.get("state") == "succeeded" and bool((job.get("smoke_result") or {}).get("passed"))


def smoke_gate(jobs: list[dict[str, Any]]) -> str | None:
    """Why the next full training run must wait for a smoke run, or None. ``jobs``: this chat's training jobs.
    Two full runs that failed in a row (a refusal or a cancel does not count) and no passing smoke run since
    the last of them: the next full run waits."""
    runs = sorted((j for j in jobs if j.get("kind") == "train"), key=lambda j: (j.get("time") or {}).get("created", 0))
    failed: list[dict[str, Any]] = []
    for j in runs:
        if is_smoke(j):
            if smoke_passed(j):
                failed = []
            continue
        if j.get("state") == "failed" and (j.get("failure") or {}).get("kind") != "refused":
            failed.append(j)
        elif j.get("state") == "succeeded":
            failed = []
    if len(failed) < 2:
        return None
    kinds = ", ".join(dict.fromkeys((j.get("failure") or {}).get("kind", "other").replace("_", " ") for j in failed))
    return (f"{len(failed)} training runs in this chat failed in a row ({kinds}), with no smoke run passing since. "
            f"Run the same call with smoke=true first: {SMOKE_STEPS} steps on the same GPU, batch and sequence "
            "length, a few cents. A full run goes ahead once it passes.")


STEP = re.compile(r"\bstep (\d+)\s*/\s*(\d+)", re.IGNORECASE)


def track_steps(job: dict[str, Any], detail: str, now: float) -> dict[str, Any] | None:
    """The job's step clock, updated from a status line like "step 3/40": first and last (time, step), total."""
    m = STEP.search(detail or "")
    if not m:
        return None
    step, total = int(m.group(1)), int(m.group(2))
    clock = dict(job.get("steps_seen") or {})
    if "first" not in clock:
        clock["first"] = [now, step]
    if clock.get("last", [0, -1])[1] != step:
        clock["last"] = [now, step]
    clock["total"] = total
    return clock


def seconds_per_step(clock: dict[str, Any] | None) -> float | None:
    if not clock or "first" not in clock or "last" not in clock:
        return None
    (t0, s0), (t1, s1) = clock["first"], clock["last"]
    return round((t1 - t0) / (s1 - s0), 2) if s1 > s0 else None


def smoke_result(job: dict[str, Any], status: dict[str, Any]) -> dict[str, Any]:
    """What a finished smoke run says: speed, memory when the trainer reports it, and whether the loss is sane."""
    losses = [p[1] for p in job.get("curve") or [] if isinstance(p[1], (int, float))]
    sane = bool(losses) and all(math.isfinite(x) for x in losses) and losses[-1] <= losses[0] * 1.5
    out = {"seconds_per_step": seconds_per_step(job.get("steps_seen")), "steps": (job.get("steps_seen") or {})
           .get("last", [0, None])[1], "loss_first": losses[0] if losses else None,
           "loss_last": losses[-1] if losses else None, "loss_sane": sane,
           "peak_memory_gb": status.get("peak_memory_gb"), "gpu": status.get("gpu")}
    out["passed"] = status.get("state") == "succeeded" and (sane or not losses)
    return out


def smoke_note(result: dict[str, Any]) -> str:
    sps = f"{result['seconds_per_step']} s/step" if result.get("seconds_per_step") else "speed not measured"
    mem = f", peak memory {result['peak_memory_gb']} GB" if result.get("peak_memory_gb") else ""
    loss = (f", loss {result['loss_first']:.3f} → {result['loss_last']:.3f}" if result.get("loss_last") is not None
            else "")
    verdict = "passed: the full run may go ahead" if result.get("passed") else "did not pass: fix this before the full run"
    return f"Smoke run {verdict} ({sps}{mem}{loss})."


# ------------------------------------------------------------------ quiet failures while a job runs

def warnings(job: dict[str, Any], status: dict[str, Any], now: float | None = None) -> list[dict[str, str]]:
    """Signs a running job is going wrong without failing: no new step or loss for a while, a NaN or rising
    loss, cost running ahead of its estimate, saves that stopped landing. Each comes with the evidence."""
    now = now or time.time()
    out: list[dict[str, str]] = []
    moved = job.get("moved_at") or (job.get("time") or {}).get("started") or now
    if now - moved > QUIET_MINUTES * 60:
        out.append({"kind": "quiet", "text": f"no new step, loss or progress for {int((now - moved) // 60)} min"})
    loss = status.get("loss")
    curve = [p[1] for p in job.get("curve") or [] if isinstance(p[1], (int, float))]
    if isinstance(loss, (int, float)) and not math.isfinite(loss):
        out.append({"kind": "loss_nan", "text": f"loss is {loss}"})
    elif len(curve) >= 10:
        head, tail = sum(curve[:5]) / 5, sum(curve[-5:]) / 5
        if math.isfinite(head) and tail > head * 1.2:
            out.append({"kind": "loss_rising", "text": f"loss rising: {head:.3f} at the start → {tail:.3f} lately"})
    est, cost = job.get("estimate_usd"), status.get("cost_usd") or job.get("cost_usd")
    if isinstance(est, (int, float)) and est > 0 and isinstance(cost, (int, float)) and cost > est * 1.25:
        out.append({"kind": "over_estimate", "text": f"cost ${cost:.2f} is past its estimate ${est:.2f}"})
    saved, every = status.get("last_save_at"), status.get("save_every_s")
    if isinstance(saved, (int, float)) and isinstance(every, (int, float)) and now - saved > 2 * every:
        out.append({"kind": "saves_stopped", "text": f"no save for {int((now - saved) // 60)} min (every "
                                                    f"{int(every // 60)} min expected)"})
    return out


# ------------------------------------------------------------------ logs a person or an agent can read

_ANSI = re.compile(r"\x1b\[[0-9;?]*[A-Za-z]|\x1b\][^\x07]*\x07")
_BOX = "│┃║╭╮╰╯─━═┌┐└┘├┤┬┴┼╞╡╪"


def clean_line(line: str) -> str | None:
    """One log line without terminal decoration: colour codes, progress bars redrawn with ``\\r`` (the last
    drawing is kept) and Rich's box borders. None for a line that was only decoration."""
    line = _ANSI.sub("", line).rstrip()
    if "\r" in line:
        line = line.rsplit("\r", 1)[-1] or line.replace("\r", "")
    core = line.strip()
    if core and all(c in _BOX or c.isspace() for c in core):
        return None
    if core[:1] in _BOX or core[-1:] in _BOX:  # Rich traceback frames: "│ ❱ 1393 │ foo() │"
        core = core.strip(_BOX + " ").replace(" │ ", " ")
        return core or None
    return line


def clean(lines: list[str]) -> list[str]:
    return [c for c in (clean_line(x) for x in lines) if c is not None]


_TRACEBACK = re.compile(r"Traceback \(most recent call last\)|EngineCore (?:failed|encountered a fatal error)|"
                        r"Engine core initialization failed|RuntimeError: Engine core|CUDA error:|"
                        r"Segmentation fault|core dumped|Fatal Python error")
_EXC = re.compile(r"^(?:[\w.]+\.)?[A-Z]\w*(?:Error|Exception|Exit|Interrupt|Fault)\b.*")


def crash_in_log(lines: list[str], window: int = 40) -> str | None:
    """The exception a log ends in, or None. A job whose process exited 0 can still have crashed: a script that
    catches its own error, or one piped through ``tee``. Only a crash near the end counts (within ``window``
    non-empty lines), so a retried error earlier in a run that then went on is not mistaken for the outcome."""
    tail = [x for x in clean(lines) if x.strip()][-window:]
    starts = [i for i, x in enumerate(tail) if _TRACEBACK.search(x)]
    if not starts:
        return None
    after = tail[starts[-1]:]
    exc = next((x.strip() for x in reversed(after) if _EXC.match(x.strip())), None)
    return (exc or after[0].strip())[:300]

