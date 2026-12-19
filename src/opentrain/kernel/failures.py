"""Why a job failed, what to do about it, and when a full run must wait for a smoke run.

A failed training, sampling or eval job is read once, from its own error and then its log: a known crash,
out-of-memory or a refusal anywhere names the kind of failure (a later "step 503" or a retry warning does not hide
it); otherwise the newest line that matches a known sign does. Each kind has one fixed note (what to change, and
to reproduce cheaply before paying for the full run again). Nothing here guesses past the evidence: a log that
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

SAFE_ENV = {"VLLM_USE_FLASHINFER_SAMPLER": "0", "USE_HUB_KERNELS": "0", "HF_HUB_DISABLE_KERNELS": "1"}
"""Known crashes turned off: FlashInfer's sampler (its JIT compile crashed vLLM at start on Modal GPUs) and
Hugging Face "hub kernels" (rate-limited or refused as untrusted at model load). OpenTrain's own images set these
(``SAFE_ENV`` in recipes/backends/opentrain_modal.py, the RunPod pod env); ``job_command`` sets them for the
command, but a Modal image the agent's script builds runs in its own container and needs ``.env(...)``."""
SAFE_ENV_CODE = ".env(" + repr(SAFE_ENV) + ")"

_HTTP = r"(?:HTTP(?:/[\d.]+| ?Error)?|status(?: code)?|response|error(?: code)?|returned|got)\W{0,3}"
"""HTTP status codes count only in an HTTP context: "step 401/500" or "checkpoint at step 503" is not a status."""

# The kinds in DECISIVE win wherever they appear (error first, then log); otherwise the newest matching line wins.
# Within a line, and among decisive kinds, the first kind listed here does. Patterns are case-insensitive.
SIGNS: list[tuple[str, str]] = [
    ("ungraded", r"nothing was graded"),
    # known crashes with a known fix: listed first so they win over the generic kinds below
    ("flashinfer", r"flashinfer.*(?:error|fail|jit|compile|abort)|(?:error|fail).*flashinfer|"
                   r"sampling_from_probs|top_k_top_p_sampling_from_probs"),
    ("hub_kernels", r"hub kernels?|kernels-community/|get_kernel\(|use_kernels|"
                    r"(?:untrusted|not trusted).*kernel|kernel.*(?:untrusted|not trusted|429|rate.?limit)"),
    ("server_crash", r"crashed while starting|failed during startup|Runner failed with exception"),
    ("oom", r"out of memory|OutOfMemoryError|CUBLAS_STATUS_ALLOC_FAILED|exit(?:ed)? (?:with )?code 137|"
            r"\bOOM\b|Killed.*memory|memory limit|^Killed$|\b\d+ Killed\s"),
    ("refused", r"refused by the (?:server|plan|gate)|plan is waiting|removed this step|sealed (?:task|row)"),
    ("auth", _HTTP + r"40[13]\b|\b40[13] (?:Unauthori[sz]ed|Forbidden|Client Error)|unauthori[sz]ed|forbidden|"
             r"permission denied|invalid (?:api )?key|authentication|"
             r"error code: 1010|gated repo|access to model .* is restricted"),
    ("import", r"ModuleNotFoundError|ImportError|cannot import name|has no attribute|unexpected keyword argument|"
               r"No matching distribution|version (?:conflict|mismatch)|requires [\w.-]+\s*[<>=]="),
    ("data", r"KeyError|JSONDecodeError|no training (?:set|rows|examples)|empty (?:dataset|training set)|"
             r"column|could not render|missing (?:field|key|messages)|ValueError: .*(?:format|shape|field)"),
    # a connection error's own "Deadline exceeded" or "timed out" is a lost link (``connection``), not a time cap
    ("timeout", r"^(?!.*(?:\bConnection\w*Error\b|ConnectTimeout))"
                r".*(?:stopped at its timeout|timed? ?out|Timeout|FunctionTimeoutError|time cap|deadline exceeded|"
                r"max(?:imum)? runtime)"),
    ("cold_start", r"did not come up|waiting for the model|never answered|cold start|no attempt reached the model|"
                   r"not among \["),
    # the link to the provider dropped: the run did not fail on its own
    ("connection", r"\bConnection(?:Reset|Refused|Aborted)?Error\b|ConnectTimeout|RemoteDisconnected|"
                   r"connection (?:reset|refused|aborted|lost|closed|dropped)|lost (?:the )?connection|ECONNRESET|"
                   r"ECONNREFUSED|Name or service not known|Temporary failure in name resolution|"
                   r"StreamTerminatedError|\bUNAVAILABLE\b.*(?:grpc|stream|connect)"),
    ("infrastructure", _HTTP + r"50[0234]\b|\b50[234] (?:Server Error|Bad Gateway|Service Unavailable|Gateway)|"
                       r"Bad Gateway|Service Unavailable|preempt|container (?:exited|failed)|worker (?:died|lost)|"
                       r"server restarted"),
]
_SIGNS = [(kind, re.compile(rx, re.IGNORECASE)) for kind, rx in SIGNS]
DECISIVE = {"ungraded", "flashinfer", "hub_kernels", "server_crash", "oom", "refused"}
"""Kinds that are the cause wherever they show: a retry warning or a step counter after them is not."""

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
    "ungraded": "Nothing was graded, so nothing about the model was measured. Read how one attempt ended "
                "(attempt_show, or the job's log): a setup, verifier or connection problem, not the model. Fix "
                "that and run again.",
    "flashinfer": "vLLM's FlashInfer sampler crashed (it compiles on first use and fails on some GPUs). Set "
                  "VLLM_USE_FLASHINFER_SAMPLER=0 where vLLM runs and run again. job_command sets it for the "
                  "command itself, but a Modal (or other remote) image runs in its own container: add "
                  f"`{SAFE_ENV_CODE}` to the image your script builds. OpenTrain's own images already set it.",
    "hub_kernels": "transformers tried to fetch Hugging Face \"hub kernels\" at model load and was rate-limited or "
                   "refused one as untrusted. They are not needed: set USE_HUB_KERNELS=0 and HF_HUB_DISABLE_KERNELS=1 "
                   "where the model loads and run again. job_command sets them for the command itself; a Modal (or "
                   f"other remote) image needs `{SAFE_ENV_CODE}`. OpenTrain's own images already set both.",
    "oom": "Out of memory. Work down the ladder, one rung per smoke run: " + "; then ".join(OOM_LADDER) + ".",
    "refused": "The server refused it (the plan, sealed data). A refusal does not change on retry: say what "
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
    "connection": "The connection between this machine and the provider dropped (the network or the provider's "
                  "client), not the run's own code, data or time cap. Rerun it unchanged; if it was cut part-way, "
                  "resume from its last save. If the provider's CLI can launch detached (e.g. `modal run "
                  "--detach`), a dropped client then no longer stops the remote work. If it drops again, check the "
                  "network and the provider's status and say so.",
    "own_code": "The command's own inline code (a `python -c` or a heredoc in the command) failed, not the data or "
                "the run: read its failing line. A missing key there usually means what it parsed (often a tool's "
                "own output, such as a CLI's --json) has other fields than assumed: print what it parsed, then fix "
                "the lookup.",
    "infrastructure": "The provider or the network failed, not the run. Retry once; if it fails the same way again, "
                      "check the provider's status and say so.",
    "other": "Read the failing line in the log before changing anything.",
}
CHEAP_FIRST = " Reproduce it cheaply (a smoke run) before paying for the full run again."


def classify(lines: list[str], error: str | None = None) -> dict[str, str]:
    """``{kind, evidence, fix}`` for a failed job. The error is read before the log. In each, a decisive kind
    (a known crash, out of memory, a refusal, the job's own limit) wins wherever it is; otherwise the newest
    line that matches a sign does."""
    for source in ((error or "").splitlines(), lines):
        hits = []  # (rank, kind, line), newest line first
        for i in range(len(source) - 1, -1, -1):
            line = source[i]
            rank = next((r for r, (_, rx) in enumerate(_SIGNS) if line.strip() and rx.search(line)), None)
            if rank is not None:
                kind = _SIGNS[rank][0]
                if kind == "data" and _inline_exception(source, i):  # the command's own glue, not the rows
                    kind = "own_code"
                hits.append((rank, kind, line))
        if hits:
            decisive = [h for h in hits if h[1] in DECISIVE]
            _, kind, line = min(decisive, key=lambda h: h[0]) if decisive else hits[0]
            return {"kind": kind, "evidence": line.strip()[:300], "fix": _fix(kind)}
    tail = next((ln.strip() for ln in [*(error or "").splitlines()[::-1], *lines[::-1]] if ln.strip()), "")
    return {"kind": "other", "evidence": tail[:300], "fix": _fix("other")}


_INLINE_FRAME = re.compile(r'^\s*File "<(?:string|stdin)>", line \d+')
"""A traceback frame of code given inline (``python -c "..."``, a heredoc on stdin), not a file."""


def _inline_exception(lines: list[str], i: int) -> bool:
    """Line ``i`` is the exception a traceback ends in, and that traceback's innermost frame is inline code."""
    if not _EXC.match(lines[i].strip()):
        return False
    for j in range(i - 1, max(-1, i - 6), -1):
        if lines[j].strip().startswith("File "):
            return bool(_INLINE_FRAME.match(lines[j]))
    return False


def _fix(kind: str) -> str:
    return FIXES[kind] + ("" if kind in ("refused", "auth", "server_crash", "flashinfer", "hub_kernels",
                                         "ungraded", "connection", "own_code")
                          else CHEAP_FIRST)


def note(failure: dict[str, str] | None, said: str = "") -> str | None:
    """The lines the agent gets with a failed job's reminder (the evidence left out when ``said`` already has it)."""
    if not failure:
        return None
    evidence = "" if failure["evidence"] and failure["evidence"] in said else f" Evidence: {failure['evidence']}"
    return f"Failure: {failure['kind'].replace('_', ' ')}.{evidence}\nFix: {failure['fix']}"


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
    """What a finished smoke run says: speed (the worker's own clock when it reports one), memory when the trainer
    reports it, and whether the loss is sane."""
    losses = [p[1] for p in job.get("curve") or [] if isinstance(p[1], (int, float))]
    sane = bool(losses) and all(math.isfinite(x) for x in losses) and losses[-1] <= losses[0] * 1.5
    rt = status.get("runtime") or job.get("runtime") or {}
    seen = observe(job) or {}
    out = {"seconds_per_step": seen.get("seconds_per_step") or seconds_per_step(job.get("steps_seen")),
           "steps": (job.get("steps_seen") or {}).get("last", [0, None])[1], "loss_first": losses[0] if losses else None,
           "loss_last": losses[-1] if losses else None, "loss_sane": sane,
           "peak_memory_gb": status.get("peak_memory_gb") or rt.get("peak_memory_gb"),
           "gpu": status.get("gpu") or rt.get("device"),
           **{k: seen[k] for k in ("tokens_per_s", "utilization") if seen.get(k) is not None}}
    out["passed"] = status.get("state") == "succeeded" and (sane or not losses)
    if notes := loss_notes(job):  # a note beside the verdict, never a reason to fail
        out["loss_note"] = "; ".join(w["text"] for w in notes)
    return out


def smoke_note(result: dict[str, Any]) -> str:
    sps = f"{result['seconds_per_step']} s/step" if result.get("seconds_per_step") else "speed not measured"
    mem = f", peak memory {result['peak_memory_gb']} GB" if result.get("peak_memory_gb") else ""
    loss = (f", loss {result['loss_first']:.3f} → {result['loss_last']:.3f}" if result.get("loss_last") is not None
            else "")
    verdict = "passed: the full run may go ahead" if result.get("passed") else "did not pass: fix this before the full run"
    note = f" Note: {result['loss_note']}." if result.get("loss_note") else ""
    return f"Smoke run {verdict} ({sps}{mem}{loss}).{note}"


# ------------------------------------------------------------------ quiet failures while a job runs

def warnings(job: dict[str, Any], status: dict[str, Any], now: float | None = None) -> list[dict[str, str]]:
    """Signs a running job is going wrong without failing: no new step or loss for a while, a NaN or rising
    loss, cost running ahead of its estimate, saves that stopped landing. Each comes with the evidence."""
    now = now or time.time()
    out: list[dict[str, str]] = []
    moved = job.get("moved_at") or (job.get("time") or {}).get("started") or now
    # a command that finished is not quiet: what it left up on the provider is said apart (``remote_up``)
    if now - moved > QUIET_MINUTES * 60 and not job.get("command_done_at"):
        out.append({"kind": "quiet", "text": f"no new step, loss or progress for {int((now - moved) // 60)} min"})
    loss = status.get("loss")
    curve = [p[1] for p in job.get("curve") or [] if isinstance(p[1], (int, float))]
    if isinstance(loss, (int, float)) and not math.isfinite(loss):
        out.append({"kind": "loss_nan", "text": f"loss is {loss}"})
    elif len(curve) >= 10:
        head, tail = sum(curve[:5]) / 5, sum(curve[-5:]) / 5
        if math.isfinite(head) and tail > head * 1.2:
            out.append({"kind": "loss_rising", "text": f"loss rising: {head:.3f} at the start → {tail:.3f} lately"})
    if not (isinstance(loss, (int, float)) and not math.isfinite(loss)):
        out += loss_notes(job)
    out += overruns(job, status.get("cost_usd") or job.get("cost_usd"), status.get("spend_limit_usd"))
    if not is_smoke(job):
        started = (job.get("time") or {}).get("started")
        if job.get("backend_job") and started is not None:  # a trainer's job gets the time alert a command has (command.py)
            out += over_time(job.get("estimate_minutes"), now - started, status.get("spend_limit_usd"))
        # any job that measures its pace: trainer, command, local
        out += forecast(job, observe(job, now), now, spent=status.get("cost_usd") or job.get("cost_usd"))
    saved, every = status.get("last_save_at"), status.get("save_every_s")
    if isinstance(saved, (int, float)) and isinstance(every, (int, float)) and now - saved > 2 * every:
        out.append({"kind": "saves_stopped", "text": f"no save for {int((now - saved) // 60)} min (every "
                                                    f"{int(every // 60)} min expected)"})
    return out


NEAR_ZERO_LOSS = 0.1
"""A next-token loss is the mean negative log-probability of each right token, so a loss L means the model already
gives the right token about exp(-L) of its probability: below 0.1 that is over 90% before training, and the rows
have little left to teach (the answer in the prompt, rows the base model already writes, a mask that leaves only
easy tokens). The one fixed number here, derived from what the loss means rather than from any model or task."""
FLAT_SHARE = 0.05
"""A curve is flat when its start-to-end change is within its own step-to-step noise and under this share of
where it started: what is left after the noise is too small to call learning."""
FLAT_AFTER = 10
"""Loss readings past the warm-up before a curve is judged flat (as for a rising loss): fewer cannot tell a trend
from noise."""
WARMUP_SHARE = 0.2
"""The first share of a run (of its planned steps; of its readings when the plan is unknown) is not judged for
flatness: while the learning rate warms up the loss may not move yet."""


def curve_losses(job: dict[str, Any]) -> tuple[list[float], list[float] | None]:
    """A job's loss readings and, when its curve knows them, how far into the run each was (0..1)."""
    pts = [p for p in job.get("curve") or [] if isinstance(p[1], (int, float))]
    progress = [float(p[0] or 0) for p in pts]
    return [p[1] for p in pts], (progress if any(x > 0 for x in progress) else None)


def loss_notes(job: dict[str, Any]) -> list[dict[str, str]]:
    """``teaches_little`` for a job's curve when its loss can be a next-token loss: not for a run with a reward
    curve, one whose own logs show rewards or KL (``rl_like``), or one whose chat designed a method other than
    SFT (``design_method``)."""
    if job.get("rl_like") or job.get("reward_curve") or (job.get("design_method") or "sft") != "sft":
        return []
    losses, progress = curve_losses(job)
    return teaches_little(losses, job.get("method"), progress)


def teaches_little(losses: list[float], method: str | None = None,
                   progress: list[float] | None = None) -> list[dict[str, str]]:
    """Signs the training loss says the data teaches little: it starts near zero, or it stays flat past the
    warm-up (``WARMUP_SHARE``; judged against the curve's own noise, ``FLAT_SHARE``). A note for the agent, never
    a stop. Only for a next-token loss: an RL method's loss, or any curve with a negative value, is not one, and
    nothing is said. ``progress``: how far into the run each reading was, when known."""
    if method not in (None, "", "sft") or not losses or any(not math.isfinite(x) or x < 0 for x in losses):
        return []
    out: list[dict[str, str]] = []
    k = min(3, len(losses))
    head = sum(losses[:k]) / k
    if len(losses) >= 2 and head < NEAR_ZERO_LOSS:
        out.append({"kind": "loss_near_zero",
                    "text": f"training loss starts at {head:.3f}: if it is a next-token loss, the model already "
                            f"gives the right tokens about {math.exp(-head):.0%} of their probability before "
                            "training, so these rows teach little. Look at a few rows (is the answer in the prompt? "
                            "does the base model already write them? are only easy tokens trained?)"})
    if progress is not None and len(progress) == len(losses):
        later = [x for x, at in zip(losses, progress) if at >= WARMUP_SHARE]
    else:
        later = losses[int(len(losses) * WARMUP_SHARE) or 1:] if len(losses) >= 2 * FLAT_AFTER else []
    if len(later) >= FLAT_AFTER:
        third = max(3, len(later) // 3)
        first, last = sum(later[:third]) / third, sum(later[-third:]) / third
        steps = sorted(abs(b - a) for a, b in zip(later, later[1:]))
        noise = steps[len(steps) // 2]
        change = abs(first - last)
        if first > 0 and change <= noise and change < FLAT_SHARE * first:
            out.append({"kind": "loss_flat",
                        "text": f"training loss is flat past the warm-up: {first:.3f} over {third} readings, "
                                f"{last:.3f} over the last {third}, a change within its own step-to-step noise "
                                f"({noise:.3f}) and under {FLAT_SHARE:.0%} of where it was. If it is a next-token "
                                "loss, the data may teach little, or the learning rate or the loss mask leaves "
                                "nothing to learn"})
    return out


# ------------------------------------------------------------------ what a running job measures about itself

FORECAST_AFTER_STEPS = 10
"""Steps measured before a forecast is said: the first steps (compile, warm-up) are not the run's pace."""
FORECAST_AFTER_S = 60.0
"""Or this many seconds of measured steps, for runs with slow steps."""
FORECAST_STEP = 1.5
"""A new forecast is said only once the projected total moves past another multiple of this (1.5x, 2.25x, ...)."""


def observe(job: dict[str, Any], now: float | None = None) -> dict[str, Any] | None:
    """What a job has measured about itself, for any trainer and any model: seconds per step and real tokens per
    second (the worker's own clock: ``runtime.clock``), steps and seconds left, dollars left at its GPU's rate, the
    share of the GPU's peak compute it uses, and peak memory. A job that reports only a fraction done (a command,
    a local job) gets seconds left from that. Fields that cannot be known are absent; None when nothing is."""
    from opentrain.recipes.hardware import utilization

    rt = job.get("runtime") or {}
    clock = rt.get("clock") or {}
    out: dict[str, Any] = {}
    first, last, recent = clock.get("first"), clock.get("last"), clock.get("recent") or []
    if first and last and last[1] > first[1] and last[0] > first[0]:
        a, b = (recent[0], recent[-1]) if len(recent) >= 3 and recent[-1][1] > recent[0][1] else (first, last)
        sps = (b[0] - a[0]) / (b[1] - a[1])
        out.update(seconds_per_step=round(sps, 2), step=last[1], steps_measured=last[1] - first[1],
                   seconds_measured=round(last[0] - first[0], 1), basis="steps")
        if a[2] is not None and b[2] is not None and b[2] > a[2] and b[0] > a[0]:
            out["tokens_per_s"] = round((b[2] - a[2]) / (b[0] - a[0]))
        # the whole run's rate beside the recent one: the recent pace forecasts what is left, the whole run's is
        # what this model, GPU and shape cost (what a later quote should be built from), less swayed by a slow end
        out["seconds_per_step_run"] = round((last[0] - first[0]) / (last[1] - first[1]), 2)
        if first[2] is not None and last[2] is not None and last[2] > first[2]:
            out["tokens_per_s_run"] = round((last[2] - first[2]) / (last[0] - first[0]))
        total = int(clock.get("total") or 0)
        if total:
            out["steps_total"] = total
            out["seconds_left"] = round(max(0, total - last[1]) * sps)
    else:
        seen = job.get("progress_seen") or {}
        f0, f1 = seen.get("first"), seen.get("last")
        if f0 and f1 and f1[1] > f0[1] and f1[0] > f0[0]:
            rate = (f1[1] - f0[1]) / (f1[0] - f0[0])
            out.update(progress=round(f1[1], 4), seconds_measured=round(f1[0] - f0[0], 1), basis="progress",
                       seconds_left=round((1 - f1[1]) / rate))
    series = job.get("series") or {}
    for k in ("tokens_per_s", "peak_memory_gb", "memory_gb"):  # a command's own OPENTRAIN_METRIC lines
        if out.get(k) is None and series.get(k):
            out[k] = series[k][-1][1]
    for k in ("peak_memory_gb", "memory_gb"):
        if rt.get(k) is not None:
            out[k] = rt[k]
    if rt.get("device") or rt.get("gpu"):
        out["gpu"] = rt.get("device") or rt.get("gpu")
    rate = rt.get("usd_per_hour")
    if isinstance(rate, (int, float)) and out.get("seconds_left") is not None:
        out["usd_left"] = round(out["seconds_left"] / 3600 * rate, 2)
    if job.get("base_model") and out.get("tokens_per_s"):
        from opentrain.recipes.models import active_b

        st = rt.get("settings") or {}
        share = (st["trainable_params"] / st["total_params"]
                 if st.get("trainable_params") and st.get("total_params") else None)
        u = utilization(active_b(job["base_model"]), out["tokens_per_s"], out.get("gpu"), trainable_share=share,
                        checkpointing=st.get("gradient_checkpointing"), devices=int(st.get("devices") or 1))
        if u is not None:
            out["utilization"] = u
    return out or None


def _minutes(seconds: float) -> str:
    return f"{seconds / 60:.0f} min" if seconds < 5400 else f"{seconds / 3600:.1f} h"


def forecast(job: dict[str, Any], seen: dict[str, Any] | None, now: float | None = None,
             spent: Any = None) -> list[dict[str, Any]]:
    """Once a running job has measured its pace, what it will take: time and dollars left against what it was
    quoted, how much of the GPU and its memory it uses, and what the libraries said while it started. Said once,
    then again only when the projected total has moved ``FORECAST_STEP`` times (either way) from the projection
    last said (``forecast_said_s``, kept by the job's ``say_warnings``): a small move never repeats it. Information for the
    agent, never an instruction: what to do about a slow run is the agent's call."""
    if not seen or seen.get("seconds_left") is None:
        return []
    enough = (seen.get("steps_measured", 0) >= FORECAST_AFTER_STEPS
              or (seen.get("seconds_measured", 0) >= FORECAST_AFTER_S and seen.get("basis") == "steps"
                  and seen.get("steps_measured", 0) >= 3)
              or (seen.get("basis") == "progress" and seen.get("seconds_measured", 0) >= FORECAST_AFTER_S))
    if not enough:
        return []
    now = now or time.time()
    started = (job.get("time") or {}).get("started") or now
    total_s = (now - started) + seen["seconds_left"]
    last = job.get("forecast_said_s")
    if isinstance(last, (int, float)) and last > 0 and 1 / FORECAST_STEP < total_s / last < FORECAST_STEP:
        return []
    said_n = sum(1 for k in job.get("warned") or [] if k.startswith("forecast_"))
    parts = []
    if seen.get("basis") == "steps":
        pace = f"{seen['seconds_per_step']} s/step"
        if seen.get("tokens_per_s"):
            pace += f", {seen['tokens_per_s']:,} tokens/s"
        left = (f"{seen['steps_total'] - seen['step']:,} of {seen['steps_total']:,} steps left"
                if seen.get("steps_total") else "steps left unknown")
        parts.append(f"measured {pace}; {left} ≈ {_minutes(seen['seconds_left'])} more")
    else:
        parts.append(f"{seen['progress']:.0%} done; at this pace ≈ {_minutes(seen['seconds_left'])} more")
    quoted = job.get("estimate_minutes") or job.get("expected_minutes")
    parts.append(f"about {_minutes(total_s)} in all" + (f", against {quoted:g} min quoted" if quoted else ""))
    left, est = seen.get("usd_left"), job.get("estimate_usd")
    spent = spent if isinstance(spent, (int, float)) else None
    if left is not None or spent is not None:
        money = [f"quoted ${est:.2f}" if isinstance(est, (int, float)) else "no quote",
                 f"spent ${spent:.2f}" if spent is not None else None,
                 f"≈ ${left:.2f} to go" if left is not None else None,
                 f"≈ ${spent + left:.2f} in all" if spent is not None and left is not None else None]
        parts.append("money: " + ", ".join(m for m in money if m))
    if seen.get("utilization") is not None:
        parts.append(f"estimated model FLOPs utilization about {seen['utilization']:.1%} of the "
                     f"{seen.get('gpu') or 'GPU'}'s peak (from tokens/s and the model's active parameters)")
    if seen.get("peak_memory_gb"):
        parts.append(f"peak memory {seen['peak_memory_gb']:g}"
                     + (f" of {seen['memory_gb']:g} GB" if seen.get("memory_gb") else " GB"))
    settings = (job.get("runtime") or {}).get("settings") or {}
    if settings:
        parts.append("runs with " + ", ".join(f"{k} {settings[k]}" for k in (
            "device_batch", "accumulation", "gradient_checkpointing", "packing") if k in settings))
    notes = (job.get("runtime") or {}).get("notices") or []
    if notes and not said_n:  # said with the first forecast only
        parts.append("the libraries said at start" + (f" (first 5 of {len(notes)})" if len(notes) > 5 else "")
                     + ": " + " | ".join(notes[:5]))
    if job.get("backend_job"):
        parts.append("to end it early and keep what it has trained, job_stop with keep=true (a cancel keeps nothing)")
    if seen.get("basis") == "progress" or not seen.get("tokens_per_s"):
        parts.append("a script's own run shows only what it reports (step n/total, OPENTRAIN_METRIC lines)")
    return [{"kind": f"forecast_{said_n + 1}", "text": "; ".join(parts), "total_s": round(total_s)}]


OVER = (1.5, 3.0)
"""The first multiples of its estimate at which a running job's cost is reported; after 3x, every doubling
(6x, 12x, ...), each said once, so a job that keeps billing is never silent. Nothing stops it: only the person
does (the Stop button, or a limit they gave the agent)."""

LATE = (1, 2)
"""The first multiples of a paid job's expected run time at which it is reported; then every doubling."""


def _passed(start: tuple[float, ...], ratio: float) -> float | None:
    """The highest multiple ``ratio`` has passed: ``start``, then doubling from its last value without end."""
    if ratio <= start[0]:
        return None
    m = max(x for x in start if ratio > x)
    while ratio > m * 2 and m >= start[-1]:
        m *= 2
    return m


def over_time(expected_minutes: Any, seconds: float, stops_at: Any = None) -> list[dict[str, str]]:
    """The run-time alert a paid job has reached against what it was expected to take: the highest multiple
    passed, each its own kind so each is said once. It never stops the job: only the person does, or the spend
    limit they set (``stops_at``, ``_until``)."""
    if not (isinstance(expected_minutes, (int, float)) and expected_minutes > 0):
        return []
    m = _passed(LATE, seconds / (expected_minutes * 60))
    if m is None:
        return []
    took = f"{seconds / 60:.0f} min" if seconds < 5400 else f"{seconds / 3600:.1f} h"
    return [{"kind": f"over_time_{m:g}x",
             "text": f"it has run {took}, past {'its' if m == 1 else f'{m:g}x its'} expected {expected_minutes:g} "
                     f"min, and it keeps running (and billing){_until(stops_at)}. Tell the person what it has cost, "
                     "whether it is still making progress, and that it runs until they say stop"
                     + (" or it reaches that limit" if isinstance(stops_at, (int, float)) else "")}]


def _until(stops_at: Any) -> str:
    """How long a job past its estimate keeps running: until the person stops it, or, for a run that stops itself
    under their spend limit, until the chat's work reaches it: at most what the chat had left under it when the run
    started (``stops_at``; None: no limit), less when the chat's other running work spends it first."""
    if not isinstance(stops_at, (int, float)):
        return ""
    return (f" until this chat's work reaches the person's spend limit (at most the ${stops_at:.2f} this chat had left "
            "under it when the run started, less if its other running work spends it), then saves and stops")


def over_estimate(est: Any, cost: Any, stops_at: Any = None) -> list[dict[str, str]]:
    """The overrun warning ``cost`` has reached against ``est``: the highest multiple passed, each multiple a kind
    of its own so each is said once. ``stops_at``: the spend the run stops itself at (``_until``)."""
    if not (isinstance(est, (int, float)) and est > 0 and isinstance(cost, (int, float))):
        return []
    m = _passed(OVER, cost / est)
    if m is None:
        return []
    return [{"kind": f"over_estimate_{m:g}x",
             "text": f"it has cost ${cost:.2f}, more than {m:g}x its ${est:.2f} estimate, and it keeps running{_until(stops_at)}. "
                     "Tell the person, with whether the run is still improving, so they can decide whether to let "
                     "it finish"}]


def over_plan_step(job: dict[str, Any], cost: Any, stops_at: Any = None) -> list[dict[str, str]]:
    """A rerun of a planned step, against what the person approved for that step: what all its runs have cost
    together (``plan_prior_usd``: the earlier runs, set when the rerun joined the plan)."""
    est, prior = job.get("plan_estimate_usd"), float(job.get("plan_prior_usd") or 0.0)
    if not (isinstance(est, (int, float)) and est > 0 and isinstance(cost, (int, float))):
        return []
    total = prior + float(cost)
    m = _passed(OVER, total / est)
    if m is None:
        return []
    runs = int(job.get("plan_runs") or 1)
    return [{"kind": f"plan_step_over_{m:g}x",
             "text": f"this planned step has now cost ${total:.2f} over {runs} runs, more than {m:g}x the "
                     f"${est:.2f} the person approved for it, and this run keeps going{_until(stops_at)}. Tell the "
                     "person, with why it was run again and whether it is improving, so they can decide"}]


def overruns(job: dict[str, Any], cost: Any, stops_at: Any = None) -> list[dict[str, str]]:
    """Every money alert a job's cost has reached: against its own estimate, and for a rerun, its step's.
    ``stops_at``: the spend a run stops itself at under the person's limit (``_until``)."""
    return over_estimate(job.get("estimate_usd"), cost, stops_at) + over_plan_step(job, cost, stops_at)


def where(job: dict[str, Any]) -> str:
    """How far a job got, for a message: "at 174 of 213 (82%)", or that it reported none."""
    detail = (job.get("detail") or "").strip()
    detail = "" if detail in ("cancelling",) else detail
    p = job.get("progress")
    pct = f"{p:.0%}" if isinstance(p, (int, float)) else ""
    if detail and pct:
        return f"at {detail} ({pct})"
    if detail or pct:
        return f"at {detail or pct}"
    return "before it reported any progress"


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
                        r"Segmentation fault|core dumped|Fatal Python error|terminate called after throwing|"
                        # a traceback whose header was cut off (`| tail -5`): its frames still show
                        r"^\s*File \"[^\"]+\", line \d+|"
                        # the kernel's OOM killer, as bash reports it ("line 3: 4242 Killed   python train.py")
                        r"^Killed$|\b\d+ Killed\s")
_EXC = re.compile(r"^(?:[\w.]+\.)?[A-Z]\w*(?:Error|Exception|Exit|Interrupt|Fault)\b.*")
_LAST_EXC = re.compile(r"^(?:[\w.]+\.)?[A-Z]\w*(?:Error|Exception): (?!\s*[-\d.e]+\s*$)\S")
"""Python's last traceback line alone ("ValueError: bad shape"), not a metric ("MeanSquaredError: 0.12")."""


_HARMLESS = re.compile(r"^Exception ignored\b|^Error in atexit\._run_exitfuncs:")
"""Python's own heading for an error it printed and then ignored: in a ``__del__`` or an atexit callback at
interpreter shutdown (common in vLLM, torch and wandb teardown). The process exits as it would have anyway."""
_CHAINED = re.compile(r"^(?:During handling of the above exception|The above exception was the direct cause)")


def _without_harmless(lines: list[str]) -> list[str]:
    """``lines`` (non-empty) less every traceback Python printed under an "Exception ignored" heading: the
    heading, its traceback and frames, and its exception line (with any exceptions chained to it)."""
    out, i = [], 0
    while i < len(lines):
        if not _HARMLESS.match(lines[i].strip()):
            out.append(lines[i])
            i += 1
            continue
        i += 1
        while i < len(lines):
            if lines[i].strip().startswith("Traceback (most recent call last)"):
                i += 1
            while i < len(lines) and lines[i][:1].isspace():  # its frames and their source lines
                i += 1
            i += 1  # its exception line
            if i < len(lines) and _CHAINED.match(lines[i].strip()):
                i += 1
                continue
            break
    return out


def crash_in_log(lines: list[str], window: int = 40) -> str | None:
    """The exception a log ends in, or None. A job whose process exited 0 can still have crashed: a script that
    catches its own error, or one piped through ``tee``. Only a crash near the end counts (within ``window``
    non-empty lines), so a retried error earlier in a run that then went on is not mistaken for the outcome. A
    tail cut short (``| tail -5``) still counts: frames without their header, a lone last exception line, or
    the OOM killer's ``Killed``. A traceback Python printed and ignored ("Exception ignored in: ...", an
    atexit callback's) is not a crash: the run had ended as it would have."""
    tail = _without_harmless([x for x in clean(lines) if x.strip()])[-window:]
    starts = [i for i, x in enumerate(tail) if _TRACEBACK.search(x)]
    if not starts:
        last = next((x.strip() for x in reversed(tail[-2:]) if _LAST_EXC.match(x.strip())), None)
        return last[:300] if last else None
    after = tail[starts[-1]:]
    exc = next((x.strip() for x in reversed(after) if _EXC.match(x.strip())), None)
    return (exc or after[0].strip())[:300]
