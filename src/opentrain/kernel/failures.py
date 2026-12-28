"""Why a job failed, what that kind of failure means, and what a smoke run measured.

A failed training, sampling or eval job is read once, from its own error and then its log, never from what
OpenTrain itself wrote into that log (lines that start with ``OWN``: its warnings, forecasts and notes). In the
error, a known crash, out-of-memory, a kill or a refusal anywhere names the kind of failure; otherwise the newest
line that matches a known sign does; only exception lines and plain output are read, never a traceback's frame
lines (paths, function names, line numbers) or the source under them. A failure OpenTrain raises itself (a restart
that lost a job, a predict command that timed out, a frozen test that changed) is a ``JobFailure`` with its kind
and facts, stored as raised and never read back from text. In the log, a traceback is the evidence when there is one: the kind comes
from the last traceback alone (its exception line first), so a library's name or a setting printed elsewhere in
the log cannot outrank the exception the job died of. A log with no traceback is read like the error. Nothing
here guesses past the evidence: what matches no sign is ``unknown``, with the last traceback quoted as it was
printed. Each kind carries one note (``ABOUT``) of facts: what that error means and what changes it, never one
prescribed next step.

``SMOKE_STEPS``: a smoke run is the real run with only its length cut (same GPU, batch and sequence length),
so out-of-memory, a bad column or a wrong package shows in a few cents instead of a full run. After failed full
runs in a row, ``smoke_gate`` says so with their kinds, as advice: what runs next is the agent's call.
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

UNSAVED_MINUTES = 20
"""A paid command whose output folder is still empty after this long: the agent and the person are told once. What
to do about it is theirs; the job goes on."""

OWN = "[opentrain] "
"""The start of every line OpenTrain itself writes into a job's log (its warnings, forecasts, notes on the
servers it used): what OpenTrain said about the job, never evidence of why the job failed (``classify`` skips
them)."""

SAFE_ENV = {"VLLM_USE_FLASHINFER_SAMPLER": "0", "VLLM_USE_DEEP_GEMM": "0", "USE_HUB_KERNELS": "0",
            "HF_HUB_DISABLE_KERNELS": "1"}
"""Known crashes turned off: FlashInfer's sampler (its JIT compile crashed vLLM at start on Modal GPUs), DeepGEMM
(vLLM stops at start on FP8 weights when the package is missing; off, it uses its other FP8 kernels) and
Hugging Face "hub kernels" (rate-limited or refused as untrusted at model load). OpenTrain's own images set these
(``SAFE_ENV`` in recipes/backends/opentrain_modal.py, the RunPod pod env); ``job_command`` sets them for the
command, but a Modal image the agent's script builds runs in its own container and needs ``.env(...)``."""
SAFE_ENV_CODE = ".env(" + repr(SAFE_ENV) + ")"

_HTTP = r"(?:HTTP(?:/[\d.]+| ?Error)?|status(?: code)?|response|error(?: code)?|returned|got)\W{0,3}"
"""HTTP status codes count only in an HTTP context: "step 401/500" or "checkpoint at step 503" is not a status."""

_LOST_WORKER = r"Worker disappeared|inputs? will be re-?scheduled|preempt|worker (?:died|lost)"
"""A provider's own words for a worker it lost or took back (Modal: "Worker disappeared, in-progress inputs will be
re-scheduled"): the provider's lifecycle, not the job's code."""

# The kinds in DECISIVE win wherever they appear in the error, or in a traceback; otherwise the newest matching line
# wins. Within a line, and among decisive kinds, the first kind listed here does. Patterns are case-insensitive.
SIGNS: list[tuple[str, str]] = [
    ("ungraded", r"nothing was graded"),
    # out of memory in the forms the error itself takes (not the word "OOM" or "memory limit" in any line)
    ("oom", r"CUDA out of memory|\w*OutOfMemoryError|\bMemoryError\b|CUBLAS_STATUS_ALLOC_FAILED|"
            r"(?:error|failed)\b.{0,80}\bout of memory|Out of memory: Killed process|\boom[-_ ]?kill|"
            r"(?:killed|terminated|exit(?:ed)? (?:with )?code 137)\b.{0,80}\b(?:out[- ]of[- ]memory|OOM|memory limit)|"
            r"(?:out[- ]of[- ]memory|\bOOM|memory limit)\b.{0,80}\b(?:killed|terminated|exit(?:ed)? (?:with )?code 137)|"
            r"exceeded (?:its |the )?memory limit|memory limit exceeded"),
    # known crashes with a known cause: listed before the generic kinds below
    ("flashinfer", r"flashinfer.*(?:error|fail|jit|compile|abort)|(?:error|fail).*flashinfer|"
                   r"sampling_from_probs|top_k_top_p_sampling_from_probs"),
    ("deep_gemm", r"DeepGEMM backend is not available|(?:error|fail).{0,80}deep_?gemm|deep_?gemm.{0,80}(?:error|fail)"),
    # only an error about fetching a hub kernel: a kernel repo or the hub's kernel fetch named next to a refusal, a
    # rate limit or an HTTP 429 (never a setting such as ``use_kernels``, a load notice, or a path or line number)
    ("hub_kernels", r"(?:hub kernels?|kernels-community/|get_kernel\()"
                    r".{0,120}(?:untrusted|not trusted|rate.?limit|too many requests|" + _HTTP + r"429\b|"
                    r"\b(?:error|failed|refused|denied)\b)|"
                    r"(?:untrusted|not trusted|rate.?limit|too many requests|" + _HTTP + r"429\b|"
                    r"\b(?:error|failed|refused|denied)\b).{0,120}(?:hub kernels?|kernels-community/|get_kernel\()|"
                    r"(?:untrusted|not trusted).{0,80}\bkernels?\b|\bkernels?\b.{0,80}(?:untrusted|not trusted)"),
    ("server_crash", r"crashed while starting|failed during startup|"
                     r"Runner failed with exception(?!.*(?:" + _LOST_WORKER + r"))"),
    # a kill with no memory message: the signal is a fact, who sent it is not in the line
    ("killed", r"^Killed$|\b\d+ Killed\s|exit(?:ed)? (?:with )?code 137|\bSIGKILL\b|killed by signal 9"),
    ("refused", r"refused by the (?:server|plan|gate)|plan is waiting|removed this step|sealed (?:task|row)"),
    ("auth", _HTTP + r"40[13]\b|\b40[13] (?:Unauthori[sz]ed|Forbidden|Client Error)|unauthori[sz]ed|forbidden|"
             r"permission denied|invalid (?:api )?key|authentication|"
             r"error code: 1010|gated repo|access to model .* is restricted"),
    ("import", r"ModuleNotFoundError|ImportError|cannot import name|has no attribute|unexpected keyword argument|"
               r"No matching distribution|version (?:conflict|mismatch)|requires [\w.-]+\s*[<>=]="),
    ("data", r"KeyError|JSONDecodeError|no training (?:set|rows|examples)|empty (?:dataset|training set)|"
             r"column|could not render|missing (?:field|key|messages)|ValueError: .*(?:format|shape|field)"),
    # only a timeout that happened ("timed out", a ...TimeoutError, a limit reached, a collective's watchdog), not
    # the word in a setting ("timeout=600", "--timeout 3600"); a connection error's own "timed out" is a lost link
    ("timeout", r"^(?!.*(?:\bConnection\w*Error\b|ConnectTimeout))"
                r".*(?:stopped at its timeout|\btimed out\b|\btiming out\b|\btime ?out (?:reached|exceeded|expired|hit)|"
                r"(?:reached|exceeded|hit|past) (?:the |its |a )?(?:time ?out|time limit|time cap|deadline)|"
                r"(?-i:\w*Timeout(?:Error|Exception|Expired)\b)|collective operation timeout|time cap reached|"
                r"deadline exceeded|max(?:imum)? runtime (?:reached|exceeded)|exceeded (?:the )?max(?:imum)? runtime)"),
    ("cold_start", r"did not come up|waiting for the model|never answered|cold start|no attempt reached the model|"
                   r"not among \["),
    # the link to the provider dropped: the run did not fail on its own
    ("connection", r"\bConnection(?:Reset|Refused|Aborted)?Error\b|ConnectTimeout|RemoteDisconnected|"
                   r"connection (?:reset|refused|aborted|lost|closed|dropped)|lost (?:the )?connection|ECONNRESET|"
                   r"ECONNREFUSED|Name or service not known|Temporary failure in name resolution|"
                   r"StreamTerminatedError|\bUNAVAILABLE\b.*(?:grpc|stream|connect)"),
    ("infrastructure", _HTTP + r"50[0234]\b|\b50[234] (?:Server Error|Bad Gateway|Service Unavailable|Gateway)|"
                       r"Bad Gateway|Service Unavailable|container (?:exited|failed)|server restarted|"
                       + _LOST_WORKER),
]
_CLIENT_NOISE = re.compile(r"Timed out waiting for final app logs", re.IGNORECASE)
"""What a provider's client says as it closes, however the job ended (Modal's, on 16 of 17 failed jobs read as
"timeout" on 2026-12-22): never why it failed."""
_SIGNS = [(kind, re.compile(rx, re.IGNORECASE)) for kind, rx in SIGNS]
DECISIVE = {"ungraded", "flashinfer", "deep_gemm", "hub_kernels", "server_crash", "oom", "killed", "refused"}
"""Kinds that are the cause wherever they show in the error or a traceback: a retry warning or a step counter
after them is not."""

UNKNOWN = "unknown"
"""The kind of a failure that matches no sign. Records from before it was named say ``other``."""

OOM_LADDER = [
    "a smaller `device_batch` in the run's settings (4 → 2 → 1): accumulation keeps the effective batch the same",
    "gradient checkpointing (OpenTrain's loops turn it on; a custom command sets its own)",
    "for rejection, OPD and RL: the sampler's share, `vllm_memory` (e.g. 0.3 → 0.25 → 0.2), and `max_model_len` "
    "down to the longest prompt plus the answer cap",
    "a GPU with more memory (`gpu` in the settings; `train_estimate` lists each GPU that holds the run, with its "
    "minutes and $)",
]
"""What lowers a training run's memory without changing what it trains."""

ABOUT: dict[str, str] = {
    "ungraded": "Nothing was graded, so nothing about the model was measured. How one attempt ended (attempt_show, "
                "or the job's log) shows whether setup, the verifier or a connection stopped it.",
    "flashinfer": "vLLM's FlashInfer sampler failed (it compiles on first use, and that compile has failed on some "
                  "GPUs). VLLM_USE_FLASHINFER_SAMPLER=0 turns that sampler off. job_command sets it for the command "
                  "itself; a Modal (or other remote) image a script builds runs in its own container, where "
                  f"`{SAFE_ENV_CODE}` on the image sets it. OpenTrain's own images set it.",
    "deep_gemm": "vLLM wanted the DeepGEMM package for FP8 weights and it is missing or too old in this image. "
                 "VLLM_USE_DEEP_GEMM=0 has vLLM use its other FP8 kernels. job_command sets it for the command itself; "
                 f"a Modal (or other remote) image a script builds needs `{SAFE_ENV_CODE}`. OpenTrain's own images set "
                 "it.",
    "hub_kernels": "transformers fetches Hugging Face \"hub kernels\" at model load, and the hub rate-limited or "
                   "refused one as untrusted. The model loads without them: USE_HUB_KERNELS=0 and "
                   "HF_HUB_DISABLE_KERNELS=1 turn the fetch off. job_command sets both for the command itself; a "
                   f"Modal (or other remote) image runs in its own container, where `{SAFE_ENV_CODE}` sets them. "
                   "OpenTrain's own images set both.",
    "oom": "Out of memory (the evidence line says on which device). What lowers a run's memory without changing "
           "what it trains: " + "; ".join(OOM_LADDER) + ". Shorter inputs, a lower answer cap or another method "
                                                         "lower it too, and train something other than what was planned.",
    "killed": "The process was killed by a signal (SIGKILL: exit code 137, or the shell's \"Killed\"). The kernel's "
              "out-of-memory killer, a provider's memory limit and a stop from outside all end a process this way; "
              "the line itself does not say which. The machine's memory use near the end of the log, or the "
              "provider's own record of the container, does.",
    "refused": "The server refused it (the plan, sealed data); the evidence line says what. A refusal is a rule, "
               "so the same request is refused again; the plan changes only with the person.",
    "auth": "A key or permission was refused; the evidence line names the service or status. The same key and "
            "endpoint get the same answer on a retry (`status` shows which key and service a job uses).",
    "import": "A module or a name in it could not be imported, or a call did not match what the code it called "
              "accepts; the evidence line names which. Either can be a package missing or at another version in the "
              "job's environment (the versions a job logs at start show what it had), or a file of the project that "
              "the job's environment does not have (a remote job has only the files shipped with it).",
    "data": "An error raised while reading rows or their fields; the evidence line names the key, column or value. "
            "Each method reads its own shape (messages for SFT, prompts and a grader that runs in the loop for "
            "RL); `data_build` rebuilds rows.",
    "timeout": "A timeout fired; the evidence line says which (the job's own time cap, a provider's limit, a "
               "library's or a collective operation's wait). A run stopped by its own cap keeps what it saved and "
               "can resume from it; a longer cap or a faster GPU changes when it stops.",
    "server_crash": "The model server's own code failed while starting, before the model ran. The traceback in the "
                    "error (the server's last lines) names the file and line; a retry or a longer wait runs the same "
                    "code.",
    "cold_start": "The model server did not answer in time. Its last lines in the error show what it was doing: "
                  "progress (downloading, loading weights, capturing graphs) means it was still starting; an error "
                  "or a traceback there means it broke; no lines at all means nothing is known about why.",
    "connection": "The connection between this machine and the provider dropped (the network or the provider's "
                  "client), not the run's own code, data or time cap. A run cut part-way has what it saved. A "
                  "provider CLI that launches detached (e.g. `modal run --detach`) keeps the remote work going when "
                  "the client drops.",
    "own_code": "The command's own inline code (a `python -c` or a heredoc in the command) raised, not the data or "
                "the run; the evidence is its failing line. A missing key there means what it parsed (often a "
                "tool's own output, such as a CLI's --json) has other fields than the code expected.",
    "infrastructure": "The provider reported a failure of its own (a server error, a lost or preempted worker, a "
                      "container that exited), not the run's code; the evidence line is the provider's words.",
    # failures OpenTrain raises itself (``JobFailure``): known where raised, never read from text
    "restart_lost": "The OpenTrain server restarted while this job's work ran, and when it came back the provider "
                    "already showed the work stopped, with no record of how its entry ended. The facts say what "
                    "was found on the provider (its state, the files on its volume); work saved there before it "
                    "stopped is still there.",
    "provider_stopped": "The provider reported this job's app stopped, with no record of its entry ending. The facts say "
                        "what was found on the provider (its state, the files on its volume).",
    "predict_timeout": "The predict command ran past its time limit (the facts give the limit) and was stopped; no "
                       "predictions were read. How long it takes depends on the rows, the model's speed where the "
                       "command runs it, and the answer cap.",
    "predict_exit": "The predict command exited without predictions to read (the facts give its exit code and "
                    "whether it wrote $OPENTRAIN_PREDICTIONS). What it printed last is the output evidence when the "
                    "slice shows it.",
    "sealed_changed": "The frozen test no longer matches the hash taken when it was frozen (its rows, grader, "
                      "system prompt, settings, or its scoring command and files), so scores on it would measure "
                      "something else. A changed test is a new dataset frozen with replaces=<the old test id>.",
    "grader_changed": "This dataset's grader differs from the one its first held-out eval used, and a grader is "
                      "fixed once held-out rows are scored. The person sets or approves a grader in the OpenTrain "
                      "app.",
    UNKNOWN: "No known sign in the error or the log. The evidence is the last traceback (or, without one, the last "
             "line) as the job printed it.",
}
"""Per kind, what that kind of failure means and what changes it: facts, never one prescribed next step."""


def _theirs(text_lines: list[str]) -> list[str]:
    return [ln for ln in text_lines if not ln.lstrip().startswith(OWN)]


def _frames(lines: list[str]) -> set[int]:
    """Indexes of traceback frame lines (``File "...", line N, in f``) and the source and marker lines printed
    under each: where code ran, not what went wrong. A path, a function name or a line number there is never a
    sign of a kind (``kernel/jobs.py", line 429`` is not an HTTP 429 from a kernel hub)."""
    out: set[int] = set()
    in_frame = False
    for i, line in enumerate(lines):
        if _FRAME_AT.search(line) and line.lstrip().startswith("File "):
            out.add(i)
            in_frame = True
        elif in_frame and line[:1].isspace() and line.strip():
            out.add(i)  # the frame's source line, or its ~~~^^^ markers
        else:
            in_frame = False
    return out


_FRAME_AT = re.compile(r'File "[^"]*", line \d+')


def _match(source: list[str], decisive_only: bool = False) -> tuple[str, str] | None:
    """(kind, line) for ``source``: a decisive kind anywhere, else the newest line that matches a sign. Only
    exception lines and plain output are read, never a traceback's frames or the source lines under them."""
    hits = []  # (rank, kind, line), newest line first
    skip = _frames(source)
    for i in range(len(source) - 1, -1, -1):
        if i in skip:
            continue
        line = source[i]
        rank = next((r for r, (_, rx) in enumerate(_SIGNS) if line.strip() and rx.search(line)), None)
        if rank is not None:
            kind = _SIGNS[rank][0]
            if kind == "data" and _inline_exception(source, i):  # the command's own glue, not the rows
                kind = "own_code"
            hits.append((rank, kind, line))
    decisive = [h for h in hits if h[1] in DECISIVE]
    if decisive:
        _, kind, line = min(decisive, key=lambda h: h[0])
        return kind, line.strip()
    if hits and not decisive_only:
        return hits[0][1], hits[0][2].strip()
    return None


def classify(lines: list[str], error: str | None = None, job_kind: str | None = None) -> dict[str, str]:
    """``{kind, evidence, about}`` for a failed job, and ``traceback`` (its last lines) when the log has one. The
    error is read first, then the log's last traceback alone, then (when the log has no traceback) the log's lines;
    lines OpenTrain wrote itself (``OWN``) are never evidence, nor is any traceback frame (``_frames``). ``job_kind``: the job's kind, for the facts a
    kind's note gives (``about_for``). This reads what other code printed: a failure OpenTrain raised itself is a
    ``JobFailure`` and is stored as raised, never read back from text."""
    err = [x for x in _theirs((error or "").splitlines()) if not _CLIENT_NOISE.search(x)]
    log = [x for x in _theirs(list(lines or [])) if not _CLIENT_NOISE.search(x)]
    tb = last_traceback(log)
    extra = {"traceback": "\n".join(x.strip() for x in tb[-8:])[-1200:]} if tb else {}
    found = _match(err)
    if found is None and tb:
        exc = next((x for x in reversed(tb) if _EXC.match(x.strip())), None)
        found = (_match([exc]) if exc else None) or _match(tb)
        if found is None:  # a traceback that matches no sign: its own exception line is the evidence
            return {"kind": UNKNOWN, "evidence": (exc or tb[-1]).strip()[:300], "about": ABOUT[UNKNOWN], **extra}
    if found is None:
        found = _match(log)
    if found:
        kind, line = found
        return {"kind": kind, "evidence": line[:300], "about": about_for(kind, job_kind), **extra}
    said = [ln for src in (err, log) for ln in reversed([x for i, x in enumerate(src) if i not in _frames(src)])]
    tail = next((ln.strip() for ln in said if ln.strip()), "")
    return {"kind": UNKNOWN, "evidence": tail[:300], "about": ABOUT[UNKNOWN], **extra}


class JobFailure(Exception):
    """An error OpenTrain raises itself, whose kind it knows where it raises it: a restart that lost the job's
    client, a provider that stopped it, a predict command that timed out or exited, a frozen test or grader that
    changed. The job's runner stores ``record()`` as the job's failure directly; nothing reads it back from text.
    ``facts``: what was measured when it was raised. ``output``: lines another program printed (a command's own
    last output), the only part the classifier reads, for the kind of what failed inside it."""

    def __init__(self, message: str, *, kind: str, facts: dict[str, Any] | None = None,
                 output: list[str] | None = None) -> None:
        super().__init__(message)
        self.kind, self.facts, self.output = kind, dict(facts or {}), list(output or [])

    def record(self, job_kind: str | None = None) -> dict[str, Any]:
        """The stored failure: its kind, its message's first line as evidence, its facts and its note. When the
        output another program printed names a known kind (out of memory in the predict command), that is the
        kind, with the one OpenTrain raised kept as ``raised``."""
        head = (str(self).strip().splitlines() or [""])[0][:300]
        mine = {"kind": self.kind, "evidence": head, "about": about_for(self.kind, job_kind), "facts": self.facts}
        inner = classify(self.output, job_kind=job_kind) if self.output else None
        if inner and is_unknown(self.kind):
            return {**inner, "facts": self.facts}
        if inner and not is_unknown(inner["kind"]):
            return {**inner, "raised": self.kind, "facts": self.facts}
        return {**mine, **({"traceback": inner["traceback"]} if inner and inner.get("traceback") else {})}


class ExitError(JobFailure, RuntimeError):
    """A job's own process ended with an exit code: that is the fact, and what the job printed (``output``) is all that is
    read for why. ``message`` also carries OpenTrain's report on the job, which is never evidence."""

    def __init__(self, message: str, code: int, output: list[str]) -> None:
        super().__init__(message, kind=UNKNOWN, facts={"exit_code": code}, output=[f"exit code {code}", *output])


LOCAL_KINDS = {"eval", "score", "check"}
"""Job kinds that run where OpenTrain runs them for a measurement (an eval, a predict command, a data check),
not a training run on a GPU: their out-of-memory note is about what they load, not training settings."""

OOM_LOCAL = ("Out of memory while measuring, not training (the evidence line says on which device and how much was "
             "in use). What this job holds is the model it loads, the rows or requests in flight at once, the answer "
             "cap, and anything else on that device at the same time (another eval, a server); a training run's "
             "settings (device_batch, accumulation, checkpointing, the GPU type it trains on) do not change it.")


def about_for(kind: str, job_kind: str | None = None) -> str:
    """The note for a kind of failure, with the facts that hold for this kind of job."""
    if kind == "oom" and job_kind in LOCAL_KINDS:
        return OOM_LOCAL
    return ABOUT.get(kind, ABOUT[UNKNOWN])


def about(failure: dict[str, Any] | None) -> str:
    """A stored failure's note (records from before ``about`` was named keep it under ``fix``)."""
    f = failure or {}
    return str(f.get("about") or f.get("fix") or ABOUT.get(str(f.get("kind")), ABOUT[UNKNOWN]))


def is_unknown(kind: str | None) -> bool:
    return kind in (UNKNOWN, "other")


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


def note(failure: dict[str, Any] | None, said: str = "") -> str | None:
    """The lines the agent gets with a failed job's reminder: the kind, the line it was read from, the last
    traceback when there is one (each left out when ``said`` already has it), and what the kind means."""
    if not failure:
        return None
    ev = failure.get("evidence") or ""
    evidence = "" if ev and ev in said else f" Evidence: {ev}"
    tb = failure.get("traceback") or ""
    trace = f"\nLast traceback lines:\n{tb}" if tb and tb not in said and tb.strip() != ev.strip() else ""
    facts = failure.get("facts") or {}
    known = ("\nFacts (recorded by OpenTrain when it raised this): "
             + "; ".join(f"{k} {v}" for k, v in facts.items() if v not in (None, ""))) if facts else ""
    return (f"Failure: {str(failure.get('kind') or UNKNOWN).replace('_', ' ')}.{evidence}{known}{trace}\n"
            f"About: {about(failure)}")


# ------------------------------------------------------------------ smoke runs

def is_smoke(job: dict[str, Any]) -> bool:
    return bool(job.get("smoke"))


def smoke_passed(job: dict[str, Any]) -> bool:
    return is_smoke(job) and job.get("state") == "succeeded" and bool((job.get("smoke_result") or {}).get("passed"))


def smoke_gate(jobs: list[dict[str, Any]]) -> str | None:
    """Advice, never a refusal: the facts when full training runs failed in a row (a refusal or a cancel does
    not count) with no passing smoke run since, or None. ``jobs``: this chat's training jobs. Whether a smoke
    run comes next is the agent's call (it may already know the fix)."""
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
    kinds = ", ".join(dict.fromkeys((j.get("failure") or {}).get("kind", UNKNOWN).replace("_", " ") for j in failed))
    return (f"{len(failed)} full training runs in this chat failed in a row ({kinds}), with no smoke run passing "
            f"since. A smoke run (smoke=true) is {SMOKE_STEPS} steps on the same GPU, batch and sequence length.")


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


def unsaved(job: dict[str, Any], now: float) -> list[dict[str, str]]:
    """The notice for a paid command that has run ``UNSAVED_MINUTES`` with nothing in its output folder
    (``job_facts.Outputs``): what it computed so far is only in its process. Not when the folder could not be read,
    and not once the command finished."""
    started = (job.get("time") or {}).get("started")
    seen = job.get("outputs_seen") or {}
    if (seen.get("error") or seen.get("files") != 0 or job.get("command_done_at") or started is None
            or not (job.get("estimate_usd") or job.get("usd_per_hour")) or now - started < UNSAVED_MINUTES * 60):
        return []
    return [{"kind": "nothing_saved", "text": f"it has run {(now - started) / 60:.0f} min and its output folder "
                                              "($OT_OUT) is empty: if it stops now, only what it saved somewhere else "
                                              "is left"}]


def smoke_result(job: dict[str, Any], status: dict[str, Any]) -> dict[str, Any]:
    """What a finished smoke run says: speed (the worker's own clock when it reports one), memory when the trainer
    reports it, and whether every loss is a finite number (no ratio of losses: zero and negative losses are normal
    for some objectives)."""
    losses = [p[1] for p in job.get("curve") or [] if isinstance(p[1], (int, float))]
    sane = bool(losses) and all(math.isfinite(x) for x in losses)
    rt = status.get("runtime") or job.get("runtime") or {}
    seen = observe(job) or {}
    out = {"seconds_per_step": seen.get("seconds_per_step") or seconds_per_step(job.get("steps_seen")),
           "steps": (job.get("steps_seen") or {}).get("last", [0, None])[1], "loss_first": losses[0] if losses else None,
           "loss_last": losses[-1] if losses else None, "loss_sane": sane,
           "peak_memory_gb": status.get("peak_memory_gb") or rt.get("peak_memory_gb"),
           "gpu": status.get("gpu") or rt.get("device"),
           **{k: seen[k] for k in ("tokens_per_s", "utilization") if seen.get(k) is not None},
           **({"match": rt["match"]} if rt.get("match") else {})}
    out["passed"] = status.get("state") == "succeeded" and (sane or not losses)
    return out


def smoke_note(result: dict[str, Any]) -> str:
    sps = f"{result['seconds_per_step']} s/step" if result.get("seconds_per_step") else "speed not measured"
    mem = f", peak memory {result['peak_memory_gb']} GB" if result.get("peak_memory_gb") else ""
    loss = (f", loss {result['loss_first']:.3f} → {result['loss_last']:.3f}" if result.get("loss_last") is not None
            else "")
    verdict = "passed (it ran, every loss finite)" if result.get("passed") else "did not pass (it failed, or a loss was not finite)"
    match = ""
    if result.get("match"):
        from opentrain.recipes.backends.algorithm import match_note

        match = f" Measured: {match_note(result['match'])}."
    return f"Smoke run {verdict} ({sps}{mem}{loss}).{match}"


# ------------------------------------------------------------------ quiet failures while a job runs

def warnings(job: dict[str, Any], status: dict[str, Any], now: float | None = None) -> list[dict[str, str]]:
    """Signs a running job is going wrong without failing: no new step or loss for a while, a loss that is not a
    number, cost running ahead of its estimate, saves that stopped landing. Each comes with the evidence. Which way
    a curve moves is not one of them: whether a rising loss or a falling reward is bad depends on the method and
    its objective, so curves are reported as facts (``trend``, in the forecast and ``job_status``)."""
    now = now or time.time()
    out: list[dict[str, str]] = []
    moved = job.get("moved_at") or (job.get("time") or {}).get("started") or now
    # a command that finished is not quiet: what it left up on the provider is said apart (``remote_up``)
    # and one that runs until it is stopped has no progress to make
    if now - moved > QUIET_MINUTES * 60 and not job.get("command_done_at") and not job.get("until_stopped"):
        out.append({"kind": "quiet", "text": f"no new step, loss or progress for {int((now - moved) // 60)} min"})
    out += unsaved(job, now)
    loss = status.get("loss")
    if isinstance(loss, (int, float)) and not math.isfinite(loss):
        out.append({"kind": "loss_nan", "text": f"loss is {loss}"})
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


# ------------------------------------------------------------------ which way a run's curves move, as facts

TREND_WINDOW = 5
"""Readings averaged at each end of a series when its trend is said: a single reading is mostly step noise. A way
of reporting, not a judgment: nothing is called good or bad."""

_NOT_A_CURVE = ("tokens_per_s", "memory_gb", "peak_memory_gb")
"""A job's own throughput and memory numbers: the forecast says those, not their trend."""


def trend(values: list[Any]) -> dict[str, Any] | None:
    """Where a series started and where it is now: the mean of its first and of its last ``TREND_WINDOW`` readings
    (fewer when it is short), the change between them and that change as a share of the start, its range and how
    many readings there are. None for fewer than two finite readings."""
    ys = [float(y) for y in values if isinstance(y, (int, float)) and not isinstance(y, bool) and math.isfinite(y)]
    if len(ys) < 2:
        return None
    k = max(1, min(TREND_WINDOW, len(ys) // 2))
    first, recent = sum(ys[:k]) / k, sum(ys[-k:]) / k
    return {"readings": len(ys), "window": k, "first_mean": round(first, 5), "recent_mean": round(recent, 5),
            "change": round(recent - first, 5),
            "change_share": round((recent - first) / abs(first), 4) if first else None,
            "min": round(min(ys), 5), "max": round(max(ys), 5)}


def trend_text(name: str, t: dict[str, Any]) -> str:
    """One series' trend in words: numbers and a direction, no verdict."""
    way = "up" if t["change"] > 0 else "down" if t["change"] < 0 else "unchanged"
    share = f", {t['change_share']:+.0%}" if t.get("change_share") is not None and t["change"] else ""
    by = f" {abs(t['change']):.4g}{share}" if t["change"] else ""
    return (f"{name} {way}{by}: mean {t['first_mean']:.4g} over its first {t['window']} readings, "
            f"{t['recent_mean']:.4g} over its last {t['window']} ({t['readings']} readings, range "
            f"{t['min']:.4g} to {t['max']:.4g})")


def trends(job: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """The trend of every series a job reported (loss, reward, KL, and anything its trainer or script logs)."""
    from opentrain.kernel.charts import series_of

    out = {}
    for name, pts in series_of(job).items():
        if name in _NOT_A_CURVE:
            continue
        t = trend([p[1] for p in pts if isinstance(p, (list, tuple)) and len(p) >= 2])
        if t:
            out[name] = t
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
        # earlier containers of the run (a restart starts the worker's clock again) count with their own time
        b0, n0, k0 = clock.get("before") or [0.0, 0, 0]
        secs, steps = b0 + last[0] - first[0], n0 + last[1] - first[1]
        out.update(seconds_per_step=round(sps, 2), step=last[1], steps_measured=steps,
                   seconds_measured=round(secs, 1), basis="steps")
        if a[2] is not None and b[2] is not None and b[2] > a[2] and b[0] > a[0]:
            out["tokens_per_s"] = round((b[2] - a[2]) / (b[0] - a[0]))
        # the whole run's rate beside the recent one: the recent pace forecasts what is left, the whole run's is
        # what this model, GPU and shape cost (what a later quote should be built from), less swayed by a slow end
        out["seconds_per_step_run"] = round(secs / steps, 2)
        if first[2] is not None and last[2] is not None and last[2] > first[2]:
            out["tokens_per_s_run"] = round((k0 + last[2] - first[2]) / secs)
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


def read_at(job: dict[str, Any], seen: dict[str, Any]) -> float | None:
    """When the reading a time left is worked out from was taken (epoch seconds); None when nobody kept it."""
    last = (job.get("steps_seen" if seen.get("basis") == "steps" else "progress_seen") or {}).get("last")
    return float(last[0]) if last else None


def _age(job: dict[str, Any], seen: dict[str, Any], now: float) -> str:
    at = read_at(job, seen)
    if at is None:
        return ""
    ago = max(0.0, now - at)
    return f", read {f'{ago:.0f} s' if ago < 90 else _minutes(ago)} ago"


def steps_left(job: dict[str, Any], seen: dict[str, Any], now: float | None = None) -> str:
    """The steps and time left of the count a job is on, under the phase its lines name, and how old the reading is."""
    phase = (job.get("steps_seen") or {}).get("phase")
    return (f"{seen['steps_total'] - seen['step']:,} of {seen['steps_total']:,} steps{f' of phase {phase}' if phase else ''}"
            f" left ≈ {_minutes(seen['seconds_left'])} more{_age(job, seen, now or time.time())}")


def forecast(job: dict[str, Any], seen: dict[str, Any] | None, now: float | None = None,
             spent: Any = None) -> list[dict[str, Any]]:
    """Once a running job has measured its pace, what it will take: time and dollars left against what it was
    quoted, how much of the GPU and its memory it uses, and what the libraries said while it started. Said once,
    then again only when the projected total has moved ``FORECAST_STEP`` times (either way) from the projection
    last said (``forecast_said_s``, kept by the job's ``say_warnings``): a small move never repeats it. Information for the
    agent, never an instruction: what to do about a slow run is the agent's call."""
    if not seen or not seen.get("seconds_left"):  # not measured, or nothing of the count is left
        return []
    enough = (seen.get("steps_measured", 0) >= FORECAST_AFTER_STEPS
              or (seen.get("seconds_measured", 0) >= FORECAST_AFTER_S and seen.get("basis") == "steps"
                  and seen.get("steps_measured", 0) >= 3)
              or (seen.get("basis") == "progress" and seen.get("seconds_measured", 0) >= FORECAST_AFTER_S))
    if not enough:
        return []
    now = now or time.time()
    started = (job.get("time") or {}).get("started") or now
    # the total as of its reading: time passing with no new reading is no news
    total_s = max(0.0, (read_at(job, seen) or now) - started) + seen["seconds_left"]
    last = job.get("forecast_said_s")
    if isinstance(last, (int, float)) and last > 0 and 1 / FORECAST_STEP < total_s / last < FORECAST_STEP:
        return []
    said_n = sum(1 for k in job.get("warned") or [] if k.startswith("forecast_"))
    parts = []
    if seen.get("basis") == "steps":
        pace = f"{seen['seconds_per_step']} s/step"
        if seen.get("tokens_per_s"):
            pace += f", {seen['tokens_per_s']:,} tokens/s"
        parts.append(f"measured {pace}; {steps_left(job, seen, now)}")
    else:
        parts.append(f"{seen['progress']:.0%} done; at this pace ≈ {_minutes(seen['seconds_left'])} more"
                     + _age(job, seen, now))
    phase = (job.get("steps_seen") or {}).get("phase") if seen.get("basis") == "steps" else None
    quoted = job.get("estimate_minutes") or job.get("expected_minutes")
    ends = _minutes(now - started + seen["seconds_left"])
    parts.append((f"this count of phase {phase} ({seen['steps_total']:,} steps) ends about {ends} into the job"
                  " (its lines do not say whether more follows)" if phase
                  else f"about {ends} in all") + (f", against {quoted:g} min quoted" if quoted else ""))
    left, est = seen.get("usd_left"), job.get("estimate_usd")
    spent = spent if isinstance(spent, (int, float)) else None
    if left is not None or spent is not None:
        money = [f"quoted ${est:.2f}" if isinstance(est, (int, float)) else "no quote",
                 f"spent ${spent:.2f}" if spent is not None else None,
                 f"≈ ${left:.2f} to go{' in this count' if phase else ''}" if left is not None else None,
                 f"≈ ${spent + left:.2f} {'by the end of it' if phase else 'in all'}" if spent is not None and left is not None else None]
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
    if curves := trends(job):
        parts.append("; ".join(trend_text(k, t) for k, t in list(curves.items())[:6])
                     + (f" ({len(curves) - 6} more series in job_status)" if len(curves) > 6 else ""))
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


def over_time(expected_minutes: Any, seconds: float, stops_at: Any = None, paid: bool = True) -> list[dict[str, str]]:
    """The run-time alert a paid job has reached against what it was expected to take: the highest multiple
    passed, each its own kind so each is said once. It never stops the job: only the person does, or the spend
    limit they set (``stops_at``, ``_until``). ``paid``: whether anything bills it while it runs."""
    if not (isinstance(expected_minutes, (int, float)) and expected_minutes > 0):
        return []
    m = _passed(LATE, seconds / (expected_minutes * 60))
    if m is None:
        return []
    took = f"{seconds / 60:.0f} min" if seconds < 5400 else f"{seconds / 3600:.1f} h"
    return [{"kind": f"over_time_{m:g}x",
             "text": f"it has run {took}, past {'its' if m == 1 else f'{m:g}x its'} expected {expected_minutes:g} "
                     f"min, and it keeps running{' (and billing)' if paid else ''}{_until(stops_at)}. Tell the person what it has cost, "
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
    """Another job of a planned step, against what the person approved for that step: what all its jobs have cost
    together (``plan_prior_usd``: the others, ``plan.spend_now``). Said from the first dollar over it, since no job
    alone may ever pass its own estimate; it never stops a job or asks again."""
    est, prior = job.get("plan_estimate_usd"), float(job.get("plan_prior_usd") or 0.0)
    if not (isinstance(est, (int, float)) and est > 0 and isinstance(cost, (int, float))):
        return []
    total = prior + float(cost)
    m = _passed((1.0, *OVER), total / est)
    if m is None or f"plan_step_over_{m:g}x" in (job.get("plan_step_said") or ()):  # one of its other jobs said it
        return []
    runs = int(job.get("plan_runs") or 1)
    return [{"kind": f"plan_step_over_{m:g}x",
             "text": f"this planned step has now cost ${total:.2f} over {runs} runs, more than {f'{m:g}x ' if m > 1 else ''}the "
                     f"${est:.2f} the person approved for it, and this run keeps going{_until(stops_at)}. Tell the "
                     "person, with why it took several runs and whether it is improving, so they can decide"}]


def overruns(job: dict[str, Any], cost: Any, stops_at: Any = None) -> list[dict[str, str]]:
    """Every money alert a job's cost has reached: against its own estimate, and when its planned
    step has several jobs, the step's.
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


_STEP = re.compile(r"\bOPENTRAIN_METRIC\b.*\bstep=(\d+(?:\.\d+)?)")
_PHASE = re.compile(r"\bphase=(\S+)")


def _reached(lines: list[str]) -> dict[str, float]:
    """The furthest step each phase declared."""
    out: dict[str, float] = {}
    for x in lines:
        if m := _STEP.search(x):
            phase = p.group(1) if (p := _PHASE.search(x)) else ""
            out[phase] = max(out.get(phase, -1.0), float(m.group(1)))
    return out


def _went_on(before: list[str], after: list[str]) -> bool:
    """The work got further after its error than it had before (``OPENTRAIN_METRIC step=…``): it handled it and went
    on. The same step said again (a ``finally``, a summary) is no progress."""
    had = _reached(before)
    return any(step > had.get(phase, -1.0) for phase, step in _reached(after).items())


def passed_errors(lines: list[str]) -> list[str]:
    """The exceptions in a log that the work went on from (``_went_on``), each once, in order: a script that skips an
    item it could not do still finished, and what it skipped is worth a look."""
    rows = _without_harmless([x for x in clean(_theirs(lines)) if x.strip()])
    steps = [i for i, x in enumerate(rows) if _STEP.search(x)]
    if not steps:
        return []
    out: list[str] = []
    i = 0
    while i < steps[-1]:
        if not _TRACEBACK.search(rows[i]):  # its header, or the frames of one that was cut short
            i += 1
            continue
        end = next((k for k in range(i + 1, len(rows)) if _EXC.match(rows[k].strip())), None)
        if end is None or end > steps[-1]:
            break
        if (said := rows[end].strip()[:300]) not in out:
            out.append(said)
        i = end + 1
    return out


def crash_in_log(lines: list[str], window: int = 40) -> str | None:
    """The exception a log ends in, or None. A job whose process exited 0 can still have crashed: a script that
    catches its own error, or one piped through ``tee``. Only a crash near the end counts (within ``window``
    non-empty lines), so a retried error earlier in a run that then went on is not mistaken for the outcome. A
    tail cut short (``| tail -5``) still counts: frames without their header, a lone last exception line, or
    the OOM killer's ``Killed``. A traceback Python printed and ignored ("Exception ignored in: ...", an
    atexit callback's) is not a crash: the run had ended as it would have. Nor is one the work went on from: it
    declared more progress after it (``passed_errors`` says which those were). OpenTrain's own lines (``OWN``) are not
    the run's: a log client that crashed says nothing of the job it read."""
    rows = _without_harmless([x for x in clean(_theirs(lines)) if x.strip()])
    tail = rows[-window:]
    starts = [i for i, x in enumerate(tail) if _TRACEBACK.search(x)]
    after = tail[starts[-1]:] if starts else []
    went_on = bool(starts) and _went_on(rows[:len(rows) - len(after)], after)
    if went_on:  # it may still have ended in another error, after the last progress it declared
        tail = after[max(i for i, x in enumerate(after) if _STEP.search(x)) + 1:]
    if went_on or not starts:
        last = next((x.strip() for x in reversed(tail[-2:]) if _LAST_EXC.match(x.strip())), None)
        return last[:300] if last else None
    exc = next((x.strip() for x in reversed(after) if _EXC.match(x.strip())), None)
    return (exc or after[0].strip())[:300]


_TB_HEAD = re.compile(r"Traceback \(most recent call last\)")
_FRAME = re.compile(r'^\s*File "[^"]+", line \d+')


def last_traceback(lines: list[str], window: int = 40) -> list[str]:
    """The last Python traceback a log ends in, with the ones it was chained from ("During handling of the above
    exception..."), from its header to its exception line; [] when there is none near the end (within ``window``
    non-empty lines, as for ``crash_in_log``). A tail cut short (``| tail -5``) still counts from its first frame.
    A traceback Python printed and ignored ("Exception ignored in: ...") is not one."""
    tail = _without_harmless([x for x in clean(_theirs(lines)) if x.strip()])
    heads = [i for i, x in enumerate(tail) if _TB_HEAD.search(x)]
    if not heads:
        frames = [i for i, x in enumerate(tail) if _FRAME.match(x)]
        if not frames:
            return []
        start = frames[-1]
        while start > 0 and (_FRAME.match(tail[start - 1]) or tail[start - 1][:1].isspace()):
            start -= 1
        heads = [start]
    k = len(heads) - 1
    while k > 0 and any(_CHAINED.match(x.strip()) for x in tail[heads[k - 1]:heads[k]]):
        k -= 1
    start = heads[k]
    if len(tail) - heads[-1] > window:
        return []
    block = tail[start:]
    end = max((i for i, x in enumerate(block) if _EXC.match(x.strip())), default=len(block) - 1)
    return block[:end + 1]
