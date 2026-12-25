"""Harbor: run any agent on our tasks in any environment Harbor supports (Docker, Modal, Daytona, E2B, ...).

OpenTrain's tasks are Harbor tasks (``task.toml``, ``instruction.md``, ``environment/``, ``tests/test.sh``,
``solution/``). This module turns a stored task into a self-contained copy (the repo snapshot added to its
build context, see ``opentrain.data.envs``), runs Harbor on a set of them, and reads back one result per trial:
the reward from the task's own tests, how long it took, and where the agent's trajectory is.

Harbor needs Python 3.12, so it runs as a subprocess through ``uvx`` at a pinned version: nothing to
install, and OpenTrain itself keeps running on 3.11. Built-in agents used here: ``oracle`` (applies the
reference solution) and ``nop`` (does nothing) prove a task; ``pi`` attempts it against a model endpoint.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import os
import os as _os
import queue
import re
import secrets
import shlex
import shutil
import signal
import subprocess
import threading
import time
import tomllib
import uuid
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

from opentrain import jsonl
from opentrain.data import envs
from opentrain.kernel.experiments import reward_value

HARBOR = os.environ.get("OPENTRAIN_HARBOR", "harbor==0.27.0")
ENVIRONMENTS = ("docker", "modal", "daytona", "e2b", "runloop", "ssh")


class HarborError(RuntimeError):
    pass


@dataclass
class Trial:
    task_id: str
    reward: float | None
    seconds: float | None = None
    error: str | None = None
    trial_dir: Path | None = None
    tokens_in: int | None = None
    tokens_out: int | None = None
    cost_usd: float | None = None
    error_type: str | None = None
    trial_id: str | None = None
    """Harbor's exception class name for the trial (``AgentTimeoutError``, ``ApiRateLimitError``...)."""

    @property
    def passed(self) -> bool:
        return self.graded and self.reward is not None and self.reward >= 1.0

    def end_reason(self) -> str:
        """How an errored trial ended, in the Attempt vocabulary: the model's own failure (``timed_out``,
        ``out_of_tokens``), the endpoint's (``model_error``) or the box's (``environment``)."""
        kind = self.error_type or ""
        if kind in MODEL_OWN:
            return MODEL_OWN[kind]
        if kind in ENDPOINT_FAILED or kind.startswith("Api") or "HTTP 4" in (self.error or "") \
                or "HTTP 5" in (self.error or ""):
            return "model_error"
        if kind in BOX_FAILED:
            return "environment"
        return "crashed"

    @property
    def graded(self) -> bool:
        """Whether this trial says something about the model. A trial the endpoint refused, or whose box never
        came up, is ungraded: never a 0 in a pass rate or a reward."""
        from opentrain.kernel.experiments import reward_value

        if reward_value(self.reward) is None:
            return False
        if not self.error:
            return True
        # the model's own failure (out of time, out of context) is graded on what its tests say it left, whatever
        # they say: grading only the zeros would bias the rate down
        return self.end_reason() in MODEL_OWN.values()

    def example(self, scaffold: str = "pi") -> dict[str, Any] | None:
        """This attempt as a training example in the agent's own format, from Harbor's ATIF trajectory: what
        the model was sent and what it answered, step by step. None without a trajectory."""
        p = self.trial_dir / "agent" / "trajectory.json" if self.trial_dir else None
        if not p or not p.exists():
            return None
        return atif_example(json.loads(p.read_text()), scaffold)

    def patch(self) -> str | None:
        """The diff this attempt left in the box, as the box recorded it (``KEEP_DIFF``), however the files were
        changed: an edit tool, a shell command, a script. "" is a recorded "changed nothing"; None: not recorded."""
        p = self.trial_dir / "verifier" / PATCH_FILE if self.trial_dir else None
        try:
            return p.read_text(errors="replace") if p and p.exists() else None
        except OSError:
            return None

    def context(self, scaffold: str = "pi") -> tuple[str, list[list[dict[str, Any]]]]:
        """Whether the agent summarised its context on the way, and what the model was then sent (``context_record``)."""
        return context_record(self.trial_dir, scaffold) if self.trial_dir else ("unrecorded", [])


SETUP_RETRIES = "OPENTRAIN_SETUP_RETRIES"  # read by harbor_bridge, in Harbor's own Python
MODEL_OWN = {"AgentTimeoutError": "timed_out", "ContextLengthExceededError": "out_of_tokens",
             "ContextWindowExceededError": "out_of_tokens", "AgentSafetyRefusalError": "refused"}
"""Harbor errors that are the model's own failure: the attempt is graded on what its tests say it left."""
ENDPOINT_FAILED = {"AgentAuthenticationError", "ApiKeyRejectedError", "AuthenticationError", "ModelNotFoundError",
                   "NetworkConnectionError", "MissingModelCredentialError"}
BOX_FAILED = {"EnvironmentStartTimeoutError", "AgentSetupTimeoutError", "SandboxBuildFailedError", "HealthcheckError",
              "ComposeLoadError", "AddTestsDirError", "DownloadVerifierDirError", "VerifierTimeoutError",
              "MemoryLimitExceededError", "HostedQuotaExceededError", "HostedNotApprovedError"}


CONTROLS = ("oracle", "nop")
"""Harbor agents that are no model: the reference answer, and doing nothing. Their runs measure the tasks."""


@dataclass
class Run:
    trials: list[Trial] = field(default_factory=list)
    job_dir: Path | None = None
    log: str = ""

    def by_task(self) -> dict[str, list[Trial]]:
        out: dict[str, list[Trial]] = {}
        for t in self.trials:
            out.setdefault(t.task_id, []).append(t)
        return out


def compactions(trial_dir: Path, scaffold: str = "pi") -> list[dict[str, Any]] | None:
    """Each time the agent summarised its context, from its own session log (where that is and how it reads:
    the scaffold's ``context``): when (``at``), the summary, and when the first turn it kept word for word was made
    (``kept``). [] when it never did; None when there is no log to say."""
    from opentrain.recipes.scaffolds import get

    how = get(scaffold).profile.get("context")
    logs = sorted((trial_dir / "agent").glob(how["log"])) if how else []
    out: list[dict[str, Any]] = []
    read = False
    for path in logs:
        made: dict[str, str] = {}
        try:
            lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
        except OSError:
            continue
        read = True
        for line in lines:
            try:
                e = json.loads(line)
            except ValueError:
                continue
            if not isinstance(e, dict):
                continue
            if e.get("id"):
                made[e["id"]] = e.get("timestamp") or ""
            if e.get("type") == how["type"]:
                out.append({"at": e.get("timestamp") or "", "summary": e.get(how["summary"]) or "",
                            "kept": made.get(e.get(how["kept"]) or "", "")})
    return out if read else None


def context_record(trial_dir: Path, scaffold: str = "pi") -> tuple[str, list[list[dict[str, Any]]]]:
    """Whether a trial's agent summarised its context, and the conversations the model was then sent: ``whole`` (it
    never did), ``split`` (it did: the windows), ``unplaced`` (it did, but the record does not say where, so what the
    model was sent is not known) or ``unrecorded`` (no log says whether it did)."""
    cuts = compactions(trial_dir, scaffold)
    if not cuts:
        return ("unrecorded" if cuts is None else "whole"), []
    windows = context_windows(trial_dir, scaffold)
    return ("split" if windows else "unplaced"), windows


def attempt_context(att: Any) -> tuple[str, list[list[dict[str, Any]]]]:
    """``context_record`` of a saved attempt: as kept with it, else read from its trial. An attempt made without a
    container has no trial: its messages are what was sent (``whole``)."""
    settings = att.settings or {}
    if att.windows:
        return "split", att.windows
    if settings.get("context") in ("whole", "unplaced", "unrecorded"):
        return settings["context"], []
    if not settings.get("trial"):
        return "whole", []
    return context_record(Path(settings["trial"]), settings.get("scaffold") or "pi")


def context_windows(trial_dir: Path, scaffold: str = "pi") -> list[list[dict[str, Any]]]:
    """An attempt whose agent summarised its context, as the conversations the model was really sent: one per
    window, each starting from the summary and the turns kept with it. A turn the model wrote in an earlier window
    is there as context only (``train: false``), so every turn is learned from once, in the context it was written
    in. The summaries themselves are context too: what the model was sent to write them is not recorded. [] when
    the context was never summarised, or the record does not say where (never a guess)."""
    from opentrain.recipes.scaffolds import get

    path = trial_dir / "agent" / "trajectory.json"
    cuts = compactions(trial_dir, scaffold)
    if not cuts or not path.exists():
        return []
    steps = json.loads(path.read_text()).get("steps") or []
    where = {s.get("timestamp"): i for i, s in enumerate(steps)}
    marks = [(where.get(c["at"]), where.get(c["kept"]), c["summary"]) for c in cuts]
    if any(at is None or kept is None or steps[at].get("message") != text for at, kept, text in marks):
        return []
    summaries = {at for at, _, _ in marks}
    asked = next((s for s in steps if s.get("source") == "user"), None)
    if asked is None:
        return []
    sent = get(scaffold).profile["context"]["sent"]
    out = []
    for n, end in enumerate([*(at for at, _, _ in marks), len(steps)]):
        at, kept, text = marks[n - 1] if n else (-1, 0, "")
        body = [i for i in range(kept, end) if i not in summaries]
        if not any(i > at and steps[i].get("source") == "agent" for i in body):
            continue  # the model wrote nothing in this window
        head = [{"source": "user", "message": sent.replace("{summary}", text), "wrapped": True}] if n else []
        out.append(_messages([*head, *(steps[i] for i in body)], scaffold,
                             context={len(head) + k for k, i in enumerate(body) if i < at}))
    return [_ending_on_the_model(w) for w in out]


def _ending_on_the_model(msgs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Without the tool results after the model's last turn: nothing was written after them in this window."""
    while msgs and msgs[-1]["role"] != "assistant":
        msgs = msgs[:-1]
    return msgs


def atif_example(traj: dict[str, Any], scaffold: str = "pi") -> dict[str, Any] | None:
    """An ATIF trajectory (Harbor's agent log) as a chat example in ``scaffold``'s format: the whole attempt from
    start to end. Where the agent summarised its context on the way, the model never saw this as one conversation:
    ``context_windows`` has what it did see."""
    from opentrain.recipes.scaffolds import get

    sc = get(scaffold)
    msgs = _messages(traj.get("steps") or [], scaffold)
    if not any(m.get("tool_calls") for m in msgs) or msgs[-1]["role"] != "assistant":
        return None  # nothing done, or it stopped mid-step: not something to imitate
    return {"messages": msgs, "tools": sc.tools, "scaffold": sc.name}


def _messages(steps: list[dict[str, Any]], scaffold: str, context: set[int] = frozenset()) -> list[dict[str, Any]]:
    """ATIF steps as chat messages after the scaffold's system prompt; the model's turns at the positions in
    ``context`` are marked as not to be trained on. A ``wrapped`` user step is sent as it is."""
    from opentrain.recipes.scaffolds import get

    sc = get(scaffold)
    msgs: list[dict[str, Any]] = [{"role": "system", "content": sc.system()}]
    for k, step in enumerate(steps):
        seen = {"train": False} if k in context else {}
        src = step.get("source")
        if src == "user":
            text = step.get("message") or ""
            msgs.append({"role": "user", "content": text} if step.get("wrapped") else sc.user(text))
        elif src == "agent":
            calls = [{"id": c.get("tool_call_id") or f"call_{i}", "type": "function",
                      "function": {"name": c.get("function_name"), "arguments": sc.arguments(c.get("arguments") or {})}}
                     for i, c in enumerate(step.get("tool_calls") or [])]
            text = step.get("message") or ""
            if calls:
                msgs.append({"role": "assistant", "content": text, "tool_calls": calls, **seen})
                for r in (step.get("observation") or {}).get("results") or []:
                    content = r.get("content")
                    if isinstance(content, list):
                        content = "".join(p.get("text", "") for p in content if isinstance(p, dict))
                    msgs.append({"role": "tool", "tool_call_id": r.get("source_call_id"), "content": content or ""})
            elif text:
                msgs.append({"role": "assistant", "content": text, **seen})
    return msgs


def _meta(folder: Path) -> dict[str, Any]:
    return tomllib.loads((folder / "task.toml").read_text()).get("opentrain", {})


def materialize(folder: Path, dest_root: Path) -> Path:
    """A copy of the task that builds anywhere: real Dockerfile, dependency manifests, the repo at its commit."""
    meta = _meta(folder)
    dest = dest_root / folder.name
    if dest.exists():
        shutil.rmtree(dest)
    shutil.copytree(folder, dest, ignore=shutil.ignore_patterns("controls.json", "meta.json"))
    if meta.get("environment") == "own":  # a public task: its Dockerfile and tests are whole as published
        _set_agent_seconds(dest)
        return dest
    env_dir = dest / "environment"
    if not (env_dir / "repo.tar").exists():
        if not meta.get("repo") or not Path(meta["repo"]).is_dir():
            raise HarborError(f"{folder.name}: its repo {meta.get('repo')!r} is not on this machine")
        start = (folder / meta["start_patch"]).read_text() if meta.get("start_patch") else ""
        envs.write(env_dir, meta["repo"], meta["base_commit"], test_command=meta.get("test_command"),
                   start_patch=start)
    test_sh = dest / "tests" / "test.sh"
    if meta.get("repo") and test_sh.exists():
        test_sh.write_text(keep_diff(_container_test_sh(test_sh.read_text(), meta, phase_seconds(dest, "verifier"))))
    _set_agent_seconds(dest)
    return dest


def _set_agent_seconds(dest: Path) -> None:
    """Setting ``eval_agent_seconds``: the time each attempt gets, in this run's copy of the task only (the sealed
    task keeps its own). A slower GPU needs more time for the same number of turns; Before and After must use the
    same value, so the job log names it."""
    from opentrain.kernel import settings

    secs = settings.get("eval_agent_seconds")
    toml = dest / "task.toml"
    if not secs or not toml.exists():
        return
    text = toml.read_text()
    new = re.sub(r"(\[agent\][^\[]*?timeout_sec\s*=\s*)[0-9.]+", lambda m: f"{m.group(1)}{float(secs)}", text, count=1,
                 flags=re.S)
    if new != text:
        toml.write_text(new)


PATCH_FILE = "attempt.patch"
KEEP_DIFF = f"""( cd {envs.APP} && base="$(git rev-list --max-parents=0 HEAD | tail -n 1)" && [ -n "$base" ] \\
  && GIT_INDEX_FILE="$(mktemp -u)" && export GIT_INDEX_FILE && git read-tree "$base" && git add -A \\
  && mkdir -p /logs/verifier && git diff --cached --no-ext-diff --no-color "$base" > /logs/verifier/{PATCH_FILE}.part \\
  && mv /logs/verifier/{PATCH_FILE}.part /logs/verifier/{PATCH_FILE} ) >/dev/null 2>&1 || true
"""
"""Before the tests run, what the attempt changed is written beside their output: the files against the environment's
own baseline commit, committed or not, in an index of its own so the repo is left as the attempt left it. It can fail
(no git in the box) without touching the grade: then nothing is recorded, which is not "changed nothing"."""


def keep_diff(text: str) -> str:
    """A task's test script that first records the attempt's diff (``KEEP_DIFF``)."""
    first, nl, rest = text.partition("\n")
    return first + nl + KEEP_DIFF + rest if first.startswith("#!") else KEEP_DIFF + text


TEST_MARGIN = 30.0
"""How long before the verifier's cap the test command itself is stopped, so the script still writes a reward."""


def phase_seconds(task_dir: Path, phase: str, default: float = 900.0) -> float:
    """A materialized task's cap for ``phase`` (``agent`` or ``verifier``) from its ``task.toml``."""
    try:
        doc = tomllib.loads((task_dir / "task.toml").read_text())
        return float(doc.get(phase, {}).get("timeout_sec", default))
    except (OSError, ValueError, tomllib.TOMLDecodeError):
        return default


def _container_test_sh(text: str, meta: dict[str, Any], verifier_seconds: float = 900.0) -> str:
    """The test command as it runs in the box, stopped by ``timeout`` before the verifier's cap. Harbor's own
    cap kills only its local ``docker exec`` client, so a test the answer hangs kept running inside the box
    (Dec 9: 74 min against 900 s). Stopped here, the test exits non-zero, the script writes reward 0 and the
    attempt is graded as a failure instead of hanging the eval. ``timeout`` signals its whole process group,
    so servers the tests started go too; a box without ``timeout`` runs the command as before."""
    cmd = meta.get("test_command") or ""
    if cmd and cmd in text and "timeout -k" in text:
        # The task's own script already stops the tests in the box (tasks written since Dec 10 wrap the command
        # in ``limit bash -c '...'``). Capping again would nest a shell function and quotes inside that string:
        # "_ot_cap: command not found", and every attempt, the reference answer included, scored 0.
        return text.replace(cmd, envs.container_command(cmd, meta["repo"]))
    if cmd and cmd in text:
        secs = max(60, int(verifier_seconds - TEST_MARGIN))
        capped = f"_ot_cap {secs} bash -c {shlex.quote(envs.container_command(cmd, meta['repo']))}"
        text = text.replace(cmd, capped)
        helper = ('_ot_cap() { s="$1"; shift; if command -v timeout >/dev/null 2>&1; '
                  'then timeout -k 10 "$s" "$@"; else "$@"; fi; }\n')
        if "set -u\n" in text:
            text = text.replace("set -u\n", "set -u\n" + helper, 1)
        elif text.startswith("#!"):
            text = re.sub(r"^(#![^\n]*\n)", lambda m: m.group(1) + helper, text, count=1)
        else:  # no shebang: the helper still has to come before the command uses it
            text = helper + text
    return text


def _harbor(*args: str, env: str = "docker") -> list[str]:
    """Harbor through uvx; a cloud environment needs its extra (``harbor[modal]``), or Harbor refuses to start."""
    spec = HARBOR
    if env in ("modal", "daytona", "e2b", "runloop") and "[" not in spec and spec.startswith("harbor"):
        spec = f"harbor[{env}]" + spec[len("harbor"):]
    return ["uvx", "--quiet", "--python", "3.12", "--from", spec, "harbor", *args]


def _seconds(r: dict[str, Any]) -> float | None:
    a = r.get("agent_execution") or {}
    try:
        return (datetime.fromisoformat(a["finished_at"]) - datetime.fromisoformat(a["started_at"])).total_seconds()
    except (KeyError, TypeError, ValueError):
        return None


def pi_api_error(trial_dir: Path) -> str | None:
    """The error pi's run ended on, when its last model turn was refused by the endpoint (pi records
    ``stopReason: "error"`` with the endpoint's message, e.g. vLLM's "maximum context length"); else None."""
    sessions = sorted((trial_dir / "agent" / "pi" / "sessions").glob("*.jsonl"))
    if not sessions:
        return None
    last: dict[str, Any] | None = None
    try:
        with open(sessions[-1], encoding="utf-8", errors="replace") as f:
            for line in f:
                try:
                    m = (json.loads(line) or {}).get("message") or {}
                except ValueError:
                    continue
                if m.get("role") == "assistant":
                    last = m
    except OSError:
        return None
    if not last or last.get("stopReason") != "error":
        return None
    return str(last.get("errorMessage") or "error")[:300]


def read_job(job_dir: Path, names: dict[str, str] | None = None) -> list[Trial]:
    """One Trial per ``<job>/<trial>/result.json``. ``names`` maps Harbor's task name back to our task id."""
    out = []
    for res in sorted(job_dir.glob("*/result.json")):
        try:
            r = json.loads(res.read_text())
        except (OSError, ValueError):
            continue  # a partially written file is not grading evidence
        task = r.get("task_name") or res.parent.name
        rewards = (r.get("verifier_result") or {}).get("rewards") or {}
        reward = rewards.get("reward")
        exc = r.get("exception_info") or None
        if not exc and reward_value(reward) != 1.0 and (api := pi_api_error(res.parent)):
            # pi exits normally when the endpoint refuses a turn, so Harbor reports no exception and the
            # verifier scores the unfinished work 0: that is the endpoint's failure, never the model's
            exc = {"exception_type": "ApiError", "exception_message": f"the model endpoint refused a turn: {api}"}
        ar = r.get("agent_result") or {}
        out.append(Trial(
            task_id=(names or {}).get(task, task),
            reward=reward_value(reward),
            seconds=_seconds(r),
            error=(exc.get("exception_message") or exc.get("exception_type") or str(exc))[:400] if exc else None,
            error_type=exc.get("exception_type") if exc else None,
            trial_dir=res.parent, trial_id=str(r.get("id") or res.parent.name),
            tokens_in=ar.get("n_input_tokens"), tokens_out=ar.get("n_output_tokens"), cost_usd=ar.get("cost_usd"),
        ))
    return out


PER_TRIAL_SECONDS = 1800.0
"""One trial's worst case: the agent's cap (900 s) plus the verifier's (900 s)."""
BUILD_SECONDS = 900.0
"""Images to build and boxes to start before the first trial."""


def job_timeout(trials: int, concurrent: int, per_trial: float = PER_TRIAL_SECONDS) -> float:
    """How long a Harbor job may take: the build, then the trials in waves of ``concurrent``."""
    waves = -(-max(1, trials) // max(1, concurrent))
    return BUILD_SECONDS + waves * per_trial



def model_context(state: Path, model: str, base_model: str | None = None) -> dict[str, str]:
    """pi's context settings for the model behind an endpoint. ``base_model``: the Hugging Face id when the
    endpoint's own name does not say it (the untrained base is served as ``base``)."""
    from opentrain.evals.registry import Registry
    from opentrain.recipes.models import BY_ID, serve_context

    base = next((v.base_model for v in Registry(state).versions()
                 if model in (v.checkpoint, v.version, v.model_name)), None) or base_model or model
    # Tinker states the real limit in the PEFT id: the served model's own id first, then its base's
    match = re.search(r":peft:(\d+)(?::|$)", model) or re.search(r":peft:(\d+)(?::|$)", base)
    if match:
        return {"context_window": match.group(1)}
    if base in BY_ID:
        # Served on modal/runpod with --max-model-len serve_context(base). Without these pi asks a custom
        # endpoint for 16384 output tokens and never compacts, so a 32K server rejects every turn past ~16K input.
        window = serve_context(base)
        return {"context_window": str(window), "max_output_tokens": str(min(8192, window // 4))}
    return {}

def docker_problem() -> str | None:
    """Why Docker cannot run a container right now, or None when it can. ``which docker`` is not enough:
    on a Mac the command exists while Docker Desktop is closed, and every container would fail later."""
    if not shutil.which("docker"):
        return "Docker is not installed or not on PATH; install it, or run on Modal (env='modal')"
    try:
        info = subprocess.run(["docker", "info", "--format", "{{.ServerVersion}}"],
                              capture_output=True, text=True, timeout=15)
    except subprocess.TimeoutExpired:
        return "Docker did not answer within 15 s; it may still be starting. Wait for it, then run this again"
    except OSError as exc:
        return f"Docker could not be called: {exc}"
    if info.returncode != 0 or not info.stdout.strip():
        return ("Docker is installed but not running (Docker Desktop closed?). Start Docker, then run this again: "
                + (info.stderr.strip().splitlines() or ["no answer from the daemon"])[-1][:200])
    return None


def docker_ready() -> bool:
    return docker_problem() is None  # looked up at call time, so a test's stand-in applies here too


def docker_concurrency(requested: int) -> int:
    """Use configured address-pool capacity when Docker exposes it; never guess custom subnets."""
    import ipaddress

    try:
        info = subprocess.run(["docker", "info", "--format", "{{json .DefaultAddressPools}}"],
                              capture_output=True, text=True, timeout=5)
        pools = json.loads(info.stdout) if info.returncode == 0 else []
        if not pools:
            return requested
        networks = subprocess.run(["docker", "network", "ls", "--filter", "driver=bridge", "-q"],
                                  capture_output=True, text=True, timeout=5)
        capacity = sum(2 ** (int(p["Size"]) - ipaddress.ip_network(p["Base"]).prefixlen) for p in pools)
        # Existing bridge networks and two spare slots bound new concurrent trial networks.
        available = capacity - len(networks.stdout.split()) - 2
        if available < 1:
            raise HarborError("Docker address pools are exhausted; remove unused job networks or enlarge the pools")
        return min(requested, available)
    except (OSError, ValueError, KeyError, subprocess.TimeoutExpired):
        return requested


def cleanup_job_networks(trials_dir: Path) -> None:
    """Remove only empty Compose networks belonging to this job's own completed trial names."""
    projects = set()
    for trial in trials_dir.iterdir() if trials_dir.exists() else []:
        name = (trial.name + "__env").lower()
        if not re.match(r"^[a-z0-9]", name):
            name = "0" + name
        projects.add(re.sub(r"[^a-z0-9_-]", "-", name))
    for project in projects:
        try:
            result = subprocess.run(["docker", "network", "ls", "-q", "--filter",
                                     f"label=com.docker.compose.project={project}"],
                                    capture_output=True, text=True, timeout=5)
            for network in result.stdout.split() if result.returncode == 0 else []:
                inspect = subprocess.run(["docker", "network", "inspect", network],
                                         capture_output=True, text=True, timeout=5)
                rows = json.loads(inspect.stdout) if inspect.returncode == 0 else []
                if rows and not rows[0].get("Containers"):
                    subprocess.run(["docker", "network", "rm", network], capture_output=True, timeout=5)
        except (OSError, ValueError, subprocess.TimeoutExpired):
            continue  # cleanup cannot replace the evaluation's result with an infrastructure error


def _job_containers(job_dir: Path, *flags: str) -> list[tuple[str, str]]:
    """(id, name) of the containers Harbor started for this job: those whose Compose folder is inside
    ``job_dir``. ``flags`` go to ``docker ps`` (``-a`` for stopped ones too, ``--no-trunc`` for full ids).
    Empty when Docker cannot be asked."""
    root = str(job_dir.resolve()) + os.sep
    try:
        listed = subprocess.run(["docker", "ps", *flags, "--format",
                                 '{{.ID}}\t{{.Names}}\t{{.Label "com.docker.compose.project.working_dir"}}'],
                                capture_output=True, text=True, timeout=10)
    except (OSError, subprocess.TimeoutExpired):
        return []
    mine = []
    for line in listed.stdout.splitlines() if listed.returncode == 0 else []:
        cid, name, wd = (line.split("\t") + ["", ""])[:3]
        if wd and str(Path(wd).resolve()).startswith(root):
            mine.append((cid, name))
    return mine


def stop_job_containers(job_dir: Path) -> list[str]:
    """Remove every container Harbor started for this job: those whose Compose folder is inside ``job_dir``
    (``<job>/tasks/<task>/environment``). Docker runs them, not Harbor's process, so killing Harbor on a
    cancel or a timeout leaves them running, and the agent inside keeps calling the model (a GPU kept awake
    and billed for a job that says it is cancelled). Returns the names removed."""
    mine = _job_containers(job_dir, "-a")
    if mine:
        try:
            subprocess.run(["docker", "rm", "-f", *[cid for cid, _ in mine]], capture_output=True, timeout=60)
        except (OSError, subprocess.TimeoutExpired):
            pass
    return [name for _, name in mine]


OVERDUE_GRACE = 300.0
"""Past its agent and verifier caps, how long a trial's container may live (starting the box, installing the
agent) before OpenTrain removes it."""


def _started(cids: list[str]) -> dict[str, float]:
    """Container id -> seconds since it started (only running containers)."""
    from datetime import UTC, datetime

    try:
        out = subprocess.run(["docker", "inspect", "-f", "{{.Id}} {{.State.Running}} {{.State.StartedAt}}", *cids],
                             capture_output=True, text=True, timeout=10).stdout
    except (OSError, subprocess.TimeoutExpired):
        return {}
    ages = {}
    for line in out.splitlines():
        parts = line.split()
        if len(parts) != 3 or parts[1] != "true":
            continue
        stamp = re.sub(r"\.(\d{6})\d*", r".\1", parts[2]).replace("Z", "+00:00")
        try:
            ages[parts[0]] = (datetime.now(UTC) - datetime.fromisoformat(stamp)).total_seconds()
        except ValueError:
            continue
    return ages


def stop_overdue_containers(job_dir: Path, max_seconds: float) -> list[str]:
    """Remove this job's task containers that have run longer than ``max_seconds``. Harbor's own agent and
    verifier caps raise a timeout in Harbor but can leave the process in the container running (Dec 9: a
    verifier ran 74 min and an agent 77 min against 900 s caps, holding the whole eval for over an hour).
    Removing the container ends the trial; it is reported as an error, never as a pass."""
    mine = dict(_job_containers(job_dir, "--no-trunc"))
    if not mine:
        return []
    over = [cid for cid, age in _started(list(mine)).items() if age > max_seconds]
    if over:
        try:
            subprocess.run(["docker", "rm", "-f", *over], capture_output=True, timeout=60)
        except (OSError, subprocess.TimeoutExpired):
            return []
    return [mine[c] for c in over]


AGENT_SETUP_SECONDS = 120.0
"""From a box starting to its agent starting (start the box, install the agent): added to the agent's cap."""

# Kills every process whose command line holds "pi --print" (pi and the shell pipeline Harbor runs it in)
# and everything under them: a command pi started (an endless loop, a server) holds the output pipe open, so
# Harbor's exec would not end with pi alone gone. The tree is collected before anything is killed (an orphan's
# parent becomes 1). The pattern is split by quotes so this script's own command line never matches it.
STOP_PI = r'''m=" "
for p in /proc/[0-9]*; do c=$(tr "\000" " " < "$p/cmdline" 2>/dev/null)
  case "$c" in *"pi --"print*) m="$m${p#/proc/} ";; esac; done
[ "$m" = " " ] && exit 0
k=""
for p in /proc/[0-9]*; do q=${p#/proc/}
  while [ -n "$q" ] && [ "$q" != 0 ] && [ "$q" != 1 ]; do
    case "$m" in *" $q "*) k="$k ${p#/proc/}"; break;; esac
    read -r _ _ _ q _ < "/proc/$q/stat" 2>/dev/null || q=""
  done; done
[ -n "$k" ] && kill -9 $k 2>/dev/null; true'''


def stop_overdue_agents(job_dir: Path, agent_seconds: float, done: set[str]) -> list[str]:
    """Stop the agent inside this job's boxes that have run past the agent's cap. Harbor's cap kills only its
    local ``docker exec`` client, and the agent inside kept going (Dec 9: pi ran 77 min against 900 s). Ending
    pi ends Harbor's exec, so the trial goes on to its tests and is graded on what the agent left: a hung
    agent is a scored attempt, not an hour lost. Each box is stopped once (``done``); a box already past its
    agent runs no pi, so this does nothing there."""
    mine = {cid: name for cid, name in _job_containers(job_dir, "--no-trunc") if cid not in done}
    stopped = []
    for cid, age in _started(list(mine)).items() if mine else []:
        if age <= agent_seconds + AGENT_SETUP_SECONDS:
            continue
        done.add(cid)
        try:
            subprocess.run(["docker", "exec", cid, "sh", "-c", STOP_PI], capture_output=True, timeout=30)
        except (OSError, subprocess.TimeoutExpired):
            continue
        stopped.append(mine[cid])
    return stopped


def run(folders: list[Path], *, agent: str = "pi", env: str = "docker", work: Path,
        model: str | None = None, base_url: str | None = None, api_key_env: str | None = None,
        attempts: int = 1, concurrent: int = 4, timeout: float | None = None,
        agent_kwargs: dict[str, str] | None = None, say=None, sealed: bool = False, per_trial: float | None = None,
        instructions: str | None = None, secrets_env: dict[str, str] | None = None,
        load_url: str | None = None, setup_retries: int = 1) -> Run:
    """Run ``agent`` on every task in ``folders`` in ``env``; ``attempts`` tries per task.

    ``setup_retries``: how often an attempt whose box failed before the agent started is set up again
    whatever it cost (``harbor_bridge.never_started``); one that failed quickly, like a dropped download, gets a few
    more (``harbor_bridge.set_up_again``). 0: never. Nothing was measured yet, so no attempt the model made is ever repeated.

    ``load_url``: the model server's address as this machine reaches it (``base_url`` is the one the boxes use).
    While the attempts run, its own load numbers (``serve.load``) go to the job as ``server`` events.

    ``secrets_env``: variables Harbor gets on top of this process's environment (a key from OpenTrain's key
    store, e.g. ``ANTHROPIC_API_KEY`` for pi on Claude); never logged, and set only for this run.

    ``work`` holds the materialized tasks and Harbor's job folder; trajectories stay there for training.
    ``timeout`` defaults to the time the job can take (``job_timeout``). When it runs out, the trials that
    finished are kept and the rest are missing (ungraded), instead of the whole job failing. ``per_trial``
    defaults to the longest agent + verifier caps among this run's copies of the tasks, which is what the job
    timeout and the container reaper go by.
    """
    if env not in ENVIRONMENTS:
        raise HarborError(f"unknown environment {env!r}; one of {', '.join(ENVIRONMENTS)}")
    if not shutil.which("uvx"):
        raise HarborError("uv is not installed (https://docs.astral.sh/uv/): OpenTrain runs Harbor through uvx")
    if env == "docker" and (problem := docker_problem()):
        raise HarborError(problem)
    if env == "docker":
        from opentrain.evals.machine import containers
        from opentrain.kernel.progress import say as tell

        concurrent, why = containers(max(1, min(concurrent, len(folders) * attempts or 1)))
        tell(why)
        concurrent = docker_concurrency(concurrent)
    job = f"ot-{uuid.uuid4().hex[:8]}"
    tasks_root = work / job / "tasks"
    tasks_root.mkdir(parents=True, exist_ok=True)
    names = {}
    for f in folders:
        names[materialize(Path(f), tasks_root).name] = Path(f).name
    if per_trial is None:  # the copies' caps: eval_agent_seconds may have raised the agent's above the default
        per_trial = max((phase_seconds(tasks_root / n, "agent") + phase_seconds(tasks_root / n, "verifier")
                         for n in names), default=PER_TRIAL_SECONDS)
    args = ["run", "-p", str(tasks_root), "-a", agent, "-e", env, "-o", str(work / job), "--job-name", "trials",
            "-k", str(attempts), "-n", str(concurrent), "-q"]
    if env != "docker":
        # a cloud sandbox can lose an exec's stream (12 Dec, Modal: 11 of 64 attempts): that trial starts over once.
        # Never a model's own timeout or a test failure. A box that never came up is tried again everywhere
        # (``setup_retries``).
        args += ["--max-retries", "1", "--retry-include", "ConflictError"]
    if model:
        args += ["-m", model]
    if base_url:
        args += ["--base-url", base_url, "--api-format", "openai_chat_completions"]
    if api_key_env:
        args += ["--api-key-name", api_key_env]
    kwargs = dict(agent_kwargs or {})
    if instructions:  # a prompt version's text: Harbor renders it in front of each task's instruction
        kwargs["prompt_template_path"] = str(prompt_template(instructions, work / job))
    if agent == "pi":  # the pi the training format was recorded from, so attempts and training match
        from opentrain.recipes.scaffolds import get

        kwargs.setdefault("version", get("pi").profile["version"])
        kwargs.setdefault("thinking", "off")  # the student is trained without thinking; scored the same way
        # Tinker encodes the actual context limit in its PEFT model id. Pi's
        # custom-endpoint default can exceed it, preventing timely compaction.
        context = re.search(r":peft:(\d+)(?::|$)", model or "")
        if context:
            kwargs.setdefault("context_window", context.group(1))
    for k, v in kwargs.items():
        args += ["--ak", f"{k}={v}"]
    from opentrain.kernel.progress import event

    task_names = list(names)
    agent_cap = max((phase_seconds(tasks_root / n, "agent") for n in names), default=900.0)
    event({"event": "begin", "tasks": task_names, "n": attempts, "sealed": sealed, "agent_seconds": agent_cap,
           "concurrent": concurrent, **({"measures": "tasks"} if agent in CONTROLS else {})})
    limit = timeout if timeout is not None else job_timeout(len(folders) * attempts, concurrent, per_trial)
    from opentrain.serve.load import Watch

    watch = Watch(load_url, api_key_env, lambda f: event({"event": "server", **f}))
    try:
        with watch:
            code, log = _execute(_harbor(*args, env=env), work, limit, sealed=sealed, say=say, trials_dir=work / job / "trials",
                                 extra_secret=os.environ.get(api_key_env or "", ""),
                                 secrets_env={**(secrets_env or {}), SETUP_RETRIES: str(max(0, setup_retries))},
                                 per_trial=per_trial + OVERDUE_GRACE if env == "docker" else None,
                                 agent_seconds=agent_cap if env == "docker" and agent == "pi" else None,
                                 on_event=watch.saw)
    except BaseException:
        from opentrain.kernel.progress import cancelled

        # The last END event may still have been in a pipe when cancellation
        # arrived. Finalized verifier files preserve those completed outcomes.
        for trial in read_job(work / job / "trials", names):
            event({"event": "end", "id": trial.trial_id or trial.task_id, "task": trial.task_id,
                   "at": time.time(), "reward": trial.reward, "error_type": trial.error_type, "reconcile": True,
                   **_sizes(trial)})
        event({"event": "settled", "cancelled": cancelled()})
        raise
    finally:
        if env == "docker":
            cleanup_job_networks(work / job / "trials")
    trials = read_job(work / job / "trials", names)
    # Reconcile from finalized files as well: missed hooks never hide completed evidence, and what only the
    # files show (an endpoint's refusal in pi's session) corrects what the live hook reported
    for trial in trials:
        event({"event": "end", "id": trial.trial_id or trial.task_id, "task": trial.task_id,
               "at": time.time(), "reward": trial.reward, "error_type": trial.error_type, "reconcile": True,
               **_sizes(trial)})
    event({"event": "settled"})
    if code != 0 and not trials:
        raise HarborError(f"harbor exited {code}: {log[-800:] if not sealed else 'sealed execution failed'}")
    return Run(trials=trials, job_dir=work / job / "trials", log=log)



def _sizes(trial: Trial) -> dict[str, Any]:
    """A finished trial's content-free sizes for its progress row: tokens in and out, seconds."""
    return {k: v for k, v in (("tokens_in", trial.tokens_in), ("tokens_out", trial.tokens_out),
                              ("seconds", trial.seconds)) if v is not None}


def prompt_template(instructions: str, folder: Path) -> Path:
    """A Harbor prompt template (Jinja) that puts ``instructions`` before the task. pi has no system-prompt
    option through Harbor, so a prompt version's text reaches it in the first user turn instead."""
    safe = instructions.replace("{% endraw %}", "{ % endraw % }")
    path = folder / "prompt.j2"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("{% raw %}" + safe.strip() + "{% endraw %}\n\n{{ instruction }}\n")
    return path


def _clean(text: str) -> str:
    return "\n".join(ln for ln in text.splitlines() if "SyntaxWarning" not in ln and "Option(" not in ln)


@dataclass
class Proof:
    reference: bool | None
    noop: bool | None
    detail: str = ""

    @property
    def ok(self) -> bool:
        return self.reference is True and self.noop is False


def prove(folders: list[Path], *, env: str = "docker", work: Path, concurrent: int = 4,
          sealed: bool = False) -> dict[str, Proof]:
    """In the container: the reference must pass (oracle) and doing nothing must fail (nop)."""
    ref = run(folders, agent="oracle", env=env, work=work, concurrent=concurrent, sealed=sealed).by_task()
    nop = run(folders, agent="nop", env=env, work=work, concurrent=concurrent, sealed=sealed).by_task()
    out = {}
    for f in folders:
        tid = Path(f).name
        r, n = (ref.get(tid) or [None])[0], (nop.get(tid) or [None])[0]
        detail = "; ".join(x for x in ((r and r.error) or "", (n and n.error) or "") if x)
        out[tid] = Proof(reference=r.passed if r and r.graded else None,
                         noop=n.passed if n and n.graded else None,
                         detail=re.sub(r"\s+", " ", detail)[:300])
    return out


def _execute(command: list[str], work: Path, limit: float, *, sealed: bool = False, say=None, extra_secret: str = "",
             trials_dir: Path | None = None, per_trial: float | None = None,
             agent_seconds: float | None = None, secrets_env: dict[str, str] | None = None,
             on_event: Any = None) -> tuple[int, str]:
    """Drain both pipes continuously; use lifecycle hooks, never log keywords, for stages. ``on_event``: called
    with each signed lifecycle record as it arrives (the server-load watch starts at the first agent-start)."""
    from opentrain.kernel.progress import check, event
    from opentrain.kernel.progress import say as report

    report = say or report
    command = _stream_command(command)
    event_secret = secrets.token_hex(32)
    proc = subprocess.Popen(command, env={**os.environ, **(secrets_env or {}), "OPENTRAIN_EVENT_SECRET": event_secret}, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                            errors="replace", cwd=str(work), start_new_session=True)
    lines: queue.Queue = queue.Queue(maxsize=512)
    readers = []
    def pump(pipe):
        try:
            for line in iter(pipe.readline, ""):
                lines.put(line[:16384])
        finally:
            pipe.close()
            lines.put(None)
    for pipe in (proc.stdout, proc.stderr):
        reader = threading.Thread(target=pump, args=(pipe,), daemon=True)
        reader.start()
        readers.append(reader)
    tail: list[str] = []
    start, beat, closed = time.monotonic(), 0.0, 0
    watch = AgentWatch(trials_dir, sealed=sealed) if trials_dir is not None else None
    looked = 0.0
    swept = time.monotonic()
    agents_stopped: set[str] = set()
    timed_out = False
    sensitive_values = [v for k, v in os.environ.items() if any(x in k.upper() for x in ("KEY", "TOKEN", "SECRET", "PASSWORD")) and len(v) > 5]
    if extra_secret:
        sensitive_values.append(extra_secret)
    sensitive_values += [v for v in (secrets_env or {}).values() if v and len(v) > 5]  # not a flag like "1"
    try:
        while closed < 2 or proc.poll() is None:
            check()
            if time.monotonic() - start > limit:
                timed_out = True
                break
            if time.monotonic() - beat > 5:
                event({"event": "heartbeat"})
                beat = time.monotonic()
            if per_trial and trials_dir is not None and time.monotonic() - swept > 20:
                swept = time.monotonic()
                if agent_seconds:
                    for name in stop_overdue_agents(trials_dir.parent, agent_seconds, agents_stopped):
                        note = f"harbor: stopped the agent in {name}: over its {int(agent_seconds)}s limit; its tests run next"
                        report(note)
                        tail.append(note)
                for name in stop_overdue_containers(trials_dir.parent, per_trial):
                    note = f"harbor: stopped {name}: over its {int(per_trial)}s limit (agent + tests + setup)"
                    report(note)
                    tail.append(note)
            if watch is not None and time.monotonic() - looked > 1.5:
                looked = time.monotonic()
                for activity in watch.poll(sensitive_values):
                    event(activity)
            try:
                line = lines.get(timeout=0.1)
            except queue.Empty:
                continue
            if line is None:
                closed += 1
                continue
            if line.startswith("OPENTRAIN_EVENT "):
                try:
                    envelope = json.loads(line[len("OPENTRAIN_EVENT "):])
                    payload = envelope["payload"]
                    expected = hmac.new(event_secret.encode(), payload.encode(), hashlib.sha256).hexdigest()
                    if hmac.compare_digest(envelope["signature"], expected):
                        record = json.loads(payload)
                        if watch is not None:
                            watch.track(record)
                        record.pop("name", None)
                        event(record)
                        if on_event is not None:
                            on_event(record)
                except (KeyError, ValueError, TypeError):
                    pass
                continue
            if sealed:
                continue  # no arbitrary evaluator output crosses the held-out boundary
            line = _clean(line).strip()
            for secret in sensitive_values:
                line = line.replace(secret, "[redacted]")
            line = re.sub(r"(?i)(authorization[:=]\s*(?:bearer\s+)?|bearer\s+)\S+", r"\1[redacted]", line)
            if line:
                tail.append(line)
                tail[:] = tail[-200:]
                report(line)
    finally:
        # Kill the session group even if its leader already exited: a cancelled
        # uvx/Harbor may have left local child processes behind.
        try:
            _os.killpg(proc.pid, signal.SIGTERM)
        except ProcessLookupError:
            pass
        try:
            proc.wait(timeout=3)
        except subprocess.TimeoutExpired:
            _os.killpg(proc.pid, signal.SIGKILL)
            proc.wait()
        # Continue draining so bounded queues cannot strand reader threads.
        deadline = time.monotonic() + 2
        while any(r.is_alive() for r in readers) and time.monotonic() < deadline:
            try:
                lines.get(timeout=0.1)
            except queue.Empty:
                pass
        for reader in readers:
            reader.join(timeout=0.1)
        if trials_dir is not None:  # what Harbor did not get to tear down (a cancel, the time cap) goes now
            left = stop_job_containers(trials_dir.parent)
            if left:
                report(f"harbor: removed {len(left)} task container(s) still running after it stopped")
    if timed_out:
        note = f"harbor: stopped after {int(limit)}s; keeping completed trials"
        report(note)
        tail.append(note)
    return (-1 if timed_out else proc.returncode), "\n".join(tail)


class AgentWatch:
    """What each running attempt is doing, read live from the agent's own stream.

    Harbor mounts ``trials/<trial>/agent`` into the container and pi tees its JSONL event stream to
    ``pi.txt`` line by line, so the host can follow it while the attempt runs. Only a short, redacted
    summary leaves here: the tool, a target (a command's first line, a file path) and a step count.
    For sealed runs the target is dropped: the tool name and count say nothing about the task.
    """

    def __init__(self, trials: Path, *, sealed: bool) -> None:
        self.trials, self.sealed = trials, sealed
        self.live: dict[str, dict[str, Any]] = {}  # trial dir name -> {id, task, stage, offset, steps, last}

    def track(self, record: dict[str, Any]) -> None:
        name = record.get("name")
        if not isinstance(name, str) or "/" in name or name.startswith("."):
            return
        state = self.live.setdefault(name, {"id": record.get("id"), "task": record.get("task"), "offset": 0, "steps": 0, "last": None})
        state["stage"] = record.get("event")
        if record.get("event") in ("end", "cancel", "setup-again"):
            self.live.pop(name, None)

    def poll(self, secrets_: list[str] = ()) -> list[dict[str, Any]]:
        out = []
        for name, st in list(self.live.items()):
            summary = self._read(name, st, secrets_)
            if summary and summary != st["last"]:
                st["last"] = summary
                out.append({"event": "activity", "id": st["id"], "task": st["task"], "at": time.time(), **summary})
        return out

    def _read(self, name: str, st: dict[str, Any], secrets_: list[str]) -> dict[str, Any] | None:
        agent = self.trials / name / "agent"
        if st.get("stage") in ("start", "environment-start"):
            # Between the container starting and the agent's first step Harbor installs the agent.
            setup = agent / "setup"
            return {"tool": "setup"} if setup.is_dir() and any(setup.iterdir()) else None
        path = agent / "pi.txt"
        try:
            with path.open("rb") as f:
                f.seek(st["offset"])
                chunk = f.read(1 << 20)
        except OSError:
            return None
        end = chunk.rfind(b"\n")
        if end < 0:
            return st["last"]
        st["offset"] += end + 1
        summary = st["last"]
        for raw in jsonl.lines(chunk[:end].decode("utf-8", "replace")):
            try:
                e = json.loads(raw)
            except ValueError:
                continue
            kind = e.get("type")
            if kind == "tool_execution_start":
                st["steps"] += 1
                summary = {"tool": str(e.get("toolName") or "tool")[:32], "detail": None if self.sealed else _target(e, secrets_), "steps": st["steps"]}
            elif kind == "message_start" and (e.get("message") or {}).get("role") == "assistant":
                summary = {"tool": "thinking", "detail": None, "steps": st["steps"]}
            elif kind in ("agent_end", "agent_settled"):
                summary = {"tool": "done", "detail": None, "steps": st["steps"]}
        return summary


def _target(e: dict[str, Any], secrets_: list[str]) -> str | None:
    """The one thing a tool call is about, short: a command's first line, or a file path inside /app."""
    args = e.get("args") if isinstance(e.get("args"), dict) else {}
    raw = args.get("command") or args.get("path") or args.get("file_path") or args.get("pattern")
    if not isinstance(raw, str) or not raw.strip():
        return None
    text = raw.strip().splitlines()[0].replace("/app/", "").replace(" /app", " .")
    for secret in secrets_:
        text = text.replace(secret, "[redacted]")
    text = re.sub(r"(?i)(authorization[:=]\s*(?:bearer\s+)?|bearer\s+|api[_-]?key[=:]\s*)\S+", r"\1[redacted]", text)
    return text[:90]


def _stream_command(command: list[str]) -> list[str]:
    # CLI setup stays in Harbor's pinned environment; no Harbor dependency leaks
    # into OpenTrain's own Python process.
    at = command.index("harbor")
    return [*command[:at], "python", str(Path(__file__).with_name("harbor_bridge.py")), *command[at + 1:]]
