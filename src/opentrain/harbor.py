"""Harbor: run any agent on our tasks in any environment Harbor supports (Docker, Modal, Daytona, E2B, ...).

OpenTrain's tasks are Harbor tasks (``task.toml``, ``instruction.md``, ``environment/``, ``tests/test.sh``,
``solution/``). This module turns a stored task into a self-contained copy (the repo snapshot added to its
build context, see ``opentrain.envs``), runs Harbor on a set of them, and reads back one result per trial:
the reward from the task's own tests, how long it took, and where the agent's trajectory is.

Harbor needs Python 3.12, so it runs as a subprocess through ``uvx`` at a pinned version: nothing to
install, and OpenTrain itself keeps running on 3.11. Built-in agents used here: ``oracle`` (applies the
reference solution) and ``nop`` (does nothing) prove a task; ``pi`` attempts it against a model endpoint.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import tomllib
import uuid
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

from . import envs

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
    """Harbor's exception class name for the trial (``AgentTimeoutError``, ``ApiRateLimitError``...)."""

    @property
    def passed(self) -> bool:
        return self.reward is not None and self.reward >= 1.0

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
        if not self.error:
            return self.reward is not None
        return self.end_reason() in MODEL_OWN.values() and self.reward is not None

    def example(self, scaffold: str = "pi") -> dict[str, Any] | None:
        """This attempt as a training example in the agent's own format, from Harbor's ATIF trajectory: what
        the model was sent and what it answered, step by step. None without a trajectory."""
        p = self.trial_dir / "agent" / "trajectory.json" if self.trial_dir else None
        if not p or not p.exists():
            return None
        return atif_example(json.loads(p.read_text()), scaffold)

    def trajectory(self) -> Path | None:
        """The agent's own log (pi writes JSON lines; Harbor's ATIF ``trajectory.json`` when present)."""
        if not self.trial_dir:
            return None
        for name in ("agent/trajectory.json", "agent/pi.txt", "agent/pi.jsonl"):
            p = self.trial_dir / name
            if p.exists():
                return p
        found = sorted((self.trial_dir / "agent").glob("*")) if (self.trial_dir / "agent").exists() else []
        return found[0] if found else None


MODEL_OWN = {"AgentTimeoutError": "timed_out", "ContextLengthExceededError": "out_of_tokens",
             "ContextWindowExceededError": "out_of_tokens", "AgentSafetyRefusalError": "refused"}
"""Harbor errors that are the model's own failure: the attempt is graded (and fails)."""
ENDPOINT_FAILED = {"AgentAuthenticationError", "ApiKeyRejectedError", "AuthenticationError", "ModelNotFoundError",
                   "NetworkConnectionError", "MissingModelCredentialError"}
BOX_FAILED = {"EnvironmentStartTimeoutError", "AgentSetupTimeoutError", "SandboxBuildFailedError", "HealthcheckError",
              "ComposeLoadError", "AddTestsDirError", "DownloadVerifierDirError", "VerifierTimeoutError",
              "MemoryLimitExceededError", "HostedQuotaExceededError", "HostedNotApprovedError"}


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


def atif_example(traj: dict[str, Any], scaffold: str = "pi") -> dict[str, Any] | None:
    """An ATIF trajectory (Harbor's agent log) as a chat example in ``scaffold``'s format."""
    from .scaffolds import get

    sc = get(scaffold)
    msgs: list[dict[str, Any]] = [{"role": "system", "content": sc.system()}]
    calls_seen = False
    for step in traj.get("steps") or []:
        src = step.get("source")
        if src == "user":
            msgs.append(sc.user(step.get("message") or ""))
        elif src == "agent":
            calls = [{"id": c.get("tool_call_id") or f"call_{i}", "type": "function",
                      "function": {"name": c.get("function_name"), "arguments": sc.arguments(c.get("arguments") or {})}}
                     for i, c in enumerate(step.get("tool_calls") or [])]
            text = step.get("message") or ""
            if calls:
                calls_seen = True
                msgs.append({"role": "assistant", "content": text, "tool_calls": calls})
                for r in (step.get("observation") or {}).get("results") or []:
                    content = r.get("content")
                    if isinstance(content, list):
                        content = "".join(p.get("text", "") for p in content if isinstance(p, dict))
                    msgs.append({"role": "tool", "tool_call_id": r.get("source_call_id"), "content": content or ""})
            elif text:
                msgs.append({"role": "assistant", "content": text})
    if not calls_seen or msgs[-1]["role"] != "assistant":
        return None  # nothing done, or it stopped mid-step: not something to imitate
    return {"messages": msgs, "tools": sc.tools, "scaffold": sc.name}


def _meta(folder: Path) -> dict[str, Any]:
    return tomllib.loads((folder / "task.toml").read_text()).get("opentrain", {})


def materialize(folder: Path, dest_root: Path) -> Path:
    """A copy of the task that builds anywhere: real Dockerfile, dependency manifests, the repo at its commit."""
    meta = _meta(folder)
    dest = dest_root / folder.name
    if dest.exists():
        shutil.rmtree(dest)
    shutil.copytree(folder, dest, ignore=shutil.ignore_patterns("controls.json", "meta.json"))
    env_dir = dest / "environment"
    if not (env_dir / "repo.tar").exists():
        if not meta.get("repo") or not Path(meta["repo"]).is_dir():
            raise HarborError(f"{folder.name}: its repo {meta.get('repo')!r} is not on this machine")
        start = (folder / meta["start_patch"]).read_text() if meta.get("start_patch") else ""
        envs.write(env_dir, meta["repo"], meta["base_commit"], test_command=meta.get("test_command"),
                   start_patch=start)
    test_sh = dest / "tests" / "test.sh"
    if meta.get("repo") and test_sh.exists():
        test_sh.write_text(_container_test_sh(test_sh.read_text(), meta))
    return dest


def _container_test_sh(text: str, meta: dict[str, Any]) -> str:
    cmd = meta.get("test_command") or ""
    if cmd and cmd in text:
        text = text.replace(cmd, envs.container_command(cmd, meta["repo"]))
    return text


def _harbor(*args: str) -> list[str]:
    return ["uvx", "--quiet", "--python", "3.12", "--from", HARBOR, "harbor", *args]


def _seconds(r: dict[str, Any]) -> float | None:
    a = r.get("agent_execution") or {}
    try:
        return (datetime.fromisoformat(a["finished_at"]) - datetime.fromisoformat(a["started_at"])).total_seconds()
    except (KeyError, TypeError, ValueError):
        return None


def read_job(job_dir: Path, names: dict[str, str] | None = None) -> list[Trial]:
    """One Trial per ``<job>/<trial>/result.json``. ``names`` maps Harbor's task name back to our task id."""
    out = []
    for res in sorted(job_dir.glob("*/result.json")):
        r = json.loads(res.read_text())
        task = r.get("task_name") or res.parent.name
        rewards = (r.get("verifier_result") or {}).get("rewards") or {}
        reward = rewards.get("reward")
        exc = r.get("exception_info") or None
        ar = r.get("agent_result") or {}
        out.append(Trial(
            task_id=(names or {}).get(task, task),
            reward=float(reward) if reward is not None else None,
            seconds=_seconds(r),
            error=(exc.get("exception_message") or exc.get("exception_type") or str(exc))[:400] if exc else None,
            error_type=exc.get("exception_type") if exc else None,
            trial_dir=res.parent,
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


def run(folders: list[Path], *, agent: str = "pi", env: str = "docker", work: Path,
        model: str | None = None, base_url: str | None = None, api_key_env: str | None = None,
        attempts: int = 1, concurrent: int = 4, timeout: float | None = None,
        agent_kwargs: dict[str, str] | None = None, say=None, per_trial: float = PER_TRIAL_SECONDS) -> Run:
    """Run ``agent`` on every task in ``folders`` in ``env``; ``attempts`` tries per task.

    ``work`` holds the materialized tasks and Harbor's job folder; trajectories stay there for training.
    ``timeout`` defaults to the time the job can take (``job_timeout``). When it runs out, the trials that
    finished are kept and the rest are missing (ungraded), instead of the whole job failing.
    """
    if env not in ENVIRONMENTS:
        raise HarborError(f"unknown environment {env!r}; one of {', '.join(ENVIRONMENTS)}")
    if not shutil.which("uvx"):
        raise HarborError("uv is not installed (https://docs.astral.sh/uv/): OpenTrain runs Harbor through uvx")
    if env == "docker" and not shutil.which("docker"):
        raise HarborError("Docker is not installed or not on PATH; install it, or run on Modal (env='modal')")
    job = f"ot-{uuid.uuid4().hex[:8]}"
    tasks_root = work / job / "tasks"
    tasks_root.mkdir(parents=True, exist_ok=True)
    names = {}
    for f in folders:
        names[materialize(Path(f), tasks_root).name] = Path(f).name
    args = ["run", "-p", str(tasks_root), "-a", agent, "-e", env, "-o", str(work / job), "--job-name", "trials",
            "-k", str(attempts), "-n", str(concurrent), "-q"]
    if model:
        args += ["-m", model]
    if base_url:
        args += ["--base-url", base_url, "--api-format", "openai_chat_completions"]
    if api_key_env:
        args += ["--api-key-name", api_key_env]
    kwargs = dict(agent_kwargs or {})
    if agent == "pi":  # the pi the training format was recorded from, so attempts and training match
        from .scaffolds import get

        kwargs.setdefault("version", get("pi").profile["version"])
        kwargs.setdefault("thinking", "off")  # the student is trained without thinking; scored the same way
    for k, v in kwargs.items():
        args += ["--ak", f"{k}={v}"]
    if say:
        say(f"harbor: {agent} on {len(folders)} task(s) x {attempts} in {env}")
    limit = timeout if timeout is not None else job_timeout(len(folders) * attempts, concurrent, per_trial)
    try:
        p = subprocess.run(_harbor(*args), capture_output=True, text=True, timeout=limit, cwd=str(work))
        code, log = p.returncode, _clean(p.stdout + p.stderr)
    except subprocess.TimeoutExpired as exc:  # keep what finished; the rest stay missing, never scored as fails
        out = exc.stdout.decode(errors="replace") if isinstance(exc.stdout, bytes) else (exc.stdout or "")
        code, log = -1, _clean(out) + f"\nharbor: stopped after {int(limit)}s; reading the trials that finished"
        if say:
            say(f"harbor: stopped after {int(limit)}s; keeping the trials that finished")
    trials = read_job(work / job / "trials", names)
    if code != 0 and not trials:
        raise HarborError(f"harbor exited {code}: {log[-800:]}")
    return Run(trials=trials, job_dir=work / job / "trials", log=log)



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


def prove(folders: list[Path], *, env: str = "docker", work: Path, concurrent: int = 4) -> dict[str, Proof]:
    """In the container: the reference must pass (oracle) and doing nothing must fail (nop)."""
    ref = run(folders, agent="oracle", env=env, work=work, concurrent=concurrent).by_task()
    nop = run(folders, agent="nop", env=env, work=work, concurrent=concurrent).by_task()
    out = {}
    for f in folders:
        tid = Path(f).name
        r, n = (ref.get(tid) or [None])[0], (nop.get(tid) or [None])[0]
        detail = "; ".join(x for x in ((r and r.error) or "", (n and n.error) or "") if x)
        out[tid] = Proof(reference=r.passed if r and r.reward is not None else None,
                         noop=n.passed if n and n.reward is not None else None,
                         detail=re.sub(r"\s+", " ", detail)[:300])
    return out
