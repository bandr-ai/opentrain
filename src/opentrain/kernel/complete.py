"""One completion from any model OpenTrain can reach: what evals, labelling and the playground use.

A *target* is either

- an engine model ref, ``provider/model`` (``anthropic/claude-opus-5-6``, ``claude-code/haiku``,
  ``openrouter/qwen/qwen3-8b``): the same providers the agent runs on, or
- a model version from the registry, ``v3`` (or ``version:v3``): its OpenAI-compatible endpoint
  (Tinker, Modal, Fireworks, a local vLLM/MLX server); weights made outside OpenTrain become one with
  ``registry.resolve_outside``, or
- ``tinker/<base model>``: an untrained base model on Tinker's OpenAI-compatible endpoint, or
- ``modal/<hugging face id>`` or ``runpod/<hugging face id>`` (``modal/Qwen/Qwen3-4B-Instruct-2507``): an
  open base model served on the user's own Modal or RunPod account, so any open model can be
  measured before training it, or
- ``local/<hugging face id>``: the same on this machine, while an eval asks it (``serve.local.scoring``).

Calls are synchronous and meant for worker threads (jobs). Claude Code runs ``claude -p`` with no
tools and none of the user's settings, so it only answers.
"""

from __future__ import annotations

import asyncio
import json
import os
import re
import shutil
import subprocess
import time
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from opentrain import jsonl

VERSION = re.compile(r"^(?:version:)?(v\d+)$")


class CompletionError(RuntimeError):
    pass


class Timeout(CompletionError):
    """The request got no answer in time: one is bad luck, several in a row are a server that stopped answering."""


@dataclass
class Completion:
    text: str
    seconds: float
    cost: float = 0.0
    input_tokens: int = 0
    output_tokens: int = 0
    billing: str = "api"


def is_version(target: str) -> bool:
    return bool(VERSION.match(target or ""))


def complete(target: str, messages: list[dict[str, str]], *, state: Path | None = None, max_tokens: int = 2048,
             timeout: float = 300.0, thinking: bool | None = None, ready_timeout: float | None = None,
             probe: bool = True, sampling: dict[str, Any] | None = None) -> Completion:
    """``ready_timeout``: how long to wait for a model server we host to start (None: as long as a cold
    start of a big model can take). ``messages`` is plain chat (system/user/assistant with string content). ``thinking``: for an open
    reasoning model we serve, whether it thinks before answering (None: off, the long-standing default).
    Evals pass the dataset's recorded setting, so the base and a trained version answer the same way.
    ``probe=False``: do not check that a server we host is up first (an eval checks once, with ``prepare``,
    not once per row: a server that hangs would otherwise hold every row for the whole cold-start wait).
    ``sampling``: request fields that replace greedy decoding (temperature 0) for an open model on an OpenAI-compatible
    server (``models.sampling_for``); providers' own APIs decode their own way."""
    m = VERSION.match(target or "")
    t0 = time.time()
    if m:
        if state is None:
            raise CompletionError("a model version needs the project state")
        from opentrain.evals.registry import Registry, RegistryError

        try:
            v = Registry(state).get(m.group(1))
        except RegistryError as exc:
            raise CompletionError(str(exc)) from None
        messages = with_prompt(v.system_prompt, messages)
        if v.is_prompt:  # the wrapped model, asked with the version's prompt in front
            inner = VERSION.match(v.checkpoint)
            if v.checkpoint == "base" or (inner and inner.group(1) == v.version):
                raise CompletionError(f"{v.version} wraps {v.checkpoint!r}, which does not answer chat requests; "
                                      "score it with `eval version`")
            return complete(v.checkpoint, messages, state=state, max_tokens=max_tokens, timeout=timeout,
                            thinking=thinking, ready_timeout=ready_timeout, probe=probe, sampling=sampling)
        return _version(state, m.group(1), messages, max_tokens, timeout, t0, thinking, probe, sampling)
    if "/" not in (target or ""):
        raise CompletionError(f"{target!r} is not a model: use provider/model (e.g. claude-code/haiku) or a version (v3)")
    provider = target.split("/", 1)[0]
    if provider == "claude-code":
        return _claude_code(target.split("/", 1)[1], messages, timeout, t0)
    if provider == "tinker":  # an untrained base model on Tinker's OpenAI-compatible endpoint
        from opentrain.recipes.backends import tinker

        ep = tinker.base_endpoint(target.split("/", 1)[1], state)
        return _openai(ep, target, messages, max_tokens, timeout, t0, thinking=thinking, sampling=sampling)
    if provider == "local":  # an untrained model on this machine, up while an eval scores it (``serve.local.scoring``)
        from opentrain.serve import local

        try:
            ep = local.base_endpoint(target.split("/", 1)[1], thinking)
        except local.LocalError as exc:
            raise CompletionError(str(exc)) from None
        with local.turn(ep.base_url):
            return _openai(ep, target, messages, max_tokens, timeout, time.time(), thinking=thinking, sampling=sampling)
    if provider in HOSTS:
        return _hosted(provider, target.split("/", 1)[1], messages, max_tokens, timeout, t0, thinking, ready_timeout,
                       probe, state=state, sampling=sampling)
    return _provider(target, messages, max_tokens, t0)


def prepare(target: str, state: Path | None = None, ready_timeout: float | None = None) -> None:
    """Wait once for the server of a model we host (``modal/<id>``, ``runpod/<id>``, a version served there) to
    answer, or raise ``ServerDown``; nothing for any other model. An eval calls this before its rows, then asks
    with ``probe=False``."""
    found = _hosted_endpoint(target, state)
    if found:
        _wait_up(*found, ready_timeout=ready_timeout)


def _hosted_endpoint(target: str, state: Path | None) -> tuple[Any, str, tuple[str, str]] | None:
    """(endpoint, label, (host, base)) for a target served on a GPU account we run; None for any other."""
    m = VERSION.match(target or "")
    if m:
        if state is None:
            return None
        from opentrain.evals.registry import Registry, RegistryError
        from opentrain.serve.serving import ServingError, endpoint_for, project_gpu

        try:
            v = Registry(state).get(m.group(1))
        except RegistryError as exc:
            raise CompletionError(str(exc)) from None
        if v.is_prompt:
            inner = VERSION.match(v.checkpoint)
            if v.checkpoint == "base" or (inner and inner.group(1) == v.version):
                return None
            return _hosted_endpoint(v.checkpoint, state)
        host = next((h for h in HOSTS if v.backend == h or v.checkpoint.startswith(f"{h}://")), None)
        if host is None or v.checkpoint.startswith("fireworks-sampler://"):
            return None
        try:
            # the GPU the rows will ask for (``_version``), so the wait never deploys a server they then move
            return endpoint_for(v, project_gpu(state, v.base_model)), v.version, (host, v.base_model)
        except ServingError as exc:
            raise CompletionError(str(exc)) from None
    host, _, base = (target or "").partition("/")
    if host not in HOSTS or not base:
        return None
    try:
        from opentrain.serve.serving import project_gpu

        return _host(host).endpoint(base, gpu=project_gpu(state, base)), target, (host, base)
    except RuntimeError as exc:
        raise CompletionError(str(exc)) from None


def open_base(target: str, state: Path | None = None) -> str | None:
    """The open model behind ``target`` when it answers on an OpenAI-compatible server OpenTrain or Tinker runs
    (``modal/<id>``, ``runpod/<id>``, ``tinker/<id>``, ``local/<id>``, a version), else None (a provider's own API)."""
    m = VERSION.match(target or "")
    if m:
        if state is None:
            return None
        from opentrain.evals.registry import Registry, RegistryError

        try:
            return Registry(state).get(m.group(1)).base_model or None
        except RegistryError:
            return None
    host, _, base = (target or "").partition("/")
    return base if host in (*HOSTS, "tinker", "local") and base else None


def batch_target(target: str, state: Path | None = None) -> dict[str, Any] | None:
    """How to answer every row of an eval of ``target`` in one batch on Modal (``modal_backend.batch_generate``):
    ``{"base", "adapter", "prompts"}`` for an open model there (``modal/<id>``, a version trained on Modal or
    registered from outside, a prompt version on one of those), else None (the rows go to its server or API one
    by one). ``adapter``: None, ``{"path"}`` on the opentrain volume or ``{"hf": repo}``, with ``rank``.
    ``prompts``: the versions' system prompts, applied in order with ``with_prompt`` as ``complete`` does."""
    m = VERSION.match(target or "")
    if not m:
        host, _, base = (target or "").partition("/")
        return {"base": base, "adapter": None, "prompts": []} if host == "modal" and base else None
    if state is None:
        return None
    from opentrain.evals.registry import Registry, RegistryError

    try:
        v = Registry(state).get(m.group(1))
    except RegistryError:
        return None  # the eval's own path says so
    prompts = [v.system_prompt] if v.system_prompt else []
    if v.is_prompt:
        inner = VERSION.match(v.checkpoint)
        if v.checkpoint == "base" or (inner and inner.group(1) == v.version):
            return None
        found = batch_target(v.checkpoint, state)
        return {**found, "prompts": prompts + found["prompts"]} if found else None
    ck, s = v.checkpoint, v.serving or {}
    if s.get("base_url"):
        return None  # served from an address someone set: ask it there
    rank = int(s.get("lora_rank") or 32)
    if ck.startswith("modal://"):
        adapter: dict[str, Any] | None = {"path": f"/vol/adapters/{ck.removeprefix('modal://')}", "rank": rank}
    elif ck.startswith("modal-volume://") and not v.is_whole:
        adapter = {"path": "/vol/" + ck.removeprefix("modal-volume://").lstrip("/"), "rank": rank}
    elif ck.startswith("hf-lora://"):
        adapter = {"hf": ck.removeprefix("hf-lora://"), "rank": rank}
    elif ck.startswith("hf://"):
        adapter = None  # a whole model: it is the base
    else:
        return None
    return {"base": v.base_model, "adapter": adapter, "prompts": prompts}


def template_kwargs(base: str, thinking: bool | None) -> dict[str, Any]:
    """``models.chat_template_kwargs``, imported lazily (``evals.datasets`` uses it from here)."""
    from opentrain.recipes.models import chat_template_kwargs

    return chat_template_kwargs(base, thinking)


def thinking_mismatch(state: Path, target: str, thinking: bool | None) -> str | None:
    """Why ``target`` must not be scored with ``thinking`` (a dataset's setting): a trained version recorded
    another one (``serving["thinking"]``), so the score would not be of the model as it was trained and as it
    is served. None when they agree, the model does not think, or the version recorded none."""
    m = VERSION.match(target or "")
    if not m:
        return None
    from opentrain.evals.registry import Registry, RegistryError
    from opentrain.recipes.models import describe_thinking, thinking_for

    try:
        v = Registry(state).served(Registry(state).get(m.group(1)))
    except RegistryError:
        return None
    if "thinking" not in (v.serving or {}):
        return None
    had, now = thinking_for(v.base_model, v.serving["thinking"]), thinking_for(v.base_model, thinking)
    if had is None or had == now:
        return None
    return (f"{target} was trained with thinking {describe_thinking(v.base_model, had)} and is served that way; the "
            f"dataset now answers with thinking {describe_thinking(v.base_model, now)}. Scoring it so would not "
            "measure the model it is: set the dataset's inference.thinking back, or train a version with this setting")


def check_target(target: str, state: Path | None = None) -> None:
    """Refuse, before a job starts, a model name ``complete`` can never answer with, saying what to pass instead.
    (An eval with such a name used to start, fail every row and say only "unknown provider".)"""
    t = (target or "").strip()
    m = VERSION.match(t)
    if m:
        if state is not None:
            from opentrain.evals.registry import Registry, RegistryError

            try:
                Registry(state).get(m.group(1))
            except RegistryError as exc:
                raise CompletionError(str(exc)) from None
        return
    if "://" in t or t.startswith("/") or "/adapters/" in t:
        raise CompletionError(f"{t!r} is where weights are stored, not a model to ask: a trained adapter is asked "
                              "through its version (v3, as `eval version` and `ship versions` name it). Weights made "
                              "outside OpenTrain (a Hugging Face model or LoRA adapter, an adapter on the opentrain "
                              "Modal volume) become a version with `ship register` (source=, base_model=)")
    if "/" not in t:
        raise CompletionError(f"{t!r} is not a model: use provider/model (e.g. modal/<org>/<model>) or a version (v3)")
    provider = t.split("/", 1)[0]
    if provider[:1].isupper() or provider in ("meta-llama", "mistralai", "deepseek-ai", "openai-community"):
        # a Hugging Face id (Qwen/..., meta-llama/...): no provider is named like that
        hosts = " or ".join(f"{h}/{t}" for h in (*HOSTS, "local"))
        raise CompletionError(f"{t!r} names a model but not where it runs: an open model you serve is {hosts}; a "
                              "trained one is its version (v3)")


def with_prompt(prompt: str | None, messages: list[dict[str, str]]) -> list[dict[str, str]]:
    """``messages`` with a version's prompt in front of the system text. The caller's own system text (a
    dataset's system prompt, a client's) stays after it: a prompt version adds to what the caller asks."""
    if not prompt:
        return messages
    rest = [m for m in messages if m["role"] != "system"]
    own = "\n\n".join(m["content"] for m in messages if m["role"] == "system" and m["content"])
    return [{"role": "system", "content": prompt + (f"\n\n{own}" if own else "")}, *rest]


def _version(state: Path, version: str, messages, max_tokens, timeout, t0, thinking: bool | None = None,
             probe: bool = True, sampling: dict[str, Any] | None = None) -> Completion:
    from opentrain.evals.registry import Registry, RegistryError
    from opentrain.serve import local
    from opentrain.serve.serving import ServingError, endpoint_for, project_gpu

    try:
        v = Registry(state).get(version)
    except RegistryError as exc:
        raise CompletionError(str(exc)) from None
    if v.checkpoint.startswith("fireworks-sampler://"):
        return _fireworks(v, messages, max_tokens, timeout, t0)
    if thinking is None:  # asked outside an eval: the setting the version was trained and scored with
        from opentrain.recipes.models import version_thinking

        thinking = version_thinking(v)
    try:
        ep = local.version_endpoint(state, v.version) or endpoint_for(v, project_gpu(state, v.base_model))
    except ServingError as exc:
        raise CompletionError(str(exc)) from None
    if v.backend == "local":
        run = (v.serving or {}).get("local") or {}  # the server `model run` started
        with local.turn(ep.base_url, mlx=run.get("runtime") == "mlx" and run.get("base_url") == ep.base_url):
            return _openai(ep, version, messages, max_tokens, timeout, time.time(), thinking=thinking, probe=probe,
                           sampling=sampling)
    host = next((h for h in HOSTS if v.backend == h or v.checkpoint.startswith(f"{h}://")), None)
    return _openai(ep, version, messages, max_tokens, timeout, t0, host=(host, v.base_model) if host else None,
                   thinking=thinking, probe=probe, sampling=sampling)


def _fireworks(v, messages, max_tokens, timeout, t0) -> Completion:
    """A version trained on Fireworks serverless: answered from its sampler snapshot."""
    from opentrain.recipes.backends import fireworks

    try:
        text, p, c, cost = fireworks.sample(v.checkpoint, v.base_model, messages, max_tokens=max_tokens,
                                            timeout=timeout)
    except fireworks.FireworksError as exc:
        raise CompletionError(str(exc)) from None
    return Completion(text=THINK.sub("", text), seconds=time.time() - t0, cost=cost, input_tokens=p,
                      output_tokens=c)


HOSTS = ("modal", "runpod")
"""GPU clouds OpenTrain serves open models on itself: ``<host>/<hugging face id>`` targets and versions
trained there. Each module has ``endpoint``, ``wait_ready`` and ``answering``."""


def _host(name: str):
    if name == "modal":
        from opentrain.recipes.backends import modal_backend

        return modal_backend
    from opentrain.recipes.backends import runpod_backend

    return runpod_backend


def _hosted(host: str, base: str, messages, max_tokens, timeout, t0, thinking: bool | None = None,
            ready_timeout: float | None = None, probe: bool = True, state: Path | None = None,
            sampling: dict[str, Any] | None = None) -> Completion:
    """``modal/<id>`` or ``runpod/<id>``: an open model served on your own GPU account (started on first use),
    on the GPU the project's Trainfile names (``serve gpu``), else wherever its server already runs."""
    from opentrain.serve.serving import project_gpu

    try:
        ep = _host(host).endpoint(base, gpu=project_gpu(state, base))
    except RuntimeError as exc:
        raise CompletionError(str(exc)) from None
    return _openai(ep, f"{host}/{base}", messages, max_tokens, timeout, t0, host=(host, base), thinking=thinking,
                   ready_timeout=ready_timeout, probe=probe, sampling=sampling)


THINK = re.compile(r"^\s*<think>.*?</think>\s*", re.S)
THINK_OPEN = re.compile(r"^\s*(?:<think>)?.*?</think>\s*", re.S)
"""Open models we serve (Qwen3/3.5) may get ``<think>`` from their chat template, so their text starts
inside the reasoning; only for them is a lone closing tag the end of it."""


def _openai(ep, label: str, messages, max_tokens, timeout, t0, host: tuple[str, str] | None = None,
            thinking: bool | None = None, ready_timeout: float | None = None, probe: bool = True,
            sampling: dict[str, Any] | None = None) -> Completion:
    headers = {"Content-Type": "application/json"}
    if ep.api_key_env:
        key = os.environ.get(ep.api_key_env)
        if not key:
            raise CompletionError(f"{label} is served by an endpoint that needs {ep.api_key_env}; connect it in Settings or set {ep.api_key_env}")
        headers["Authorization"] = f"Bearer {key}"
    body = {"model": ep.model, "messages": messages, "max_tokens": max_tokens, **(sampling or {"temperature": 0})}
    mod = _host(host[0]) if host else None
    if host:
        if probe:
            _wait_up(ep, label, host, ready_timeout=ready_timeout)
        else:
            _check_down(ep)
        t0 = time.time()  # the answer's time, not the cold start's
        kw = template_kwargs(host[1], thinking)
        if kw:
            body["chat_template_kwargs"] = kw
    from opentrain import USER_AGENT

    req = urllib.request.Request(f"{ep.base_url}/chat/completions", data=json.dumps(body).encode(),
                                 headers={"User-Agent": USER_AGENT, **headers})
    cost_of = None
    try:
        if host:
            with mod.answering(host[1]) as cost_of_answer:
                out = _rollout_safe(req, timeout)
                cost_of = cost_of_answer()
        else:
            with urllib.request.urlopen(req, timeout=timeout) as r:  # noqa: S310
                out = json.loads(r.read().decode())
    except Exception as exc:  # noqa: BLE001 - urllib raises several unrelated types
        if isinstance(exc, TimeoutError) or isinstance(getattr(exc, "reason", None), TimeoutError):
            raise Timeout(f"{label} did not answer within {timeout:.0f}s") from None
        raise CompletionError(f"{label} did not answer: {exc}") from None
    u = out.get("usage") or {}
    text = (out.get("choices") or [{}])[0].get("message", {}).get("content") or ""
    return Completion(text=(THINK_OPEN if host else THINK).sub("", text), seconds=time.time() - t0, cost=cost_of or 0.0,
                      input_tokens=u.get("prompt_tokens", 0) or 0, output_tokens=u.get("completion_tokens", 0) or 0,
                      billing=f"{host[0]}-gpu" if host else "api")


def _check_down(ep) -> None:
    down = _down.get(ep.base_url)
    if down and time.time() - down[0] < DOWN_SECONDS:  # it just failed to start: do not wait again
        raise ServerDown(down[1])


def _wait_up(ep, label: str, host: tuple[str, str], ready_timeout: float | None = None) -> None:
    """Wait for a scaled-to-zero server we host to answer (it starts on the first request), or raise."""
    _check_down(ep)
    try:
        _host(host[0]).wait_ready(ep, **({"timeout": ready_timeout} if ready_timeout else {}))
    except RuntimeError as exc:
        why = f"{label}'s server did not start: {exc}"
        if ready_timeout and "did not come up" in str(exc):
            # a short look (eval try) ran out of time while the server was still starting: that is not a
            # dead server, and marking it down would fail the next eval at once
            raise CompletionError(f"{label}'s server is still starting (a cold start; this look waited "
                                  f"{int(ready_timeout)}s): {exc}") from None
        _down[ep.base_url] = (time.time(), why)
        raise ServerDown(why) from None
    _down.pop(ep.base_url, None)


ROLLOUT_SECONDS = 240

DOWN_SECONDS = 600
_down: dict[str, tuple[float, str]] = {}
"""Endpoints that just failed to start -> (when, why). Every other request to one fails at once with the same
reason for ten minutes, instead of each waiting out its own cold-start timeout (on 2026-12-08 an eval of 95
rows took 25 minutes per 4 rows this way, against a server that had crashed)."""


class ServerDown(CompletionError):
    """The model's server is not running and did not start: no row can be answered."""


_rollout_until: dict[str, float] = {}  # endpoint -> when its current rollout window ends


def _rollout_safe(req, timeout: float) -> dict:
    """POST to an endpoint on the user's GPU account. While a new adapter rolls out, a request can
    reach a container that does not have it yet (404) or one that is starting (502/503): wait and
    retry instead of scoring that row as a wrong answer. The window is shared by every request to
    the endpoint, so an endpoint that is simply wrong fails every row within minutes, not each."""
    import urllib.error

    key = getattr(req, "full_url", "") or str(id(req))
    while True:
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:  # noqa: S310
                out = json.loads(r.read().decode())
            _rollout_until.pop(key, None)
            return out
        except urllib.error.HTTPError as exc:
            if exc.code not in (404, 502, 503):
                raise
            end = _rollout_until.setdefault(key, time.time() + ROLLOUT_SECONDS)
            if time.time() > end:
                raise
            time.sleep(10)


def _flatten(messages: list[dict[str, str]]) -> tuple[str, str]:
    system = "\n\n".join(m["content"] for m in messages if m["role"] == "system")
    turns = [m for m in messages if m["role"] != "system"]
    if len(turns) == 1:
        return system, turns[0]["content"]
    convo = "\n\n".join(f"<{m['role']}>\n{m['content']}\n</{m['role']}>" for m in turns)
    return system, f"Continue this conversation as the assistant. Reply with the next assistant turn only.\n\n{convo}"


def _claude_code(model: str, messages, timeout, t0) -> Completion:
    exe = shutil.which("claude")
    if not exe:
        raise CompletionError("Claude Code is not installed")
    system, prompt = _flatten(messages)
    argv = [exe, "-p", "--output-format", "stream-json", "--verbose", "--tools", "", "--strict-mcp-config", "--setting-sources", "",
            "--system-prompt", system or "You are a helpful assistant. Answer directly."]
    if model not in ("default", ""):
        argv += ["--model", model]
    try:
        p = subprocess.run(argv, input=prompt, capture_output=True, text=True, timeout=timeout,
                           cwd=os.path.expanduser("~"))
    except subprocess.TimeoutExpired:
        raise Timeout(f"claude did not answer within {timeout:.0f}s") from None
    out: dict[str, Any] = {}
    billing = "api"
    for line in jsonl.lines(p.stdout):
        try:
            ev = json.loads(line)
        except ValueError:
            continue
        if ev.get("type") == "system" and ev.get("subtype") == "init":
            billing = "plan" if ev.get("apiKeySource") == "none" else "api"
        elif ev.get("type") == "result":
            out = ev
    if not out:
        raise CompletionError(f"claude failed (exit {p.returncode}): {(p.stderr or p.stdout)[-400:]}")
    if out.get("is_error"):
        raise CompletionError(f"claude: {out.get('result') or out.get('subtype')}")
    u = out.get("usage") or {}
    # Under a subscription the reported cost is notional: nothing is billed, so nothing is counted in the spend.
    cost = float(out.get("total_cost_usd") or 0.0) if billing == "api" else 0.0
    return Completion(text=out.get("result") or "", seconds=time.time() - t0, cost=cost,
                      input_tokens=(u.get("input_tokens") or 0) + (u.get("cache_read_input_tokens") or 0),
                      output_tokens=u.get("output_tokens") or 0, billing=billing)


def _provider(ref: str, messages, max_tokens, t0) -> Completion:
    from opentrain.kernel import llm
    from opentrain.kernel.engines import ProviderMissing, get, model_info

    try:
        provider = get(ref)
    except ProviderMissing as exc:
        raise CompletionError(str(exc)) from None
    system = "\n\n".join(m["content"] for m in messages if m["role"] == "system")
    msgs = [{"role": m["role"], "content": [{"type": "text", "text": m["content"]}]}
            for m in messages if m["role"] != "system"]
    req = llm.Request(model=ref.split("/", 1)[1], system=system, messages=msgs, max_tokens=max_tokens,
                      tool_choice="none")

    async def go() -> tuple[str, Any, str | None]:
        text, usage, err = "", llm.Usage(), None
        async for ev in provider.stream(req):
            if isinstance(ev, llm.Delta):
                text += ev.text
            elif isinstance(ev, llm.Usage):
                usage = ev
            elif isinstance(ev, llm.Finish) and ev.reason == "error":
                err = ev.error or "error"
        return text, usage, err

    try:
        text, usage, err = asyncio.run(go())
    except llm.ProviderError as exc:
        raise CompletionError(str(exc)) from None
    if err:
        raise CompletionError(err)
    cost = usage.cost if usage.cost is not None else model_info(ref).price(usage)
    return Completion(text=text, seconds=time.time() - t0, cost=cost or 0.0, input_tokens=usage.input,
                      output_tokens=usage.output)
