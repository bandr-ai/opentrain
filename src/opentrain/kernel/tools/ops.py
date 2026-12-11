"""Tools for what OpenTrain itself runs: the GPUs and model servers it started, and the server it runs in.

Each one does the real thing and checks it happened. Stopping a Modal container is not stopping its app
(the app stays deployed and Modal starts another), and an agent cannot restart the server it runs inside
from a shell (stopping the server ends the agent's own turn, and a new one started too early finds the
old one still holding the home), so both have a tool here and the shell refuses the half-measures.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from opentrain.kernel.tool import Tool, ToolContext, ToolError, ToolResult, schema


def _gpus(ctx: ToolContext) -> Any:
    from opentrain.serve.gpus import inventory

    items, notes = inventory()
    return {"items": [i.public() for i in items], "notes": notes,
            "billing": [i.name for i in items if i.billing and i.state != "unknown"]}


def _gpu_stop(ctx: ToolContext, id: str = "", all: bool = False) -> Any:  # noqa: A002 - the tool's own words
    from opentrain.serve.gpus import inventory, stop

    if not id and not all:
        raise ToolError("name what to stop (`id`: an app id, pod id or name from `gpus`) or pass all=true")
    items, notes = inventory()
    targets = [i for i in items if i.kind != "worker" and (
        (all and (i.billing or i.provider in ("modal", "runpod"))) or id in (i.id, i.name))]
    left = []
    if not id:  # `all` is this project's: another project's GPU, or a server it shares, is stopped only by name
        mine = str(ctx.project.state)
        for it in list(targets):
            theirs = [p for p in _projects(it) if p != mine]
            if theirs:
                targets.remove(it)
                left.append({"name": it.name, "id": it.id, "used_by": theirs})
    mine = str(ctx.project.state)
    for it in list(targets):  # even by name: a server another chat's eval is using right now stays up
        busy = _busy(it, mine)
        if busy:
            targets.remove(it)
            left.append({"name": it.name, "id": it.id, "in_use_by_evals": busy})
    if not targets:
        raise ToolError((f"nothing running matches {id!r}" if id else "nothing this project started is running")
                        + (f" ({'; '.join(notes)})" if notes else "")
                        + (f". Left running, because other projects use them: {left}. An eval in another chat that "
                           "is using one right now (in_use_by_evals) keeps it up until that eval ends; otherwise "
                           "stopping one stops it for them too: name it (id) only if the person asked for exactly "
                           "that" if left else ""))
    done = []
    for it in targets:
        ok, msg = stop(it, how="stopped by the agent on the person's request")
        done.append({"name": it.name, "id": it.id, "stopped": ok, "detail": msg})
    after, _ = inventory(providers=tuple({t.provider for t in targets if t.provider in ("modal", "runpod")}) or ("local",))
    still = [i.name for i in after if i.billing and any(i.id == t.id for t in targets)]
    return {"stopped": done, "still_billing": still,
            **({"left_running": left, "left_note": "used by other projects; stopping one stops it for them too, so "
                "name it (id) only if the person asked for exactly that"} if left else {}),
            "note": ("A stopped serving app stays stopped: no job redeploys it until serving_start." if not still else
                     "Some are still up: say so plainly, do not tell the person they are off.")}


def _busy(item: Any, mine: str) -> dict[str, str]:
    """Jobs of other projects using this serving app right now (job id -> project): stopping it would cut them off."""
    if item.kind == "serving" and item.provider == "modal":
        from opentrain.recipes.backends.modal_backend import leases

        return {j: p for j, p in leases(item.name).items() if p != mine}
    return {}


def _projects(item: Any) -> list[str]:
    """The projects (state folders) an item belongs to: the one that started it, or those a server serves."""
    if item.kind == "serving" and item.provider == "modal":
        from opentrain.recipes.backends.modal_backend import users

        return users(item.name)
    return [item.extra["project"]] if item.extra.get("project") else []


WARMUP_SECONDS = 600
"""Held from the budget when a server is deployed: a cold start and the idle minutes before it scales to zero."""


def _serving_start(ctx: ToolContext, base_model: str) -> Any:
    from opentrain.kernel import trainfile
    from opentrain.kernel.budget import BudgetExceeded
    from opentrain.kernel.tools.train import _plan_step, _server
    from opentrain.recipes.backends import modal_backend

    try:
        _plan_step(ctx, "serve")  # a billing server is a paid step: it needs the person's go-ahead like any other
    except ToolError:
        _plan_step(ctx, "eval")  # an approved eval step covers the server it scores on (eval_request redeploys too)
    srv = _server(ctx)
    gpus = modal_backend.serve_gpu(base_model, trainfile.for_chat(ctx.project, ctx.session_id).serve_gpus)
    hold = round(modal_backend.rate(gpus) * WARMUP_SECONDS, 4)
    try:
        rid = srv.ledger.reserve(hold, f"serving {base_model} on Modal (its first start)", srv.run.run_id)
    except BudgetExceeded as exc:
        raise ToolError(f"no budget left to start the server: {exc}") from None
    try:
        ep = modal_backend.serving_start(base_model, gpus)
    except BaseException:
        srv.ledger.release(rid)  # nothing deployed: nothing can bill
        raise
    srv.ledger.settle(rid, hold)  # its first start is counted; jobs that use it hold their own serving time
    modal_backend.used_by(base_model, str(ctx.project.state))
    return {"deployed": base_model, "base_url": ep.base_url, "budget_usd": hold,
            "note": f"Deployed. It starts a container on the first request and bills while one is up; it scales to "
                    f"zero after a few idle minutes. ${hold:.2f} (a cold start and its idle minutes) is counted "
                    "against the budget."}


def _server_restart(ctx: ToolContext, why: str, force: bool = False) -> ToolResult:
    hub = ctx.project.services.get("hub")
    if hub is None or not getattr(hub, "service_mode", False):
        raise ToolError("this server runs in the foreground (`opentrain serve`), so it cannot restart itself: ask "
                        "the person to stop it (Ctrl-C) and start it again where it runs")
    jobs = hub.local_jobs()
    if jobs and not force:
        names = ", ".join(f"{j['id']} ({j.get('kind')}: {j.get('title') or ''})".rstrip(": )") + ")" for j in jobs)
        raise ToolError(f"these jobs run inside the server and would end with it (marked failed): {names}. Wait for "
                        "them to finish, or ask the person and call again with force=true")
    runner = ctx.project.services.get("runner")
    hub.request_restart(why, after=getattr(runner, "tasks", {}).get(ctx.session_id))
    import opentrain

    code = Path(opentrain.__file__).resolve().parent
    return ToolResult(
        f"The server restarts as soon as this turn ends: finish your reply now, in a sentence or two. It comes back on "
        f"the same address within about a minute, running the code in {code}. The person's next message reaches "
        "the new server. Settings in opentrain.json (such as max_containers) apply at the next job without any "
        "restart.", title="restart the server")


# What the shell refuses, and the tool to use instead.
_LONG_GPU = ("a command that runs GPU work and waits for it is killed at the shell's timeout, and killing "
             "`modal run` cancels the remote job (seen as \"failed to respond to cancellation\" and odd compiler "
             "errors that are not the cause). Start it with job_command: it is tracked, keeps running past your turn, "
             "and you are told when it ends.")
_RUN = r"(?:^|[;&|(]\s*|\b(?:nohup|exec|time|uv\s+run|uvx)\s+)(?:\w+=\S*\s+)*"
"""Where a command starts: first in the line or after ``;``, ``&&``, ``|`` (not a word inside ``grep``)."""
_REFUSED = [
    (re.compile(_RUN + r"modal\s+run\b(?![^|;&]*\s(--detach|-d)\b)"), _LONG_GPU),
    (re.compile(_RUN + r"(vllm\s+serve|torchrun|accelerate\s+launch|deepspeed)\b"
                r"|python3?\s+-m\s+(vllm\.entrypoints|sglang\.launch_server)"), _LONG_GPU),
    (re.compile(r"\bmodal\s+container\s+stop\b"),
     "`modal container stop` kills one container but leaves the app deployed, so Modal starts another and it keeps "
     "billing. Use gpu_stop (it stops the app and checks that it stopped)."),
    (re.compile(r"\bopentrain\s+(stop|web|serve)\b|opentrain\.server\b|server\.service\s+import\s+ensure"
                r"|\b(pkill|killall)\b[^|;&]*opentrain"),
     "the OpenTrain server cannot be stopped or started from your shell: you run inside it, so stopping it ends "
     "your turn, and a new server exits at once while the old one still holds the project. Use server_restart."),
]


def refused(command: str) -> str | None:
    """Why the agent's shell refuses ``command`` (None: it does not)."""
    for pattern, why in _REFUSED:
        if pattern.search(command):
            return why
    return None


def tools() -> list[Tool]:
    return [
        Tool("gpus", "What OpenTrain has running on a GPU now (Modal training and serving apps, Modal apps a "
             "job_command started, RunPod pods, local servers), whether each is billing, its price per hour, and "
             "LEFTOVER when its job is over. Ask this before saying anything is off.",
             schema(), _gpus, title=lambda a: "what is running"),
        Tool("gpu_stop", "Stop something OpenTrain runs on a GPU, by `id` or name from `gpus`, or all=true (this "
             "project's only: a server other projects use too is left running unless named). A Modal app is stopped "
             "as a whole (never one container, which Modal replaces) and checked; a stopped serving app stays "
             "stopped until serving_start. Only on the person's request or with their agreement.",
             schema({"id": {"type": "string"}, "all": {"type": "boolean"}}), _gpu_stop,
             title=lambda a: "stop " + (a.get("id") or "everything")),
        Tool("serving_start", "Deploy the Modal server for a base model again after it was stopped. It bills while a "
             "container is up, so it needs an approved plan step of kind `serve` (or an approved proposal), and "
             "its first start is reserved from the budget.",
             schema({"base_model": {"type": "string", "description": "Hugging Face id, e.g. Qwen/Qwen3.5-4B"}},
                    ["base_model"]), _serving_start, title=lambda a: "start the " + a["base_model"] + " server"),
        Tool("server_restart", "Restart the OpenTrain server this chat runs in, e.g. after editing OpenTrain's own "
             "code. It restarts once your turn ends and comes back within a minute on the same address. Refuses while "
             "jobs that run inside the server are going (force=true ends them, with the person's agreement). Never "
             "restart it from the shell.",
             schema({"why": {"type": "string"}, "force": {"type": "boolean"}}, ["why"]), _server_restart,
             title=lambda a: "restart the server"),
    ]
