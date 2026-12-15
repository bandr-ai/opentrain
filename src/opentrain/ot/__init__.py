"""The tools the agent sees: a fixed set of post-training verbs, the same in every chat, engine and turn.

Each verb is one tool with an ``action``. An action runs one of OpenTrain's typed operations (the internal
tools in ``kernel/tools``), with that operation's own arguments, validation, permission check and budget:
the verb only chooses which. So the whole surface the model sees is this table, and nothing about what a
call is allowed to do changes with it.

Why verbs and not one tool per operation: 91 tools cost about 14k tokens before the first message, and
the model picked among overlapping names (three ways to start a paid job, two to score, two to ship). A
list that changed when a skill loaded broke the prompt cache and hid tools a playbook named. A dozen verbs
that never change fix all three.

A call is recorded under the operation it ran (``{"tool": {"name": "tasks_mine", ...}}``), so the app,
the plan and the guards read the same records as before; the model's own history keeps the verb it called.
"""

from __future__ import annotations

import re
from typing import Any

from opentrain.kernel.tool import Tool, ToolError

# verb -> (what it is for, {action: internal tool}). The first action is the default where a verb keeps the
# name of the operation it replaces (status, traces, jobs, gpus): an old call still means the same thing.
VERBS: dict[str, tuple[str, dict[str, str]]] = {
    # ---------------------------------------------------------------- talking to the person, the plan, pages
    "ask": ("Ask the person, only when they alone can answer. `question`: one question with options and your "
            "recommendation; `approve`: a step that costs money, sends data out or changes what is live, with its "
            "price; `key`: one API key through a secure field",
            {"question": "question", "approve": "propose", "key": "key_request"}),
    "plan": ("This chat's plan: one step per paid or long job, each with its estimate and decision rule; approved "
             "once by the person, then every approved step runs without asking again",
             {"set": "plan_set", "show": "plan_show"}),
    "artifact": ("Pages beside the chat that lead the work (read skill artifact-design before your first make)",
                 {"make": "artifact_make", "list": "artifacts", "show": "artifact_show"}),
    # ---------------------------------------------------------------- the post-training loop
    "status": ("Where this project and chat stand: the Trainfile policy, budget left, what is live, versions, "
               "running jobs. `init` writes a Trainfile; `goal` records this chat's goal in the person's words; "
               "`report` records a problem with OpenTrain itself for the people who fix it",
               {"show": "status", "init": "init", "goal": "goal_set", "report": "problem_report"}),
    "research": ("Search papers, Hugging Face, GitHub and the web (also for an error you have not seen); `paper` "
                 "reads one paper cheaply; `page` reads a model card, dataset card or README; `engine`: what web "
                 "search uses, and turns the local SearXNG on or off when the person asks",
                 {"search": "research_search", "paper": "paper_read", "page": "page_read",
                  "engine": "web_search_engine"}),
    "data": ("Datasets: find the best public data for a use case (`search`, `peek` on Hugging Face and Kaggle), "
             "bring data in (`import`; `public_traces` for public coding-agent runs), read and shape it, say how "
             "answers are graded, label with a teacher, and show the data card",
             {"search": "dataset_search", "peek": "dataset_peek", "import": "dataset_import",
              "public_traces": "coding_data_import", "list": "datasets", "show": "dataset_show",
              "add": "dataset_add", "edit": "dataset_edit", "label": "dataset_label", "grade": "dataset_grade",
              "card": "data_card"}),
    "traces": ("The person's own coding-agent logs on this machine (Claude Code, Codex, Cursor, ...): find and "
               "import them, score them as training examples, and name what goes wrong (moments, themes)",
               {"list": "traces", "scan": "traces_scan", "import": "traces_import", "score": "traces_score",
                "show": "trace_show", "moments": "moments", "themes": "themes", "themes_set": "themes_set",
                "themes_choose": "themes_choose"}),
    "tasks": ("Verified coding tasks, each with a check that runs the repo's tests: mined from sessions and "
              "commits or generated from covered code, proved by controls, solved by a teacher, the newest sealed",
              {"mine": "tasks_mine", "from_history": "tasks_from_history", "generate": "tasks_generate",
               "prove": "tasks_prove", "pick": "tasks_pick", "list": "tasks_list", "show": "task_show", "add": "task_add",
               "lint": "tasks_lint", "rewrite": "tasks_rewrite", "repo_env": "repo_env",
               "attempt": "attempt_show", "teach": "tasks_teach"}),
    "recipe": ("This run's recipe: what the model trains on, how, and how to tell it worked. `design`: before the "
               "first training run, a subagent finds datasets and what papers measured, compares that with the "
               "recipes that already exist, and writes one recipe with its sources; `show`, `export` (to share, no data); `set`: "
               "write or change the data and training recipe by hand; `defaults`: the tested defaults and price for "
               "a dataset; `estimate`: what training on the current data costs; `students`, `backends`, "
               "`trainer`: which model trains where and which GPU serves it",
               {"design": "recipe_design", "show": "recipe_show", "export": "recipe_export", "set": "recipe_set",
                "defaults": "dataset_recipe", "estimate": "train_estimate", "trainer": "trainer_set",
                "backends": "backends", "students": "students", "library": "recipe_library",
                "file": "recipe_file"}),
    "run": ("Run a recipe step as a job (returns at once; you are woken when it ends). `ladder`: try a "
            "dataset's recipes cheapest first (prompt, GEPA, SFT, then RL) and stop at the first good enough; "
            "`dataset`: train on a dataset with one method; `build` then `train`: the coding training set and its "
            "run; `sample`: attempts on training tasks; `rl`: Hack Hour rounds of RL on Qwen's own attempts; `prompt`: a version that is a model plus a system prompt; "
            "`command`: your own script or someone's eval harness, tracked like any run",
            {"ladder": "dataset_ladder", "dataset": "dataset_train", "build": "data_build", "train": "job_start",
             "sample": "sample_run", "rl": "rl_run", "prompt": "prompt_version", "command": "job_command"}),
    "jobs": ("Jobs: list, one job's state (with every number a training run reports, recommended charts and "
             "warnings), its log (cleaned, the crash and its known fix first), wait, stop; `charts`: choose which "
             "of a run's charts the person sees on Live and Metrics, each with why",
             {"list": "jobs", "status": "job_status", "logs": "job_logs", "wait": "job_wait", "stop": "job_stop",
              "charts": "job_charts"}),
    "eval": ("Measure. `dataset`: a model or version on a dataset's sealed rows; `version`: the evaluator on "
             "sealed coding tasks; `results`: past evals; `compare`: the before/after page; `try`: one prompt; "
             "`personal`: the person's own eval; `doctor`: why the latest run went the way it did",
             {"dataset": "dataset_eval", "version": "eval_request", "results": "evals",
              "compare": "eval_comparison", "try": "model_try", "personal": "personal_eval",
              "doctor": "run_doctor"}),
    "ship": ("Ship through the gate, which decides: `propose` a scored coding version, `promote` one trained on "
             "a dataset; `versions`, `register` (weights trained outside OpenTrain as a version), `use` (what "
             "serving answers with), `export` (open formats; with version, its adapter), `history` (past runs, spend, gate decisions)",
             {"propose": "version_propose", "promote": "dataset_promote", "versions": "versions",
              "register": "version_register", "use": "version_use", "export": "export", "history": "record_query"}),
    "gpus": ("What OpenTrain runs on a GPU now and what it bills; stop it (`stop`), deploy a stopped server "
             "again (`serve`, with the person's go-ahead), restart this OpenTrain server (`restart`)",
             {"list": "gpus", "stop": "gpu_stop", "serve": "serving_start", "restart": "server_restart"}),
}

DEFAULTS = {"status": "show", "traces": "list", "jobs": "list", "gpus": "list"}

INTERNAL: frozenset[str] = frozenset(t for _, acts in VERBS.values() for t in acts.values()) - set(VERBS)
"""Operations reached only through a verb: registered (the API and tests call them by name), never listed."""


def _first_sentence(text: str) -> str:
    m = re.match(r"(.+?[.:;])(\s|$)", " ".join(text.split()))
    return (m.group(1) if m else text)[:220].rstrip(".:;")


def _args(t: Tool) -> str:
    props = t.schema.get("properties", {})
    req = set(t.schema.get("required", []))
    return ", ".join(f"{k}*" if k in req else k for k in props)


def _merge(inner: dict[str, Tool]) -> dict[str, Any]:
    """One object schema for every action: ``action`` plus each action's arguments. A name two actions share
    keeps the first one's shape; when their descriptions differ, it says what it means for each action, * marking
    the ones that require it (each action still checks its own arguments)."""
    props: dict[str, Any] = {}
    users: dict[str, list[tuple[str, str]]] = {}
    for action, t in inner.items():
        if "action" in t.schema.get("properties", {}):  # it would replace the verb's own list of actions
            raise ValueError(f"{t.name} takes `action`: rename it, a verb's `action` names the operation")
        req = set(t.schema.get("required", []))
        for k, v in t.schema.get("properties", {}).items():
            users.setdefault(k, []).append((action + ("*" if k in req else ""), speak(v.get("description", ""))))
            if k not in props:
                props[k] = _spoken(v)
            elif props[k].get("type") != v.get("type"):
                props[k] = {k2: v2 for k2, v2 in props[k].items() if k2 not in ("type", "enum", "items")}
    for k, used in users.items():
        if len(used) > 1 and len({d for _, d in used}) > 1:
            said = [f"{a}: {d}" for a, d in used if d]
            bare = [a for a, d in used if not d]
            text = "; ".join(said) + (f"; also {', '.join(bare)}" if bare else "")
            props[k] = {**props[k], "description": text}
    return props


def _spoken(schema: Any) -> Any:
    """A schema with its descriptions in the verbs the model calls."""
    if isinstance(schema, dict):
        return {k: speak(v) if k == "description" and isinstance(v, str) else _spoken(v) for k, v in schema.items()}
    if isinstance(schema, list):
        return [_spoken(x) for x in schema]
    return schema


def build_verb(verb: str, about: str, inner: dict[str, Tool]) -> Tool:
    default = DEFAULTS.get(verb)
    lines = [f"{about}.", "", "Actions (* = required; each action takes only its own arguments):"]
    for action, t in inner.items():
        lines.append(f"- {action}: {speak(_first_sentence(t.description))}. Args: {_args(t) or 'none'}")
    props = {"action": {"type": "string", "enum": list(inner),
                        "description": "which action" + (f" (default {default})" if default else "")},
             **_merge(inner)}
    schema = {"type": "object", "properties": props, "required": [] if default else ["action"],
              "additionalProperties": False}

    async def execute(ctx: Any, **args: Any) -> Any:
        """A verb called directly (the API, a test, a colliding name): run the action's tool, with its checks."""
        from opentrain.kernel.tool import run

        _, inner_args = resolve(verb, args, inner)
        return await run(inner[_action_of(verb, args, inner)], ctx, inner_args)

    return Tool(verb, "\n".join(lines), schema, execute, permission=lambda a: [], group="general", actions=inner)


def _action_of(verb: str, args: dict[str, Any], inner: dict[str, Tool]) -> str:
    action = args.get("action") or DEFAULTS.get(verb)
    if action not in inner:
        given = f"`{action}`" if action else "no action"
        hint = ""
        owners = [v for v, (_, acts) in VERBS.items() if v != verb and action in acts]
        best = _closest(action, args, inner, by_name=not owners, fit_at_least=2 if owners else 1)
        if owners and not best:  # the wrong verb (`eval build` for `run build`)
            hint = f" `{action}` is an action of {', '.join(owners)}: call that verb with action {action}."
        elif best:
            props = {k: v for k, v in ((inner[best].schema or {}).get("properties") or {}).items() if k != "action"}
            need = set((inner[best].schema or {}).get("required") or [])
            sig = ", ".join(f"{k}{'*' if k in need else ''}" for k in props)
            hint = f" Closest: {{\"action\": \"{best}\"{', ...' if props else ''}}} with {sig or 'no arguments'}."
        raise ToolError(f"{verb}: {given} is not one of its actions: {', '.join(inner)}.{hint} Call {verb} with "
                        f"action set to one of them and that action's own arguments; the same call again fails "
                        f"the same way.")
    return action


def _closest(action: Any, args: dict[str, Any], inner: dict[str, Tool], by_name: bool = True,
             fit_at_least: int = 1) -> str | None:
    """The action a wrong call most likely meant: the one taking most of its arguments, else (``by_name``) the
    nearest name."""
    import difflib

    given = {k for k in args if k != "action"}
    if given:
        fit = {a: len(given & set((t.schema or {}).get("properties") or {})) for a, t in inner.items()}
        best = max(fit, key=fit.get)
        if fit[best] >= fit_at_least:  # one shared argument does not outweigh an action of that name elsewhere
            return best
    if not by_name:
        return None
    near = difflib.get_close_matches(str(action or ""), list(inner), n=1, cutoff=0.5)
    return near[0] if near else None


def resolve(verb: str, args: dict[str, Any], inner: dict[str, Tool]) -> tuple[str, dict[str, Any]]:
    """(the internal tool's name, its arguments) for a verb call. Arguments another action of the verb takes
    are refused with the ones this action takes, so a mixed-up call says how to fix itself."""
    action = _action_of(verb, args, inner)
    t = inner[action]
    rest = {k: v for k, v in args.items() if k != "action" and v is not None}
    own = t.schema.get("properties", {})
    stray = [k for k in rest if k not in own]
    if stray:
        raise ToolError(f"{verb} {action} does not take {', '.join(stray)}; it takes {_args(t) or 'no arguments'} "
                        "(* = required).")
    return t.name, rest


def operation(reg: Any, name: str, args: dict[str, Any]) -> tuple[str, dict[str, Any]]:
    """The operation a call runs, as the records name it: a verb call -> (internal tool, its arguments); any
    other call, or a verb call that cannot run, stays as it is."""
    t = reg.tools.get(name)
    if t is None or t.actions is None:
        return name, args
    try:
        return resolve(name, args, t.actions)
    except ToolError:
        return name, args


def register(reg: Any) -> None:
    """Add the verbs to a registry that already holds every internal tool."""
    for verb, (about, actions) in VERBS.items():
        inner = {a: reg.tools[name] for a, name in actions.items() if name in reg.tools}
        if inner:
            reg.add(build_verb(verb, about, inner))


def view(t: Tool, agent: Any, perms: Any) -> Tool | None:
    """The verb as this agent sees it: only the actions it may use (None when it may use none)."""
    inner = t.actions
    if inner is None or perms is None:
        return t
    allowed = {a: x for a, x in inner.items() if not perms.hidden(agent, x.name)}
    if not allowed:
        return None
    if len(allowed) == len(inner):
        return t
    return build_verb(t.name, VERBS[t.name][0], allowed)


# ---------------------------------------------------------------- one vocabulary in everything the model reads

SAY: dict[str, str] = {name: f"{verb} {action}" for verb, (_, acts) in VERBS.items() for action, name in acts.items()
                       if name != verb}
"""Each internal operation's name -> how the model calls it (``dataset_recipe`` -> ``recipe defaults``)."""

_LONG = re.compile(r'(?<![\w/.-])(' + "|".join(sorted((n for n in SAY if "_" in n), key=len, reverse=True))
                   + r')(?![\w"])')
_TICKED = re.compile(r"`(" + "|".join(sorted((n for n in SAY if "_" not in n), key=len, reverse=True)) + r")`")


def speak(text: str) -> str:
    """Text the model reads (a playbook, a tool's result or error, a job's reminder) in the verbs it can call:
    ``dataset_recipe`` becomes ``recipe defaults``. One-word names (``datasets``, ``versions``) change only when
    quoted as code, so plain words stay plain; a name that is a whole quoted value or key (an artifact kind
    "data_card", a JSON field) stays as it is."""
    if not text:
        return text
    text = _LONG.sub(_say, text)
    return _TICKED.sub(lambda m: f"`{SAY[m.group(1)]}`", text)


def _say(m: re.Match[str]) -> str:
    """One internal name in verb form, unless it already is one (``tasks repo_env``: the action keeps the name)."""
    said = SAY[m.group(1)]
    verb = said.split(" ", 1)[0]
    return m.group(1) if m.string[:m.start()].endswith(verb + " ") else said
