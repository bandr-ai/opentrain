"""How a designed recipe runs here: which of its settings reach the trainer, which do not and where they would, and
whether the model trains on the chat's trainer at all.

The recipe is designed from the evidence, whatever OpenTrain runs today (``agents/recipe.md``); this is the
training side reading it. It never refuses a recipe: it says what will happen, so the person and the agent see it
before a run, not in a run's log after. Every answer comes from what the loops declare (``frameworks``: each
framework's methods and the recipe options it applies, built-in or researched) and from ``support`` (whether the
model trains on the trainer).

Two lists for the agent, neither ranked: ``constraints`` (each way the run would differ from the design: the
model, the method, a setting) and ``options`` (every action that solves some of them, with which ones, and whether
it has run here). Several may be needed together (another trainer for the model and a framework for a setting);
which, and in what order, is the agent's call. ``summary`` is for the person: one to three short sentences, only
when the run would differ from the design.
"""

from __future__ import annotations

from typing import Any

from opentrain.kernel.plugs import RECIPE_OPTIONS

CORE = ("learning_rate", "epochs", "lora_rank", "batch_size", "max_tokens")
"""What every built-in training run takes as its own arguments."""
NAMES = {"lr": "learning_rate", "learning_rate": "learning_rate", "epochs": "epochs", "num_epochs": "epochs",
         "num_train_epochs": "epochs", "lora_rank": "lora_rank", "rank": "lora_rank", "lora_r": "lora_rank",
         "r": "lora_rank", "batch_size": "batch_size", "batch": "batch_size", "global_batch_size": "batch_size",
         "max_tokens": "max_tokens", "max_context": "max_tokens", "max_context_tokens": "max_tokens",
         "max_length": "max_tokens", "max_len": "max_tokens", "max_seq_len": "max_tokens",
         "max_seq_length": "max_tokens", "context_length": "max_tokens", "lora_target": "lora_target",
         "lora_targets": "lora_target", "target_modules": "lora_target", "lora_target_modules": "lora_target"}
"""A setting's usual names, each to the one training reads: a recipe written in a paper's words still applies."""
INTS = ("epochs", "lora_rank", "batch_size", "max_tokens")



def canon(key: str) -> str:
    return NAMES.get(str(key).strip().lower(), str(key).strip())


def number(key: str, value: Any) -> int | float | None:
    """A core setting's value as the trainer takes it, or None when it is not a number ("default", "small")."""
    if isinstance(value, bool):
        return None
    try:
        x = float(value)
    except (TypeError, ValueError):
        return None
    return int(x) if key in INTS and x == int(x) else (x if key not in INTS else None)


def _sampling(method: str) -> tuple[str, ...]:
    from opentrain.recipes.defaults import OPD_LOOP, SAMPLING

    return (*SAMPLING.get(method, {}), "grader",
            *(("teacher", *OPD_LOOP, "rollouts_from") if method == "opd" else ()))


def fit(training: dict[str, Any], base_model: str, trainer: str, *, kind: str = "dataset", framework: str = "",
        look: bool = True) -> dict[str, Any]:
    """``training`` ({method, settings}) on ``base_model`` with ``trainer`` (and ``framework``, else the
    trainer's own loop). ``kind``: ``coding`` for `run train` on the coding set (its run takes the core settings),
    anything else for `run dataset`."""
    from opentrain.recipes import frameworks as F
    from opentrain.recipes.frameworks import specs
    from opentrain.recipes.support import support

    method = str(training.get("method") or "sft")
    settings = dict(training.get("settings") or {})
    out: dict[str, Any] = {"method": method, "trainer": trainer, "applied": {}, "not_applied": []}
    if method in ("custom",):
        out.update(model=None, said="A custom recipe runs its own script (`run command`): OpenTrain passes nothing "
                                    "to it, so its settings are the script's.", ok=True)
        return out
    sup = support(base_model, trainer, method if method != "prompt" else "sft", look=look)
    out["model"] = {**sup.public(), "said": sup.said()}
    named = next((str(v).strip().lower() for k, v in settings.items()
                  if str(k).lower() == "framework" and isinstance(v, str) and v.strip()), "")
    settings = {k: v for k, v in settings.items() if str(k).lower() != "framework"}  # the choice, not a setting
    fw = framework or named or _default(trainer, method)
    try:
        cap = F.capabilities(fw, trainer)
    except ValueError:
        cap = None
    runs = bool(cap) and method in (cap.methods if cap else ())
    applies = set(cap.options.get(method, ())) if runs else set()
    researched = specs.for_model(base_model, method)
    for key, value in settings.items():
        k = canon(key)
        if k in CORE:
            if number(k, value) is None:
                out["not_applied"].append({"setting": key, "value": value, "why": "not a number: leave it out to "
                                           "use OpenTrain's default"})
            else:
                out["applied"][k] = number(k, value)
            continue
        if k in _sampling(method) and method != "sft":
            if kind == "coding":
                out["not_applied"].append({"setting": key, "value": value, "why": "the coding run (`run train`) "
                                           "takes the core settings; sampling settings belong to `run sample`"})
            else:
                out["applied"][k] = value
            continue
        if k in applies and k == "lora_target":  # applied as the loop takes it: a list stays a list, or is refused
            got, why = F.lora_target_fit(value, fw)
            if why:
                out["not_applied"].append({"setting": key, "value": value, "why": why})
            else:
                out["applied"][k] = got
            continue
        if k in applies:
            from opentrain.recipes.backends.runtime import tuning_problem

            if why := tuning_problem(k, value):
                out["not_applied"].append({"setting": key, "value": value, "why": why})
            else:
                out["applied"][k] = value
            continue
        where = [f"{c.framework}@{c.trainer}" for c in F.everywhere()
                 if method in c.methods and k in c.options.get(method, ()) and (c.trainer, c.framework) != (trainer, fw)
                 and (c.framework not in specs.names() or any(s.name == c.framework for s in researched))]
        why = (f"{fw}@{trainer} does not apply it" if k in RECIPE_OPTIONS or where else
               "no training loop here applies it under this name")
        if applies:  # the names this loop does read, so a setting written in another library's words can be renamed
            why += f"; {fw}@{trainer} reads: {', '.join(sorted(applies | set(CORE)))}"
        out["not_applied"].append({"setting": key, "value": value, "why": why, **({"where": where} if where else {})})
    out["framework"] = fw
    if not runs:
        out["method_note"] = (f"{fw}@{trainer} does not run {method}; it runs on: "
                              + (", ".join(F.where(method)) or "none yet"))
    out["researched"] = [{"name": s.name, "smoke": bool(s.smoke)} for s in researched]
    out["ok"] = sup.status == "ready" and runs and not out["not_applied"]
    out["constraints"] = constraints(out)
    out["options"] = [] if out["ok"] else options(out, base_model, trainer, method, sup)
    out["summary"] = summary(out, base_model)
    out["said"] = out["summary"]
    out["next"] = ("Train as designed." if out["ok"] else
                   "The constraints and options are not ranked. Choose the options that solve the constraints this "
                   "run depends on, several together if needed, in the order you judge; leave out what it does not "
                   "depend on. Tell the person in a line what you chose.")
    return out


def _default(trainer: str, method: str) -> str:
    """The framework a job that names none trains on (``frameworks.DEFAULT``, Unsloth on Modal) when it runs the
    method, else the trainer's own loop: what `run dataset` will use, so the check reads that loop's settings."""
    from opentrain.recipes import frameworks as F

    pick = F.DEFAULT.get(trainer)
    try:
        cap = F.capabilities(pick, trainer) if pick else None
    except ValueError:
        cap = None
    return pick if cap and method in cap.methods else F.NATIVE.get(trainer, "own")


def constraints(f: dict[str, Any]) -> list[dict[str, str]]:
    """Each way the run would differ from the design, with why: ``model``, ``method``, ``setting:<name>``."""
    out = []
    m = f.get("model") or {}
    if m.get("status") == "route":
        out.append({"id": "model", "what": f"the model does not train on {f['trainer']} as it is",
                    "why": "; ".join(m.get("why") or [])})
    elif m.get("status") == "check":
        out.append({"id": "model", "what": "nothing here has trained this model yet",
                    "why": "; ".join(m.get("why") or [])})
    if f.get("method_note"):
        out.append({"id": "method", "what": f"{f['method']} does not run on {f['framework']}@{f['trainer']}",
                    "why": f["method_note"]})
    for x in f["not_applied"]:
        out.append({"id": f"setting:{x['setting']}", "what": f"{x['setting']} is not applied", "why": x["why"]})
    return out


def _native_solves(trainer: str, method: str, lost: list[str]) -> tuple[bool, list[str]]:
    """Whether ``trainer``'s own loop runs ``method``, and which of the ``lost`` settings it applies."""
    from opentrain.recipes import frameworks as F

    try:
        cap = F.capabilities(F.NATIVE.get(trainer, "own"), trainer)
    except ValueError:
        cap = None
    if not cap or method not in cap.methods:
        return False, []
    return True, [k for k in lost if canon(k) in cap.options.get(method, ())]


def options(f: dict[str, Any], base_model: str, trainer: str, method: str, sup: Any) -> list[dict[str, Any]]:
    """Every action that solves some of the constraints: ``action`` (what), ``do`` (the call), ``solves`` (the
    constraint ids), ``proved`` when it has run here. Not ranked."""
    from opentrain.recipes.frameworks import specs

    ids = {c["id"] for c in f["constraints"]}
    lost = [x["setting"] for x in f["not_applied"] if not str(x["why"]).startswith("not a number")]
    model_c = ["model"] if "model" in ids else []
    out: list[dict[str, Any]] = []
    for r in sup.routes if sup.status == "route" else []:
        if r["how"] == "custom":
            out.append({"action": "train it with a custom recipe: its own script, run as it is (`run command`)",
                        "do": "method=custom", "solves": model_c})
        if r["how"] == "trainer":
            runs, sets = _native_solves(r["trainer"], method, lost)
            out.append({"action": f"switch the trainer to {r['trainer']}" + (f" (as {r['id']})" if r["id"] != base_model
                                                                               else ""),
                        "do": f"recipe trainer trainer={r['trainer']} base_model={r['id']}",
                        "solves": model_c + (["method"] if runs and "method" in ids else [])
                        + [f"setting:{k}" for k in sets]})
    for sp in specs.for_model(base_model, method):
        sets = [k for k in lost if canon(k) in sp.applies or k in sp.applies]
        out.append({"action": f"train with the researched framework {sp.name} ({sp.gpus} x {sp.gpu})",
                    "do": f"extra.framework={sp.name}", "solves": model_c + ["method"] * ("method" in ids)
                    + [f"setting:{k}" for k in sets], **({"proved": True} if sp.smoke else {})})
    seen = {o["do"] for o in out}
    for x in f["not_applied"]:
        for w in x.get("where", []):
            name, on = w.split("@")
            do = f"extra.framework={name}" + ("" if on == trainer else f" on trainer {on}")
            if do in seen:
                next(o for o in out if o["do"] == do)["solves"].append(f"setting:{x['setting']}")
                continue
            seen.add(do)
            out.append({"action": f"train with framework {name} on {on}", "do": do,
                        "solves": [f"setting:{x['setting']}"]})
    if f.get("method_note"):
        from opentrain.recipes import frameworks as F

        for w in F.where(method):
            name, on = w.split("@")
            if (do := f"extra.framework={name}" + ("" if on == trainer else f" on trainer {on}")) not in seen:
                seen.add(do)
                out.append({"action": f"train {method} with {name} on {on}", "do": do, "solves": ["method"]})
    researchable = model_c if sup.status == "route" and {"how": "custom"} not in sup.routes else []
    if researchable or lost:
        out.append({"action": f"research a framework for {base_model}" + (f" with {', '.join(lost)}" if lost else ""),
                    "do": "recipe framework", "solves": researchable + [f"setting:{k}" for k in lost]})
    if "model" in ids and sup.status == "check":
        out.append({"action": "a smoke run (a few steps) on a model nothing here has trained",
                    "do": "run train smoke=true", "solves": ["model"]})
    if lost:
        out.append({"action": f"train without {', '.join(lost)}", "do": "train as is",
                    "solves": [f"setting:{k}" for k in lost]})
    for x in f["not_applied"]:
        if str(x["why"]).startswith("not a number"):
            out.append({"action": f"give {x['setting']} a number, or leave it out for OpenTrain's choice",
                        "do": "recipe design", "solves": [f"setting:{x['setting']}"]})
    for o in out:
        o["solves"] = list(dict.fromkeys(o["solves"]))
    return out


def summary(f: dict[str, Any], base_model: str) -> str:
    """For the person, one to three short sentences: what differs from the design and that there is a way. Empty
    when the run is as designed."""
    if f.get("ok"):
        return ""
    c = f["constraints"]
    parts = []
    m = next((x for x in c if x["id"] == "model"), None)
    if m and (f.get("model") or {}).get("status") == "route":
        parts.append(f"{base_model.rsplit('/', 1)[-1]} does not train on {f['trainer']} as it is.")
    elif m:
        parts.append(f"Nothing here has trained {base_model.rsplit('/', 1)[-1]} yet.")
    if any(x["id"] == "method" for x in c):
        parts.append(f"{f['method']} does not run on {f['trainer']}'s own loop.")
    sets = [x["id"].split(":", 1)[1] for x in c if x["id"].startswith("setting:")]
    if sets:
        parts.append(f"{len(sets)} setting{'s' * (len(sets) > 1)} ({', '.join(sets[:3])}"
                     f"{', …' if len(sets) > 3 else ''}) {'are' if len(sets) > 1 else 'is'} not applied here.")
    head = " ".join(parts[:2])
    n = len(f.get("options") or [])
    return f"{head} There {'are' if n != 1 else 'is'} {n} way{'s' * (n != 1)} forward; the agent picks and says which." if n else head
