"""How a designed recipe runs here: which of its settings reach the trainer, which do not and where they would, and
whether the model trains on the chat's trainer at all.

The recipe is designed from the evidence, whatever OpenTrain runs today (``agents/recipe.md``); this is the
training side reading it. It never refuses a recipe: it says what will happen, so the person and the agent see it
before a run, not in a run's log after. Every answer comes from what the loops declare (``frameworks``: each
framework's methods and the recipe options it applies, built-in or researched) and from ``support`` (whether the
model trains on the trainer). A setting no loop applies is named with the next step: train where it applies, or
research a way to run it (`recipe framework`), or leave it out.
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
    from opentrain.recipes.defaults import SAMPLING

    return (*SAMPLING.get(method, {}), "grader", *(("teacher",) if method == "opd" else ()))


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
    fw = framework or F.NATIVE.get(trainer, "own")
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
        if k in applies:
            out["applied"][k] = value
            continue
        where = [f"{c.framework}@{c.trainer}" for c in F.everywhere()
                 if method in c.methods and k in c.options.get(method, ()) and (c.trainer, c.framework) != (trainer, fw)
                 and (c.framework not in specs.names() or any(s.name == c.framework for s in researched))]
        why = (f"{fw}@{trainer} does not apply it" if k in RECIPE_OPTIONS or where else
               "no training loop here applies it yet")
        out["not_applied"].append({"setting": key, "value": value, "why": why, **({"where": where} if where else {})})
    out["framework"] = fw
    if not runs:
        out["method_note"] = (f"{fw}@{trainer} does not run {method}; it runs on: "
                              + (", ".join(F.where(method)) or "none yet"))
    out["researched"] = [{"name": s.name, "smoke": bool(s.smoke)} for s in researched]
    out["ok"] = sup.status == "ready" and runs and not out["not_applied"]
    out["said"] = said(out)
    out["next"] = next_step(out, base_model)
    return out


def said(f: dict[str, Any]) -> str:
    """The fit in plain words, for the page and the agent."""
    if f.get("model") is None:
        return f.get("said") or ""
    parts = []
    m = f["model"]
    if m.get("status") != "ready":
        parts.append(m["said"])
    if f.get("method_note"):
        parts.append(f["method_note"] + ".")
    if f["not_applied"]:
        parts.append("Not applied on this trainer: " + "; ".join(
            f"{x['setting']} ({x['why']}" + (f"; applies on {', '.join(x['where'])}" if x.get("where") else "") + ")"
            for x in f["not_applied"]) + ".")
    if not parts:
        return f"Runs as designed on {f['trainer']}: every setting applies."
    return " ".join(parts)


def next_step(f: dict[str, Any], base_model: str) -> str:
    """What training does about it, in one line: the route the model trains by, a framework that applies the
    settings, or one to research. Always a way forward."""
    m = f.get("model") or {}
    if f.get("ok"):
        return "Train as designed."
    if m.get("status") == "route" and (r := (m.get("routes") or [{}])[0]):
        if r.get("how") == "framework":
            return (f"Train with the researched framework {r['name']} (`extra.framework={r['name']}`)"
                    + ("." if r.get("proved") else "; nothing has run it yet, so a smoke run is the cheap first look."))
        if r.get("how") == "trainer":
            return (f"Switch the chat's trainer: `recipe trainer trainer={r['trainer']} base_model={r['id']}`, then "
                    "train as designed.")
        return (f"`recipe framework` researches how to train {base_model} (the model card, its repo, the frameworks "
                "that support it) and files a framework to run it; then a smoke run with it.")
    if f.get("researched"):
        r = f["researched"][0]
        return (f"Train with the researched framework {r['name']} (`extra.framework={r['name']}`)"
                + ("." if r["smoke"] else "; nothing has run it yet, so a smoke run is the cheap first look."))
    lost = [x for x in f["not_applied"] if not x.get("where") and not str(x.get("why", "")).startswith("not a number")]
    where = sorted({w for x in f["not_applied"] for w in x.get("where", [])})
    if where:
        return f"Train with framework {where[0].split('@')[0]} (`extra.framework=...`) where these apply."
    if lost:
        return (f"`recipe framework` researches a way to train {base_model} with "
                f"{', '.join(x['setting'] for x in lost)} and files it; meanwhile the run trains without them.")
    if m.get("status") == "check":
        return "Nothing here has trained this model yet: a smoke run (`run train smoke=true`) is the cheap first look."
    return "Give the settings that are words a number (or leave them out for OpenTrain's choice)."
