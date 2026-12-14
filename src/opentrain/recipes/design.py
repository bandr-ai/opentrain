"""One training recipe, designed for a goal: what to train on, how, and how to tell it worked.

The recipe agent writes it after reading what already exists (``library.existing``) and what it found in
datasets, papers and practice. ``check`` refuses a recipe that cannot be acted on or traced: a dataset with
no link, licence or size, a training method with no source, no way to evaluate it. Every choice points to
where it came from, so the recipe can be checked, trained from and published.
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import asdict, dataclass, field
from typing import Any

from opentrain.recipes.defaults import METHODS

CUSTOM = "custom"
"""A method OpenTrain has no built-in for (a speech model, another framework): run with ``run command``."""

MAX_WORDS = 900


class RecipeError(ValueError):
    pass


@dataclass
class Dataset:
    name: str
    url: str
    license: str
    size: str
    """Rows, hours, tokens: as the card states it."""
    use: str
    """What it is for in this recipe: 'train', 'eval', or a short role ('accent coverage', 'hard cases')."""


@dataclass
class Source:
    claim: str
    """What this source backs: 'lr 1e-4 and 2 epochs', 'mixing 30% synthetic data'."""
    url: str
    """A link (https://...), ``library:<id>`` for a saved recipe, or ``run:<name>`` for a past run here."""


@dataclass
class Recipe:
    id: str
    goal: str
    kind: str
    base_model: str
    datasets: list[Dataset]
    data_steps: list[str]
    method: str
    settings: dict[str, Any]
    why: str
    sources: list[Source]
    eval: str
    starts_from: str = ""
    """The existing recipe it reuses (``library:<id>``, ``run:<name>``, a measured run), or empty."""
    alternatives: list[dict[str, str]] = field(default_factory=list)
    """Options looked at and not picked: ``{"option": ..., "why_not": ...}``."""
    gaps: str = ""
    """What could not be confirmed, in a line."""
    how: str = ""
    """For a custom method: how it is run (framework, script, hardware)."""

    def public(self) -> dict[str, Any]:
        d = asdict(self)
        d["training"] = {"method": self.method, "settings": self.settings, "why": self.why}
        return d


def _text(v: Any, name: str, cap: int = 400, required: bool = True) -> str:
    s = " ".join(str(v or "").split())
    if required and not s:
        raise RecipeError(f"{name} is missing")
    if len(s) > cap:  # refused, not cut: a sentence cut short says something it did not mean
        raise RecipeError(f"{name} is too long ({len(s)} characters): say it in under {cap}")
    return s


def _link(v: Any, name: str) -> str:
    s = _text(v, name, 300)
    if not re.match(r"(https?://|library:|run:|measured:)", s):
        raise RecipeError(f"{name} is a link (https://...), library:<id>, run:<name> or measured:<note>")
    return s


def recipe_id(goal: str, base_model: str) -> str:
    slug = "-".join(re.findall(r"[a-z0-9]+", goal.lower()))[:40].strip("-") or "recipe"
    return f"{slug}-{hashlib.sha1(f'{goal}|{base_model}'.encode()).hexdigest()[:6]}"


def check(payload: dict[str, Any]) -> Recipe:
    """A recipe as the agent filed it, checked. Raises ``RecipeError`` saying what to fix."""
    goal = _text(payload.get("goal"), "goal", 300)
    base = _text(payload.get("base_model"), "base_model", 120)
    ds_in = payload.get("datasets")
    if not isinstance(ds_in, list) or not ds_in:
        raise RecipeError("datasets is a list of the data to use, each with name, url, license, size and use")
    datasets = []
    for i, d in enumerate(ds_in):
        if not isinstance(d, dict):
            raise RecipeError(f"datasets[{i}] is an object")
        where = f"datasets[{i}]"
        datasets.append(Dataset(name=_text(d.get("name"), f"{where}.name", 120), url=_link(d.get("url"), f"{where}.url"),
                                license=_text(d.get("license"), f"{where}.license (write 'unknown' if the card has none)", 80),
                                size=_text(d.get("size"), f"{where}.size", 80),
                                use=_text(d.get("use") or "train", f"{where}.use", 120)))
    steps = payload.get("data_steps") or []
    if not isinstance(steps, list):
        raise RecipeError("data_steps is a list of short steps, in order ('drop clips under 1s', 'mix 70/30')")
    steps = [_text(s, f"data_steps[{i}]", 200) for i, s in enumerate(steps)]
    t = payload.get("training") or {}
    if not isinstance(t, dict):
        raise RecipeError("training is {method, settings, why}")
    method = str(t.get("method") or "").strip().lower()
    if method not in (*METHODS, CUSTOM):
        raise RecipeError(f"training.method is one of {', '.join(METHODS)}, or {CUSTOM} (with `how`) when "
                          "OpenTrain has no built-in for it")
    how = _text(payload.get("how") or t.get("how"), "how", 400, required=method == CUSTOM)
    settings = t.get("settings") or {}
    if not isinstance(settings, dict):
        raise RecipeError("training.settings is an object: {\"lr\": 1e-4, \"epochs\": 2, ...}")
    src_in = payload.get("sources")
    if not isinstance(src_in, list) or not src_in:
        raise RecipeError("sources lists where each choice came from: {claim, url}; at least one for the training")
    sources = [Source(claim=_text(s.get("claim") if isinstance(s, dict) else None, f"sources[{i}].claim", 200),
                      url=_link(s.get("url") if isinstance(s, dict) else None, f"sources[{i}].url"))
               for i, s in enumerate(src_in)]
    alts = []
    for i, a in enumerate(payload.get("alternatives") or []):
        if not isinstance(a, dict):
            raise RecipeError(f"alternatives[{i}] is {{option, why_not}}")
        alts.append({"option": _text(a.get("option"), f"alternatives[{i}].option", 160),
                     "why_not": _text(a.get("why_not"), f"alternatives[{i}].why_not", 240)})
    starts = str(payload.get("starts_from") or "").strip()
    if starts:
        starts = _link(starts, "starts_from")
    r = Recipe(id=recipe_id(goal, base), goal=goal, kind=_text(payload.get("kind") or "other", "kind", 40),
               base_model=base, datasets=datasets, data_steps=steps, method=method,
               settings={str(k)[:40]: v for k, v in settings.items() if v not in (None, "")},
               why=_text(t.get("why"), "training.why", 400), sources=sources,
               eval=_text(payload.get("eval"), "eval (held-out data and the score that says it worked)", 400),
               starts_from=starts, alternatives=alts, gaps=_text(payload.get("gaps"), "gaps", 400, False), how=how)
    n = len(render(r).split())
    if n > MAX_WORDS:
        raise RecipeError(f"{n} words: keep the recipe under {MAX_WORDS}")
    return r


def _settings(s: dict[str, Any]) -> str:
    return ", ".join(f"{k} {v}" for k, v in s.items()) or "the method's defaults"


def render(r: Recipe) -> str:
    """The recipe as Markdown: the chat's text, the export, and the page all say the same thing."""
    lines = [f"# {r.goal}", "", f"**Base model:** {r.base_model} · **Kind:** {r.kind}"]
    if r.starts_from:
        lines.append(f"**Starts from:** {r.starts_from}")
    lines += ["", "## Datasets", ""]
    lines += [f"- [{d.name}]({d.url}) · {d.size} · {d.license} · {d.use}" for d in r.datasets]
    if r.data_steps:
        lines += ["", "## Data steps", ""] + [f"{i + 1}. {s}" for i, s in enumerate(r.data_steps)]
    lines += ["", "## Training", "", f"**{r.method}**, {_settings(r.settings)}", "", r.why]
    if r.how:
        lines += ["", f"How: {r.how}"]
    lines += ["", "## Eval", "", r.eval, "", "## Sources", ""]
    lines += [f"- {s.claim}: {s.url}" for s in r.sources]
    if r.alternatives:
        lines += ["", "## Also looked at", ""] + [f"- {a['option']}: {a['why_not']}" for a in r.alternatives]
    if r.gaps:
        lines += ["", f"**Not confirmed:** {r.gaps}"]
    return "\n".join(lines)


def page(r: Recipe) -> dict[str, Any]:
    """The recipe as a page for the chat's Live tab."""
    blocks: list[dict[str, Any]] = [
        {"type": "text", "text": f"**Goal.** {r.goal}  \n**Base model.** {r.base_model}"
                                 + (f"  \n**Starts from.** {r.starts_from}" if r.starts_from else "")},
        {"type": "table", "title": "Datasets", "columns": ["Dataset", "Size", "Licence", "Use"],
         "rows": [[f"[{d.name}]({d.url})", d.size, d.license, d.use] for d in r.datasets]},
    ]
    if r.data_steps:
        blocks.append({"type": "text", "text": "**Data steps**\n\n" + "\n".join(
            f"{i + 1}. {s}" for i, s in enumerate(r.data_steps))})
    blocks.append({"type": "callout", "tone": "info", "title": f"Training: {r.method}",
                   "text": f"{_settings(r.settings)}. {r.why}" + (f" How: {r.how}" if r.how else "")})
    blocks.append({"type": "text", "text": f"**Eval.** {r.eval}"})
    blocks.append({"type": "table", "title": "Sources", "columns": ["Backs", "Source"],
                   "rows": [[s.claim, s.url] for s in r.sources]})
    if r.alternatives:
        blocks.append({"type": "table", "title": "Also looked at", "columns": ["Option", "Why not"],
                       "rows": [[a["option"], a["why_not"]] for a in r.alternatives]})
    if r.gaps:
        blocks.append({"type": "callout", "tone": "warn", "title": "Not confirmed", "text": r.gaps})
    return {"kind": "recipe_design", "title": f"Recipe: {r.goal[:60]}",
            "summary": f"{r.method} on {r.base_model} with {len(r.datasets)} dataset"
                       f"{'s' if len(r.datasets) != 1 else ''}" + (f", from {r.starts_from}" if r.starts_from else ""),
            "blocks": blocks}
