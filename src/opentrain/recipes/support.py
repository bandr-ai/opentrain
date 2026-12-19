"""Whether a model trains on a trainer here, and where else it does: one answer for any model, before a recipe is
planned on it or a GPU is paid for.

Three answers, and none of them is a dead end. **ready**: it trains as it is (the catalog, or the hosted trainer
lists it). **check**: nothing here has trained it yet (an architecture newer than OpenTrain's pinned transformers,
code of its own): a smoke run (a few steps) shows whether it does. **route**: it trains another way, and ``routes`` lists how,
unranked: a framework researched for it, a trainer that hosts it under the id it uses (River trains
``Qwen/Qwen3.8-Flash-Next`` as its FP8 build), Modal for any Hugging Face model, or a framework to research.
These are facts for the agent: which route to take, and whether to smoke-test first, is the agent's call.

What it reads: the catalog (``models``), each hosted trainer's own model list (its price table), the single-GPU
limits of the self-hosted trainers (``modal_backend.train_gpu`` / ``loop_gpu``) and what the Hub says about the model
(``models.resolve``: size, architecture, the transformers it was saved with, code of its own). A model nobody wrote
down still gets an answer from the Hub, so the catalog stays a list of hints, not the limit.
"""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

HOSTED = ("tinker", "river", "fireworks")
SELF_HOSTED = ("modal", "runpod", "local")
_QUANT = re.compile(r"[-_.](fp8|nvfp4|fp4|mxfp4|awq|gptq|int4|int8|bf16|fp16)(-\d+k)?$", re.I)


@dataclass
class Support:
    model: str
    trainer: str
    status: str
    """ready (trains as it is), check (nothing here trained it yet: a smoke run first) or route (it trains another
    way: ``routes`` says how)."""
    as_id: str = ""
    """The id the trainer knows the model by, when it is another (a hosted trainer's FP8 build)."""
    why: list[str] = field(default_factory=list)
    routes: list[dict[str, str]] = field(default_factory=list)
    """How it trains when not as it is, not ranked (the agent chooses): ``{"how": "trainer", "trainer", "id"}`` (switch to a trainer
    that has it), ``{"how": "framework", "name"}`` (a researched framework for it), ``{"how": "research"}`` (a
    framework agent finds one: `recipe framework`), ``{"how": "custom"}`` (not a language model the built-in loops load,
    by its architecture: a speech model, an encoder, a classifier; it trains with a custom recipe's own script)."""
    size_b: float | None = None
    architecture: str | None = None

    @property
    def elsewhere(self) -> list[dict[str, str]]:
        return [{"trainer": r["trainer"], "id": r["id"]} for r in self.routes if r["how"] == "trainer"]

    def public(self) -> dict[str, Any]:
        return {k: v for k, v in asdict(self).items() if v not in (None, "", [])}

    def said(self) -> str:
        """The answer in a sentence or two, for the agent and the page: how it trains, never only that it cannot."""
        name = self.model + (f" (as {self.as_id})" if self.as_id and self.as_id != self.model else "")
        why = "; ".join(self.why)
        if self.status == "ready":
            return f"{name} trains on {self.trainer}."
        if self.status == "check":
            return (f"{name} should train on {self.trainer}; nothing here has trained it yet ({why}): a smoke "
                    "run (a few steps) shows whether it does.")
        return f"{name} trains another way here ({why}): " + "; or ".join(_route_text(r, self.model)
                                                                          for r in self.routes) + "."


def _route_text(r: dict[str, str], model: str) -> str:
    if r["how"] == "trainer":
        return f"on {r['trainer']}" + (f" as {r['id']}" if r["id"] != model else "")
    if r["how"] == "framework":
        return f"with the researched framework {r['name']}" + ("" if r.get("proved") else " (not run yet)")
    if r["how"] == "custom":
        return "with a custom recipe: its own training script (`run command`)"
    return "with a framework researched for it (`recipe framework`)"


def _norm(model_id: str) -> str:
    """A model's name without its org, quantization or Tinker suffix: how two trainers' ids are matched."""
    name = model_id.split(":")[0].strip().rsplit("/", 1)[-1]
    return _QUANT.sub("", name).lower()


def hosted_models(trainer: str) -> list[str]:
    """The models a hosted trainer offers, by the id it takes, from its own price table."""
    if trainer == "tinker":
        from opentrain.recipes.backends.tinker import TRAIN_USD_PER_MTOK

        return list(dict.fromkeys(k.split(":")[0] for k in TRAIN_USD_PER_MTOK))
    if trainer == "river":
        from opentrain.recipes.backends.river import PRICES

        return list(PRICES)
    if trainer == "fireworks":
        from opentrain.recipes.backends.fireworks import MODELS

        return [tok for tok, _, _ in MODELS.values()]
    return []


def _hosted_match(model_id: str, trainer: str) -> str | None:
    ids = hosted_models(trainer)
    base = model_id.split(":")[0]
    if base in ids:
        return base
    want = _norm(base)
    return next((i for i in ids if _norm(i) == want), None)


def pinned_transformers() -> str | None:
    """The transformers OpenTrain's self-hosted images train with (``backends/opentrain_modal.py``, a file shipped
    to Modal on its own, so it is read here, not imported)."""
    text = (Path(__file__).parent / "backends" / "opentrain_modal.py").read_text()
    m = re.search(r'TORCH, TRANSFORMERS = "[^"]+", "([^"]+)"', text)
    return m.group(1) if m else None


def _hub(model_id: str, look: bool) -> dict[str, Any]:
    from opentrain.recipes.models import cached, resolve

    if seen := cached(model_id):
        return seen
    if not look:
        return {}
    try:
        return resolve(model_id)
    except Exception:  # noqa: BLE001 - no such model, or the Hub unreachable: answered as unknown below
        return {}


def _size_limit(trainer: str, method: str, size: float, teacher: str | None = None) -> str | None:
    """Why the built-in loop of a self-hosted trainer does not fit a model of ``size`` billions for ``method`` on
    one GPU, or None. ``teacher``: the distillation teacher (opd), sized with the student."""
    from opentrain.recipes.backends import modal_backend as mb

    probe = f"probe/model-{size:g}B"  # sized by name: the GPU rule reads the size from it
    try:
        if method == "sft":
            mb.train_gpu(probe)
        else:
            mb.loop_gpu(probe, method, (teacher or "probe/teacher-8B") if method == "opd" else None)
    except mb.ModalError:  # the GPU rule's own answer: past one GPU. Any other error is a bug, and is raised
        return f"about {size:g}B is more than one GPU holds for the built-in {method} loop"
    return None


def _teacher(model_id: str, trainer: str, method: str) -> str | None:
    if method != "opd":
        return None
    from opentrain.recipes.defaults import teacher_for

    return teacher_for(model_id, trainer)


def support(model_id: str, trainer: str, method: str = "sft", *, look: bool = True,
            size_b: float | None = None) -> Support:
    """How ``model_id`` trains on ``trainer`` with ``method``: as it is, after a smoke run, or by a route (another
    trainer, a researched framework, one to research). ``look``: ask the Hub about a model nothing here knows (off
    in tests and wherever a call must not leave the machine). ``size_b``: the size when the caller knows it."""
    from opentrain.recipes import models

    base = model_id.split(":")[0].strip()
    cat = models.get(base)
    hub = {} if cat else _hub(base, look)
    size = size_b or models.size_b(base) or hub.get("params_b")
    s = Support(model=base, trainer=trainer, status="check", size_b=size,
                architecture=hub.get("architecture") or hub.get("model_type"))
    hit = _hosted_match(base, trainer) if trainer in HOSTED else None
    if hit:
        s.status, s.as_id = "ready", hit
    elif not cat and models.trains_as_lm(hub) is False:  # by its class: Whisper, an encoder, a classifier
        s.status, s.routes = "route", [{"how": "custom"}]
        s.why.append(f"{hub.get('architecture') or hub.get('pipeline')} is not a language model OpenTrain's loops "
                     "load (a causal LM, or an image-text one)")
        return s
    elif trainer in HOSTED:
        s.status = "route"
        s.why.append(f"{trainer} does not host it")
    elif why := models.refusal(base, trainer):
        s.status = "route"
        s.why.append(why)
    elif size and trainer in ("modal", "runpod") and (
            why := _size_limit(trainer, method, size, _teacher(base, trainer, method))):
        s.status = "route"
        s.why.append(why)
    elif cat and trainer in cat.trainers:
        s.status = "ready"
    else:
        if not size:
            s.why.append("its size is not on the Hub" if hub else "its size was not looked up on the Hub" if not look
                         else "the Hub did not answer about it")
        if hub.get("custom_code"):
            s.why.append("it ships code of its own (auto_map)")
        pin, saved = pinned_transformers(), hub.get("transformers_version")
        if pin and saved and _ver(saved) > _ver(pin):
            s.why.append(f"saved with transformers {saved}, newer than the {pin} OpenTrain trains with")
        if not s.why:
            s.why.append("a model OpenTrain has not trained before")
    if s.status != "ready":
        s.routes = routes(base, trainer, method, size, look=look)
    return s


def routes(model_id: str, trainer: str, method: str = "sft", size: float | None = None, *,
           look: bool = True) -> list[dict[str, str]]:
    """Every way the model trains other than this trainer's built-in loop, not ranked: a researched framework for
    it (``proved`` once a smoke run of it passed), a trainer that hosts it, Modal for any Hugging Face model that
    fits one GPU, and a framework to research when none is there."""
    from opentrain.recipes import models
    from opentrain.recipes.frameworks import specs

    if not models.get(model_id.split(":")[0]) and models.trains_as_lm(models.cached(model_id)) is False:
        return [{"how": "custom"}]
    out: list[dict[str, str]] = []
    for sp in specs.for_model(model_id, method):
        out.append({"how": "framework", "name": sp.name, **({"proved": "yes"} if sp.smoke else {})})
    for e in where(model_id, method, look=look):
        if e["trainer"] != trainer:
            out.append({"how": "trainer", **e})
    fits = not size or not _size_limit("modal", method, size, _teacher(model_id, "modal", method))
    if trainer in HOSTED and fits and not any(r.get("trainer") == "modal" for r in out):
        out.append({"how": "trainer", "trainer": "modal", "id": model_id})  # any Hugging Face model trains there
    if not any(r["how"] == "framework" for r in out) and (not fits or trainer in SELF_HOSTED):
        out.append({"how": "research"})
    return out


def where(model_id: str, method: str = "sft", *, look: bool = True) -> list[dict[str, str]]:
    """Every trainer that has the model ready, with the id it takes. Decided here, never through ``support`` (which
    asks this for its routes)."""
    from opentrain.recipes import models

    out = []
    for t in HOSTED:
        if hit := _hosted_match(model_id, t):
            out.append({"trainer": t, "id": hit})
    base = model_id.split(":")[0]
    cat = models.get(base)
    size = models.size_b(base)
    for t in ("modal", "runpod"):
        if (cat and t in cat.trainers and not models.refusal(base, t)
                and not (size and _size_limit(t, method, size, _teacher(base, t, method)))):
            out.append({"trainer": t, "id": base})
    return out


def _ver(v: str) -> tuple[int, ...]:
    return tuple(int(x) for x in re.findall(r"\d+", v)[:3])
