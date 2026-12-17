"""Researched frameworks: a way to train a model that no built-in loop covers, written down as a spec, not code.

The framework agent reads how a model is trained (its card, its official repo, the frameworks that support its
architecture) and files a spec: the pinned packages, the command that trains, the GPUs, which recipe settings the
command uses, and a source for each choice. A spec runs exactly as TRL, ART and SkyRL do (``remote.External``): the
execution backend (Modal today) builds its pinned image, ships the generic runner (``runners/spec_run.py``, which
knows no provider) next to the spec, and the runner writes the training set where the command reads it, runs the
command, and hands back the PEFT adapter it left. So the cost, cancel, stop-early, serving and scoring are the ones
every job on that backend has. SFT, RL (scored by OpenTrain's reward) and OPD.

What the code holds fixed, whatever the agent researched: every package pinned to an exact version or commit (the
image is the same in the smoke run and the real one), the command reads OpenTrain's training set and writes to
OpenTrain's adapter folder (``{data}``, ``{out}``), a LoRA adapter comes out (the eval and vLLM serve one), and a
spec nothing has run yet says so wherever it is offered. Specs live in the OpenTrain home, so one researched
for a model serves every project.
"""

from __future__ import annotations

import fnmatch
import json
import re
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from opentrain.recipes.frameworks.remote import CUDA, External

NAME = re.compile(r"^[a-z][a-z0-9-]{2,40}$")
PLACEHOLDERS = ("model", "data", "out", "workdir", "epochs", "lr", "lora_rank", "batch_size", "max_tokens", "gpus",
                "seed", "reward", "reward_dir", "teacher", "steps", "samples", "prompts_per_step", "max_new_tokens",
                "temperature")
"""What a command may say in braces, besides ``{setting.<name>}`` for a recipe setting it declares in ``applies``."""
GPUS = ("L40S", "A100-80GB", "H100", "H200", "B200")
DATA_FORMATS = {"messages": "one JSON object a line: {messages: [...], tools?: [...]}, OpenAI chat format with tool "
                            "calls (what TRL, ms-swift, LLaMA-Factory and axolotl's chat_template read)",
                "prompt_completion": "one JSON object a line: {prompt: [...], completion: [...]}"}
_PIN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._\-\[\],]*==[A-Za-z0-9.+!\-]+$")
_GIT = re.compile(r"^(?:[A-Za-z0-9._\-\[\]]+ @ )?git\+https://[^\s@]+@[0-9a-f]{40}(?:#[\w=&.\-]+)?$")
MAX_FILE = 20_000
RUNS = ("sft", "rl", "opd")
"""Methods a researched framework runs. SFT trains on the set OpenTrain built. RL and OPD get its prompts
(``{data}``: one ``{prompt: [messages], reference}`` a line); RL scores samples with OpenTrain's reward
(``{reward}``: the dataset's grader, as OpenTrain's own loop scores), OPD learns from ``{teacher}``."""
NEEDS = {"rl": ("reward", "OpenTrain's reward ({reward}: a file to import as reward(prompts, completions, "
                          "reference) or compute_score, or to run as a JSONL scorer), so the run is scored by the "
                          "dataset's grader"),
         "opd": ("teacher", "the teacher model ({teacher})")}


class SpecError(ValueError):
    pass


@dataclass
class Spec:
    name: str
    models: list[str]
    """Hugging Face ids it trains, or patterns (``Qwen/Qwen3.8-Flash-Next*``)."""
    methods: list[str]
    pip: list[str]
    command: str
    sources: list[dict[str, str]]
    gpu: str = "H100"
    gpus: int = 1
    base_image: str = CUDA
    python: str | None = "3.12"
    setup: list[str] = field(default_factory=list)
    """Shell lines run in the work folder before the command (a clone at a commit, a pip install of it)."""
    files: dict[str, str] = field(default_factory=dict)
    """Small files written in the work folder first (a YAML config the command reads)."""
    applies: list[str] = field(default_factory=list)
    """The recipe settings the command uses, as ``{setting.<name>}``: training passes them through."""
    data_format: str = "messages"
    adapter_glob: str = "**/adapter_config.json"
    """Where under ``{out}`` the framework leaves its PEFT adapter (some write it a folder or two down)."""
    notes: str = ""
    smoke: dict[str, Any] = field(default_factory=dict)
    """The smoke run that proved it: ``{job, at, model}``; empty until one passes."""
    filed: float = 0.0

    def fits(self, model_id: str) -> bool:
        base = model_id.split(":")[0]
        return any(fnmatch.fnmatchcase(base, p) or base == p for p in self.models)

    def public(self) -> dict[str, Any]:
        return asdict(self)

    def external(self) -> External:
        # RL's reward is OpenTrain's, so its length penalty applies whatever the framework is
        options = {m: tuple(dict.fromkeys((*self.applies, *(("length_penalty",) if m == "rl" else ()))))
                   for m in self.methods}
        return SpecExternal(name=self.name, runner="spec_run.py", pins=tuple(self.pip), methods=tuple(self.methods),
                            options=options, docs=f"researched: {', '.join(s['url'] for s in self.sources[:3])}",
                            base=self.base_image, python=self.python, gpus_per_job=self.gpus,
                            traces=self.data_format == "messages",
                            note=("smoke run passed" if self.smoke else "no smoke run has passed yet: smoke first"),
                            spec=self)


@dataclass(frozen=True)
class SpecExternal(External):
    """A researched spec as the execution backend (Modal today) runs it: the generic runner, with the spec itself
    shipped beside it."""

    spec: Spec | None = None

    def gpus(self, spec) -> list[str]:  # noqa: ANN001 - TrainSpec
        extra = spec.extra or {}
        g = str(extra.get("gpu") or self.spec.gpu)
        n = int(extra.get("gpus") or self.spec.gpus)
        return [g if ":" in g or n == 1 else f"{g}:{n}"]

    def image(self) -> dict[str, Any]:
        img = super().image()
        img["files"] = {**{k: v for k, v in img["files"].items() if k != self.runner},
                        "spec_run.py": str(Path(__file__).with_name("runners") / "spec_run.py"),
                        "framework.json": str(path(self.name))}
        return img

    def build(self, spec) -> dict[str, Any]:  # noqa: ANN001 - TrainSpec
        out = super().build(spec)
        s = self.spec
        out.update({"command": s.command, "setup": s.setup, "files": sorted(s.files), "data_format": s.data_format,
                    "applies": s.applies, "smoke": s.smoke or "none passed yet", "sources": s.sources})
        return out


def root() -> Path:
    from opentrain.kernel.home import home

    return home() / "frameworks"


def path(name: str) -> Path:
    return root() / f"{name}.json"


def check(d: dict[str, Any]) -> Spec:
    """A spec as filed, checked; ``SpecError`` lists everything to fix at once."""
    from opentrain.recipes.frameworks import FRAMEWORKS

    if not isinstance(d, dict):
        raise SpecError("a framework spec is an object")
    P: list[str] = []
    name = str(d.get("name") or "").strip().lower()
    if not NAME.match(name):
        P.append("name: lowercase letters, digits and -, 3 to 41 characters, starting with a letter")
    elif name in FRAMEWORKS:
        P.append(f"name {name!r} is a built-in framework: name the researched one after what it is")
    models = [str(m).strip() for m in d.get("models") or [] if str(m).strip()]
    if not models:
        P.append("models: the Hugging Face ids (or id patterns, Qwen/Qwen3.8-*) this trains")
    methods = [str(m).strip().lower() for m in d.get("methods") or ["sft"]]
    if bad := [m for m in methods if m not in RUNS]:
        P.append(f"methods: a researched framework runs {', '.join(RUNS)}, not {', '.join(bad)}. Rejection "
                 "sampling is SFT here: `run sample`, `run build`, then train")
    pip = [str(p).strip() for p in d.get("pip") or [] if str(p).strip()]
    if not pip:
        P.append("pip: the packages the command needs, each pinned (trl==1.19.0, or git+https://...@<commit>)")
    if loose := [p for p in pip if not (_PIN.match(p) or _GIT.match(p))]:
        P.append("pip: pin every package to an exact version (name==1.2.3) or a git commit (git+https://...@<40-hex "
                 f"commit>), so the smoke run and the real run use the same code: {', '.join(loose[:4])}")
    command = " ".join(str(d.get("command") or "").split())
    if not command:
        P.append("command: the shell command that trains, reading {data} and writing the adapter under {out}")
    else:
        for need in ("{data}", "{out}"):
            if need not in command and not any(need in str(v) for v in (d.get("files") or {}).values()):
                P.append(f"command: it must use {need} (OpenTrain's training set and adapter folder), in the "
                         "command or a file it reads")
    said = " ".join([command, *(str(v) for v in (d.get("files") or {}).values() if isinstance(d.get("files"), dict)),
                     *(str(x) for x in d.get("setup") or [])])
    for m in methods:
        if m in NEEDS and "{" + NEEDS[m][0] + "}" not in said:
            P.append(f"{m}: the command (or a file it reads) must use {NEEDS[m][1]}")
    applies = [str(a).strip() for a in d.get("applies") or [] if str(a).strip()]
    files = d.get("files") or {}
    if not isinstance(files, dict):
        P.append("files: {file name: its text}")
        files = {}
    for fname, text in files.items():
        if not re.match(r"^[\w.\-]+$", str(fname)):
            P.append(f"files: {fname!r} is a plain file name (no folders)")
        if len(str(text)) > MAX_FILE:
            P.append(f"files: {fname} is over {MAX_FILE} characters")
    texts = [command, *(str(v) for v in files.values()), *(str(x) for x in d.get("setup") or [])]
    for t in texts:
        for ph in re.findall(r"\{([^{}\s]+)\}", t):
            if ph in PLACEHOLDERS or (ph.startswith("setting.") and ph[8:] in applies):
                continue
            P.append(f"{{{ph}}}: not a placeholder; use {', '.join('{' + p + '}' for p in PLACEHOLDERS)}, or "
                     f"{{setting.<name>}} for a setting listed in applies")
    gpu = str(d.get("gpu") or "H100")
    if gpu not in GPUS:
        P.append(f"gpu is one of {', '.join(GPUS)}")
    try:
        gpus = int(d["gpus"]) if d.get("gpus") is not None else 1
    except (TypeError, ValueError):
        gpus = 0
    if not 1 <= gpus <= 8:
        P.append("gpus: how many GPUs of that kind, 1 to 8")
    fmt = str(d.get("data_format") or "messages")
    if fmt not in DATA_FORMATS:
        P.append(f"data_format is one of {', '.join(DATA_FORMATS)}")
    sources = d.get("sources") or []
    if not isinstance(sources, list) or not sources or not all(
            isinstance(s, dict) and s.get("claim") and s.get("url") for s in sources):
        P.append("sources: [{claim, url}] for the packages, the command and the GPUs: what you read that says so")
    setup = [str(x) for x in d.get("setup") or []]
    if len(setup) > 10:
        P.append("setup: at most 10 lines")
    image = str(d.get("base_image") or CUDA)
    if ":" not in image or image.endswith(":latest"):
        P.append("base_image: a registry image with a fixed tag (not latest)")
    if P:
        raise SpecError("; ".join(dict.fromkeys(P)))
    return Spec(name=name, models=models, methods=methods, pip=pip, command=command,
                sources=[{"claim": str(s["claim"])[:200], "url": str(s["url"])[:300]} for s in sources], gpu=gpu,
                gpus=gpus, base_image=image, python=d.get("python", "3.12") or None, setup=setup,
                files={str(k): str(v) for k, v in files.items()}, applies=applies, data_format=fmt,
                adapter_glob=str(d.get("adapter_glob") or "**/adapter_config.json"),
                notes=" ".join(str(d.get("notes") or "").split())[:600], smoke=dict(d.get("smoke") or {}),
                filed=float(d.get("filed") or 0))


def save(s: Spec) -> Path:
    p = path(s.name)
    p.parent.mkdir(parents=True, exist_ok=True)
    if p.is_file():  # a re-filed spec keeps its smoke result only when what runs did not change
        old = json.loads(p.read_text())
        same = all(old.get(k) == getattr(s, k) for k in ("pip", "command", "setup", "files", "base_image"))
        if same and old.get("smoke") and not s.smoke:
            s.smoke = old["smoke"]
    s.filed = s.filed or time.time()
    p.write_text(json.dumps(s.public(), indent=1))
    return p


def load(name: str) -> Spec | None:
    p = path(name)
    if not p.is_file():
        return None
    try:
        return check(json.loads(p.read_text()))
    except (OSError, ValueError):
        return None


def names() -> list[str]:
    try:
        return sorted(p.stem for p in root().glob("*.json"))
    except OSError:
        return []


def all_specs() -> list[Spec]:
    return [s for n in names() if (s := load(n))]


def for_model(model_id: str, method: str | None = None) -> list[Spec]:
    """The researched frameworks that train this model (and method): a proven one first."""
    out = [s for s in all_specs() if s.fits(model_id) and (method is None or method in s.methods)]
    return sorted(out, key=lambda s: (not s.smoke, -s.filed))


def passed_smoke(name: str, job: str, model: str) -> None:
    """Record the smoke run that proved a spec (called when a smoke run of it succeeds)."""
    if s := load(name):
        s.smoke = {"job": job, "at": time.time(), "model": model}
        path(name).write_text(json.dumps(s.public(), indent=1))
