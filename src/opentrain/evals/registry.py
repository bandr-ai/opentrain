"""The model registry: every version, what it was trained on, and which one is live.

    .opentrain/models/registry.json
      versions: [{version, run_id, base_model, backend, checkpoint, scores, decision, created_at, origin}]
      current:  "v3" or null
      history:  every change of ``current``, so ``revert`` always has somewhere to go

Only the gate calls ``promote``. ``revert`` is the one-command rollback.

Versions come from finished training jobs, from ``add_prompt``, and from weights made outside OpenTrain
(``resolve_outside`` then ``add_outside``): a Hugging Face model, or a LoRA adapter on Hugging Face or on the
``opentrain`` Modal volume with its base model. Those record where they came from in ``origin``.
"""

from __future__ import annotations

import json
import os
import re
import threading
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any


class RegistryError(RuntimeError):
    pass


@dataclass(frozen=True)
class Version:
    version: str
    run_id: str | None
    base_model: str
    backend: str
    checkpoint: str
    """A backend-specific pointer: a tinker:// path, a local adapter folder, a hosted model id."""
    serving: dict[str, Any]
    scores: dict[str, Any]
    decision: str
    created_at: str
    training_job_id: str | None = None
    dataset: str | None = None
    """The dataset it was trained on, when it was trained on one (else it came from mined tasks)."""
    system_prompt: str | None = None
    """Instructions that go in front of every request to this version (evals, serving, coding attempts).
    A ``prompt`` version (``backend == "prompt"``) is nothing else: ``checkpoint`` names the model it
    wraps (a target like ``modal/<base>``, ``base`` for the coding base model, or a trained version)."""
    origin: dict[str, Any] | None = None
    """Where the weights came from: from outside OpenTrain (what was given, where it was found, the revision
    checked), or an RL update (``kind: rl_update``: the batch it learned from, the version it went on from)."""
    recipe_hash: str | None = None
    """The hash of the data recipe its training set was built with, so the scoreboard can compare data recipes."""

    @property
    def is_prompt(self) -> bool:
        return self.backend == "prompt"

    @property
    def model_name(self) -> str:
        return f"opentrain/{self.version}"


class Registry:
    def __init__(self, state: Path):
        self.path = state / "models" / "registry.json"
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def _load(self) -> dict[str, Any]:
        if not self.path.exists():
            return {"versions": [], "current": None, "history": []}
        return json.loads(self.path.read_text())

    def _save(self, data: dict[str, Any]) -> None:
        tmp = self.path.with_name(f"{self.path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
        tmp.write_text(json.dumps(data, indent=2))
        tmp.replace(self.path)

    def versions(self) -> list[Version]:
        return [Version(**v) for v in self._load()["versions"]]

    def get(self, version: str) -> Version:
        for v in self.versions():
            if v.version == version:
                return v
        raise RegistryError(f"no version {version!r}")

    def current(self) -> Version | None:
        cur = self._load()["current"]
        return self.get(cur) if cur else None

    def add(self, *, run_id: str | None, base_model: str, backend: str, checkpoint: str,
            serving: dict[str, Any] | None = None, scores: dict[str, Any] | None = None,
            decision: str = "proposed", dataset: str | None = None, system_prompt: str | None = None,
            origin: dict[str, Any] | None = None, training_job_id: str | None = None) -> Version:
        data = self._load()
        v = Version(
            version=f"v{len(data['versions']) + 1}",
            run_id=run_id,
            base_model=base_model,
            backend=backend,
            checkpoint=checkpoint,
            serving=serving or {},
            scores=scores or {},
            decision=decision,
            created_at=datetime.now(UTC).isoformat(),
            dataset=dataset,
            system_prompt=system_prompt,
            origin=origin, training_job_id=training_job_id,
        )
        data["versions"].append(v.__dict__)
        self._save(data)
        return v

    def _set_current(self, version: str | None, why: str) -> None:
        data = self._load()
        data["history"].append({"from": data["current"], "to": version, "why": why,
                                "at": datetime.now(UTC).isoformat()})
        data["current"] = version
        self._save(data)

    def add_prompt(self, of: str, system_prompt: str, *, base_model: str, dataset: str | None = None,
                   run_id: str | None = None, how: str = "hand") -> Version:
        """A version that is ``of`` (a model target, ``base``, or a trained version) with ``system_prompt`` in
        front of every request: no weights change. A prompt version never wraps another: its own prompt
        replaces the wrapped one, so what was measured is exactly what is served."""
        if not system_prompt or not system_prompt.strip():
            raise RegistryError("a prompt version needs a non-empty system prompt")
        try:
            inner = self.get(of)
        except RegistryError:
            inner = None
        if inner is not None and inner.is_prompt:
            of = inner.checkpoint
        return self.add(run_id=run_id, base_model=base_model, backend="prompt", checkpoint=of,
                        serving={"how": how}, dataset=dataset, system_prompt=system_prompt.strip())

    def add_outside(self, found: dict[str, Any], dataset: str | None = None) -> Version:
        """A version for weights made outside OpenTrain, as ``resolve_outside`` found them. Evals answer it in
        one batch on Modal (``complete.batch_target``); the gate treats it like any version."""
        return self.add(run_id=None, base_model=found["base_model"], backend="modal", checkpoint=found["checkpoint"],
                        serving={"lora_rank": found["rank"]} if found.get("rank") else {}, dataset=dataset,
                        origin=found["origin"])

    def served(self, v: Version) -> Version:
        """What answers for ``v``: a prompt version wrapping a trained one is that version with the prompt's
        instructions (endpoint, backend and checkpoint of the trained one); anything else is itself."""
        if not v.is_prompt:
            return v
        inner = v.checkpoint.removeprefix("version:")
        if inner == v.version or not inner.startswith("v") or not inner[1:].isdigit():
            return v
        from dataclasses import replace

        return replace(self.get(inner), system_prompt=v.system_prompt)

    def update(self, version: str, **fields: Any) -> Version:
        data = self._load()
        for v in data["versions"]:
            if v["version"] == version:
                v.update(fields)
                self._save(data)
                return Version(**v)
        raise RegistryError(f"no version {version!r}")

    def record_gate(self, version: str, decision: str, scores: dict[str, Any]) -> Version:
        """Store a gate result. A version already promoted or reverted keeps that state: re-gating it
        must not erase the history ``revert`` walks."""
        v = self.get(version)
        fields: dict[str, Any] = {"scores": scores}
        if v.decision not in ("promoted", "reverted"):
            fields["decision"] = decision
        return self.update(version, **fields)

    def was_live(self, version: str) -> bool:
        """``version`` was opentrain/current at some point (promoted, maybe reverted since): serving it again
        is a rollback to what the gate once passed."""
        return any(h.get("to") == version for h in self._load().get("history", []))

    def _clear_pin(self) -> None:
        # A promotion or a rollback is a decision about what is live; a manual serving pin from
        # before it must not keep serving something else.
        (self.path.parent.parent / "serving" / "live.json").unlink(missing_ok=True)

    def promote(self, version: str, why: str) -> Version:
        self.get(version)
        self.update(version, decision="promoted")
        self._set_current(version, why)
        self._clear_pin()
        return self.get(version)

    def revert(self, why: str = "manual revert") -> Version | None:
        """Put back the version that was live before the current one."""
        data = self._load()
        cur = data["current"]
        if cur is None:
            raise RegistryError("nothing is live")
        live = {v["version"]: v["decision"] for v in data["versions"]}
        previous = None
        for h in reversed(data["history"]):
            if h["to"] and h["to"] != cur and live.get(h["to"]) == "promoted":
                previous = h["to"]
                break
        self.update(cur, decision="reverted")
        self._set_current(previous, why)
        self._clear_pin()
        return self.get(previous) if previous else None


HF = "https://huggingface.co"


def _hf_json(url: str) -> Any:
    """GET JSON from the Hugging Face Hub (signed with the person's token when there is one)."""
    from opentrain.data.datasets import DatasetError, _get_json

    try:
        return _get_json(url)
    except DatasetError as exc:
        raise RegistryError(str(exc).replace("the dataset", "the model")) from None


def _volume_file(path: str) -> bytes | None:
    from opentrain.recipes.backends import modal_backend

    try:
        return modal_backend.volume_file(path)
    except ImportError:
        raise RegistryError("reading the opentrain Modal volume needs the modal package: pip install "
                            "'opentrain-cli[modal]'") from None
    except modal_backend.ModalError as exc:
        raise RegistryError(str(exc)) from None


def _hf_id(text: str) -> bool:
    return bool(re.fullmatch(r"[\w.-]+/[\w.-]+", text or ""))


def check_outside(source: str, kind: str = "auto") -> str:
    """``source`` and ``kind`` as ``resolve_outside`` takes them, checked without looking anything up (so before
    the weights exist); the source, stripped."""
    src = (source or "").strip()
    if kind not in ("auto", "model", "adapter"):
        raise RegistryError("kind is auto, model or adapter")
    if src.startswith(("/vol/", "/adapters/", "modal-volume://")):
        if kind == "model":
            raise RegistryError("a whole model on the Modal volume cannot be registered yet; push it to Hugging Face "
                                "(a private repo works with HF_TOKEN) and register that")
    elif not _hf_id(re.sub(r"^(hf://|https?://huggingface\.co/)", "", src).strip("/")):
        raise RegistryError(f"{source!r} is neither a Hugging Face repo (org/name) nor a path on the opentrain "
                            "Modal volume (/vol/adapters/<name>)")
    return src


def resolve_outside(source: str, base_model: str | None = None, kind: str = "auto") -> dict[str, Any]:
    """Check that weights made outside OpenTrain are there and say what they are, before they become a version.

    ``source``: a Hugging Face repo (``org/name``, ``hf://org/name`` or its URL) holding a whole model (merged or
    not) or a LoRA adapter; or a LoRA adapter folder on the ``opentrain`` Modal volume (``/vol/adapters/x``,
    ``modal-volume://adapters/x``). An adapter needs its base model: ``base_model``, else the one its
    ``adapter_config.json`` names. ``kind``: ``auto``, ``model`` or ``adapter``.
    Returns ``{checkpoint, base_model, rank, origin}`` for ``Registry.add_outside``."""

    src = check_outside(source, kind)
    now = datetime.now(UTC).isoformat()
    volume = src.startswith(("/vol/", "/adapters/", "modal-volume://"))
    if volume:
        rel = re.sub(r"^(modal-volume://|/vol/|/)", "", src).strip("/")
        raw = _volume_file(f"{rel}/adapter_config.json")
        if raw is None:
            raise RegistryError(f"no LoRA adapter at {rel} on the opentrain Modal volume (no adapter_config.json "
                                "there). `modal volume ls opentrain` lists what is on it")
        cfg = json.loads(raw)
        where, revision = "modal volume opentrain", None
        checkpoint = (f"modal://{rel.split('/', 1)[1]}" if re.fullmatch(r"adapters/[\w.-]+", rel)
                      else f"modal-volume://{rel}")
        found_kind = "adapter"
    else:
        repo = re.sub(r"^(hf://|https?://huggingface\.co/)", "", src).strip("/")
        info = _hf_json(f"{HF}/api/models/{repo}")
        files = {f.get("rfilename") for f in info.get("siblings") or []}
        revision = info.get("sha")
        found_kind = "adapter" if "adapter_config.json" in files else "model" if "config.json" in files else None
        if found_kind is None:
            raise RegistryError(f"{repo} on Hugging Face has neither config.json (a model) nor adapter_config.json "
                                "(a LoRA adapter) at its top level")
        if kind != "auto" and kind != found_kind:
            raise RegistryError(f"{repo} holds a {'LoRA adapter' if found_kind == 'adapter' else 'whole model'}, "
                                f"not a {'LoRA adapter' if kind == 'adapter' else 'whole model'}")
        where = "huggingface"
        if found_kind == "model":
            origin = {"source": source, "kind": "model", "where": where, "revision": revision, "registered_at": now,
                      **({"merged_from": base_model} if base_model and base_model != repo else {})}
            return {"checkpoint": f"hf://{repo}", "base_model": repo, "rank": None, "origin": origin}
        cfg = _hf_json(f"{HF}/{repo}/resolve/{revision or 'main'}/adapter_config.json")
        checkpoint = f"hf-lora://{repo}"
    declared = str(cfg.get("base_model_name_or_path") or "")
    if base_model and _hf_id(declared) and declared.lower() != base_model.lower():
        raise RegistryError(f"the adapter says it was trained on {declared}, not {base_model}: an adapter only works on "
                            "its own base. Pass base_model={declared}, or leave base_model out")
    base = base_model or (declared if _hf_id(declared) else None)
    if not base:
        raise RegistryError("which base model is this adapter for? Its adapter_config.json does not name one "
                            f"({declared or 'empty'}); pass base_model (a Hugging Face id)")
    origin = {"source": source, "kind": "adapter", "where": where, "revision": revision, "registered_at": now,
              "declared_base": declared or None, "lora_rank": cfg.get("r")}
    return {"checkpoint": checkpoint, "base_model": base, "rank": int(cfg.get("r") or 32), "origin": origin}
