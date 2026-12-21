"""The model registry: every version, what it was trained on, and which one is live.

    .opentrain/models/registry.json
      versions: [{version, run_id, base_model, backend, checkpoint, scores, decision, created_at, origin}]
      current:  "v3" or null
      history:  every change of ``current``, so ``revert`` always has somewhere to go

Only the gate calls ``promote``. ``revert`` is the one-command rollback.

Versions come from finished training jobs, from ``add_prompt``, and from weights made outside OpenTrain
(``resolve_outside`` then ``add_outside``): a Hugging Face model, or a LoRA adapter on Hugging Face or on the
``opentrain`` Modal volume with its base model, or a LoRA adapter folder on this machine. Those record where they came
from in ``origin``.

A version is the one identity its evals hang off: an eval is recorded for the version its target names
(``Registry.resolve``: the id, ``opentrain/<id>``, or a name recorded with the version, such as the label a
command-scored final used before the weights were registered). The gate, the comparison page, the report and the
deliverable read a version's evals through it.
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


def changed(state: Path) -> None:
    """A version was added, named, scored, gated or put live: the deliverable (``app.delivery``) is written again
    from the record, so a usable one exists whenever a version does. Never raises: the record stands without it."""
    try:
        from opentrain.app.delivery import refresh

        refresh(Path(state))
    except Exception:  # noqa: BLE001 - the deliverable is a view of the record, never a reason a write fails
        import logging

        logging.getLogger("opentrain").warning("deliverable not refreshed", exc_info=True)


def version_of(rec: dict[str, Any], names: dict[str, str] | None) -> str | None:
    """The version an eval record is for: the version it was recorded for (``version``, set when it was saved),
    else the version its target names now (``names``: ``Registry.names_map``). None when it is no version's."""
    if rec.get("version"):
        return str(rec["version"])
    return (names or {}).get(str(rec.get("target") or ""))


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
    """The dataset this version is linked to: the one it was trained for, registered as scored on, or a prompt
    version written on. Not evidence of what it learned from: that is its training job's frozen set
    (``kernel.tools.data.trained_on``) or the training files declared at registration (``origin.data``)."""
    system_prompt: str | None = None
    """Instructions that go in front of every request to this version (evals, serving, coding attempts).
    A ``prompt`` version (``backend == "prompt"``) is nothing else: ``checkpoint`` names the model it
    wraps (a target like ``modal/<base>``, ``base`` for the coding base model, or a trained version)."""
    origin: dict[str, Any] | None = None
    """Where the weights came from: from outside OpenTrain (what was given, where it was found, the revision
    checked), or an RL update (``kind: rl_update``: the batch it learned from, the version it went on from)."""
    recipe_hash: str | None = None
    """The hash of the data recipe its training set was built with, so the scoreboard can compare data recipes."""
    names: list[str] | None = None
    """Other names this version's evals are recorded under: where its weights were given from (a path, a repo) and
    the labels it was scored under before it was a version (``scored_as`` when it was registered). Each name
    belongs to one version; every eval recorded under one counts as this version's (``Registry.resolve``)."""
    session_id: str | None = None
    """The chat that made or registered it, when known."""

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
            origin: dict[str, Any] | None = None, training_job_id: str | None = None,
            names: list[str] | None = None, session_id: str | None = None) -> Version:
        data = self._load()
        clean = self._free_names(data, None, names or [])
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
            **({"names": clean} if clean else {}), **({"session_id": session_id} if session_id else {}),
        )
        data["versions"].append({k: val for k, val in v.__dict__.items()
                                 if val is not None or k not in ("names", "session_id")})
        self._save(data)
        changed(self.path.parent.parent)
        return v

    # ------------------------------------------------------------------ identity

    @staticmethod
    def _owner(data: dict[str, Any], name: str) -> str | None:
        """The version ``name`` names in ``data``: its id, ``opentrain/<id>``, ``version:<id>``, or one of its
        recorded ``names``. Exact names only."""
        name = (name or "").strip()
        if not name:
            return None
        ids = {v["version"] for v in data["versions"]}
        for prefix in ("opentrain/", "version:"):
            if name.startswith(prefix) and name[len(prefix):] in ids:
                return name[len(prefix):]
        if name in ids:
            return name
        return next((v["version"] for v in data["versions"] if name in (v.get("names") or [])), None)

    def _free_names(self, data: dict[str, Any], version: str | None, names: list[str]) -> list[str]:
        """``names`` cleaned, refused when one already names another version (a name belongs to one version)."""
        out: list[str] = []
        for n in names:
            n = str(n or "").strip()
            if not n or n in out or n == version:
                continue
            if re.fullmatch(r"(opentrain/|version:)?v\d+", n):
                raise RegistryError(f"{n!r} is the form of a version id, not a name to record with one")
            owner = self._owner(data, n)
            if owner is not None and owner != version:
                raise RegistryError(f"{n!r} already names {owner}: a name belongs to one version")
            out.append(n)
        return out

    def resolve(self, name: str) -> str | None:
        """The version id ``name`` stands for (its id, ``opentrain/<id>``, or a name recorded with it), else None."""
        return self._owner(self._load(), name)

    def names_map(self) -> dict[str, str]:
        """Every name a version is recorded under (its id included), to its version id: one read for many lookups."""
        out: dict[str, str] = {}
        for v in self._load()["versions"]:
            out[v["version"]] = v["version"]
            out[f"opentrain/{v['version']}"] = v["version"]
            for n in v.get("names") or []:
                out.setdefault(n, v["version"])
        return out

    def bind(self, version: str, names: list[str]) -> Version:
        """Record more names ``version``'s evals are under (labels it was scored under before it was a version)."""
        data = self._load()
        if not any(v["version"] == version for v in data["versions"]):
            raise RegistryError(f"no version {version!r}")
        new = self._free_names(data, version, names)
        for v in data["versions"]:
            if v["version"] == version:
                v["names"] = list(dict.fromkeys([*(v.get("names") or []), *new]))
                self._save(data)
                changed(self.path.parent.parent)
                return Version(**v)
        raise RegistryError(f"no version {version!r}")

    def _set_current(self, version: str | None, why: str) -> None:
        data = self._load()
        data["history"].append({"from": data["current"], "to": version, "why": why,
                                "at": datetime.now(UTC).isoformat()})
        data["current"] = version
        self._save(data)
        changed(self.path.parent.parent)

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

    def add_outside(self, found: dict[str, Any], dataset: str | None = None, *, names: list[str] | None = None,
                    run_id: str | None = None, session_id: str | None = None) -> Version:
        """A version for weights made outside OpenTrain, as ``resolve_outside`` found them. Evals answer one on
        Modal in one batch (``complete.batch_target``); a local adapter (``backend: local``) is served from this
        machine. The gate treats it like any version. ``names``: other names its evals are recorded under."""
        return self.add(run_id=run_id, base_model=found["base_model"], backend=found.get("backend") or "modal",
                        checkpoint=found["checkpoint"],
                        serving={"lora_rank": found["rank"]} if found.get("rank") else {}, dataset=dataset,
                        origin=found["origin"], names=names, session_id=session_id)

    def with_checkpoint(self, checkpoint: str) -> Version | None:
        """The version whose weights are at ``checkpoint`` (the same pointer, exactly), if one is registered."""
        return next((v for v in self.versions() if v.checkpoint == checkpoint and not v.is_prompt), None)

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
                if {"scores", "decision", "checkpoint"} & set(fields):
                    changed(self.path.parent.parent)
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
        raise RegistryError(str(exc).replace("this dataset", "this model").replace("the dataset", "the model")
                            .replace("dataset's", "model's")) from None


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
    if _local(src):
        if kind == "model":
            raise RegistryError(f"source {source!r} is a folder on this machine: a LoRA adapter folder registers as it "
                                "is; a whole model registers from Hugging Face (a private repo works with HF_TOKEN)")
    elif src.startswith(("/vol/", "/adapters/", "modal-volume://")):
        if kind == "model":
            raise RegistryError("a whole model on the Modal volume cannot be registered yet; push it to Hugging Face "
                                "(a private repo works with HF_TOKEN) and register that")
    elif not _hf_id(re.sub(r"^(hf://|https?://huggingface\.co/)", "", src).strip("/")):
        raise RegistryError(f"source {source!r} is neither a Hugging Face repo (org/name), a path on the opentrain "
                            "Modal volume (/vol/adapters/<name>) nor a LoRA adapter folder on this machine")
    return src


def _local(src: str) -> bool:
    """``src`` is a folder on this machine (an absolute path off the Modal volume's own prefixes)."""
    return src.startswith("/") and not src.startswith(("/vol/", "/adapters/")) or Path(src).expanduser().is_dir()


def _folder_digest(folder: Path) -> str:
    import hashlib

    h = hashlib.sha256()
    for p in sorted(folder.rglob("*")):
        if p.is_file() and "checkpoints" not in p.relative_to(folder).parts:
            h.update(str(p.relative_to(folder)).encode() + b"\0")
            with p.open("rb") as fh:
                for chunk in iter(lambda: fh.read(1 << 20), b""):
                    h.update(chunk)
    return h.hexdigest()


def resolve_local(source: str, base_model: str | None = None) -> dict[str, Any]:
    """A LoRA adapter folder on this machine, checked and fingerprinted (every file but resumable saves), for
    ``Registry.add_outside``: a ``local`` version, served from here (``serving.start_local_server``) and exported
    by copying the folder."""
    folder = Path(source).expanduser().resolve()
    if not folder.is_dir():
        raise RegistryError(f"source {source!r}: no folder there on this machine")
    cfg_file = folder / "adapter_config.json"
    if not cfg_file.is_file():
        what = "a whole model (config.json)" if (folder / "config.json").is_file() else "no adapter_config.json"
        raise RegistryError(f"source {source!r} holds {what}, not a LoRA adapter: a local folder registers when it is "
                            "a PEFT adapter; a whole model registers from Hugging Face (a private repo works with "
                            "HF_TOKEN)")
    try:
        cfg = json.loads(cfg_file.read_text())
    except ValueError as exc:
        raise RegistryError(f"source {source!r}: adapter_config.json is not JSON ({exc})") from None
    declared = str(cfg.get("base_model_name_or_path") or "")
    if base_model and _hf_id(declared) and declared.lower() != base_model.lower():
        raise RegistryError(f"the adapter says it was trained on {declared}, not {base_model}: an adapter only works on "
                            "its own base. Pass base_model={declared}, or leave base_model out")
    base = base_model or (declared if _hf_id(declared) else None)
    if not base:
        raise RegistryError("which base model is this adapter for? Its adapter_config.json does not name one "
                            f"({declared or 'empty'}); pass base_model (a Hugging Face id)")
    origin = {"source": source, "kind": "adapter", "where": "local", "revision": None,
              "registered_at": datetime.now(UTC).isoformat(), "declared_base": declared or None,
              "lora_rank": cfg.get("r"), "folder_sha256": _folder_digest(folder)}
    return {"checkpoint": str(folder), "base_model": base, "rank": int(cfg.get("r") or 32), "origin": origin,
            "backend": "local"}


def resolve_outside(source: str, base_model: str | None = None, kind: str = "auto") -> dict[str, Any]:
    """Check that weights made outside OpenTrain are there and say what they are, before they become a version.

    ``source``: a Hugging Face repo (``org/name``, ``hf://org/name`` or its URL) holding a whole model (merged or
    not) or a LoRA adapter; or a LoRA adapter folder on the ``opentrain`` Modal volume (``/vol/adapters/x``,
    ``modal-volume://adapters/x``). An adapter needs its base model: ``base_model``, else the one its
    ``adapter_config.json`` names. ``kind``: ``auto``, ``model`` or ``adapter``.
    Returns ``{checkpoint, base_model, rank, origin}`` for ``Registry.add_outside``."""

    src = check_outside(source, kind)
    if _local(src):
        return resolve_local(src, base_model)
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
