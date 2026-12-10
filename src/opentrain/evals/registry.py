"""The model registry: every version, what it was trained on, and which one is live.

    .opentrain/models/registry.json
      versions: [{version, run_id, base_model, backend, checkpoint, scores, decision, created_at}]
      current:  "v3" or null
      history:  every change of ``current``, so ``revert`` always has somewhere to go

Only the gate calls ``promote``. ``revert`` is the one-command rollback.
"""

from __future__ import annotations

import json
import os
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
    dataset: str | None = None
    """The dataset it was trained on, when it was trained on one (else it came from mined tasks)."""
    system_prompt: str | None = None
    """Instructions that go in front of every request to this version (evals, serving, coding attempts).
    A ``prompt`` version (``backend == "prompt"``) is nothing else: ``checkpoint`` names the model it
    wraps (a target like ``modal/<base>``, ``base`` for the coding base model, or a trained version)."""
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
            decision: str = "proposed", dataset: str | None = None, system_prompt: str | None = None) -> Version:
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
