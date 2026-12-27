"""``opentrain export``: the task store and training data in open formats, for any other tool.

    <out>/tasks/<id>/      each accepted training task as a self-contained Harbor task (runs with `harbor run -p`)
    <out>/train.jsonl      the training data, if it has been built: the given chat's own set
                           (.opentrain/data/drafts/<run_id>/), else the project's (.opentrain/data/)
    <out>/evals.jsonl      held-out tasks (id, instruction, test command): only with include_heldout
    <out>/heldout/<id>/    their Harbor folders: only with include_heldout
    <out>/weights/<version>/  a trained version's LoRA adapter (PEFT files and opentrain.json), only when one is
                           named: downloaded from the Modal volume (``modal://<job>``) or from Fireworks, or copied from a local folder
    <out>/manifest.json    what is in the export, with digests, counts and the opentrain version

``push_weights`` uploads such a folder to a Hugging Face model repo (private unless asked), after the person's
approval. Merged weights, GGUF and MLX are built from this adapter by ``serve.local`` (``opentrain model export
--as gguf``), which also runs a version on this machine (``opentrain model run``).

Held-out tasks are left out by default. The held-out set is only a fair test while no model has
trained on it, and an export is made to leave this machine and be fed to other tools, which
may well train on whatever they are given. Include it only for an evaluator you control.
"""

from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from opentrain import __version__
from opentrain.data.tasks import HeldoutStore, Store

_OURS = ("tasks", "heldout", "train.jsonl", "evals.jsonl", "manifest.json", "weights")


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _folder_digest(folder: Path) -> str:
    h = hashlib.sha256()
    for p in sorted(folder.rglob("*")):
        if p.is_file():
            h.update(str(p.relative_to(folder)).encode() + b"\0" + _sha256(p).encode() + b"\n")
    return h.hexdigest()


def _prepare(out: Path) -> None:
    """Refuse to write into a folder that holds anything but an earlier export."""
    if out.exists() and any(out.iterdir()):
        if not (out / "manifest.json").is_file():
            raise ValueError(f"{out} is not empty and is not an opentrain export; choose an empty folder")
        for name in _OURS:
            p = out / name
            if p.is_dir():
                shutil.rmtree(p)
            elif p.exists():
                p.unlink()
    out.mkdir(parents=True, exist_ok=True)


def export(state: Path, out: Path, include_heldout: bool = False, run_id: str | None = None,
           version: str | None = None) -> dict[str, Any]:
    """Write the export under ``out`` and return its manifest. ``state`` is the .opentrain folder; ``run_id``
    picks the chat whose training set goes out (without one, the project-level set); ``version`` adds that trained
    version's adapter (``export_weights``)."""
    out = Path(out)
    _prepare(out)
    train, held = Store(state), HeldoutStore(state)

    def copy(store: Store, dest: str) -> list[dict[str, Any]]:
        rows = []
        from opentrain.evals.harbor import HarborError, materialize

        for tid in store.ids():
            target = out / dest / tid
            try:  # a self-contained Harbor task: Dockerfile, manifests and the repo snapshot
                materialize(store.folder(tid), out / dest)
                runnable = True
            except (HarborError, OSError, subprocess.CalledProcessError):
                shutil.copytree(store.folder(tid), target)  # the repo is gone: the folder as stored
                runnable = False
            t = store.get(tid)
            rows.append({"task_id": tid, "digest": t.digest(), "folder_sha256": _folder_digest(target),
                         "family": t.family, "created_at": t.created_at, "runnable": runnable})
        return rows

    manifest: dict[str, Any] = {
        "opentrain": __version__,
        "exported_at": datetime.now(UTC).isoformat(),
        "include_heldout": include_heldout,
        "tasks": copy(train, "tasks"),
        "files": {},
    }
    counts = {"tasks": len(manifest["tasks"]), "heldout_withheld": 0, "heldout_exported": 0, "train_records": 0}

    if include_heldout:
        manifest["heldout"] = copy(held, "heldout")
        with (out / "evals.jsonl").open("w") as fh:
            for t in held:
                fh.write(json.dumps({"task_id": t.task_id, "instruction": t.instruction,
                                     "test_command": t.test_command}) + "\n")
        counts["heldout_exported"] = len(manifest["heldout"])
    else:
        counts["heldout_withheld"] = len(held.ids())

    from opentrain.kernel.runspace import training_set

    src, mpath = training_set(state, run_id)
    built_on = {t["task_id"] for t in json.loads(mpath.read_text()).get("tasks", [])} if mpath.is_file() else None
    # A set built before the split moved, or with no manifest to check, may contain held-out work.
    clean = built_on is not None and not built_on & set(HeldoutStore(state).ids())
    if src.is_file() and not clean:
        counts["train_skipped"] = "stale: rebuild with `opentrain data build`"
    if src.is_file() and clean:
        shutil.copyfile(src, out / "train.jsonl")
        with (out / "train.jsonl").open("rb") as fh:
            counts["train_records"] = sum(1 for line in fh if line.strip())

    for name in ("train.jsonl", "evals.jsonl"):
        if (out / name).is_file():
            manifest["files"][name] = _sha256(out / name)
    if version:
        manifest["weights"] = export_weights(state, version, out / "weights")
    manifest["counts"] = counts
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


MODAL_VOLUME = "opentrain"
"""The Modal volume adapters land on, under ``adapters/<job>`` (``opentrain_modal.VOLUME`` and ``ADAPTERS``)."""


def export_weights(state: Path, version: str, out: Path) -> dict[str, Any]:
    """Put a trained version's LoRA adapter in ``out/<version>``: the PEFT files (``adapter_config.json``,
    ``adapter_model.safetensors``, the tokenizer) and ``opentrain.json`` (base model, rank, where it came from).
    Resumable saves (``checkpoints/``) stay behind. Returns ``{"folder", "files", "base_model", ...}``."""
    from opentrain.evals.registry import Registry

    v = Registry(state).get(version)
    if v.is_prompt:
        raise ValueError(f"{version} is a prompt version: it has no weights (its prompt is in the registry)")
    dest = Path(out) / v.version
    if dest.exists():
        shutil.rmtree(dest)
    dest.mkdir(parents=True)
    ck = v.checkpoint or ""
    load = f"PeftModel.from_pretrained(AutoModelForCausalLM.from_pretrained('{v.base_model}'), '{dest}')"
    if ck.startswith("modal://"):
        from opentrain.recipes.backends import JobStore
        from opentrain.serve.modal_account import using

        jid = ck.removeprefix("modal://")
        try:
            account = JobStore(state).load(jid).get("modal_profile")
        except (KeyError, OSError, ValueError):
            account = None  # no record of the job here: the account active now
        with using(account):
            files = _from_modal(jid, dest)
    elif ck.startswith("fireworks-sampler://"):
        from opentrain.recipes.backends import JobStore
        from opentrain.recipes.backends.fireworks import download

        store = JobStore(state)
        jid = next((j["job_id"] for j in store.jobs() if j.get("checkpoint") == ck), None)
        if jid is None:
            raise ValueError(f"{version} has no training job in this project: download it from the Fireworks app")
        files = download(store, jid, dest)
    elif Path(ck).is_dir():
        shutil.copytree(ck, dest, dirs_exist_ok=True, ignore=shutil.ignore_patterns("checkpoints"))
        files = sorted(str(p.relative_to(dest)) for p in dest.rglob("*") if p.is_file())
    else:
        raise ValueError(f"{version} was trained on {v.backend} ({ck}); only Modal, Fireworks and local adapters download here "
                         "so far. Hosted trainers keep the weights on their side: use their own export.")
    if "adapter_config.json" not in files:
        raise ValueError(f"no adapter_config.json in {ck}: the adapter is missing or incomplete ({len(files)} files)")
    info = {"version": v.version, "base_model": v.base_model, "backend": v.backend, "checkpoint": ck,
            "lora_rank": (v.serving or {}).get("lora_rank"), "kind": "peft-lora-adapter"}
    if shared_outer(dest):
        info["layout"] = "shared-outer"
        load = ("experts in Fireworks' shared-outer layout, which PEFT does not load: vLLM 0.36 has "
                "enable_moe_shared_loras for it")
    (dest / "opentrain.json").write_text(json.dumps(info, indent=2) + "\n")
    return {"folder": str(dest), "files": [*files, "opentrain.json"], **info,
            "load": load}


def shared_outer(folder: Path) -> bool:
    """Whether an adapter keeps its experts in Fireworks' shared-outer layout (one matrix for a layer's experts):
    PEFT skips those tensors, so a merge would lose them without a word."""
    for p in Path(folder).glob("*.safetensors"):
        with p.open("rb") as fh:  # 8 bytes of length, then the tensor names as JSON
            head = fh.read(int.from_bytes(fh.read(8), "little"))
        if b".moe.experts." in head:
            return True
    return False


def _modal_volume():
    import modal

    from opentrain.serve.modal_account import sdk

    return modal.Volume.from_name(MODAL_VOLUME, **sdk())


def _from_modal(job_id: str, dest: Path) -> list[str]:
    """Download ``adapters/<job_id>`` from the Modal volume into ``dest``, leaving its saves behind."""
    vol = _modal_volume()
    prefix = f"adapters/{job_id}"
    files = []
    for entry in vol.listdir(prefix, recursive=True):
        path = str(entry.path).lstrip("/")
        rel = path[len(prefix) + 1:] if path.startswith(prefix + "/") else path
        if rel.startswith("checkpoints") or "DIRECTORY" in str(getattr(entry, "type", "")).upper():
            continue
        target = dest / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("wb") as fh:
            for chunk in vol.read_file(path):
                fh.write(chunk)
        files.append(rel)
    if not files:
        raise ValueError(f"nothing at {prefix} on the Modal volume {MODAL_VOLUME!r}: the job saved no adapter")
    return sorted(files)


def push_weights(folder: Path, repo: str, private: bool = True) -> str:
    """Upload an exported adapter folder to the Hugging Face model repo ``repo`` (created if missing, private
    unless ``private`` is False). Needs ``huggingface_hub`` and a token (/connect huggingface). Returns its URL."""
    try:
        from huggingface_hub import HfApi
    except ImportError:
        raise ValueError("pushing to Hugging Face needs huggingface_hub: pip install huggingface_hub") from None
    api = HfApi()
    api.create_repo(repo, private=private, exist_ok=True, repo_type="model")
    api.upload_folder(folder_path=str(folder), repo_id=repo, repo_type="model",
                      commit_message="LoRA adapter exported by OpenTrain")
    return f"https://huggingface.co/{repo}"
