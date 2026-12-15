"""Public coding task environments as training tasks.

A public task dataset in Harbor's format (the Harbor registry: swesmith, swe-gen-js, swebench_multilingual,
swebenchpro, LiteCoder-rl, ...; or any folder of Harbor tasks) is one task folder per task, each with its own
environment (a Dockerfile), instruction, tests and reference solution. ``tasks import`` brings the ones that fit
the person's work into the training store, so sampling, keep-what-passes and RL learn from more than their own
tasks.

Each imported task is proved in a container like any other (the reference solution passes, doing nothing
fails) and only proved ones are stored. They keep their own environment (``environment = "own"``: materialize
copies them as published), train only, and are never sealed: the person's eval is their own work.
"""

from __future__ import annotations

import hashlib
import re
import shutil
import tomllib
from pathlib import Path
from typing import Any

from opentrain.data.tasks import PUBLIC, Task, opentrain_section


class HubError(RuntimeError):
    pass


def task_folders(root: Path) -> list[Path]:
    """The Harbor task folders under ``root`` (a dataset folder, or the folder holding one)."""
    found = sorted(p.parent for p in root.glob("*/task.toml"))
    return found or sorted(p.parent for p in root.glob("*/*/task.toml"))


def download(dataset: str, dest: Path, say: Any = None) -> Path:
    """The dataset's task folders on this machine: ``dataset`` is a local folder of Harbor tasks, or a Harbor
    registry name (``name`` or ``name@version``), downloaded into ``dest``."""
    import subprocess

    from opentrain.evals.harbor import _harbor

    local = Path(dataset).expanduser()
    if local.is_dir():
        if not task_folders(local):
            raise HubError(f"{dataset} holds no Harbor tasks (folders with a task.toml)")
        return local
    dest.mkdir(parents=True, exist_ok=True)
    (say or (lambda _m: None))(f"downloading {dataset} from the Harbor registry")
    r = subprocess.run(_harbor("datasets", "download", dataset, "-o", str(dest), "--overwrite"),
                       capture_output=True, text=True, timeout=1800)
    if r.returncode != 0 or not task_folders(dest):
        tail = (r.stderr or r.stdout or "").strip().splitlines()[-3:]
        raise HubError(f"could not download {dataset} from the Harbor registry: {' '.join(tail)[:300]}. "
                       "`harbor datasets list` shows what it has")
    return dest


def describe(folder: Path) -> dict[str, Any]:
    """What a public task is, from its own files: its metadata, the image it builds from, its first line."""
    doc = tomllib.loads((folder / "task.toml").read_text())
    docker = folder / "environment" / "Dockerfile"
    base = re.search(r"^FROM\s+(\S+)", docker.read_text(), re.M) if docker.exists() else None
    first = next((ln.strip("# ").strip() for ln in (folder / "instruction.md").read_text().splitlines()
                  if ln.strip()), "") if (folder / "instruction.md").exists() else ""
    return {"name": folder.name, "metadata": doc.get("metadata") or {}, "image": base.group(1) if base else "",
            "first_line": first[:160], "has_solution": (folder / "solution").is_dir(),
            "has_tests": (folder / "tests" / "test.sh").exists(),
            "image_settings": doc.get("environment") or {}}


def matches(info: dict[str, Any], match: str | None) -> bool:
    """``match``: words, comma separated, any of which must appear as a whole word in the task's metadata, image
    or first line (a language, a repo, a kind of work)."""
    if not match:
        return True
    text = " ".join([info["name"], info["image"], info["first_line"], *map(str, info["metadata"].values())]).lower()
    return any(re.search(rf"(?<![a-z0-9]){re.escape(w.strip().lower())}(?![a-z0-9])", text)
               for w in match.split(",") if w.strip())


def spread(folders: list[Path], limit: int) -> list[Path]:
    """Up to ``limit`` tasks, spread over the repos they come from (a dataset is often hundreds of one repo's
    tasks in a row), the same pick every time."""
    by_repo: dict[str, list[Path]] = {}
    for f in sorted(folders, key=lambda p: hashlib.sha256(p.name.encode()).hexdigest()):
        repo = str(describe(f)["metadata"].get("repository") or f.name.split(".")[0])
        by_repo.setdefault(repo, []).append(f)
    out: list[Path] = []
    while len(out) < limit and any(by_repo.values()):
        for repo in sorted(by_repo):
            if by_repo[repo] and len(out) < limit:
                out.append(by_repo[repo].pop(0))
    return out


def task_id(dataset: str, name: str) -> str:
    slug = re.sub(r"[^A-Za-z0-9_.-]+", "-", dataset.split("@")[0].rstrip("/").split("/")[-1]).strip("-.") or "hub"
    return f"{slug}--{re.sub(r'[^A-Za-z0-9_.-]+', '-', name)}".lstrip(".")


def convert(src: Path, dest_root: Path, dataset: str) -> Path:
    """An OpenTrain task folder for one public task: its files as published, plus who it is to OpenTrain."""
    info = describe(src)
    if not info["has_tests"]:
        raise HubError("no tests/test.sh: nothing decides whether an attempt passed")
    if not info["has_solution"]:
        raise HubError("no solution/: the reference cannot be checked, so the task cannot be proved")
    md = info["metadata"]
    tid = task_id(dataset, src.name)
    dest = dest_root / tid
    if dest.exists():
        shutil.rmtree(dest)
    shutil.copytree(src, dest)
    doc = tomllib.loads((dest / "task.toml").read_text())
    if "opentrain" in doc:
        raise HubError("its task.toml already has an [opentrain] section")
    t = Task(task_id=tid, instruction=(dest / "instruction.md").read_text(), repo=f"{PUBLIC}{dataset}",
             base_commit="", reference_commit="", test_command="",
             family=str(md.get("category") or md.get("repository") or "") or None)
    toml = (dest / "task.toml").read_text().rstrip("\n") + "\n\n"
    (dest / "task.toml").write_text(toml + opentrain_section(t, environment="own", source=dataset,
                                                             instance=src.name))
    import json

    (dest / "meta.json").write_text(json.dumps({"source": "public", "dataset": dataset, "instance": src.name,
                                                "metadata": md, "image": info["image"]}, indent=1, default=str))
    return dest
