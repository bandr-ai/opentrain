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


# ---------------------------------------------------------------- any dataset of rows: a mapping onto task folders

SWE_DEFAULTS = {"id": ("instance_id", "id", "task_id"), "instruction": ("problem_statement", "instruction", "prompt"),
                "image": ("docker_image", "image_name", "image"), "reference": ("patch", "gold_patch", "solution"),
                "test_patch": ("test_patch",), "fail_to_pass": ("FAIL_TO_PASS", "fail_to_pass"),
                "pass_to_pass": ("PASS_TO_PASS", "pass_to_pass")}
"""Column names many coding task datasets share (the SWE-bench layout): used when the mapping names none."""
MAPPING_KEYS = ("id", "instruction", "image", "workdir", "setup", "reference", "reference_reverse", "test_patch",
                "fail_to_pass", "pass_to_pass", "test_command", "timeout")
PYTEST = ("if [ -f /opt/miniconda3/bin/activate ]; then . /opt/miniconda3/bin/activate testbed; fi; "
          "python -m pytest -p no:cacheprovider -rA {tests}")
"""The test command when the tests are pytest ids and the mapping names none (SWE-bench images keep their Python
in a conda env called testbed; other images have it on the PATH)."""


def render(template: str, row: dict[str, Any]) -> str:
    """``{column}`` from the row, with ``{column|replace:old:new}`` and ``{column|lower}``."""
    def one(m: re.Match) -> str:
        col, *ops = m.group(1).split("|")
        if col not in row:
            raise HubError(f"no column {col!r} (columns: {', '.join(sorted(row))[:300]})")
        v = str(row[col])
        for op in ops:
            name, *args = op.split(":")
            if name == "replace" and len(args) == 2:
                v = v.replace(args[0], args[1])
            elif name == "lower":
                v = v.lower()
            else:
                raise HubError(f"unknown template step {op!r}: use replace:old:new or lower")
        return v
    return re.sub(r"\{([^{}]+)\}", one, template)


def _tests(v: Any) -> list[str]:
    if isinstance(v, str):
        import json

        try:
            v = json.loads(v) if v.strip().startswith("[") else [t for t in v.split() if t]
        except ValueError:
            v = [t for t in v.split() if t]
    return [str(t) for t in (v or [])]


def mapping_for(columns: list[str], given: dict[str, Any] | None) -> dict[str, Any]:
    """The mapping to use: what was given, the rest from the shared column names. A column name alone means
    that column (``"patch"``); anything with braces is a template (``"swebench/sweb.eval.x86_64.{instance_id}"``)."""
    given = dict(given or {})
    bad = [k for k in given if k not in MAPPING_KEYS]
    if bad:
        raise HubError(f"unknown mapping keys {', '.join(bad)}; the keys are {', '.join(MAPPING_KEYS)}")
    out: dict[str, Any] = {}
    for key, names in SWE_DEFAULTS.items():
        col = next((c for c in names if c in columns), None)
        if col:
            out[key] = col
    out.update({k: v for k, v in given.items() if v not in (None, "")})
    missing = [k for k in ("id", "instruction", "image", "reference") if not out.get(k)]
    if missing:
        raise HubError(f"say which columns give {', '.join(missing)} in mapping (a column name, or a template such as "
                       f"\"{{{columns[0]}}}\"); the columns are " + ", ".join(columns)[:400])
    if not (out.get("fail_to_pass") or out.get("test_command")):
        raise HubError("say how an answer is checked: a column of tests that must pass (fail_to_pass) or a "
                       "test_command; the columns are " + ", ".join(columns)[:400])
    return out


def _value(spec: Any, row: dict[str, Any]) -> Any:
    """A column's value, or a template filled from the row."""
    if not isinstance(spec, str):
        return spec
    return render(spec, row) if "{" in spec else row.get(spec)


def _literal(spec: Any, row: dict[str, Any]) -> str:
    """A setting given as is (a path, a command), with ``{column}`` filled in when it has any."""
    return render(spec, row) if isinstance(spec, str) and "{" in spec else str(spec)


def row_task(row: dict[str, Any], m: dict[str, Any], dest_root: Path, dataset: str) -> Path:
    """One row as a Harbor task folder: its image (and setup), its instruction, the reference diff as the
    solution, and a verifier that puts the tests in place and runs them."""
    import json
    import shlex

    tid = re.sub(r"[^A-Za-z0-9_.-]+", "-", str(_value(m["id"], row) or "")).strip("-.")
    if not tid:
        raise HubError("the row has no id")
    instruction, image, ref = (str(_value(m[k], row) or "") for k in ("instruction", "image", "reference"))
    if not instruction.strip() or not image.strip() or "diff --git" not in ref and "--- " not in ref:
        raise HubError(f"{tid}: " + ("no instruction" if not instruction.strip() else "no image" if not image.strip()
                                      else "its reference is not a diff"))
    workdir = _literal(m.get("workdir") or "/testbed", row)
    must = _tests(_value(m["fail_to_pass"], row)) if m.get("fail_to_pass") else []
    if m.get("fail_to_pass") and not must:
        raise HubError(f"{tid}: no tests that must pass")
    tests = must + (_tests(_value(m["pass_to_pass"], row)) if m.get("pass_to_pass") else [])
    if m.get("test_command"):  # {tests} is the tests' place, not a column
        command = _literal(str(m["test_command"]).replace("{tests}", "\0"), row).replace("\0", "{tests}")
    else:
        command = PYTEST if tests and all("::" in t or t.endswith(".py") for t in tests) else ""
    if not command:
        raise HubError(f"{tid}: its tests are not pytest ids, so say the test_command (with {{tests}} for them)")
    d = dest_root / tid
    if d.exists():
        shutil.rmtree(d)
    for sub in ("environment", "tests", "solution"):
        (d / sub).mkdir(parents=True)
    timeout = float(m.get("timeout") or 1800)
    (d / "task.toml").write_text(
        'version = "1.0"\n\n[metadata]\n'
        f"source = {json.dumps(dataset)}\ninstance_id = {json.dumps(tid)}\n"
        f"repository = {json.dumps(str(row.get('repo') or row.get('repo_name') or ''))}\n"
        f'category = "debugging"\n\n[verifier]\ntimeout_sec = {timeout}\n\n[agent]\ntimeout_sec = {timeout}\n')
    (d / "instruction.md").write_text(instruction.strip() + "\n")
    setup = "".join(f"RUN {_literal(s, row)}\n" for s in
                    ([m["setup"]] if isinstance(m.get("setup"), str) else m.get("setup") or []))
    (d / "environment" / "Dockerfile").write_text(f"FROM {image.strip()}\nWORKDIR {workdir}\n{setup}")
    (d / "solution" / "reference.diff").write_text(ref if ref.endswith("\n") else ref + "\n")
    (d / "solution" / "solve.sh").write_text(
        f"#!/bin/bash\nset -e\ncd {shlex.quote(workdir)}\n"
        f"git apply {'-R ' if m.get('reference_reverse') else ''}--whitespace=nowarn /solution/reference.diff\n")
    test_patch = str(_value(m["test_patch"], row) or "") if m.get("test_patch") else ""
    (d / "tests" / "test.patch").write_text(test_patch)
    (d / "tests" / "tests.txt").write_text("\n".join(tests) + "\n")
    run = command.replace("{tests}", '"${TESTS[@]}"')
    (d / "tests" / "test.sh").write_text(
        "#!/bin/bash\nmkdir -p /logs/verifier\necho 0 > /logs/verifier/reward.txt\n"
        f"cd {shlex.quote(workdir)} || exit 0\n"
        "if [ -s /tests/test.patch ]; then\n"
        "  # the tests as the dataset wrote them, whatever the attempt did to those files\n"
        "  for f in $(grep -E '^\\+\\+\\+ b/' /tests/test.patch | sed 's#^+++ b/##'); do\n"
        '    git checkout -q HEAD -- "$f" 2>/dev/null || rm -f "$f"\n  done\n'
        "  git apply --whitespace=nowarn /tests/test.patch || exit 0\nfi\n"
        "mapfile -t TESTS < /tests/tests.txt\n"
        f"{run}\n"
        "if [ $? -eq 0 ]; then echo 1 > /logs/verifier/reward.txt; fi\n")
    return d


def hf_rows(dataset: str, *, config: str | None, split: str | None, limit: int, where: str | None = None,
            fetch: Any = None) -> list[dict[str, Any]]:
    """Rows of a Hugging Face dataset through its viewer (no download of the whole dataset)."""
    import urllib.parse

    from opentrain.data.datasets import HF_ROWS, DatasetError, _get_json
    from opentrain.data.traces.public import read_rows

    fetch = fetch or (lambda url: _get_json(url, timeout=120))
    try:
        splits = (fetch(f"{HF_ROWS}/splits?dataset={urllib.parse.quote(dataset)}") or {}).get("splits") or []
        pick = [s for s in splits if (not config or s["config"] == config) and (not split or s["split"] == split)]
        if not pick:
            raise HubError(f"no viewable split {config or '*'}/{split or '*'} in {dataset} on Hugging Face")
        s = next((x for x in pick if x["split"] == "train"), pick[0])
        rows, _ = read_rows(dataset, config=s["config"], split=s["split"], limit=limit, where=where, fetch=fetch)
    except DatasetError as exc:
        raise HubError(str(exc)) from None
    return rows


def rows_to_folders(rows: list[dict[str, Any]], mapping: dict[str, Any] | None, dest: Path,
                    dataset: str) -> tuple[list[Path], list[dict[str, str]], dict[str, Any]]:
    """(task folders, rows that did not convert with why, the mapping used)."""
    if not rows:
        raise HubError(f"no rows read from {dataset}")
    m = mapping_for(sorted({k for r in rows for k in r}), mapping)
    folders, bad = [], []
    for r in rows:
        try:
            folders.append(row_task(r, m, dest, dataset))
        except HubError as exc:
            bad.append({"row": str(r.get(m["id"]) if isinstance(m["id"], str) and "{" not in m["id"] else "?"),
                        "why": str(exc)})
    return folders, bad, m
