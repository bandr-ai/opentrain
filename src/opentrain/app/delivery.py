"""The deliverable: what a person needs to use the model, written from the record whenever it changes.

    <project>/opentrain-delivery/README.md      the models, where each one is, how to try it, what it was made
                                                from, every score OpenTrain recorded for it, and the spend
    <project>/opentrain-delivery/delivery.json  the same facts as data

``refresh`` is called whenever a version is added, named, scored, gated or put live, or a finished job or eval used
weights that are not a version (``registry.changed``, ``evals.candidates``), so a usable deliverable exists from
the first model on, however the run ends. It states facts only: which version the
gate put live (if any), and per dataset and test which version holds the best recorded score in that metric's
direction. Which model to hand over is the agent's and the person's call; the agent's own README sits beside it.

A folder of that name that OpenTrain did not write (no ``delivery.json`` with ``"by": "opentrain"``) is left
untouched, and nothing is written.
"""

from __future__ import annotations

import json
import shlex
import time
from pathlib import Path
from typing import Any

FOLDER = "opentrain-delivery"



def _shown_name(label):
    from opentrain.evals.candidates import shown_name

    return shown_name(label)

def where(state: Path) -> Path | None:
    """The deliverable's folder for the project ``state`` belongs to; None when the project's folder is not known."""
    from opentrain.kernel.home import info

    state = Path(state)
    if state.name == ".opentrain":
        return state.parent / FOLDER
    root = info(state).get("root")
    return Path(root) / FOLDER if root else None


def _scores(state: Path, names: dict[str, str]) -> dict[str, list[dict[str, Any]]]:
    """Per version: its newest recorded eval on each dataset, split and test, under any name it is recorded under."""
    from opentrain.evals.datasets import _cancelled, _records
    from opentrain.evals.registry import version_of
    from opentrain.kernel import metric

    out: dict[str, dict[tuple[Any, ...], dict[str, Any]]] = {}
    for r in _records(state):  # newest first: the first of each key is the newest
        v = version_of(r, names)
        if not v or _cancelled(r):
            continue
        s = r.get("summary") or {}
        key = (r.get("dataset"), r.get("split"), r.get("slice"), r.get("test"))
        if key in out.setdefault(v, {}):
            continue
        out[v][key] = {"eval": r["id"], "dataset": r.get("dataset"), "split": r.get("slice") or r.get("split"),
                       "test": r.get("test"), "recorded_as": _shown_name(r.get("target")),
                       "value": metric.value(r), "metric": s.get("metric") or "mean score",
                       "higher_is_better": metric.higher_better(r),
                       "graded": s.get("graded"), "time": r.get("time"),
                       **({"not_comparable": s["mismatch"]} if s.get("mismatch") else {})}
    return {v: list(d.values()) for v, d in out.items()}


def _try(v: Any, project: Path) -> list[str]:
    """Commands that answer with ``v``: OpenTrain's model server (every version, by name), and loading its weights
    where they are."""
    state = shlex.quote(str(project))
    body = json.dumps({"model": f"opentrain/{v.version}", "messages": [{"role": "user", "content": "<your input>"}]})
    out = [f"opentrain model serve --state {state}   # then, in another terminal:",
           f"curl -s http://127.0.0.1:8377/v1/chat/completions -H 'Content-Type: application/json' -d "
           f"{shlex.quote(body)}"]
    ck = v.checkpoint or ""
    peft = ("python -c \"from transformers import AutoModelForCausalLM, AutoTokenizer; from peft import PeftModel; "
            f"m = PeftModel.from_pretrained(AutoModelForCausalLM.from_pretrained('{v.base_model}'), '{{}}')\"")
    if v.is_prompt:
        out.append(f"# {v.version} is a system prompt on {ck}: the prompt is in `opentrain model ls --json --state "
                   f"{state}`")
    elif v.backend == "local" and ck:
        out.append(peft.format(ck))
    elif ck.startswith("modal://"):
        job = ck.removeprefix("modal://")
        out.append(f"modal volume get opentrain adapters/{job} ./{v.version}")
        out.append(peft.format(f"./{v.version}"))
    elif ck.startswith("modal-volume://"):
        rel = ck.removeprefix("modal-volume://")
        out.append(f"modal volume get opentrain {rel} ./{v.version}")
        out.append(peft.format(f"./{v.version}"))
    elif ck.startswith("hf-lora://"):
        out.append(peft.format(ck.removeprefix("hf-lora://")))
    elif ck.startswith("hf://"):
        out.append("python -c \"from transformers import AutoModelForCausalLM; "
                   f"AutoModelForCausalLM.from_pretrained('{ck.removeprefix('hf://')}')\"")
    return out


def _leaders(scores: dict[str, list[dict[str, Any]]]) -> list[dict[str, Any]]:
    """Per dataset, split and test: the version with the best recorded score in the metric's direction (none named
    where no record gives the direction, or where a score is marked not comparable)."""
    by: dict[tuple[Any, ...], list[tuple[str, dict[str, Any]]]] = {}
    for v, rows in scores.items():
        for s in rows:
            if isinstance(s.get("value"), (int, float)) and not s.get("not_comparable"):
                by.setdefault((s["dataset"], s["split"], s.get("test"), s["metric"]), []).append((v, s))
    out = []
    for (dataset, split, test, m), found in by.items():
        ways = {s["higher_is_better"] for _, s in found}
        if len(ways) != 1 or None in ways:
            continue
        higher = ways.pop()
        v, s = max(found, key=lambda f: f[1]["value"] if higher else -f[1]["value"])
        out.append({"dataset": dataset, "split": split, "test": test, "metric": m, "version": v, "value": s["value"],
                    "higher_is_better": higher, "eval": s["eval"], "versions_scored": len(found)})
    return out


def trained_on(state: Path, v: Any) -> str | None:
    """What version ``v`` was trained on, from its training evidence only: the manifest of the training set its
    own job froze (the dataset it was built from, its rows and their sources), the training files declared when
    outside weights were registered, or that a prompt version had no training. Never ``Version.dataset``, which
    is the dataset a version is linked to (judged on, or made for), not what it learned from. None when no
    evidence says."""
    o = v.origin or {}
    if v.is_prompt:
        return "no training: a prompt version" + (f", written on dataset {v.dataset}" if v.dataset else "")
    if o.get("kind") == "average":
        return f"no training of its own: the average of {', '.join(o.get('of') or [])}"
    if o and o.get("kind") != "rl_update":
        data = o.get("data") or {}
        if data:
            return f"{data.get('rows')} rows declared from {', '.join(data.get('files') or [])}"
        return "weights made outside OpenTrain; their training data was not declared"
    from opentrain.kernel.integrity import _snapshot

    snap = _snapshot(Path(state), v.run_id, v.training_job_id, v.checkpoint or "")
    data = Path(snap["data"]) if snap and snap.get("data") else None
    if data is None:
        return "trained by OpenTrain; the record of its training set was not found" if v.run_id else None
    try:
        m = json.loads(data.with_name("manifest.json").read_text())
    except (OSError, ValueError):
        m = {}
    rows = m.get("examples")
    srcs = m.get("sources") if isinstance(m.get("sources"), dict) else {}
    built = (f"{rows} rows" if rows is not None else "a training set") + (
        f" built from dataset {m['dataset']}" if m.get("dataset") else "")
    if len(srcs) > 1 or (srcs and m.get("dataset") not in srcs):
        built += " (" + ", ".join(f"{k}: {n}" for k, n in srcs.items()) + ")"
    return f"{built}; frozen with its job at {data}"


def facts(state: Path) -> dict[str, Any]:
    """Everything the deliverable states, from the registry, the eval records and the spend ledger."""
    from opentrain.evals.registry import Registry
    from opentrain.kernel.spend import summary

    reg = Registry(state)
    names = reg.names_map()
    cur = reg.current()
    scores = _scores(state, names)
    project = where(state)
    project = project.parent if project else Path(state)
    versions = []
    for v in reg.versions():
        o = v.origin or {}
        versions.append({
            "version": v.version, "decision": v.decision, "live": bool(cur and cur.version == v.version),
            "base_model": v.base_model, "backend": v.backend, "location": v.checkpoint,
            "trained_on": trained_on(state, v), "origin": o.get("source"), "names": v.names or [], "created_at": v.created_at,
            "scores": scores.get(v.version, []), "try": _try(v, project)})
    try:
        spent = summary(Path(state), None)
    except Exception:  # noqa: BLE001 - the deliverable goes without the spend line
        spent = None
    from opentrain.evals.candidates import listed

    return {"by": "opentrain", "updated_at": time.time(), "live": cur.version if cur else None,
            "best_recorded": _leaders(scores), "versions": versions, "candidates": [{k: v for k, v in c.items() if k != "key"} for c in listed(state)], "spend": spent}


def _num(x: Any) -> str:
    return f"{x:.4g}" if isinstance(x, (int, float)) else "-"


def render(f: dict[str, Any]) -> str:
    lines = ["# Models from this project", "",
             "Written by OpenTrain from its record each time a model version is added, scored, gated or put live. "
             "Every score under a version is an eval OpenTrain recorded (eval ids given).", ""]
    if f["live"]:
        v = next(x for x in f["versions"] if x["version"] == f["live"])
        lines += [f"**Live (promoted by the gate): {v['version']}**, {v['base_model']}, at `{v['location']}`.", ""]
    else:
        lines += ["**No version has been promoted by the gate yet.** Every version so far is listed below.", ""]
    if f["best_recorded"]:
        lines += ["## Best recorded score per test", ""]
        for b in f["best_recorded"]:
            way = "higher" if b["higher_is_better"] else "lower"
            lines.append(f"- {b['dataset']} ({b['split']}{', ' + b['test'] if b.get('test') else ''}): "
                         f"{b['version']} with {b['metric']} {_num(b['value'])} ({way} is better; "
                         f"{b['versions_scored']} version(s) scored; eval {b['eval']})")
        lines.append("")
    for v in reversed(f["versions"]):
        lines += [f"## {v['version']}" + (" (live)" if v["live"] else ""), "",
                  f"- Gate: {v['decision'] or 'not gated'}",
                  f"- Base model: {v['base_model']}; backend {v['backend']}",
                  f"- Where: `{v['location']}`" + (f" (given as {v['origin']})" if v.get("origin") else "")]
        if v.get("trained_on"):
            lines.append(f"- Trained on: {v['trained_on']}")
        if v["names"]:
            lines.append(f"- Also recorded as: {', '.join(v['names'])}")
        if v["scores"]:
            lines.append("- Recorded scores:")
            for s in v["scores"]:
                way = {True: ", higher is better", False: ", lower is better"}.get(s["higher_is_better"], "")
                lines.append(f"  - {s['dataset']} {s['split']}: {s['metric']} {_num(s['value'])}{way}"
                             + (f" over {s['graded']} rows" if s.get("graded") else "")
                             + (f" (recorded as {s['recorded_as']})" if s["recorded_as"] and s["recorded_as"] != v["version"] else "")
                             + (f" (not comparable: {s['not_comparable']})" if s.get("not_comparable") else "")
                             + f", eval {s['eval']}")
        else:
            lines.append("- Recorded scores: none yet")
        lines += ["- Try it:", "", "```sh", *v["try"], "```", ""]
    if f.get("candidates"):
        lines += ["## Model folders jobs wrote, not versions", "",
                  "Folders of weights that an OpenTrain job wrote, however it ended (from the job's record of the files it "
                  "created or changed). They are not registry versions: not gated and not served. A score is listed "
                  "only from an eval that named the folder as its model.", ""]
        for c in f["candidates"]:
            lines += [f"### `{c['where']}`", "", f"- {c['kind']}, base {c.get('base') or 'not named in its config'}"]
            for u in c["used_by"]:
                if u.get("by") == "eval":
                    lines.append(f"- Eval {u['eval']}" + (f" (recorded as {u['recorded_as']})" if u.get("recorded_as") else "")
                                 + f" on {u.get('dataset')} "
                                 f"{u.get('split')}: mean score {_num(u.get('mean_score'))} over {u.get('graded')} rows")
                else:
                    when = time.strftime("%Y-%m-%d %H:%M", time.localtime(u["ended"])) if u.get("ended") else "?"
                    lines.append(f"- Written by job {u.get('job')} ({u.get('title')}), ended {when}"
                                 + (f"; the job did not finish cleanly ({u['job_state'].replace('_', ' ')}): the folder may be incomplete"
                                    if u.get("job_state") not in (None, "succeeded") else ""))
            lines.append("")
    sp = f.get("spend")
    if sp:
        lines += ["## Spend", "", f"${sp['total_usd']:.2f} recorded for this project (GPU ${sp['gpu_usd']:.2f}, API "
                  f"${sp['api_usd']:.2f})" + (f"; ${sp['running_usd']:.2f} of it is running work at its estimate"
                                             if sp.get("running_usd") else ""), ""]
    return "\n".join(lines)


def refresh(state: Path) -> Path | None:
    """Write the deliverable again from the record; its folder, or None when nothing was written (no version yet,
    no known project folder, or a folder of that name OpenTrain did not write)."""
    from opentrain.evals.registry import Registry

    state = Path(state)
    out = where(state)
    from opentrain.evals.candidates import listed

    if out is None or not (((state / "models" / "registry.json").exists() and Registry(state).versions())
                           or listed(state)):
        return None
    if not out.parent.is_dir():
        return None
    mark = out / "delivery.json"
    if out.exists():
        try:
            ours = json.loads(mark.read_text()).get("by") == "opentrain"
        except (OSError, ValueError, AttributeError):
            ours = False
        if not ours:
            return None
    f = facts(state)
    out.mkdir(exist_ok=True)
    for name, body in (("README.md", render(f)), ("delivery.json", json.dumps(f, indent=1, default=str))):
        tmp = out / f".{name}.tmp"
        tmp.write_text(body)
        tmp.replace(out / name)
    return out


def line(state: Path) -> str:
    """One line for a report: where the deliverable is and what it says is live."""
    out = where(Path(state))
    if out is None or not (out / "README.md").is_file():
        return ""
    try:
        f = json.loads((out / "delivery.json").read_text())
    except (OSError, ValueError):
        return ""
    live = f.get("live")
    return (f"OpenTrain's deliverable (written from the record): {out / 'README.md'}, "
            + (f"live version {live}" if live else "no version promoted by the gate")
            + f", {len(f.get('versions') or [])} version(s) listed with location, try commands and recorded scores"
            + (f", and {len(f['candidates'])} model folder(s) finished jobs wrote that are not versions"
               if f.get("candidates") else "") + ".")
