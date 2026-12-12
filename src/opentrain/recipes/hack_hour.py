"""Create a chat-local RL draft from one fresh group of Qwen attempts."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

from opentrain.data.tasks import HeldoutStore, Store
from opentrain.kernel.runspace import training_set

BASE = "Qwen/Qwen3.5-4B"
FORMAT = "hack-hour-agent-rl"


def choose(state: Path, requested: list[str] | None) -> list[str]:
    from opentrain.data.tasks import is_judged_task
    from opentrain.recipes.service import ToolError

    store = Store(state)
    held = HeldoutStore(state)
    if not held.ids():
        raise ToolError("Seal the evaluation with tasks pick first.")
    if requested and (len(requested) > 4 or len(set(requested)) != len(requested)):
        raise ToolError("Choose up to four distinct training tasks.")
    eligible = []
    for task_id in requested or store.ids():
        if task_id in held or task_id not in store:
            raise ToolError("Only training task IDs can be sampled.")
        controls = store.controls(task_id)
        if controls and controls.valid and not controls.weak and not is_judged_task(store.get(task_id)):
            eligible.append(task_id)
        elif requested:
            raise ToolError(f"{task_id} needs passing reference and failing no-op controls.")
    if not eligible:
        raise ToolError("No verified training tasks left. Generate more tasks before sampling.")
    return eligible


def eligible(state: Path) -> list[str]:
    """Training tasks a practice round may try: verified by their controls, graded by tests, never sealed."""
    from opentrain.data.tasks import is_judged_task

    store, held = Store(state), HeldoutStore(state)
    out = []
    for task_id in store.ids():
        controls = store.controls(task_id)
        if (task_id not in held and controls and controls.valid and not controls.weak
                and not is_judged_task(store.get(task_id))):
            out.append(task_id)
    return out


ROUNDS = {"rounds": 4, "tasks_per_round": 8, "attempts": 4, "learning_rate": 3e-5, "calibrate_cap": 16}
"""The Hack Hour recipe: round 1 tries up to 16 tasks 4 times each (calibration that also trains), rounds 2-4
try 8 of the tasks it found both passed and failed, 4 times each, each round one update on the newest adapter.
Learning rate: on 12 Dec one update at 1e-4 on 19 transcripts cut sealed passes from 81% to 71% (it learned to
stop without a fix); 3e-5 is the rate a single update left unharmed."""


def difficulty(task):
    """A coarse prior only. The first pair of tasks determines where to look next."""
    meta = task.meta or {}
    knobs = meta.get("knobs") or {}
    if meta.get("source") == "replay":
        return 2 if meta.get("tier") == "easy" and len(meta.get("files") or []) <= 1 else 3
    if knobs.get("bugs", 1) > 1:
        return 2
    return 0 if knobs.get("error_shown") else 1


def outcomes(attempts):
    from opentrain.recipes.backends.harbor_rl import graded

    groups = {}
    incomplete = set()
    for a in attempts:
        group = groups.setdefault(a.task_id, [])
        if graded(a):
            group.append(a.passed)
        else:
            incomplete.add(a.task_id)
    return {key: ("incomplete" if key in incomplete or len(vals) not in (2, 4) else "all passed" if all(vals)
                  else "mixed" if any(vals) else "all failed") for key, vals in groups.items()}


def calibrate(tasks, sample, cancelled, log):
    """Spend at most the original eight attempts. Never probe the sealed set."""
    from opentrain.data.tasks import task_source
    from opentrain.recipes.service import ToolError

    pool = list(tasks)
    selected = []
    attempts = []
    targets = [1, 2]
    for wave in range(2):
        if not pool:
            break
        if cancelled and cancelled():
            raise ToolError("Practice cancelled.")
        batch = []
        for target in targets:
            if not pool:
                break
            def rank(t, target=target):
                meta = t.meta or {}
                return (abs(difficulty(t) - target),
                        bool(meta.get("file")) and any(meta["file"] == u.meta.get("file") for u in selected),
                        t.instruction_source != "session", task_source(t) != "replay", t.task_id)

            task = min(pool, key=rank)
            pool.remove(task)
            selected.append(task)
            batch.append(task)
            origin = task_source(task)
            prompt = task.instruction_source or ("generated" if origin == "generated" else "unknown")
            log(f"Round {wave + 1} {task.task_id} {origin} "
                f"prompt={prompt} difficulty={difficulty(task)} target={target}")
        result = sample(batch)
        attempts.extend(result)
        verdicts = outcomes(result)
        # A split at the same estimated difficulty is worth probing twice more.
        # Keep all four attempts, including the initial failures, in each group.
        if (wave == 0 and len(batch) == 2 and difficulty(batch[0]) == difficulty(batch[1])
                and set(verdicts.values()) == {"all passed", "all failed"}):
            log("Same difficulty, opposite results. Sampling both tasks twice more.")
            if cancelled and cancelled():
                raise ToolError("Practice cancelled.")
            attempts.extend(sample(batch))
            break
        targets = []
        for task in batch:
            verdict = verdicts.get(task.task_id, "incomplete")
            log(f"{task.task_id} {verdict}")
            shift = {"all passed": 1, "all failed": -1}.get(verdict, 0)
            targets.append(max(0, min(3, difficulty(task) + shift)))
        if all(verdicts.get(t.task_id, "incomplete") == "incomplete" for t in batch):
            break
    return attempts


def draft(state, run_id, attempts, efficiency, log):
    from opentrain.data.traces.scrub import _scrub_value
    from opentrain.kernel.state import write_json
    from opentrain.recipes.backends.harbor_rl import advantages, graded, task_reward
    from opentrain.recipes.backends.modal_rl import rows_for
    from opentrain.recipes.service import ToolError

    data, manifest = training_set(state, run_id)
    verdicts = outcomes(attempts)
    for key, verdict in verdicts.items():
        log(f"{key} final group: {verdict}")
    mixed = [a for a in attempts if verdicts[a.task_id] == "mixed"]
    scored, counts = advantages(mixed, efficiency=efficiency)
    counts.update(outcomes=verdicts, tasks=len(verdicts),
                  masked=sum(not graded(a) for a in attempts),
                  flat_tasks=sum(v.startswith("all") for v in verdicts.values()))
    weights = {id(a): w for a, w in scored}
    for a in attempts:
        if not graded(a) or (efficiency and a.passed and not a.tokens_out):
            log(f"{a.task_id} masked")
            continue
        r = task_reward(a.passed, a.tokens_out or 0, efficiency)
        log(f"{a.task_id} {'PASS' if a.passed else 'FAIL'}  {a.tokens_out} output tokens  "
            f"reward {r:.4f}  advantage {weights.get(id(a), 0.0):+.4f}")
    if not scored:
        raise ToolError(f"No reward variation in complete groups. No update prepared. Results: {verdicts}")
    store = Store(state)
    ids = sorted({a.task_id for a, _ in scored})
    if any(i in HeldoutStore(state) or i not in store for i in ids):
        raise ToolError("Training split changed while sampling.")
    rows = rows_for(scored)
    if len(rows) != len(scored):
        raise ToolError("A transcript was lost. Refusing an unbalanced update.")
    content = "".join(json.dumps(_scrub_value(r)) + "\n" for r in rows)
    data.parent.mkdir(parents=True, exist_ok=True)
    with data.open("x") as f:
        f.write(content)
    write_json(manifest, {"format": FORMAT, "base_model": BASE, "efficiency": efficiency,
                          "sha256": hashlib.sha256(content.encode()).hexdigest(), "examples": len(rows),
                          "tasks": [{"task_id": i, "task_digest": store.get(i).digest()} for i in ids]})
    return {"examples": len(rows), **counts}


def validate(data: Path, manifest: dict) -> None:
    from opentrain.recipes.service import ToolError

    if hashlib.sha256(data.read_bytes()).hexdigest() != manifest.get("sha256"):
        raise ToolError("RL draft changed. Start a fresh practice round.")
    weights = [json.loads(line)["advantage"] for line in data.read_text().splitlines()]
    if not weights or not min(weights) < 0 < max(weights) or abs(sum(weights)) > len(weights) * 1e-6:
        raise ToolError("Expected a centered group with positive and negative weights.")
