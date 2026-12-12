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
        if len(eligible) == 4:
            break
    if not eligible:
        raise ToolError("No verified training tasks left. Generate more tasks before sampling.")
    return eligible


def draft(state, run_id, attempts, efficiency, log):
    from opentrain.data.traces.scrub import _scrub_value
    from opentrain.kernel.state import write_json
    from opentrain.recipes.backends.harbor_rl import advantages, graded, task_reward
    from opentrain.recipes.backends.modal_rl import rows_for
    from opentrain.recipes.service import ToolError

    data, manifest = training_set(state, run_id)
    scored, counts = advantages(attempts, efficiency=efficiency)
    weights = {id(a): w for a, w in scored}
    for a in attempts:
        if not graded(a) or (efficiency and a.passed and not a.tokens_out):
            log(f"{a.task_id} masked")
            continue
        r = task_reward(a.passed, a.tokens_out or 0, efficiency)
        log(f"{a.task_id} {'PASS' if a.passed else 'FAIL'}  {a.tokens_out} output tokens  "
            f"reward {r:.4f}  advantage {weights.get(id(a), 0.0):+.4f}")
    if not scored:
        raise ToolError("No reward variation. No update prepared. Try different verified training tasks.")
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
