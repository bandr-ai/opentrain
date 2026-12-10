"""The evaluator in its own process: ``python -m opentrain.evals.process --state S --version V``.

The server starts this for every ``eval_request``. It is the one process that reads held-out
tasks; it scores the version (each attempt runs sandboxed in a fresh worktree), counts the
request against the run's eval cap, saves the scores, and prints only pass/fail and time per task
id as JSON on stdout. Nothing else crosses back.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="opentrain-evaluate")
    ap.add_argument("--state", required=True)
    ap.add_argument("--version", required=True)
    ap.add_argument("--run")
    ap.add_argument("--trainer", help="the chat's trainer (default: the Trainfile's)")
    ap.add_argument("--base-model", help="the chat's base model (default: the Trainfile's)")
    a = ap.parse_args(argv)
    from opentrain.kernel.experiments import Observer
    from opentrain.kernel.progress import observing, reporting
    from opentrain.recipes.service import RunService as Server
    from opentrain.recipes.service import ToolError

    state = Path(a.state)
    observer = Observer(lambda exp: print("OPENTRAIN_PROGRESS " + json.dumps(exp), file=sys.stderr, flush=True))
    try:
        with (reporting(None), observing(observer)):  # the job log, line by line
            srv = Server(state, "evaluator", a.run, _trainfile(state, a.trainer, a.base_model))
            out = srv.t_eval_request(a.version)
    except ToolError as exc:
        observer({"event": "settled"})
        print(json.dumps({"error": str(exc)}))
        return 2
    keep = {k: out[k] for k in out if k != "per_task"}
    keep["per_task"] = [{"task_id": t["task_id"], "passed": t["passed"], "graded": t.get("graded", True), "seconds": t["seconds"]}
                        for t in out.get("per_task", [])]
    print(json.dumps(keep))
    return 0


def _trainfile(state: Path, trainer: str | None, base_model: str | None):
    """The project's rules with the chat's trainer and base model: the model scored is the one the chat trains."""
    from dataclasses import replace

    from opentrain.kernel.home import repo_of
    from opentrain.kernel.trainfile import for_project
    from opentrain.recipes.service import ToolError

    tf = for_project(repo_of(state))
    tf = replace(tf, trainer=trainer or tf.trainer, base_model=base_model or tf.base_model)
    if not tf.allows(tf.base_model):
        raise ToolError(f"base model {tf.base_model!r} is not one of the allowed models in the Trainfile "
                        f"({', '.join(tf.allowed_models)}). Pick an allowed one with `cook trainer`.")
    return tf


if __name__ == "__main__":
    sys.exit(main())
