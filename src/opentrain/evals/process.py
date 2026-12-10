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
    a = ap.parse_args(argv)
    from opentrain.kernel.experiments import Observer
    from opentrain.kernel.progress import observing, reporting
    from opentrain.recipes.service import RunService as Server
    from opentrain.recipes.service import ToolError

    state = Path(a.state)
    observer = Observer(lambda exp: print("OPENTRAIN_PROGRESS " + json.dumps(exp), file=sys.stderr, flush=True))
    try:
        with (reporting(None), observing(observer)):  # the job log, line by line
            srv = Server(state, "evaluator", a.run)
            out = srv.t_eval_request(a.version)
    except ToolError as exc:
        observer({"event": "settled"})
        print(json.dumps({"error": str(exc)}))
        return 2
    except Exception as exc:  # noqa: BLE001 - only the serving errors below may say what they are
        from opentrain.recipes.backends.modal_backend import ModalError
        from opentrain.serve.serving import ServingError

        if not isinstance(exc, (ModalError, ServingError)):
            raise  # anything else may carry task content: it stays inside, as "evaluator diagnostic" lines
        # OpenTrain's own message about its model server (it cannot start, or answers with the wrong models):
        # no task text is in it, and without it a failed eval says nothing (2026-12-10, After, 25 minutes).
        observer({"event": "settled"})
        print(json.dumps({"error": f"the model server: {exc}"}))
        return 2
    keep = {k: out[k] for k in out if k != "per_task"}
    keep["per_task"] = [{"task_id": t["task_id"], "passed": t["passed"], "graded": t.get("graded", True), "seconds": t["seconds"]}
                        for t in out.get("per_task", [])]
    print(json.dumps(keep))
    return 0


if __name__ == "__main__":
    sys.exit(main())
