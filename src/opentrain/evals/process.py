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
    ap.add_argument("--serve-gpu", help="the chat's serving GPU; 'auto': none chosen, highest published peak first (default: the Trainfile's)")
    a = ap.parse_args(argv)
    from opentrain.kernel.experiments import Observer
    from opentrain.kernel.progress import observing, reporting
    from opentrain.recipes.service import RunService as Server
    from opentrain.recipes.service import ToolError

    state = Path(a.state)
    observer = Observer(lambda exp: print("OPENTRAIN_PROGRESS " + json.dumps(exp), file=sys.stderr, flush=True))
    try:
        from opentrain.kernel.progress import log_line

        # the job log, line by line: what the scoring code says (the model server's own log while it starts, a
        # crash), never task content, crosses back on its own prefix; nothing else of this process's stderr does
        with (reporting(log_line), observing(observer)):
            srv = Server(state, "evaluator", a.run, _trainfile(state, a.trainer, a.base_model, a.serve_gpu, a.version))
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


def _trainfile(state: Path, trainer: str | None, base_model: str | None, serve_gpu: str | None = None,
               version: str | None = None):
    """The project's rules with the chat's trainer, base model and serving GPU: the model scored is the one the chat
    trains, on the GPU it picked, so Before and After are served alike. With no base model named anywhere, the one
    ``version`` was trained from."""
    from dataclasses import replace

    from opentrain.kernel.home import repo_of
    from opentrain.kernel.trainfile import for_project
    from opentrain.recipes.service import ToolError

    tf = for_project(repo_of(state))
    tf = replace(tf, trainer=trainer or tf.trainer, base_model=base_model or tf.base_model or _trained_from(state, version))
    if serve_gpu:
        from opentrain.kernel.trainfile import AUTO_GPU

        tf = replace(tf, serve_gpu=None if serve_gpu.lower() in AUTO_GPU else serve_gpu)
    if tf.base_model and not tf.allows(tf.base_model):
        raise ToolError(f"base model {tf.base_model!r} is not one of the allowed models in the Trainfile "
                        f"({', '.join(tf.allowed_models)}). Pick an allowed one with `recipe trainer`.")
    return tf


def _trained_from(state: Path, version: str | None) -> str | None:
    from opentrain.evals.registry import Registry, RegistryError

    if not version or version == "base" or not (state / "models" / "registry.json").is_file():
        return None
    try:
        return Registry(state).get(version).base_model
    except RegistryError:
        return None


if __name__ == "__main__":
    sys.exit(main())
