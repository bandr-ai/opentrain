"""Executed by Harbor's Python 3.12 environment, not imported by OpenTrain.

Attach public lifecycle hooks to the pinned Harbor Job while retaining its CLI's
configuration and environment handling. Only an allowlist of scalar evidence is
sent over the event channel; never prompts, trajectories, credentials or errors.
"""
from __future__ import annotations

import hashlib
import hmac
import json
import os
import sys
from pathlib import Path

PREFIX = "OPENTRAIN_EVENT "
SETUP_RETRIES = "OPENTRAIN_SETUP_RETRIES"


def never_started(result) -> bool:
    """The attempt ended in an error before its agent ran at all: its box did not build, start or take the agent (a
    download that timed out, a full disk, a slow registry). It says nothing about the model, whatever the error is
    called, so it can be tried again without favouring any answer."""
    return bool(result.exception_info) and result.agent_execution is None and not result.step_results


def main() -> None:
    # This file sits beside OpenTrain's harbor.py. Remove that script directory
    # so Python resolves the external Harbor package rather than our adapter.
    here = Path(__file__).resolve().parent
    sys.path[:] = [p for p in sys.path if Path(p or ".").resolve() != here]
    event_secret = os.environ.pop("OPENTRAIN_EVENT_SECRET", "")
    from harbor.job import Job
    from harbor.trial.hooks import TrialEvent

    original = Job.__init__
    tries = max(0, int(os.environ.pop(SETUP_RETRIES, "0") or 0))
    failed: dict[str, int] = {}  # attempt name -> setups that failed so far

    async def emit(event):
        result = event.result
        again = event.event == TrialEvent.END and never_started(result) and failed.get(event.trial_name, 0) < tries
        exc = result.exception_info
        rewards = getattr(result.verifier_result, "rewards", None) or {}
        record = {"id": str(event.trial_id), "task": event.task_name, "name": event.trial_name,
                  "event": "setup-again" if again else event.event.value, "at": event.timestamp.timestamp(),
                  "reward": rewards.get("reward"),
                  "error_type": exc.exception_type if exc else None}
        agent = getattr(result, "agent_result", None)
        for key, field in (("tokens_in", "n_input_tokens"), ("tokens_out", "n_output_tokens")):
            value = getattr(agent, field, None)  # sizes only: integers, never content
            if type(value) is int:
                record[key] = value
        payload = json.dumps(record)
        signature = hmac.new(event_secret.encode(), payload.encode(), hashlib.sha256).hexdigest()
        print(PREFIX + json.dumps({"payload": payload, "signature": signature}), file=sys.stderr, flush=True)

    def init(self, *args, **kwargs):
        original(self, *args, **kwargs)
        for event in TrialEvent:
            self.add_hook(event, emit)

    Job.__init__ = init
    if tries:
        import asyncio
        import shutil

        from harbor.trial.queue import TrialQueue

        run_once = TrialQueue._execute_trial_with_retries

        async def run(self, config):
            while True:
                result = await run_once(self, config)
                n = failed.get(result.trial_name, 0)
                if not never_started(result) or n >= tries:
                    return result
                failed[result.trial_name] = n + 1
                shutil.rmtree(Path(config.trials_dir) / result.trial_name, ignore_errors=True)
                await asyncio.sleep(min(60, 10 * 2 ** n))

        TrialQueue._execute_trial_with_retries = run
    from harbor.cli.main import app

    app()


if __name__ == "__main__":
    main()
