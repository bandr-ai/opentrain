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


def main() -> None:
    # This file sits beside OpenTrain's harbor.py. Remove that script directory
    # so Python resolves the external Harbor package rather than our adapter.
    here = Path(__file__).resolve().parent
    sys.path[:] = [p for p in sys.path if Path(p or ".").resolve() != here]
    event_secret = os.environ.pop("OPENTRAIN_EVENT_SECRET", "")
    from harbor.job import Job
    from harbor.trial.hooks import TrialEvent

    original = Job.__init__

    async def emit(event):
        result = event.result
        exc = result.exception_info
        rewards = getattr(result.verifier_result, "rewards", None) or {}
        record = {"id": str(event.trial_id), "task": event.task_name, "name": event.trial_name,
                  "event": event.event.value, "at": event.timestamp.timestamp(),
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
    from harbor.cli.main import app

    app()


if __name__ == "__main__":
    main()
