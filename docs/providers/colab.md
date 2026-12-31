# Google Colab

OpenTrain trains on Colab GPUs with the compute units of your own Google plan (Google AI, Colab Pro or pay as you
go). The trained adapter lands on your machine. Code: `src/opentrain/recipes/backends/colab_backend.py` (the worker
and the client) and `colab_agent.py` (runs inside the session).

## Set up

macOS and Linux, once:

```bash
uv tool install google-colab-cli    # Google's own command line for Colab
colab sessions                      # signs you in to Google
```

Then pick `colab` as the trainer. OpenTrain runs that command line and never sees your Google login. To use gcloud's
login instead, set `OPENTRAIN_COLAB_AUTH=adc`.

## What runs there

- **Methods:** SFT (agent traces with tool calls included), rejection sampling, on-policy distillation and RL, with
  OpenTrain's own loop.
- **GPUs:** T4, L4, G4 (RTX PRO 6000, 96 GB), A100-40GB, A100-80GB and H100. Which ones you get depends on your plan and
  on what Colab has free. When it refuses one, the next that holds the run is tried. Name one with `gpu`.
- **Sampling** uses vLLM, and transformers on a T4.
- **Serving:** Colab's terms do not allow a public model server, so nothing is served there. The adapter is in
  `.opentrain/models/<job>/adapter`: run, export or score it like a model trained on this machine
  ([local.md](local.md)).

## Lifecycle

- **Create:** a session named `opentrain-<job id>`, recorded in the run file and `gpus.json` before it is asked for.
- **While training:** the worker follows the run's events. If the connection drops, the run goes on and the worker
  connects again from the last event it saw.
- **Success, failure, cancel, or SIGTERM to the worker:** the session is stopped (`colab stop`).
- **Worker dead:** the next status check, a cancel or a server start stops the session.
- **Nobody collects the run:** the session ends itself an hour after training.
- **Colab does not confirm a start** (it timed out, or the worker was stopped while asking): the run says which new
  session may be its own and how to stop it. OpenTrain does not stop it for you, since it may be your notebook.
- **Your own notebooks** are never stopped.

## Limits

- Colab ends a session after 12 hours (24 on Pro+). Training saves and stops before
  `OPENTRAIN_COLAB_MAX_HOURS` (default 12), or before your units run out, and the adapter is downloaded.
- A run's saves are on its session, so `extra.resume_from` is refused. Train on Modal to keep saves on a volume.

## Billing

Colab bills compute units per hour of session. A run records the rate Colab reports for it (`colab usage`). Google
publishes no list of rates, so estimates use the last ones seen (`UNITS`). Dollars are units at Google's
pay-as-you-go price ($9.99 for 100), which is what a spend limit counts. Units that come with your plan are already
paid for.

## Check that nothing is running

```bash
opentrain gpus            # OpenTrain's view
colab sessions            # Colab's
colab stop -s <name>      # stop one
```
