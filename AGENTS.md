# Working on OpenTrain

For coding agents. How to build and test is in [CONTRIBUTING.md](CONTRIBUTING.md).

## Before you write
- Read the open pull requests (`gh pr list`). If one edits what you are about to edit, read it first and say so to the person.
- Take names (page kinds, functions, settings, fields) from the code on `main`, not from a spec or a chat.

## A pull request is finished when `python scripts/pr_ready.py <number>` says ready
- Opening it is not the end. CI takes about five minutes: wait for it, then run the script. Run it again after each push.
- `FIX` lines are yours to fix now, also when `main` moved after you opened it.
- `NOTE` lines go in the description and in your last message, with what you did about each.
- Say what you did not try. If something was never run for real, that is the next thing to do, not a footnote.

## Code that calls a provider (Modal, RunPod, a model API)
- Look at what the provider really returns or raises before you write the code or its fake. A fake written from the
  code agrees with the code's mistake: `call_state` waited for Modal's `TimeoutError`, its fake raised that one, and
  Modal raises Python's.
- When a value must reach every call of one kind, search for all of them and add a test that fails on the next one
  without it.
- Work moved to a thread of its own loses its context variables (the job, its account): use `contextvars.copy_context()`.
