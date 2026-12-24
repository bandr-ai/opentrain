---
name: data/history
description: Verified coding tasks from the repos' own commit history, when sessions alone yield too few. Each commit that changed code and its tests becomes a task, rewritten into the request a person would have typed.
---

# data/history

Few sessions end in a committed change with tests, so a laptop yields a handful of session tasks.
The repos those sessions touched hold many more such changes.

## Steps

1. `tasks from_history` (default repos: those the imported traces worked in; or `repos=[...]`).
   Every author's commits by default (`author` narrows it); `since` keeps it recent. `limit` (default 200)
   is per repo; answers of at most 150 lines by default (`max_lines`) in at most 5 files, so tasks stay short.
2. Each commit: environment = the repo at its parent; verifier = its test files at the commit, or,
   for a commit without test changes (verifier auto or judge), a judge comparing the attempt with the
   commit's change after `checks` pass;
   instruction = the commit message, stripped of the solution. `rewrite=true` rewrites it from the diff
   into the request a person would type. The rewrite calls claude-code/sonnet on the person's Claude login
   (no dollars, but it counts against their plan) and sends commit diffs to Claude, so only when the person
   agreed, as a `rewrite` plan step. It is certified like a
   session task (reference passes, doing nothing fails, a partial answer fails) before it counts.
3. Read the result: accepted, rejected with reasons. `environment` rejections mean the test command
   cannot run on this machine (missing deps): say which repo and what to install.
4. The held-out split refreshes: the newest ~30% of each repo's tested tasks. Judged tasks (no test
   changes) are training only, never sealed.

## Limits

A commit message may hide what the person really asked; the rewrite works from the diff too, and
the tests decide. `tasks rewrite` with `mode=check` reads each description against its tests and lists what they check
that it never says (`mode=complete` adds it); it sends the diffs to Claude, like `rewrite`. Very large commits, merges and test-only commits are skipped with the reason.
Certifying runs each repo's tests three times per commit: expect minutes per task.
