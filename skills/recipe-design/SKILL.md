---
name: recipe/design
description: Before the first training run, design the recipe for the goal. A subagent keeps what the person said, searches datasets on Hugging Face and Kaggle and what papers measured, compares that with the recipes that already exist, and files one recipe (datasets, data steps, method and settings, eval) where every choice has a source. It becomes the chat's recipe.
---

# recipe/design

Goal in, one recipe out, then train from it.

## When

- **Before the first training run**, every time. What the person said decides how much it researches.
- **After a run that worked and did not gain beyond noise**: `eval doctor` first. Broken setup is fixed and
  run again; a gap within noise needs more held-out rows. Only then `recipe design` again, with `tried`
  saying what ran and the numbers.

## How

1. `recipe design` with the goal and anything the person said about the data, method or settings, in their
   words ("a TTS model for support calls", "SFT on our support tickets, only those"). Never their code, repo
   names, task text or data rows: the agent's searches leave this machine. Without `goal` it uses the chat's
   goal.
2. What they said decides how much is researched:

   | They said | The agent |
   |---|---|
   | nothing about the recipe | designs all of it |
   | part of it ("use SFT", "use this dataset") | keeps it, researches the rest, adds what helps (more relevant data, an eval); they can drop an addition |
   | part of it, firmly ("only this data") | keeps it and adds nothing to that part |
   | the whole recipe | checks it can run and files it as it is |

   It searches first, then compares what it found with the recipes that already exist (OpenTrain's
   measured runs, past runs here, saved recipes with how they did). They are candidates, never a shortcut.
3. It files one recipe. The recipe is on the Live tab, saved in the recipe library, and set as this chat's
   data and training recipe (`recipe show`).
4. Reply with that one recipe in two lines: what it trains on and how. Never offer options; the person says
   if they want something else. Plan the run from it; cite the recipe in the step's note. When the run is
   scored, its gain is recorded against the recipe, so the next design compares with real numbers.
   `recipe export` writes it into the project to share (links, steps, settings and sources; no data rows).

## The recipe

| Part | What it holds |
|---|---|
| Datasets | name, link, licence, size, use (train, eval, or its role) |
| Data steps | what to do to the data, in order |
| Training | method (prompt, sft, rejection, opd, rl, or custom with how) and settings |
| Sources | what backs each choice: a link, `library:<id>`, or `run:<name>` |
| Eval | held-out data and the score that says it worked |
| Also looked at | what lost, and why (kept in the saved recipe, not shown as options) |
| Not confirmed | what the sources did not settle |

A custom method (a speech model, another framework) runs through `run command` as a `command` plan step.
