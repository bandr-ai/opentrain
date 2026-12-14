---
name: recipe/design
description: Before the first training run, design the recipe for the goal. A subagent reads the recipes that already exist and reuses a good match, finds datasets on Hugging Face and Kaggle and what papers measured, and files one recipe (datasets, data steps, method and settings, eval) where every choice has a source. It becomes the chat's recipe.
---

# recipe/design

Goal in, one recipe out, then train from it.

## When

- **Before the first training run**, every time. Skip it only when the person named the recipe themselves.
- **After a run that worked and did not gain beyond noise**: `eval doctor` first. Broken setup is fixed and
  run again; a gap within noise needs more held-out rows. Only then `recipe design` again, with `tried`
  saying what ran and the numbers.

## How

1. `recipe design` with the goal in one line, in your own words ("a TTS model for support calls", "a 4B
   coding agent that fixes failing tests in our repos"). Never their code, repo names, task text or data:
   the agent's searches leave this machine. Without `goal` it uses the chat's goal.
2. The recipe agent works in its own session, in this order:
   - **existing recipes**: OpenTrain's measured runs, past runs here with their gain, saved recipes. A good
     match is reused (`starts_from`) and only its gaps are researched;
   - **datasets**: Hugging Face and Kaggle, peeked for size, licence and shape;
   - **papers and practice**: what was measured, with which settings.
3. It files one recipe. The recipe is on the Live tab, saved in the recipe library, and set as this chat's
   data and training recipe (`recipe show`).
4. Reply in two lines: what it trains on and how. Plan the run from it; cite the recipe in the step's note.
   `recipe export` writes it into the project to share (links, steps, settings and sources; no data rows).

## The recipe

| Part | What it holds |
|---|---|
| Datasets | name, link, licence, size, use (train, eval, or its role) |
| Data steps | what to do to the data, in order |
| Training | method (prompt, sft, rejection, opd, rl, or custom with how) and settings |
| Sources | what backs each choice: a link, `library:<id>`, or `run:<name>` |
| Eval | held-out data and the score that says it worked |
| Also looked at | options not picked, and why |
| Not confirmed | what the sources did not settle |

A custom method (a speech model, another framework) runs through `run command` as a `command` plan step.
