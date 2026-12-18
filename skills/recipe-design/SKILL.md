---
name: recipe/design
description: Before the first training run, design the recipe for the goal. A subagent keeps what the person said, searches datasets on Hugging Face and Kaggle and what papers measured, compares that with the recipes that already exist, and files one recommended recipe (datasets, data recipe, method and settings, eval) where every choice has a source it saw. It becomes the recipe the chat trains with.
---

# recipe/design

Goal in, one recipe out, then train from it.

## When

- **Before the first training run, when the choice is open.** Nothing refuses without it (a chat needs only a
  base model to price or train), but a design is the cheapest way to find the model, data and method worth
  trying. What the person said decides how much it researches; skip it when they gave the recipe or time is short.
- **After a run that worked and did not gain beyond noise**: `eval doctor` first. Broken setup is fixed and
  run again; a gap within noise needs more held-out rows. Only then `recipe design` again, with `tried`
  saying what ran and the numbers.

## How

1. `recipe design` with the goal in a line ("a TTS model for support calls"). The agent reads the person's
   own messages in the chat; only those make a choice theirs. Hand over no plan of your own (a method, a
   teacher, a model): it researches before it decides. What you checked goes in `observations`, each with where.
   Never their code, repo names, task text or data rows: the agent's searches leave this machine. Without
   `goal` it uses the chat's goal.
2. What they said in their messages decides how much is researched:

   | They said | The agent |
   |---|---|
   | nothing about the recipe | designs all of it |
   | part of it ("use SFT", "use this dataset") | keeps it, researches the rest, adds what helps (more relevant data, an eval); they can drop an addition |
   | part of it, firmly ("only this data") | keeps it and adds nothing to that part (only this data: no other datasets, still how to clean, filter or grow theirs) |
   | the whole recipe | checks it can run and files it as it is |

   Its brief says what is already known for each part (data here, measured runs, saved recipes) and the facts
   a search needs, so it searches what has no evidence yet. Existing recipes are candidates and sources, never a
   way to skip a part that has none.
3. It files one recipe. Every source must be something the design opened or a search returned, what the
   person said, a saved recipe or measured run, or a default marked as one. The recipe is on the Live tab,
   saved in the recipe library, and set as this chat's data and training recipe (`recipe show`): `run dataset`
   trains with its method and settings, and builds the data with its data recipe.
4. Reply with the recommended recipe in two lines (what it trains on and how) and what else it considered, in
   a line; the person says if they want another. Plan the run from it. When the run is scored, its gain is
   recorded against the recipe, so the next design compares with real numbers. `recipe export` writes it into
   the project to share (links, steps, settings and sources; no data rows).

## The recipe

| Part | What it holds |
|---|---|
| Datasets | name, link, size, use (train, eval, or its role) |
| Data recipe | the data builder's own recipe: filters and mix; steps in words are run by a custom recipe's script, and are notes otherwise |
| Training | method (prompt, sft, rejection, opd, rl, or custom with how) and settings |
| Sources | what backs each choice: a link it saw or they gave, `said:` their words, `project:<name>` their data here, `library:<id>`, a `run:`/`measured:` the library listed, or `default:` |
| Eval | held-out data and the score that says it worked |
| Open choices | what only a measurement here settles (model, data build, teacher style, method, framework), two or three candidates each, its pick first: pilot them when time allows |
| Also considered | what lost, and why: on the page and in the reply |
| Not confirmed | what the sources did not settle |

A custom method (a speech model, another framework) runs through `run command` as a `command` plan step.
