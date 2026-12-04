---
name: research/recipes
description: Recipes from the literature before spending, or after a run that fell short. The research subagent reads papers and model and dataset cards in its own context and returns a ranked table, each row a measured result tied to its recipe and mapped to OpenTrain's methods; the first pick becomes the plan's training step, cited in its note.
tools: research, train
---

# research/recipes

Research changes what the next run trains, so it happens at two moments only, and it ends in a plan step
that cites what it found. You do not read papers yourself: `research_recipes` hands the reading to the
research subagent, which works in its own context and returns the table.

## When

- **Before the first paid run**, when nothing measured here fits: `research_recipes` reports nothing
  measured here for the task kind and model size (OpenTrain's own measured runs are few: a small classifier, a
  multiple-choice run that did not gain, a short RL smoke). Coding agents at any size count as not measured.
  Skip it when the person named the recipe themselves, or a measured recipe fits.
- **After a run that fell short and is not noise**: `run_doctor` first. Broken (setup, format, budget,
  infrastructure, a flaky verifier) is fixed and run again, never researched. Within noise needs more sealed
  tasks, not papers. Only "weak" (the run worked and the score did not move, or fell, beyond noise) is
  researched, with `trigger` after_failure and `tried` saying what ran and the numbers.

## How

1. One line for `question`, in your own words, about the technique and the situation: "SFT a 4B coding
   agent on a few hundred tool-using traces from one person's repos: what data size, rank, lr and epochs
   moved pass rate, and does adding the model's own passes help?" Never their code, repo names, task text or
   data: the subagent's queries leave this machine.
2. `research_recipes` with it (and `trigger`, `tried`). It writes the brief from what the chat holds (goal,
   model and trainer, task kind, data shape and size, what was measured, what was tried) and returns the
   rows, the first pick and what is thin. The table is already on the Live tab.
3. Two lines in chat: the first pick and what it changes.

## Into the plan

- The training step's `note` carries the pre-flight as always, and names the row it follows: "R1 (source):
  rejection sampling, rank 32, lr 1e-4, 2 epochs". Settings the source gave come from it; settings it did
  not give are OpenTrain's defaults, said as such.
- Its `then` rules come from the row: what the source measured is what you look for ("pass rate up
  outside noise: keep; flat: try R2; worse: stop and run_doctor").
- `recipe_set` the idea and how you will know it worked.
- When the evidence is thin, the plan says so in its `goal`, and the first run is the cheapest that tests it.

## Never

- Research a broken setup or a gap that is noise.
- Present a row as measuring their task, or promise a gain a source measured on another task.
- Build a plan step on research that filed no table: then it is notes, and you say so.
