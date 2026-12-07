---
name: data/find
description: The user names a model and a use case but has no data. Search Hugging Face and Kaggle (GitHub when they fall short), shortlist, peek, import, triage, and settle on training and evaluation data.
tools: data
---

# data/find

Start: "make Qwen3.5-4B better at X" with no data. The job: data that teaches X and data that
measures X, honestly.

## 1. Pin the use case

What the model receives, what a good answer looks like, how you would check it (one right answer,
a number, a label, JSON, or open text a judge grades). If you cannot say these, ask one `question`.
Record this chat's goal with `goal_set`.

## 2. Search until you have real candidates

`dataset_search` with several phrasings in one call (`queries`): the task ("math word problems"), the
domain ("grade school math"), benchmark names ("gsm8k"), data-type words ("sft", "reasoning traces",
"qa pairs"), other languages. Narrow by `task`, `license`, `language` or `size` when the use case
fixes them. Shortlist a few by:

- **fit**: the same kind of input and output as the use case;
- **license**: flag non-commercial (`nc`), "other" and "none declared" to the user;
- **size**: enough rows for the method (hundreds for SFT on a narrow task, more for broad ones;
  RL needs a few hundred prompts);
- **answers**: present, or checkable;
- **health**: downloads, likes or Kaggle usability; not gated.

`dataset_peek` each candidate: on Hugging Face (`hf`) its card and license, which config and split, which
columns hold the prompt and the answer, whether they need reshaping; `query` or `where` to count the
rows that fit. On Kaggle (`kaggle`) its license, description and files (pick one with `file` on import). Nothing fits: rephrase (narrower, the benchmark's name,
another language) and search again. Still nothing, or the data lives with a paper's code: search GitHub
(`source="github"`), `webfetch` the repo's README to find its data files, download one into the project
and `dataset_import path=`. After a few rounds with nothing, say so and offer to build data with the
user instead (`data/tasks`).

## 3. Import and look

Public datasets are free to import; say the license. `dataset_import` with the right `config`,
`split`, columns and a `system` prompt that asks for the format the grader checks. Reshape with
templates rather than scripts: `input_template="{question}\n\n{options_lettered}"`,
`output_template="{answer_idx}"` (or `{cop_letter}` for an index column). Start with a slice
(a few hundred rows) to look at, then take what you need with `limit`.

Run data/triage on it and set the grader (`dataset_edit`; the import suggests one when it can).
A poor fit: drop it and try the next candidate. Several sources can feed one dataset name.

## 4. Measure on something you did not train on

Each dataset seals part of its rows for the gate. A separate public benchmark of the same skill is
a stronger check: import it under its own name with `heldout=1` (every row sealed), never into the
training dataset, and report its score next to the gate's. The gate itself decides on the training
dataset's own held-out rows.

## 5. Report

The data you chose and why (fit, size, license), what you dropped and why, the grader, and the next
step: baselines, then `dataset_recipe`.
