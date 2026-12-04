---
name: goal/efficient
description: The same accuracy in fewer tokens. A reasoning model trained to stop over-checking and dead-ending, on prompts with checkable answers. Load it for "think less", "fewer tokens", "faster answers, same quality", "make it cheaper to run", or an efficiency run.
tools: data, train
---

# goal/efficient

Same accuracy, fewer tokens: a known recipe (on Inkling-2-Mini, attention layers only, it cut reasoning
tokens by about 40% at about the same accuracy), as a run any person can repeat on their own model and prompts.
The proof is two numbers on the same sealed rows: accuracy kept, tokens per answer down.

## The recipe

| Part | What |
| --- | --- |
| data | prompts with checkable answers: the person's own, or a public set (`dataset_search`, `dataset_import`); a grader that reads the final answer (exact, number, contains, regex) |
| settings | `dataset_edit` with `inference: {"thinking": true, "max_tokens": 4096}` first: every eval of this dataset (base and each version) then answers with thinking on and the same cap, matching training |
| baseline | `dataset_eval` the base on the sealed rows: accuracy and `mean_tokens` (reasoning included) |
| training | `dataset_train` method `rejection`, settings `{"thinking": true, "prefer": "shortest", "max_new_tokens": 4096, "samples": 8, "keep": 1, "lora_target": "attention"}`: the model's own correct answers, the shortest ones, trained back in |
| stronger | method `rl` with settings `{"thinking": true, "length_penalty": 0.3, "max_new_tokens": 4096, "lora_target": "attention"}`: a correct answer earns less the longer it runs |
| proof | `dataset_eval` the new version on the same sealed rows. Report accuracy kept (with how many rows, and that one or two rows is noise at small n) and the change in `mean_tokens` |

## Choices that are yours to make, not the person's

- The base must be a reasoning model (one with a thinking mode). Prefer a small one first; it is the
  cheapest way to see the recipe work.
- `lora_target: attention` follows that recipe (MLP and experts untouched, so knowledge is kept); use
  `all` if attention alone does not move the token count.
- Stop when accuracy drops by more than the noise at this many rows, even if tokens fell a lot.

## Never

- Report a token saving without the accuracy next to it, on the same rows.
- Estimate speed from tokens and call it measured; say "estimated" or measure it.
