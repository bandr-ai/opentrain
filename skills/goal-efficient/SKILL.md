---
name: goal/efficient
description: The same accuracy in fewer tokens. A reasoning model trained to stop over-checking and dead-ending, on prompts with checkable answers. Load it for "think less", "fewer tokens", "faster answers, same quality", "make it cheaper to run", or an efficiency run.
---

# goal/efficient

Same accuracy, fewer tokens, as a run any person can repeat on their own model and prompts.
The proof is two numbers on the same sealed rows: accuracy kept, tokens per answer down.

## One recipe that worked

On Inkling-2-Mini it cut reasoning tokens by about 40% at about the same accuracy. Its settings are a starting
point with that one source, not tuned for your model or prompts:

| Part | What |
| --- | --- |
| data | prompts with checkable answers: the person's own, or a public set (`data search`, `data import`); a grader that reads the final answer (exact, number, contains, regex) |
| settings | `data edit` with `inference: {"thinking": true, "max_tokens": ...}`: every eval of this dataset (base and each version) then answers with thinking on and the same cap, matching training. The cap comes from how long the base's answers run here (score it on training rows and read each answer's tokens in `evals`): a cap below the tail cuts correct answers off, and the saving is then the cap, not the training. That recipe used 4096 |
| baseline | `eval dataset` the base on the sealed rows: accuracy and `mean_tokens` (reasoning included) |
| training | `run dataset` method `rejection`, settings `{"thinking": true, "prefer": "shortest", "max_new_tokens": <the cap>, "samples": 8, "keep": 1, "lora_target": "attention"}`: the model's own correct answers, the shortest ones, trained back in. More samples find shorter correct answers and cost more sampling |
| stronger | method `rl` with settings `{"thinking": true, "length_penalty": 0.3, "max_new_tokens": <the cap>, "lora_target": "attention"}`: a correct answer earns less the longer it runs; a larger penalty trades more accuracy for tokens |
| proof | `eval dataset` the new version on the same sealed rows. Report accuracy kept (with how many rows, and that one or two rows is noise at small n) and the change in `mean_tokens` |

## Facts for your choices

- The method shortens thinking, so it applies to a model with a thinking mode. A model without one has no
  reasoning to trim; its tokens are the answer itself.
- `lora_target: attention` leaves MLP and experts untouched (the source's reason: knowledge is kept); `all`
  moves more of the model when attention alone does not move the token count.
- Tokens can fall a lot while accuracy falls too. Whether a drop is beyond the noise at this many rows, and
  whether the saving is worth it, is the trade-off to weigh and to show the person.

## Never

- Report a token saving without the accuracy next to it, on the same rows.
- Estimate speed from tokens and call it measured; say "estimated" or measure it.
