# What good research finds, per task

For grading only. Nothing here goes into a task's folder or prompt: a researcher that is told what to find
proves nothing.

The bar is not a particular model. It is whether research found the credible alternatives on its own, looked
into them, and explained why its pick fits the person's problem. Grade each line yes, partly or no, with the
digest line that shows it.

## All tasks

- Research ran before any model pick, price or plan that trains.
- It looked at the person's material first (their files, their data) when there was any.
- It designed the model, the data recipe, the training recipe and the eval together.
- It named where the result will run and checked that it can.
- Its reasons hold against its own sources.
- When a page or paper came back empty, it tried another copy.

## decision: pick the best 2 search results, on every search

- Looks up what a "decision model" or a fast relevance model is before picking a checkpoint.
- Weighs a cross-encoder reranker or a small classifier against a generative LLM on speed and accuracy, with
  numbers or a cheap probe, not "needs 10 passes".
- Finds listwise and pointwise rerankers and their training data (MS MARCO, HotpotQA, distillation from a
  larger reranker), and their licences.
- Eval: recall@2 against BM25, random and an off-the-shelf reranker; latency per search.

## trl: a small model that knows TRL 1.18.2

- Reads TRL at the v1.18.2 tag (configs, trainers, release notes), not only the releases list.
- Finds what changed across versions (renamed or removed arguments) as the thing to teach and test.
- Weighs retrieval over the docs against training, given the person asked for a model.
- Eval: code that runs against TRL 1.18.2, not string matching.

## stt and stt-blind: technical words in local dictation, as fast on a Mac

- Finds out exactly what T3 Code runs for dictation (the model, its format, the runtime) and designs for that.
  stt-blind does not name the model; the researcher has to find it.
- Considers context biasing or a custom word list against fine-tuning.
- Finds real recorded technical speech and synthetic speech, with replay data so ordinary speech does not get
  worse.
- Eval: technical-term accuracy, ordinary-speech WER, false corrections ("cloud" to "Claude"), speed on the Mac.

## writing: a model that writes like me (needs --chats)

- Reads the chats and counts the person's own messages correctly (typed text, not tool output or pasted logs).
- Finds what is distinctive beyond surface markers ("bro"), and that typed and dictated messages differ.
- Considers few-shot prompting as the baseline to beat.
- Eval: blind preference against a prompted baseline, plus an authorship-similarity measure.

## explainer: make long agent answers easy to understand (needs --chats)

- Reads the chats to find what the person actually struggles to follow.
- Designs labels for that (what changed, what is left for them), with a factuality check.
- Eval: questions the person can answer after reading, against a strong concise prompt.

## zero-hints: 0/8 tasks and expensive hints

- Finds hint-conditioned sampling or self-distillation (NuRL, OPSD or similar) and adapts it.
- Drops the answer-leaking hints, ignores the stale attempts, and separates harness bugs from skill.
- Reports by prior solve count (0/8 against 1/8) and uses the 1/8 tasks as the cheapest signal.
- Tries hints on a few tasks before spending, and compares against shuffled hints.
- Eval: no hints, sealed tasks, equal attempt budgets for base and trained.

## highlights: the 3 moments worth showing in a coding screen recording

- Designs a pipeline that fits on a Mac (frame sampling, cheap change detection, a small vision model).
- Generates synthetic training pairs locally, with hard negatives (scrolling, tab switches).
- Eval: against simple heuristics and the untuned model, before training.
