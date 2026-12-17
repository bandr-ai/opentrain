# Research replay

Bench prompts replayed through OpenTrain up to the filed recipe, with nothing spent: how well does research
pick the model, the data, the method and the eval?

```bash
python3 -I benchmark/research-replay/run.py                       # every task except writing and explainer
python3 -I benchmark/research-replay/run.py decision stt-blind    # some
python3 -I benchmark/research-replay/run.py --chats ~/my-chats    # writing and explainer too
```

Each task gets a fresh OpenTrain home and an empty folder holding only its prompt (and the 0/8 fixture, or a
copy of `--chats`). The prompt goes in word for word, plus one line asking to stop once the recipe is filed. The
run is not autonomous and approves nothing, so no paid step can start. It costs the agents' tokens only.

Each task's `digest.txt` lists every tool call of the main agent and the recipe agent with its timing. Grading
notes stay out of this repository: anything written here can be found by the research it grades.

Run it before and after a change to research, and compare the digests. A paid rerun is worth it only once the
recipes get better here.

| Task | Prompt | Data in the folder |
|---|---|---|
| decision | a fast model that picks the 2 search results worth reading | none |
| trl | a small model that knows TRL 1.18.2 | none |
| stt | better technical words than Parakeet 0.6B in T3 Code, as fast | none |
| stt-blind | the same, without naming the model | none |
| writing | a model that writes like me | `--chats` |
| explainer | short explanations of long agent answers | `--chats` |
| zero-hints | 0/8 tasks and expensive expert hints | `fixtures/zero_hints.py` (made up, from real failure patterns) |
| highlights | 3 moments worth showing in a coding screen recording | none |
