import json

from opentrain.recipes.data.traces_sft import mask_outside, reaches_outside


def call(cmd: str) -> dict:
    return {"role": "assistant", "content": "", "tool_calls": [
        {"id": "c", "type": "function", "function": {"name": "bash", "arguments": json.dumps({"command": cmd})}}]}


def test_replies_inside_the_repo_are_trained():
    for cmd in ("pytest -q tests/test_x.py", "grep -rn draft src/", "sed -n 1,40p app/review.py", "ls",
                "cd web/src/pages; grep -rn ModelPicker .. | grep -v ../pages/x.tsx", "cd src && ls ../tests"):
        assert not reaches_outside(call(cmd)), cmd
    # a path mentioned in prose is not an action
    assert not reaches_outside({"role": "assistant", "content": "screenshot saved at ~/Desktop/x.png"})


def test_replies_reaching_outside_are_context_only():
    for cmd in ("cat ~/Desktop/projects/faa-grpo/x.py", "ls ../faa-grpo", "cd /private/tmp/claude-501/s && ls",
                "cat /Users/me/notes.md", "pbpaste | head", "osascript -e 'beep'", "ls ~"):
        assert reaches_outside(call(cmd)), cmd
    msgs = [{"role": "user", "content": "fix it"}, call("ls ../other"), call("pytest -q")]
    mask_outside(msgs)
    assert msgs[1]["train"] is False and "train" not in msgs[2]
