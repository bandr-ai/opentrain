"""The ladder's dev slice keeps every answer to one question on one side."""

from opentrain.recipes import ladder as L


def test_several_answers_to_one_question_are_never_split_between_dev_and_training():
    ids = [f"r{i}" for i in range(120)]
    prompts = {i: f"q{int(i[1:]) // 3}" for i in ids}  # three answers per question
    dev = L.dev_slice(ids, 30, prompts)
    picked = {prompts[i] for i in dev}
    assert len(dev) >= 30 and all(prompts[i] in picked for i in dev)
    assert not [i for i in ids if i not in dev and prompts[i] in picked]  # no answer of a dev question trains
    assert L.dev_slice(ids, 30, prompts) == dev  # the same rows every run
