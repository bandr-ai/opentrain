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


def _rows(n_rows, n_prompts):
    ids = [f"r{i}" for i in range(n_rows)]
    return ids, {i: f"q{int(i[1:]) % n_prompts}" for i in ids}


def test_one_prompt_has_no_split_and_is_refused():
    import pytest
    ids, prompts = _rows(100, 1)
    with pytest.raises(L.LadderError, match="no dev slice"):
        L.dev_slice(ids, 12, prompts)
    with pytest.raises(L.LadderError):
        L.dev_slice(ids, None, prompts)


def test_whole_prompts_stay_as_close_to_the_asked_size_as_they_allow():
    ids, prompts = _rows(100, 10)  # 10 answers per prompt
    dev = L.dev_slice(ids, 12, prompts)
    assert len(dev) == 10  # one whole prompt, not two (20)
    ids, prompts = _rows(100, 2)  # 50 answers per prompt: the only split is 50/50
    assert len(L.dev_slice(ids, 12, prompts)) == 50


def test_the_default_still_leaves_enough_to_train_on_after_grouping():
    ids, prompts = _rows(40, 2)
    dev = L.dev_slice(ids, None, prompts)
    assert len(dev) >= L.MIN_DEV and len(ids) - len(dev) >= L.MIN_DEV


def test_one_row_per_prompt_splits_exactly_as_asked():
    ids = [f"r{i}" for i in range(100)]
    assert len(L.dev_slice(ids, 12)) == 12
    assert len(L.dev_slice(ids, 12, {i: i for i in ids})) == 12
