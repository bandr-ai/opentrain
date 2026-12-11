from types import SimpleNamespace

import pytest

from opentrain.recipes.backends.harbor_rl import advantages
from opentrain.recipes.backends.modal_backend import sft_row
from opentrain.recipes.backends.modal_rl import rows_for


def test_one_turn_failure_keeps_negative_weight():
    messages = [{"role": "user", "content": "fix"}, {"role": "assistant", "content": "done"}]
    attempts = [SimpleNamespace(task_id="x", messages=messages, passed=v, error=None)
                for v in (True, False, False, False, None)]
    scored, counts = advantages(attempts)
    assert counts["masked"] == 1
    assert [sft_row(row)["advantage"] for row in rows_for(scored)] == [.75, -.25, -.25, -.25]
    attempts[1].messages = messages[:1]
    with pytest.raises(ValueError, match="missing transcript"):
        rows_for(scored)
