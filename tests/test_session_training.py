from __future__ import annotations

import json
from pathlib import Path

import pytest

from opentrain.data.traces import Step, ToolUse, Trace
from opentrain.recipes.data.traces_sft import session_examples
from opentrain.recipes.data.windows import split_windows


def test_session_keeps_followups_and_interrupted_tool_work(monkeypatch):
    monkeypatch.setattr('opentrain.recipes.data.traces_sft.work_root', lambda _: '/repo')
    trace = Trace('s', 'codex', '/log', '/repo', None, None, steps=[
        Step('user', 'fix it'), Step('agent', 'Checking'),
        Step('agent', '', [ToolUse('a', 'exec_command', 'shell', {'command': 'pytest'}, '1 failed')]),
        Step('user', 'keep checking'),
        Step('agent', 'Now fixing', [ToolUse('b', 'write', 'write', {'path': '/repo/x', 'content': 'fixed'}, 'ok')]),
        Step('agent', 'Fixed and tested.'),
    ])
    rows = session_examples(trace)
    assert len(rows) == 1
    messages = rows[0]['messages']
    assert [m['role'] for m in messages] == ['system', 'user', 'assistant', 'tool', 'user', 'assistant', 'tool', 'assistant']
    assert messages[2]['content'] == 'Checking'
    assert messages[-1]['content'] == 'Fixed and tested.'
    assert len(rows[0]['meta']['requests']) == 2
    assert rows[0]['meta']['requests'][1]['start'] == 4


def test_unsupported_request_splits_session_without_fabricating_done(monkeypatch):
    monkeypatch.setattr('opentrain.recipes.data.traces_sft.work_root', lambda _: '/repo')
    trace = Trace('s', 'codex', '/log', '/repo', None, None, steps=[
        Step('user', 'check'), Step('agent', '', [ToolUse('a', 'bash', 'shell', {'command': 'ls'}, 'x')]),
        Step('user', 'search web'), Step('agent', '', [ToolUse('b', 'web', 'other', {}, 'result')]),
        Step('user', 'continue'), Step('agent', 'finished'),
    ])
    rows = session_examples(trace)
    assert len(rows) == 2
    assert rows[0]['messages'][-1]['role'] == 'tool'
    assert 'search web' not in json.dumps(rows)
    assert rows[1]['messages'][1]['content'][0]['text'] == 'continue'


def test_windows_keep_every_action_once_with_atomic_results():
    messages = [{'role': 'system', 'content': 's'}, {'role': 'user', 'content': 'request'}]
    for i in range(8):
        messages += [{'role': 'assistant', 'content': str(i), 'tool_calls': [{'id': str(i)}]},
                     {'role': 'tool', 'tool_call_id': str(i), 'content': 'result'}]
    windows = split_windows({'messages': messages}, 6, lambda r: len(r['messages']))
    assert len(windows) == 4
    actions = [m['content'] for w in windows for m in w['messages'] if m['role'] == 'assistant']
    assert actions == list(map(str, range(8)))
    for w in windows:
        assert len(w['messages']) <= 6
        assert w['messages'][1]['role'] == 'user'
        assert w['messages'][-1]['role'] == 'tool'
    with pytest.raises(ValueError, match='no tokens were truncated'):
        split_windows({'messages': messages}, 3, lambda r: len(r['messages']))


def test_an_oversized_turn_is_left_out_whole_and_reported_not_fatal():
    """One turn too long for any window (a whole file written in one call) is skipped with its results and
    reported; every other turn still trains, in order, and nothing is cut short."""
    messages = [{'role': 'system', 'content': 's'}, {'role': 'user', 'content': 'request'}]
    for i in range(4):
        body = 'x' * (50 if i == 2 else 1)
        messages += [{'role': 'assistant', 'content': f'{i}{body}', 'tool_calls': [{'id': str(i)}]},
                     {'role': 'tool', 'tool_call_id': str(i), 'content': 'ok'}]

    def count(row):
        return sum(len(str(m.get('content'))) for m in row['messages'])

    skipped = []
    windows = split_windows({'messages': messages, 'meta': {'trace': 't'}}, 30, count, skipped)
    kept = [m['content'] for w in windows for m in w['messages'] if m['role'] == 'assistant']
    assert kept == ['0x', '1x', '3x']
    assert [s['trace'] for s in skipped] == ['t'] and skipped[0]['tokens'] > 30
    assert all(count(w) <= 30 for w in windows)


def test_inkling_trains_at_its_context_by_default():
    from opentrain.recipes.service import training_token_cap

    inkling = 'thinkingmachines/Inkling-2-Mini:peft:65536:free'
    assert training_token_cap(inkling, 'tinker') == 65536
    assert training_token_cap(inkling, 'tinker', 32768) == 32768
    with pytest.raises(ValueError, match='context limit'):
        training_token_cap(inkling, 'tinker', 70000)
    assert training_token_cap('Qwen/Qwen3-8B', 'modal') == 16384


def test_session_validation_split_never_leaks_parts():
    from opentrain.recipes.data.diagnostics import validation_split

    rows = [{'messages': [], 'meta': {'trace': str(i)}} for i in range(30) for _ in range(2)]
    train, val = validation_split(rows)
    assert train and val
    assert {r['meta']['trace'] for r in train}.isdisjoint({r['meta']['trace'] for r in val})
    assert len(train) + len(val) == len(rows)


@pytest.mark.parametrize('tools', [False, True])
def test_real_inkling_renderer_masks_exact_answer_tokens(tools):
    pytest.importorskip('tml_renderers')
    pytest.importorskip('tinker_cookbook')
    from opentrain.kernel.plugs import TrainSpec
    from opentrain.recipes.backends.tinker_worker import _tml_datums
    from opentrain.recipes.scaffolds import get

    row = {'messages': [{'role': 'user', 'content': 'hello'},
                        {'role': 'assistant', 'content': 'first answer'},
                        {'role': 'user', 'content': 'next'},
                        {'role': 'assistant', 'content': 'second answer'}]}
    if tools:
        row['tools'] = get('pi').tools
    spec = TrainSpec(base_model='thinkingmachines/Inkling-2-Mini', data=Path('unused'), max_tokens=4096)
    def weights():
        return sum(sum(d.loss_fn_inputs['weights'].data) for d in _tml_datums([row], None, spec, lambda _: None))
    original = weights()
    row['messages'][1]['train'] = False
    masked = weights()
    assert 0 < masked < original
    row['messages'][3]['train'] = False
    assert weights() == 0


def test_request_override_masks_context_and_sealed_request_is_cut(tmp_path, monkeypatch):
    from opentrain.data.tasks import HeldoutStore
    from opentrain.kernel.tools import coding

    HeldoutStore(tmp_path)
    messages = [{'role': 'system', 'content': 's'}]
    requests = []
    for i in range(3):
        start = len(messages)
        messages += [{'role': 'user', 'content': f'request {i}'}, {'role': 'assistant', 'content': f'answer {i}'}]
        requests.append({'key': f's:{i}', 'request': i, 'start': start, 'end': len(messages)})
    path = tmp_path / 'traces'
    path.mkdir()
    (path / 'sessions.jsonl').write_text(json.dumps({'messages': messages, 'meta': {
        'trace': 's', 'kind': 'session', 'requests': requests}}) + '\n')
    def decisions(state, review, **kwargs):
        review.extend([{'key': f's:{i}', 'ex': {'meta': {}}, 'out': 'out' if i < 2 else None,
                        'sealed': i == 1} for i in range(3)])
        return [], {}
    monkeypatch.setattr(coding, 'trace_examples', decisions)
    rows, _ = coding.session_training_examples(tmp_path)
    assert len(rows) == 1  # first part only had masked assistant messages
    assert 'request 1' not in json.dumps(rows)
    assert rows[0]['messages'][1]['content'] == 'request 2'


def test_trainfile_unknown_data_rule_fails_closed():
    from opentrain.kernel.trainfile import Trainfile

    for rule in ('NOPE NOT ON MY WATCH', 'no uploads', 'unknown', 'may leave after I approve'):
        assert Trainfile(data=rule).uploads_need_approval
    assert not Trainfile(data='may leave').uploads_need_approval


def test_partial_credit_uses_final_summary_not_traceback():
    from opentrain.recipes.data.behavior import pytest_credit

    assert pytest_credit('assert "24 passed"\n===== 1 failed, 24 passed in 2.0s =====') == 24 / 25
    assert pytest_credit('environment failed to start') is None
    assert pytest_credit('1 failed in 0.1s') == 0


def test_behavior_collapse_stops_before_remaining_tasks(tmp_path, monkeypatch):
    from opentrain.evals.evaluator import EvalBroken, Evaluator
    from opentrain.evals.gate import Score
    from opentrain.kernel.record import RunRecord

    ev = Evaluator(tmp_path, cap=2)
    monkeypatch.setattr(ev.heldout, 'ids', lambda: [str(i) for i in range(8)])
    baseline = [Score(str(i), False, 100, tool_calls=40, edited=True) for i in range(8)]
    calls = []
    def score(runner, ids=None):
        calls.append(ids)
        return [Score(i, False, 5, tool_calls=1, edited=False) for i in ids]
    monkeypatch.setattr(ev, '_score_all', score)
    run = RunRecord(tmp_path).open('test', {})
    runner = type('Runner', (), {'name': 'candidate'})()
    with pytest.raises(EvalBroken, match='stopped before full evaluation'):
        ev.request(runner, 'v1', run, behavior_baseline=baseline)
    assert len(calls) == 1 and len(calls[0]) == 5
    assert ev.requests_used(run) == 1
    assert run.last('behavior_probe')['data']['collapsed']


def test_unsupported_backend_refuses_session_before_launch(tmp_path):
    from opentrain.kernel.plugs import TrainSpec
    from opentrain.recipes.backends import check

    data = tmp_path / 'session.jsonl'
    data.write_text(json.dumps({'meta': {'kind': 'session'}, 'messages': [
        {'role': 'user', 'content': 'hi'}, {'role': 'assistant', 'content': 'hello'}]}) + '\n')
    spec = TrainSpec(base_model='Qwen/Qwen3-8B', data=data)
    with pytest.raises(ValueError, match='cannot train whole sessions'):
        check('local', spec)
    for backend in ('modal', 'runpod'):  # OpenTrain's own loop windows sessions and honours masks
        check(backend, spec)
