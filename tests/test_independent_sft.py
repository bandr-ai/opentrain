from __future__ import annotations

import json
import threading
from pathlib import Path

import pytest


def test_jsonl_preserves_unicode_separators_and_rejects_truncated_records(tmp_path):
    from opentrain.kernel.tools.coding import _read_jsonl, _write_jsonl

    p = tmp_path / 'sessions.jsonl'
    rows = [{'messages': [{'content': 'code\u2028next\u2029line\x85end\nnewline'}]}, {'id': 2}]
    _write_jsonl(p, rows)
    assert _read_jsonl(p) == rows
    p.write_text('{"id": "unfinished\n')
    with pytest.raises(ValueError, match='sessions.jsonl at line 1'):
        _read_jsonl(p)


@pytest.mark.asyncio
async def test_trace_only_sft_launches_with_no_tasks_while_mining_runs(tmp_path, monkeypatch):
    import asyncio

    from opentrain.kernel.jobs import Jobs
    from opentrain.kernel.project import Project
    from opentrain.kernel.trainfile import Trainfile
    from opentrain.recipes.service import RunService

    monkeypatch.setenv('OPENTRAIN_FAKE_BACKEND', '1')
    project = Project(tmp_path, state=tmp_path / 'state')
    session = project.create_session()
    jobs = Jobs(project, loop=asyncio.get_running_loop())
    project.services['jobs'] = jobs
    started, release = threading.Event(), threading.Event()
    def mine(ctx):
        started.set()
        release.wait(5)
        return {'accepted': 0}
    job = jobs.start_local(session['id'], 'mine', 'mining independently', mine)
    try:
        assert await asyncio.to_thread(started.wait, 2)
        traces = project.state / 'traces'
        traces.mkdir()
        edit = {'id': 'c1', 'type': 'function', 'function': {'name': 'edit', 'arguments': json.dumps(
            {'path': 'f.py', 'edits': [{'oldText': 'return 1', 'newText': 'return 2'}]})}}
        row = {'messages': [{'role': 'system', 'content': 'coding assistant'},
                            {'role': 'user', 'content': 'fix the return value of f in f.py so it returns 2'},
                            {'role': 'assistant', 'content': '', 'tool_calls': [edit]},
                            {'role': 'tool', 'tool_call_id': 'c1', 'content': 'ok'},
                            {'role': 'assistant', 'content': 'Fixed.'}],
               'scaffold': 'pi',
               'meta': {'trace': 's', 'request': '0', 'repo': str(tmp_path), 'at': '2026-01-01T00:00:00+00:00',
                        'outcome': {'changed_code': True, 'checks': 'passed', 'committed': False,
                                    'ended_well': True, 'pushback': False, 'interrupted': False}}}
        (traces / 'examples.jsonl').write_text(json.dumps(row) + '\n')
        srv = RunService(project.state, 'trainer', None, tf=Trainfile(trainer='fake', base_model='Qwen/Qwen3-8B'))
        built = await asyncio.to_thread(srv.t_data_build, [], 'all')
        assert built['examples'] == 1 and built['from_teacher'] == 0
        launched = await asyncio.to_thread(srv.t_train_launch, 1)
        assert launched['job_id']
        assert jobs.get(job['id'])['state'] == 'running'
        assert not list((project.state / 'tasks').glob('*/task.toml'))
        assert not list((project.state / 'heldout').glob('*/task.toml'))
        assert Path(built['file']).is_file()
    finally:
        release.set()
        jobs.close()
        await asyncio.sleep(.05)
        project.store.close()


def test_later_mined_historical_tasks_cannot_become_sealed_after_trace_sft(tmp_path):
    from opentrain.data.tasks import Controls, Store, Task, split_store, task_toml

    state = tmp_path / 'state'
    data = state / 'data'
    data.mkdir(parents=True)
    (data / 'manifest.json').write_text(json.dumps({'tasks': [], 'trace_sources': [
        {'trace': 'trained-session', 'repo': str(tmp_path), 'latest_at': '2026-01-02T00:00:00+00:00'}]}))
    store = Store(state)
    for i, day in enumerate((1, 2, 3, 4)):
        task = Task(f't{i}', 'task', str(tmp_path), 'a', 'b', 'pytest',
                    created_at=f'2026-01-0{day}T00:00:00+00:00')
        folder = tmp_path / f'source-{i}'
        folder.mkdir()
        (folder / 'task.toml').write_text(task_toml(task))
        (folder / 'instruction.md').write_text(task.instruction)
        store.add(folder, Controls(True, False))
    # With an explicit old cutoff all tasks are candidates for sealing. Only genuinely later
    # tasks may move: the historical ones have already been exposed through trace training.
    split = split_store(state, .5, cutoff='2025-12-31T00:00:00+00:00')
    assert 't0' in store and 't1' in store
    assert split['kept_in_training'] >= 2
    assert split['heldout'] == 2
