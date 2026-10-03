from types import SimpleNamespace
import json

import pytest

from suite155 import manifest, pass1
from task_sandbox import task_sandbox


def test_manifest_excludes_only_the_three_requested_categories():
    result = manifest('/home/tl2020/claw-eval')
    groups = result['groups']
    assert len(set().union(*(set(group) for group in groups.values()))) == 300
    assert len(groups['selected']) == 155
    assert 'T100_reverse_decoder' in groups['selected']
    assert 'T056zh_phone_model_comparison' in groups['attachments']


def test_pass1_uses_pass_threshold_and_never_drops_missing_tasks():
    rows = [dict(task='a', trial=0, score=0.75, grading_status='graded'),
            dict(task='b', trial=0, score=0.74, grading_status='graded')]
    assert pass1(rows, ['a', 'b'])['pass1'] == 0.5
    assert pass1(rows, ['a', 'b', 'c'])['pass1'] is None
    with pytest.raises(ValueError):
        pass1(rows + [rows[0]], ['a', 'b'])


@pytest.mark.parametrize('agent_fails', [False, True])
def test_grader_answers_are_hidden_until_agent_finishes_and_snapshot_survives(tmp_path, monkeypatch, agent_fails):
    import claw_eval.cli as cli
    import claw_eval.runner.sandbox_runner as upstream
    events = []
    class Runner:
        def __init__(self, *args, **kwargs): pass
        def start_container(self, **kwargs):
            events.append('start')
            return SimpleNamespace(sandbox_url='http://sandbox')
        def inject_files(self, *args, **kwargs):
            events.append('fixtures')
            return 1
        def inject_grader_files(self, *args, **kwargs):
            events.append('answers')
            return 1
        def stop_container(self, *args): events.append('stop')
    monkeypatch.setattr(upstream, 'SandboxRunner', Runner)
    monkeypatch.setattr(cli, '_collect_env_snapshot', lambda *args: {'verifier': 'retained'})
    task = SimpleNamespace(task_file=str(tmp_path / 'task.yaml'), sandbox_files=['input'],
                           sandbox_grader_files=['answer'], local_grader_files=[],
                           environment=SimpleNamespace(fixtures=[]))
    snapshot = tmp_path / 'snapshot.json'
    try:
        with task_sandbox(task, snapshot, 'test', 'image'):
            assert events == ['start', 'fixtures']
            events.append('agent')
            if agent_fails:
                raise RuntimeError('generation failed')
    except RuntimeError:
        assert agent_fails
    assert events == ['start', 'fixtures', 'agent', 'answers', 'stop']
    assert json.loads(snapshot.read_text()) == {'verifier': 'retained'}
