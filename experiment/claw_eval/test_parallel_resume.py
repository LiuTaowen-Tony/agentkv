"""Recovery must retain completed failures and run only missing trials."""
import json
from pathlib import Path
from types import SimpleNamespace

import parallel


def test_resume_does_not_rerun_or_drop_completed_failure(tmp_path, monkeypatch):
    completed = dict(task='T002_email_triage', trial=0, error='model output invalid', session_id='original')
    (tmp_path / 'results.json').write_text(json.dumps([completed]))
    (tmp_path / 'jobs.json').write_text(json.dumps([dict(task=completed['task'], trial=0, returncode=0)]))
    (tmp_path / 'model-calls.jsonl').write_text('original-evidence\n')
    invoked = []
    class Process:
        pid = 123
        def __init__(self, command, **kwargs):
            task = command[command.index('--tasks') + 1]
            invoked.append(task)
            folder = Path(command[command.index('--output') + 1])
            (folder / 'results.json').write_text(json.dumps([dict(task=task, trial=0, session_id='new')]))
        def wait(self):
            return 0
    monkeypatch.setattr(parallel.subprocess, 'Popen', Process)
    parallel.main(SimpleNamespace(output=tmp_path, resume=True, concurrency=1,
        port_offset=10000, tasks=['T002_email_triage', 'T004_calendar_scheduling'],
        trials=1, claw_repo=Path('/home/tl2020/claw-eval'), model='unused',
        base_url='http://unused', plan='stageq-r1kv-q24-1024', context_window=131072,
        max_tokens=16384, sandbox=False))
    assert invoked == ['T004_calendar_scheduling']
    results = json.loads((tmp_path / 'results.json').read_text())
    assert results[0] == completed
    assert len(results) == 2
    assert (tmp_path / 'model-calls.jsonl').read_text() == 'original-evidence\n'
