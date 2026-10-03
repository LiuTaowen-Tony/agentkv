"""Select the fixed text-only Claw task set and report single-trial pass rate."""
from pathlib import Path

import yaml


def manifest(repo):
    groups = {name: [] for name in ('selected', 'user_agent', 'multimodal', 'attachments')}
    web_tasks = []
    for path in sorted((Path(repo) / 'tasks').glob('*/task.yaml')):
        task = yaml.safe_load(path.read_text())
        if task.get('user_agent', {}).get('enabled'):
            group = 'user_agent'
        elif 'multimodal' in task.get('tags', []):
            group = 'multimodal'
        elif task.get('prompt', {}).get('attachments'):
            group = 'attachments'
        else:
            group = 'selected'
            if any('web_real' in service['command'] for service in task.get('services', [])):
                web_tasks.append(task['task_id'])
        groups[group].append(task['task_id'])
    counts = {name: len(tasks) for name, tasks in groups.items()}
    if counts != dict(selected=155, user_agent=38, multimodal=101, attachments=6):
        raise ValueError(f'Task set changed; review exclusions before evaluating: {counts}')
    return dict(groups=groups, counts=counts, web_tasks=web_tasks, trials_per_task=1,
                metric='pass^1', pass_threshold=0.75, denominator=155)


def pass1(rows, task_ids):
    """Missing or ungraded tasks must not inflate the rate by shrinking its denominator."""
    expected = set(task_ids)
    keys = [(row['task'], row['trial']) for row in rows]
    if len(keys) != len(set(keys)) or any(task not in expected or trial != 0 for task, trial in keys):
        raise ValueError('Expected exactly one trial (trial 0) per selected task')
    graded = [row for row in rows if row.get('grading_status') == 'graded']
    passed = sum(row['score'] >= 0.75 for row in graded)
    complete = len(graded) == len(expected)
    return dict(expected=len(expected), finished=len(rows), graded=len(graded), passed=passed,
                pass1=passed / len(expected) if complete else None, complete=complete)
