"""Run independent Claw trials concurrently, with separate mock services per worker."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import os
from pathlib import Path
import queue
import subprocess
import sys


def main(args):
    from claw_eval.models.task import TaskDefinition

    root = args.output.resolve()
    root.mkdir(parents=True, exist_ok=True)
    if not args.resume and ((root / 'results.json').exists() or (root / 'model-calls.jsonl').exists()):
        raise ValueError('Choose a fresh directory for the concurrent run')
    results = json.loads((root / 'results.json').read_text()) if args.resume else []
    jobs = json.loads((root / 'jobs.json').read_text()) if args.resume else []
    completed = {(row['task'], row['trial']) for row in results}
    expected = {(task, trial) for task in args.tasks for trial in range(args.trials)}
    if len(completed) != len(results) or not completed <= expected:
        raise ValueError('Resume results contain duplicate or unexpected trials')
    if any(job['returncode'] or (job['task'], job['trial']) not in completed for job in jobs):
        raise ValueError('Archive failed jobs before resuming')
    if not 1 <= args.concurrency <= 4:
        raise ValueError('This runner supports one to four isolated workers')
    offsets = [args.port_offset + 100 * i for i in range(args.concurrency)]
    ephemeral_min = int(Path('/proc/sys/net/ipv4/ip_local_port_range').read_text().split()[0])
    ports_by_worker = []
    for offset in offsets:
        ports = set()
        for task_name in args.tasks:
            task = TaskDefinition.from_yaml(args.claw_repo / 'tasks' / task_name / 'task.yaml')
            task.apply_port_offset(offset)
            ports.update(svc.port for svc in task.services)
        if any(port >= ephemeral_min or port < 1024 for port in ports):
            raise ValueError('Mock service ports must be below the system ephemeral range')
        if any(ports & previous for previous in ports_by_worker):
            raise ValueError('Concurrent workers must have disjoint service ports')
        ports_by_worker.append(ports)
    slots = queue.Queue()
    for index in range(args.concurrency):
        slots.put(index)

    def run_trial(task, trial):
        slot = slots.get()
        folder = root / 'jobs' / task / f'trial-{trial}'
        folder.mkdir(parents=True, exist_ok=True)
        command = [sys.executable, '-u', str(Path(__file__).with_name('run.py')),
                   '--model', str(args.model), '--claw-repo', str(args.claw_repo),
                   '--base-url', args.base_url, '--plan', args.plan, '--output', str(folder),
                   '--context-window', str(args.context_window), '--port-offset', str(offsets[slot]),
                   '--tasks', task, '--trials', '1', '--trial-start', str(trial)]
        if args.max_tokens is not None:
            command += ['--max-tokens', str(args.max_tokens)]
        if args.sandbox:
            command += ['--sandbox', '--sandbox-image', args.sandbox_image]
        try:
            with (folder / 'runner.log').open('w') as log:
                proc = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT)
                (folder / 'runner.json').write_text(json.dumps(dict(pid=proc.pid, command=command, slot=slot)))
                returncode = proc.wait()
            return dict(task=task, trial=trial, slot=slot, returncode=returncode, folder=str(folder))
        finally:
            slots.put(slot)

    with ThreadPoolExecutor(max_workers=args.concurrency) as pool:
        futures = [pool.submit(run_trial, task, trial) for task in args.tasks for trial in range(args.trials)
                   if (task, trial) not in completed]
        for future in as_completed(futures):
            job = future.result()
            jobs.append(job)
            folder = Path(job['folder'])
            config = folder / 'config.json'
            if config.exists():
                metadata = json.loads(config.read_text())
                metadata.update(tasks=args.tasks, trials=args.trials, concurrency=args.concurrency,
                                mock_port_offsets=offsets)
                (root / 'config.json').write_text(json.dumps(metadata, indent=2))
            path = folder / 'results.json'
            if path.exists():
                rows = json.loads(path.read_text())
                assert len(rows) == 1 and rows[0]['trial'] == job['trial']
                results.extend(rows)
                results.sort(key=lambda row: (args.tasks.index(row['task']), row['trial']))
                calls = folder / 'model-calls.jsonl'
                if calls.exists():
                    with (root / 'model-calls.jsonl').open('a') as stream:
                        stream.write(calls.read_text())
                temp = root / 'results.json.tmp'
                temp.write_text(json.dumps(results, indent=2, ensure_ascii=False))
                temp.replace(root / 'results.json')
            (root / 'jobs.json').write_text(json.dumps(jobs, indent=2))
            print('TRIAL', json.dumps(job), 'finished', len(results), flush=True)
    if any(j['returncode'] for j in jobs) or len(results) != len(args.tasks) * args.trials:
        raise RuntimeError('Concurrent trial failed; inspect jobs.json and job runner.log')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', type=Path, required=True)
    parser.add_argument('--claw-repo', type=Path, default=Path('/home/tl2020/claw-eval'))
    parser.add_argument('--base-url', required=True)
    parser.add_argument('--plan', required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--context-window', type=int, required=True)
    parser.add_argument('--port-offset', type=int, required=True)
    parser.add_argument('--concurrency', type=int, default=4)
    parser.add_argument('--max-tokens', type=int, default=None)
    parser.add_argument('--trials', type=int, default=3)
    parser.add_argument('--resume', action='store_true', help='Keep completed trials; archive interrupted job folders before resuming')
    parser.add_argument('--sandbox', action='store_true')
    parser.add_argument('--sandbox-image', default='localhost/claw-eval-agent:155')
    parser.add_argument('--tasks', nargs='+', default=['T002_email_triage', 'T004_calendar_scheduling',
                        'T008_todo_management', 'T010_contact_lookup', 'T012_expense_report', 'T032_escalation_budget_triage'])
    main(parser.parse_args())
