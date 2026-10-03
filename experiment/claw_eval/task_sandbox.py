"""Use the upstream sandbox lifecycle, retaining evidence for deferred grading."""
from contextlib import contextmanager
import base64
import json
import os
from pathlib import Path


@contextmanager
def task_sandbox(task, snapshot_path, run_id, image):
    from claw_eval.cli import _collect_env_snapshot
    from claw_eval.config import SandboxConfig
    from claw_eval.runner.sandbox_runner import SandboxRunner

    # Rootless hosts may delegate memory but not the CPU cgroup controller.
    config = SandboxConfig(cpu_limit=float(os.environ.get('CLAW_SANDBOX_CPU_LIMIT', '2')))
    runner = SandboxRunner(config, image=image)
    handle = runner.start_container(run_id=run_id)
    task_dir = Path(task.task_file).parent
    try:
        expected = len(task.sandbox_files or task.environment.fixtures)
        if runner.inject_files(handle, task, task_dir=str(task_dir)) != expected:
            raise RuntimeError('Incomplete sandbox fixtures; do not run this task')
        try:
            yield handle.sandbox_url
        finally:
            # Ground-truth verifier files become visible only after generation.
            if runner.inject_grader_files(handle, task, task_dir=str(task_dir)) != len(task.sandbox_grader_files):
                raise RuntimeError('Incomplete grader fixtures; do not score this task')
            snapshot = _collect_env_snapshot(handle.sandbox_url, task)
            for relative in task.local_grader_files:
                snapshot[f'local_file:{relative}'] = dict(
                    encoding='base64', content=base64.b64encode((task_dir / relative).read_bytes()).decode())
            Path(snapshot_path).write_text(json.dumps(snapshot, ensure_ascii=False))
    finally:
        runner.stop_container(handle)
