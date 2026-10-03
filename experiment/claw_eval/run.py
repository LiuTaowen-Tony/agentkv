"""Run a fixed mock-service Claw-Eval pilot using the AgentKV server.

Uses upstream task definitions, prompt builder, agent loop and JSONL traces.
No shell/browser tools are exposed. Missing judge means unscored, never pass=0.
"""
import argparse
from contextlib import nullcontext
from dataclasses import asdict
import json
import os
from pathlib import Path
import socket
import subprocess
import time
from urllib.parse import urlparse

os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')


def main(args):
    import transformers
    from claw_eval.config import ModelConfig, MediaConfig, PromptConfig
    from claw_eval.models.task import TaskDefinition
    from claw_eval.runner.loop import run_task
    from claw_eval.runner.services import ServiceManager
    from claw_eval.trace.reader import load_trace
    from transformers import AutoTokenizer
    from minisgl.tokenizer.server import _patch_chat_template_for_preserved_think
    from minisgl.eviction import create_eviction_plan
    from provider import AgentKVProvider

    args.output = args.output.resolve()
    if any((args.output / f).exists() for f in ('results.json', 'model-calls.jsonl')):
        raise ValueError('choose a fresh output directory; existing traces must not be overwritten')
    args.output.mkdir(parents=True, exist_ok=True)
    repo = args.claw_repo.resolve()
    tasks = [TaskDefinition.from_yaml(repo / 'tasks' / task / 'task.yaml') for task in args.tasks]
    for task in tasks:
        # This pilot supports local mock APIs only; no arbitrary host execution.
        assert not task.user_agent.enabled and not task.prompt.attachments
        assert all(urlparse(t.url).hostname in ('localhost', '127.0.0.1') for t in task.tool_endpoints)
        assert not task.environment.enable_compact, 'pilot preserves full conversation history'
        task.apply_port_offset(args.port_offset)
    os.environ['NO_PROXY'] = os.environ.get('NO_PROXY', '') + ',localhost,127.0.0.1'
    os.chdir(repo)
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    if '<|im_start|>' in (tokenizer.chat_template or ''):
        _patch_chat_template_for_preserved_think(tokenizer)
    metadata = dict(model=str(args.model), backend=args.plan, eviction_plan=args.plan,
                    eviction_config=asdict(create_eviction_plan(args.plan)),
                    model_revision=args.model.name, transformers_version=transformers.__version__,
                    tasks=args.tasks, trials=args.trials, max_output_tokens=args.max_tokens,
                    context_window=args.context_window, temperature=0,
                    output_policy='remaining_model_context' if args.max_tokens is None else 'fixed_limit',
                    token_count_source='retokenized_estimate',
                    claw_revision=subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=repo, text=True).strip(),
                    agentkv_revision=subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=Path(__file__).parent, text=True).strip(),
                    engine_revision=subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=Path(__file__).resolve().parents[2] / 'engine', text=True).strip(),
                    judge_status='not_configured', prompt_config=PromptConfig().model_dump(),
                    sandbox_tools=args.sandbox, sandbox_image=args.sandbox_image if args.sandbox else None)
    (args.output / 'config.json').write_text(json.dumps(metadata, indent=2))
    results = []
    for task in tasks:
        # Refuse to reuse/reset an unrelated service already listening here.
        for svc in task.services:
            with socket.socket() as sock:
                if sock.connect_ex(('127.0.0.1', svc.port)) == 0:
                    raise RuntimeError(f'mock port already occupied: {svc.port}')
        with ServiceManager(task.services, cwd=repo, mock_today=task.environment.mock_today) as services:
            for trial in range(args.trial_start, args.trial_start + args.trials):
                services.reset_all()
                provider = AgentKVProvider(args.base_url, tokenizer, str(args.model),
                                           args.max_tokens, args.context_window, args.output / 'model-calls.jsonl')
                before = 0
                start = time.monotonic()
                row = dict(task=task.task_id, trial=trial, session_id=provider.session_id, score=None, passed=None, grading_status='awaiting_judge')
                trial_dir = args.output / f'trial-{trial}'
                trial_dir.mkdir(exist_ok=True)
                path = None
                try:
                    if args.sandbox:
                        from task_sandbox import task_sandbox
                        snapshot = trial_dir / f'{task.task_id}_env_snapshot.json'
                        row['env_snapshot'] = str(snapshot)
                        sandbox = task_sandbox(task, snapshot, provider.session_id, args.sandbox_image)
                    else:
                        sandbox = nullcontext(None)
                    with sandbox as sandbox_url:
                        path = run_task(task, provider, trace_dir=trial_dir,
                                        model_cfg=ModelConfig(model_id=provider.model_id, context_window=args.context_window),
                                        media_cfg=MediaConfig(enabled=False), prompt_cfg=PromptConfig(),
                                        sandbox_tools=args.sandbox, sandbox_url=sandbox_url)
                except Exception as exc:
                    row.update(error=f'{type(exc).__name__}: {exc}', completed_trajectory=False)
                    # Upstream still writes the terminal trace and audits on
                    # exceptions. Retain partial actions for review/grading.
                    candidates = list(trial_dir.glob(f'{task.task_id}_*.jsonl'))
                    if len(candidates) == 1:
                        path = candidates[0]
                finally:
                    try:
                        provider.close()
                    except Exception as exc:
                        row.update(error=f'Session cleanup failed: {exc}', completed_trajectory=False)
                if path is not None:
                    _, messages, dispatches, _, end, _ = load_trace(path)
                    row.update(trace=str(path), turns=end.total_turns, tool_calls=len(dispatches),
                               tool_errors=sum(d.response_status >= 400 for d in dispatches),
                               failure_modes=end.failure_modes, completed_trajectory=not end.failure_modes and 'error' not in row,
                               final_answer=next((m.message.text for m in reversed(messages)
                                                  if m.message.role == 'assistant'), ''))
                calls = provider.records[before:]
                limited = sum(c['finish_reason'] == 'length' for c in calls)
                if limited:
                    row['completed_trajectory'] = False
                    row['failure_modes'] = row.get('failure_modes', []) + ['max_output_tokens']
                row['output_limited_calls'] = limited
                row.update(wall_s=time.monotonic()-start, model_calls=len(calls),
                           input_tokens=sum(c['input_tokens'] for c in calls),
                           output_tokens=sum(c['output_tokens'] for c in calls),
                           max_context_tokens=max((c['context_boundary'] for c in calls), default=0),
                           model_s=sum(c['generation_s'] for c in calls),
                           partition_ms=sum(c['partition_ms'] for c in calls))
                results.append(row)
                (args.output / 'results.json').write_text(json.dumps(results, indent=2, ensure_ascii=False))
                print('RESULT ' + json.dumps({k:v for k,v in row.items() if k!='final_answer'}, ensure_ascii=False), flush=True)

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', type=Path, required=True)
    parser.add_argument('--claw-repo', type=Path, default=Path('/home/tl2020/claw-eval'))
    parser.add_argument('--base-url', required=True)
    parser.add_argument('--plan', required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--tasks', nargs='+', default=['T002_email_triage', 'T004_calendar_scheduling',
                        'T008_todo_management', 'T010_contact_lookup', 'T012_expense_report', 'T032_escalation_budget_triage'])
    parser.add_argument('--trials', type=int, default=3)
    parser.add_argument('--trial-start', type=int, default=0)
    parser.add_argument('--max-tokens', type=int, default=None, help='Default: all remaining model context; no separate thinking/output cap')
    parser.add_argument('--context-window', type=int, default=32768)
    parser.add_argument('--port-offset', type=int, default=10000)
    parser.add_argument('--sandbox', action='store_true')
    parser.add_argument('--sandbox-image', default='localhost/claw-eval-agent:155')
    main(parser.parse_args())
