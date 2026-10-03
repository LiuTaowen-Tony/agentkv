# AgentKV Claw Eval pilot

This file records the original pilot and its historical results. The current
open-source layout uses `engine/`; follow [OPEN_SOURCE_RUNTIME.md](OPEN_SOURCE_RUNTIME.md)
for the concurrent runner and current runtime settings. Absolute artifact paths
below identify the original evaluation host and are not bundled dependencies.

This adapter runs the upstream Claw agent loop, local mock services, and traces
against AgentKV's persistent OpenAI-compatible API. It does not change the
eviction algorithm or task definitions. Each trial has its own session; tool
turns reuse that session and preserve the exact raw assistant output, including
reasoning and tool-call formatting. Changed prompt prefixes fail explicitly.

The initial pilot uses Qwen3-8B, 6 tasks × 3 greedy trials, context 32768,
2048 output tokens per call, and batch size 1. Compare `identity` with the
repository's `agentkv-1024` alias (StageQ/R1KV, 4 query stages, 24 anchors,
8 sink tokens). This is a pilot of this code revision, not the full Claw
leaderboard or a reproduction of a paper's score.

Server settings: FA attention, page size 1, prefill chunks 4096, compaction
interval 128, `--no-compact-after-prefill --no-compact-before-park`, matching
the existing AgentKV runner defaults for compaction triggers. Turn on
`--compact-debug-jsonl` to check actual compaction by session ID.

Use `python experiment/claw_eval/serve.py [normal minisgl server arguments]`
for the measured rerun. This enables `torch.use_deterministic_algorithms(True)`
in the parent and spawned workers, with `CUBLAS_WORKSPACE_CONFIG=:4096:8`.
The original AgentKV revision performs CUDA indexed writes to repeated query-ring
slots during prefill. A targeted test of its actual scheduler metadata path
failed the latest-query/position invariant in 20/20 default-mode trials; with
deterministic mode, all 20 passed. The original nondeterministic pilot is retained
separately as diagnostic data. That initial Qwen pilot did not change the
eviction or attention source; the later native-model attention port is described below.
The session-close handler also reuses `_free_req_resources` so it clears query
anchors before returning the request slot. The old close path freed KV and the
slot but left query-ring size, positions, and stage anchors live. A regression
test first failed on the old code, then passed with this cleanup fix. The final
compressed run uses both deterministic writes and this fix; the intermediate
deterministic-only run is diagnostic and was stopped.

```bash
export PYTHONPATH=/path/to/claw-eval/src:$PWD/engine/python
/home/tl2020/.conda/envs/minisgl-profile/bin/python -m unittest discover \
  -s experiment/claw_eval -p 'test_*.py' -v

/home/tl2020/.conda/envs/minisgl-profile/bin/python experiment/claw_eval/run.py \
  --model /path/to/Qwen3-8B --base-url http://127.0.0.1:19220/v1 \
  --plan agentkv-1024 --max-tokens 2048 --output /path/to/fresh-run --port-offset 17000
```

The server must already be running with the stated plan. The `--plan` runner
argument is a label, not a server configuration switch. Archive server arguments
and revision alongside the results. All mock ports must be unused before a task
starts. No external tools or paid APIs are used.

Results remain unscored until graded. The existing independent grader at
`/home/tl2020/minisgl-paging/scripts/grade_claw_eval.py` can grade these traces
without importing the Qmix engine; it uses upstream Claw graders and the local
Qwen3-30B-A3B-Instruct-2507 judge. Preserve its revision/source and judge provenance.

AgentKV's API currently returns zero token usage and a placeholder stop reason.
The adapter logs retokenized counts as estimates, not measured generation token
counts. It rejects unfinished thinking/tool markup and estimated output-limit
hits. Raw responses and task failures are retained for auditing. Consequently
this pilot is not a reliable decode-throughput measurement. Three greedy repeats
do not constitute independent stochastic samples.

Output-limit counts are a lower bound because retokenizing generated text can
produce fewer tokens than were actually generated. Always report incomplete
output/runtime-error counts as well, and inspect the original traces.

## Muse and North without a separate thinking cap

Omitting `--max-tokens` now gives each request the entire remaining configured
context. Use the native capacity in BOTH the server and runner: 131072 for
Muse-Glimmer-30B and 500000 for North-Mini-Code-1.0. There is no separate reasoning
budget and no HTTP read timeout. Claw's task turn/time rules remain unchanged.
Use the model environment at `/home/tl2020/minisgl-paging/artifacts/model-env/bin/python`
for these newer Transformers architectures. Exact commands are archived in
`/home/tl2020/agentkv-claw-results/20260917-native-unlimited/*/{server,runner}.json`.

The model backbones, weight mapping, North MoE rounding, and native tool parsers
are ported from the existing MiniSGL/Qmix project. The AgentKV selection algorithm
is unchanged and runs on all layers. Compressed sliding-window attention uses
per-layer/per-head retained ORIGINAL positions with an explicit causal window;
applying the window to compacted physical offsets would be incorrect. This path
requires TP=1 and disables CUDA graphs; it is a correctness baseline, not a speed
optimization. Uncompressed sliding layers retain FlashAttention windowing.

The initial Muse/North runs had a correctness bug: the eviction manager only
persisted per-layer/head positions with `compact_debug=True`, while these runs
used only `compact_debug_jsonl=True`. The native attention port therefore used
incorrect position/window information after actual eviction. Those post-eviction
trajectories are invalid for quality comparisons. The manager now always keeps
this state for sliding-window models, and attention rejects missing per-head
positions after compaction. Regression coverage verifies two successive
evictions and the values admitted by each head's logical window without debug.
Diagnosis artifacts are in
`/home/tl2020/agentkv-claw-results/20260917-position-fix`.

North's START_ACTION and Muse's ATEM protocols render only new tool-result
suffixes, while cached assistant output stays byte-for-byte intact. Muse stops
on its native `<|eot|>` as well as EOS. Native control markers route queries to
the same AgentKV stages during prefill and decode. Any rewritten conversation
prefix fails rather than silently reusing inconsistent cache.

Reference generation checks reuse saved Transformers inputs/outputs: Muse
matches all three 8-token probes (short, beyond the local window, and multiturn).
North matches short and multiturn probes but retains the previously documented
long-input divergence. Results must use the same ported dense backbone as the
comparison and must not claim full North/Transformers numerical equivalence.
