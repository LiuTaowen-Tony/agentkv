# Claw evaluation on the public AgentKV runtime

Base repository: https://github.com/LiuTaowen-Tony/agentkv

- Root base commit: `b5280b7c42bd90962712c19f8e0047c89ca40d6d`
- Engine base commit: `254c57bc84e4a7895159ba1062bd46c83626f511`
- BFCL submodule: `c1c222ed87e1cf2ad721e332bdb8ae977ba9cc31`
- tau2 submodule: `b761585177de694ad6ac83eff70f1f0cf7af4600`

The complete public engine is used, including optimized query-ring writes/reads,
buffered host history, chunked-prefill support, and the compaction implementations.
This branch adds Muse/North model support, native prompt phases and stop tokens,
per-head logical positions for compressed sliding attention, session cleanup,
and the Claw adapter. The `perf/claw-batching` branches in the root and engine
repositories preserve these changes; the root gitlink pins the engine revision.
They are not part of the original release identified by the base commits above.
Historical run directories record their own patches and source hashes and are
kept separately from this code repository.

## Checkout and dependencies

```bash
git clone --recursive --branch perf/claw-batching git@github.com:LiuTaowen-Tony/agentkv.git
cd agentkv
export CLAW_REPO=/path/to/claw-eval
export PYTHONPATH="$PWD/engine/python:$CLAW_REPO/src:$PWD/experiment/claw_eval"
```

Use the Claw checkout at `5680b8b11ff2ee5dd2b07b89086a29a5c5c984d7` and
pass `--claw-repo "$CLAW_REPO"` to `run.py` or `parallel.py`. Install its
dependencies in the evaluation environment. Muse/North validation used
PyTorch 2.9.1+cu128 and Transformers 5.18.0.dev0, which is outside the base
engine's Transformers pin; the default engine installation alone does not
provide this model environment. GPU tests also require CUDA and Ninja on PATH.
The tokenizer tests use local model snapshots and the suite/resume tests use
the original host's Claw checkout; those test paths must be adjusted on another
host. No model weights, sandbox images, or evaluation outputs are bundled.

## Comparison recipes

| Label | Server plan | Configuration |
|---|---|---|
| Dense | `identity` | No eviction |
| AgentKV q32 | `agentkv-B` | Public default: q32, 4 stages, obs8, sink16, pool1, GQA mean, attention-only |
| StageQ+R1KV q24 | `stageq-r1kv-q24-B` | Public StageQEvictionPlan class with q24, 4 stages, obs24, sink8, pool7, GQA max |
| R-KV recent32 | `rkv-recent32-B` | Public R1KVEvictionPlan class with observation_window=32 |

`B` is 6114, 4096, or 2048. The two explicit comparison aliases preserve the
previously requested experimental configurations. They do not alter public
`agentkv-B` or `rkv-B` defaults; public `rkv-B` uses observation_window=8.

## Protocol and limitations

- Muse and North run on separate GPUs. The concurrent runner uses up to four
  independent sessions, each with isolated mock-service state.
- Six Claw mock-service tasks, three greedy trials per task, with persistent KV.
- No separate thinking/output cap. Each call receives the remaining native context.
- Compaction interval 128 generated tokens; no prefill or parked-session compaction.
  B is the retained size after an eviction, not a strict cache-size ceiling.
- Preserve page1 / FA and unchunked prefill to isolate the runtime change.
- The new compressed sliding-attention adapter still uses eager SDPA with logical
  masks. CUDA Graph remains disabled for these hybrid-model compressed runs.
  Public chunked-prefill/graph support does not imply that this adapter supports it.
- Keep Transformers 5.18.0.dev0 for the new model definitions, outside the public
  package's older dependency pin. PYTHONPATH selects this engine without changing
  the shared environment's editable installation.
- Judge: local Qwen3-30B-A3B-Instruct-2507.
- Fresh dense and compressed results belong to this runtime; old runtime results
  remain in separate directories.

The diagnostic replay alone uses a 2048-output-token cap to reproduce the earlier
compression regression. It is a correctness gate, not a formal evaluation score.

## Concurrent evaluation

`parallel.py --concurrency 4` runs each task/trial in its own subprocess and assigns
one disjoint mock-service port range per active worker. The sequential `run.py`
remains available; `--trial-start` preserves the original trial identifier.

The server uses `--max-running-requests 4 --admission-output-reserve-tokens 128`.
The latter reserves a rolling amount of future KV for admission; it does not
modify `max_tokens` or the context limit. The default value 0 retains the public
engine's full-output reservation. Existing KV-pressure handling remains active.

Mock ports must be below the system ephemeral range (32768 on this host), to avoid
the CRM startup collision observed at port 34110 in the previous serial run.
The batch diagnostic uses bounded 160 + 32 token calls and scheduler profiling to
measure bs1/2/4, verify real eviction, and exercise session park/resume/close.
These diagnostic limits are never passed to the formal evaluation runner.
