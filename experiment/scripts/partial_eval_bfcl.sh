#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT_DIR"

if [[ -z "${RESULT_DIR:-}" ]]; then
  echo "RESULT_DIR is required" >&2
  exit 1
fi

result_dir="$RESULT_DIR"
if [[ "$result_dir" != /* ]]; then
  result_dir="$ROOT_DIR/$result_dir"
fi
if [[ ! -d "$result_dir" ]]; then
  echo "missing result dir: $result_dir" >&2
  exit 1
fi

run_dir="$(dirname "$result_dir")"
eval_ts="$(date +%Y%m%d_%H%M%S)"
score_dir="$run_dir/partial_scores/$eval_ts"
log_path="$run_dir/logs/partial_eval_$eval_ts.log"
bfcl_models="${BFCL_MODELS:-qwen3-8b-minisglang-prompt}"
category="${BFCL_TEST_CATEGORY:-multi_turn_base}"
PYTHON_BIN="${PYTHON_BIN:-python}"

mkdir -p "$score_dir" "$(dirname "$log_path")"

echo "[partial-eval] models=$bfcl_models"
echo "[partial-eval] task=$category"
echo "[partial-eval] results=$result_dir"
echo "[partial-eval] scores=$score_dir"

export PYTHONPATH="$ROOT_DIR/gorilla/berkeley-function-call-leaderboard${PYTHONPATH:+:$PYTHONPATH}"
"$PYTHON_BIN" -m bfcl_eval evaluate \
    --model "$bfcl_models" \
    --test-category "$category" \
    --result-dir "$result_dir" \
    --score-dir "$score_dir" \
    --partial-eval 2>&1 | tee "$log_path"
