#!/usr/bin/env bash
# Accuracy eval of the running Qwen4 Splash server, one server configuration per run (~12-20 min, capped at 25 min).
# It doesn't start or stop the server: start the configuration first, then run this, then the next configuration.
#   needle    keyed codes at 10/50/90% depth of 16K/64K/110K/125K-token haystacks, each asked separately
#   multihop  facts at 10/50/85% (a 3-hop chain) and 15/90% (a product) of a 110K haystack, with decoys
#   short     13 exact-answer word problems + 10 Python functions run against tests in a sandbox (no network)
# Reasoning effort stays high (the model's default); sampling is the server's published one with a fixed seed per
# item; each run uses its own cache_salt, so no cached KV from another run or configuration is read.
# Writes logs/qwen4/accuracy/<timestamp>/{results.jsonl,summary.md,run.json,replies/} and prints the summary path.
#
#   MODEL_PROFILE=qwen4 SPLASH_ENGINE=qwen4-hybrid scripts/serve-splash.sh      # (another shell) the configuration
#   SPLASH_ENGINE=qwen4-hybrid scripts/eval-qwen4-accuracy.sh                     # SPLASH_ENGINE only labels the run
#   EVAL_SECTIONS=needle NEEDLE_CONTEXTS=110000,125000 scripts/eval-qwen4-accuracy.sh
#   scripts/eval-qwen4-accuracy.sh --compare logs/qwen4/accuracy/<run A> logs/qwen4/accuracy/<run B>
#   scripts/eval-qwen4-accuracy.sh --self-test         # offline tests of the harness (fake server, no GPU)
# Knobs (environment): EVAL_SECTIONS, NEEDLE_CONTEXTS, NEEDLE_DEPTHS, MULTIHOP_CONTEXT, EVAL_REASONING_EFFORT
# (high|xhigh), EVAL_SAMPLING (published|greedy), EVAL_SEED, EVAL_SHORT_REPEATS, EVAL_TIME_BUDGET_SECONDS,
# EVAL_CONFIG_LABEL, EVAL_URL, EVAL_TEST_PYTHON. Extra arguments go to the helper (e.g. --prompt-nonce).
# Repeatable outputs need the server started with SPLASH_EXTRA_ARGS="--verify-rows all" (README section 35).
set -uo pipefail
STACK_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
caller_engine="${SPLASH_ENGINE:-}"      # stack.env fills in the default engine; only the caller's choice labels a run
export MODEL_PROFILE=qwen4
source "$STACK_ROOT/config/stack.env"
helper="$STACK_ROOT/scripts/lib/eval_qwen4_accuracy.py"
case "${1:-}" in
  --self-test) shift; exec python3 -I "$STACK_ROOT/scripts/lib/test_eval_qwen4_accuracy.py" "$@" ;;
  --compare) shift; exec python3 -I "$helper" compare "$@" ;;
esac
server_url="${EVAL_URL:-http://$LLAMA_HOST:$SPLASH_PORT}"
curl -sf -m 3 "$server_url/v1/models" >/dev/null || {
  echo "error: no server on $server_url; start one: MODEL_PROFILE=qwen4 [SPLASH_ENGINE=...] scripts/serve-splash.sh" >&2
  exit 1
}
defender_percent=$(ps -Ao pcpu,comm | awk '/wdavdaemon|Defender/ {sum += $1} END {print sum + 0}')
conditions="$(pmset -g batt 2>/dev/null | head -1 | sed -E "s/^Now drawing from //; s/'//g"); \
$(pmset -g 2>/dev/null | awk '/powermode/ {print "powermode " $2}'); Defender CPU ${defender_percent}% at start"
python3 -I "$helper" run --url "$server_url" --out-root "$STACK_ROOT/logs/qwen4/accuracy" \
  --config-label "${EVAL_CONFIG_LABEL:-$caller_engine}" \
  --sections "${EVAL_SECTIONS:-needle,multihop,short}" \
  --needle-contexts "${NEEDLE_CONTEXTS:-16000,64000,110000,125000}" \
  --needle-depths "${NEEDLE_DEPTHS:-0.1,0.5,0.9}" \
  --multihop-context "${MULTIHOP_CONTEXT:-110000}" \
  --reasoning-effort "${EVAL_REASONING_EFFORT:-high}" \
  --sampling "${EVAL_SAMPLING:-published}" \
  --seed "${EVAL_SEED:-20261206}" \
  --short-repeats "${EVAL_SHORT_REPEATS:-1}" \
  --time-budget-seconds "${EVAL_TIME_BUDGET_SECONDS:-1500}" \
  --conditions "$conditions" \
  "$@"
