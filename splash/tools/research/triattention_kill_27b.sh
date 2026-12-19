#!/usr/bin/env bash
# Kill experiment K2 of logs/qwen4/research-triattention.md (Qwen3.8-27B on our Splash 1.2.1 tree): one GPU prefill
# of a ~64K agent prompt with SPLASH_CAPTURE_DUMP (the inputs of attention layers 3, 31 and 63), then a CPU-only
# analysis (splash/tools/research/triattention_27b_analysis.py): Q/K concentration, the rotary vs position-free share
# of q.k, and how much exact attention mass TriAttention's prior keeps at B = 2K-16K against recency, Quest-style page
# bounds and the oracle. Writes logs/splash/triattention-k2/<timestamp>/summary.md.
#
#   splash/tools/research/triattention_kill_27b.sh [--dry-run]
#   splash/tools/research/triattention_kill_27b.sh --analysis-only RUN_DIR      (CPU part again, e.g. other layers)
#
# Environment: K2_PROMPT_TOKENS (64000), K2_LAYERS (2,30,62), K2_ROWS (256), K2_QUERY_LAYOUT (per-head).
# GPU: about 5 min (decode-run of splash/dev-prefill-attn, 1 new token). Disk: ~2 GB of capture. CPU: ~10-30 min.
# Pre-flight: refuses on battery and while a server answers on the Splash port; takes /tmp/splash-gpu.lock as the other
# GPU tools do.
set -uo pipefail
STACK_ROOT="$(cd "$(dirname "$0")/../../.." && pwd)"
source "$STACK_ROOT/config/stack.env"
source "$STACK_ROOT/scripts/lib/system.sh"
S="$STACK_ROOT/splash"
DEV="$S/dev-prefill-attn"
MODEL="$S/splash-src/install/models/.selections/fb0aa6e23bdecc7d24023adea3bcae72062d1c103ab1578902b00a2ebb3f500f"
GGUF="$MODEL/target/Qwen3.8-27B-UD-IQ3_XXS.gguf"
PROMPT_PY=/opt/homebrew/bin/python3          # longctx_prompts.py needs transformers' tokenizer (as longctx_profile.sh)
[[ -x "$PROMPT_PY" ]] || PROMPT_PY=python3
NUMPY_PY="$S/splash-src/.venv/bin/python"     # numpy
layers="${K2_LAYERS:-2,30,62}"

analyze() {   # RUN_DIR
  "$NUMPY_PY" -I -B "$S/tools/research/triattention_27b_analysis.py" --capture "$1/capture.bin" --gguf "$GGUF" \
    --out "$1" --layers "$layers" --rows "${K2_ROWS:-256}" --query-layout "${K2_QUERY_LAYOUT:-per-head}" \
    2>&1 | tee -a "$1/analysis.log"
}

if [[ "${1:-}" == "--analysis-only" ]]; then
  [[ -s "${2:-}/capture.bin" ]] || { echo "error: no capture.bin in '${2:-}'" >&2; exit 2; }
  analyze "$2"; exit $?
fi

run_directory="$STACK_ROOT/logs/splash/triattention-k2/$(date +%Y%m%d-%H%M%S)"
prompt_file="$run_directory/prompt.txt"
prompt_command=("$PROMPT_PY" -B "$S/tools/longctx_prompts.py" "$prompt_file" --targets "${K2_PROMPT_TOKENS:-64000}" --first-task 2)
capture_environment=(SPLASH_CAPTURE_DUMP="$run_directory/capture.bin" SPLASH_CAPTURE_LAYERS="$layers")
capture_command=("$DEV/build/engine-tests/decode-run" "$DEV/build/splash.metallib" "$MODEL" "$prompt_file"
                 --new-tokens 1 --kv-format turbo-int4)
if [[ "${1:-}" == "--dry-run" ]]; then
  echo "prompt:   ${prompt_command[*]}"
  echo "capture:  (cd $DEV && env ${capture_environment[*]} ${capture_command[*]})"
  echo "analysis: $NUMPY_PY -I -B $S/tools/research/triattention_27b_analysis.py --capture $run_directory/capture.bin --gguf $GGUF --out $run_directory --layers $layers"
  exit 0
fi

on_ac_power || { echo "error: on battery power; plug in" >&2; exit 3; }
curl -sf -m 3 "http://$LLAMA_HOST:$SPLASH_PORT/health" >/dev/null && { echo "error: a server is up on :$SPLASH_PORT; stop it first (scripts/stop.sh)" >&2; exit 3; }
[[ -x "${capture_command[0]}" ]] || { echo "error: no decode-run in $DEV/build/engine-tests (make -C $DEV build/engine-tests/decode-run)" >&2; exit 2; }
mkdir -p "$run_directory"
"${prompt_command[@]}" > "$run_directory/prompt.log" 2>&1 || { echo "error: prompt generation failed (prompt.log)" >&2; exit 1; }
echo "prompt tokens: $(awk '{print NF}' "$prompt_file" | head -1)" | tee "$run_directory/steps.log"

lock_held=0
until mkdir /tmp/splash-gpu.lock 2>/dev/null; do sleep 10; done
lock_held=1
trap '(( lock_held )) && rmdir /tmp/splash-gpu.lock 2>/dev/null' EXIT
(cd "$DEV" && env "${capture_environment[@]}" "${capture_command[@]}") > "$run_directory/decode-run.log" 2>&1
capture_status=$?
rmdir /tmp/splash-gpu.lock 2>/dev/null; lock_held=0
(( capture_status == 0 )) || { echo "error: decode-run failed ($capture_status; decode-run.log)" | tee -a "$run_directory/steps.log"; exit 1; }
ls -la "$run_directory/capture.bin" | tee -a "$run_directory/steps.log"
analyze "$run_directory"
