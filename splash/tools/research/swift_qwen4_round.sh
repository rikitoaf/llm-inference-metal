#!/usr/bin/env bash
# Swift Qwen4 round (2026-12-19; logs/qwen4/research-swift-qwen4-2026-12-19.md): UkisAI's Swift Qwen4-35B-A3B
# (GSQ-RCO IQ3_XXS, QWEN4_QUANT=Swift-GSQ-RCO-IQ3_XXS) against the base Qwen4 GSQ-RCO IQ3_XXS, both on our hybrid
# engine with 4-bit TurboQuant KV (SPLASH_ENGINE=qwen4-hybrid, turbo-int4; user: "our hybrid 4bit turboquant. use
# it"), one server at a time, unattended. Writes everything to logs/qwen4/swift-round/<timestamp>/ (summary.md says
# what each file is and how to judge it). Takes the GPU lock and refuses to start while a model server is up.
#   S1  speed: scripts/ab-qwen4-kv.sh, the two models at 32K / 110K / 125K. Compare ms per decode cycle (should be
#       equal: same bytes) and tokens per cycle (the DFlash2 draft was trained on the base model, so its acceptance
#       on Swift may be lower), prefill, and the needle.
#   S2  Swift on its own server: doctor, the accuracy eval at effort xhigh (Swift's setting), the platform bench
#       (all 28 tasks, 1 rep) through dsh at xhigh.
#   S3  base on its own server: the same at effort high (today's setting).
#   Then: the accuracy comparison, the bench diff (pass rate, wall time, decode tokens per task), servers stopped.
#   splash/tools/research/swift_qwen4_round.sh              # ~2.5 h
#   STEPS="S2 S3" splash/tools/research/swift_qwen4_round.sh
set -uo pipefail
STACK_ROOT="$(cd "$(dirname "$0")/../../.." && pwd)"
cd "$STACK_ROOT"
steps="${STEPS:-S1 S2 S3}"
run_directory="$STACK_ROOT/logs/qwen4/swift-round/$(date +%Y%m%d-%H%M%S)"
mkdir -p "$run_directory"
server_url="http://127.0.0.1:${SPLASH_PORT:-8000}"
swift_quant=Swift-GSQ-RCO-IQ3_XXS base_quant=GSQ-RCO-IQ3_XXS
label_day=$(date +%m%d)
swift_label="swift-hybrid-$label_day" base_label="base-hybrid-$label_day"
platform_bench="$STACK_ROOT/workspace/platform-bench/run_bench.py"
gpu_lock=/tmp/splash-gpu.lock

log_progress() { echo "$(date '+%H:%M:%S') $*" | tee -a "$run_directory/progress.log"; }
stop_servers() { "$STACK_ROOT/scripts/stop.sh" >> "$run_directory/stop.log" 2>&1; sleep 5; }
save_status() { curl -sf -m 10 "$server_url/status" -o "$run_directory/$1" || log_progress "  no /status for $1"; }
newest_directory() { ls -td "$1"/*/ 2>/dev/null | head -1; }

# Starts qwen4-hybrid (turbo-int4 KV) serving QUANT; waits until it serves (20 min cap: the first start of a new model
# prepares its store, ~30 s, and compiles the turbo kernels once, ~25 s).
start_hybrid_server() {
  local quant="$1" serve_log="$2"
  stop_servers
  env MODEL_PROFILE=qwen4 QWEN4_QUANT="$quant" SPLASH_ENGINE=qwen4-hybrid SPLASH_IDLE_STOP=off \
    nohup "$STACK_ROOT/scripts/serve-splash.sh" > "$serve_log" 2>&1 &
  local server_pid=$! started_epoch
  started_epoch=$(date +%s)
  while (( $(date +%s) - started_epoch < 1200 )); do
    if curl -sf -m 3 "$server_url/v1/models" >/dev/null; then
      log_progress "  server ready after $(( $(date +%s) - started_epoch )) s ($quant)"
      return 0
    fi
    kill -0 "$server_pid" 2>/dev/null || break
    sleep 5
  done
  log_progress "  server FAILED to start ($quant); see $serve_log"
  return 1
}

# One model on its own server: doctor, accuracy eval, platform bench. run_model_step NAME QUANT EFFORT BENCH_LABEL
run_model_step() {
  local name="$1" quant="$2" effort="$3" bench_label="$4"
  log_progress "$name: $quant on qwen4-hybrid turbo-int4, effort $effort"
  if ! start_hybrid_server "$quant" "$run_directory/$name-serve.log"; then return 1; fi
  save_status "$name-status-start.json"
  env MODEL_PROFILE=qwen4 QWEN4_QUANT="$quant" SPLASH_ENGINE=qwen4-hybrid "$STACK_ROOT/scripts/doctor.sh" \
    > "$run_directory/$name-doctor.log" 2>&1
  local doctor_exit=$?
  log_progress "  doctor exit $doctor_exit ($name-doctor.log)"
  env EVAL_REASONING_EFFORT="$effort" EVAL_TIME_BUDGET_SECONDS=2700 EVAL_CONFIG_LABEL="$name qwen4-hybrid turbo-int4 $effort" \
    SPLASH_ENGINE=qwen4-hybrid "$STACK_ROOT/scripts/eval-qwen4-accuracy.sh" > "$run_directory/$name-accuracy.log" 2>&1
  local accuracy_exit=$?
  local accuracy_directory; accuracy_directory="$(newest_directory "$STACK_ROOT/logs/qwen4/accuracy")"
  echo "${accuracy_directory%/}" > "$run_directory/$name-accuracy-directory.txt"
  log_progress "  accuracy exit $accuracy_exit: $(grep -m1 'Total:' "$accuracy_directory/summary.md" 2>/dev/null | tr -d '*') ($accuracy_directory)"
  # dsh reads QWEN4_QUANT for its label and effort (config/stack.env DSH_REASONING_EFFORT: xhigh for Swift).
  env MODEL_PROFILE=qwen4 QWEN4_QUANT="$quant" SPLASH_ENGINE=qwen4-hybrid \
    python3 "$platform_bench" --label "$bench_label" --reps 1 > "$run_directory/$name-platform-bench.log" 2>&1
  local bench_exit=$?
  log_progress "  platform bench exit $bench_exit ($name-platform-bench.log): $(grep -m1 -E '^pass ' "$run_directory/$name-platform-bench.log")"
  save_status "$name-status-end.json"
}

# --- checks before the GPU is touched ---
swift_part_one="$HOME/models/Swift-Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS/Swift-Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf"
for part in "$swift_part_one" "${swift_part_one%-00001-of-00002.gguf}-00002-of-00002.gguf"; do
  [[ -s "$part" ]] || { log_progress "error: $part is missing (download or hard link unfinished)"; exit 2; }
done
if curl -sf -m 3 "$server_url/v1/models" >/dev/null; then
  log_progress "error: a model server is up on $server_url (yours?); stop it with scripts/qwen stop, then rerun"; exit 2
fi
mkdir "$gpu_lock" 2>/dev/null || { log_progress "error: the GPU lock $gpu_lock is held (another test?)"; exit 3; }
trap 'stop_servers; rmdir "$gpu_lock" 2>/dev/null' EXIT
log_progress "Swift Qwen4 round: steps $steps; results in $run_directory"
pmset -g batt | head -1 >> "$run_directory/conditions.txt"; pmset -g | grep -i powermode >> "$run_directory/conditions.txt"

if [[ " $steps " == *" S1 "* ]]; then
  log_progress "S1: speed A/B, base vs Swift, qwen4-hybrid turbo-int4"
  # ab-qwen4-kv.sh starts and stops a server per arm itself.
  ARMS="qwen4-hybrid:turbo-int4:$base_quant qwen4-hybrid:turbo-int4:$swift_quant" "$STACK_ROOT/scripts/ab-qwen4-kv.sh" \
    > "$run_directory/s1-speed-ab.log" 2>&1
  ab_exit=$?
  ab_directory="$(newest_directory "$STACK_ROOT/logs/qwen4/kv-ab")"
  echo "${ab_directory%/}" > "$run_directory/s1-speed-ab-directory.txt"
  log_progress "  speed A/B exit $ab_exit ($ab_directory)"
fi
[[ " $steps " == *" S2 "* ]] && run_model_step s2-swift "$swift_quant" xhigh "$swift_label"
[[ " $steps " == *" S3 "* ]] && run_model_step s3-base "$base_quant" high "$base_label"
stop_servers

# --- the comparison ---
{
  echo "# Swift Qwen4 round $(basename "$run_directory")"
  echo
  echo "Both models: GSQ-RCO IQ3_XXS on qwen4-hybrid (release kernels) with turbo-int4 KV, 256K window, 18G, one"
  echo "request at a time. Swift at effort xhigh (what it was trained for), base at high (today's setting)."
  echo "Conditions: $(tr '\n' ' ' < "$run_directory/conditions.txt")"
  echo
  echo "How to judge:"
  echo "- Speed (S1): ms per decode cycle should match (same bytes); tokens per cycle is the draft's acceptance."
  echo "- Accuracy: 38 items, so it catches breakage, not small differences."
  echo "- Platform bench: pass rate and score first; then wall time and decode tokens per task (Swift's claim is"
  echo "  ~half the thinking). One rep a task, so single-task differences are noise; look at the totals."
  echo
  echo "## progress.log"; echo '```'; cat "$run_directory/progress.log"; echo '```'
  if [[ -f "$run_directory/s1-speed-ab-directory.txt" ]]; then
    echo; echo "## S1 speed A/B ($(cat "$run_directory/s1-speed-ab-directory.txt"))"
    cat "$(cat "$run_directory/s1-speed-ab-directory.txt")/summary.md" 2>/dev/null
  fi
  if [[ -f "$run_directory/s2-swift-accuracy-directory.txt" && -f "$run_directory/s3-base-accuracy-directory.txt" ]]; then
    echo; echo "## Accuracy: base (high) vs Swift (xhigh)"; echo '```'
    "$STACK_ROOT/scripts/eval-qwen4-accuracy.sh" --compare "$(cat "$run_directory/s3-base-accuracy-directory.txt")" \
      "$(cat "$run_directory/s2-swift-accuracy-directory.txt")" 2>&1
    echo '```'
  fi
  echo; echo "## Platform bench: $base_label vs $swift_label"; echo '```'
  python3 "$platform_bench" --diff "$base_label" "$swift_label" 2>&1
  echo '```'
} > "$run_directory/summary.md"
log_progress "done; servers stopped. Read $run_directory/summary.md"
