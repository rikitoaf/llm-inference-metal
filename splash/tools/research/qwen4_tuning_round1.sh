#!/usr/bin/env bash
# Qwen4 tuning round 1 (HANDOFF-QWEN4 §9h): the serial GPU experiments from
# logs/qwen4/research-engine-levers-2026-12-06.md that need no user decision, one server at a time:
#   E0  decode-profile census (no server): host-step and boundary cost per decode cycle, the step-rows cost line
#   E5  memory curve on qwen4-hybrid turbo-int4: SPLASH_MAX_MEMORY 18G (baseline, same conditions), 16G, 15G
#   E3  256K context (SPLASH_MAX_CONTEXT=262144): 32K / 125K / 200K bench
#   E2  64G persistent cache: four 110K sessions, a restart, then resends (prefix reuse from the SSD)
# Output: logs/qwen4/tuning/<timestamp>/ (progress.log, one log per step, /status snapshots). Stops servers at the end.
#   splash/tools/research/qwen4_tuning_round1.sh            # ~60-80 min
#   STEPS="E3 E2" splash/tools/research/qwen4_tuning_round1.sh
set -uo pipefail
STACK_ROOT="$(cd "$(dirname "$0")/../../.." && pwd)"
cd "$STACK_ROOT"
export DEVELOPER_DIR=/Library/Developer/CommandLineTools
steps="${STEPS:-E0 E5 E3 E2}"
run_directory="$STACK_ROOT/logs/qwen4/tuning/$(date +%Y%m%d-%H%M%S)"
mkdir -p "$run_directory"
release_metallib="$STACK_ROOT/splash/splash-1.7.7-release/splash-1.7.7-arm64-macos26/engine/splash.metallib"
server_url="http://127.0.0.1:8000"
model_revision=85a51187d937d87d799be9a10fa30732ee31432c

log_progress() { echo "$(date '+%H:%M:%S') $*" | tee -a "$run_directory/progress.log"; }

stop_servers() { "$STACK_ROOT/scripts/stop.sh" >> "$run_directory/stop.log" 2>&1; sleep 5; }

# Starts qwen4-hybrid with the extra environment given as NAME=value arguments; waits until it serves (20 min cap).
start_hybrid_server() {
  local serve_log="$1"; shift
  stop_servers
  env MODEL_PROFILE=qwen4 SPLASH_ENGINE=qwen4-hybrid "$@" nohup "$STACK_ROOT/scripts/serve-splash.sh" > "$serve_log" 2>&1 &
  local server_pid=$! started_epoch
  started_epoch=$(date +%s)
  while (( $(date +%s) - started_epoch < 1200 )); do
    if curl -sf -m 3 "$server_url/v1/models" >/dev/null; then
      log_progress "  server ready after $(( $(date +%s) - started_epoch )) s ($*)"
      return 0
    fi
    kill -0 "$server_pid" 2>/dev/null || break
    sleep 5
  done
  log_progress "  server FAILED to start ($*); see $serve_log"
  return 1
}

save_status() { curl -sf -m 10 "$server_url/status" -o "$run_directory/$1" || log_progress "  no /status for $1"; }

log_progress "tuning round 1: steps $steps; directory $run_directory"
stop_servers

for step in $steps; do
  case "$step" in
  E0)
    log_progress "E0 decode-profile census (32K prompt, int8, census + experts)"
    ( cd splash/splash-qwen4 && SPLASH_PREBUILT_METALLIB="$release_metallib" make benchmark-decode-profile \
        MODEL=unsloth/Qwen4-35B-A3B-GGUF:UD-IQ3_XXS REVISION="$model_revision" LANGUAGE_ONLY=1 RUNTIME_METAL=1 \
        DECODE_PROFILE_ARGS='--prompt-tokens 32768 --cycles 9 --widths 1 --kv-format int8 --census on --experts on' ) \
      > "$run_directory/e0-census.log" 2>&1
    log_progress "  census exit $? ($(grep -m1 -i 'captured cycle' "$run_directory/e0-census.log" | cut -c1-160))"
    for step_rows in 1 4 8; do
      ( cd splash/splash-qwen4 && SPLASH_PREBUILT_METALLIB="$release_metallib" make benchmark-decode-profile \
          MODEL=unsloth/Qwen4-35B-A3B-GGUF:UD-IQ3_XXS REVISION="$model_revision" LANGUAGE_ONLY=1 RUNTIME_METAL=1 \
          DECODE_PROFILE_ARGS="--prompt-tokens 32768 --cycles 9 --widths 1 --kv-format int8 --step-rows $step_rows --attribute off" ) \
        > "$run_directory/e0-rows-$step_rows.log" 2>&1
      log_progress "  step-rows $step_rows exit $?"
    done ;;
  E5)
    for memory_limit in 18G 16G 15G; do
      log_progress "E5 memory curve: SPLASH_MAX_MEMORY=$memory_limit (hybrid turbo-int4, 32K/110K/125K)"
      SPLASH_MAX_MEMORY="$memory_limit" ARMS="qwen4-hybrid:turbo-int4" PROMPT_SIZES=32000,110000,125000 \
        "$STACK_ROOT/scripts/ab-qwen4-kv.sh" > "$run_directory/e5-$memory_limit.log" 2>&1
      log_progress "  $(grep -m1 'A/B directory' "$run_directory/e5-$memory_limit.log")"
    done ;;
  E3)
    log_progress "E3 256K context (32K/125K/200K)"
    if start_hybrid_server "$run_directory/e3-serve.log" SPLASH_MAX_CONTEXT=262144; then
      save_status e3-status-start.json
      MODEL_PROFILE=qwen4 SPLASH_ENGINE=qwen4-hybrid SPLASH_MAX_CONTEXT=262144 PROMPT_SIZES=32000,125000,200000 \
        "$STACK_ROOT/scripts/bench-qwen4-splash.sh" > "$run_directory/e3-bench.log" 2>&1
      log_progress "  bench exit $? ($(sed -n 's/^run directory: //p' "$run_directory/e3-bench.log" | tail -1))"
      save_status e3-status-end.json
    fi
    stop_servers ;;
  E2)
    log_progress "E2 64G cache: four 110K sessions, restart, resends"
    if start_hybrid_server "$run_directory/e2-serve-1.log" SPLASH_CACHE_DISK=64G; then
      python3 -I splash/tools/research/qwen4_cache_reuse_probe.py --sessions 4 --tokens 110000 \
        > "$run_directory/e2-probe-sessions.log" 2>&1
      log_progress "  sessions probe exit $?"
      save_status e2-status-after-sessions.json
    fi
    if start_hybrid_server "$run_directory/e2-serve-2.log" SPLASH_CACHE_DISK=64G; then
      python3 -I splash/tools/research/qwen4_cache_reuse_probe.py --sessions 4 --tokens 110000 --resend-only \
        > "$run_directory/e2-probe-resend.log" 2>&1
      log_progress "  resend probe exit $?"
      save_status e2-status-after-resend.json
    fi
    stop_servers ;;
  *) log_progress "unknown step $step" ;;
  esac
done

stop_servers
log_progress "done; servers stopped"
