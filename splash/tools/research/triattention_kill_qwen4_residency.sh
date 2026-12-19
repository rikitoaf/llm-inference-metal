#!/usr/bin/env bash
# Kill experiment K1 of logs/qwen4/research-triattention.md (Qwen4-35B-A3B on the upstream Splash 1.7.7 release; no
# source change, no TriAttention code): resident KV (arm A, the qwen4 profile as it is) against KV kept on the SSD with
# the freed RAM given to routed experts (arm B: the engine's `--kv-spill always`, which `splash serve` never passes,
# through a wrapper binary, plus a larger `--expert-memory`). One growing agent conversation per arm, 30K -> ~115K
# tokens with prefix reuse; /status after every turn. Writes logs/qwen4/triattention-k1/<timestamp>/summary.md.
#
#   splash/tools/research/triattention_kill_qwen4_residency.sh [--dry-run]
#
# Environment: K1_EXPERT_MEMORY_EXTRA_MIB (default 768: the spill saving at 131K, research report section 3.1),
# K1_EXPERT_MEMORY (absolute size for arm B, e.g. 11070M; overrides the extra), K1_START_TOKENS (30000),
# K1_FOLLOWUP_TOKENS (4000), K1_TURNS (20), K1_EFFORT (xhigh), K1_START_TIMEOUT_SECONDS (1800).
# Pre-flight: refuses on battery and while any server answers on the Splash port (24 GB holds one model). Stops the
# servers it starts, Ctrl-C included. GPU time: about 1-1.5 h (two starts, two 30K cold prefills, ~40 agent steps).
set -uo pipefail
STACK_ROOT="$(cd "$(dirname "$0")/../../.." && pwd)"
export MODEL_PROFILE=qwen4
source "$STACK_ROOT/config/stack.env"
source "$STACK_ROOT/scripts/lib/system.sh"

is_dry_run=0
[[ "${1:-}" == "--dry-run" ]] && is_dry_run=1
python_binary=/opt/homebrew/bin/python3
[[ -x "$python_binary" ]] || python_binary=python3
driver="$STACK_ROOT/splash/tools/research/triattention_residency_driver.py"
release_root="$STACK_ROOT/splash/splash-1.7.7-release/splash-1.7.7-arm64-macos26"
real_engine="$release_root/engine/splash"
server_url="http://$LLAMA_HOST:$SPLASH_PORT"
run_directory="$STACK_ROOT/logs/qwen4/triattention-k1/$(date +%Y%m%d-%H%M%S)"
session_tag="$(date +%s)"
started_pid=""

server_is_up() { curl -sf -m 3 "$server_url/v1/models" >/dev/null; }
release_server_pids() { pgrep -f "$release_root/python/bin/python3 -u -P -m server.server" || true; }
stop_started_server() {   # SIGINT to the release's server.server first (it flushes the persistent cache), as stop.sh does
  [[ -z "$started_pid" ]] && return 0
  local server_pids
  server_pids="$(release_server_pids)"
  [[ -n "$server_pids" ]] && kill -INT $server_pids 2>/dev/null
  for _ in $(seq 1 90); do pgrep -f "$real_engine serve-native" >/dev/null || break; sleep 1; done
  kill -TERM "$started_pid" 2>/dev/null
  for _ in $(seq 1 30); do kill -0 "$started_pid" 2>/dev/null || break; sleep 1; done
  pkill -9 -f "$real_engine serve-native" 2>/dev/null || true
  started_pid=""
  for _ in $(seq 1 60); do server_is_up || break; sleep 1; done
}
trap 'stop_started_server' EXIT
trap 'exit 130' INT TERM HUP
wait_until_ready() {
  local waited=0
  until server_is_up; do
    sleep 5; waited=$((waited + 5))
    if ! kill -0 "$started_pid" 2>/dev/null || (( waited >= ${K1_START_TIMEOUT_SECONDS:-1800} )); then return 1; fi
  done
}

if (( ! is_dry_run )); then
  on_ac_power || { echo "error: on battery power; plug in (speed numbers need AC and High Power mode)" >&2; exit 3; }
  server_is_up && { echo "error: a server already answers on $server_url; stop it first (scripts/stop.sh)" >&2; exit 3; }
  mkdir -p "$run_directory"
fi

run_arm() {   # LABEL: the growing conversation against the server on $server_url
  "$python_binary" -I -B "$driver" run --url "$server_url" --out "$run_directory" --label "$1" --nonce "$session_tag" \
    --start-tokens "${K1_START_TOKENS:-30000}" --followup-tokens "${K1_FOLLOWUP_TOKENS:-4000}" \
    --turns "${K1_TURNS:-20}" --effort "${K1_EFFORT:-xhigh}" 2>&1 | tee -a "$run_directory/arm-$1.log"
}

# ---- arm A: the qwen4 profile as it is (resident KV), started the usual way
if (( is_dry_run )); then
  echo "arm A: MODEL_PROFILE=qwen4 SPLASH_LOG_DIR= $STACK_ROOT/scripts/serve-splash.sh"
else
  echo "arm A: starting the qwen4 profile" | tee "$run_directory/steps.log"
  SPLASH_LOG_DIR= "$STACK_ROOT/scripts/serve-splash.sh" > "$run_directory/serve-A.log" 2>&1 &
  started_pid=$!
  wait_until_ready || { echo "error: arm A did not start (serve-A.log)" | tee -a "$run_directory/steps.log"; exit 1; }
  server_process_arguments="$(ps -ww -o args= -p "$(release_server_pids | head -1)")"
  echo "$server_process_arguments" > "$run_directory/arm-A-server-args.txt"
  run_arm A
  stop_started_server
fi

# ---- arm B: the same server command with the wrapper engine (adds --kv-spill always) and a larger expert store
wrapper="$run_directory/engine-kv-spill-always"
if (( ! is_dry_run )); then
  cat > "$wrapper" <<WRAPPER
#!/bin/sh
# Adds the engine's validation flag --kv-spill always to serve-native (kill experiment K1); everything else unchanged.
if [ "\$1" = "serve-native" ]; then exec "$real_engine" "\$@" --kv-spill always; fi
exec "$real_engine" "\$@"
WRAPPER
  chmod +x "$wrapper"
  store_mib="$(grep -o 'a store of [0-9]* MiB' "$run_directory/serve-A.log" | tail -1 | grep -o '[0-9]*')"
  expert_memory="${K1_EXPERT_MEMORY:-$(( ${store_mib:-10302} + ${K1_EXPERT_MEMORY_EXTRA_MIB:-768} ))M}"
  arm_b_argv=()   # bash 3.2 (macOS): no mapfile
  while IFS= read -r argument; do arm_b_argv+=("$argument"); done < <("$python_binary" -I -B "$driver" arm-b-argv \
      --ps-args "$server_process_arguments" --wrapper "$wrapper" --expert-memory "$expert_memory")
  echo "arm B: --kv-spill always, --expert-memory $expert_memory (arm A's store ${store_mib:-?} MiB)" | tee -a "$run_directory/steps.log"
  printf '%q ' "${arm_b_argv[@]}" > "$run_directory/arm-B-server-args.txt"
  (cd "$release_root" && PYTHONPATH="$release_root" PYTHONUNBUFFERED=1 TRANSFORMERS_VERBOSITY=error \
     exec "${arm_b_argv[@]}") > "$run_directory/serve-B.log" 2>&1 &
  started_pid=$!
  if wait_until_ready; then
    run_arm B
  else
    echo "error: arm B did not start (serve-B.log; lower K1_EXPERT_MEMORY_EXTRA_MIB if the plan refused it)" | tee -a "$run_directory/steps.log"
  fi
  stop_started_server
  "$python_binary" -I -B "$driver" report --run-dir "$run_directory"
else
  echo "arm B: python -m server.server <arm A's model dir> ... --binary $wrapper --expert-memory=<arm A's store + 768M>"
  echo "       (wrapper execs $real_engine serve-native ... --kv-spill always)"
  echo "report: $python_binary -I $driver report --run-dir $run_directory"
fi
