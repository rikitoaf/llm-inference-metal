# Sourced helpers about the machine and the model server, shared by qwen, status.sh, doctor.sh, run-task.sh, web.sh
# and the GPU measurement scripts. Needs config/stack.env sourced first (STACK_ROOT, BACKEND, ports).

# Microsoft Defender's current CPU percent (0 when it is not running). Its real-time scan takes 20-45% off the GPU
# while it runs (splash/SPEED_LOG.md, 2026-10-29).
defender_cpu() {
  ps -axo %cpu=,comm= | awk '/wdavdaemon_unprivileged/ {print int($1); found=1} END {if (!found) print 0}' | head -1
}

# Splash's own estimate of reclaimable memory, whole GiB (it needs ~16 to start).
reclaimable_gib() { python3 "$STACK_ROOT/splash/tools/hostavail.py" --gib 2>/dev/null; }

# 0 on AC power. Low Power mode on battery throttles the GPU.
on_ac_power() { pmset -g batt | grep -q "AC Power"; }

# Seconds from a duration: 90, 90s, 30m, 2h. Empty or "off" prints nothing.
duration_seconds() {
  case "$1" in
    ""|off|0) ;;
    *h) echo $(( ${1%h} * 3600 )) ;;
    *m) echo $(( ${1%m} * 60 )) ;;
    *s) echo "${1%s}" ;;
    *) echo "$1" ;;
  esac
}

model_port() { case "$BACKEND" in splash) echo "$SPLASH_PORT" ;; lithos) echo "$LITHOS_PORT" ;; *) echo "$LLAMA_PORT" ;; esac; }
model_healthy() { curl -sf -m 3 "http://$LLAMA_HOST:$(model_port)/health" >/dev/null; }
# A server process of $BACKEND exists (it may still be loading).
model_process_running() {
  case "$BACKEND" in
    # serve-splash.sh, then the source launcher (it may run make first), then the server itself. The launcher's Python
    # (install/launcher.py serve) and the 1.7.7 release tarball's server (its bundled python/bin/python3, not a .venv)
    # were not matched before 2026-12-06: only serve-splash.sh's tee subshell and the engine covered those phases.
    splash) pgrep -f "scripts/serve-splash.sh|splash/[^ ]*/splash serve|splash/[^ ]*/install/launcher.py serve|splash/[^ ]*/(\.venv/bin/python|python/bin/python3) -u -P -m server.server" >/dev/null ;;
    lithos) pgrep -f "lithos-metal serve" >/dev/null ;;
    *) lsof -ti "tcp:$LLAMA_PORT" -sTCP:LISTEN >/dev/null 2>&1 ;;
  esac
}

# SPLASH_ENGINE is upstream Splash 1.7.x (release-1.7.7, qwen4-src, qwen4-hybrid; README section 35): it streams a MoE's
# experts from the SSD, so it does not need the ~16 GiB reclaimable that the 1.2.1 engines need to start.
splash_engine_is_upstream_1_7() { [[ "${SPLASH_ENGINE:-}" == release-* || "${SPLASH_ENGINE:-}" == qwen4-* ]]; }

# A running Splash engine that writes no steps.jsonl: a release tarball's engine/splash (the 1.7.7 release, or
# Homebrew's) or splash/splash-qwen4's build. SPLASH_STEP_LOG is our 1.2.1 engines' own; these print "Started ·
# request N" / "Done · request N" to the console instead, which serve-splash.sh tees into logs/splash/serve.log.
splash_engine_without_step_log_running() {
  pgrep -f "/engine/splash serve-native|splash/splash-qwen4/build/splash serve-native" >/dev/null
}

# Warns when the running Splash serves another model, or (1.7.x engines) another KV format, than config/stack.env
# selects, e.g. a 27B server left running when MODEL_PROFILE=qwen4 asks for Qwen4: scripts/qwen and scripts/work would
# reuse it, and dsh would talk to it under the other profile's labels. /status names the model in instance.model on
# 1.2.1 (schema 6) and 1.7.x (schema 8) alike. Warns only; never stops anything.
warn_if_running_splash_differs() {
  [[ "$BACKEND" == "splash" ]] || return 0
  local served served_model served_kv_format
  served=$(curl -sf -m 3 "http://$LLAMA_HOST:$SPLASH_PORT/status" 2>/dev/null | python3 -c '
import json, sys
status = json.load(sys.stdin)
model = (status.get("instance") or {}).get("model") or "-"
print(model, ((status.get("identity") or {}).get("kv") or {}).get("format") or "-")' 2>/dev/null) || return 0
  read -r served_model served_kv_format <<< "$served"
  if [[ "$served_model" != "-" && "$served_model" != "$SPLASH_MODEL" ]]; then
    echo "warning: the running Splash serves $served_model, but MODEL_PROFILE=$MODEL_PROFILE selects $SPLASH_MODEL: run 'scripts/qwen stop' first to switch" >&2
  elif splash_engine_is_upstream_1_7 && [[ "$served_kv_format" != "-" && "$served_kv_format" != "$SPLASH_KV_FORMAT" ]]; then
    echo "warning: the running Splash keeps KV as $served_kv_format, but SPLASH_ENGINE=$SPLASH_ENGINE selects $SPLASH_KV_FORMAT: run 'scripts/qwen stop' first to switch" >&2
  fi
  return 0
}

# Starts the $BACKEND server in the background when it is not up (its console goes to logs/<backend>-console.log),
# then waits for /health with a progress line. Returns 1 when it does not come up within $1 seconds (default 300).
ensure_model_server() {
  local limit=${1:-300} waited=0 log="$STACK_ROOT/logs/$BACKEND-console.log"
  model_healthy && { warn_if_running_splash_differs; return 0; }
  if ! model_process_running; then
    local avail; avail=$(reclaimable_gib)
    if [[ "$BACKEND" == "splash" ]] && splash_engine_is_upstream_1_7; then
      echo "note: Splash 1.7.7 ($SPLASH_ENGINE) is ready in ~5-50 s: it waits while macOS frees memory; the first qwen4-hybrid start after a rebuild also compiles its turbo-int4 kernels once (~25 s)" >&2
    elif [[ "$BACKEND" == "splash" && "$avail" =~ ^[0-9]+$ ]] && (( avail < 16 )); then
      echo "note: ~$avail GiB reclaimable; Splash needs ~16 GiB and waits until it has it (close IDEs, Teams)" >&2
    fi
    mkdir -p "$STACK_ROOT/logs"
    echo "starting the $BACKEND server (console: $log)" >&2
    nohup "$STACK_ROOT/scripts/serve-$BACKEND.sh" >> "$log" 2>&1 &
    disown
  fi
  while ! model_healthy; do
    if (( waited >= limit )); then printf '\n' >&2; echo "error: the $BACKEND server is not up after ${limit}s; see $log" >&2; return 1; fi
    if (( waited > 5 )) && ! model_process_running; then
      printf '\n' >&2; echo "error: the $BACKEND server exited; last lines of $log:" >&2; tail -5 "$log" >&2; return 1
    fi
    printf '\rwaiting for the %s server... %ds' "$BACKEND" "$waited" >&2
    sleep 3; waited=$((waited + 3))
  done
  (( waited > 0 )) && printf '\rthe %s server is up after %ds          \n' "$BACKEND" "$waited" >&2
  return 0
}
