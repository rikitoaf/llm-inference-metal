#!/usr/bin/env bash
# The stack at a glance: is the model server up (or loading, or stopped), what it serves, the speculation settings, which
# dsh guards are on, and the machine conditions that slow it down (memory, power, Microsoft Defender). Read-only.
set -uo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
source "$here/../config/stack.env"
source "$here/lib/system.sh"

row() { printf '  %-14s %s\n' "$1" "$2"; }
printf '\033[1mmodel server (%s, port %s)\033[0m\n' "$BACKEND" "$(model_port)"
if model_healthy; then
  if [[ "$BACKEND" == "splash" ]] && st="$(curl -sf -m 5 "http://$LLAMA_HOST:$SPLASH_PORT/status")"; then
    python3 - "$st" <<'EOF'
import json, sys
s = json.loads(sys.argv[1])
def get(*path, default="?"):
    v = s
    for p in path:
        if not isinstance(v, dict) or p not in v: return default
        v = v[p]
    return v
row = lambda k, v: print(f"  {k:<14} {v}")
row("state", "ready" if s.get("ready") else "up, not ready (loading or weights released)")
row("model", get("instance", "model"))
row("context", f"{get('maximum_context_tokens')} tokens, KV {get('identity', 'kv', 'format')}")
cap = get("disk", "capacity_bytes", default=0)
is_upstream_schema = isinstance(s.get("schema_version"), int) and s["schema_version"] >= 8   # 1.7.x; 1.2.1 is 6
if not (isinstance(cap, (int, float)) and cap > 0):
    row("SSD cache", "off")
elif is_upstream_schema and isinstance(get("disk", "used_bytes", default=None), (int, float)):   # used, prompt reuse
    row("SSD cache", f"{get('disk', 'used_bytes') / 2**30:.1f} of {cap / 2**30:.0f} GiB used (the whole cache root's quota), "
                     f"prompt tokens from cache {get('cache', 'token_hit_rate', default=0):.0%}")
else:
    row("SSD cache", f"{cap / 2**30:.0f} GiB tier")
# Upstream 1.7.x (MODEL_PROFILE=qwen4): where the MoE's memory went and what it has done since start (README 35).
if is_upstream_schema and isinstance(s.get("streamed_experts"), dict):
    experts = s["streamed_experts"]
    if experts.get("experts"):
        row("experts", f"{experts.get('resident', 0)} of {experts['experts']} resident "
                       f"({experts.get('resident', 0) / experts['experts']:.0%}), hit rate decode "
                       f"{get('streamed_experts', 'decode', 'hit_rate', default=0):.0%} / prefill "
                       f"{get('streamed_experts', 'prefill', 'hit_rate', default=0):.0%}")
    if isinstance(s.get("streamed_table"), dict) and s["streamed_table"].get("table_bytes"):
        row("PLE table", f"{get('streamed_table', 'cache_bytes', default=0) / 2**20:.0f} MiB row cache for "
                         f"{get('streamed_table', 'table_bytes') / 2**30:.1f} GiB on the SSD, hit rate decode "
                         f"{get('streamed_table', 'decode', 'hit_rate', default=0):.0%} / prefill "
                         f"{get('streamed_table', 'prefill', 'hit_rate', default=0):.0%}")
    bounds = get("memory_plan", "budget", "context_bounds", default={})
    if isinstance(bounds, dict) and bounds.get("resident"):
        row("KV room", f"{bounds['resident']} tokens resident, {bounds.get('spilled', '?')} with SSD spill "
                       f"(bound: {bounds.get('bound', '?')}); requests spilled so far: {get('kv_spill', 'requests', 'spill', default=0)}")
    completed = get("requests", "completed", default=0)
    if completed:
        row("since start", f"{completed} requests; prefill {get('metrics', 'prefill_tokens_per_second', default=0):.0f} tok/s, "
                           f"decode {get('metrics', 'decode_tokens_per_second', default=0):.0f} tok/s, draft acceptance "
                           f"{get('metrics', 'draft_acceptance_rate', default=0):.0%}")
    current = get("memory_actual", "current_bytes", default=0)
    row("GPU memory", f"{current / 2**30:.1f} GiB in use, macOS pressure {s.get('memory_pressure', '?')}, "
                      f"thermal {s.get('thermal_state', '?')}")
EOF
  elif [[ "$BACKEND" == "llama" ]] && props="$(curl -sf -m 5 "http://$LLAMA_HOST:$LLAMA_PORT/props")"; then
    python3 - "$props" <<'EOF'
import json, os, sys
p = json.loads(sys.argv[1])
settings = p.get("default_generation_settings", {})
row = lambda k, v: print(f"  {k:<14} {v}")
row("state", "up")
row("model", os.path.basename(p.get("model_path", "?")))
row("context", f"{settings.get('n_ctx', '?')} tokens, speculative {settings.get('speculative', '?')}")
EOF
  else
    row state "up"
  fi
elif model_process_running; then
  row state "starting (process running, /health not answering yet)"
else
  row state "stopped - GPU free (scripts/qwen start, or just scripts/qwen)"
fi
if [[ "$BACKEND" == "splash" ]]; then
  pid=$(pgrep -f "splash serve-native" | head -1)
  [[ -n "$pid" ]] && row "engine RSS" "$(ps -o rss= -p "$pid" | awk '{printf "%.1f GiB", $1/1048576}') (pid $pid)"
  if splash_engine_is_upstream_1_7; then   # upstream 1.7.x: none of our 1.2.1 engine or speculation knobs exist there
    row engine "$SPLASH_ENGINE ($(basename "$SPLASH_SRC")${SPLASH_PREBUILT_METALLIB:+, release kernels + runtime-compiled turbo-int4}), max context ${SPLASH_MAX_CONTEXT:-auto}"
    row speculation "the model's DFlash2 draft and published sampling (upstream defaults; temperature ${SPLASH_DEFAULT_TEMPERATURE:-model})"
  else
    row engine "$(basename "$SPLASH_SRC"), drafter ${SPLASH_DRAFTER:-dflash2}, park lane ${SPLASH_PARK_LANE:-0}, verify rows ≥${SPLASH_VERIFY_ROWS_LONG_FROM:-off} ${SPLASH_VERIFY_ROWS_LONG:-16}, prefill attn v2 ${SPLASH_PREFILL_ATTN_V2:-0}, max context ${SPLASH_MAX_CONTEXT:-auto}"
    row speculation "tree ${SPLASH_DRAFT_TREE:-0}, draft head rows ${SPLASH_DRAFT_HEAD_ROWS:-all}, copy ${SPLASH_DRAFT_COPY:-0}, no-think keeps prefix ${SPLASH_NO_THINK_KEEPS_PREFIX:-0}, temperature ${SPLASH_DEFAULT_TEMPERATURE:-model}"
  fi
  idle_stop="${SPLASH_IDLE_STOP:-off}"
  row "idle" "weights released after ${SPLASH_IDLE_RELEASE:-10m}, server stopped after $idle_stop$(pgrep -f 'scripts/idle-stop.sh' >/dev/null && echo ' (watchdog running)')"
  # 1.7.x engines write no steps.jsonl (its date is the last 27B session's); their requests show in serve.log.
  last="$STACK_ROOT/logs/splash/steps.jsonl" last_source=""
  if splash_engine_without_step_log_running || { ! model_process_running && splash_engine_is_upstream_1_7; }; then
    last="$STACK_ROOT/logs/splash/serve.log" last_source=" (serve.log)"
  fi
  [[ -f "$last" ]] && row "last activity" "$(( ($(date +%s) - $(stat -f %m "$last")) / 60 )) min ago$last_source"
fi
if [[ "$MODEL_PROFILE" == "qwen4" && "$BACKEND" == "splash" ]]; then   # README section 35: upstream Splash 1.7.7
  row "qwen4 quant" "$QWEN4_QUANT, $SPLASH_MODEL$([[ -n "${SPLASH_MODEL_DIR:-}" ]] && echo " from $(dirname "$SPLASH_MODEL_DIR")")"
  row "logs" "logs/splash/serve.log (server), logs/context-manager.jsonl (dsh context), logs/guard.jsonl (dsh guard), logs/idle-stop.log; OPERATE.md"
  row "qwen4 memory" "max memory ${SPLASH_MAX_MEMORY:-auto}, experts ${SPLASH_EXPERT_MEMORY:-auto}, PLE ${SPLASH_PLE_MEMORY:-auto}, sparse KV ${SPLASH_SPARSE_KV_MEMORY:-auto}, KV $SPLASH_KV_FORMAT, SSD cache ${SPLASH_CACHE_DISK:-24G}, concurrent ${SPLASH_MAX_CONCURRENT_REQUESTS:-auto}"
fi
if [[ "$MODEL_PROFILE" == "qwen4" && "$BACKEND" == "llama" ]]; then   # README section 35: upstream llama.cpp, its own QWEN4_* knobs
  pid=$(lsof -ti "tcp:$LLAMA_PORT" -sTCP:LISTEN 2>/dev/null | head -1)
  [[ -n "$pid" ]] && row "engine RSS" "$(ps -o rss= -p "$pid" | awk '{printf "%.1f GiB", $1/1048576}') (pid $pid)"
  row engine "upstream llama.cpp $(git -C "$STACK_ROOT/llama/llama-upstream" log -1 --format='%h %cs' 2>/dev/null || echo '(not cloned)'), $QWEN4_QUANT, KV $QWEN4_KV_CACHE_TYPE, configured context $QWEN4_CONTEXT_TOKENS, experts of $QWEN4_CPU_MOE_LAYERS layers on the CPU"
  row speculation "$QWEN4_SPECULATION$([[ "$QWEN4_SPECULATION" == *mtp* ]] && echo ", $QWEN4_MTP_DRAFT_TOKENS MTP draft tokens"), reasoning effort default $QWEN4_REASONING_EFFORT, sampling $QWEN4_SAMPLING_ARGS"
fi

printf '\033[1mharness\033[0m\n'
grep -q "dsh-plugin-runaway" "$STACK_ROOT/config/dsh/qwen.cordis.patch.yml" && row "runaway guard" "on (thinking off for one step after a max_tokens cut)" || row "runaway guard" "OFF"
row "JEV gates" "$([[ "$JEV" == "1" ]] && echo on || echo off)"
gen="$DSH_HOME/splash.generated.cordis.patch.yml"
[[ "$MODEL_PROFILE" == "qwen4" && "$BACKEND" == "llama" ]] && gen="$DSH_HOME/qwen4.generated.cordis.patch.yml"
[[ ( "$BACKEND" == "splash" || "$MODEL_PROFILE" == "qwen4" ) && -f "$gen" ]] && row "dsh window" "$(sed -n 's/.*contextWindow: \([0-9][0-9]*\).*/\1/p' "$gen") tokens"
running=$(pgrep -f "dsh --profile" | wc -l | tr -d ' ')
row "dsh sessions" "$running running"

printf '\033[1mmachine\033[0m\n'
avail=$(reclaimable_gib)
row memory "~${avail:-?} GiB reclaimable$([[ "$avail" =~ ^[0-9]+$ ]] && (( avail < 16 )) && ! model_process_running && ! splash_engine_is_upstream_1_7 && echo ' - below the ~16 GiB Splash needs to start')"
on_ac_power && row power "AC" || row power "battery - Low Power mode throttles the GPU"
d=$(defender_cpu)
(( d > 30 )) && row Defender "${d}% CPU - scanning; expect ~10% slower generation" || row Defender "${d}% CPU"
