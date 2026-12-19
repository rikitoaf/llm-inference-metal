#!/usr/bin/env bash
# Unattended long-context benchmark of the qwen4 profile (Unsloth Qwen4-35B-A3B on upstream llama.cpp): where is the
# long-context sweet spot on this Mac? README section 35, OPERATE.md. Writes logs/qwen4/bench/<timestamp>/summary.md
# and the raw logs beside it.
#
#   scripts/bench-qwen4.sh [--dry-run] [--allow-battery]
#     --dry-run        print the arms and each arm's llama-server / llama-bench command line; start nothing
#     --allow-battery  run on battery or in Low Power mode anyway (summary.md then opens with a warning)
#
# Arms (space-separated lists). BENCH_ARM_DESIGN=around (default): a base arm of each list's first value, then one arm
# per other value with everything else at the base; BENCH_ARM_DESIGN=grid: every combination.
#   BENCH_QUANTS="UD-IQ3_XXS"                   QWEN4_QUANT values (UD-IQ2_M is the fallback quant, not benched by default)
#   BENCH_KV_CACHE_TYPES="q8_0 q4_0"            K/V cache type
#   BENCH_MTP_DRAFT_TOKENS="2 0"                MTP draft tokens per step; 0 = MTP off (its weights are not loaded)
#   BENCH_CONTEXT_TOKENS_LIST="131072 112640"   llama-server -c (128K and 110K)
#   Default: 4 arms around UD-IQ3_XXS / q8_0 / MTP 2 / 131072. Other QWEN4_* (e.g. QWEN4_CPU_MOE_LAYERS) apply to all.
# Parts (BENCH_PARTS="llama-bench e2e sweep needle"; memory is recorded at every load, so BENCH_PARTS="" makes
# load-only probes, e.g. BENCH_CONTEXT_TOKENS_LIST="131072 262144 524288" to see what fits):
#   llama-bench  pp2048 / tg128 at BENCH_DEPTHS="0 32768 65536 110000", once per quant x KV type (no MTP)
#   e2e          a cold BENCH_PROMPT_TOKENS=100000 agent conversation, then BENCH_FOLLOWUP_TURNS=2 follow-ups that
#                append the reply and BENCH_FOLLOWUP_TOKENS=3000 of tool output: TTFT, prefill, decode, cache reuse
#   sweep        BENCH_DEPTHS through llama-server (MTP counts): ~2K suffix prefill + 256 decoded tokens at each depth
#   needle       3 passphrases at 10/50/90% of one BENCH_NEEDLE_TOKENS=100000 haystack
# Other: BENCH_REASONING_EFFORT=xhigh (xhigh|high: the standing decision), BENCH_PORT=8091, BENCH_OUTPUT_ROOT,
# BENCH_SERVER_EXTRA_ARGS (more llama-server flags), BENCH_WAIT_QUIET=1, BENCH_LOAD_TIMEOUT_SECONDS=900,
# BENCH_REQUEST_TIMEOUT_SECONDS=3600, BENCH_LLAMA_BENCH_REPETITIONS=1.
#
# Pre-flight: refuses on battery or in Low Power mode (unless --allow-battery), while any model server runs (24 GB holds
# one model), or when a binary or a quant's files are missing. Keeps the Mac awake (caffeinate), waits before each arm
# until Microsoft Defender is quiet (splash/staged/speed/quiet.sh) and records its CPU. Stops its server between arms
# and leaves nothing running when it ends, Ctrl-C included.
set -uo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export MODEL_PROFILE=qwen4
source "$here/../config/stack.env" || exit 2
source "$here/lib/system.sh"
source "$STACK_ROOT/splash/staged/speed/quiet.sh"   # wait_quiet (and the same defender_cpu as system.sh)

is_dry_run=0
is_unplugged_run_allowed="${BENCH_ALLOW_BATTERY:-0}"
while (( $# )); do
  case "$1" in
    --dry-run) is_dry_run=1 ;;
    --allow-battery) is_unplugged_run_allowed=1 ;;
    -h|--help) sed -n '2,33p' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
    *) echo "usage: $0 [--dry-run] [--allow-battery]" >&2; exit 2 ;;
  esac
  shift
done

BENCH_QUANTS="${BENCH_QUANTS:-UD-IQ3_XXS}"
BENCH_KV_CACHE_TYPES="${BENCH_KV_CACHE_TYPES:-q8_0 q4_0}"
BENCH_MTP_DRAFT_TOKENS="${BENCH_MTP_DRAFT_TOKENS:-2 0}"
BENCH_CONTEXT_TOKENS_LIST="${BENCH_CONTEXT_TOKENS_LIST:-131072 112640}"
BENCH_ARM_DESIGN="${BENCH_ARM_DESIGN:-around}"
BENCH_PARTS="${BENCH_PARTS-llama-bench e2e sweep needle}"
BENCH_DEPTHS="${BENCH_DEPTHS:-0 32768 65536 110000}"
BENCH_PROMPT_TOKENS="${BENCH_PROMPT_TOKENS:-100000}"
BENCH_FOLLOWUP_TOKENS="${BENCH_FOLLOWUP_TOKENS:-3000}"
BENCH_FOLLOWUP_TURNS="${BENCH_FOLLOWUP_TURNS:-2}"
BENCH_DECODE_TOKENS="${BENCH_DECODE_TOKENS:-1024}"            # cold e2e reply cap; follow-ups get half
BENCH_SWEEP_SUFFIX_TOKENS="${BENCH_SWEEP_SUFFIX_TOKENS:-2048}"
BENCH_SWEEP_DECODE_TOKENS="${BENCH_SWEEP_DECODE_TOKENS:-256}"
BENCH_NEEDLE_TOKENS="${BENCH_NEEDLE_TOKENS:-100000}"
BENCH_NEEDLE_MAX_TOKENS="${BENCH_NEEDLE_MAX_TOKENS:-4096}"    # at xhigh the answer follows the reasoning
BENCH_REASONING_EFFORT="${BENCH_REASONING_EFFORT:-xhigh}"
BENCH_PORT="${BENCH_PORT:-8091}"
BENCH_OUTPUT_ROOT="${BENCH_OUTPUT_ROOT:-$STACK_ROOT/logs/qwen4/bench}"
BENCH_SERVER_EXTRA_ARGS="${BENCH_SERVER_EXTRA_ARGS:-}"
BENCH_WAIT_QUIET="${BENCH_WAIT_QUIET:-1}"
BENCH_LOAD_TIMEOUT_SECONDS="${BENCH_LOAD_TIMEOUT_SECONDS:-900}"
BENCH_REQUEST_TIMEOUT_SECONDS="${BENCH_REQUEST_TIMEOUT_SECONDS:-3600}"
BENCH_LLAMA_BENCH_REPETITIONS="${BENCH_LLAMA_BENCH_REPETITIONS:-1}"

fail() { echo "error: $*" >&2; exit 2; }
case "$BENCH_REASONING_EFFORT" in
  xhigh|high) ;;
  *) fail "BENCH_REASONING_EFFORT must be xhigh or high (standing decision: reasoning effort is never lowered)" ;;
esac
wants_part() { [[ " $BENCH_PARTS " == *" $1 "* ]]; }
for part in $BENCH_PARTS; do
  case "$part" in llama-bench|e2e|sweep|needle) ;; *) fail "unknown part '$part' in BENCH_PARTS (llama-bench e2e sweep needle)" ;; esac
done

# ---------------------------------------------------------------- arms
quants=(); kv_types=(); mtp_values=(); context_values=()
read -r -a quants <<< "$BENCH_QUANTS"
read -r -a kv_types <<< "$BENCH_KV_CACHE_TYPES"
read -r -a mtp_values <<< "$BENCH_MTP_DRAFT_TOKENS"
read -r -a context_values <<< "$BENCH_CONTEXT_TOKENS_LIST"
(( ${#quants[@]} && ${#kv_types[@]} && ${#mtp_values[@]} && ${#context_values[@]} )) || fail "every BENCH_* arm list needs at least one value"
for value in "${mtp_values[@]}" "${context_values[@]}"; do [[ "$value" =~ ^[0-9]+$ ]] || fail "not a whole number in the arm lists: '$value'"; done

arms=()
add_arm() {   # add_arm QUANT KV MTP CONTEXT, once
  local candidate="$*" existing
  for existing in ${arms[@]+"${arms[@]}"}; do [[ "$existing" == "$candidate" ]] && return 0; done
  arms+=("$candidate")
}
case "$BENCH_ARM_DESIGN" in
  grid)
    for quant in "${quants[@]}"; do for kv_type in "${kv_types[@]}"; do for mtp in "${mtp_values[@]}"; do
      for context in "${context_values[@]}"; do add_arm "$quant" "$kv_type" "$mtp" "$context"; done
    done; done; done ;;
  around)
    base_quant="${quants[0]}" base_kv="${kv_types[0]}" base_mtp="${mtp_values[0]}" base_context="${context_values[0]}"
    add_arm "$base_quant" "$base_kv" "$base_mtp" "$base_context"
    for quant in "${quants[@]}"; do add_arm "$quant" "$base_kv" "$base_mtp" "$base_context"; done
    for kv_type in "${kv_types[@]}"; do add_arm "$base_quant" "$kv_type" "$base_mtp" "$base_context"; done
    for mtp in "${mtp_values[@]}"; do add_arm "$base_quant" "$base_kv" "$mtp" "$base_context"; done
    for context in "${context_values[@]}"; do add_arm "$base_quant" "$base_kv" "$base_mtp" "$context"; done ;;
  *) fail "BENCH_ARM_DESIGN must be around or grid" ;;
esac

quant_shard() { echo "$QWEN4_MODEL_DIR/$1/Qwen4-35B-A3B-$1-00001-of-00002.gguf"; }
# The environment one arm's server starts with: the arm's values over config/stack.env's QWEN4_* defaults.
arm_server_env() {   # arm_server_env QUANT KV MTP CONTEXT -> NAME=value words for env(1)
  local speculation=none draft_tokens="$QWEN4_MTP_DRAFT_TOKENS"
  (( $3 > 0 )) && speculation=mtp draft_tokens=$3
  printf '%s\n' "QWEN4_QUANT=$1" "QWEN4_MODEL=$(quant_shard "$1")" "QWEN4_KV_CACHE_TYPE=$2" \
    "QWEN4_SPECULATION=$speculation" "QWEN4_MTP_DRAFT_TOKENS=$draft_tokens" "QWEN4_CONTEXT_TOKENS=$4" \
    "LLAMA_PORT=$BENCH_PORT" "QWEN4_EXTRA_ARGS=$BENCH_SERVER_EXTRA_ARGS"
}
arm_name() { printf 'arm-%02d-%s-kv%s-mtp%s-ctx%s' "$1" "$2" "$3" "$4" "$5"; }
llama_bench_command() {   # llama_bench_command QUANT KV LINKED_SHARD -> the argv, one per line
  printf '%s\n' "$QWEN4_LLAMA_BENCH" -m "$3" -ngl 99 -fa on -ctk "$2" -ctv "$2" -ot "per_layer_token_embd=CPU" \
    -p 2048 -n 128 -d "$(tr -s ' ' ',' <<< "$BENCH_DEPTHS")" -r "$BENCH_LLAMA_BENCH_REPETITIONS" -o jsonl --offline
  [[ "$QWEN4_CPU_MOE_LAYERS" =~ ^[1-9][0-9]*$ ]] && printf '%s\n' -ncmoe "$QWEN4_CPU_MOE_LAYERS"
  return 0
}

# ---------------------------------------------------------------- pre-flight
problems=(); warnings=()
on_ac_power && is_on_ac=1 || is_on_ac=0
low_power_mode=$(pmset -g 2>/dev/null | awk '$1 == "lowpowermode" || $1 == "powermode" {print $2; exit}')
[[ "$low_power_mode" == 1 ]] && is_low_power_mode=1 || is_low_power_mode=0
power_source=$(pmset -g batt 2>/dev/null | head -1 | sed "s/Now drawing from //; s/'//g")
if (( ! is_on_ac || is_low_power_mode )); then
  condition="power source: ${power_source:-unknown}, Low Power mode: $( (( is_low_power_mode )) && echo on || echo off) - the GPU is throttled"
  if (( is_unplugged_run_allowed )); then warnings+=("$condition (run with --allow-battery)")
  else problems+=("$condition; plug in and turn Low Power mode off, or pass --allow-battery to measure anyway"); fi
fi
running_servers=""
for port in "$LLAMA_PORT" "$SPLASH_PORT" "$LITHOS_PORT" "$BENCH_PORT"; do
  curl -sf -m 2 "http://$LLAMA_HOST:$port/health" >/dev/null 2>&1 && running_servers+=" :$port"
done
running_processes=$(pgrep -fl "serve-native|lithos-metal serve|llama-server|llama-bench|server\.server" 2>/dev/null | head -3)
[[ -n "$running_servers$running_processes" ]] && problems+=("a model server is running (${running_servers# }${running_processes:+ $running_processes}); 24 GB holds one model: scripts/stop.sh first")
[[ -x "$QWEN4_LLAMA_SERVER" ]] || problems+=("upstream llama-server missing: $QWEN4_LLAMA_SERVER (README section 35)")
if wants_part llama-bench && [[ ! -x "$QWEN4_LLAMA_BENCH" ]]; then problems+=("llama-bench missing: $QWEN4_LLAMA_BENCH (or drop it from BENCH_PARTS)"); fi
for quant in "${quants[@]}"; do [[ -s "$(quant_shard "$quant")" ]] || problems+=("model shard missing: $(quant_shard "$quant")"); done
[[ -s "$QWEN4_ENGRAM_TABLE" ]] || problems+=("engram table missing: $QWEN4_ENGRAM_TABLE")
command -v python3 >/dev/null || problems+=("python3 not found")

echo "qwen4 bench: ${#arms[@]} arm(s) ($BENCH_ARM_DESIGN), parts: ${BENCH_PARTS:-none (load-only)}, effort $BENCH_REASONING_EFFORT"
arm_index=0
for arm in "${arms[@]}"; do
  arm_index=$((arm_index + 1)); read -r quant kv_type mtp context <<< "$arm"
  echo "  $(arm_name "$arm_index" "$quant" "$kv_type" "$mtp" "$context")"
done

if (( is_dry_run )); then
  for problem in ${problems[@]+"${problems[@]}"}; do echo "would refuse: $problem"; done
  for warning in ${warnings[@]+"${warnings[@]}"}; do echo "warning: $warning"; done
  arm_index=0
  for arm in "${arms[@]}"; do
    arm_index=$((arm_index + 1)); read -r quant kv_type mtp context <<< "$arm"
    echo "--- $(arm_name "$arm_index" "$quant" "$kv_type" "$mtp" "$context")"
    server_env=(); while IFS= read -r line; do server_env+=("$line"); done < <(arm_server_env "$quant" "$kv_type" "$mtp" "$context")
    env "${server_env[@]}" "$STACK_ROOT/scripts/serve-llama-qwen4.sh" --dry-run 2>&1 | grep -v '^memory:'
    if wants_part llama-bench; then
      bench_argv=(); while IFS= read -r line; do bench_argv+=("$line"); done < <(llama_bench_command "$quant" "$kv_type" "<run>/llama-bench-model/$quant/$(basename "$(quant_shard "$quant")")")
      echo "+ (llama-bench, once per quant x KV) ${bench_argv[*]}"
    fi
  done
  exit 0
fi

started_stamp=$(date +%Y%m%d-%H%M%S)
run_dir="$BENCH_OUTPUT_ROOT/$started_stamp"
mkdir -p "$run_dir" || fail "cannot create $run_dir"
requests=(python3 -I "$STACK_ROOT/scripts/lib/bench_qwen4_requests.py")

write_json() {   # write_json FILE key=value ... (key[]=value appends to a list; numbers stay numbers)
  python3 -I - "$@" <<'EOF'
import json, re, sys
data = {}
for pair in sys.argv[2:]:
    key, _, value = pair.partition("=")
    if key.endswith("[]"):
        data.setdefault(key[:-2], []).extend([value] if value else [])
    else:
        data[key] = int(value) if re.fullmatch(r"-?\d+", value) else float(value) if re.fullmatch(r"-?\d+\.\d+", value) else value
with open(sys.argv[1], "w") as out:
    json.dump(data, out, indent=1)
EOF
}

run_meta=(started="$(date '+%Y-%m-%d %H:%M:%S')" machine="$(sysctl -n machdep.cpu.brand_string 2>/dev/null), $(( $(sysctl -n hw.memsize 2>/dev/null || echo 0) / 1073741824 )) GB"
          power="${power_source:-unknown}" low_power_mode="$( (( is_low_power_mode )) && echo on || echo off)"
          defender_cpu_at_start="$(defender_cpu)" reclaimable_gib_at_start="$(reclaimable_gib)"
          llama_commit="$(git -C "$(dirname "$(dirname "$QWEN4_LLAMA_BIN_DIR")")" log -1 --format='%h %cs' 2>/dev/null || echo unknown)"
          llama_server="$QWEN4_LLAMA_SERVER" arm_design="$BENCH_ARM_DESIGN" parts="${BENCH_PARTS:-load-only}"
          effort="$BENCH_REASONING_EFFORT" arms="${#arms[@]}")
for warning in ${warnings[@]+"${warnings[@]}"}; do run_meta+=("warnings[]=$warning"); done

if (( ${#problems[@]} )); then
  { echo "# Qwen4 bench refused, $(date '+%Y-%m-%d %H:%M')"; echo
    for problem in "${problems[@]}"; do echo "- $problem"; done; } > "$run_dir/summary.md"
  for problem in "${problems[@]}"; do echo "refused: $problem" >&2; done
  echo "(written to $run_dir/summary.md)" >&2
  exit 3
fi

exec > >(tee -a "$run_dir/bench.log") 2>&1
echo "run directory: $run_dir"
write_json "$run_dir/run.json" "${run_meta[@]}"

server_pid=""; sampler_pid=""; caffeinate_pid=""
caffeinate -ims -w $$ & caffeinate_pid=$!
stop_server() {
  if [[ -n "$server_pid" ]]; then
    kill -TERM "$server_pid" 2>/dev/null
    for _ in $(seq 1 30); do kill -0 "$server_pid" 2>/dev/null || break; sleep 1; done
    kill -KILL "$server_pid" 2>/dev/null
    wait "$server_pid" 2>/dev/null
    server_pid=""
  fi
  local stray; stray=$(lsof -ti "tcp:$BENCH_PORT" -sTCP:LISTEN 2>/dev/null)
  [[ -n "$stray" ]] && kill -KILL $stray 2>/dev/null
  if [[ -n "$sampler_pid" ]]; then kill "$sampler_pid" 2>/dev/null; wait "$sampler_pid" 2>/dev/null; sampler_pid=""; fi
  return 0
}
cleanup() {
  stop_server
  [[ -n "$caffeinate_pid" ]] && kill "$caffeinate_pid" 2>/dev/null
  write_json "$run_dir/run.json" "${run_meta[@]}" ${finished_stamp:+finished="$finished_stamp"}
  "${requests[@]}" report --run-dir "$run_dir"
}
trap cleanup EXIT
trap 'echo "interrupted"; exit 130' INT TERM

sample_memory() {   # sample_memory PID DIR: RSS (KiB) every 2 s, footprint (KiB) every ~16 s, while PID lives
  local pid="$1" dir="$2" tick=0
  while kill -0 "$pid" 2>/dev/null; do
    echo "$(date +%s) $(ps -o rss= -p "$pid" 2>/dev/null | tr -d ' ')" >> "$dir/rss.tsv"
    if (( tick % 8 == 0 )); then
      footprint -p "$pid" 2>/dev/null | awk -v now="$(date +%s)" '/Footprint:/ {
        for (i = 1; i < NF; i++) if ($i == "Footprint:") { v = $(i + 1); u = $(i + 2) }
        k = (u == "GB") ? v * 1048576 : (u == "MB") ? v * 1024 : v; printf "%s %d\n", now, k; exit }' >> "$dir/footprint.tsv"
    fi
    sleep 2; tick=$((tick + 1))
  done
}

wait_for_quiet() {   # sets quiet_wait and adds a warning when Defender stays busy
  quiet_wait=off
  [[ "$BENCH_WAIT_QUIET" == 1 ]] || return 0
  if quiet_message=$(wait_quiet 30 30 900 2>&1); then quiet_wait="${quiet_message#wait_quiet: }"
  else quiet_wait="timed out"; arm_warnings+=("Microsoft Defender still above 30% CPU after 900 s of waiting"); fi
}

run_llama_bench() {   # run_llama_bench QUANT KV: once per pair, before the arm's server starts
  local quant="$1" kv_type="$2" label="$1-$2" shard link_dir bench_argv=() line exit_code
  shard="$(quant_shard "$quant")"
  link_dir="$run_dir/llama-bench-model/$quant"
  # llama-bench has no --ple: it loads split 2 of 2 by name, so a link gives it the engram table under that name. The
  # loader then wants split.no = 1 inside the engram file (unverified); when it refuses, the sweep covers these depths.
  mkdir -p "$link_dir"
  ln -sf "$shard" "$link_dir/$(basename "$shard")"
  ln -sf "$QWEN4_ENGRAM_TABLE" "$link_dir/Qwen4-35B-A3B-$quant-00002-of-00002.gguf"
  while IFS= read -r line; do bench_argv+=("$line"); done < <(llama_bench_command "$quant" "$kv_type" "$link_dir/$(basename "$shard")")
  echo "llama-bench $label: ${bench_argv[*]}"
  "${bench_argv[@]}" > "$run_dir/llama-bench-$label.jsonl" 2> "$run_dir/llama-bench-$label.log"
  exit_code=$?
  if (( exit_code == 0 )); then echo "ok" > "$run_dir/llama-bench-$label.status"
  else
    echo "failed (exit $exit_code): $(grep -i -m1 -E 'error|failed|invalid|missing' "$run_dir/llama-bench-$label.log" | cut -c1-200) - llama-bench cannot take --ple; see the depth sweep" \
      > "$run_dir/llama-bench-$label.status"
  fi
  echo "llama-bench $label: $(cat "$run_dir/llama-bench-$label.status")"
}

run_part() {   # run_part NAME ARGS...: one measurement part against the arm's server, logged beside its JSON
  local name="$1"; shift
  echo "[$arm_label] $name"
  "${requests[@]}" "$name" --url "http://$LLAMA_HOST:$BENCH_PORT" --out "$arm_dir/$name.json" --label "$arm_label" \
    --effort "$BENCH_REASONING_EFFORT" --timeout "$BENCH_REQUEST_TIMEOUT_SECONDS" "$@" 2>&1 | tee "$arm_dir/$name.log"
  local exit_code=${PIPESTATUS[0]}
  (( exit_code == 0 )) || arm_warnings+=("$name exited $exit_code (see $name.log)")
  kill -0 "$server_pid" 2>/dev/null || { arm_outcome="server died during $name (out of memory?): $(tail -3 "$arm_dir/server.log" | tr '\n' ' ' | cut -c1-200)"; return 1; }
}

benched_pairs=" "
arm_index=0
for arm in "${arms[@]}"; do
  arm_index=$((arm_index + 1)); read -r quant kv_type mtp context <<< "$arm"
  arm_label="$(arm_name "$arm_index" "$quant" "$kv_type" "$mtp" "$context")"
  arm_dir="$run_dir/$arm_label"; mkdir -p "$arm_dir"
  arm_warnings=(); arm_outcome="ok"; load_seconds=""
  echo "=== $arm_label ($(date '+%H:%M:%S'))"
  if wants_part llama-bench && [[ "$benched_pairs" != *" $quant/$kv_type "* ]]; then
    wait_for_quiet
    run_llama_bench "$quant" "$kv_type"
    benched_pairs+="$quant/$kv_type "
  fi
  wait_for_quiet
  defender_before=$(defender_cpu); reclaimable_before=$(reclaimable_gib)
  server_env=(); while IFS= read -r line; do server_env+=("$line"); done < <(arm_server_env "$quant" "$kv_type" "$mtp" "$context")
  env "${server_env[@]}" "$STACK_ROOT/scripts/serve-llama-qwen4.sh" > "$arm_dir/server.log" 2>&1 &
  server_pid=$!
  sample_memory "$server_pid" "$arm_dir" & sampler_pid=$!
  load_started=$(date +%s)
  until curl -sf -m 3 "http://$LLAMA_HOST:$BENCH_PORT/health" >/dev/null 2>&1; do
    if ! kill -0 "$server_pid" 2>/dev/null; then
      arm_outcome="did not load: $(grep -i -m2 -E 'error|failed|out of memory|unable' "$arm_dir/server.log" | tr '\n' ' ' | cut -c1-240)"
      break
    fi
    if (( $(date +%s) - load_started >= BENCH_LOAD_TIMEOUT_SECONDS )); then arm_outcome="not healthy after ${BENCH_LOAD_TIMEOUT_SECONDS}s"; break; fi
    sleep 2
  done
  if [[ "$arm_outcome" == ok ]]; then
    load_seconds=$(( $(date +%s) - load_started ))
    echo "[$arm_label] loaded in ${load_seconds}s"
    # Each part needs its prompt, replies and a margin inside the context; the sweep skips depths that do not fit.
    followup_max_tokens=$(( BENCH_DECODE_TOKENS / 2 ))
    e2e_needs=$(( BENCH_PROMPT_TOKENS + BENCH_DECODE_TOKENS + BENCH_FOLLOWUP_TURNS * (BENCH_FOLLOWUP_TOKENS + followup_max_tokens + 256) + 2048 ))
    needle_needs=$(( BENCH_NEEDLE_TOKENS + BENCH_NEEDLE_MAX_TOKENS + 1024 ))
    for part in e2e sweep needle; do
      wants_part "$part" || continue
      [[ "$arm_outcome" == ok ]] || break
      case "$part" in
        e2e)
          if (( e2e_needs > context )); then arm_warnings+=("e2e skipped: needs ~$e2e_needs tokens of context"); continue; fi
          run_part e2e --prompt-tokens "$BENCH_PROMPT_TOKENS" --followup-tokens "$BENCH_FOLLOWUP_TOKENS" \
            --followup-turns "$BENCH_FOLLOWUP_TURNS" --max-tokens "$BENCH_DECODE_TOKENS" --followup-max-tokens "$followup_max_tokens" ;;
        sweep)
          run_part sweep --depths "$(tr -s ' ' ',' <<< "$BENCH_DEPTHS")" --suffix-tokens "$BENCH_SWEEP_SUFFIX_TOKENS" \
            --max-tokens "$BENCH_SWEEP_DECODE_TOKENS" ;;
        needle)
          if (( needle_needs > context )); then arm_warnings+=("needle skipped: needs ~$needle_needs tokens of context"); continue; fi
          run_part needle --tokens "$BENCH_NEEDLE_TOKENS" --max-tokens "$BENCH_NEEDLE_MAX_TOKENS" ;;
      esac
    done
  fi
  defender_after=$(defender_cpu)
  stop_server
  echo "[$arm_label] $arm_outcome"
  arm_meta=(quant="$quant" kv_cache_type="$kv_type" mtp_draft_tokens="$mtp" context_tokens="$context"
            load_seconds="$load_seconds" outcome="$arm_outcome" defender_cpu_before="$defender_before"
            defender_cpu_after="$defender_after" quiet_wait="$quiet_wait" reclaimable_gib_before="$reclaimable_before"
            server_env="${server_env[*]}")
  for warning in ${arm_warnings[@]+"${arm_warnings[@]}"}; do arm_meta+=("warnings[]=$warning"); done
  write_json "$arm_dir/arm.json" "${arm_meta[@]}"
done
finished_stamp="$(date '+%Y-%m-%d %H:%M:%S')"
echo "done: $run_dir/summary.md"
