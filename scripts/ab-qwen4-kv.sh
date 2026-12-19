#!/usr/bin/env bash
# KV-format A/B of Qwen4-35B-A3B on Splash 1.7.x, unattended: for each arm (engine:kv-format) it stops any model server,
# starts that arm with the qwen4 profile's flags, records what the start log says about memory (routed experts resident,
# KV resident and spilled context, PLE row cache, the Metal ceiling), measures short-prompt decode, then runs
# scripts/bench-qwen4-splash.sh (cold, follow-up and needle at long context). Servers are stopped at the end.
#
#   scripts/ab-qwen4-kv.sh                                              # ~40-60 min for the three default arms
#   ARMS="qwen4-src:int8 qwen4-src:turbo-int4" PROMPT_SIZES=110000,125000 scripts/ab-qwen4-kv.sh
#
# Arms: qwen4-src = our 1.7.7 port with turbo-int4 (splash/splash-qwen4, runtime-compiled Metal, no host-step spins);
# qwen4-hybrid = the same build on the release's offline-compiled kernels and host-step.metallib, with only the
# turbo-int4 functions compiled at runtime (SPLASH_PREBUILT_METALLIB); release-1.7.7 = the upstream release tarball
# (offline-compiled Metal, int8/bf16 only). Compare formats on the same engine (README section 35).
#   ARMS="qwen4-hybrid:turbo-int4 qwen4-hybrid:int8 release-1.7.7:int8" scripts/ab-qwen4-kv.sh
# An arm may name a quant third (engine:kv-format:QWEN4_QUANT; default QWEN4_QUANT, GSQ-RCO-IQ3_XXS since 2026-12-08),
# which A/Bs quants on one engine, e.g. Unsloth's against ISTA's GSQ-RCO (HANDOFF-QWEN4 E4):
#   ARMS="qwen4-hybrid:turbo-int4:UD-IQ3_XXS qwen4-hybrid:turbo-int4:GSQ-RCO-IQ3_XXS" PROMPT_SIZES=32000,110000,160000 \
#     scripts/ab-qwen4-kv.sh
# Output: logs/qwen4/kv-ab/<timestamp>/<arm>/ and summary.md.
set -uo pipefail
STACK_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
export MODEL_PROFILE=qwen4
source "$STACK_ROOT/config/stack.env"
arms="${ARMS:-qwen4-src:int8 qwen4-src:turbo-int4 release-1.7.7:int8}"
prompt_sizes="${PROMPT_SIZES:-32000,110000,125000}"
start_timeout_seconds="${START_TIMEOUT_SECONDS:-1200}"
ab_directory="$STACK_ROOT/logs/qwen4/kv-ab/$(date +%Y%m%d-%H%M%S)"
mkdir -p "$ab_directory"
summary="$ab_directory/summary.md"
server_url="http://$LLAMA_HOST:$SPLASH_PORT"
echo "# Qwen4 KV-format A/B $(date '+%Y-%m-%d %H:%M'): arms $arms, prompt sizes $prompt_sizes" > "$summary"

for arm in $arms; do
  IFS=: read -r engine kv_format quant <<< "$arm"
  quant="${quant:-$QWEN4_QUANT}"
  arm_directory="$ab_directory/$engine-$kv_format-$quant"
  mkdir -p "$arm_directory"
  { echo; echo "## $engine, kv $kv_format, quant $quant"; echo; } >> "$summary"
  "$STACK_ROOT/scripts/stop.sh" > "$arm_directory/stop-before.txt" 2>&1
  sleep 5
  sysctl vm.swapusage > "$arm_directory/swap-before.txt"
  start_epoch=$(date +%s)
  QWEN4_QUANT="$quant" SPLASH_ENGINE="$engine" SPLASH_KV_FORMAT="$kv_format" \
    nohup "$STACK_ROOT/scripts/serve-splash.sh" > "$arm_directory/serve.log" 2>&1 &
  server_pid=$!
  is_server_ready=0
  while (( $(date +%s) - start_epoch < start_timeout_seconds )); do
    if curl -sf -m 3 "$server_url/v1/models" >/dev/null; then is_server_ready=1; break; fi
    kill -0 "$server_pid" 2>/dev/null || break
    sleep 5
  done
  if (( is_server_ready == 0 )); then
    { echo "FAILED to start after $(( $(date +%s) - start_epoch )) s; last log lines:"; echo '```'; tail -30 "$arm_directory/serve.log"; echo '```'; } >> "$summary"
    continue
  fi
  curl -sf -m 10 "$server_url/status" -o "$arm_directory/status-start.json"
  {
    echo "ready after $(( $(date +%s) - start_epoch )) s"
    echo '```'
    # Each "Waiting for sufficient available memory" retry prints the plan again: keep one copy of each line.
    grep -E "max-memory capped|Routed experts stream|Long requests keep|per_layer_token_embd.weight streams|KV pages of" "$arm_directory/serve.log" | sed -E 's/^[0-9:]+ //' | cut -c1-330 | awk '!seen[$0]++'
    echo '```'
  } >> "$summary"

  # Short-prompt decode (token generation with almost no context), two requests.
  python3 -I - "$server_url" "$arm_directory" <<'PYTHON' >> "$summary" 2>&1
import json, sys, time, urllib.request
from pathlib import Path
server_url, arm_directory = sys.argv[1], Path(sys.argv[2])
model_id = json.loads(urllib.request.urlopen(server_url + "/v1/models", timeout=10).read())["data"][0]["id"]
probes = [("short-code-low", "Write a Python function that merges two sorted linked lists, with a docstring and three doctests.", "low"),
          ("short-explain-high", "Explain step by step how inserting a key into a B-tree of order 4 splits nodes. Be concise.", "high")]
print("\n| short probe | output tokens | decode tok/s | draft acceptance |\n|---|---:|---:|---:|")
for label, prompt, effort in probes:
    body = {"model": model_id, "messages": [{"role": "user", "content": prompt}], "max_tokens": 1024, "reasoning_effort": effort, "seed": 0}
    request = urllib.request.Request(server_url + "/v1/chat/completions", data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    started = time.monotonic()
    reply = json.loads(urllib.request.urlopen(request, timeout=1800).read())
    timings, usage = reply.get("timings", {}), reply.get("usage", {})
    with open(arm_directory / "short-probes.jsonl", "a") as handle:
        handle.write(json.dumps({"label": label, "usage": usage, "timings": timings, "wall_seconds": round(time.monotonic() - started, 2)}) + "\n")
    decode_rate = usage.get("completion_tokens", 0) / (timings.get("predicted_ms", 0) / 1000) if timings.get("predicted_ms") else 0
    acceptance = timings.get("draft_n_accepted", 0) / timings["draft_n"] if timings.get("draft_n") else 0
    print(f"| {label} | {usage.get('completion_tokens', 0)} | {decode_rate:.1f} | {acceptance:.0%} |")
PYTHON

  # Long context: the shared bench against this arm (its engine line reads these from the environment).
  QWEN4_QUANT="$quant" SPLASH_ENGINE="$engine" SPLASH_KV_FORMAT="$kv_format" PROMPT_SIZES="$prompt_sizes" \
    QUIET_TIMEOUT_SECONDS="${QUIET_TIMEOUT_SECONDS:-60}" \
    "$STACK_ROOT/scripts/bench-qwen4-splash.sh" > "$arm_directory/bench-console.log" 2>&1
  bench_directory=$(sed -n 's/^run directory: //p' "$arm_directory/bench-console.log" | tail -1)
  { echo; sed -n '/^| request/,$p' "$arm_directory/bench-console.log"; echo "bench: $bench_directory"; } >> "$summary"
  curl -sf -m 10 "$server_url/status" -o "$arm_directory/status-end.json"
  # The PLE row cache over the whole arm: evictions above 0 or a falling hit rate say SPLASH_PLE_MEMORY is too small.
  python3 -I - "$arm_directory/status-end.json" <<'PYTHON' >> "$summary" 2>&1
import json, sys
table = json.load(open(sys.argv[1])).get("streamed_table") or {}
if table:
    rates = ", ".join(f"{phase} hit rate {table[phase]['hit_rate']:.1%}" for phase in ("prefill", "decode") if phase in table)
    # The table's size says which one this arm streamed: GSQ's BF16 table is 40.96 GB, Unsloth's IQ4_NL one 11.52 GB.
    print(f"PLE table {table.get('table', '?')}: {table.get('table_bytes', 0) / 1e9:.2f} GB on the SSD;"
          f" row cache {table['cache_bytes'] / 2**20:.0f} MiB, {table['cached_rows']:,} of {table['cache_capacity_rows']:,} rows,"
          f" {table['evictions']:,} evictions, {rates}")
PYTHON
  sysctl vm.swapusage > "$arm_directory/swap-after.txt"
  { echo "swap: $(cut -d' ' -f2- "$arm_directory/swap-before.txt") -> $(cut -d' ' -f2- "$arm_directory/swap-after.txt")"; } >> "$summary"
done

"$STACK_ROOT/scripts/stop.sh" > "$ab_directory/stop-end.txt" 2>&1
echo; echo "A/B directory: $ab_directory" | tee -a "$summary"
