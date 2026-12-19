#!/usr/bin/env bash
# End-to-end test of the context manager (plugins/dsh-plugin-context-manager) in real dsh, CPU only: a fake Splash
# server (scripts/lib/fake_tool_calling_server.py) makes dsh read files until the conversation crosses a small
# compaction threshold, then checks what dsh sends next. No model, no GPU; the real Splash server can stay up (the
# fake one uses its own port and its own DSH_HOME).
#   scripts/test-context-manager-e2e.sh        exits non-zero on any failed check; keeps its folder on failure
# Four runs:
#   on  (DSH_CONTEXT_MANAGER=1): stale reads become "[context-manager: ...]" stubs and no summary request is sent;
#   off (DSH_CONTEXT_MANAGER=0): the control, dsh's own summary compaction (reasoning_effort "none") and no stubs;
#   batch-meter-on  (DSH_QWEN_TOKEN_METER=1): 24 number-heavy files read in ONE step, as the model did in round 2's
#       R3. The calibrated meter (plugins/dsh-plugin-context-manager/token-meter.mjs) prices the batch over the
#       threshold, so the context manager stubs the oldest results before that request is sent;
#   batch-meter-off (DSH_QWEN_TOKEN_METER=0): the control, dsh's fixed 4 characters a token prices the same batch
#       under the threshold and the whole batch goes out (what spilled 211K to the SSD in R3).
# Thresholds: /status says limit 40000, resident 30000; DSH_COMPACT_MARGIN=4000 puts compaction at 26000 tokens
# (ratio 0.6500), under the resident bound, as scripts/dsh-env.sh does at full size (180209 - 16384 of 262144).
# The batch runs use limit 80000, resident 60000: compaction at 56000 (ratio 0.7000).
set -uo pipefail
stack_root="$(cd "$(dirname "$0")/.." && pwd)"
cd "$stack_root"
work=$(mktemp -d "${TMPDIR:-/tmp}/context-manager-e2e.XXXXXX")
port="${FAKE_PORT:-18124}"
failures=0
check() { if eval "$2"; then echo "ok   $1"; else echo "FAIL $1"; failures=$((failures + 1)); fi; }
run_limited() {   # run_limited SECONDS command...: kills it after SECONDS (macOS has no timeout(1))
  local limit="$1"; shift
  "$@" & local pid=$! waited=0
  while kill -0 "$pid" 2>/dev/null; do
    (( waited >= limit )) && { kill "$pid" 2>/dev/null; wait "$pid" 2>/dev/null; return 124; }
    sleep 1; waited=$((waited + 1))
  done
  wait "$pid"
}

if curl -sf -m 1 "http://127.0.0.1:$port/health" >/dev/null 2>&1; then
  echo "error: port $port is busy (FAKE_PORT=... to pick another)" >&2; exit 2
fi
mkdir -p "$work/task"
names=(alpha beta gamma delta epsilon zeta eta theta iota kappa lambda mu)
for name in "${names[@]}"; do      # ~5K characters (~1.3K tokens) each, distinct lines
  python3 -c 'import sys; print("\n".join(f"{sys.argv[1]} line {i}: " + "x" * 80 for i in range(55)))' "$name" > "$work/task/$name.txt"
done
# 24 reads; the repeats come after the first read of the same file, which is then superseded ("read again later").
plan=""; for name in alpha beta gamma delta epsilon zeta alpha beta eta theta iota kappa gamma delta lambda mu \
                     epsilon zeta eta theta iota kappa lambda mu; do plan+="$work/task/$name.txt,"; done

run_dsh() {   # $1 = label, $2 = DSH_CONTEXT_MANAGER value; the rest: VAR=value for the fake server and dsh
  local label="$1" manager="$2" home="$work/dsh-home-$1"
  shift 2
  mkdir -p "$home/profiles" && cp -R "$stack_root/dsh-home/profiles/qwen" "$home/profiles/"
  cp "$stack_root/dsh-home/settings.yaml" "$home/" 2>/dev/null   # onboarding notices already seen; no credentials copied
  printf '%s\n' "- id: context-manager" "  config:" "    verbose: true" "    logFile: $work/context-manager-$label.jsonl" \
    > "$work/log-$label.cordis.patch.yml"
  local extra=""; [[ "$manager" == "1" ]] && extra="$work/log-$label.cordis.patch.yml"
  env FAKE_REQUEST_LOG="$work/requests-$label.jsonl" FAKE_READ_PLAN="$plan" FAKE_READ_STEPS=24 \
    FAKE_CONTEXT_TOKENS=40000 FAKE_RESIDENT_TOKENS=30000 "$@" \
    python3 scripts/lib/fake_tool_calling_server.py --port "$port" 2> "$work/server-$label.log" &
  local server_pid=$!
  for _ in $(seq 1 40); do curl -sf -m 1 "http://127.0.0.1:$port/health" >/dev/null 2>&1 && break; sleep 0.25; done
  run_limited 180 env MODEL_PROFILE=qwen4 BACKEND=splash SPLASH_PORT="$port" DSH_HOME="$home" DSH_COMPACT_MARGIN=4000 \
    DSH_CONTEXT_MANAGER="$manager" DSH_EXTRA_PATCH="$extra" "$@" \
    scripts/run-task.sh "$work/task" "Read the files you are given." > "$work/dsh-$label.log" 2>&1
  echo $? > "$work/exit-$label"
  kill "$server_pid" 2>/dev/null; wait "$server_pid" 2>/dev/null
}
field() { python3 -c '
import json, sys
rows = [json.loads(line) for line in open(sys.argv[1])]
print(eval(sys.argv[2], {"rows": rows}))' "$@" 2>/dev/null; }

echo "context manager on"
run_dsh on 1
log="$work/requests-on.jsonl"
check "dsh exited 0" '[[ "$(cat "$work/exit-on")" == 0 ]]'
check "compaction ratio 0.6500 in the generated patch (resident bound read from /status)" \
  'grep -q "thresholdRatio: 0.6500" "$work/dsh-home-on/compaction.generated.cordis.patch.yml"'
check "the fake server saw all 24 reads" '[[ "$(field "$log" "max(r[\"tool_results\"] for r in rows)")" == 24 ]]'
check "stubs appear in a later request" '[[ "$(field "$log" "max(r[\"stubs\"] for r in rows) > 0")" == True ]]'
check "stubs stay (never fewer in a later request)" \
  '[[ "$(field "$log" "all(a[\"stubs\"] <= b[\"stubs\"] for a, b in zip(rows, rows[1:]))")" == True ]]'
check "no summary request" '[[ "$(field "$log" "not any(r[\"summary_request\"] for r in rows)")" == True ]]'
check "context dropped after the batch" '[[ "$(field "$log" "any(b[\"prompt_tokens\"] < a[\"prompt_tokens\"] for a, b in zip(rows, rows[1:]))")" == True ]]'
check "one JSON line per crossing in the context-manager log" '[[ -s "$work/context-manager-on.jsonl" ]]'
check "dsh stderr shows the [context-manager] line" 'grep -q "\[context-manager\] at .* tokens: elided" "$work/dsh-on.log"'
check "superseded reads went first" '[[ "$(field "$work/context-manager-on.jsonl" "rows[0][\"superseded\"] >= 1")" == True ]]'

echo "context manager off (control)"
run_dsh off 0
log="$work/requests-off.jsonl"
check "dsh exited 0" '[[ "$(cat "$work/exit-off")" == 0 ]]'
check "no stubs" '[[ "$(field "$log" "max(r[\"stubs\"] for r in rows)")" == 0 ]]'
check "dsh's summary compaction ran (a reasoning_effort none request)" '[[ "$(field "$log" "any(r[\"summary_request\"] for r in rows)")" == True ]]'
check "context dropped after the summary" '[[ "$(field "$log" "(lambda steps: any(b[\"prompt_tokens\"] < a[\"prompt_tokens\"] for a, b in zip(steps, steps[1:])))([r for r in rows if not r[\"summary_request\"]])")" == True ]]'

mkdir -p "$work/batch"
batch_plan=""
for index in $(seq -w 1 24); do   # ~3K characters, half digits: ~750 tokens at 4 chars/token, ~2.4K calibrated
  python3 -c '
import sys
index, lines, line = int(sys.argv[1]), [], 0
while sum(len(text) + 1 for text in lines) < 3000:
    lines.append(f"{index:02d}.{line:03d} block {line * 7 + index} shard {line % 13} checksum {(line * 2654435761 + index) % 1000003}")
    line += 1
print("\n".join(lines))' "$index" > "$work/batch/file_$index.txt"
  batch_plan+="$work/batch/file_$index.txt,"
done
batch_settings=(FAKE_READ_PLAN="$batch_plan" FAKE_BATCH_READS=1 FAKE_USAGE_MODE=request
                FAKE_CONTEXT_TOKENS=80000 FAKE_RESIDENT_TOKENS=60000)
batch_request='next(r for r in rows if r["tool_results"] == 24)'   # the request right after the 24-read step

echo "one step of 24 reads, calibrated meter (batch-meter-on)"
run_dsh batch-meter-on 1 "${batch_settings[@]}" DSH_QWEN_TOKEN_METER=1
log="$work/requests-batch-meter-on.jsonl"
check "dsh exited 0" '[[ "$(cat "$work/exit-batch-meter-on")" == 0 ]]'
check "compaction ratio 0.7000 in the generated patch" \
  'grep -q "thresholdRatio: 0.7000" "$work/dsh-home-batch-meter-on/compaction.generated.cordis.patch.yml"'
check "the qwen-token-meter row is in the patches dsh loaded" \
  'grep -q "qwen-token-meter" "$stack_root/config/dsh/qwen-token-meter.cordis.patch.yml"'
check "the batch's request already carries stubs (pruned before it was sent)" \
  '[[ "$(field "$log" "$batch_request[\"stubs\"] > 0")" == True ]]'
check "no summary request" '[[ "$(field "$log" "not any(r[\"summary_request\"] for r in rows)")" == True ]]'
check "the context-manager log shows the crossing" \
  '[[ "$(field "$work/context-manager-batch-meter-on.jsonl" "rows[0][\"elided\"] > 0")" == True ]]'

echo "one step of 24 reads, dsh's fixed meter (batch-meter-off, control)"
run_dsh batch-meter-off 1 "${batch_settings[@]}" DSH_QWEN_TOKEN_METER=0
log="$work/requests-batch-meter-off.jsonl"
check "dsh exited 0" '[[ "$(cat "$work/exit-batch-meter-off")" == 0 ]]'
check "the whole batch went out (no stubs, no crossing seen)" \
  '[[ "$(field "$log" "$batch_request[\"stubs\"]")" == 0 && ! -s "$work/context-manager-batch-meter-off.jsonl" ]]'

echo "requests (batch-meter-on):"; cat "$work/requests-batch-meter-on.jsonl" 2>/dev/null | sed 's/^/  /'
echo "requests (batch-meter-off):"; cat "$work/requests-batch-meter-off.jsonl" 2>/dev/null | sed 's/^/  /'
echo "context-manager log (batch-meter-on):"; cat "$work/context-manager-batch-meter-on.jsonl" 2>/dev/null | sed 's/^/  /'
echo "requests (on):"; cat "$work/requests-on.jsonl" 2>/dev/null | sed 's/^/  /'
echo "context-manager log (on):"; cat "$work/context-manager-on.jsonl" 2>/dev/null | sed 's/^/  /'
if (( failures == 0 )); then echo "all passed"; rm -rf "$work"; else echo "$failures failed; logs in $work"; fi
exit $(( failures == 0 ? 0 : 1 ))
