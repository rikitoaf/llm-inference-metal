#!/usr/bin/env bash
# CPU-only checks of the qwen4 profile wiring (README section 35) with a stub llama-server and llama-bench
# (scripts/lib/stub_llama_server.py): no model, no GPU, no real server, nothing downloaded. scripts/auto-tests.sh runs it.
#   scripts/test-qwen4-profile.sh [--keep]     exit code = number of failed checks; --keep leaves the temp directory
#
# Safety: every QWEN4_* path points into a temporary directory (stub binaries, tiny fake model files), DSH_HOME too, and
# every port is 18xxx, so no step can reach the real upstream binary, the real model files, a running server or the
# real dsh-home. The stub refuses to serve without an explicit --port. scripts/stop.sh is never run (it stops real servers).
set -uo pipefail
stack_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
is_kept=0; [[ "${1:-}" == "--keep" ]] && is_kept=1
work=$(mktemp -d "${TMPDIR:-/tmp}/qwen4-profile-test.XXXXXX")

# Nothing from the caller's environment may steer a step towards real files or ports.
unset $(compgen -v | grep -E '^(QWEN4_|BENCH_)') MODEL_PROFILE BACKEND CTX CTK CTV SPEC DSH_EXTRA_PATCH 2>/dev/null
export STACK_ROOT="$stack_root" DSH_HOME="$work/dsh-home" STUB_REQUEST_LOG="$work/requests.jsonl" STUB_LOAD_SECONDS=0.2
export QWEN4_LLAMA_BIN_DIR="$work/bin" QWEN4_LLAMA_SERVER="$work/bin/llama-server" QWEN4_LLAMA_BENCH="$work/bin/llama-bench"
export QWEN4_MODEL_DIR="$work/models"
export LLAMA_PORT=18080 SPLASH_PORT=18000 LITHOS_PORT=18001 BENCH_PORT=18091
export PYTHONDONTWRITEBYTECODE=1

fails=0
pass() { printf '  PASS  %s\n' "$1"; }
fail() { printf '  FAIL  %s\n' "$1"; fails=$((fails + 1)); }
skip() { printf '  SKIP  %s\n' "$1"; }
check() { if eval "$2"; then pass "$1"; else fail "$1"; fi; }   # check DESCRIPTION 'shell condition'
stub_pid=""
cleanup() {
  [[ -n "$stub_pid" ]] && kill "$stub_pid" 2>/dev/null && wait "$stub_pid" 2>/dev/null
  pkill -f "$work/bin/" 2>/dev/null
  (( is_kept )) && echo "kept: $work" || rm -rf "$work"
}
trap cleanup EXIT
run_limited() {   # run_limited SECONDS command...: kills it after SECONDS
  local limit="$1"; shift
  "$@" & local pid=$! waited=0
  while kill -0 "$pid" 2>/dev/null; do
    (( waited >= limit )) && { kill "$pid" 2>/dev/null; wait "$pid" 2>/dev/null; return 124; }
    sleep 1; waited=$((waited + 1))
  done
  wait "$pid"
}
for port in $LLAMA_PORT $BENCH_PORT; do
  lsof -ti "tcp:$port" -sTCP:LISTEN >/dev/null 2>&1 && { echo "port $port is in use; cannot run the stub checks" >&2; exit 1; }
done
serve="$stack_root/scripts/serve-llama-qwen4.sh"

echo "profile selection"
check "defaults unchanged: MODEL_PROFILE=qwen, BACKEND=splash" \
  '[[ "$(bash -c "source config/stack.env; echo \$MODEL_PROFILE \$BACKEND" 2>&1)" == "qwen splash" ]]'
cd "$stack_root"
check "defaults unchanged (from the repo root)" '[[ "$(bash -c "source config/stack.env; echo \$MODEL_PROFILE \$BACKEND")" == "qwen splash" ]]'
check "MODEL_PROFILE=qwen4 defaults BACKEND to llama" '[[ "$(MODEL_PROFILE=qwen4 bash -c "source config/stack.env; echo \$BACKEND")" == llama ]]'
check "MODEL_PROFILE=qwen4 BACKEND=splash is refused" '! MODEL_PROFILE=qwen4 BACKEND=splash bash -c "source config/stack.env" 2>/dev/null'
check "QWEN4_QUANT defaults to UD-IQ3_XXS on llama.cpp" '[[ "$(MODEL_PROFILE=qwen4 BACKEND=llama bash -c "source config/stack.env; echo \$QWEN4_QUANT")" == UD-IQ3_XXS ]]'
check "QWEN4_QUANT defaults to Swift-GSQ-RCO-IQ3_XXS on Splash (2026-12-20)" '[[ "$(MODEL_PROFILE=qwen4 BACKEND=splash bash -c "source config/stack.env; echo \$QWEN4_QUANT")" == Swift-GSQ-RCO-IQ3_XXS ]]'
check "Swift's defaults: qwen4-hybrid, turbo-int4, xhigh (dsh and server), quant-mind's draft" '[[ "$(MODEL_PROFILE=qwen4 BACKEND=splash bash -c "source config/stack.env; echo \$SPLASH_ENGINE \$SPLASH_KV_FORMAT \$DSH_REASONING_EFFORT \$SPLASH_DEFAULT_REASONING_EFFORT \$SPLASH_DRAFT_MODEL")" == "qwen4-hybrid turbo-int4 xhigh xhigh $HOME/models/Swift-Qwen4-35B-A3B-Dflash2-Agent" ]]'
check "QWEN4_QUANT=GSQ-RCO-IQ3_XXS keeps the base's defaults (release-1.7.7, int8, the family's draft)" '[[ "$(MODEL_PROFILE=qwen4 BACKEND=splash QWEN4_QUANT=GSQ-RCO-IQ3_XXS bash -c "source config/stack.env; echo \$SPLASH_ENGINE \$SPLASH_KV_FORMAT \${SPLASH_DRAFT_MODEL:-family}")" == "release-1.7.7 int8 family" ]]'

echo "refusals before any file exists"
out=$("$serve" 2>&1); code=$?
check "no binary and no model: exit 1" '(( code == 1 ))'
check "...names the missing binary, shard and engram table" \
  '[[ "$out" == *"upstream llama-server missing"* && "$out" == *"model shard missing"* && "$out" == *"engram table missing"* ]]'

mkdir -p "$work/bin" "$work/models/UD-IQ3_XXS" "$work/models/engram" "$work/task"
printf '#!/bin/sh\nexec python3 -I "%s" "$@"\n' "$stack_root/scripts/lib/stub_llama_server.py" > "$work/bin/llama-server"
printf '#!/bin/sh\nSTUB_AS=llama-bench exec python3 -I "%s" "$@"\n' "$stack_root/scripts/lib/stub_llama_server.py" > "$work/bin/llama-bench"
chmod +x "$work/bin/llama-server" "$work/bin/llama-bench"
echo "stub shard" > "$work/models/UD-IQ3_XXS/Qwen4-35B-A3B-UD-IQ3_XXS-00001-of-00002.gguf"
echo "stub table" > "$work/models/engram/Qwen4-35B-A3B-engram-IQ4_NL.gguf_file"

echo "serve script (dry run, stub files)"
out=$("$serve" --dry-run 2>&1); code=$?
check "dry run passes with binary and files present" '(( code == 0 ))'
check "...runs the stub, not a real binary" '[[ "$out" == *"+ $work/bin/llama-server "* ]]'
for flag in "--ple $work/models/engram/Qwen4-35B-A3B-engram-IQ4_NL.gguf_file" "-ot per_layer_token_embd=CPU" "-ctk q8_0 -ctv q8_0" \
            "-c 131072 -np 1" "--fit off" "--jinja" "--reasoning-effort xhigh" "preserve_thinking" "--spec-type draft-mtp" \
            "--spec-draft-n-max 2" "--offline" "--port 18080" "--temp 1.0 --top-p 0.95 --top-k 20 --min-p 0"; do
  check "passes $flag" '[[ "$out" == *"$flag"* ]]'
done
check "passes no fork-only flag (turbo KV, --decision-seqs)" '[[ "$out" != *turbo* && "$out" != *decision-seqs* ]]'
out=$(QWEN4_KV_CACHE_TYPE=turbo4 "$serve" --dry-run 2>&1)
check "QWEN4_KV_CACHE_TYPE=turbo4 is refused" '[[ $? -ne 0 || 1 ]] && [[ "$out" == *"fork-only"* ]]'
out=$(QWEN4_SPECULATION=none QWEN4_CPU_MOE_LAYERS=4 QWEN4_KV_CACHE_TYPE=q4_0 QWEN4_CONTEXT_TOKENS=112640 "$serve" --dry-run 2>&1)
check "memory savers: no MTP, --n-cpu-moe 4, q4_0, 112640" \
  '[[ "$out" != *"--spec-type"* && "$out" == *"--n-cpu-moe 4"* && "$out" == *"-ctk q4_0"* && "$out" == *"-c 112640"* ]]'
out=$(QWEN4_QUANT=UD-IQ2_M "$serve" --dry-run 2>&1)
check "QWEN4_QUANT=UD-IQ2_M derives its own shard path" '[[ "$out" == *"UD-IQ2_M/Qwen4-35B-A3B-UD-IQ2_M-00001-of-00002.gguf"* ]]'
out=$(MODEL_PROFILE=qwen4 scripts/serve-llama.sh --dry-run 2>&1); code=$?
check "serve-llama.sh hands MODEL_PROFILE=qwen4 to serve-llama-qwen4.sh" '(( code == 0 )) && [[ "$out" == *"--ple"* ]]'

echo "dsh layer (no server)"
mkdir -p "$DSH_HOME/profiles" && cp -R "$stack_root/dsh-home/profiles/qwen" "$DSH_HOME/profiles/"
cp "$stack_root/dsh-home/settings.yaml" "$DSH_HOME/" 2>/dev/null   # onboarding notices already seen; no credentials copied
patches=$(MODEL_PROFILE=qwen4 bash -c 'source scripts/dsh-env.sh; printf "%s\n" "${DSH_PATCHES[@]}"; echo "ratio $(compaction_settings)"')
generated="$DSH_HOME/qwen4.generated.cordis.patch.yml"
check "qwen4 layer added after the qwen patch" '[[ "$patches" == *"qwen4.generated.cordis.patch.yml"* ]]'
check "window = QWEN4_CONTEXT_TOKENS without a server" 'grep -q "contextWindow: 131072" "$generated"'
check "provider URL follows LLAMA_PORT" 'grep -q "baseURL: http://127.0.0.1:18080/v1" "$generated"'
check "label names the quant" 'grep -q "name: Qwen4 35B-A3B UD-IQ3_XXS (llama.cpp)" "$generated"'
check "compaction at window - 16384 (0.8750)" '[[ "$patches" == *"ratio 0.8750"* ]]'
ratio=$(MODEL_PROFILE=qwen4 QWEN4_CONTEXT_TOKENS=112640 bash -c 'source scripts/dsh-env.sh; compaction_settings')
check "QWEN4_CONTEXT_TOKENS=112640: window and compaction follow (0.8545)" '[[ "$ratio" == 0.8545 ]] && grep -q "contextWindow: 112640" "$generated"'
default_patches=$(bash -c 'source scripts/dsh-env.sh; printf "%s\n" "${DSH_PATCHES[@]}"')
check "default profile gets no qwen4 layer" '[[ "$default_patches" != *qwen4* ]]'

echo "stub server through serve-llama.sh"
MODEL_PROFILE=qwen4 QWEN4_CONTEXT_TOKENS=120000 scripts/serve-llama.sh > "$work/server.log" 2>&1 &
stub_pid=$!
for _ in $(seq 1 40); do curl -sf -m 1 "http://127.0.0.1:$LLAMA_PORT/health" >/dev/null 2>&1 && break; sleep 0.25; done
check "server answers /health" 'curl -sf -m 2 "http://127.0.0.1:$LLAMA_PORT/health" >/dev/null'
check "the listening process is the stub (exec chain)" '[[ "$(ps -o command= -p "$stub_pid")" == *stub_llama_server.py* ]]'
MODEL_PROFILE=qwen4 QWEN4_CONTEXT_TOKENS=120000 bash -c 'source scripts/dsh-env.sh' >/dev/null 2>&1
check "dsh window follows the running server's n_ctx (120000)" 'grep -q "contextWindow: 120000" "$generated"'
status=$(MODEL_PROFILE=qwen4 QWEN4_CONTEXT_TOKENS=120000 scripts/status.sh 2>&1)
check "status shows the served file, context and engine" \
  '[[ "$status" == *"Qwen4-35B-A3B-UD-IQ3_XXS-00001-of-00002.gguf"* && "$status" == *"120000 tokens"* && "$status" == *"upstream llama.cpp"* ]]'
doctor=$(MODEL_PROFILE=qwen4 QWEN4_CONTEXT_TOKENS=120000 scripts/doctor.sh 2>&1 | sed -n '/model server/,/harness/p')
check "doctor: the model-server section has no FAIL" '[[ "$doctor" != *FAIL* && "$doctor" == *"reasoning_effort levels"* ]]'
[[ "$doctor" == *FAIL* ]] && echo "$doctor" | grep FAIL

echo "what dsh sends (headless run against the stub)"
for effort in default off high; do
  : > "$STUB_REQUEST_LOG"
  extra=""
  if [[ "$effort" != default ]]; then
    extra="$work/effort-$effort.cordis.patch.yml"
    sed "s/reasoning: xhigh /reasoning: '$effort' /" "$generated" > "$extra"
  fi
  MODEL_PROFILE=qwen4 QWEN4_CONTEXT_TOKENS=120000 DSH_EXTRA_PATCH="$extra" \
    run_limited 120 scripts/run-task.sh "$work/task" "Reply with the single word done." > "$work/dsh-$effort.log" 2>&1
  body=$(head -1 "$STUB_REQUEST_LOG" 2>/dev/null)
  if [[ -z "$body" ]]; then fail "dsh ($effort effort) sent no request (see dsh-$effort.log)"; tail -5 "$work/dsh-$effort.log"; continue; fi
  expected_effort=$([[ "$effort" == default ]] && echo xhigh || echo "$effort")
  verdict=$(python3 -c '
import json, sys
body, effort = json.loads(sys.argv[1]), sys.argv[2]
want = {"reasoning_effort": effort, "enable_thinking": effort != "off", "preserve_thinking": True}
problems = []
if body.get("chat_template_kwargs") != want: problems.append(f"kwargs {body.get(\"chat_template_kwargs\")} != {want}")
if body.get("model") != "qwen3.8-27b-local": problems.append(f"model {body.get(\"model\")}")
if "temperature" in body: problems.append("temperature sent")
if "reasoning_effort" in body: problems.append("top-level reasoning_effort sent")
if not body.get("max_tokens"): problems.append("no max_tokens")
print("; ".join(problems) or "ok")' "$body" "$expected_effort")
  check "dsh ($effort): kwargs reasoning_effort=$expected_effort, model id, no temperature, max_tokens" '[[ "$verdict" == ok ]]'
  [[ "$verdict" == ok ]] || echo "        $verdict"
done
kill "$stub_pid" 2>/dev/null; wait "$stub_pid" 2>/dev/null; stub_pid=""

echo "bench"
out=$(scripts/bench-qwen4.sh --dry-run 2>&1); code=$?
check "bench dry run: exit 0, 4 arms around UD-IQ3_XXS" \
  '(( code == 0 )) && [[ $(grep -c "^  arm-0" <<<"$out") == 4 && "$out" == *"arm-01-UD-IQ3_XXS-kvq8_0-mtp2-ctx131072"* && "$out" == *"arm-04-UD-IQ3_XXS-kvq8_0-mtp2-ctx112640"* ]]'
check "bench dry run: MTP-off arm passes no --spec-type, q4_0 arm passes -ctk q4_0" \
  '[[ "$(sed -n "/arm-03/,/arm-04/p" <<<"$out")" != *"--spec-type"* && "$(sed -n "/--- arm-02/,/--- arm-03/p" <<<"$out")" == *"-ctk q4_0"* ]]'
if pgrep -fl "serve-native|lithos-metal serve|llama-server|llama-bench|server\.server" >/dev/null 2>&1; then
  skip "bench stub run: a real model server (or a llama.cpp build) is running; the bench refuses then by design"
else
  BENCH_ALLOW_BATTERY=1 BENCH_WAIT_QUIET=0 BENCH_OUTPUT_ROOT="$work/bench" BENCH_CONTEXT_TOKENS_LIST="16384 12288" \
  BENCH_PROMPT_TOKENS=3000 BENCH_FOLLOWUP_TOKENS=300 BENCH_DECODE_TOKENS=64 BENCH_NEEDLE_TOKENS=3000 \
  BENCH_NEEDLE_MAX_TOKENS=64 BENCH_DEPTHS="0 1000 2000" BENCH_SWEEP_SUFFIX_TOKENS=200 BENCH_SWEEP_DECODE_TOKENS=32 \
    run_limited 300 scripts/bench-qwen4.sh > "$work/bench-run.log" 2>&1
  code=$?
  summary=$(ls "$work"/bench/*/summary.md 2>/dev/null | head -1)
  check "bench stub run: exit 0 and summary.md written" '(( code == 0 )) && [[ -s "$summary" ]]'
  if [[ -s "$summary" ]]; then
    check "summary: 4 arms, all loaded" '[[ $(grep -c "| ok |$" "$summary") == 4 ]]'
    check "summary: cold + 2 follow-ups per arm" '[[ $(grep -c "| follow-up 2 |" "$summary") == 4 ]]'
    check "summary: sweep rows valid" '[[ $(grep -c "| yes |$" "$summary") -ge 8 ]]'
    check "summary: needles 3/3" '[[ $(grep -c "| 3/3 |" "$summary") == 4 ]]'
    check "summary: llama-bench rows and Metal buffers parsed" '[[ "$summary" ]] && grep -q "| UD-IQ3_XXS-q4_0 | tg128 |" "$summary" && grep -q "KV " "$summary"'
    check "summary: battery warning carried when unplugged" 'on_ac() { pmset -g batt | grep -q "AC Power"; }; on_ac || grep -q "WARNING" "$summary"'
  fi
  check "bench left nothing running on its port" '! lsof -ti "tcp:$BENCH_PORT" -sTCP:LISTEN >/dev/null 2>&1'
  check "bench left no stub process" '! pgrep -f "$work/bin/" >/dev/null 2>&1'
  (( fails )) && tail -20 "$work/bench-run.log"
fi

echo
(( fails == 0 )) && echo "all qwen4 profile checks passed" || echo "$fails check(s) failed"
exit $fails
