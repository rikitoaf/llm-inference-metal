#!/usr/bin/env bash
# Qwen4 tuning round 2 (2026-12-07; HANDOFF-QWEN4 §9i): checks the context and compaction changes on the GPU, one
# server at a time, unattended. Run it in your own terminal; it writes everything to logs/qwen4/tuning/<timestamp>/
# with a README.md that says what each file is and how to judge it. Stops the server at the end.
#   R1  256K window, sessions kept in RAM: bench 32K / 125K / 160K on qwen4-hybrid with the new defaults. 160K is just
#       under where dsh now compacts (resident bound 180,209 - 16,384 = 163,825). Expect decode ms/cycle at 160K
#       equal to 125K (~22.5-23 follow-up), no spilled request, needle found.
#   R2  compaction prompt reuse (patches/0008): a 150K session request, then its thinking-off summary request.
#       SPLASH_NO_THINK_KEEPS_PREFIX=1 (new default for qwen4-*): summary first token ~1-2 s. The control run with
#       the knob at 0, on a restarted server: ~75-80 s cold.
#   R3  dsh live on the real model: one headless task reads 30 files whole, ~7K tokens each (~215K in all), so the
#       conversation crosses the compaction point (~163.8K) once, after ~23 files. The context manager elides the
#       stale reads (or the summary runs). Then the model must report the keys of the first and last files; the
#       first's read is a stub by then. Each KEY sits on a random middle line and the task forbids offset/limit and
#       other tools: in the first run (20261207-111850) every KEY was the last line, so the model read files 07-45 as
#       5-line tails and the context peaked at 63K, never crossing. In the second (20261207-113310) it read all 30 in
#       one step: dsh's meter priced the batch at ~121K and sent 211,228 tokens, which spilled to the SSD. With the
#       calibrated meter (DSH_QWEN_TOKEN_METER=1, the qwen4 default since) the context manager stubs the oldest results
#       of such a batch before it is sent.
#   splash/tools/research/qwen4_tuning_round2.sh            # ~40-50 min
#   STEPS="R2" splash/tools/research/qwen4_tuning_round2.sh
set -uo pipefail
STACK_ROOT="$(cd "$(dirname "$0")/../../.." && pwd)"
cd "$STACK_ROOT"
steps="${STEPS:-R1 R2 R3}"
run_directory="$STACK_ROOT/logs/qwen4/tuning/$(date +%Y%m%d-%H%M%S)-round2"
mkdir -p "$run_directory"
server_url="http://127.0.0.1:8000"

log_progress() { echo "$(date '+%H:%M:%S') $*" | tee -a "$run_directory/progress.log"; }
stop_servers() { "$STACK_ROOT/scripts/stop.sh" >> "$run_directory/stop.log" 2>&1; sleep 5; }
save_status() { curl -sf -m 10 "$server_url/status" -o "$run_directory/$1" || log_progress "  no /status for $1"; }
run_limited() {   # run_limited SECONDS command...: kills it after SECONDS (macOS has no timeout(1))
  local limit="$1"; shift
  "$@" & local pid=$! waited=0
  while kill -0 "$pid" 2>/dev/null; do
    (( waited >= limit )) && { kill "$pid" 2>/dev/null; wait "$pid" 2>/dev/null; return 124; }
    sleep 1; waited=$((waited + 1))
  done
  wait "$pid"
}

# Starts qwen4-hybrid with the stack defaults plus NAME=value arguments; waits until it serves (20 min cap).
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

write_readme() {
  cat > "$run_directory/README.md" <<'README'
# Qwen4 tuning round 2: what each file is and how to judge it

Driver: `splash/tools/research/qwen4_tuning_round2.sh` (steps R1 R2 R3). Engine: qwen4-hybrid with turbo-int4, the
stack defaults of 2026-12-07 (`SPLASH_MAX_CONTEXT=262144`, 18G, SSD cache 64G, `SPLASH_NO_THINK_KEEPS_PREFIX=1`).
Judge speed by **ms per decode cycle** (`python3 -I splash/tools/research/qwen4_cycle_table.py <bench dir>`); tok/s
also moves with draft acceptance.

| file | what | how to judge |
|---|---|---|
| progress.log | one line per step, with exit codes and the bench directory | every step "exit 0" |
| r1-serve.log, r2-*-serve.log | server logs; the start line says context, KV, cache and the keeps-prefix knob | "Long requests keep … resident N": N ≈ 180209 |
| r1-status-start.json / -end.json | /status before and after the bench | `memory_plan.budget.context_bounds.resident` ≈ 180209; after the bench `kv_spill.requests.spill` should be **0**: 160K stays in RAM |
| r1-bench.log → logs/qwen4/bench/<ts>/ | 32K/125K/160K cold + follow-up + needle at 160K | 160K follow-up ms/cycle within ~3% of 125K (round 1: 22.5-22.9); needle FOUND; 160K cold prefill ~80-85 s |
| r2-on.jsonl | session + summary request with the knob on | the summary's `first_token_seconds` **≤ ~3 s**, and its `usage` cached tokens ≈ the session's prompt tokens; a refused request is a line with `http_status` and the server's `error_body` |
| r2-off.jsonl | the same with the knob off (control, restarted server) | summary `first_token_seconds` ~75-80 s (cold) |
| r3-dsh.log | dsh's stderr: `[context-manager] …` and `[purpose-effort] …` lines | either "elided N tool results … -> T" (context manager) or a compaction request; dsh exits 0 |
| r3-context-manager.jsonl | one JSON line per crossing | `elided` > 0, `totalTokensAfter` ≈ 60% of `totalTokens`; `superseded` may be 0 here (every file is read once) |
| r3-answer.txt | dsh's last reply | it names **both** keys (see r3-keys.txt); file_01's key comes from a re-read after its stub or from the model's kept reasoning |
| r3-keys.txt | the keys planted in file_01 and file_30 | compare with r3-answer.txt |
| r3-reads.txt | per read: file, offset/limit, result size; then the peak request input and spilled requests | **30 full reads** (else the model shortcut and R3 tested nothing); **peak input < 180,209 and kv spill 0** (else a request went out over the resident bound) |
| r3-serve-tail.log | the server log during R3 | the step after the crossing re-prefills from the first stub: one longer "Done" line, then short ones again |

Predictions (written before the run):
- R1: resident ≈ 180209 tokens; 160K requests not spilled; ms/cycle flat from 125K to 160K; −66 expert slots vs a
  131072 cap (same as round 1, E3).
- R2: on ≤ 3 s to first token; off 75-80 s. That is the cost of every dsh compaction and runaway steer at ~150K.
  The session is ~148K real tokens (the first run sized it at 3.6 chars/token, sent ~229K and was refused).
- R3 (calibrated meter; it overcounts these number-heavy files by ~17%, so it acts at ~140K real tokens):
  - one file per step: one crossing after ~20 files; the context manager stubs the oldest ~12 reads; one re-prefill
    of ~85K (~45 s); the last ~10 files bring it to ~150K;
  - all 30 in one step (as in run 20261207-113310): the meter prices the batch at ~245K before it is sent; the
    context manager stubs the ~12 oldest results first, so that request is ~125K real tokens and stays resident;
  - either way the model re-reads file_01 from its stub (or recalls it) and answers both keys; no summary request,
    no spilled request.
If R3 shows a summary instead (no elision), read r3-context-manager.jsonl: "would free only …" means the reads were
too few or too recent. That is the designed fallback, not a failure.
README
}

R3_FILE_COUNT=30   # ~7K tokens per whole read (measured, 2026-12-07): one crossing of ~163.8K after ~23 files
R3_LAST_FILE="file_$(printf '%02d' "$R3_FILE_COUNT").txt"

make_read_task() {   # R3_FILE_COUNT files of ~14.2 KB, a KEY on a random middle line of each; first and last keys saved
  local task="$1"
  mkdir -p "$task"
  python3 -I - "$task" "$run_directory/r3-keys.txt" "$R3_FILE_COUNT" <<'PYTHON'
import random, sys
task, keys_file, file_count = sys.argv[1], sys.argv[2], int(sys.argv[3])
words = ["amber", "basalt", "cobalt", "dune", "ember", "fjord", "garnet", "harbor", "indigo", "juniper", "kestrel"]
random.seed()
keys = {}
for index in range(1, file_count + 1):
    key = f"{random.choice(words)}-{random.randint(1000, 9999)}"
    keys[index] = key
    lines = [f"# file {index:02d}: notes for module {index}"]
    line = 0
    while sum(len(text) + 1 for text in lines) < 14200:
        lines.append(f"{index:02d}.{line:03d} the cache layer stores block {line * 7 + index} under shard {line % 13}; checksum {(line * 2654435761 + index) % 1000003}")
        line += 1
    # A random middle line: a head or tail read misses it, so only a whole read finds every key.
    lines.insert(random.randint(len(lines) // 4, 3 * len(lines) // 4), f"KEY: {key}")
    lines.append(f"# end of file {index:02d}")
    with open(f"{task}/file_{index:02d}.txt", "w") as out:
        out.write("\n".join(lines) + "\n")
with open(keys_file, "w") as out:
    out.write(f"file_01.txt KEY: {keys[1]}\nfile_{file_count:02d}.txt KEY: {keys[file_count]}\n")
PYTHON
}

summarize_r3_reads() {   # r3-reads.txt: each read's file, offset/limit and result size, then the peak request input
  python3 -I - "$run_directory" "$R3_FILE_COUNT" > "$run_directory/r3-reads.txt" 2>&1 <<'PYTHON'
import glob, json, re, sys
run_directory, file_count = sys.argv[1], int(sys.argv[2])
try:
    from compression import zstd   # Python 3.14+; dsh stores sessions as zstd JSON lines
except ImportError:
    zstd = None
calls, results, other_tools = {}, {}, []
for path in glob.glob(f"{run_directory}/r3-dsh-home/sessions/*/session-*/session.v3.jsonl.zstd"):
    if zstd is None:
        print("no zstd module: cannot read", path)
        break
    for line in zstd.decompress(open(path, "rb").read()).decode().splitlines():
        event = json.loads(line)
        data = event.get("data") or {}
        if event.get("type") == "tool/call":
            arguments = json.loads(data.get("arguments") or "{}")
            if data.get("name") == "read":
                calls[data.get("callId")] = arguments
            else:
                other_tools.append(data.get("name"))
        for block in (data.get("message") or {}).get("content") or []:
            if isinstance(block, dict) and block.get("type") == "tool-result":
                text = "".join(part.get("text", "") for part in block.get("content") or [] if isinstance(part, dict))
                results.setdefault(block.get("toolCallId"), len(text))
full_reads = 0
for call_id, arguments in calls.items():
    whole = "offset" not in arguments and "limit" not in arguments
    full_reads += whole
    name = arguments.get("file_path", "?").rsplit("/", 1)[-1]
    print(f"{name} {'whole' if whole else 'offset=%s limit=%s' % (arguments.get('offset'), arguments.get('limit'))} "
          f"{results.get(call_id, '?')} chars")
inputs = [int(value.replace(",", "")) for value in
          re.findall(r"Done · request \d+ · input ([\d,]+)", open(f"{run_directory}/r3-serve-tail.log").read())]
try:
    spilled = json.load(open(f"{run_directory}/r3-status-end.json"))["kv_spill"]["requests"]["spill"]
except (OSError, KeyError, ValueError):
    spilled = "?"
print(f"SUMMARY full reads {full_reads} of {len(calls)} (files {file_count}); other tools {other_tools or 'none'}; "
      f"peak request input {max(inputs, default=0)} tokens over {len(inputs)} requests; kv spill {spilled}")
PYTHON
  tail -1 "$run_directory/r3-reads.txt"
}

summarize_probe() {   # one progress fragment per R2 request: first token time and prompt size, or the server's refusal
  python3 -I - "$1" <<'PYTHON'
import json, sys
fragments = []
for line in open(sys.argv[1]):
    row = json.loads(line)
    if "http_status" in row:
        fragments.append(f"{row['request']} refused {row['http_status']}: {row['error_body'][:160]}")
    else:
        prompt_tokens = (row.get("usage") or {}).get("prompt_tokens")
        fragments.append(f"{row['request']} first token {row['first_token_seconds']} s, prompt {prompt_tokens}")
print(", ".join(fragments) or "no requests recorded")
PYTHON
}

write_readme
log_progress "tuning round 2: steps $steps; directory $run_directory"

for step in $steps; do
  case "$step" in
  R1)
    log_progress "R1 256K window, sessions in RAM: bench 32K/125K/160K (qwen4-hybrid defaults)"
    if start_hybrid_server "$run_directory/r1-serve.log"; then
      save_status r1-status-start.json
      MODEL_PROFILE=qwen4 SPLASH_ENGINE=qwen4-hybrid PROMPT_SIZES=32000,125000,160000 \
        "$STACK_ROOT/scripts/bench-qwen4-splash.sh" > "$run_directory/r1-bench.log" 2>&1
      log_progress "  bench exit $? ($(sed -n 's/^run directory: //p' "$run_directory/r1-bench.log" | tail -1))"
      save_status r1-status-end.json
    fi ;;
  R2)
    log_progress "R2 compaction prompt reuse, knob on (150K session, then its thinking-off summary)"
    if curl -sf -m 3 "$server_url/v1/models" >/dev/null || start_hybrid_server "$run_directory/r2-on-serve.log"; then
      python3 -I splash/tools/research/qwen4_compaction_prefix_probe.py --tokens 150000 --nonce "on-$(date +%s)" \
        --out "$run_directory/r2-on.jsonl" > "$run_directory/r2-on.log" 2>&1
      log_progress "  knob on: exit $? ($(summarize_probe "$run_directory/r2-on.jsonl"))"
    fi
    log_progress "R2 control: knob off on a restarted server"
    if start_hybrid_server "$run_directory/r2-off-serve.log" SPLASH_NO_THINK_KEEPS_PREFIX=0; then
      python3 -I splash/tools/research/qwen4_compaction_prefix_probe.py --tokens 150000 --nonce "off-$(date +%s)" \
        --out "$run_directory/r2-off.jsonl" > "$run_directory/r2-off.log" 2>&1
      log_progress "  knob off: exit $? ($(summarize_probe "$run_directory/r2-off.jsonl"))"
    fi
    stop_servers ;;   # the next step starts its own server with the defaults
  R3)
    log_progress "R3 dsh live: $R3_FILE_COUNT whole reads (~7K tokens each) cross the compaction point (~163.8K) once"
    if start_hybrid_server "$run_directory/r3-serve.log"; then
      task="$run_directory/r3-task"; home="$run_directory/r3-dsh-home"
      make_read_task "$task"
      mkdir -p "$home/profiles" && cp -R "$STACK_ROOT/dsh-home/profiles/qwen" "$home/profiles/"
      cp "$STACK_ROOT/dsh-home/settings.yaml" "$home/" 2>/dev/null   # onboarding notices; no credentials copied
      printf '%s\n' "- id: context-manager" "  config:" "    logFile: $run_directory/r3-context-manager.jsonl" \
        > "$run_directory/r3-log.cordis.patch.yml"
      serve_log_lines=$(wc -l < "$STACK_ROOT/logs/splash/serve.log" 2>/dev/null || echo 0)
      MODEL_PROFILE=qwen4 SPLASH_ENGINE=qwen4-hybrid DSH_HOME="$home" DSH_EXTRA_PATCH="$run_directory/r3-log.cordis.patch.yml" \
        run_limited 3600 "$STACK_ROOT/scripts/run-task.sh" "$task" \
        "Read every file in this folder in full with the read tool: one call per file, in order, file_01.txt to $R3_LAST_FILE, with no offset or limit. Do not use bash, grep, glob or any other tool. Each file has one line 'KEY: ...' somewhere inside it. After reading all $R3_FILE_COUNT, reply with exactly two lines: the KEY of file_01.txt and the KEY of $R3_LAST_FILE." \
        > "$run_directory/r3-dsh.log" 2>&1
      dsh_exit=$?
      tail -n +"$((serve_log_lines + 1))" "$STACK_ROOT/logs/splash/serve.log" > "$run_directory/r3-serve-tail.log" 2>/dev/null
      grep -v '^\[' "$run_directory/r3-dsh.log" | tail -5 > "$run_directory/r3-answer.txt"
      crossings=0; [[ -f "$run_directory/r3-context-manager.jsonl" ]] && crossings=$(wc -l < "$run_directory/r3-context-manager.jsonl" | tr -d ' ')
      keys_answered=0
      while read -r _ _ key; do grep -qF -- "$key" "$run_directory/r3-answer.txt" && keys_answered=$((keys_answered + 1)); done < "$run_directory/r3-keys.txt"
      save_status r3-status-end.json   # before the summary, which reads its spill count
      log_progress "  dsh exit $dsh_exit; context-manager crossings $crossings; keys answered $keys_answered of 2; $(summarize_r3_reads)"
    fi ;;
  *) log_progress "unknown step $step (R1 R2 R3)" ;;
  esac
done
stop_servers
log_progress "done; servers stopped. Read README.md here, then progress.log."
