#!/usr/bin/env bash
# Swift drafter round (2026-12-20; logs/qwen4/research-swift-qwen4-2026-12-19.md §6): Swift Qwen4 GSQ-RCO IQ3_XXS on
# qwen4-hybrid with turbo-int4 KV at effort xhigh, served with agent-tuned DFlash2 drafts in place of RadixArk's (user:
# "use dari-ai's agent drafter. then start with those where last setup failed"). A draft changes speed only: the target
# verifies every drafted token. Waits for the GPU lock (held by the Swift round before it), then, unattended:
#   D1  dari-ai's draft (~/models/Qwen4-35B-A3B-DFlash2-Agent, commit 3c4b6387, tuned on Qwen4's agent turns): the
#       platform-bench tasks that failed in PREVIOUS_LABEL (Swift with RadixArk's draft) first, then the rest.
#   D2  quant-mind's Swift-tuned draft (~/models/Swift-Qwen4-35B-A3B-Dflash2-Agent, tuned on Swift's own hidden
#       states), the same way, only when its folder holds a draft when D2 starts.
#   D3  speed: scripts/ab-qwen4-kv.sh on Swift once per draft (RadixArk's, dari-ai's, quant-mind's), same prompts:
#       decode tok/s and draft acceptance at short and 32K-125K context.
#   Then summary.md (how to judge it is at its top). Results: logs/qwen4/swift-drafter-round/<timestamp>/.
#   splash/tools/research/swift_drafter_round.sh                    # ~2 h once the lock frees
#   STEPS="D1 D3" PREVIOUS_LABEL=swift-hybrid-1219 splash/tools/research/swift_drafter_round.sh
set -uo pipefail
STACK_ROOT="$(cd "$(dirname "$0")/../../.." && pwd)"
cd "$STACK_ROOT"
steps="${STEPS:-D1 D2 D3}"
previous_label="${PREVIOUS_LABEL:-swift-hybrid-1219}"
lock_wait_seconds="${LOCK_WAIT_SECONDS:-21600}"
run_directory="$STACK_ROOT/logs/qwen4/swift-drafter-round/$(date +%Y%m%d-%H%M%S)"
mkdir -p "$run_directory"
server_url="http://127.0.0.1:${SPLASH_PORT:-8000}"
swift_quant=Swift-GSQ-RCO-IQ3_XXS
label_day=$(date +%m%d)
platform_bench="$STACK_ROOT/workspace/platform-bench/run_bench.py"
gpu_lock=/tmp/splash-gpu.lock
dari_draft="$HOME/models/Qwen4-35B-A3B-DFlash2-Agent"
quantmind_draft="$HOME/models/Swift-Qwen4-35B-A3B-Dflash2-Agent"

log_progress() { echo "$(date '+%H:%M:%S') $*" | tee -a "$run_directory/progress.log"; }
stop_servers() { "$STACK_ROOT/scripts/stop.sh" >> "$run_directory/stop.log" 2>&1; sleep 5; }
save_status() { curl -sf -m 10 "$server_url/status" -o "$run_directory/$1" || log_progress "  no /status for $1"; }
newest_directory() { ls -td "$1"/*/ 2>/dev/null | head -1; }
is_draft_directory() { [[ -s "$1/config.json" ]] && compgen -G "$1/*.safetensors" >/dev/null; }

# Starts Swift on qwen4-hybrid (turbo-int4 KV) with the draft in DRAFT_DIRECTORY ("" = RadixArk's); waits until it
# serves (20 min cap: a new draft makes a new model selection, prepared once).
start_swift_server() {
  local draft_directory="$1" serve_log="$2"
  stop_servers
  env MODEL_PROFILE=qwen4 QWEN4_QUANT="$swift_quant" SPLASH_ENGINE=qwen4-hybrid SPLASH_IDLE_STOP=off \
    SPLASH_DRAFT_MODEL="$draft_directory" nohup "$STACK_ROOT/scripts/serve-splash.sh" > "$serve_log" 2>&1 &
  local server_pid=$! started_epoch
  started_epoch=$(date +%s)
  while (( $(date +%s) - started_epoch < 1200 )); do
    if curl -sf -m 3 "$server_url/v1/models" >/dev/null; then
      log_progress "  server ready after $(( $(date +%s) - started_epoch )) s; $(grep -m1 -o 'draft [^,]*' "$serve_log")"
      return 0
    fi
    kill -0 "$server_pid" 2>/dev/null || break
    sleep 5
  done
  log_progress "  server FAILED to start; see $serve_log"
  return 1
}

# One draft on its own server: doctor, then the platform bench with PREVIOUS_LABEL's failed tasks first.
# run_draft_step NAME DRAFT_DIRECTORY BENCH_LABEL
run_draft_step() {
  local name="$1" draft_directory="$2" bench_label="$3"
  log_progress "$name: Swift on qwen4-hybrid turbo-int4, effort xhigh, draft $draft_directory"
  if ! start_swift_server "$draft_directory" "$run_directory/$name-serve.log"; then return 1; fi
  save_status "$name-status-start.json"
  env MODEL_PROFILE=qwen4 QWEN4_QUANT="$swift_quant" SPLASH_ENGINE=qwen4-hybrid SPLASH_DRAFT_MODEL="$draft_directory" \
    "$STACK_ROOT/scripts/doctor.sh" > "$run_directory/$name-doctor.log" 2>&1
  log_progress "  doctor exit $? ($name-doctor.log)"
  log_progress "  bench $bench_label: ${#failed_tasks[@]} failed in $previous_label first (${failed_tasks[*]:-none}), then ${#other_tasks[@]} others"
  # dsh reads QWEN4_QUANT for its label and effort (xhigh for Swift); --env records the draft in each result row.
  env MODEL_PROFILE=qwen4 QWEN4_QUANT="$swift_quant" SPLASH_ENGINE=qwen4-hybrid \
    python3 "$platform_bench" --label "$bench_label" --reps 1 --env "SPLASH_DRAFT_MODEL=$draft_directory" \
    --tasks ${failed_tasks[@]+"${failed_tasks[@]}"} ${other_tasks[@]+"${other_tasks[@]}"} > "$run_directory/$name-platform-bench.log" 2>&1
  local bench_exit=$?
  log_progress "  platform bench exit $bench_exit ($name-platform-bench.log): $(grep -m1 -E '^pass ' "$run_directory/$name-platform-bench.log")"
  save_status "$name-status-end.json"
}

# --- before the GPU: the draft, the target, the task order ---
is_draft_directory "$dari_draft" || { log_progress "error: no DFlash2 draft in $dari_draft"; exit 2; }
swift_part_one="$HOME/models/Swift-Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS/Swift-Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf"
[[ -s "$swift_part_one" ]] || { log_progress "error: $swift_part_one is missing"; exit 2; }

# --- the GPU lock: wait for the round holding it (its exit stops its servers, then frees the lock) ---
waited_seconds=0
until mkdir "$gpu_lock" 2>/dev/null; do
  (( waited_seconds == 0 )) && log_progress "waiting for the GPU lock $gpu_lock (the Swift round before this one)"
  if (( waited_seconds >= lock_wait_seconds )); then
    log_progress "error: the GPU lock is still held after $waited_seconds s; gave up"; exit 3
  fi
  sleep 30; waited_seconds=$(( waited_seconds + 30 ))
done
trap 'stop_servers; rmdir "$gpu_lock" 2>/dev/null' EXIT
if curl -sf -m 3 "$server_url/v1/models" >/dev/null; then
  log_progress "error: a model server is up on $server_url (yours?); stop it with scripts/qwen stop, then rerun"; exit 2
fi
log_progress "Swift drafter round: steps $steps, against $previous_label (RadixArk's draft); results in $run_directory"
pmset -g batt | head -1 >> "$run_directory/conditions.txt"; pmset -g | grep -i powermode >> "$run_directory/conditions.txt"

# The previous run's failed tasks (read now, once it has finished), then every other task in the bench's order.
# (macOS bash 3.2 calls an empty "${array[@]}" unbound under set -u, hence ${array[@]+"${array[@]}"} below.)
read -r -a failed_tasks <<< "$(python3 -I - "$STACK_ROOT/workspace/platform-bench/runs" "$previous_label" <<'PYEOF'
import json, pathlib, sys
runs, label = pathlib.Path(sys.argv[1]), sys.argv[2]
rows = [json.loads(line) for path in sorted(runs.glob("*/results.jsonl")) for line in path.read_text().splitlines()
        if line.strip()]
print(" ".join(sorted({row["task"] for row in rows if row["label"] == label and not row["passed"]})))
PYEOF
)"
other_tasks=()
for task_file in "$STACK_ROOT"/workspace/platform-bench/tasks/*.json; do
  task_id="$(python3 -I -c 'import json, sys; print(json.load(open(sys.argv[1]))["id"])' "$task_file")"
  [[ " ${failed_tasks[*]:-} " == *" $task_id "* ]] || other_tasks+=("$task_id")
done
printf '%s\n' ${failed_tasks[@]+"${failed_tasks[@]}"} > "$run_directory/failed-tasks-in-$previous_label.txt"

[[ " $steps " == *" D1 "* ]] && run_draft_step d1-dari "$dari_draft" "swift-dari-$label_day"
if [[ " $steps " == *" D2 "* ]]; then
  if is_draft_directory "$quantmind_draft"; then
    run_draft_step d2-quantmind "$quantmind_draft" "swift-quantmind-$label_day"
  else
    log_progress "d2-quantmind: skipped, no draft in $quantmind_draft"
  fi
fi
stop_servers
if [[ " $steps " == *" D3 "* ]]; then
  for draft_arm in "radixark:" "dari:$dari_draft" "quantmind:$quantmind_draft"; do
    arm_name="${draft_arm%%:*}" arm_draft="${draft_arm#*:}"
    if [[ -n "$arm_draft" ]] && ! is_draft_directory "$arm_draft"; then
      log_progress "d3 speed $arm_name: skipped, no draft in $arm_draft"; continue
    fi
    log_progress "d3 speed A/B: Swift with draft ${arm_draft:-RadixArk (family default)}"
    # ab-qwen4-kv.sh starts and stops its server itself; an empty SPLASH_DRAFT_MODEL serves RadixArk's.
    SPLASH_DRAFT_MODEL="$arm_draft" ARMS="qwen4-hybrid:turbo-int4:$swift_quant" "$STACK_ROOT/scripts/ab-qwen4-kv.sh" \
      > "$run_directory/d3-speed-$arm_name.log" 2>&1
    ab_exit=$?
    ab_directory="$(newest_directory "$STACK_ROOT/logs/qwen4/kv-ab")"
    echo "${ab_directory%/}" > "$run_directory/d3-speed-$arm_name-directory.txt"
    log_progress "  speed A/B exit $ab_exit ($ab_directory); $(grep -m1 -o 'draft [^,]*' "$ab_directory"*/serve.log 2>/dev/null)"
  done
fi
stop_servers

# --- the comparison ---
{
  echo "# Swift drafter round $(basename "$run_directory")"
  echo
  echo "Swift GSQ-RCO IQ3_XXS on qwen4-hybrid with turbo-int4 KV at effort xhigh, one request at a time. Baseline:"
  echo "$previous_label, the same setup with RadixArk's draft (logs/qwen4/swift-round/)."
  echo "Conditions: $(tr '\n' ' ' < "$run_directory/conditions.txt")"
  echo
  echo "How to judge:"
  echo "- A draft only changes speed (the target verifies every token). Pass/fail differences between drafts are"
  echo "  run-to-run variance at 1 rep, not the draft's doing: the failed tasks rerun first show that variance."
  echo "- Judge the drafts on D3 (same prompts: decode tok/s, draft acceptance) first, then on the bench's aggregate"
  echo "  decode tok/s (agent turns, but each run's trajectory and context lengths differ) and wall time."
  echo
  echo "## progress.log"; echo '```'; cat "$run_directory/progress.log"; echo '```'
  echo
  echo "## Platform bench by draft"
  python3 -I - "$STACK_ROOT/workspace/platform-bench/runs" "$previous_label" "swift-dari-$label_day" \
    "swift-quantmind-$label_day" "$run_directory/failed-tasks-in-$previous_label.txt" <<'PYEOF'
import json, pathlib, sys
runs, labels, failed_file = pathlib.Path(sys.argv[1]), sys.argv[2:5], pathlib.Path(sys.argv[5])
rows = [json.loads(line) for path in sorted(runs.glob("*/results.jsonl")) for line in path.read_text().splitlines()
        if line.strip()]
by_label = {label: {row["task"]: row for row in rows if row["label"] == label} for label in labels}
by_label = {label: tasks for label, tasks in by_label.items() if tasks}
failed_tasks = failed_file.read_text().split()
def decode_rate(row):
    return row["decode_tokens"] / row["decode_seconds"] if row.get("decode_seconds") else 0.0
def cell(row):
    if row is None:
        return "-"
    return f"{'PASS' if row['passed'] else 'fail'} {row['score']:.2f}, {row['wall_seconds']:.0f} s, {decode_rate(row):.0f} tok/s"
print("\n### The tasks that failed with RadixArk's draft, rerun first\n")
print("| task | " + " | ".join(by_label) + " |")
print("|---|" + "---|" * len(by_label))
for task in failed_tasks:
    print(f"| {task} | " + " | ".join(cell(tasks.get(task)) for tasks in by_label.values()) + " |")
common_tasks = sorted(set.intersection(*(set(tasks) for tasks in by_label.values()))) if by_label else []
print(f"\n### Totals over the {len(common_tasks)} tasks every label ran\n")
print("| label | passed | mean score | wall | decode tokens | decode tok/s (all tokens / all decode time) |")
print("|---|---:|---:|---:|---:|---:|")
for label, tasks in by_label.items():
    picked = [tasks[task] for task in common_tasks]
    decode_tokens = sum(row["decode_tokens"] for row in picked)
    decode_seconds = sum(row.get("decode_seconds") or 0 for row in picked)
    print(f"| {label} | {sum(row['passed'] for row in picked)}/{len(picked)} | "
          f"{sum(row['score'] for row in picked) / max(len(picked), 1):.3f} | {sum(row['wall_seconds'] for row in picked) / 60:.1f} min | "
          f"{decode_tokens:,} | {decode_tokens / decode_seconds if decode_seconds else 0:.1f} |")
print("\n### Decode tok/s per task\n")
print("| task | " + " | ".join(by_label) + " |")
print("|---|" + "---:|" * len(by_label))
for task in common_tasks:
    print(f"| {task} | " + " | ".join(f"{decode_rate(tasks[task]):.0f}" for tasks in by_label.values()) + " |")
PYEOF
  for draft_label in "swift-dari-$label_day" "swift-quantmind-$label_day"; do
    echo; echo "### run_bench --diff $previous_label $draft_label"; echo '```'
    python3 "$platform_bench" --diff "$previous_label" "$draft_label" 2>&1
    echo '```'
  done
  for arm_name in radixark dari quantmind; do
    [[ -f "$run_directory/d3-speed-$arm_name-directory.txt" ]] || continue
    echo; echo "## D3 speed, draft $arm_name ($(cat "$run_directory/d3-speed-$arm_name-directory.txt"))"
    grep -E '^\||needle at|defender' "$(cat "$run_directory/d3-speed-$arm_name-directory.txt")/summary.md" 2>/dev/null
  done
} > "$run_directory/summary.md"
log_progress "done; servers stopped. Read $run_directory/summary.md"
