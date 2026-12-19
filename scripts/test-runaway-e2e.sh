#!/usr/bin/env bash
# End-to-end test of the runaway rescue (plugins/dsh-plugin-runaway) in real dsh, CPU only: a fake Splash server
# (scripts/lib/fake_tool_calling_server.py, FAKE_CUT_FIRST=1) cuts the first reply at the output limit while it is
# still thinking, then makes dsh run three bash commands, one per step. No model, no GPU; the real Splash server can
# stay up (the fake one uses its own port and its own DSH_HOME).
#   scripts/test-runaway-e2e.sh        exits non-zero on any failed check; keeps its folder on failure
# What it checks, from the first Qwen4 web session (2026-12-08, DSH-REVIEW-2026-12-09.md §3): the rescue request runs
# with thinking off, the requests after it are back at the session's effort (they stayed "none" for 120 requests), and
# the turn runs all three commands instead of ending after the first (turn 2 ended after one bash call).
set -uo pipefail
stack_root="$(cd "$(dirname "$0")/.." && pwd)"
cd "$stack_root"
work=$(mktemp -d "${TMPDIR:-/tmp}/runaway-e2e.XXXXXX")
port="${FAKE_PORT:-18126}"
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
home="$work/dsh-home" task="$work/task" log="$work/requests.jsonl"
mkdir -p "$task" "$home/profiles" && cp -R "$stack_root/dsh-home/profiles/qwen" "$home/profiles/"
cp "$stack_root/dsh-home/settings.yaml" "$home/" 2>/dev/null   # onboarding notices already seen; no credentials copied
plan='["echo runaway-step-one", "echo runaway-step-two", "echo runaway-step-three"]'
env FAKE_REQUEST_LOG="$log" FAKE_BASH_PLAN="$plan" FAKE_CUT_FIRST=1 FAKE_NO_SUMMARY=1 \
  python3 scripts/lib/fake_tool_calling_server.py --port "$port" 2> "$work/server.log" &
server_pid=$!
for _ in $(seq 1 40); do curl -sf -m 1 "http://127.0.0.1:$port/health" >/dev/null 2>&1 && break; sleep 0.25; done
run_limited 180 env MODEL_PROFILE=qwen4 BACKEND=splash SPLASH_PORT="$port" DSH_HOME="$home" \
  scripts/run-task.sh "$task" "Run the commands you are given." > "$work/dsh.log" 2>&1
echo $? > "$work/exit"
kill "$server_pid" 2>/dev/null; wait "$server_pid" 2>/dev/null

field() { python3 -c '
import json, sys
rows = [json.loads(line) for line in open(sys.argv[1])]
print(eval(sys.argv[2], {"rows": rows}))' "$@" 2>/dev/null; }
echo "efforts per request: $(field "$log" "[r['reasoning_effort'] for r in rows]")"
check "5 requests: the cut reply, the rescue, then one per command" '[[ "$(field "$log" "len(rows)")" == 5 ]]'
check "the first request thinks (an effort other than none)" '[[ "$(field "$log" "rows[0][\"reasoning_effort\"] not in (None, \"none\", \"off\")")" == True ]]'
check "the rescue request runs with thinking off" '[[ "$(field "$log" "rows[1][\"reasoning_effort\"]")" == none ]]'
check "every request after the rescue is back at the first request's effort" \
  '[[ "$(field "$log" "all(r[\"reasoning_effort\"] == rows[0][\"reasoning_effort\"] for r in rows[2:])")" == True ]]'
check "all three commands ran (the turn went on after the rescue)" \
  '[[ "$(field "$log" "[r[\"last_tool_result\"].count(\"runaway-step\") > 0 for r in rows[2:]]")" == "[True, True, True]" ]]'
# (Headless resets the effort through its default-model selection, so "[runaway] thinking back on" only appears in dsh
# web; scripts/test-runaway.mjs covers that path.)
check "dsh stderr shows the rescue" 'grep -q "\[runaway\] reply cut by max_tokens" "$work/dsh.log"'
check "headless exit code 0 (the last reply ended normally)" '[[ "$(cat "$work/exit")" == 0 ]]'

if (( failures == 0 )); then
  echo "all checks passed"; rm -rf "$work"
else
  echo "$failures check(s) failed; logs kept in $work"; exit 1
fi
