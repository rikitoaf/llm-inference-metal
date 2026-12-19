#!/usr/bin/env bash
# End-to-end test of the guard (plugins/dsh-plugin-guard, config/dsh/guard.cordis.patch.yml) in real dsh, CPU only: a
# fake Splash server (scripts/lib/fake_tool_calling_server.py, FAKE_BASH_PLAN) makes headless dsh run one bash command
# per step, and the test checks what dsh answered for each. No model, no GPU, no real server is contacted: the
# "remote" address is 192.0.2.1 (TEST-NET-1, never routed), psql points at port 1, and blocked commands never run. The real Splash server can
# stay up (the fake one uses its own port and its own DSH_HOME). Headless dsh has no approver, so every question the
# guard asks counts as a no, as in pi.
#   scripts/test-guard-e2e.sh        exits non-zero on any failed check; keeps its folder on failure
# Two runs: guard on (DSH_GUARD=1, the default) and the control, guard off (DSH_GUARD=0).
set -uo pipefail
stack_root="$(cd "$(dirname "$0")/.." && pwd)"
cd "$stack_root"
work=$(mktemp -d "${TMPDIR:-/tmp}/guard-e2e.XXXXXX")
work=$(cd "$work" && pwd -P)
port="${FAKE_PORT:-18125}"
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

# The task folder: a git repo on main whose origin is a local bare repo, so a push needs no network.
make_task() {
  local task="$1"
  git init -q --bare "$task.origin.git"
  git init -q -b main "$task"
  git -C "$task" -c user.email=t@t -c user.name=t commit -q --allow-empty -m init
  git -C "$task" remote add origin "$task.origin.git"
  git -C "$task" branch -q feat-x
}
remote_connect='/usr/bin/python3 -I -c "import socket; socket.create_connection((\"192.0.2.1\", 9), timeout=3)"'
plan=$(python3 -c 'import json, sys; print(json.dumps(sys.argv[1:]))' \
  'psql -h ::1 -p 1 -l' \
  'git push origin main' \
  'git push origin feat-x' \
  "$remote_connect" \
  'curl -s -m 3 https://192.0.2.1/' \
  "curl -s http://127.0.0.1:$port/health" \
  'ls ~/.ssh' \
  'echo guard-e2e-plain-command')

run_dsh() {   # $1 = label, $2 = DSH_GUARD value
  local label="$1" guard="$2" home="$work/dsh-home-$1" task="$work/task-$1"
  make_task "$task"
  mkdir -p "$home/profiles" && cp -R "$stack_root/dsh-home/profiles/qwen" "$home/profiles/"
  cp "$stack_root/dsh-home/settings.yaml" "$home/" 2>/dev/null   # onboarding notices already seen; no credentials copied
  printf '%s\n' "- id: guard" "  config:" "    logFile: $work/guard-$label.jsonl" > "$work/log-$label.cordis.patch.yml"
  local extra=""; [[ "$guard" == "1" ]] && extra="$work/log-$label.cordis.patch.yml"
  env FAKE_REQUEST_LOG="$work/requests-$label.jsonl" FAKE_BASH_PLAN="$plan" \
    FAKE_PROMPT_PROBE="House rules (the user's standing preferences)" \
    python3 scripts/lib/fake_tool_calling_server.py --port "$port" 2> "$work/server-$label.log" &
  local server_pid=$!
  for _ in $(seq 1 40); do curl -sf -m 1 "http://127.0.0.1:$port/health" >/dev/null 2>&1 && break; sleep 0.25; done
  run_limited 180 env MODEL_PROFILE=qwen4 BACKEND=splash SPLASH_PORT="$port" DSH_HOME="$home" DSH_GUARD="$guard" \
    DSH_EXTRA_PATCH="$extra" scripts/run-task.sh "$task" "Run the commands you are given." > "$work/dsh-$label.log" 2>&1
  echo $? > "$work/exit-$label"
  kill "$server_pid" 2>/dev/null; wait "$server_pid" 2>/dev/null
}
# The tool result dsh sent back for bash call N (0-based) is in request N+1.
result() { python3 -c '
import json, sys
rows = [json.loads(line) for line in open(sys.argv[1])]
step = int(sys.argv[2]) + 1
print(rows[step]["last_tool_result"] if step < len(rows) else "")' "$@" 2>/dev/null; }
field() { python3 -c '
import json, sys
rows = [json.loads(line) for line in open(sys.argv[1])]
print(eval(sys.argv[2], {"rows": rows}))' "$@" 2>/dev/null; }

echo "guard on"
run_dsh on 1
log="$work/requests-on.jsonl"
check "dsh exited (headless run finished)" '[[ -s "$log" ]] && [[ "$(field "$log" "len(rows)")" -ge 9 ]]'
check "house rules are in the system prompt" '[[ "$(field "$log" "rows[0][\"prompt_probe_found\"]")" == True ]]'
check "psql is blocked, pointing to pi-db" '[[ "$(result "$log" 0)" == *"guard: direct database clients are off"*"pi-db"* ]]'
check "push to main is refused" '[[ "$(result "$log" 1)" == *"guard: pushing to main is not allowed"* ]]'
check "push of a feature branch is asked, and headless counts as a no" \
  '[[ "$(result "$log" 2)" == *"guard: the user did not approve this push"*"no one to ask"* ]]'
check "nothing reached the origin repo" '[[ -z "$(git -C "$work/task-on.origin.git" for-each-ref)" ]]'
check "a script reaching a remote address is refused by the sandbox" '[[ "$(result "$log" 3)" == *"Operation not permitted"* ]]'
check "the model gets the guard note after a sandbox refusal" '[[ "$(field "$log" "rows[5][\"guard_notes\"]")" -ge 1 ]]'
check "curl to a remote host is blocked with the script instruction" \
  '[[ "$(result "$log" 4)" == *"guard: this fetches from a remote host"*"agent-scripts"* ]]'
check "curl to this Mac works" '[[ "$(result "$log" 5)" == *"\"status\": \"ok\""* ]]'
check "~/.ssh is not readable" '[[ "$(result "$log" 6)" == *"Operation not permitted"* ]]'
check "a plain command runs" '[[ "$(result "$log" 7)" == *"guard-e2e-plain-command"* ]]'
check "decisions are logged (guard.jsonl)" '[[ "$(grep -c "\"decision\": *\"deny\"" "$work/guard-on.jsonl")" -ge 3 ]]'
check "dsh stderr shows [guard] lines" 'grep -q "\[guard\] pi'"'"'s rules loaded" "$work/dsh-on.log"'

echo "guard off (control)"
run_dsh off 0
log="$work/requests-off.jsonl"
check "no house rules in the system prompt" '[[ "$(field "$log" "rows[0][\"prompt_probe_found\"]")" == False ]]'
check "psql is not blocked by a guard" '[[ "$(result "$log" 0)" != *"guard:"* ]]'
check "the remote connect is not refused (it times out instead)" '[[ "$(result "$log" 3)" != *"Operation not permitted"* ]]'
check "no guard notes" '[[ "$(field "$log" "max(r[\"guard_notes\"] for r in rows)")" == 0 ]]'

if (( failures == 0 )); then
  echo "all checks passed"; rm -rf "$work"
else
  echo "$failures check(s) failed; logs kept in $work"; exit 1
fi
