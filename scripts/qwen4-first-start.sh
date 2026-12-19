#!/usr/bin/env bash
# First start of Qwen4-35B-A3B (MODEL_PROFILE=qwen4: upstream Splash 1.7.7 release, UD-IQ3_XXS, RadixArk DFlash2) with
# the profile's flags, then a short smoke run. Everything goes to logs/qwen4/first-start/<timestamp>/:
#   preflight.txt   power mode, reclaimable memory, Defender CPU, model files
#   serve.log       the server console (also appended to logs/splash/serve.log by serve-splash.sh)
#   models.json / status-*.json   GET /v1/models and /status after start and after each request
#   requests.jsonl  one line per request: prompt/cached/completion tokens, the server's timings, wall seconds
#   summary.md      the readable result
# Requests: a short code prompt (decode speed), a ~30K-token prompt built from this repo's Splash sources (cold
# prefill), and a follow-up that appends a short user turn to that prompt (prefix-cache reuse: it should prefill only
# the new tokens). KEEP_SERVER=1 leaves the server running at the end; by default it is stopped.
#
#   scripts/qwen4-first-start.sh                 # ~5-15 min, most of it the first start and the 30K prefill
#   LONG_PROMPT_TOKENS=60000 scripts/qwen4-first-start.sh
set -uo pipefail
STACK_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
export MODEL_PROFILE=qwen4
source "$STACK_ROOT/config/stack.env"

run_directory="$STACK_ROOT/logs/qwen4/first-start/$(date +%Y%m%d-%H%M%S)"
mkdir -p "$run_directory"
server_url="http://$LLAMA_HOST:$SPLASH_PORT"
long_prompt_tokens="${LONG_PROMPT_TOKENS:-30000}"
start_timeout_seconds="${START_TIMEOUT_SECONDS:-1800}"
summary="$run_directory/summary.md"
log_line() { echo "$*" | tee -a "$summary"; }

# --- preflight ---
{
  echo "date: $(date '+%Y-%m-%d %H:%M:%S')"
  pmset -g batt | head -1
  pmset -g | grep -E "powermode|lowpowermode" || true
  echo "reclaimable GiB: $(python3 "$STACK_ROOT/splash/tools/hostavail.py" --gib 2>/dev/null || echo '?')"
  echo "defender CPU %: $(ps -Ao pcpu,comm | awk '/wdavdaemon|Defender/ {sum += $1} END {print sum + 0}')"
  echo "model files:"; ls -laL "$HOME"/.cache/huggingface/hub/models--unsloth--Qwen4-35B-A3B-GGUF/snapshots/*/UD-IQ3_XXS/ 2>&1
  echo "draft:"; ls "$HOME"/.cache/huggingface/hub/models--RadixArk--Qwen4-35B-A3B-Dflash2/snapshots/ 2>&1
} > "$run_directory/preflight.txt" 2>&1
echo "# Qwen4 first start $(date '+%Y-%m-%d %H:%M')" > "$summary"
log_line ""; log_line '```'; cat "$run_directory/preflight.txt" >> "$summary"; log_line '```'

model_file_count=$(ls "$HOME"/.cache/huggingface/hub/models--unsloth--Qwen4-35B-A3B-GGUF/snapshots/*/UD-IQ3_XXS/*.gguf 2>/dev/null | wc -l | tr -d ' ')
if [[ "$model_file_count" != "2" ]]; then
  log_line "ABORT: the two UD-IQ3_XXS files are not both in the Hub cache yet (found $model_file_count); see logs/qwen4/download-splash.log"
  exit 1
fi
if curl -sf -m 2 "$server_url/v1/models" >/dev/null || curl -sf -m 2 "http://$LLAMA_HOST:$LLAMA_PORT/health" >/dev/null; then
  log_line "ABORT: a model server is already running on :$SPLASH_PORT or :$LLAMA_PORT; stop it first (scripts/stop.sh)"
  exit 1
fi

# --- start ---
start_epoch=$(date +%s)
nohup "$STACK_ROOT/scripts/serve-splash.sh" > "$run_directory/serve.log" 2>&1 &
server_pid=$!
stop_server() {
  if [[ "${KEEP_SERVER:-0}" != "1" ]]; then
    kill -TERM "$server_pid" 2>/dev/null; pkill -TERM -f "splash-1.7.7-release" 2>/dev/null
    log_line "server stopped (KEEP_SERVER=1 keeps it)"
  else
    log_line "server left running on $server_url (pid $server_pid)"
  fi
}
trap stop_server EXIT

is_server_ready=0
while (( $(date +%s) - start_epoch < start_timeout_seconds )); do
  if curl -sf -m 3 "$server_url/v1/models" -o "$run_directory/models.json"; then is_server_ready=1; break; fi
  if ! kill -0 "$server_pid" 2>/dev/null; then break; fi
  sleep 5
done
start_seconds=$(( $(date +%s) - start_epoch ))
if (( is_server_ready == 0 )); then
  log_line "FAILED: server not ready after ${start_seconds}s; last serve.log lines:"
  log_line '```'; tail -40 "$run_directory/serve.log" >> "$summary"; log_line '```'
  exit 1
fi
log_line ""; log_line "ready after ${start_seconds}s"
curl -sf -m 10 "$server_url/status" -o "$run_directory/status-start.json" || true

# --- requests (python stdlib only) ---
python3 -I - "$server_url" "$run_directory" "$long_prompt_tokens" "$STACK_ROOT" <<'PYTHON' 2>&1 | tee -a "$summary"
import json, sys, time, urllib.request
from pathlib import Path

server_url, run_directory, long_prompt_tokens, stack_root = sys.argv[1], Path(sys.argv[2]), int(sys.argv[3]), Path(sys.argv[4])
models = json.loads((run_directory / "models.json").read_text())
model_id = models["data"][0]["id"]

def post_json(path, body, timeout_seconds=3600):
    request = urllib.request.Request(server_url + path, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=timeout_seconds) as response:
        return json.loads(response.read())

def fetch_status(name):
    try:
        with urllib.request.urlopen(server_url + "/status", timeout=10) as response:
            (run_directory / f"status-{name}.json").write_bytes(response.read())
    except Exception as error:
        print(f"  (status-{name} unavailable: {error})")

def chat(label, messages, max_tokens, reasoning_effort):
    started = time.monotonic()
    reply = post_json("/v1/chat/completions", {"model": model_id, "messages": messages, "max_tokens": max_tokens,
                                               "reasoning_effort": reasoning_effort, "seed": 0})
    wall_seconds = time.monotonic() - started
    usage, timings = reply.get("usage", {}), reply.get("timings", {})
    cached_tokens = (usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0)
    record = {"label": label, "prompt_tokens": usage.get("prompt_tokens"), "cached_tokens": cached_tokens,
              "completion_tokens": usage.get("completion_tokens"), "timings": timings, "wall_seconds": round(wall_seconds, 2)}
    with open(run_directory / "requests.jsonl", "a") as handle:
        handle.write(json.dumps(record) + "\n")
    message = reply["choices"][0]["message"]
    (run_directory / f"reply-{label}.txt").write_text((message.get("reasoning_content") or "") + "\n---\n" + (message.get("content") or ""))
    decode_rate = (f"{usage['completion_tokens'] / (timings['predicted_ms'] / 1000):.1f} tok/s decode"
                   if timings.get("predicted_ms") else f"{(usage.get('completion_tokens') or 0) / wall_seconds:.1f} tok/s overall")
    prefill_rate = (f", prefill {timings['prompt_ms'] / 1000:.1f}s" if timings.get("prompt_ms") else "")
    print(f"- {label}: prompt {usage.get('prompt_tokens')} (cached {cached_tokens}), completion {usage.get('completion_tokens')}, "
          f"wall {wall_seconds:.1f}s, {decode_rate}{prefill_rate}")
    fetch_status(label)
    return message

print(f"\nmodel id: {model_id}\n")
chat("short-code", [{"role": "user", "content": "Write a Python function that merges two sorted linked lists, with a docstring and three doctests."}],
     max_tokens=1024, reasoning_effort="low")

# ~long_prompt_tokens of this repo's Splash sources as read-file tool output (about 3.6 chars per token for code)
source_root = stack_root / "splash" / "splash-qwen4" / "runtime"
budget_characters = long_prompt_tokens * 36 // 10
chunks, used_characters = [], 0
for path in sorted(source_root.rglob("*")):
    if path.suffix not in {".cpp", ".hpp", ".h", ".mm"} or not path.is_file():
        continue
    text = path.read_text(errors="ignore")
    chunks.append(f"=== {path.relative_to(stack_root)} ===\n{text}")
    used_characters += len(text)
    if used_characters >= budget_characters:
        break
long_context = "\n\n".join(chunks)[:budget_characters]
long_messages = [{"role": "system", "content": "You are a coding agent. Answer from the files given."},
                 {"role": "user", "content": "Here are source files of an inference engine:\n\n" + long_context},
                 {"role": "user", "content": "In two sentences: what does the first file do?"}]
chat("long-cold", long_messages, max_tokens=512, reasoning_effort="low")
follow_up = long_messages + [{"role": "assistant", "content": "(answer above)"},
                             {"role": "user", "content": "Now name three functions from the last file and say what each does, briefly."}]
chat("long-follow-up", follow_up, max_tokens=512, reasoning_effort="low")
PYTHON

log_line ""
log_line "status after start: $run_directory/status-start.json (advertised context, memory, experts, PLE)"
python3 -I -c "
import json, sys
status = json.load(open(sys.argv[1]))
def walk(node, path=''):
    if isinstance(node, dict):
        for key, child in node.items(): walk(child, f'{path}.{key}' if path else key)
    elif any(word in path.lower() for word in ('context', 'memory', 'expert', 'ple', 'kv', 'draft', 'evict', 'budget')):
        print(f'  {path}: {node}')
walk(status)" "$run_directory/status-start.json" 2>/dev/null | head -60 | tee -a "$summary"
log_line ""; log_line "run directory: $run_directory"
