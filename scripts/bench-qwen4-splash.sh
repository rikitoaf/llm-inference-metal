#!/usr/bin/env bash
# Long-context benchmark of the running Qwen4 Splash server (MODEL_PROFILE=qwen4 scripts/serve-splash.sh), unattended.
# For each prompt size (default 32K, 64K, 110K tokens of this repo's engine sources as file reads):
#   cold       a fresh prompt (a nonce first, so no cached prefix): prefill time and tok/s, decode tok/s
#   follow-up  the same conversation plus an assistant turn and a ~2K-token tool result (an agent step): prefill of the
#              uncached tokens only (prefix cache), decode tok/s
#   needle     at the largest size, a code planted at 50% depth must come back in the answer (asked instead of the
#              summary question, not after it; the reply line also says if the code was only in the reasoning)
# Writes logs/qwen4/bench/<timestamp>/summary.md, requests.jsonl, status-*.json. Doesn't start or stop the server.
#
#   scripts/bench-qwen4-splash.sh                      # ~10-20 min
#   PROMPT_SIZES=32000,64000,110000,128000 scripts/bench-qwen4-splash.sh
set -uo pipefail
STACK_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
export MODEL_PROFILE=qwen4
source "$STACK_ROOT/config/stack.env"
run_directory="$STACK_ROOT/logs/qwen4/bench/$(date +%Y%m%d-%H%M%S)"
mkdir -p "$run_directory"
server_url="http://$LLAMA_HOST:$SPLASH_PORT"
curl -sf -m 3 "$server_url/v1/models" >/dev/null || { echo "error: no server on $server_url; start it: MODEL_PROFILE=qwen4 scripts/serve-splash.sh" >&2; exit 1; }
# Defender's scans take 20-45% off the GPU (splash/staged/speed/quiet.sh): wait for it to go quiet, at most 20 min.
source "$STACK_ROOT/splash/staged/speed/quiet.sh"
wait_quiet "${QUIET_LIMIT_PERCENT:-30}" 30 "${QUIET_TIMEOUT_SECONDS:-1200}" 2> "$run_directory/quiet.txt" || true
{
  echo "# Qwen4 Splash long-context bench $(date '+%Y-%m-%d %H:%M')"
  echo; echo '```'
  pmset -g batt | head -1; pmset -g | grep -E "powermode" || true
  echo "defender CPU % at start: $(ps -Ao pcpu,comm | awk '/wdavdaemon|Defender/ {sum += $1} END {print sum + 0}')"
  echo "reclaimable GiB: $(python3 "$STACK_ROOT/splash/tools/hostavail.py" --gib 2>/dev/null || echo '?')"
  echo "engine: $SPLASH_ENGINE, model $SPLASH_MODEL, kv $SPLASH_KV_FORMAT, max-context $SPLASH_MAX_CONTEXT, expert memory ${SPLASH_EXPERT_MEMORY:-auto}, ple ${SPLASH_PLE_MEMORY:-auto}"
  echo '```'; echo
} > "$run_directory/summary.md"

python3 -I - "$server_url" "$run_directory" "${PROMPT_SIZES:-32000,64000,110000}" "$STACK_ROOT" <<'PYTHON' 2>&1 | tee -a "$run_directory/summary.md"
import json, sys, time, uuid, urllib.request
from pathlib import Path

server_url, run_directory, prompt_sizes_text, stack_root = sys.argv[1], Path(sys.argv[2]), sys.argv[3], Path(sys.argv[4])
prompt_sizes = [int(size) for size in prompt_sizes_text.split(",")]
model_id = json.loads(urllib.request.urlopen(server_url + "/v1/models", timeout=10).read())["data"][0]["id"]
needle_code = "QX-" + uuid.uuid4().hex[:6].upper()

def post_json(path, body):
    request = urllib.request.Request(server_url + path, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=7200) as response:
        return json.loads(response.read())

def save_status(name):
    try:
        (run_directory / f"status-{name}.json").write_bytes(urllib.request.urlopen(server_url + "/status", timeout=10).read())
    except Exception:
        pass

source_files = [path for root in ("splash/splash-qwen4/runtime", "splash/splash-qwen4/server", "splash/splash-qwen4/docs")
                for path in sorted((stack_root / root).rglob("*"))
                if path.is_file() and path.suffix in {".cpp", ".hpp", ".h", ".mm", ".py", ".md", ".metal"}]

def build_file_reads(target_tokens, plant_needle, from_end=False):
    """Agent-shaped messages: the files as tool-style reads until ~target_tokens (3.7 characters per token, measured on
    these sources 2026-12-06: 3.4 made a 110K request 101K tokens). from_end reads the last files first (new content)."""
    budget_characters, used_characters, reads = int(target_tokens * 3.7), 0, []
    for path in (reversed(source_files) if from_end else source_files):
        text = path.read_text(errors="ignore")
        reads.append(f"=== read_file {path.relative_to(stack_root)} ===\n{text}")
        used_characters += len(text)
        if used_characters >= budget_characters:
            break
    joined = "\n\n".join(reads)[:budget_characters]
    if plant_needle:
        middle = len(joined) // 2
        joined = joined[:middle] + f"\n// NOTE: the deployment code for this engine is {needle_code}. Remember it.\n" + joined[middle:]
    return joined

def chat(label, messages, max_tokens):
    started = time.monotonic()
    reply = post_json("/v1/chat/completions", {"model": model_id, "messages": messages, "max_tokens": max_tokens,
                                               "reasoning_effort": "low", "seed": 0})
    wall_seconds = time.monotonic() - started
    usage, timings = reply.get("usage", {}), reply.get("timings", {})
    cached_tokens = (usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0)
    prompt_tokens, completion_tokens = usage.get("prompt_tokens", 0), usage.get("completion_tokens", 0)
    prefill_seconds = timings.get("prompt_ms", 0) / 1000
    decode_seconds = timings.get("predicted_ms", 0) / 1000
    record = {"label": label, "prompt_tokens": prompt_tokens, "cached_tokens": cached_tokens, "completion_tokens": completion_tokens,
              "prefill_seconds": round(prefill_seconds, 2), "decode_seconds": round(decode_seconds, 2),
              "wall_seconds": round(wall_seconds, 2), "timings": timings}
    with open(run_directory / "requests.jsonl", "a") as handle:
        handle.write(json.dumps(record) + "\n")
    message = reply["choices"][0]["message"]
    answer, reasoning = (message.get("content") or ""), (message.get("reasoning_content") or "")
    (run_directory / f"reply-{label}.txt").write_text(reasoning + "\n---\n" + answer)
    uncached_tokens = prompt_tokens - cached_tokens
    prefill_rate = uncached_tokens / prefill_seconds if prefill_seconds else 0
    decode_rate = completion_tokens / decode_seconds if decode_seconds else 0
    print(f"| {label} | {prompt_tokens:,} | {cached_tokens:,} | {prefill_seconds:.1f} s | {prefill_rate:,.0f} | {completion_tokens} | {decode_rate:.1f} | {wall_seconds:.1f} s |")
    save_status(label)
    return answer, reasoning

print("| request | prompt tokens | cached | prefill | prefill tok/s (uncached) | output | decode tok/s | wall |")
print("|---|---:|---:|---:|---:|---:|---:|---:|")
for size in prompt_sizes:
    is_needle_size = size == max(prompt_sizes)
    nonce = uuid.uuid4().hex
    file_reads = build_file_reads(size, plant_needle=is_needle_size)
    messages = [{"role": "system", "content": f"Session {nonce}. You are a coding agent working on an inference engine."},
                {"role": "user", "content": "I opened these files for you:\n\n" + file_reads},
                {"role": "user", "content": "Summarize in three sentences what this code base does."}]
    chat(f"cold-{size // 1000}K", messages, max_tokens=384)
    tool_result = build_file_reads(2000, plant_needle=False, from_end=True)
    follow_up = messages + [{"role": "assistant", "content": "I'll look at one more file."},
                            {"role": "user", "content": "Tool result:\n" + tool_result + "\n\nWhat changed in your understanding? Two sentences."}]
    chat(f"follow-up-{size // 1000}K", follow_up, max_tokens=384)
    if is_needle_size:
        # Replaces the summary question: appended after it, the model answered both and ran out of tokens (2026-12-06).
        needle_question = messages[:-1] + [{"role": "user", "content": "One of the files contains a NOTE with a deployment code. Reply with the code only."}]
        answer, reasoning = chat(f"needle-{size // 1000}K", needle_question, max_tokens=512)
        verdict = "FOUND" if needle_code in answer else ("FOUND only in reasoning" if needle_code in reasoning else "MISSED")
        print(f"\nneedle at {size // 1000}K, 50% depth: expected {needle_code}: {verdict} (answer: {answer.strip()[:80]!r})")
PYTHON
{
  echo; echo "defender CPU % at end: $(ps -Ao pcpu,comm | awk '/wdavdaemon|Defender/ {sum += $1} END {print sum + 0}')"
  echo "run directory: $run_directory"
} | tee -a "$run_directory/summary.md"
