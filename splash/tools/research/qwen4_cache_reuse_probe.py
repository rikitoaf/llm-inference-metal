"""Does the persistent SSD prefix cache keep several long sessions, and across a server restart?

Sends SESSIONS fixed long prompts (the same file reads as scripts/bench-qwen4-splash.sh, each behind its own fixed
session line, so the prefixes differ from the first tokens), then sends the first one again. Run it, restart the server
(scripts/stop.sh, then the same serve command), and run it again with --resend-only: a kept session comes back with
cached_tokens close to its prompt and a prefill of ~1 s instead of ~56 s at 110K. Prints one line per request and
the /status cache and disk counters after it. Output is limited to 16 tokens; decode speed is not measured.

  export DEVELOPER_DIR=/Library/Developer/CommandLineTools
  python3 -I splash/tools/research/qwen4_cache_reuse_probe.py [--sessions 3] [--tokens 110000] [--resend-only]

Research probe from logs/qwen4/research-engine-levers-2026-12-06.md (uncommitted).
"""
import argparse
import json
import time
import urllib.request
from pathlib import Path

STACK_ROOT = Path(__file__).resolve().parents[3]
SERVER_URL = "http://127.0.0.1:8000"


def post_json(path, body):
    request = urllib.request.Request(SERVER_URL + path, data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=7200) as response:
        return json.loads(response.read())


def file_reads(target_tokens):
    source_files = [path for root in ("splash/splash-qwen4/runtime", "splash/splash-qwen4/server", "splash/splash-qwen4/docs")
                    for path in sorted((STACK_ROOT / root).rglob("*"))
                    if path.is_file() and path.suffix in {".cpp", ".hpp", ".h", ".mm", ".py", ".md", ".metal"}]
    budget_characters, reads, used_characters = int(target_tokens * 3.7), [], 0
    for path in source_files:
        text = path.read_text(errors="ignore")
        reads.append(f"=== read_file {path.relative_to(STACK_ROOT)} ===\n{text}")
        used_characters += len(text)
        if used_characters >= budget_characters:
            break
    return "\n\n".join(reads)[:budget_characters]


def send_session(model_id, session_index, reads, label):
    messages = [{"role": "system", "content": f"Session cache-probe-{session_index}. You are a coding agent working on an inference engine."},
                {"role": "user", "content": "I opened these files for you:\n\n" + reads},
                {"role": "user", "content": "Reply with the word ready."}]
    started = time.monotonic()
    reply = post_json("/v1/chat/completions", {"model": model_id, "messages": messages, "max_tokens": 16, "seed": 0})
    usage, timings = reply.get("usage", {}), reply.get("timings", {})
    cached_tokens = (usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0)
    status = json.loads(urllib.request.urlopen(SERVER_URL + "/status", timeout=10).read())
    cache, disk = status.get("cache", {}), status.get("disk", {})
    print(f"{label}: prompt {usage.get('prompt_tokens')} cached {cached_tokens} prefill {timings.get('prompt_ms', 0) / 1000:.1f} s "
          f"wall {time.monotonic() - started:.1f} s | kv_disk_hit_tokens {cache.get('kv_disk_hit_tokens')} "
          f"reused_disk_tokens {cache.get('reused_disk_tokens')} disk used {disk.get('used_bytes', 0) / 1e9:.2f} GB "
          f"of {disk.get('limit_bytes', 0) / 1e9:.1f} GB, taken back at start {disk.get('taken_back', {}).get('bytes', 0) / 1e9:.2f} GB")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sessions", type=int, default=3)
    parser.add_argument("--tokens", type=int, default=110000)
    parser.add_argument("--resend-only", action="store_true")
    arguments = parser.parse_args()
    model_id = json.loads(urllib.request.urlopen(SERVER_URL + "/v1/models", timeout=10).read())["data"][0]["id"]
    reads = file_reads(arguments.tokens)
    if arguments.resend_only:
        for session_index in range(arguments.sessions):
            send_session(model_id, session_index, reads, f"resend session {session_index}")
        return
    for session_index in range(arguments.sessions):
        send_session(model_id, session_index, reads, f"session {session_index}")
    send_session(model_id, 0, reads, "session 0 again")


if __name__ == "__main__":
    main()
