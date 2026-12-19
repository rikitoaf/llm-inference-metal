#!/usr/bin/env python3
"""Does a thinking-off request (dsh's compaction summary) reuse its session's cached prompt? (round 2, R2)

Sends to a running Splash server, streamed:
  1. a session request: a synthetic agent conversation of about --tokens tokens (system, task, read tool calls and
     their results), reasoning_effort "high", max_tokens 16; it is cold unless the SSD cache already holds it;
  2. the same conversation plus "Summarise the conversation so far." with reasoning_effort "none", max_tokens 200,
     as dsh's compaction sends it (same tools, thinking off).
With SPLASH_NO_THINK_KEEPS_PREFIX=1 on qwen4-src/qwen4-hybrid (patches/0008), request 2 should reuse request 1's
prefix: time to first token ~1-2 s. Without it, it diverges at the system prompt's effort line and prefills cold:
~75-80 s at 150K tokens (~1,900-2,000 tok/s).

A nonce in the system prompt (--nonce) keeps runs from hitting each other's cache. Writes one JSON object per request
to --out (JSON lines): time to first token, total time, usage as the server reports it.
  python3 -I splash/tools/research/qwen4_compaction_prefix_probe.py --tokens 150000 --nonce on --out <file>
"""
import argparse
import json
import time
import urllib.error
import urllib.request

# JSON characters of the messages per prompt token, measured with the served tokenizer and chat template on this filler
# (digit-heavy: Qwen4 splits numbers into single digits). 3.6, the first guess, sent 229,259 tokens for --tokens 150000
# and the server refused both R2 requests (round 2, 2026-12-07). The server's usage is the real count.
JSON_CHARS_PER_TOKEN = 2.35
READ_TOOL = {"type": "function", "function": {
    "name": "read", "description": "Read a file.",
    "parameters": {"type": "object", "properties": {"file_path": {"type": "string"}}, "required": ["file_path"]}}}


def conversation(target_tokens, nonce):
    messages = [
        {"role": "system", "content": f"You are a coding agent working in /repo. Session {nonce}."},
        {"role": "user", "content": "Read the source files one by one and explain how the cache layer works."},
    ]
    file_index = 0
    while sum(len(json.dumps(message)) for message in messages) / JSON_CHARS_PER_TOKEN < target_tokens:
        call_id = f"call_{file_index}"
        path = f"/repo/src/module_{file_index:03d}.py"
        # The nonce stays in the system prompt only: it already makes every token after it a different prefix. In each
        # line too (round 2's rerun), its 10 digits made the "150K" session 177,592 tokens.
        body = "\n".join(f"def function_{file_index}_{line}(value):  # line {line}\n    return value * {line} + {file_index}"
                         for line in range(120))
        messages.append({"role": "assistant", "content": "", "tool_calls": [
            {"id": call_id, "type": "function", "function": {"name": "read", "arguments": json.dumps({"file_path": path})}}]})
        messages.append({"role": "tool", "tool_call_id": call_id, "content": body})
        file_index += 1
    return messages


def send(url, model, messages, effort, max_tokens):
    payload = {"model": model, "messages": messages, "tools": [READ_TOOL], "reasoning_effort": effort,
               "max_tokens": max_tokens, "stream": True, "stream_options": {"include_usage": True}}
    request = urllib.request.Request(f"{url}/v1/chat/completions", data=json.dumps(payload).encode(),
                                     headers={"Content-Type": "application/json"})
    started = time.monotonic()
    first_token_seconds = None
    usage = None
    text_parts = []
    with urllib.request.urlopen(request, timeout=1800) as response:
        for raw in response:
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data: ") or line == "data: [DONE]":
                continue
            chunk = json.loads(line[6:])
            for choice in chunk.get("choices") or []:
                delta = choice.get("delta") or {}
                piece = (delta.get("content") or "") + (delta.get("reasoning_content") or delta.get("reasoning") or "")
                if piece and first_token_seconds is None:
                    first_token_seconds = time.monotonic() - started
                text_parts.append(piece)
            if chunk.get("usage"):
                usage = chunk["usage"]
    return {"effort": effort, "messages": len(messages), "first_token_seconds": first_token_seconds,
            "total_seconds": round(time.monotonic() - started, 3), "usage": usage,
            "reply_preview": "".join(text_parts)[:160]}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    parser.add_argument("--model", default="qwen3.8-27b-local")
    parser.add_argument("--tokens", type=int, default=150000)
    parser.add_argument("--nonce", default=str(int(time.time())))
    parser.add_argument("--out", required=True)
    arguments = parser.parse_args()
    messages = conversation(arguments.tokens, arguments.nonce)
    summary = messages + [{"role": "user", "content": "Summarise the conversation so far."}]
    with open(arguments.out, "a") as out:
        for label, request_messages, effort, max_tokens in (
                ("session", messages, "high", 16), ("summary", summary, "none", 200)):
            try:
                record = {"request": label, "nonce": arguments.nonce, **send(arguments.url, arguments.model,
                                                                             request_messages, effort, max_tokens)}
            except urllib.error.HTTPError as error:
                # The server's reason (e.g. "prompt exceeds the context window: N tokens > M") is in the body.
                record = {"request": label, "nonce": arguments.nonce, "http_status": error.code,
                          "error_body": error.read().decode("utf-8", "replace")[:2000]}
            out.write(json.dumps(record) + "\n")
            out.flush()
            print(json.dumps(record), flush=True)
            if "http_status" in record:
                raise SystemExit(1)


if __name__ == "__main__":
    main()
