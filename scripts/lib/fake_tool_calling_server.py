#!/usr/bin/env python3
"""A CPU-only stand-in for a Splash 1.7 server that drives dsh through tool calls, for the context-manager end-to-end
test (scripts/test-context-manager-e2e.sh). It loads no model and touches no GPU.

GET /health, /v1/models, /status (with maximum_context_tokens and memory_plan.budget.context_bounds.resident, as
Splash 1.7.7 reports them). POST /v1/chat/completions (streamed): for its first FAKE_READ_STEPS agent requests it answers with one `read` tool call for the next file in FAKE_READ_PLAN (a
comma-separated list of absolute paths, repeats allowed); after that it answers "done". A compaction summary request
(dsh sends it with the session's tools, so the prompt stays a cached prefix, but with reasoning_effort "none" from
plugins/dsh-plugin-purpose-effort) gets a short text summary. Usage reports prompt tokens as characters / 4.
FAKE_BATCH_READS=1 instead answers the first agent request with every read in FAKE_READ_PLAN as one step (the model in
round 2's R3 read 30 files in one step), then "done". FAKE_USAGE_MODE=request reports usage for the whole request
(JSON of the messages and tools / 3), as a real server counts template and tool schemas: dsh then anchors its token
meter on that usage, the path it takes on Splash.
FAKE_BASH_PLAN (a JSON array of shell commands, for scripts/test-guard-e2e.sh) instead answers agent request N with one
`bash` tool call running command N, then "done". Each request's log line also carries the last tool result's text
(first 1,500 characters), so a test can see what dsh answered for each call.
FAKE_CUT_FIRST=1 (for scripts/test-runaway-e2e.sh) makes the first agent reply a reasoning-only one cut at the output
limit (finish_reason "length"); the bash plan starts at the next request. FAKE_NO_SUMMARY=1 stops treating a
reasoning_effort "none" request as a compaction summary (the runaway rescue sends one). Each log line carries the
request's reasoning_effort.

Every request appends one JSON line to FAKE_REQUEST_LOG: message count, prompt tokens, tool-result count, how many tool
results are context-manager stubs, whether tools were offered, and whether it was a summary request.
"""
import json
import os
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

CHARS_PER_TOKEN = 4
STUB_PREFIX = "[context-manager: "


def text_of(content):
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(part.get("text", "") for part in content if isinstance(part, dict))
    return ""


class Handler(BaseHTTPRequestHandler):
    agent_requests = 0   # non-summary requests served: the step, since a summary hides older tool results

    def log_message(self, *args):
        pass

    def send_json(self, payload, status=200):
        body = json.dumps(payload).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        limit = int(os.environ.get("FAKE_CONTEXT_TOKENS", "40000"))
        resident = int(os.environ.get("FAKE_RESIDENT_TOKENS", "30000"))
        if self.path == "/health":
            return self.send_json({"status": "ok"})
        if self.path == "/v1/models":
            return self.send_json({"object": "list", "data": [{"id": "qwen3.8-27b-local", "object": "model"}]})
        if self.path == "/status":
            return self.send_json({"maximum_context_tokens": limit,
                                   "memory_plan": {"budget": {"context_bounds": {"resident": resident}}}})
        return self.send_json({"error": "not found"}, 404)

    def do_POST(self):
        length = int(self.headers.get("Content-Length", "0"))
        request = json.loads(self.rfile.read(length) or b"{}")
        messages = request.get("messages", [])
        prompt_chars = sum(len(text_of(message.get("content"))) for message in messages)
        tool_results = [text_of(message.get("content")) for message in messages if message.get("role") == "tool"]
        read_plan = [path for path in os.environ.get("FAKE_READ_PLAN", "").split(",") if path]
        read_steps = int(os.environ.get("FAKE_READ_STEPS", str(len(read_plan))))
        offers_tools = bool(request.get("tools"))
        effort = request.get("reasoning_effort") or (request.get("chat_template_kwargs") or {}).get("reasoning_effort")
        summary_request = effort in ("none", "off") and os.environ.get("FAKE_NO_SUMMARY") != "1"
        if os.environ.get("FAKE_USAGE_MODE") == "request":
            prompt_tokens = (len(json.dumps(messages)) + len(json.dumps(request.get("tools") or []))) // 3
        else:
            prompt_tokens = prompt_chars // CHARS_PER_TOKEN
        record = {"messages": len(messages), "prompt_tokens": prompt_tokens,
                  "tool_results": len(tool_results), "stubs": sum(text.startswith(STUB_PREFIX) for text in tool_results),
                  "tools_offered": offers_tools, "summary_request": summary_request,
                  "last_tool_result": tool_results[-1][:1500] if tool_results else "",
                  "reasoning_effort": effort,
                  "guard_notes": sum("[guard] " in text_of(message.get("content")) for message in messages
                                     if message.get("role") == "user"),
                  "prompt_probe_found": bool(os.environ.get("FAKE_PROMPT_PROBE")) and any(
                      os.environ["FAKE_PROMPT_PROBE"] in text_of(message.get("content")) for message in messages
                      if message.get("role") == "system")}
        bash_plan = json.loads(os.environ.get("FAKE_BASH_PLAN", "[]"))
        if os.environ.get("FAKE_REQUEST_LOG"):
            with open(os.environ["FAKE_REQUEST_LOG"], "a") as log:
                log.write(json.dumps(record) + "\n")
        step = Handler.agent_requests
        if not summary_request:
            Handler.agent_requests += 1
        cut_first = os.environ.get("FAKE_CUT_FIRST") == "1"
        plan_step = step - 1 if cut_first else step
        if not summary_request and offers_tools and cut_first and step == 0:
            delta = {"role": "assistant", "content": None, "reasoning_content": "Let me think about this. " * 50}
            finish = "length"
        elif not summary_request and offers_tools and bash_plan:
            if plan_step < len(bash_plan):
                delta = {"role": "assistant", "content": None, "tool_calls": [{
                    "index": 0, "id": f"call_{step}", "type": "function",
                    "function": {"name": "bash", "arguments": json.dumps(
                        {"command": bash_plan[plan_step], "description": f"test step {plan_step}"})}}]}
                finish = "tool_calls"
            else:
                delta = {"role": "assistant", "content": "done"}
                finish = "stop"
        elif not summary_request and offers_tools and os.environ.get("FAKE_BATCH_READS") == "1":
            if step == 0:
                delta = {"role": "assistant", "content": None, "tool_calls": [{
                    "index": index, "id": f"call_0_{index}", "type": "function",
                    "function": {"name": "read", "arguments": json.dumps({"file_path": path})}}
                    for index, path in enumerate(read_plan)]}
                finish = "tool_calls"
            else:
                delta = {"role": "assistant", "content": "done"}
                finish = "stop"
        elif not summary_request and offers_tools and step < read_steps:
            delta = {"role": "assistant", "content": None, "tool_calls": [{
                "index": 0, "id": f"call_{step}", "type": "function",
                "function": {"name": "read", "arguments": json.dumps({"file_path": read_plan[step % len(read_plan)]})}}]}
            finish = "tool_calls"
        else:
            delta = {"role": "assistant", "content": "Summary: the files were read." if summary_request else "done"}
            finish = "stop"
        usage = {"prompt_tokens": record["prompt_tokens"], "completion_tokens": 20,
                 "total_tokens": record["prompt_tokens"] + 20}
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()
        model = request.get("model", "qwen3.8-27b-local")
        chunks = [{"choices": [{"index": 0, "delta": delta, "finish_reason": None}]},
                  {"choices": [{"index": 0, "delta": {}, "finish_reason": finish}]},
                  {"choices": [], "usage": usage}]
        for chunk in chunks:
            payload = {"id": "fake", "object": "chat.completion.chunk", "created": 0, "model": model, **chunk}
            self.wfile.write(f"data: {json.dumps(payload)}\n\n".encode())
        self.wfile.write(b"data: [DONE]\n\n")


def main():
    port = int(sys.argv[sys.argv.index("--port") + 1]) if "--port" in sys.argv else 0
    if not port:
        print("fake_tool_calling_server: --port is required", file=sys.stderr)
        return 2
    server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    print(f"fake_tool_calling_server listening on 127.0.0.1:{port}", file=sys.stderr, flush=True)
    server.serve_forever()
    return 0


if __name__ == "__main__":
    sys.exit(main())
