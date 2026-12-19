#!/usr/bin/env python3
"""A stand-in for upstream llama-server and llama-bench, for CPU-only tests of the qwen4 wiring
(scripts/test-qwen4-profile.sh). It loads no model and touches no GPU.

As llama-server (any name but llama-bench): takes llama-server's command line, prints load lines shaped like
upstream's ("... MTL0 KV buffer size = ... MiB"), and answers GET /health, /props, /v1/models, POST /tokenize and
POST /v1/chat/completions (stream or not) with timings and a prompt cache simulated on the rendered text. Every chat
request body is appended to $STUB_REQUEST_LOG (JSON lines) when that is set. A needle question is answered with the
passphrases found in the prompt, so the needle check scores them.

As llama-bench (invoked through a link named llama-bench): prints one JSON line per -p/-n test and -d depth.
"""
import json
import os
import re
import sys
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

CHARS_PER_TOKEN = 3.5


def tokens_of(text):
    return max(1, int(len(text) / CHARS_PER_TOKEN))


def option(argv, names, default=None):
    for index, arg in enumerate(argv):
        if arg in names and index + 1 < len(argv):
            return argv[index + 1]
    return default


def run_bench(argv):
    depths = [int(d) for d in option(argv, ("-d", "--n-depth"), "0").split(",")]
    n_prompt = int(option(argv, ("-p", "--n-prompt"), "512"))
    n_gen = int(option(argv, ("-n", "--n-gen"), "128"))
    type_k = option(argv, ("-ctk", "--cache-type-k"), "f16")
    model = option(argv, ("-m", "--model"), "?")
    if not os.path.exists(model):
        print(f"stub llama-bench: model not found: {model}", file=sys.stderr)
        return 1
    for depth in depths:
        for n_p, n_g in ((n_prompt, 0), (0, n_gen)):
            speed = (900.0 if n_p else 40.0) / (1 + depth / 100000)
            print(json.dumps({"model_filename": model, "type_k": type_k, "type_v": type_k, "n_prompt": n_p, "n_gen": n_g,
                              "n_depth": depth, "avg_ts": speed, "stddev_ts": speed * 0.01, "model_size": 14 * 2**30}),
                  flush=True)
    return 0


class Stub:
    alias = "stub"
    n_ctx = 4096
    model_path = ""
    speculative = False
    request_log = os.environ.get("STUB_REQUEST_LOG", "")
    cached_text = ""


def render(messages):
    return "".join(f"<|{m.get('role')}|>{m.get('reasoning_content') or ''}{m.get('content') or ''}" for m in messages)


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def send_json(self, payload, status=200):
        data = json.dumps(payload).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        if self.path.startswith("/health"):
            return self.send_json({"status": "ok"})
        if self.path.startswith("/props"):
            return self.send_json({"default_generation_settings": {"n_ctx": Stub.n_ctx, "speculative": Stub.speculative},
                                   "total_slots": 1, "model_path": Stub.model_path, "build_info": "stub",
                                   "chat_template_caps": {"reasoning_effort_levels": ["off", "low", "high", "xhigh"],
                                                          "reasoning_effort_rejected": []}})
        if self.path.startswith("/v1/models"):
            return self.send_json({"object": "list", "data": [{"id": Stub.alias, "object": "model"}]})
        self.send_json({"error": "not found"}, 404)

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
        if self.path.startswith("/tokenize"):
            return self.send_json({"tokens": list(range(tokens_of(body.get("content", ""))))})
        if not self.path.startswith("/v1/chat/completions"):
            return self.send_json({"error": "not found"}, 404)
        if Stub.request_log:
            with open(Stub.request_log, "a") as log:
                log.write(json.dumps(body) + "\n")
        text = render(body.get("messages", []))
        prompt_tokens = tokens_of(text)
        if prompt_tokens > Stub.n_ctx:
            return self.send_json({"error": {"code": 400, "message": "the request exceeds the available context size",
                                             "type": "exceed_context_size_error"}}, 400)
        common = os.path.commonprefix([text, Stub.cached_text])
        cache_n = min(prompt_tokens - 1, tokens_of(common)) if common else 0
        last = (body.get("messages") or [{}])[-1].get("content") or ""
        phrases = re.findall(r"secret passphrase (?:[A-Z] )?is ([a-z]+-\d+-[a-z]+)", text)
        content = "\n".join(f"{chr(65 + i)}: {p}" for i, p in enumerate(phrases)) if "passphrase" in last else "Done."
        reasoning = "" if (body.get("chat_template_kwargs") or {}).get("enable_thinking") is False else "stub reasoning"
        predicted = min(int(body.get("max_tokens") or 64), 64)
        Stub.cached_text = text + reasoning + content
        prompt_n = prompt_tokens - cache_n
        timings = {"cache_n": cache_n, "prompt_n": prompt_n, "prompt_ms": prompt_n * 1.5,
                   "prompt_per_second": 1000 / 1.5, "predicted_n": predicted, "predicted_ms": predicted * 25.0,
                   "predicted_per_second": 40.0, "draft_n": predicted, "draft_n_accepted": predicted // 2}
        usage = {"prompt_tokens": prompt_tokens, "completion_tokens": predicted, "total_tokens": prompt_tokens + predicted,
                 "prompt_tokens_details": {"cached_tokens": cache_n}}
        message = {"role": "assistant", "content": content}
        if reasoning:
            message["reasoning_content"] = reasoning
        if not body.get("stream"):
            return self.send_json({"id": "stub", "object": "chat.completion", "model": Stub.alias, "usage": usage,
                                   "timings": timings,
                                   "choices": [{"index": 0, "message": message, "finish_reason": "stop"}]})
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()

        def chunk(delta, finish=None, **extra):
            payload = {"id": "stub", "object": "chat.completion.chunk", "model": Stub.alias,
                       "choices": [{"index": 0, "delta": delta, "finish_reason": finish}], **extra}
            self.wfile.write(f"data: {json.dumps(payload)}\n\n".encode())
            self.wfile.flush()

        chunk({"role": "assistant", "content": None})
        if reasoning:
            chunk({"reasoning_content": reasoning})
        chunk({"content": content})
        chunk({}, "stop", timings=timings)
        self.wfile.write(f"data: {json.dumps({'id': 'stub', 'choices': [], 'usage': usage, 'timings': timings})}\n\n".encode())
        self.wfile.write(b"data: [DONE]\n\n")
        self.wfile.flush()


def run_server(argv):
    if not argv or any(arg in ("-h", "--help", "--version") for arg in argv):   # never serve on a default port
        print("stub llama-server: --ple, --shard FNAME  extra GGUF shards\n--spec-type [none,draft-mtp,ngram-mod]")
        return 0
    Stub.alias = option(argv, ("-a", "--alias"), "stub")
    Stub.n_ctx = int(option(argv, ("-c", "--ctx-size"), "4096"))
    Stub.model_path = option(argv, ("-m", "--model"), "")
    Stub.speculative = "--spec-type" in argv
    if option(argv, ("--port",)) is None:
        print("stub llama-server: refusing to start without an explicit --port", file=sys.stderr)
        return 2
    host, port = option(argv, ("--host",), "127.0.0.1"), int(option(argv, ("--port",)))
    for path in [Stub.model_path] + [option(argv, ("--ple", "--shard"), "")]:
        if not path or not os.path.exists(path):
            print(f"stub llama-server: file not found: {path!r}", file=sys.stderr)
            return 1
    kv_type = option(argv, ("-ctk", "--cache-type-k"), "f16")
    kv_mib = Stub.n_ctx * 10 * 2 * 256 * 2 * (1.0625 if kv_type == "q8_0" else 0.5625 if kv_type == "q4_0" else 2) / 2**20
    print("ggml_metal_device_init: recommendedMaxWorkingSetSize  = 19069.67 MB", file=sys.stderr)
    print("load_tensors:  MTL0_Mapped model buffer size = 13312.00 MiB", file=sys.stderr)
    print("load_tensors:   CPU_Mapped model buffer size =  1400.00 MiB", file=sys.stderr)
    print(f"llama_kv_cache:       MTL0 KV buffer size = {kv_mib:8.2f} MiB", file=sys.stderr)
    print("llama_memory_recurrent:       MTL0 RS buffer size =    62.81 MiB", file=sys.stderr)
    print("sched_reserve:       MTL0 compute buffer size =   493.00 MiB", file=sys.stderr, flush=True)
    time.sleep(float(os.environ.get("STUB_LOAD_SECONDS", "0.5")))
    server = ThreadingHTTPServer((host, port), Handler)
    print(f"main: server is listening on http://{host}:{port}", file=sys.stderr, flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    return 0


if __name__ == "__main__":
    arguments = sys.argv[1:]
    if os.path.basename(sys.argv[0]) == "llama-bench" or os.environ.get("STUB_AS") == "llama-bench":
        sys.exit(run_bench(arguments))
    sys.exit(run_server(arguments))
