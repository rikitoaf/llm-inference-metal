#!/usr/bin/env python3
"""Kill experiment K1 of logs/qwen4/research-triattention.md: does keeping Qwen4's KV on the SSD (index and hot block
cache in RAM, `--kv-spill always`) and giving the freed RAM to routed experts beat resident KV at 30K-115K agent
contexts? If not, a TriAttention residency prior (which could only lower the spilled arm's block misses) has nothing
to improve.

    triattention_residency_driver.py run    --url U --out RUN_DIR --label A|B [--start-tokens 30000 ...]
    triattention_residency_driver.py arm-b-argv --ps-args "ARGS OF ARM A's server.server" --wrapper PATH
                                             --expert-memory SIZE        (prints arm B's argv, one per line)
    triattention_residency_driver.py report --run-dir RUN_DIR             (writes RUN_DIR/summary.md, prints it)

`run` grows one agent conversation the way dsh does (scripts/lib/bench_qwen4_requests.py builders: system prompt,
task, file reads as tool outputs; each follow-up appends the model's reply with its reasoning and a new tool output),
so every step after the first reuses the prefix. After each turn it saves /status and records the counter deltas of
the expert store and of the hot block cache of spilled KV.
"""
import argparse
import json
import sys
import time
import urllib.request
from pathlib import Path

STACK_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(STACK_ROOT / "scripts" / "lib"))
import bench_qwen4_requests as bench  # noqa: E402  (build_conversation, tool_chunk, chat, model_id, QUESTION, FOLLOWUP)

DECODE_GAIN_TO_KEEP_RESIDENCY = 0.05      # B must decode >= 5% faster than A at >= 64K
BLOCK_READ_SHARE_FOR_A_PRIOR = 0.03       # block reads must take >= 3% of B's decode wall time to leave a prior room


def get_status(url):
    with urllib.request.urlopen(url + "/status", timeout=30) as response:
        return json.load(response)


def dig(tree, dotted, default=None):
    node = tree
    for key in dotted.split("."):
        if not isinstance(node, dict) or key not in node:
            return default
        node = node[key]
    return node


COUNTERS = {
    "experts_decode_routed": "streamed_experts.decode.routed",
    "experts_decode_read": "streamed_experts.decode.read",
    "experts_decode_read_bytes": "streamed_experts.decode.read_bytes",
    "experts_prefill_read_bytes": "streamed_experts.prefill.read_bytes",
    "block_cache_resolves": "kv_spill.block_cache.resolves",
    "block_cache_entries": "kv_spill.block_cache.entries",
    "block_cache_hits": "kv_spill.block_cache.hits",
    "block_cache_misses": "kv_spill.block_cache.read",
    "block_cache_ghost_hits": "kv_spill.block_cache.ghost_hits",
    "block_cache_read_bytes": "kv_spill.block_cache.read_bytes",
    "block_cache_resolve_ms": "kv_spill.block_cache.resolve_ms.total",
    "block_cache_read_ms": "kv_spill.block_cache.read_ms.total",
    "history_stream_bytes": "kv_spill.history_stream.bytes",
    "history_stream_wait_ms": "kv_spill.history_stream.wait_ms.total",
}


def counter_snapshot(status):
    return {name: dig(status, path) for name, path in COUNTERS.items()}


def counter_delta(before, after):
    delta = {}
    for name in COUNTERS:
        if isinstance(before.get(name), (int, float)) and isinstance(after.get(name), (int, float)):
            delta[name] = after[name] - before[name]
        else:
            delta[name] = None
    return delta


def command_run(arguments):
    url, out = arguments.url, Path(arguments.out)
    out.mkdir(parents=True, exist_ok=True)
    model = bench.model_id(url)
    nonce = f"k1-{arguments.label}-{arguments.nonce}"
    messages, _, used_chunks = bench.build_conversation(url, arguments.start_tokens, nonce)
    messages.append({"role": "user", "content": bench.QUESTION})
    status = get_status(url)
    (out / f"status-{arguments.label}-start.json").write_text(json.dumps(status))
    turns, previous = [], None
    for turn in range(arguments.turns + 1):
        if turn > 0:
            reply = {"role": "assistant", "content": previous["_content"]}
            if previous["_reasoning"]:
                reply["reasoning_content"] = previous["_reasoning"]
            tool, _ = bench.tool_chunk(url, arguments.followup_tokens, used_chunks + turn * 5, f"k1-{turn}")
            messages += [reply, {"role": "user", "content": f"{bench.FOLLOWUP}\n{tool}"}]
        before = counter_snapshot(status)
        max_tokens = arguments.max_tokens if turn == 0 else arguments.followup_max_tokens
        record = bench.chat(url, model, messages, max_tokens, arguments.effort, arguments.timeout)
        status = get_status(url)
        (out / f"status-{arguments.label}-{turn:02d}.json").write_text(json.dumps(status))
        public = bench.public(record)
        public.update(turn=turn, label=arguments.label, counters=counter_delta(before, counter_snapshot(status)),
                      experts_decode_hit_rate=dig(status, "streamed_experts.decode.hit_rate"),
                      block_cache_hit_rate=dig(status, "kv_spill.block_cache.hit_rate"),
                      memory_pressure=dig(status, "memory_pressure"))
        turns.append(public)
        bench.show(f"{arguments.label} turn {turn}", record)
        (out / f"turns-{arguments.label}.json").write_text(json.dumps(turns, indent=1))
        if "error" in record:
            return 1
        previous = record
        if (record.get("prompt_tokens") or 0) >= arguments.stop_tokens:
            break
        time.sleep(arguments.pause_seconds)
    return 0


def command_arm_b_argv(arguments):
    """Arm A's `python -m server.server MODEL_DIR --model ID --binary ENGINE ... ` with ENGINE swapped for the
    wrapper and --expert-memory added. ps loses quoting, so MODEL_DIR is what lies between 'server.server ' and
    ' --model ', and --serve-record (a path with spaces) is dropped."""
    text = arguments.ps_args.strip()
    head, _, rest = text.partition(" -m server.server ")
    if not rest:
        raise SystemExit("arm-b-argv: no 'server.server' in the process arguments")
    model_directory, _, rest = rest.partition(" --model ")
    tokens = rest.split(" ")
    model_id, tokens = tokens[0], tokens[1:]
    argv = [head.split(" ")[0], "-u", "-P", "-m", "server.server", model_directory, "--model", model_id]
    skipping = False
    index = 0
    while index < len(tokens):
        token = tokens[index]
        if token.startswith("--"):
            skipping = False
        if token == "--serve-record":
            skipping = True
        elif token == "--binary":
            index += 2
            argv += ["--binary", arguments.wrapper]
            continue
        elif token.startswith("--expert-memory"):
            pass
        elif not skipping and token:
            argv.append(token)
        index += 1
    argv.append(f"--expert-memory={arguments.expert_memory}")
    print("\n".join(argv))
    return 0


def bucket_of(context_tokens):
    if context_tokens < 64_000:
        return "30-64K"
    if context_tokens < 96_000:
        return "64-96K"
    return "96K+"


def command_report(arguments):
    run_directory = Path(arguments.run_dir)
    arms = {}
    for label in ("A", "B"):
        path = run_directory / f"turns-{label}.json"
        arms[label] = json.loads(path.read_text()) if path.exists() else []
    lines = [f"# K1 residency A/B ({run_directory.name})", "",
             "A = resident KV (default). B = `--kv-spill always` + larger `--expert-memory`.", "",
             "| Arm | Context bucket | Turns | Decode tok/s (mean) | Prefill s (mean, uncached part) | Expert decode hit rate (last) | Block-cache read ms per turn | Block misses per resolve |",
             "|---|---|---:|---:|---:|---:|---:|---:|"]
    per_bucket = {}
    block_read_ms_total, decode_ms_total = 0.0, 0.0
    for label, turns in arms.items():
        buckets = {}
        for turn in turns:
            if "error" in turn or turn.get("turn", 0) == 0:
                continue  # the cold turn is a prefill of the whole start prompt; follow-ups are agent steps
            buckets.setdefault(bucket_of(turn.get("prompt_tokens") or 0), []).append(turn)
        for name in ("30-64K", "64-96K", "96K+"):
            rows = buckets.get(name, [])
            if not rows:
                continue
            decode = [r["decode_tokens_per_second"] for r in rows if r.get("decode_tokens_per_second")]
            prefill = [r["prompt_ms"] / 1000 for r in rows if r.get("prompt_ms")]
            read_ms = [r["counters"].get("block_cache_read_ms") or 0.0 for r in rows]
            resolves = sum(r["counters"].get("block_cache_resolves") or 0 for r in rows)
            misses = sum(r["counters"].get("block_cache_misses") or 0 for r in rows)
            mean = lambda values: sum(values) / len(values) if values else float("nan")  # noqa: E731
            per_bucket[(label, name)] = mean(decode)
            if label == "B":
                block_read_ms_total += sum(read_ms)
                decode_ms_total += sum(r.get("predicted_ms") or 0.0 for r in rows)
            lines.append(f"| {label} | {name} | {len(rows)} | {mean(decode):.1f} | {mean(prefill):.2f} | "
                         f"{rows[-1].get('experts_decode_hit_rate') or 0:.3f} | {mean(read_ms):.1f} | "
                         f"{(misses / resolves) if resolves else 0:.1f} |")
    long_gain = []
    for name in ("64-96K", "96K+"):
        a, b = per_bucket.get(("A", name)), per_bucket.get(("B", name))
        if a and b:
            long_gain.append(b / a - 1)
    gain = sum(long_gain) / len(long_gain) if long_gain else None
    share = block_read_ms_total / decode_ms_total if decode_ms_total else None
    lines += ["", f"B vs A decode at >= 64K: {('%+.1f%%' % (100 * gain)) if gain is not None else 'n/a'}; "
              f"B's block-cache read time / decode time: {('%.1f%%' % (100 * share)) if share is not None else 'n/a'} "
              "(read_ms sums the readers' times; an upper bound on the wait)", ""]
    if gain is None:
        verdict = "INCOMPLETE: not enough turns at >= 64K in both arms."
    elif gain < DECODE_GAIN_TO_KEEP_RESIDENCY:
        verdict = ("KILL: spilling KV to give experts RAM does not pay (< +5% decode at >= 64K). A TriAttention "
                   "residency prior can only lower B's misses, so it has nothing to win. Reject TriAttention for Qwen4.")
    elif share is not None and share < BLOCK_READ_SHARE_FOR_A_PRIOR:
        verdict = ("ADOPT THE MECHANISM, KILL THE PRIOR: B is faster, and its block reads take < 3% of decode time. "
                   "Use spill + the larger --expert-memory (config only); no TriAttention.")
    else:
        verdict = ("HEADROOM: B is faster and block reads take >= 3% of decode time. Next: a selection-trace dump in "
                   "the source tree and an offline ARC vs ARC+prior simulation.")
    lines.append(f"**Verdict: {verdict}**")
    text = "\n".join(lines) + "\n"
    (run_directory / "summary.md").write_text(text)
    print(text)
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("run")
    run.add_argument("--url", required=True)
    run.add_argument("--out", required=True)
    run.add_argument("--label", required=True, choices=["A", "B"])
    run.add_argument("--nonce", default=str(time.time_ns()),
                     help="session tag; the label is part of it, so the arms never share a cached prefix")
    run.add_argument("--start-tokens", type=int, default=30000)
    run.add_argument("--followup-tokens", type=int, default=4000)
    run.add_argument("--turns", type=int, default=20)
    run.add_argument("--stop-tokens", type=int, default=118000, help="stop once a prompt reaches this many tokens")
    run.add_argument("--max-tokens", type=int, default=768)
    run.add_argument("--followup-max-tokens", type=int, default=768)
    run.add_argument("--effort", default="xhigh", help="standing decision: xhigh")
    run.add_argument("--timeout", type=float, default=3600)
    run.add_argument("--pause-seconds", type=float, default=2)
    arm_b = commands.add_parser("arm-b-argv")
    arm_b.add_argument("--ps-args", required=True)
    arm_b.add_argument("--wrapper", required=True)
    arm_b.add_argument("--expert-memory", required=True)
    report = commands.add_parser("report")
    report.add_argument("--run-dir", required=True)
    arguments = parser.parse_args()
    return {"run": command_run, "arm-b-argv": command_arm_b_argv, "report": command_report}[arguments.command](arguments)


if __name__ == "__main__":
    sys.exit(main())
