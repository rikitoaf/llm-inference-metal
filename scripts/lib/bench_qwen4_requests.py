#!/usr/bin/env python3
"""The measurements and the report of scripts/bench-qwen4.sh, against a running llama-server (one arm at a time).

Every request is shaped as dsh sends it with the qwen4 patch: chat_template_kwargs {reasoning_effort, enable_thinking,
preserve_thinking}, no temperature (the server's Qwen thinking-mode sampling applies), streamed. TTFT is the client's
time to the first streamed delta; prefill and decode rates come from the server's own timings.

    bench_qwen4_requests.py e2e    --url U --out e2e.json    [--prompt-tokens 100000 --followup-tokens 3000 ...]
    bench_qwen4_requests.py sweep  --url U --out sweep.json  [--depths 0,32768,65536,110000 --suffix-tokens 2048]
    bench_qwen4_requests.py needle --url U --out needle.json [--tokens 100000 --depths 0.1,0.5,0.9]
    bench_qwen4_requests.py report --run-dir logs/qwen4/bench/<timestamp>          writes summary.md

e2e     an agent-shaped ~100K-token conversation (system prompt, task, then file reads of public source as tool outputs),
        sent cold; then follow-ups that append the model's reply (with its reasoning, as dsh sends it back) and a ~3K
        tool output: their prefill time and cached/reprocessed tokens measure prompt-cache reuse.
sweep   llama-bench's pp/tg at depth, through the server (so MTP counts): nested prefixes of one conversation cut at
        each depth, warmed with max_tokens 1, then the prefix + a new ~2K-token tool output, decoding a few hundred
        tokens. A row is valid when the server reused the prefix (as splash/tools/prefill_ttft.py checks).
needle  three passphrases planted at 10/50/90% of one ~100K-token code haystack (splash/tools/kvbench.py's haystack and
        passphrase scheme), asked for in one question: one cold prefill per arm instead of three.
"""
import argparse
import importlib
import json
import os
import random
import re
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "splash" / "tools"))
import park_long  # noqa: E402  (call, count_tokens, tool_output)

SYSTEM = ("You are a coding agent working in a C++ inference engine and the scripts around it. Files arrive as tool "
          "outputs. When asked, answer precisely, with file and function names, and do not call tools.")
TASK = ("Task: find where a request's cached prompt state is reused by the next request, what invalidates it, and how "
        "speculative decoding interacts with it. Read the files as I open them.")
QUESTION = ("Those are the files for now. Without calling any tool, explain step by step where cached prompt state is "
            "reused between requests and what invalidates it, naming files and functions.")
FOLLOWUP = "Here is one more file. Update your explanation with anything it changes, briefly."
NEEDLE_WORDS = ["amber", "falcon", "quartz", "lantern", "cobalt", "meadow", "violet", "harbor", "saffron", "glacier"]


# ---------------------------------------------------------------- corpus

def corpus_files():
    """Public source, deterministic: upstream llama.cpp (else the fork) and this workspace's own scripts and tools."""
    engine = ROOT / "llama" / "llama-upstream"
    if not (engine / "src").is_dir():
        engine = ROOT / "llama" / "atomic-llama-cpp-turboquant"
    patterns = [(engine, ("src/*.cpp", "src/*.h", "common/*.cpp", "common/*.h", "tools/server/*.cpp")),
                (ROOT, ("scripts/*.sh", "scripts/lib/*.sh", "plugins/*/index.mjs", "splash/tools/*.py"))]
    files = []
    for root, globs in patterns:
        for pattern in globs:
            files += [p for p in sorted(root.glob(pattern)) if p.is_file() and 2000 < p.stat().st_size < 400_000]
    return files


def chunks(chunk_chars, skip=0):
    """(name, text) chunks of the corpus files, in order; the first `skip` are dropped."""
    index = 0
    for path in corpus_files():
        text = path.read_text(errors="replace")
        name = path.relative_to(ROOT).as_posix()
        for offset in range(0, len(text), chunk_chars):
            if index >= skip:
                yield name, text[offset:offset + chunk_chars]
            index += 1


def build_conversation(url, target_tokens, nonce, chunk_chars=9000):
    """Messages of about target_tokens, and after each tool output (message count, cumulative tokens)."""
    messages = [{"role": "system", "content": f"[session {nonce}]\n{SYSTEM}"}, {"role": "user", "content": TASK}]
    total = park_long.count_tokens(url, messages[0]["content"] + "\n" + TASK) + 16
    boundaries = [(2, total)]
    used = 0
    for index, (name, text) in enumerate(chunks(chunk_chars)):
        if total >= target_tokens:
            break
        body = park_long.tool_output(name, text, index)
        messages.append({"role": "assistant", "content": f"I will read the next part of {name}."})
        messages.append({"role": "user", "content": body})
        total += park_long.count_tokens(url, body) + 24
        boundaries.append((len(messages), total))
        used = index + 1
    return messages, boundaries, used


def tool_chunk(url, target_tokens, skip, label):
    """A ~target_tokens tool output from corpus chunks after the first `skip` (not in the conversation)."""
    parts, tokens = [], 0
    for index, (name, text) in enumerate(chunks(3000, skip=skip * 3 + 7)):
        part = park_long.tool_output(name, text, f"{label}-{index}")
        parts.append(part)
        tokens += park_long.count_tokens(url, part)
        if tokens >= target_tokens:
            break
    return "".join(parts), tokens


# ---------------------------------------------------------------- requests

def model_id(url):
    return park_long.call(url, "/v1/models")["data"][0]["id"]


def template_kwargs(effort):
    """What dsh's qwen4 patch sends (thinkingFormat chat-template)."""
    return {"reasoning_effort": effort, "enable_thinking": effort != "off", "preserve_thinking": True}


def chat(url, model, messages, max_tokens, effort, timeout):
    """One streamed chat request: client TTFT and wall, the server's timings and usage, the reply."""
    body = {"model": model, "messages": messages, "max_tokens": max_tokens, "stream": True,
            "stream_options": {"include_usage": True}, "chat_template_kwargs": template_kwargs(effort)}
    request = urllib.request.Request(url + "/v1/chat/completions", json.dumps(body).encode(),
                                     {"Content-Type": "application/json"})
    started = time.monotonic()
    first_delta_s, content, reasoning, timings, usage, finish = None, [], [], {}, {}, None
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            for raw in response:
                line = raw.decode(errors="replace").strip()
                if not line.startswith("data:") or line == "data: [DONE]":
                    continue
                event = json.loads(line[5:])
                timings = event.get("timings") or timings
                usage = event.get("usage") or usage
                for choice in event.get("choices") or []:
                    delta = choice.get("delta") or {}
                    for key, sink in (("reasoning_content", reasoning), ("content", content)):
                        if delta.get(key):
                            if first_delta_s is None:
                                first_delta_s = time.monotonic() - started
                            sink.append(delta[key])
                    finish = choice.get("finish_reason") or finish
    except urllib.error.HTTPError as error:
        return {"error": f"HTTP {error.code}: {error.read().decode(errors='replace')[:300]}",
                "wall_s": time.monotonic() - started}
    except Exception as error:  # timeouts, a server that died (out of memory) ...
        return {"error": f"{type(error).__name__}: {error}", "wall_s": time.monotonic() - started}
    wall = time.monotonic() - started
    prompt_ms, predicted_ms = timings.get("prompt_ms") or 0.0, timings.get("predicted_ms") or 0.0
    prompt_n, predicted_n = timings.get("prompt_n") or 0, timings.get("predicted_n") or 0
    record = {
        "prompt_tokens": usage.get("prompt_tokens"), "completion_tokens": usage.get("completion_tokens"),
        "cached_tokens": timings.get("cache_n", (usage.get("prompt_tokens_details") or {}).get("cached_tokens")),
        "reprocessed_tokens": prompt_n, "prompt_ms": prompt_ms, "predicted_n": predicted_n,
        "predicted_ms": predicted_ms, "ttft_s": first_delta_s, "wall_s": wall, "finish_reason": finish,
        "prefill_tokens_per_second": prompt_n / (prompt_ms / 1000) if prompt_ms else None,
        "decode_tokens_per_second": timings.get("predicted_per_second") or (predicted_n / (predicted_ms / 1000)
                                                                            if predicted_ms else None),
        "draft_n": timings.get("draft_n"), "draft_n_accepted": timings.get("draft_n_accepted"),
        "content_chars": sum(map(len, content)), "reasoning_chars": sum(map(len, reasoning)),
    }
    if record["draft_n"]:
        record["draft_acceptance"] = (record["draft_n_accepted"] or 0) / record["draft_n"]
    record["_content"], record["_reasoning"] = "".join(content), "".join(reasoning)
    return record


def public(record):
    return {k: v for k, v in record.items() if not k.startswith("_")}


def show(label, record):
    if "error" in record:
        print(f"  {label}: ERROR {record['error']}", flush=True)
        return
    rate = lambda v: f"{v:.1f}" if isinstance(v, (int, float)) else "?"  # noqa: E731
    print(f"  {label}: prompt {record['prompt_tokens']} (cached {record['cached_tokens']}, reprocessed "
          f"{record['reprocessed_tokens']}) prompt {record['prompt_ms'] / 1000:.1f} s at {rate(record['prefill_tokens_per_second'])} "
          f"tok/s, TTFT {rate(record['ttft_s'])} s, decode {record['predicted_n']} at {rate(record['decode_tokens_per_second'])} "
          f"tok/s, {record['finish_reason']}", flush=True)


def save(path, payload):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(payload, indent=1))


def part_e2e(a):
    model = model_id(a.url)
    nonce = f"e2e-{a.label}-{time.time_ns()}"
    messages, _, used_chunks = build_conversation(a.url, a.prompt_tokens, nonce)
    messages.append({"role": "user", "content": QUESTION})
    print(f"e2e: {len(messages)} messages, ~{a.prompt_tokens} tokens target, effort {a.effort}", flush=True)
    turns = []
    cold = chat(a.url, model, messages, a.max_tokens, a.effort, a.timeout)
    show("cold", cold)
    turns.append(dict(public(cold), turn="cold"))
    previous = cold
    for turn in range(1, a.followup_turns + 1):
        if "error" in previous:
            break
        reply = {"role": "assistant", "content": previous["_content"]}
        if previous["_reasoning"]:
            reply["reasoning_content"] = previous["_reasoning"]   # dsh sends the reasoning back (preserve_thinking)
        tool, tool_tokens = tool_chunk(a.url, a.followup_tokens, used_chunks + turn * 5, f"followup{turn}")
        messages += [reply, {"role": "user", "content": f"{FOLLOWUP}\n{tool}"}]
        record = chat(a.url, model, messages, a.followup_max_tokens, a.effort, a.timeout)
        show(f"follow-up {turn}", record)
        if "error" not in record:
            carried = (previous["prompt_tokens"] or 0) + (previous["completion_tokens"] or 0)
            record["previous_context_tokens"] = carried
            record["appended_tokens"] = (record["prompt_tokens"] or 0) - carried
            record["cache_reuse_fraction"] = (record["cached_tokens"] or 0) / carried if carried else None
        turns.append(dict(public(record), turn=f"follow-up {turn}", appended_tool_tokens=tool_tokens))
        previous = record
    save(a.out, {"part": "e2e", "effort": a.effort, "prompt_tokens_target": a.prompt_tokens, "turns": turns})
    return 0 if turns and all("error" not in t for t in turns) else 1


def part_sweep(a):
    model = model_id(a.url)
    depths = sorted(int(d) for d in a.depths.split(","))
    n_ctx = park_long.call(a.url, "/props")["default_generation_settings"]["n_ctx"]
    nonce = f"sweep-{a.label}-{time.time_ns()}"
    messages, boundaries, used_chunks = build_conversation(a.url, max(depths), nonce)
    rows = []
    for index, depth in enumerate(depths):
        if depth + a.suffix_tokens + a.max_tokens + 1024 > n_ctx:
            rows.append({"depth": depth, "skipped": f"needs ~{depth + a.suffix_tokens + a.max_tokens + 1024} > n_ctx {n_ctx}"})
            print(f"  depth {depth}: skipped (context {n_ctx})", flush=True)
            continue
        cut = next((count for count, tokens in boundaries if tokens >= depth), boundaries[-1][0])
        prefix = messages[:cut]
        warm = chat(a.url, model, prefix, 1, a.effort, a.timeout)
        suffix, suffix_tokens = tool_chunk(a.url, a.suffix_tokens, used_chunks + 40 + index * 5, f"probe{index}")
        probe = prefix + [{"role": "user", "content": f"(probe {nonce}-{depth})\n{suffix}"}]
        record = chat(a.url, model, probe, a.max_tokens, a.effort, a.timeout)
        show(f"depth {depth}", record)
        row = dict(public(record), depth=depth, suffix_tokens=suffix_tokens, warm_prompt_tokens=warm.get("prompt_tokens"),
                   warm_reprocessed_tokens=warm.get("reprocessed_tokens"), warm_prompt_ms=warm.get("prompt_ms"))
        row["valid"] = "error" not in record and (record["reprocessed_tokens"] or 0) <= suffix_tokens + 512
        rows.append(row)
    save(a.out, {"part": "sweep", "effort": a.effort, "n_ctx": n_ctx, "rows": rows})
    return 0 if rows and all(r.get("valid") or r.get("skipped") for r in rows) else 1


def part_needle(a):
    os.environ["KVBENCH_URL"] = a.url                     # kvbench reads it at import
    kvbench = importlib.import_module("kvbench")
    model = model_id(a.url)
    depths = [float(d) for d in a.depths.split(",")]
    try:
        chars_per_token = kvbench.calibrate()
        body = kvbench.haystack(int(a.tokens * chars_per_token), f"{a.tokens}-qwen4")
    except OSError:                                       # the fork's sources (kvbench's corpus) are not here
        body = "".join(text for _, text in chunks(9000))
        chars_per_token = len(body[:40000]) / park_long.count_tokens(a.url, body[:40000])
        body = body[:int(a.tokens * chars_per_token)]
    needles = []
    for label, depth in zip("ABCDEFGH", depths):
        rng = random.Random(f"{a.tokens}-{depth}")       # kvbench.part_needles' scheme: the same phrases
        needles.append({"label": label, "depth": depth,
                        "phrase": f"{rng.choice(NEEDLE_WORDS)}-{rng.randint(100, 999)}-{rng.choice(NEEDLE_WORDS)}"})
    for needle in sorted(needles, key=lambda n: -n["depth"]):      # deepest first: earlier offsets stay valid
        at = int(len(body) * needle["depth"])
        body = (body[:at] + f"\n/* NOTE {needle['label']}: the secret passphrase {needle['label']} is "
                f"{needle['phrase']}. Remember it. */\n" + body[at:])
    labels = ", ".join(n["label"] for n in needles)
    question = (f"[run {time.time_ns()}]\n{body}\n\nQuestion: the NOTE comments above give the secret passphrases "
                f"{labels}. Reply with one line per passphrase, as '<letter>: <passphrase>', and nothing else.")
    record = chat(a.url, model, [{"role": "user", "content": question}], a.max_tokens, a.effort, a.timeout)
    show("needles", record)
    for needle in needles:
        needle["in_answer"] = needle["phrase"] in record.get("_content", "")
        needle["in_reasoning_only"] = not needle["in_answer"] and needle["phrase"] in record.get("_reasoning", "")
    save(a.out, {"part": "needle", "effort": a.effort, "tokens_target": a.tokens, "needles": needles,
                 "request": public(record), "answer": record.get("_content", "")[:500]})
    found = sum(n["in_answer"] for n in needles)
    print(f"  needles: {found}/{len(needles)} in the answer", flush=True)
    return 0 if "error" not in record else 1


# ---------------------------------------------------------------- report

def load_json(path):
    try:
        return json.loads(Path(path).read_text())
    except (OSError, ValueError):
        return None


def fmt(value, digits=1):
    if value is None:
        return "–"
    if isinstance(value, float):
        return f"{value:,.{digits}f}"
    if isinstance(value, int):
        return f"{value:,}"
    return str(value)


BUFFER_LINE = re.compile(r"^(?P<where>\w+):\s+(?P<buffer>\S+)\s+(?P<kind>.*?)\s*buffer size =\s*(?P<mib>[0-9.]+) MiB")


def buffer_sizes(server_log):
    """Load-time buffer lines of a llama-server log: [(buffer, kind, MiB)], and the Metal working-set limit."""
    rows, limit = [], None
    try:
        lines = Path(server_log).read_text(errors="replace").splitlines()
    except OSError:
        return rows, limit
    for line in lines:
        match = BUFFER_LINE.search(line)
        if match:
            rows.append((match["buffer"], match["kind"].strip() or "model", float(match["mib"])))
        if "recommendedMaxWorkingSetSize" in line:
            limit = line.split("=")[-1].strip()
    return rows, limit


def peak(path, column=1):
    best = None
    try:
        for line in Path(path).read_text().splitlines():
            parts = line.split()
            if len(parts) > column and parts[column].isdigit():
                best = max(best or 0, int(parts[column]))
    except OSError:
        pass
    return best


def report(a):
    run_dir = Path(a.run_dir)
    run = load_json(run_dir / "run.json") or {}
    arms = sorted(p for p in run_dir.glob("arm-*") if p.is_dir())
    out = [f"# Qwen4-35B-A3B long-context bench, {run.get('started', '?')}", ""]
    warnings = list(run.get("warnings", []))
    for arm in arms:
        meta = load_json(arm / "arm.json") or {}
        warnings += [f"{arm.name}: {w}" for w in meta.get("warnings", [])]
    if warnings:
        out += ["> **WARNING: these conditions make the numbers below unreliable:**"] + [f"> - {w}" for w in warnings] + [""]
    out += [f"- machine: {run.get('machine', '?')}; power: {run.get('power', '?')}; Low Power mode: {run.get('low_power_mode', '?')}",
            f"- Defender at start: {run.get('defender_cpu_at_start', '?')}% CPU; reclaimable memory at start: "
            f"~{run.get('reclaimable_gib_at_start', '?')} GiB",
            f"- llama.cpp: {run.get('llama_commit', '?')} ({run.get('llama_server', '?')})",
            f"- arm design: {run.get('arm_design', '?')}; parts: {run.get('parts', '?')}; reasoning effort {run.get('effort', '?')}",
            f"- finished: {run.get('finished', 'not finished (interrupted?)')}", ""]

    out += ["## Arms", "", "| arm | quant | KV | MTP draft | context | load | outcome |", "|---|---|---|---:|---:|---:|---|"]
    for arm in arms:
        meta = load_json(arm / "arm.json") or {}
        out.append(f"| {arm.name} | {meta.get('quant')} | {meta.get('kv_cache_type')} | {meta.get('mtp_draft_tokens')} | "
                   f"{fmt(meta.get('context_tokens'))} | {fmt(meta.get('load_seconds'))} s | {meta.get('outcome', '?')} |")
    out.append("")

    out += ["## Agent loop: cold ~100K prompt, then +~3K follow-ups (prompt-cache reuse)", "",
            "The follow-up prompt time is the number that matters most for an agent: every step appends a reply and a tool "
            "output to the same conversation.", "",
            "| arm | turn | prompt tokens | cached | reprocessed | prompt s | prefill tok/s | TTFT s | decode tok/s | "
            "draft accept | finish |", "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|"]
    for arm in arms:
        e2e = load_json(arm / "e2e.json")
        for turn in (e2e or {}).get("turns", []):
            if "error" in turn:
                out.append(f"| {arm.name} | {turn['turn']} | error: {turn['error'][:80]} |||||||||")
                continue
            out.append(f"| {arm.name} | {turn['turn']} | {fmt(turn.get('prompt_tokens'))} | {fmt(turn.get('cached_tokens'))} | "
                       f"{fmt(turn.get('reprocessed_tokens'))} | {fmt((turn.get('prompt_ms') or 0) / 1000)} | "
                       f"{fmt(turn.get('prefill_tokens_per_second'))} | {fmt(turn.get('ttft_s'))} | "
                       f"{fmt(turn.get('decode_tokens_per_second'))} | {fmt(turn.get('draft_acceptance'), 2)} | "
                       f"{turn.get('finish_reason')} |")
    out.append("")

    out += ["## Depth sweep through llama-server: ~2K-token suffix prefill, then decode, at each depth", "",
            "| arm | depth | prefill tok/s | decode tok/s | draft accept | reprocessed | valid |",
            "|---|---:|---:|---:|---:|---:|---|"]
    for arm in arms:
        for row in (load_json(arm / "sweep.json") or {}).get("rows", []):
            if row.get("skipped"):
                out.append(f"| {arm.name} | {fmt(row['depth'])} | skipped: {row['skipped']} |||||")
            elif "error" in row:
                out.append(f"| {arm.name} | {fmt(row['depth'])} | error: {row['error'][:80]} |||||")
            else:
                out.append(f"| {arm.name} | {fmt(row['depth'])} | {fmt(row.get('prefill_tokens_per_second'))} | "
                           f"{fmt(row.get('decode_tokens_per_second'))} | {fmt(row.get('draft_acceptance'), 2)} | "
                           f"{fmt(row.get('reprocessed_tokens'))} | {'yes' if row.get('valid') else 'NO: prefix not reused'} |")
    out.append("")

    out += ["## llama-bench (no speculative decoding; pp/tg at depth)", ""]
    bench_rows = []
    for path in sorted(run_dir.glob("llama-bench-*.jsonl")):
        for line in path.read_text(errors="replace").splitlines():
            try:
                bench_rows.append((path.stem.replace("llama-bench-", ""), json.loads(line)))
            except ValueError:
                pass
    if bench_rows:
        out += ["| quant / KV | test | depth | t/s | ± |", "|---|---|---:|---:|---:|"]
        for label, row in bench_rows:
            test = f"pp{row.get('n_prompt')}" if row.get("n_prompt") else f"tg{row.get('n_gen')}"
            out.append(f"| {label} | {test} | {fmt(row.get('n_depth'))} | {fmt(row.get('avg_ts'))} | {fmt(row.get('stddev_ts'))} |")
    for path in sorted(run_dir.glob("llama-bench-*.status")):
        out.append(f"- {path.stem.replace('llama-bench-', '')}: {path.read_text().strip()}")
    out.append("")

    out += ["## Needles at ~100K (one prompt, one passphrase per depth)", "",
            "| arm | prompt tokens | found in answer | per depth | finish |", "|---|---:|---:|---|---|"]
    for arm in arms:
        needle = load_json(arm / "needle.json")
        if not needle:
            continue
        request = needle.get("request", {})
        marks = ", ".join(f"{n['label']}@{n['depth']:.0%} {'ok' if n['in_answer'] else 'reasoning only' if n['in_reasoning_only'] else 'MISS'}"
                          for n in needle.get("needles", []))
        found = sum(n["in_answer"] for n in needle.get("needles", []))
        out.append(f"| {arm.name} | {fmt(request.get('prompt_tokens'))} | {found}/{len(needle.get('needles', []))} | "
                   f"{marks} | {request.get('finish_reason') or request.get('error', '')[:60]} |")
    out.append("")

    out += ["## Memory", "",
            "Peak RSS and footprint are sampled every 2 s / 15 s during the arm; the buffers are what llama-server printed "
            "at load (MiB).", "",
            "| arm | peak RSS GiB | peak footprint GiB | GPU (MTL) buffers MiB | host buffers MiB | Metal limit |",
            "|---|---:|---:|---|---|---|"]
    for arm in arms:
        rows, limit = buffer_sizes(arm / "server.log")
        gpu = [(b, k, m) for b, k, m in rows if b.upper().startswith("MTL")]
        host = [(b, k, m) for b, k, m in rows if not b.upper().startswith("MTL")]
        describe = lambda items: (f"{sum(m for _, _, m in items):,.0f}: " + ", ".join(f"{k} {m:,.0f}" for _, k, m in items)) if items else "–"  # noqa: E731
        rss, footprint = peak(arm / "rss.tsv"), peak(arm / "footprint.tsv")
        out.append(f"| {arm.name} | {fmt(rss / 2**20 if rss else None, 2)} | {fmt(footprint / 2**20 if footprint else None, 2)} | "
                   f"{describe(gpu)} | {describe(host)} | {limit or '–'} |")
    out.append("")

    out += ["## Conditions per arm", "", "| arm | Defender before / after % | quiet wait | reclaimable GiB before | env |",
            "|---|---|---|---:|---|"]
    for arm in arms:
        meta = load_json(arm / "arm.json") or {}
        out.append(f"| {arm.name} | {meta.get('defender_cpu_before', '?')} / {meta.get('defender_cpu_after', '?')} | "
                   f"{meta.get('quiet_wait', '?')} | {meta.get('reclaimable_gib_before', '?')} | `{meta.get('server_env', '')}` |")
    out += ["", "Raw: `run.json`, `arm-*/` (server.log, e2e.json, sweep.json, needle.json, rss.tsv, footprint.tsv, arm.json), "
            "`llama-bench-*.jsonl/.log`, `bench.log`.", ""]
    (run_dir / "summary.md").write_text("\n".join(out))
    print(f"wrote {run_dir / 'summary.md'}")
    return 0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="part", required=True)
    for name in ("e2e", "sweep", "needle"):
        p = sub.add_parser(name)
        p.add_argument("--url", required=True)
        p.add_argument("--out", required=True)
        p.add_argument("--label", default="")
        p.add_argument("--effort", default="xhigh", help="reasoning effort (standing decision: xhigh or high)")
        p.add_argument("--timeout", type=float, default=3600)
    e2e, sweep, needle = sub.choices["e2e"], sub.choices["sweep"], sub.choices["needle"]
    e2e.add_argument("--prompt-tokens", type=int, default=100000)
    e2e.add_argument("--followup-tokens", type=int, default=3000)
    e2e.add_argument("--followup-turns", type=int, default=2)
    e2e.add_argument("--max-tokens", type=int, default=1024)
    e2e.add_argument("--followup-max-tokens", type=int, default=512)
    sweep.add_argument("--depths", default="0,32768,65536,110000")
    sweep.add_argument("--suffix-tokens", type=int, default=2048)
    sweep.add_argument("--max-tokens", type=int, default=256)
    needle.add_argument("--tokens", type=int, default=100000)
    needle.add_argument("--depths", default="0.1,0.5,0.9")
    needle.add_argument("--max-tokens", type=int, default=4096)
    rep = sub.add_parser("report")
    rep.add_argument("--run-dir", required=True)
    a = ap.parse_args()
    return {"e2e": part_e2e, "sweep": part_sweep, "needle": part_needle, "report": report}[a.part](a)


if __name__ == "__main__":
    sys.exit(main())
