"""Decode and prefill per request from scripts/bench-qwen4-splash.sh runs, split so that A/Bs can be judged fairly.

tok/s alone mixes two things: how fast one decode cycle runs (ms/cycle: engine, memory, KV format) and how many tokens
each cycle yields (tok/cycle: draft acceptance, which varies with sampled content). Compare engines by ms/cycle; read
tok/cycle as noise unless it moves consistently across many requests.

  python3 -I splash/tools/research/qwen4_cycle_table.py logs/qwen4/bench/<run> [more runs ...] [--labels A,B,...]
"""
import argparse
import ast
import json
from pathlib import Path


def read_requests(run_directory):
    for line in (Path(run_directory) / "requests.jsonl").read_text().splitlines():
        record = json.loads(line)
        timings = record.get("timings", {})
        if isinstance(timings, str):
            timings = ast.literal_eval(timings)
        yield record, timings


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("runs", nargs="+", help="bench run directories (each has requests.jsonl)")
    parser.add_argument("--labels", help="comma-separated names for the runs, in order")
    arguments = parser.parse_args()
    labels = arguments.labels.split(",") if arguments.labels else [Path(run).name for run in arguments.runs]
    print(f"{'run':16s} {'request':16s} {'prompt':>8s} {'cached':>8s} {'prefill s':>9s} {'out':>4s} "
          f"{'decode tok/s':>12s} {'accept':>6s} {'ms/cycle':>8s} {'tok/cycle':>9s}")
    for label, run in zip(labels, arguments.runs):
        for record, timings in read_requests(run):
            output_tokens = record.get("completion_tokens", 0)
            decode_milliseconds = record.get("decode_seconds", 0) * 1000
            accepted, drafted = timings.get("draft_n_accepted", 0), timings.get("draft_n", 0)
            cycles = output_tokens - accepted
            decode_rate = output_tokens / decode_milliseconds * 1000 if decode_milliseconds else 0
            milliseconds_per_cycle = decode_milliseconds / cycles if cycles > 0 else 0
            tokens_per_cycle = output_tokens / cycles if cycles > 0 else 0
            acceptance = accepted / drafted if drafted else 0
            print(f"{label[:16]:16s} {record.get('label', '?')[:16]:16s} {record.get('prompt_tokens', 0):8,d} "
                  f"{record.get('cached_tokens', 0):8,d} {record.get('prefill_seconds', 0):9.1f} {output_tokens:4d} "
                  f"{decode_rate:12.1f} {acceptance:6.1%} {milliseconds_per_cycle:8.1f} {tokens_per_cycle:9.2f}")


if __name__ == "__main__":
    main()
