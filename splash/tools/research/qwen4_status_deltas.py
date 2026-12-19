"""Per-request cost breakdown of a Qwen4 bench run on Splash 1.7.x, from the /status snapshots the bench saves.

scripts/bench-qwen4-splash.sh writes status-<label>.json after every request. This diffs consecutive snapshots and
prints, per request: decode ms/cycle and tokens/cycle (compare these separately: tok/s at T=1.0 swings +-10%),
expert-store SSD reads per cycle and host-step pickup/work/resume per cycle, PLE stage time, prefill expert GB and
hit rate, and SSD cache writes. The first request has no previous snapshot unless --baseline names one (an A/B arm's
status-start.json also counts its short probes).

  export DEVELOPER_DIR=/Library/Developer/CommandLineTools
  python3 -I splash/tools/research/qwen4_status_deltas.py logs/qwen4/bench/<timestamp> [--baseline status.json]

Research probe from logs/qwen4/research-engine-levers-2026-12-06.md (uncommitted).
"""
import json
import sys
from pathlib import Path


def field(status, dotted_path):
    value = status
    for key in dotted_path.split('.'):
        value = value.get(key) if isinstance(value, dict) else None
    return value


class StatusDelta:
    def __init__(self, before, after):
        self.before, self.after = before, after

    def __getitem__(self, dotted_path):
        new_value, old_value = field(self.after, dotted_path), field(self.before, dotted_path)
        if isinstance(new_value, (int, float)) and isinstance(old_value, (int, float)):
            return new_value - old_value
        return new_value if isinstance(new_value, (int, float)) else 0


def per(numerator, denominator):
    return numerator / denominator if denominator else 0.0


def print_request(label, request, delta):
    print(f"=== {label}: prompt {request.get('prompt_tokens')} cached {request.get('cached_tokens')} "
          f"out {request.get('completion_tokens')} prefill {request.get('prefill_seconds')} s "
          f"decode {request.get('decode_seconds')} s")
    cycles = delta['scheduler.decode_batches']
    if cycles:
        drafted = delta['metrics.drafted_tokens']
        print(f"  decode: cycles {cycles}  ms/cycle {per(delta['metrics.decode_wall_ms'], cycles):.2f}  "
              f"tok/cycle {per(delta['metrics.decode_output_tokens'], cycles):.2f}  "
              f"drafted/cycle {per(drafted, cycles):.2f}  acceptance {per(delta['metrics.accepted_draft_tokens'], drafted):.2f}")
        routed, demand_reads = delta['streamed_experts.decode.routed'], delta['streamed_experts.decode.read']
        print(f"  experts/cycle: routed {per(routed, cycles):.0f}  SSD demand reads {per(demand_reads, cycles):.2f}  "
              f"read-ahead {per(delta['streamed_experts.decode.read_ahead'], cycles):.1f} "
              f"(useful {per(delta['streamed_experts.decode.prefetched'], cycles):.2f})  "
              f"MB {per(delta['streamed_experts.decode.read_bytes'], cycles) / 1e6:.1f}  hit {1 - per(demand_reads, routed):.4f}")
        host = 'streamed_experts.decode.host_steps'
        print(f"  host steps ms/cycle: pickup {per(delta[host + '.pickup_ms.total'], cycles):.2f}  "
              f"work {per(delta[host + '.work_ms.total'], cycles):.2f}  resume {per(delta[host + '.resume_ms.total'], cycles):.2f}  "
              f"PLE stage {per(delta['streamed_table.decode.stage_ms.total'], cycles):.2f}")
    prefill_tokens = delta['metrics.prefill_input_tokens']
    if prefill_tokens:
        prefill_seconds = delta['metrics.prefill_wall_ms'] / 1000
        routed, reads = delta['streamed_experts.prefill.routed'], delta['streamed_experts.prefill.read']
        read_gigabytes = delta['streamed_experts.prefill.read_bytes'] / 1e9
        host = 'streamed_experts.prefill.host_steps'
        print(f"  prefill: {prefill_tokens} tokens in {prefill_seconds:.1f} s (GPU {delta['model_timing.prefill.total_gpu_ms'] / 1000:.1f} s), "
              f"{delta['streamed_experts.prefill.loads']} loads; experts read {read_gigabytes:.1f} GB "
              f"({per(read_gigabytes, prefill_seconds):.2f} GB/s), hit {1 - per(reads, routed):.3f}")
        print(f"    host s: pickup {delta[host + '.pickup_ms.total'] / 1000:.2f}  work {delta[host + '.work_ms.total'] / 1000:.2f}  "
              f"resume {delta[host + '.resume_ms.total'] / 1000:.2f};  PLE rows {delta['streamed_table.prefill.requested_rows']} "
              f"read {delta['streamed_table.prefill.read_rows']} stage {delta['streamed_table.prefill.stage_ms.total'] / 1000:.2f} s")
    print(f"  disk GB: read {delta['disk.read_bytes'] / 1e9:.2f}  written {delta['disk.written_bytes'] / 1e9:.2f}  "
          f"spilled KV read {delta['disk.spilled_kv_read_bytes'] / 1e9:.2f};  KV block cache hits {delta['kv_spill.block_cache.hits']} "
          f"reads {delta['kv_spill.block_cache.read']}")


def main(arguments):
    bench_directory = Path(arguments[0])
    previous_status = None
    if '--baseline' in arguments:
        previous_status = json.loads(Path(arguments[arguments.index('--baseline') + 1]).read_text())
    requests = [json.loads(line) for line in (bench_directory / 'requests.jsonl').read_text().splitlines() if line.strip()]
    for request in requests:
        status_path = bench_directory / f"status-{request['label']}.json"
        if not status_path.exists():
            continue
        status = json.loads(status_path.read_text())
        if previous_status is not None:
            print_request(request['label'], request, StatusDelta(previous_status, status))
        previous_status = status


if __name__ == '__main__':
    main(sys.argv[1:])
