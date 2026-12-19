#!/usr/bin/env python3
"""Teacher-forced KL between Qwen4-35B-A3B KV formats, from Splash's teacher-logits tool (scripts/kl-qwen4-kv.sh).

  tokens   writes the token file teacher-logits reads (little-endian uint32 ids, no BOS, no chat template) and a
           manifest of its windows. The text is the accuracy harness's haystack (the Splash 1.7.7 release's own
           Python sources as "=== read_file NAME ===" blocks). Each window END:ROWS forces ROWS + 1 ids: the first
           ROWS - RECALL_ROWS are the haystack running on ("fresh": general drift), the rest a verbatim copy of a span
           from early in the context whose first ids occur nowhere else ("recall": long-range retrieval through the
           KV cache, after an unpredictable lead-in).
  compare  reads the OUTPUT-END.f32 logits of two or more arms (a KV format each, or a quant each since
           2026-12-08; the first is the reference) and reports, per window and pooled per segment, KL(reference ||
           arm) in nats, top-1 agreement and the NLL of the true ids with the paired standard error of its
           difference, plus the ratio of each arm's KL to the second arm's (turbo-int4 / int8 against bf16). Each
           pair gets a verdict line: which arm predicts the true text better, or equally well within 2 SE.
  model-root  prints the prepared model directory of one quant (--quant, default GSQ-RCO-IQ3_XXS).

Run with the Splash release's Python (numpy and tokenizers, no downloads): splash/splash-qwen4/.venv/bin/python -I.
"""
from __future__ import annotations

import argparse
import array
import bisect
import glob
import hashlib
import json
import math
import re
import sys
from pathlib import Path

SCRIPT_DIRECTORY = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIRECTORY))

import eval_qwen4_accuracy as accuracy_harness  # noqa: E402  (the haystack corpus and builder)

MODEL_FAMILY = "Qwen4-35B-A3B"
DEFAULT_QUANT = "GSQ-RCO-IQ3_XXS"    # ISTA's, the qwen4 profile's default since 2026-12-08 (config/stack.env QWEN4_QUANT)
MODEL_STORES = (SCRIPT_DIRECTORY.parents[1] / "splash" / "splash-qwen4" / "install" / "models",
                Path.home() / "Library" / "Application Support" / "Splash" / "models")
VERIFY_ROWS = 8                      # teacher-logits' ROWS must be a multiple of the draft's query rows
DEFAULT_ENDS = (32768, 65536, 98304, 126976)
DEFAULT_ROWS = 256
DEFAULT_RECALL_ROWS = 128
DEFAULT_RECALL_DEPTH = 0.10          # where in the context the copied block sits, as a fraction of the window
HAYSTACK_CHARACTERS_PER_TOKEN = 4.6  # generous: the raw tokenizer gives ~4.24 on this corpus
TRAILING_TOKENS = 64                 # ids past the last END (the tool needs id END itself)
HEADER_PATTERN = re.compile(r"^=== read_file (\S+) ===$", re.MULTILINE)
RECALL_LEAD_IN_TOKENS = 8            # the copy's first ids, which predict nothing until they match the earlier span
COMPARE_CHUNK_ROWS = 16
SEGMENTS = ("fresh", "recall", "all")


# ---------------------------------------------------------------------------------------------------------- tokens

def find_model_root(quant=DEFAULT_QUANT):
    """The prepared Qwen4 model directory (target GGUFs, draft, tokenizer) of one quant, as the qwen4-src/hybrid
    server loads it: the .resolved entry whose model.json names the family and whose target is MODEL-QUANT.gguf or
    MODEL-QUANT-0000K-of-0000N.gguf. The source tree's model store comes first, then the release's, and within a store
    the newest preparation. Until 2026-12-08 this took the first Qwen4 entry, which became the GSQ-RCO quant once
    that was prepared."""
    target_pattern = re.compile(rf"^{re.escape(MODEL_FAMILY)}-{re.escape(quant)}(-\d{{5}}-of-\d{{5}})?\.gguf$")
    for store in MODEL_STORES:
        candidates = []
        for model_json in glob.glob(str(store / ".resolved" / "*" / "model.json")):
            try:
                record = json.loads(Path(model_json).read_text())
            except (OSError, ValueError):
                continue
            if record.get("family") != MODEL_FAMILY or not (Path(model_json).parent / "tokenizer" / "tokenizer.json").is_file():
                continue
            targets = [name.split("/", 1)[1] for name in record.get("files", {}) if name.startswith("target/")]
            if any(target_pattern.match(target) for target in targets):
                candidates.append((Path(model_json).stat().st_mtime, Path(model_json).parent))
        if candidates:
            return max(candidates)[1]
    raise SystemExit(f"error: no prepared {MODEL_FAMILY} {quant} model in " + " or ".join(str(store) for store in MODEL_STORES)
                     + f"; start its server once (QWEN4_QUANT={quant} scripts/serve-splash.sh), which prepares it")


def header_token_positions(haystack, token_offsets):
    """(token index, file name) of each "=== read_file NAME ===" line: the token whose span holds its first
    character."""
    token_starts = [start for start, _end in token_offsets]
    return [(max(0, bisect.bisect_right(token_starts, match.start()) - 1), match.group(1))
            for match in HEADER_PATTERN.finditer(haystack)]


def validate_windows(ends, rows, recall_rows):
    if rows % VERIFY_ROWS or rows <= 0:
        raise SystemExit(f"error: --rows must be a positive multiple of {VERIFY_ROWS}")
    if not RECALL_LEAD_IN_TOKENS < recall_rows < rows:
        raise SystemExit(f"error: --recall-rows must be between {RECALL_LEAD_IN_TOKENS} and --rows")
    if any(end <= 2 * rows for end in ends):
        raise SystemExit("error: every END must be well above --rows")
    if len(set(ends)) != len(ends):
        raise SystemExit("error: the ENDs must differ")


def occurrence_count(packed_stream, pattern_ids):
    """How often pattern_ids occur in packed_stream (uint32 ids as bytes), aligned to whole ids."""
    pattern = array.array("I", pattern_ids).tobytes()
    count, position = 0, packed_stream.find(pattern)
    while position >= 0:
        count += position % 4 == 0
        position = packed_stream.find(pattern, position + 1)
    return count


def assemble_token_stream(natural_ids, headers, ends, rows, recall_rows, recall_depth):
    """The token stream and its windows. The natural haystack ids run on; for each END the ids at positions
    [END - RECALL_ROWS, END] are a verbatim copy of ids already in the context, starting nearest
    RECALL_DEPTH x (END - RECALL_ROWS): a span no earlier window copied or inserted, whose first
    RECALL_LEAD_IN_TOKENS ids occur nowhere else in the context, so that once the copy has shown them the rest of it
    is predictable from that one place."""
    ends = sorted(ends)
    validate_windows(ends, rows, recall_rows)
    copy_length = recall_rows + 1
    header_indices = [token_index for token_index, _name in headers]
    stream, stream_natural_index = [], []   # each stream id's natural index (for naming its file), None if copied
    natural_cursor = 0
    reserved_ranges = []                     # [start, end) stream ranges already copied from or inserted
    windows = []
    for end in ends:
        recall_start = end - recall_rows
        needed = recall_start - len(stream)
        if natural_cursor + needed > len(natural_ids):
            raise SystemExit("error: the haystack ran out of ids; lower the ENDs")
        stream.extend(natural_ids[natural_cursor:natural_cursor + needed])
        stream_natural_index.extend(range(natural_cursor, natural_cursor + needed))
        natural_cursor += needed
        packed_stream = array.array("I", stream).tobytes()
        target = int(recall_depth * recall_start)
        source = None
        for distance in range(recall_start):
            for candidate in (target - distance, target + distance):
                if candidate < 0 or candidate + copy_length > recall_start:
                    continue
                if any(candidate < reserved_end and reserved_start < candidate + copy_length
                       for reserved_start, reserved_end in reserved_ranges):
                    continue
                if occurrence_count(packed_stream, stream[candidate:candidate + RECALL_LEAD_IN_TOKENS]) == 1:
                    source = candidate
                    break
            if source is not None:
                break
        if source is None:
            raise SystemExit(f"error: no span of {copy_length} ids with a unique start before {end} to copy")
        natural_index = stream_natural_index[source]
        header_number = bisect.bisect_right(header_indices, natural_index) - 1 if natural_index is not None else -1
        reserved_ranges += [(source, source + copy_length), (recall_start, recall_start + copy_length)]
        stream.extend(stream[source:source + copy_length])
        stream_natural_index.extend([None] * copy_length)
        windows.append({
            "end": end,
            "rows": rows,
            "recall_start": recall_start,
            "recall_lead_in_tokens": RECALL_LEAD_IN_TOKENS,
            "source_file": headers[header_number][1] if header_number >= 0 else "",
            "source_position": source,
            "source_depth": round(source / end, 4),
        })
    trailing_needed = ends[-1] + TRAILING_TOKENS - len(stream)
    if trailing_needed > 0:
        if natural_cursor + trailing_needed > len(natural_ids):
            raise SystemExit("error: the haystack ran out of ids; lower the ENDs")
        stream.extend(natural_ids[natural_cursor:natural_cursor + trailing_needed])
    return stream, windows


def command_tokens(arguments):
    from tokenizers import Tokenizer  # the release Python's; imported here so compare and the tests need none

    ends = [int(value) for value in arguments.ends.split(",") if value.strip()]
    validate_windows(ends, arguments.rows, arguments.recall_rows)
    tokenizer_file = Path(arguments.tokenizer) if arguments.tokenizer else find_model_root() / "tokenizer" / "tokenizer.json"
    tokenizer = Tokenizer.from_file(str(tokenizer_file))
    corpus = (accuracy_harness.load_haystack_corpus(Path(arguments.haystack_root)) if arguments.haystack_root
              else accuracy_harness.load_haystack_corpus())
    character_budget = int((max(ends) + 2 * TRAILING_TOKENS + 4096) * HAYSTACK_CHARACTERS_PER_TOKEN)
    haystack = accuracy_harness.build_haystack(corpus, character_budget, 0)
    encoding = tokenizer.encode(haystack, add_special_tokens=False)
    headers = header_token_positions(haystack, encoding.offsets)
    stream, windows = assemble_token_stream(list(encoding.ids), headers, ends, arguments.rows,
                                            arguments.recall_rows, arguments.recall_depth)
    output_directory = Path(arguments.output_dir)
    output_directory.mkdir(parents=True, exist_ok=True)
    token_array = array.array("I", stream)
    if sys.byteorder != "little":
        token_array.byteswap()
    tokens_path = output_directory / "tokens.u32"
    tokens_path.write_bytes(token_array.tobytes())
    manifest = {
        "tokens": str(tokens_path),
        "tokens_sha256": hashlib.sha256(tokens_path.read_bytes()).hexdigest(),
        "token_count": len(stream),
        "tokenizer": str(tokenizer_file),
        "haystack_characters_per_token": round(len(haystack) / max(1, len(encoding.ids)), 3),
        "rows": arguments.rows,
        "recall_rows": arguments.recall_rows,
        "recall_depth": arguments.recall_depth,
        "windows": windows,
        "window_arguments": " ".join(f"--window {window['end']}:{arguments.rows}" for window in windows),
    }
    manifest_path = output_directory / "windows.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    print(manifest_path)
    return 0


# --------------------------------------------------------------------------------------------------------- compare

def read_token_ids(tokens_path):
    token_array = array.array("I")
    token_array.frombytes(Path(tokens_path).read_bytes())
    if sys.byteorder != "little":
        token_array.byteswap()
    return token_array


def row_segment(window, predicted_index):
    """fresh: an id of the haystack running on; lead-in: the copy's first ids, before they single out the span they
    copy; recall: the rest of the copy, which the context holds."""
    if predicted_index < window["recall_start"]:
        return "fresh"
    if predicted_index < window["recall_start"] + window["recall_lead_in_tokens"]:
        return "lead-in"
    return "recall"


def log_softmax_rows(numpy, logits):
    values = logits.astype(numpy.float64)
    maxima = values.max(axis=1, keepdims=True)
    shifted = values - maxima
    return shifted - numpy.log(numpy.exp(shifted).sum(axis=1, keepdims=True))


def logits_path(prefix, end):
    return Path(f"{prefix}-{end}.f32")


def map_window_logits(numpy, prefix, window, vocabulary=None):
    path = logits_path(prefix, window["end"])
    row_count = window["rows"] + 1
    size = path.stat().st_size
    if size % (4 * row_count):
        raise SystemExit(f"error: {path} is not {row_count} rows of fp32 logits")
    file_vocabulary = size // (4 * row_count)
    if vocabulary is not None and file_vocabulary != vocabulary:
        raise SystemExit(f"error: {path} has a vocabulary of {file_vocabulary}, not {vocabulary}")
    return numpy.memmap(path, dtype="<f4", mode="r", shape=(row_count, file_vocabulary)), file_vocabulary


def compare_window(numpy, reference_prefix, arm_prefix, window, token_ids):
    """Per-row records of one window: KL(reference || arm), both top-1 ids, both NLLs of the true id."""
    reference_logits, vocabulary = map_window_logits(numpy, reference_prefix, window)
    arm_logits, _ = map_window_logits(numpy, arm_prefix, window, vocabulary)
    first_predicted = window["end"] - window["rows"]
    records = []
    for chunk_start in range(0, window["rows"] + 1, COMPARE_CHUNK_ROWS):
        chunk_end = min(window["rows"] + 1, chunk_start + COMPARE_CHUNK_ROWS)
        reference_chunk = numpy.asarray(reference_logits[chunk_start:chunk_end])
        arm_chunk = numpy.asarray(arm_logits[chunk_start:chunk_end])
        nonfinite_rows = int((~numpy.isfinite(reference_chunk).all(axis=1)).sum()
                             + (~numpy.isfinite(arm_chunk).all(axis=1)).sum())
        reference_log_probabilities = log_softmax_rows(numpy, reference_chunk)
        arm_log_probabilities = log_softmax_rows(numpy, arm_chunk)
        kl_per_row = (numpy.exp(reference_log_probabilities)
                      * (reference_log_probabilities - arm_log_probabilities)).sum(axis=1)
        reference_top1 = reference_chunk.argmax(axis=1)
        arm_top1 = arm_chunk.argmax(axis=1)
        for offset in range(chunk_end - chunk_start):
            row = chunk_start + offset
            predicted_index = first_predicted + row
            true_id = int(token_ids[predicted_index])
            records.append({
                "row": row,
                "segment": row_segment(window, predicted_index),
                "kl": max(0.0, float(kl_per_row[offset])),
                "top1_agrees": bool(reference_top1[offset] == arm_top1[offset]),
                "reference_nll": float(-reference_log_probabilities[offset, true_id]),
                "arm_nll": float(-arm_log_probabilities[offset, true_id]),
                "reference_top1_true": bool(reference_top1[offset] == true_id),
                "arm_top1_true": bool(arm_top1[offset] == true_id),
            })
        if nonfinite_rows:
            records[-1]["nonfinite_rows_in_chunk"] = nonfinite_rows
    return records


def percentile(sorted_values, fraction):
    if not sorted_values:
        return float("nan")
    position = fraction * (len(sorted_values) - 1)
    lower = math.floor(position)
    upper = min(len(sorted_values) - 1, lower + 1)
    return sorted_values[lower] + (sorted_values[upper] - sorted_values[lower]) * (position - lower)


def aggregate(records):
    if not records:
        return {"rows": 0}
    kls = sorted(record["kl"] for record in records)
    count = len(records)
    reference_nll = sum(record["reference_nll"] for record in records) / count
    arm_nll = sum(record["arm_nll"] for record in records) / count
    # The paired standard error of the mean NLL difference: both arms predict the same ids, so the per-row
    # differences carry the comparison. Neighbouring rows are correlated, so the true uncertainty is somewhat wider.
    nll_differences = [record["arm_nll"] - record["reference_nll"] for record in records]
    difference_variance = (sum((difference - (arm_nll - reference_nll)) ** 2 for difference in nll_differences)
                           / (count - 1)) if count > 1 else 0.0
    return {
        "rows": count,
        "kl_mean": sum(kls) / count,
        "kl_median": percentile(kls, 0.5),
        "kl_p95": percentile(kls, 0.95),
        "kl_max": kls[-1],
        "top1_agreement": sum(record["top1_agrees"] for record in records) / count,
        "reference_nll": reference_nll,
        "arm_nll": arm_nll,
        "nll_delta": arm_nll - reference_nll,
        "nll_delta_standard_error": math.sqrt(difference_variance / count),
        "reference_top1_true": sum(record["reference_top1_true"] for record in records) / count,
        "arm_top1_true": sum(record["arm_top1_true"] for record in records) / count,
        "nonfinite_rows": sum(record.get("nonfinite_rows_in_chunk", 0) for record in records),
    }


def segment_records(records, segment):
    return records if segment == "all" else [record for record in records if record["segment"] == segment]


def parse_arm(text):
    name, separator, prefix = text.partition("=")
    if not separator or not name or not prefix:
        raise argparse.ArgumentTypeError("--arm takes NAME=OUTPUT_PREFIX")
    return name, prefix


def format_number(value, digits=4):
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return "–"
    return f"{value:.{digits}f}"


def format_kl(value):
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return "–"
    return f"{value:.2e}"


def render_comparison(manifest, arms, pair_results, ratios):
    lines = ["# Qwen4: teacher-forced KL and NLL between arms (KV formats or quants)", ""]
    lines.append(f"Tokens: `{manifest['tokens']}` ({manifest['token_count']} ids, sha256 "
                 f"{manifest['tokens_sha256'][:12]}), rows per window {manifest['rows']} "
                 f"(the last {manifest['recall_rows']} + 1 a copy of an earlier span).")
    lines.append("Arms: " + ", ".join(f"`{name}` = `{prefix}-END.f32`" for name, prefix in arms) + ".")
    lines.append("")
    lines.append("KL(reference || arm) in nats per position; fresh = the haystack running on, recall = the body of a "
                 "span copied from early in the context (its lead-in rows count only in `all`).")
    lines.append("NLL = the negative log likelihood of the true next id, lower is better; ΔNLL = arm − reference, "
                 "± two paired standard errors.")
    lines.append("")
    for (reference_name, arm_name), result in pair_results.items():
        lines.append(f"## {arm_name} against {reference_name}")
        lines.append("")
        pooled_all = result["pooled"]["all"]
        if pooled_all.get("rows"):
            delta, margin = pooled_all["nll_delta"], 2 * pooled_all["nll_delta_standard_error"]
            if abs(delta) <= margin:
                lines.append(f"**Verdict:** `{arm_name}` and `{reference_name}` predict the true text equally well within "
                             f"two standard errors: ΔNLL {delta:+.4f} ± {margin:.4f} nats per token.")
            else:
                better = arm_name if delta < 0 else reference_name
                lines.append(f"**Verdict:** `{better}` predicts the true text better: ΔNLL {delta:+.4f} ± {margin:.4f} "
                             f"nats per token ({arm_name} − {reference_name}), perplexity ×{math.exp(delta):.4f}.")
            lines.append("")
        lines.append("| window | segment | rows | KL mean | KL median | KL p95 | KL max | top-1 agree | "
                     f"NLL {reference_name} | NLL {arm_name} | ΔNLL | top-1 true {reference_name} / {arm_name} |")
        lines.append("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        for window_label, segments in result.items():
            for segment in SEGMENTS:
                summary = segments.get(segment, {"rows": 0})
                if not summary["rows"]:
                    continue
                label = f"**{window_label}**" if window_label == "pooled" else window_label
                lines.append(
                    f"| {label} | {segment} | {summary['rows']} | {format_kl(summary['kl_mean'])} | "
                    f"{format_kl(summary['kl_median'])} | {format_kl(summary['kl_p95'])} | "
                    f"{format_kl(summary['kl_max'])} | {100 * summary['top1_agreement']:.1f}% | "
                    f"{format_number(summary['reference_nll'])} | {format_number(summary['arm_nll'])} | "
                    f"{summary['nll_delta']:+.4f} ± {2 * summary['nll_delta_standard_error']:.4f} | "
                    f"{100 * summary['reference_top1_true']:.1f}% / "
                    f"{100 * summary['arm_top1_true']:.1f}% |")
                if summary.get("nonfinite_rows"):
                    lines.append(f"| | ⚠ {summary['nonfinite_rows']} rows with non-finite logits | | | | | | | | | | |")
        lines.append("")
    if ratios:
        lines.append("## KL ratios (pooled mean KL against the reference)")
        lines.append("")
        lines.append("| arm / baseline | fresh | recall | all |")
        lines.append("|---|---:|---:|---:|")
        for label, by_segment in ratios.items():
            lines.append(f"| {label} | " + " | ".join(format_number(by_segment.get(segment), 2)
                                                     for segment in SEGMENTS) + " |")
        lines.append("")
        lines.append("The upstream measurement quoted for Qwen3.8-Flash-Next put 4-bit rotated KV at ~2.7× int8's KL.")
        lines.append("")
    return "\n".join(lines)


def command_compare(arguments):
    import numpy

    manifest = json.loads(Path(arguments.manifest).read_text())
    token_ids = read_token_ids(manifest["tokens"])
    arms = arguments.arm
    if len(arms) < 2:
        raise SystemExit("error: compare takes two or more --arm NAME=OUTPUT_PREFIX, the first the reference")
    pairs = [(arms[0], arm) for arm in arms[1:]]
    if arguments.all_pairs:
        pairs += [(arms[first], arms[second]) for first in range(1, len(arms)) for second in range(first + 1, len(arms))]
    pair_results = {}
    for (reference_name, reference_prefix), (arm_name, arm_prefix) in pairs:
        pooled = []
        result = {}
        for window in manifest["windows"]:
            records = compare_window(numpy, reference_prefix, arm_prefix, window, token_ids)
            pooled.extend(records)
            depth = window.get("source_depth")
            result[f"{window['end']}" + (f" (copy from {depth:.0%})" if depth is not None else "")] = {
                segment: aggregate(segment_records(records, segment)) for segment in SEGMENTS}
        result["pooled"] = {segment: aggregate(segment_records(pooled, segment)) for segment in SEGMENTS}
        pair_results[(reference_name, arm_name)] = result
    ratios = {}
    reference_name = arms[0][0]
    if len(arms) >= 3:
        baseline_name = arms[1][0]
        baseline = pair_results[(reference_name, baseline_name)]["pooled"]
        for arm_name, _prefix in arms[2:]:
            pooled = pair_results[(reference_name, arm_name)]["pooled"]
            ratios[f"{arm_name} / {baseline_name}"] = {
                segment: (pooled[segment]["kl_mean"] / baseline[segment]["kl_mean"]
                          if baseline[segment].get("rows") and baseline[segment]["kl_mean"] > 0 else None)
                for segment in SEGMENTS}
    output_directory = Path(arguments.output_dir)
    output_directory.mkdir(parents=True, exist_ok=True)
    (output_directory / "kl.json").write_text(json.dumps({
        "manifest": arguments.manifest,
        "arms": [{"name": name, "prefix": prefix} for name, prefix in arms],
        "pairs": {f"{reference} -> {arm}": result for (reference, arm), result in pair_results.items()},
        "ratios": ratios,
    }, indent=2) + "\n")
    summary_path = output_directory / "kl-summary.md"
    summary_path.write_text(render_comparison(manifest, arms, pair_results, ratios) + "\n")
    print(summary_path)
    return 0


def parse_arguments(argv):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    tokens = commands.add_parser("tokens", help="write tokens.u32 and windows.json")
    tokens.add_argument("--output-dir", required=True)
    tokens.add_argument("--ends", default=",".join(str(end) for end in DEFAULT_ENDS))
    tokens.add_argument("--rows", type=int, default=DEFAULT_ROWS)
    tokens.add_argument("--recall-rows", type=int, default=DEFAULT_RECALL_ROWS)
    tokens.add_argument("--recall-depth", type=float, default=DEFAULT_RECALL_DEPTH)
    tokens.add_argument("--tokenizer", help="tokenizer.json (default: the prepared Qwen4 model's)")
    tokens.add_argument("--haystack-root", help=argparse.SUPPRESS)
    model_root = commands.add_parser("model-root", help="print the prepared Qwen4 model directory teacher-logits loads")
    model_root.add_argument("--quant", default=DEFAULT_QUANT,
                            help=f"its QWEN4_QUANT (default {DEFAULT_QUANT}; UD-IQ3_XXS for Unsloth's)")
    compare = commands.add_parser("compare", help="KL of each arm against the first")
    compare.add_argument("--manifest", required=True)
    compare.add_argument("--arm", action="append", type=parse_arm, default=[], required=True,
                         help="NAME=OUTPUT_PREFIX (teacher-logits' OUTPUT); the first is the reference")
    compare.add_argument("--all-pairs", action="store_true", help="also compare the later arms with each other")
    compare.add_argument("--output-dir", required=True)
    return parser.parse_args(argv)


def main(argv=None):
    arguments = parse_arguments(sys.argv[1:] if argv is None else argv)
    if arguments.command == "tokens":
        return command_tokens(arguments)
    if arguments.command == "model-root":
        print(find_model_root(arguments.quant))
        return 0
    return command_compare(arguments)


if __name__ == "__main__":
    sys.exit(main())
