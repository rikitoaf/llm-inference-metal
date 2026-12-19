#!/usr/bin/env python3
"""Kill experiment K2 of logs/qwen4/research-triattention.md, CPU part: does TriAttention's query-center prior keep
Qwen3.8-27B's attention mass at long context, on our real activations?

    triattention_27b_analysis.py --capture RUN/capture.bin --gguf TARGET.gguf --out RUN [--layers 2,30,62]
                                 [--rows 256] [--budgets 2048,4096,8192,16384] [--query-layout per-head|halves]

Input: a SPLASH_CAPTURE_DUMP of one long prefill (layer L's output rows = the input of attention layer L + 1).
For each captured layer the script rebuilds that attention layer's pre-RoPE queries and keys from the GGUF:
attn_norm -> attn_q / attn_k -> per-head q_norm / k_norm (24 query heads of 256, 4 KV heads, RoPE on 64 dims, pairs
(i, i + 32), theta 1e7). Then:
  1. concentration: R = ||E x|| / E||x|| per head (whole head, rotary 64 dims, position-free 192 dims) and per band;
  2. logit structure: the share of the variance over keys of q.k that the rotary and the position-free dims carry;
  3. attention-mass recall for the last --rows prompt rows: the share of each query head's exact softmax mass kept
     by B tokens (a 128-token recent window included) under
       tri       TriAttention as published (paper Eq. 6/8/10/11, geometric offsets to 2^16, z-score, max per KV head),
                 centers calibrated on the first half of the prompt;
       tri_nope  tri plus a zero-frequency term for the 192 position-free dims (E[q_nope].k + its resultant term);
       recency   64 sink tokens + the most recent tokens;
       quest     per-query page bounds (32-token pages, min/max keys), max over the KV head's query heads;
       oracle    the per-KV-head optimum (top-B by the group's summed softmax mass): an upper bound.
Kill rule (printed): TriAttention (best of tri / tri_nope) is dead for the 27B if at B = 16K more than 5% of
(row, head) pairs keep < 99% of their mass, or if at B = 8K it does not beat recency by >= 2 points of mean mass.
It is dominated if quest beats it at every budget.

Needs numpy (splash/splash-src/.venv/bin/python has it). CPU only; about 2-4 GB of RAM for a 64K prompt.
"""
import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

TOOLS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TOOLS / "dspine"))
from dspine_reference import read_capture  # noqa: E402
from gguf_tensors import GgufFile  # noqa: E402

HIDDEN = 5120
QUERY_HEADS = 24
KV_HEADS = 4
GROUP = QUERY_HEADS // KV_HEADS
HEAD_DIM = 256
ROTARY_PAIRS = 32
ROTARY_DIMS = 2 * ROTARY_PAIRS
ROPE_THETA = 1e7
RMS_EPSILON = 1e-6
WINDOW_TOKENS = 128
SINK_TOKENS = 64
PAGE_TOKENS = 32
CHUNK_TOKENS = 4096
INVERSE_FREQUENCIES = ROPE_THETA ** (-np.arange(ROTARY_PAIRS, dtype=np.float64) * 2 / ROTARY_DIMS)
OFFSETS = 2.0 ** np.arange(17)   # 1, 2, 4, ..., 65536 (paper Eq. 11)


def bf16_rows_to_f32(rows_u16):
    return (rows_u16.astype(np.uint32) << 16).view(np.float32)


def gguf_vector(gguf, name):
    dims, kind, offset = gguf.info(name)
    assert kind == "F32", (name, kind)
    count = int(np.prod(dims))
    values = np.frombuffer(gguf.map, dtype="<f4", count=count, offset=gguf.data_start + offset).astype(np.float32)
    return values


def norm_weight(gguf, name):
    """A Qwen3.5-family norm weight as a multiplier: GGUF conversions store 1 + w; a mean below 0.5 means raw w."""
    weight = gguf_vector(gguf, name)
    return (weight + 1.0) if weight.mean() < 0.5 else weight


def rms_normalize(values, weight):
    return values / np.sqrt(np.mean(values * values, axis=-1, keepdims=True) + RMS_EPSILON) * weight


def rotate(values, positions):
    """RoPE on the first 64 dims, pairs (i, i + 32) (Splash's target_rope_pair / block_indexer.metal:71-80)."""
    angles = positions[:, None].astype(np.float64) * INVERSE_FREQUENCIES[None, :]
    cosine = np.cos(angles).astype(np.float32)[:, None, :]
    sine = np.sin(angles).astype(np.float32)[:, None, :]
    rotated = values.copy()
    first, second = values[..., :ROTARY_PAIRS], values[..., ROTARY_PAIRS:ROTARY_DIMS]
    rotated[..., :ROTARY_PAIRS] = first * cosine - second * sine
    rotated[..., ROTARY_PAIRS:ROTARY_DIMS] = second * cosine + first * sine
    return rotated


def project_layer(gguf, attention_layer, hidden_rows, query_layout):
    """Pre-RoPE queries [T, 24, 256] (float16) and keys [T, 4, 256] (float32) of one attention layer."""
    prefix = f"blk.{attention_layer}."
    input_norm = norm_weight(gguf, prefix + "attn_norm.weight")
    query_norm = norm_weight(gguf, prefix + "attn_q_norm.weight")
    key_norm = norm_weight(gguf, prefix + "attn_k_norm.weight")
    query_weight = gguf.rows(prefix + "attn_q.weight", 0, gguf.info(prefix + "attn_q.weight")[0][1])
    key_weight = gguf.rows(prefix + "attn_k.weight", 0, gguf.info(prefix + "attn_k.weight")[0][1])
    tokens = hidden_rows.shape[0]
    queries = np.empty((tokens, QUERY_HEADS, HEAD_DIM), dtype=np.float16)
    keys = np.empty((tokens, KV_HEADS, HEAD_DIM), dtype=np.float32)
    print(f"  layer {attention_layer}: norm means attn {input_norm.mean():.3f} q {query_norm.mean():.3f} "
          f"k {key_norm.mean():.3f}; attn_q {query_weight.shape}, attn_k {key_weight.shape}", flush=True)
    for start in range(0, tokens, CHUNK_TOKENS):
        end = min(tokens, start + CHUNK_TOKENS)
        normalized = rms_normalize(bf16_rows_to_f32(hidden_rows[start:end]), input_norm)
        query_full = normalized @ query_weight.T
        if query_layout == "per-head":   # llama.cpp qwen3next/qwen35: each head's 256 query values, then its 256 gate
            query = query_full.reshape(end - start, QUERY_HEADS, 2 * HEAD_DIM)[:, :, :HEAD_DIM]
        else:
            query = query_full[:, :QUERY_HEADS * HEAD_DIM].reshape(end - start, QUERY_HEADS, HEAD_DIM)
        queries[start:end] = rms_normalize(query, query_norm).astype(np.float16)
        keys[start:end] = rms_normalize((normalized @ key_weight.T).reshape(end - start, KV_HEADS, HEAD_DIM), key_norm)
    return queries, keys


def resultant(values):
    """||E x|| / E||x|| over axis 0, for each head; values [T, heads, dims]."""
    values = values.astype(np.float32)
    mean_vector = values.mean(axis=0, dtype=np.float64)
    mean_norm = np.linalg.norm(values, axis=-1).mean(axis=0, dtype=np.float64)
    return np.linalg.norm(mean_vector, axis=-1) / np.maximum(mean_norm, 1e-12)


def band_complex(values):
    values = values.astype(np.float32)
    return values[..., :ROTARY_PAIRS] + 1j * values[..., ROTARY_PAIRS:ROTARY_DIMS]


def concentration(queries, keys):
    def summary(values):
        whole, rotary, free = resultant(values), resultant(values[..., :ROTARY_DIMS]), resultant(values[..., ROTARY_DIMS:])
        bands = band_complex(values)
        band_r = np.abs(bands.mean(axis=0)) / np.maximum(np.abs(bands).mean(axis=0), 1e-12)   # [heads, 32]
        return {"R_whole_median": float(np.median(whole)), "R_whole_p10": float(np.percentile(whole, 10)),
                "R_whole_share_above_0.95": float(np.mean(whole > 0.95)), "R_rotary_median": float(np.median(rotary)),
                "R_position_free_median": float(np.median(free)),
                "R_band_median_by_band": [round(float(v), 3) for v in np.median(band_r, axis=0)]}
    sample = slice(0, None, max(1, queries.shape[0] // 16384))
    return {"queries": summary(queries[sample]), "keys": summary(keys[sample])}


def triattention_terms(queries, keys, calibration_tokens):
    """Per key and query head: the complex trig coefficients A [T, 24, 32] (S_trig = Re(A @ (W e^{i w p}))),
    S_norm [T, 24] and the zero-frequency position-free term S_free [T, 24]."""
    calibration = queries[:calibration_tokens]
    query_bands = band_complex(calibration)                           # [C, 24, 32]
    center_bands = query_bands.mean(axis=0)                           # E[q_f]
    mean_band_magnitude = np.abs(query_bands).mean(axis=0)            # E|q_f|
    free = calibration[..., ROTARY_DIMS:].astype(np.float32)
    center_free = free.mean(axis=0, dtype=np.float64).astype(np.float32)               # [24, 192]
    free_resultant_gap = np.linalg.norm(free, axis=-1).mean(axis=0) - np.linalg.norm(center_free, axis=-1)
    tokens = keys.shape[0]
    key_bands = band_complex(keys)                                    # [T, 4, 32]
    group_of_head = np.arange(QUERY_HEADS) // GROUP
    key_bands_by_head = key_bands[:, group_of_head, :]                # [T, 24, 32]
    positions = np.arange(tokens, dtype=np.float64)
    position_phase = np.exp(-1j * positions[:, None] * INVERSE_FREQUENCIES[None, :]).astype(np.complex64)
    coefficients = (center_bands[None] * np.conj(key_bands_by_head) * position_phase[:, None, :]).astype(np.complex64)
    norm_term = ((mean_band_magnitude - np.abs(center_bands))[None] * np.abs(key_bands_by_head)).sum(axis=-1)
    free_term = np.empty((tokens, QUERY_HEADS), dtype=np.float32)
    for head in range(QUERY_HEADS):   # per head, so no [T, 24, 192] copy of the keys
        key_free = keys[:, head // GROUP, ROTARY_DIMS:]
        free_term[:, head] = key_free @ center_free[head] + free_resultant_gap[head] * np.linalg.norm(key_free, axis=-1)
    offset_weights = np.exp(1j * OFFSETS[:, None] * INVERSE_FREQUENCIES[None, :]).mean(axis=0)   # W_f
    return coefficients, norm_term.astype(np.float32), free_term.astype(np.float32), offset_weights


def zscore_group_max(scores):
    """Paper Eq. 12-13: z-normalize per query head over the keys, then max over each KV head's query heads."""
    scores = (scores - scores.mean(axis=0)) / np.maximum(scores.std(axis=0), 1e-6)
    return scores.reshape(scores.shape[0], KV_HEADS, GROUP).max(axis=-1)          # [keys, 4]


def keep_mask_top(scores_per_group, budget, position):
    """[keys, 4] scores -> [keys, 4] mask: the 128-token window plus the top (budget - window) others."""
    keys = scores_per_group.shape[0]
    mask = np.zeros((keys, KV_HEADS), dtype=bool)
    window_start = max(0, position + 1 - WINDOW_TOKENS)
    mask[window_start:] = True
    rest = budget - (keys - window_start)
    if rest > 0 and window_start > 0:
        candidates = scores_per_group[:window_start]
        top = np.argpartition(-candidates, min(rest, window_start) - 1, axis=0)[:rest]
        for group in range(KV_HEADS):
            mask[top[:, group], group] = True
    return mask


def analyze_layer(queries, keys, rows, budgets):
    tokens = keys.shape[0]
    calibration_tokens = tokens // 2
    coefficients, norm_term, free_term, offset_weights = triattention_terms(queries, keys, calibration_tokens)
    rotated_keys = rotate(keys, np.arange(tokens))
    keys_by_group = np.ascontiguousarray(rotated_keys.transpose(1, 0, 2))             # [4, T, 256]
    page_count = math.ceil(tokens / PAGE_TOKENS)
    padded = np.full((page_count * PAGE_TOKENS, KV_HEADS, HEAD_DIM), np.nan, dtype=np.float32)
    padded[:tokens] = rotated_keys
    page_view = padded.reshape(page_count, PAGE_TOKENS, KV_HEADS, HEAD_DIM)
    page_min, page_max = np.nanmin(page_view, axis=1), np.nanmax(page_view, axis=1)     # [pages, 4, 256]
    policies = ("tri", "tri_nope", "recency", "quest", "oracle")
    kept = {(policy, budget): [] for policy in policies for budget in budgets}
    variance_rotary, variance_free = [], []
    row_positions = range(tokens - rows, tokens)
    for count, position in enumerate(row_positions):
        query = rotate(queries[position:position + 1].astype(np.float32), np.array([position]))[0]   # [24, 256]
        logits = np.empty((QUERY_HEADS, position + 1), dtype=np.float32)
        for group in range(KV_HEADS):
            history = keys_by_group[group, :position + 1]                               # [p+1, 256]
            group_query = query[group * GROUP:(group + 1) * GROUP]                      # [6, 256]
            rotary_part = history[:, :ROTARY_DIMS] @ group_query[:, :ROTARY_DIMS].T      # [p+1, 6]
            free_part = history[:, ROTARY_DIMS:] @ group_query[:, ROTARY_DIMS:].T
            total = rotary_part + free_part
            logits[group * GROUP:(group + 1) * GROUP] = total.T / math.sqrt(HEAD_DIM)
            total_variance = np.maximum(total.var(axis=0), 1e-12)
            variance_rotary.extend((rotary_part.var(axis=0) / total_variance).tolist())
            variance_free.extend((free_part.var(axis=0) / total_variance).tolist())
        probabilities = np.exp(logits - logits.max(axis=1, keepdims=True))
        probabilities /= probabilities.sum(axis=1, keepdims=True)
        rotation = (offset_weights * np.exp(1j * position * INVERSE_FREQUENCIES)).astype(np.complex64)
        trig = np.real(coefficients[:position + 1] @ rotation)                          # [p+1, 24]
        scores = {"tri": zscore_group_max(trig + norm_term[:position + 1]),
                  "tri_nope": zscore_group_max(trig + norm_term[:position + 1] + free_term[:position + 1])}
        recency_score = np.broadcast_to(np.arange(position + 1, dtype=np.float32)[:, None], (position + 1, KV_HEADS)).copy()
        recency_score[:SINK_TOKENS] = np.inf
        scores["recency"] = recency_score
        pages_here = math.ceil((position + 1) / PAGE_TOKENS)
        bound = np.empty((pages_here, KV_HEADS), dtype=np.float32)
        for group in range(KV_HEADS):
            group_query = query[group * GROUP:(group + 1) * GROUP]                      # [6, 256]
            positive, negative = np.maximum(group_query, 0), np.minimum(group_query, 0)
            bound[:, group] = (positive @ page_max[:pages_here, group].T + negative @ page_min[:pages_here, group].T).max(axis=0)
        scores["quest"] = np.repeat(bound, PAGE_TOKENS, axis=0)[:position + 1]
        group_mass = probabilities.reshape(KV_HEADS, GROUP, position + 1).sum(axis=1).T   # [p+1, 4]
        scores["oracle"] = group_mass
        for budget in budgets:
            for policy in policies:
                mask = keep_mask_top(scores[policy], budget, position)                  # [p+1, 4]
                head_mask = mask[:, np.arange(QUERY_HEADS) // GROUP].T                  # [24, p+1]
                kept[(policy, budget)].extend((probabilities * head_mask).sum(axis=1).tolist())
        if count % 32 == 0:
            print(f"    row {count + 1}/{rows} (position {position})", flush=True)
    result = {"tokens": tokens, "calibration_tokens": calibration_tokens,
              "variance_share_rotary_median": float(np.median(variance_rotary)),
              "variance_share_position_free_median": float(np.median(variance_free)), "recall": {}}
    for (policy, budget), values in kept.items():
        values = np.array(values)
        result["recall"][f"{policy}@{budget}"] = {"mean": float(values.mean()), "p5": float(np.percentile(values, 5)),
                                                  "share_below_0.99": float(np.mean(values < 0.99))}
    return result


def verdict(layer_results, budgets):
    def worst(policy, budget, field, pick=max):
        return pick(result["recall"][f"{policy}@{budget}"][field] for result in layer_results.values())
    lines = []
    big, mid = max(budgets), 8192 if 8192 in budgets else sorted(budgets)[len(budgets) // 2]
    best_variant = max(("tri", "tri_nope"), key=lambda p: np.mean([r["recall"][f"{p}@{mid}"]["mean"] for r in layer_results.values()]))
    below = worst(best_variant, big, "share_below_0.99")
    gap = min(r["recall"][f"{best_variant}@{mid}"]["mean"] - r["recall"][f"recency@{mid}"]["mean"] for r in layer_results.values())
    dominated = all(np.mean([r["recall"][f"quest@{b}"]["mean"] for r in layer_results.values()]) >=
                    np.mean([r["recall"][f"{best_variant}@{b}"]["mean"] for r in layer_results.values()]) for b in budgets)
    lines.append(f"best TriAttention variant: {best_variant}; at B={big} worst layer has {100 * below:.1f}% of (row, head) "
                 f"below 99% mass; at B={mid} its smallest lead over recency is {100 * gap:+.1f} points; "
                 f"quest {'beats or ties it at every budget' if dominated else 'does not dominate it'}")
    killed = below > 0.05 or gap < 0.02
    lines.append("**Verdict: " + ("KILL TriAttention for the 27B" if killed else "TriAttention survives the kill rule") +
                 ("; dominated by query-aware page selection (Quest)" if dominated else "") + ".**")
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--capture", required=True)
    parser.add_argument("--gguf", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--layers", default="2,30,62", help="captured layers; layer L feeds attention layer L + 1")
    parser.add_argument("--rows", type=int, default=256)
    parser.add_argument("--budgets", default="2048,4096,8192,16384")
    parser.add_argument("--query-layout", default="per-head", choices=["per-head", "halves"])
    arguments = parser.parse_args()
    out = Path(arguments.out)
    out.mkdir(parents=True, exist_ok=True)
    budgets = [int(b) for b in arguments.budgets.split(",")]
    capture = read_capture(arguments.capture)
    request = max(capture.ids, key=lambda rid: sum(part[4] for part in capture.index[rid]))   # the long prompt
    captured_layers = capture.layers(request)
    rows = capture.rows(request)
    print(f"capture: request {request}, {rows.shape[0]} positions, layers {captured_layers}", flush=True)
    gguf = GgufFile(arguments.gguf)
    results = {}
    for layer in (int(v) for v in arguments.layers.split(",")):
        attention_layer = layer + 1
        assert attention_layer % 4 == 3, f"layer {layer} does not feed a full-attention layer"
        if layer not in captured_layers:
            print(f"  layer {layer} is not in the capture (it holds {captured_layers}); skipped", flush=True)
            continue
        index = captured_layers.index(layer)
        hidden_rows = rows[:, index * HIDDEN:(index + 1) * HIDDEN]
        queries, keys = project_layer(gguf, attention_layer, hidden_rows, arguments.query_layout)
        result = {"concentration": concentration(queries, keys)}
        print(f"  layer {attention_layer} concentration: {json.dumps(result['concentration']['queries'])[:240]}", flush=True)
        result.update(analyze_layer(queries, keys, min(arguments.rows, rows.shape[0] // 4), budgets))
        results[f"attention_layer_{attention_layer}"] = result
        (out / "k2-results.json").write_text(json.dumps(results, indent=1))
    lines = [f"# K2: TriAttention on Qwen3.8-27B activations ({rows.shape[0]} positions, query layout {arguments.query_layout})", ""]
    for name, result in results.items():
        q = result["concentration"]["queries"]
        lines.append(f"## {name}: R_q median {q['R_whole_median']:.3f} (rotary {q['R_rotary_median']:.3f}, position-free "
                     f"{q['R_position_free_median']:.3f}), heads above 0.95: {100 * q['R_whole_share_above_0.95']:.0f}%; "
                     f"q.k variance share rotary {result['variance_share_rotary_median']:.2f} / position-free "
                     f"{result['variance_share_position_free_median']:.2f}")
        lines += ["", "| Policy | " + " | ".join(f"B={b} mean / p5 / <99%" for b in budgets) + " |",
                  "|---|" + "---|" * len(budgets)]
        for policy in ("tri", "tri_nope", "recency", "quest", "oracle"):
            cells = [result["recall"][f"{policy}@{b}"] for b in budgets]
            lines.append(f"| {policy} | " + " | ".join(f"{c['mean']:.3f} / {c['p5']:.3f} / {100 * c['share_below_0.99']:.0f}%"
                                                         for c in cells) + " |")
        lines.append("")
    lines.append(verdict(results, budgets))
    text = "\n".join(lines) + "\n"
    (out / "summary.md").write_text(text)
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
