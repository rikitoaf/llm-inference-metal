#!/usr/bin/env bash
# Start upstream llama-server with Unsloth Qwen4-35B-A3B (MODEL_PROFILE=qwen4, README section 35). scripts/serve-llama.sh
# hands the qwen4 profile here, so `MODEL_PROFILE=qwen4 scripts/qwen ...` starts it on demand. Every knob is a QWEN4_*
# variable in config/stack.env; none of the fork's (CTX, CTK/CTV, SPEC, DECISION_SEQS, LLAMA_SERVER, MODEL) applies.
#
#   scripts/serve-llama-qwen4.sh             check the binary, model files and memory, then exec llama-server
#   scripts/serve-llama-qwen4.sh --dry-run   run the same checks, print the command line, start nothing
#                                            (exit 0 when it would start, 1 when a check fails)
#
# What it passes (flag names checked against llama/llama-upstream common/arg.cpp, 2026-12-06):
#   -m <quant's first shard> --ple <engram table> -ot per_layer_token_embd=CPU   the table stays in host memory
#   -ngl all -fa on -ctk/-ctv q8_0 -c 131072 -np 1 --fit off                    fit off: fail loudly instead of
#                                                                              silently moving layers to the CPU
#   --jinja --reasoning-format deepseek --reasoning-effort xhigh               effort reaches the chat template;
#   --chat-template-kwargs {"preserve_thinking":true}                          requests may override both
#   --spec-type draft-mtp --spec-draft-n-max 2                                 the quant's own MTP head, no -md
#   --ctx-checkpoints 8 --cache-ram 2048 --metrics --offline                   --offline: never download anything
#
# Memory savers for UD-IQ3_XXS (24 GB holds it, but with little to spare), all env:
#   QWEN4_CONTEXT_TOKENS=112640       110K instead of 128K context
#   QWEN4_KV_CACHE_TYPE=q4_0          K/V at ~4.5 bits instead of q8_0's 8.5
#   QWEN4_CPU_MOE_LAYERS=N            --n-cpu-moe N: the first N layers' experts stay in host memory, on the CPU
#   QWEN4_SPECULATION=none            no MTP: upstream then skips the MTP layer's weights and its draft context
#   QWEN4_QUANT=UD-IQ2_M              the fallback quant, only if IQ3_XXS still does not fit
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export MODEL_PROFILE=qwen4
# This script is the llama.cpp backend, however it was started: QWEN4_QUANT's default follows BACKEND (UD-IQ3_XXS here;
# Splash's default, GSQ-RCO-IQ3_XXS, has no llama.cpp support). config/stack.env, 2026-12-08.
export BACKEND=llama
source "$here/../config/stack.env"
source "$here/lib/system.sh"

is_dry_run=0
case "${1:-}" in
  --dry-run) is_dry_run=1 ;;
  "") ;;
  *) echo "usage: $0 [--dry-run]" >&2; exit 2 ;;
esac

problems=()
[[ -x "$QWEN4_LLAMA_SERVER" ]] || problems+=("upstream llama-server missing: $QWEN4_LLAMA_SERVER (build llama/llama-upstream: README section 35)")
[[ -s "$QWEN4_MODEL" ]] || problems+=("model shard missing: $QWEN4_MODEL (QWEN4_QUANT=$QWEN4_QUANT; download unfinished or another quant?)")
[[ -s "$QWEN4_ENGRAM_TABLE" ]] || problems+=("engram table missing: $QWEN4_ENGRAM_TABLE (loaded with --ple; the model does not load without it)")
case "$QWEN4_KV_CACHE_TYPE" in
  turbo*) problems+=("QWEN4_KV_CACHE_TYPE=$QWEN4_KV_CACHE_TYPE is a fork-only TurboQuant type; upstream takes f16, bf16, q8_0, q5_1, q4_0, iq4_nl ...") ;;
esac
[[ "$QWEN4_CONTEXT_TOKENS" =~ ^[0-9]+$ ]] || problems+=("QWEN4_CONTEXT_TOKENS must be a whole number of tokens, got '$QWEN4_CONTEXT_TOKENS'")
[[ "$QWEN4_CPU_MOE_LAYERS" =~ ^[0-9]+$ ]] || problems+=("QWEN4_CPU_MOE_LAYERS must be a whole number of layers (0 = every expert on the GPU), got '$QWEN4_CPU_MOE_LAYERS'")
for port in "$LLAMA_PORT" "$SPLASH_PORT" "$LITHOS_PORT"; do
  if curl -sf -m 2 "http://$LLAMA_HOST:$port/health" >/dev/null 2>&1; then
    problems+=("a model server already answers on :$port; 24 GB holds one model: scripts/stop.sh first")
  fi
done

mtp_args=(--spec-draft-n-max "$QWEN4_MTP_DRAFT_TOKENS" --spec-draft-n-min 1
          -ctkd "$QWEN4_KV_CACHE_TYPE" -ctvd "$QWEN4_KV_CACHE_TYPE")   # no -md: the MTP head is inside the model file
speculation_args=()
case "$QWEN4_SPECULATION" in
  mtp)       speculation_args=(--spec-type draft-mtp "${mtp_args[@]}") ;;
  mtp+ngram) speculation_args=(--spec-type ngram-mod,draft-mtp "${mtp_args[@]}") ;;
  ngram)     speculation_args=(--spec-type ngram-mod) ;;
  none)      ;;
  *) problems+=("QWEN4_SPECULATION must be mtp, mtp+ngram, ngram or none, got '$QWEN4_SPECULATION'") ;;
esac
if [[ "$QWEN4_SPECULATION" == *mtp* ]] && ! [[ "$QWEN4_MTP_DRAFT_TOKENS" =~ ^[1-9][0-9]*$ ]]; then
  problems+=("QWEN4_MTP_DRAFT_TOKENS must be >= 1 with QWEN4_SPECULATION=$QWEN4_SPECULATION (use QWEN4_SPECULATION=none to turn MTP off)")
fi
[[ "$JEV" == "1" ]] && echo "warning: JEV=1, but upstream llama-server has no /v1/decision; the qwen4 dsh patch turns the gates off" >&2

ARGS=(
  -m "$QWEN4_MODEL"
  --ple "$QWEN4_ENGRAM_TABLE"
  -ot "per_layer_token_embd=CPU"     # the engram table is a row gather per token: host memory, no GPU buffer
  --alias "$MODEL_ALIAS"             # the dsh patch asks for this id on every backend
  -ngl all -fa on
  -ctk "$QWEN4_KV_CACHE_TYPE" -ctv "$QWEN4_KV_CACHE_TYPE"
  -c "$QWEN4_CONTEXT_TOKENS" -np 1
  --fit off                          # never shrink the context or move weights off the GPU behind our back
  --jinja --reasoning-format deepseek
  --reasoning-effort "$QWEN4_REASONING_EFFORT"
  --chat-template-kwargs '{"preserve_thinking":true}'
  --ctx-checkpoints "$QWEN4_CONTEXT_CHECKPOINTS"
  --cache-ram "$QWEN4_CACHE_RAM_MIB"
  --metrics --offline
  --host "$LLAMA_HOST" --port "$LLAMA_PORT"
)
[[ "$QWEN4_CPU_MOE_LAYERS" =~ ^[1-9][0-9]*$ ]] && ARGS+=(--n-cpu-moe "$QWEN4_CPU_MOE_LAYERS")
sampling_args=()
read -r -a sampling_args <<< "$QWEN4_SAMPLING_ARGS"
ARGS+=(${sampling_args[@]+"${sampling_args[@]}"} ${speculation_args[@]+"${speculation_args[@]}"})
if [[ -n "${QWEN4_EXTRA_ARGS:-}" ]]; then
  read -r -a extra_args <<< "$QWEN4_EXTRA_ARGS"
  ARGS+=("${extra_args[@]}")
fi

# Memory estimate (computed, not measured): the shard's weights + K/V of 10 attention layers x 2 heads x 256 x (K+V)
# + ~1.5 GiB of compute buffers, the sparse-attention indexer cache and the MTP context. The engram table is mapped from
# the SSD into host memory. It does not subtract QWEN4_CPU_MOE_LAYERS (the experts stay in RAM, just off the GPU).
if [[ -s "$QWEN4_MODEL" && "$QWEN4_CONTEXT_TOKENS" =~ ^[0-9]+$ ]]; then
  case "$QWEN4_KV_CACHE_TYPE" in
    f32) kv_bytes_per_value=4 ;; f16|bf16) kv_bytes_per_value=2 ;; q8_0) kv_bytes_per_value=1.0625 ;;
    q5_0|q5_1) kv_bytes_per_value=0.75 ;; *) kv_bytes_per_value=0.5625 ;;
  esac
  needed_gib=$(awk -v weights="$(stat -f %z "$QWEN4_MODEL")" -v tokens="$QWEN4_CONTEXT_TOKENS" -v bytes="$kv_bytes_per_value" \
    'BEGIN { printf "%.1f", (weights + tokens * 10 * 2 * 256 * 2 * bytes) / 2^30 + 1.5 }')
  reclaimable=$(reclaimable_gib)
  echo "memory: ~$needed_gib GiB needed (estimate), ~${reclaimable:-?} GiB reclaimable" >&2
  if [[ "$reclaimable" =~ ^[0-9]+$ ]] && awk -v need="$needed_gib" -v have="$reclaimable" 'BEGIN { exit !(have < need) }'; then
    echo "warning: less memory reclaimable than the estimate: close memory-heavy apps, or lower QWEN4_CONTEXT_TOKENS" >&2
  fi
fi

if (( ${#problems[@]} )); then
  for problem in "${problems[@]}"; do echo "error: $problem" >&2; done
  (( is_dry_run )) && printf '+ (would run) %q' "$QWEN4_LLAMA_SERVER" >&2 && printf ' %q' "${ARGS[@]}" >&2 && echo >&2
  exit 1
fi
printf '+ %q' "$QWEN4_LLAMA_SERVER" >&2; printf ' %q' "${ARGS[@]}" >&2; echo >&2
(( is_dry_run )) && exit 0
exec "$QWEN4_LLAMA_SERVER" "${ARGS[@]}"
