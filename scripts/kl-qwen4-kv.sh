#!/usr/bin/env bash
# Teacher-forced KL between Qwen4-35B-A3B KV formats (bf16 reference, int8, turbo-int4) with Splash's teacher-logits
# tool (splash/splash-qwen4/dev/benchmarks/teacher_logits.mm): the same token ids through each format, fp32 logits
# per position, then KL(bf16 || format), top-1 agreement and NLL of the true ids, split into fresh text and recall of
# a span copied from 10% depth. A paired, deterministic measure of what the KV format alone costs (~13-15 min).
# GPU: it loads the model itself, so NO server may run (stop it first); the arms run one after another.
#
#   scripts/kl-qwen4-kv.sh                    # all arms, windows at 32K/64K/96K/124K, 256 rows each
#   scripts/kl-qwen4-kv.sh --dry-run          # build the token file and print the commands; runs nothing on the GPU
#   scripts/kl-qwen4-kv.sh --compare RUN_DIR  # recompute the comparison from a run kept with KL_KEEP_LOGITS=1
#   scripts/kl-qwen4-kv.sh --self-test        # offline tests of the token builder and the comparison
# Quants (2026-12-08): an arm FORMAT@QUANT loads that QWEN4_QUANT's prepared model, so two arms of one KV format
# compare the quants' weights alone, Unsloth's against ISTA's GSQ-RCO here (~10-15 min; HANDOFF-QWEN4 E4). 512 rows
# a window (2,052 scored ids, 4.1 GB of logits while it runs) resolve a smaller NLL difference than the default 256:
#   KL_ROWS=512 KL_ARMS="bf16@UD-IQ3_XXS bf16@GSQ-RCO-IQ3_XXS" scripts/kl-qwen4-kv.sh
# Its kl-summary.md says per pair which arm predicts the true text better (ΔNLL ± two paired standard errors).
# Knobs (environment): KL_ARMS ("bf16 int8 turbo-int4"; each FORMAT[@QUANT][#LABEL], QUANT defaulting to
# QWEN4_QUANT, GSQ-RCO-IQ3_XXS since 2026-12-08; the first is the reference, the second the ratio's baseline; FORMAT#LABEL runs a format again under
# another name, e.g. "bf16 bf16#repeat" for the noise floor), KL_ENDS, KL_ROWS (256), KL_RECALL_ROWS (128), KL_EXPERT_MEMORY (9G), KL_PLE_MEMORY (256M),
# KL_PREBUILT_METALLIB (1: the release's offline-compiled kernels as qwen4-hybrid loads them; 0: runtime-compiled
# sources, as qwen4-src), KL_KEEP_LOGITS (0: delete the ~255 MB-per-window logits after the comparison), KL_MODEL_ROOT.
# turbo-int4 needs teacher-logits to take --kv-format turbo-int4, which upstream's doesn't:
#   git -C splash/splash-qwen4 apply ../../patches/splash-1.7.7-teacher-logits-turbo-int4.patch
set -euo pipefail
# set -e stops at the first failing command without a word: name it, so a failed run's log says where it stopped.
trap 'echo "error: $0 stopped at line $LINENO: $BASH_COMMAND (exit $?)" >&2' ERR
STACK_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
export MODEL_PROFILE=qwen4
source "$STACK_ROOT/config/stack.env"
splash_tree="$STACK_ROOT/splash/splash-qwen4"
release_python="$splash_tree/.venv/bin/python"
helper="$STACK_ROOT/scripts/lib/qwen4_kv_kl.py"
teacher_logits_binary="$splash_tree/build/engine-tests/teacher-logits"
kernel_library="$splash_tree/build/splash.metallib"
release_metallib="$STACK_ROOT/splash/splash-1.7.7-release/splash-1.7.7-arm64-macos26/engine/splash.metallib"
read -r -a arms <<< "${KL_ARMS:-bf16 int8 turbo-int4}"
ends="${KL_ENDS:-32768,65536,98304,126976}"
rows="${KL_ROWS:-256}"
recall_rows="${KL_RECALL_ROWS:-128}"
expert_memory="${KL_EXPERT_MEMORY:-9G}"
ple_memory="${KL_PLE_MEMORY:-256M}"
keep_logits="${KL_KEEP_LOGITS:-0}"
dry_run=0

compare_arms() {   # compare_arms RUN_DIR: every arm against the first, and the later arms against each other
  local run_dir="$1" arm_arguments=() arm
  for arm in "${arms[@]}"; do arm_arguments+=(--arm "$arm=$run_dir/logits/$arm"); done
  "$release_python" -I "$helper" compare --manifest "$run_dir/windows.json" "${arm_arguments[@]}" --all-pairs \
    --output-dir "$run_dir"
}

case "${1:-}" in
  --self-test) shift; exec "$release_python" -I "$STACK_ROOT/scripts/lib/test_qwen4_kv_kl.py" "$@" ;;
  --compare) [[ -n "${2:-}" ]] || { echo "usage: $0 --compare RUN_DIR" >&2; exit 2; }; compare_arms "$2"; exit ;;
  --dry-run) dry_run=1 ;;
  "") ;;
  *) echo "usage: $0 [--dry-run | --compare RUN_DIR | --self-test]" >&2; exit 2 ;;
esac
[[ -x "$release_python" ]] || { echo "error: no $release_python (the release's Python, README section 35)" >&2; exit 1; }
(( ${#arms[@]} >= 2 )) || { echo "error: KL_ARMS needs two or more formats, the reference first" >&2; exit 1; }
arm_format() { local arm="${1%%#*}"; echo "${arm%%@*}"; }                       # bf16@GSQ-RCO-IQ3_XXS#x -> bf16
arm_quant() { local arm="${1%%#*}"; [[ "$arm" == *@* ]] && echo "${arm#*@}" || echo "$QWEN4_QUANT"; }   # -> GSQ-RCO-IQ3_XXS
for arm in "${arms[@]}"; do
  case "$(arm_format "$arm")" in int8|bf16|turbo-int4) ;; *) echo "error: KL_ARMS takes int8, bf16 and turbo-int4, not $arm" >&2; exit 1 ;; esac
done
if [[ " ${arms[*]} " == *" turbo-int4"[\ \#@]* ]] && ! grep -q '"turbo-int4"' "$splash_tree/dev/benchmarks/teacher_logits.mm"; then
  echo "$( (( dry_run )) && echo warning || echo error): teacher-logits doesn't take --kv-format turbo-int4 yet;" \
    "apply the patch first:" >&2
  echo "  git -C splash/splash-qwen4 apply ../../patches/splash-1.7.7-teacher-logits-turbo-int4.patch" >&2
  echo "or leave turbo-int4 out: KL_ARMS=\"bf16 int8\" $0" >&2
  (( dry_run )) || exit 1
fi
# Each arm's prepared model: its quant's (KL_MODEL_ROOT overrides it for every arm). Quants compare only on the same
# token ids, so their tokenizers must be identical.
arm_model_roots=()
for arm in "${arms[@]}"; do
  arm_model_root="${KL_MODEL_ROOT:-$("$release_python" -I "$helper" model-root --quant "$(arm_quant "$arm")")}" || exit 1
  arm_model_roots+=("$arm_model_root")
done
model_root="${arm_model_roots[0]}"
for arm_model_root in "${arm_model_roots[@]}"; do
  cmp -s "$model_root/tokenizer/tokenizer.json" "$arm_model_root/tokenizer/tokenizer.json" || {
    echo "error: $arm_model_root tokenizes differently from $model_root; its arm can't be compared" >&2; exit 1; }
done
# Not "$( (( dry_run )) && echo -dry-run)": with dry_run 0 that substitution exits 1 and set -e ends a real run here,
# silently (found by its first real run, 2026-12-08).
if (( dry_run )); then run_suffix=-dry-run; else run_suffix=""; fi
run_dir="$STACK_ROOT/logs/qwen4/kv-kl/$(date +%Y%m%d-%H%M%S)$run_suffix"
mkdir -p "$run_dir/logits"
"$release_python" -I "$helper" tokens --output-dir "$run_dir" --ends "$ends" --rows "$rows" \
  --recall-rows "$recall_rows" --tokenizer "$model_root/tokenizer/tokenizer.json" >/dev/null
window_arguments=$("$release_python" -I -c 'import json, sys; print(json.load(open(sys.argv[1]))["window_arguments"])' \
  "$run_dir/windows.json")
prebuilt_environment=()
if [[ "${KL_PREBUILT_METALLIB:-1}" == 1 && -f "$release_metallib" ]]; then
  prebuilt_environment=(env "SPLASH_PREBUILT_METALLIB=$release_metallib")
fi
build_command=(make -C "$splash_tree" "build/engine-tests/teacher-logits" "build/splash.metallib")
arm_command() {   # arm_command INDEX: the teacher-logits command line of arm INDEX, on its own quant's model
  local arm="${arms[$1]}"
  printf '%q ' ${prebuilt_environment[@]+"${prebuilt_environment[@]}"} "$teacher_logits_binary" "$kernel_library" \
    "${arm_model_roots[$1]}" "$run_dir/tokens.u32" "$run_dir/logits/$arm" $window_arguments --kv-format "$(arm_format "$arm")" \
    --expert-memory "$expert_memory" --ple-memory "$ple_memory"
}
{
  echo "arms: ${arms[*]}; windows: $window_arguments; experts $expert_memory, PLE $ple_memory"
  for index in "${!arms[@]}"; do echo "model root of ${arms[$index]}: ${arm_model_roots[$index]}"; done
  echo "kernels: ${prebuilt_environment[*]:-runtime-compiled sources}"
  echo "build: ${build_command[*]}"
  for index in "${!arms[@]}"; do echo "${arms[$index]}: $(arm_command "$index")"; done
} | tee "$run_dir/commands.txt"
if (( dry_run )); then
  echo "dry run: token file and manifest in $run_dir; nothing ran on the GPU"
  exit 0
fi

# One model on the GPU at a time: refuse while a server holds the port or a Splash engine runs.
if curl -s -m 2 -o /dev/null "http://$LLAMA_HOST:$SPLASH_PORT/v1/models" \
   || pgrep -f "server\.server|serve-native|llama-server|lithos-metal serve" >/dev/null; then
  echo "error: a model server is running; stop it first (scripts/stop.sh)" >&2
  exit 1
fi
window_count=$(tr ',' '\n' <<< "$ends" | grep -c .)
needed_gib=$(( (rows + 1) * 248320 * 4 * window_count * ${#arms[@]} / 1073741824 + 1 ))
free_gib=$(df -g "$run_dir" | awk 'NR == 2 {print $4}')
(( free_gib > needed_gib + 2 )) || { echo "error: ${needed_gib} GiB of logits need room; ${free_gib} GiB free" >&2; exit 1; }

"${build_command[@]}" 2>&1 | tail -5
for index in "${!arms[@]}"; do
  echo "=== $(date '+%H:%M:%S') ${arms[$index]} on ${arm_model_roots[$index]}"
  eval "$(arm_command "$index")" 2>&1 | tee "$run_dir/${arms[$index]}.log"
done
compare_arms "$run_dir"
if [[ "$keep_logits" != 1 ]]; then rm -rf "$run_dir/logits"; fi
