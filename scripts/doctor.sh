#!/usr/bin/env bash
# Check every piece of the stack. Exit code = number of failed checks.
set -uo pipefail
source "$(cd "$(dirname "$0")" && pwd)/dsh-env.sh"

fails=0
ok()   { printf '  \033[32mPASS\033[0m  %s\n' "$1"; }
bad()  { printf '  \033[31mFAIL\033[0m  %s\n' "$1"; fails=$((fails + 1)); }
warn() { printf '  \033[33mWARN\033[0m  %s\n' "$1"; }
head1(){ printf '\n\033[1m%s\033[0m\n' "$1"; }

head1 "machine"
on_ac_power && ok "on AC power" || warn "on battery: Low Power mode throttles the GPU (plug in for full speed)"
d=$(defender_cpu)
(( d > 30 )) && warn "Microsoft Defender scanning at ${d}% CPU: generation runs ~10% slower meanwhile (README: Defender exclusions)" \
  || ok "Defender quiet (${d}% CPU)"
avail=$(reclaimable_gib)
if [[ "$avail" =~ ^[0-9]+$ ]] && (( avail < 16 )) && ! model_process_running && ! { [[ "$BACKEND" == splash ]] && splash_engine_is_upstream_1_7; }; then
  warn "~$avail GiB reclaimable: Splash needs ~16 GiB to start and waits until it has it (close IDEs, Teams)"
else
  ok "~${avail:-?} GiB reclaimable memory"
fi

head1 "model server (BACKEND=$BACKEND$([[ "$MODEL_PROFILE" != "qwen" ]] && echo ", MODEL_PROFILE=$MODEL_PROFILE"))"
# Upstream llama.cpp only with BACKEND=llama (README section 35). Until 2026-12-06 this block ran for every qwen4 run, so
# the default (Splash 1.7.7) failed four llama checks and its own Splash server was never checked.
if [[ "$MODEL_PROFILE" == "qwen4" && "$BACKEND" == "llama" ]]; then
  if [[ -x "$QWEN4_LLAMA_SERVER" ]]; then
    ok "upstream llama-server: $QWEN4_LLAMA_SERVER ($(git -C "$STACK_ROOT/llama/llama-upstream" log -1 --format='%h %cs' 2>/dev/null))"
    help_text="$("$QWEN4_LLAMA_SERVER" --help 2>&1)"
    grep -q -- "--ple" <<<"$help_text" && grep -q "draft-mtp" <<<"$help_text" \
      && ok "binary has --ple and the draft-mtp speculation type" || bad "binary lacks --ple or draft-mtp: rebuild llama/llama-upstream from a newer master"
  else
    bad "upstream llama-server missing: $QWEN4_LLAMA_SERVER (README section 35)"
  fi
  [[ -s "$QWEN4_MODEL" ]] && ok "model shard ($QWEN4_QUANT): $(basename "$QWEN4_MODEL") ($(du -h "$QWEN4_MODEL" | cut -f1))" || bad "model shard missing: $QWEN4_MODEL"
  [[ -s "$QWEN4_ENGRAM_TABLE" ]] && ok "engram table: $(basename "$QWEN4_ENGRAM_TABLE") ($(du -h "$QWEN4_ENGRAM_TABLE" | cut -f1))" || bad "engram table missing: $QWEN4_ENGRAM_TABLE"
  if props="$(curl -sf -m 5 "http://$LLAMA_HOST:$LLAMA_PORT/props")"; then
    read -r served_path n_ctx effort_levels <<<"$(python3 -c "
import json, sys
p = json.loads(sys.argv[1])
levels = (p.get('chat_template_caps') or {}).get('reasoning_effort_levels') or []
print(p.get('model_path', '?'), p['default_generation_settings']['n_ctx'], ','.join(levels) or '-')" "$props" 2>/dev/null)"
    [[ "$served_path" == *"$QWEN4_QUANT"* ]] && ok "serving $(basename "$served_path")" \
      || warn "the server runs $served_path, not QWEN4_QUANT=$QWEN4_QUANT: restart it (scripts/stop.sh; MODEL_PROFILE=qwen4 scripts/qwen start)"
    [[ "$n_ctx" == "$QWEN4_CONTEXT_TOKENS" ]] && ok "context $n_ctx tokens" || warn "context $n_ctx tokens, QWEN4_CONTEXT_TOKENS says $QWEN4_CONTEXT_TOKENS"
    missing_levels=""
    for level in xhigh high off; do [[ ",$effort_levels," == *",$level,"* ]] || missing_levels+=" $level"; done
    [[ -z "$missing_levels" ]] && ok "chat template renders reasoning_effort levels $effort_levels" \
      || warn "chat template reports reasoning_effort levels '$effort_levels' (missing:$missing_levels): dsh sends xhigh, high and off"
    ids="$(curl -s -m 5 "http://$LLAMA_HOST:$LLAMA_PORT/v1/models" | python3 -c "import json,sys; print(' '.join(m['id'] for m in json.load(sys.stdin)['data']))" 2>/dev/null)"
    [[ " $ids " == *" $MODEL_ALIAS "* ]] && ok "model id '$MODEL_ALIAS' served" || bad "served ids '$ids' do not include '$MODEL_ALIAS' (dsh patch model id must match)"
    win="$(sed -n 's/.*contextWindow: \([0-9][0-9]*\).*/\1/p' "$DSH_HOME/qwen4.generated.cordis.patch.yml" 2>/dev/null)"
    [[ "$win" == "$n_ctx" ]] && ok "dsh context window $win = server n_ctx" || warn "dsh context window ${win:-?} != server n_ctx $n_ctx: source scripts/dsh-env.sh while the server is up"
  else
    bad "server not reachable on $LLAMA_HOST:$LLAMA_PORT - run MODEL_PROFILE=qwen4 scripts/qwen start"
  fi

elif [[ "$BACKEND" == "llama" ]]; then
  [[ -x "$LLAMA_SERVER" ]] && ok "llama-server binary: $LLAMA_SERVER" || bad "llama-server missing: $LLAMA_SERVER (README step 2)"
  "$LLAMA_SERVER" --help 2>/dev/null | grep -q -- --decision-seqs && ok "binary has the /v1/decision patch" || bad "binary lacks --decision-seqs: rebuild with patches/0001-*.patch"
  if grep -q -a kernel_mul_mv_ext_iq2_xxs_f32_r1_3 "$LLAMA_SERVER" 2>/dev/null; then   # no pipe: pipefail + grep -q would SIGPIPE strings
    ok "binary has the i-quant small-batch kernels (fast MTP verification)"
  elif [[ "$SPEC" == *mtp* ]]; then
    bad "SPEC=$SPEC but the binary lacks patches/0002 (MTP will be ~no faster): rebuild with the patch"
  else
    warn "binary lacks patches/0002 (only matters for SPEC=mtp / mtp+ngram)"
  fi
  [[ -f "$MODEL" ]] && ok "model file: $(basename "$MODEL") ($(du -h "$MODEL" | cut -f1))" || bad "model missing: $MODEL"
  if curl -sf -m 3 "http://$LLAMA_HOST:$LLAMA_PORT/health" >/dev/null; then
    ok "server healthy on $LLAMA_HOST:$LLAMA_PORT"
    ids="$(curl -s -m 5 "http://$LLAMA_HOST:$LLAMA_PORT/v1/models" | python3 -c "import json,sys; print(' '.join(m['id'] for m in json.load(sys.stdin)['data']))" 2>/dev/null)"
    [[ " $ids " == *" $MODEL_ALIAS "* ]] && ok "model id '$MODEL_ALIAS' served" || bad "served ids '$ids' do not include '$MODEL_ALIAS' (dsh patch model id must match)"
    if [[ "$JEV" == "1" ]]; then
      out="$(curl -s -m 120 "$JEV_URL" -H 'Content-Type: application/json' -d @"$STACK_ROOT/examples/gate-1-context.json")"
      if ms="$(python3 -c "import json,sys; r=json.loads(sys.argv[1]); assert r['results'][0]['decision']['outcome']=='test_failure'; print(round(r['timings']['total_ms']))" "$out" 2>/dev/null)"; then
        ok "/v1/decision works (${ms} ms, outcome=test_failure)"
      else
        bad "/v1/decision failed: $(echo "$out" | head -c 200) (start the server with --decision-seqs)"
      fi
    fi
  else
    bad "server not reachable on $LLAMA_HOST:$LLAMA_PORT - run scripts/serve-llama.sh"
  fi

elif [[ "$BACKEND" == "lithos" ]]; then
  if [[ -x "$LITHOS_SRC/.venv/bin/lithos-metal" ]]; then
    ok "lithos-metal source build: $LITHOS_SRC ($("$LITHOS_SRC/.venv/bin/lithos-metal" --version 2>/dev/null | tr -d '\n'), branch $(git -C "$LITHOS_SRC" branch --show-current 2>/dev/null))"
    grep -q "TURBO_INT4" "$LITHOS_SRC/kernels/common/gqa_common.metal" 2>/dev/null \
      && ok "turbo-int4 K/V kernels present" || bad "lithos-src lacks the turbo-int4 patch: git apply patches/0004-*.patch"
  else
    bad "no lithos-metal: set up lithos/lithos-src (README 34)"
  fi
  [[ -f "$LITHOS_MODEL" || "$LITHOS_MODEL" != /* ]] && ok "model: $LITHOS_MODEL" || bad "LITHOS_MODEL missing: $LITHOS_MODEL"
  [[ "$LITHOS_DRAFT" == auto || "$LITHOS_DRAFT" == none || -f "$LITHOS_DRAFT" ]] && ok "drafter: $LITHOS_DRAFT" || bad "LITHOS_DRAFT missing: $LITHOS_DRAFT"
  if curl -sf -m 3 "http://$LLAMA_HOST:$LITHOS_PORT/health" >/dev/null; then
    m="$(curl -s -m 5 "http://$LLAMA_HOST:$LITHOS_PORT/v1/models")"
    ids="$(python3 -c "import json,sys; print(' '.join(x['id'] for x in json.loads(sys.argv[1])['data']))" "$m" 2>/dev/null)"
    ctx="$(python3 -c "import json,sys; print(json.loads(sys.argv[1])['data'][0]['context_window'])" "$m" 2>/dev/null)"
    ok "lithos-metal up on $LLAMA_HOST:$LITHOS_PORT (context $ctx; KV $LITHOS_KV_FORMAT as configured: the server does not report it)"
    [[ " $ids " == *" $MODEL_ALIAS "* ]] && ok "model id '$MODEL_ALIAS' served" || bad "served ids '$ids' do not include '$MODEL_ALIAS' (serve-lithos.sh sets --served-model-name)"
  else
    bad "lithos-metal not reachable on $LLAMA_HOST:$LITHOS_PORT - run scripts/serve-lithos.sh"
  fi

else
  if splash_engine_is_upstream_1_7; then   # README section 35: the 1.7.7 release tarball, or our 1.7.7 + turbo-int4 build
    if [[ "$SPLASH_ENGINE" == release-* ]]; then
      [[ -x "$SPLASH_SRC/splash" && -x "$SPLASH_SRC/splash-1.7.7-arm64-macos26/engine/splash" ]] \
        && ok "upstream Splash 1.7.7 release ($SPLASH_ENGINE): $SPLASH_SRC" || bad "1.7.7 release missing or incomplete: $SPLASH_SRC (README section 35)"
    else
      [[ -x "$SPLASH_SRC/splash" ]] && ok "Splash 1.7.7 + turbo-int4 ($SPLASH_ENGINE): $SPLASH_SRC, branch $(git -C "$SPLASH_SRC" branch --show-current 2>/dev/null)" \
        || bad "no $SPLASH_SRC (branch turboquant-kv; HANDOFF-QWEN4 9e)"
      [[ -x "$SPLASH_SRC/build/splash" ]] && ok "engine built: $SPLASH_SRC/build/splash" \
        || warn "engine not built yet: the launcher builds it at the first start (make all)"
      if [[ "$SPLASH_ENGINE" == qwen4-hybrid ]]; then
        [[ -f "$SPLASH_PREBUILT_METALLIB" && -f "$(dirname "$SPLASH_PREBUILT_METALLIB")/host-step.metallib" ]] \
          && ok "release kernels for the hybrid: $SPLASH_PREBUILT_METALLIB (+ host-step.metallib)" \
          || bad "qwen4-hybrid needs the release's splash.metallib and host-step.metallib: ${SPLASH_PREBUILT_METALLIB:-SPLASH_PREBUILT_METALLIB unset}"
      fi
    fi
  elif [[ -x "$SPLASH_SRC/splash" ]]; then
    ok "Splash source build: $SPLASH_SRC ($(git -C "$SPLASH_SRC" describe --tags 2>/dev/null) + TurboQuant patch)"
    grep -q turbo_rotate_queries_256 "$SPLASH_SRC/runtime/metal/kernels/shared/turbo_rotate.metal" 2>/dev/null \
      && ok "TurboQuant kernels present (turbo, turbo-int4)" || bad "splash-src lacks the TurboQuant patch: git apply patches/0003-*.patch"
  else
    command -v splash >/dev/null && ok "$(splash --version 2>/dev/null) installed (Homebrew; no TurboQuant)" \
      || bad "no Splash: build splash/splash-src (README 32) or brew install incoai/tap/splash"
  fi
  [[ "$MODEL_PROFILE" != "qwen" ]] && ok "model profile $MODEL_PROFILE: $SPLASH_MODEL${SPLASH_REVISION:+ @ ${SPLASH_REVISION:0:10}}"
  if [[ -n "${SPLASH_MODEL_DIR:-}" ]]; then   # a local model: a split GGUF needs every part beside the one named
    if [[ ! -s "$SPLASH_MODEL_DIR" ]]; then
      bad "local model missing: $SPLASH_MODEL_DIR (HANDOFF-QWEN4 E4)"
    elif [[ "$SPLASH_MODEL_DIR" == *-00001-of-00002.gguf && ! -s "${SPLASH_MODEL_DIR%-00001-of-00002.gguf}-00002-of-00002.gguf" ]]; then
      bad "local model has no part 2 (the n-gram table): link ngram/*.gguf as $(basename "${SPLASH_MODEL_DIR%-00001-of-00002.gguf}")-00002-of-00002.gguf"
    else
      ok "local model: $SPLASH_MODEL_DIR (+ part 2), PLE row cache ${SPLASH_PLE_MEMORY:-auto}"
    fi
  fi
  if [[ -n "${SPLASH_DRAFT_MODEL:-}" ]]; then   # a DFlash2 draft in place of the family's (config/stack.env)
    if [[ -s "$SPLASH_DRAFT_MODEL/config.json" ]] && compgen -G "$SPLASH_DRAFT_MODEL/*.safetensors" >/dev/null; then
      ok "DFlash2 draft: $SPLASH_DRAFT_MODEL"
    else
      bad "DFlash2 draft missing: $SPLASH_DRAFT_MODEL (config.json + safetensors; SPLASH_DRAFT_MODEL= serves the family's)"
    fi
  fi
  if st="$(curl -sf -m 5 "http://$LLAMA_HOST:$SPLASH_PORT/status")"; then
    loaded="$(python3 -c "import json,sys; print(json.loads(sys.argv[1])['instance']['model'])" "$st" 2>/dev/null)"
    [[ -n "$loaded" && "$loaded" != "$SPLASH_MODEL" ]] && warn "the server runs $loaded but MODEL_PROFILE=$MODEL_PROFILE selects $SPLASH_MODEL: restart it (scripts/stop.sh; scripts/serve-splash.sh)"
    fmt="$(python3 -c "import json,sys; print(json.loads(sys.argv[1])['identity']['kv']['format'])" "$st" 2>/dev/null)"
    ctx="$(python3 -c "import json,sys; print(json.loads(sys.argv[1])['maximum_context_tokens'])" "$st" 2>/dev/null)"
    gen="$DSH_HOME/splash.generated.cordis.patch.yml"
    win="$(sed -n 's/.*contextWindow: \([0-9][0-9]*\).*/\1/p' "$gen" 2>/dev/null)"
    [[ "$ctx" =~ ^[0-9]+$ && -n "$win" ]] && { [[ "$win" == "$ctx" ]] \
      && ok "dsh context window $win = server limit $ctx (pi-ai keeps the reply room)" \
      || warn "dsh context window $win does not follow the server limit $ctx: source scripts/dsh-env.sh while the server is up"; }
    case "$fmt" in
      turbo-int4) ok "KV format $fmt: context $ctx tokens (dsh window follows it, scripts/dsh-env.sh)" ;;
      int8) if splash_engine_is_upstream_1_7; then ok "KV format int8: context $ctx tokens (the 1.7.7 release has int8 and bf16 only; SPLASH_ENGINE=qwen4-hybrid gives turbo-int4)"
            else warn "KV format int8: context ${ctx:-?} tokens; SPLASH_KV_FORMAT=turbo-int4 doubles it (README 32)"; fi ;;
      turbo) warn "KV format turbo: context $ctx tokens, but 2.2-2.4x slower attention than turbo-int4 for ~10% more context" ;;
      *) warn "KV format ${fmt:-unknown}: context ${ctx:-?} tokens; SPLASH_KV_FORMAT=turbo-int4 doubles it (README 32)" ;;
    esac
    want="$SPLASH_KV_FORMAT"                   # what serve-splash.sh would start (Homebrew: turbo* -> int8)
    [[ ! -x "$SPLASH_SRC/splash" && "$want" == turbo* ]] && want=int8
    [[ -n "$fmt" && "$fmt" != "$want" ]] && warn "the server runs $fmt but config/stack.env selects $want: restart it (scripts/stop.sh; scripts/serve-splash.sh)"
    python3 -c "import json,sys; s=json.loads(sys.argv[1]); sys.exit(0 if s['ready'] else 1)" "$st" && ok "splash ready on $LLAMA_HOST:$SPLASH_PORT ($(python3 -c "import json,sys; s=json.loads(sys.argv[1]); print(s['instance']['model'], '· context', s['maximum_context_tokens'])" "$st"))" || bad "splash not ready yet"
    python3 -c "import json,sys; sys.exit(0 if json.loads(sys.argv[1])['disk']['capacity_bytes'] > 0 else 1)" "$st" \
      && ok "SSD cache tier on (prefix reuse survives low free RAM)" || warn "no SSD cache tier: with little free RAM every agent step re-prefills (SPLASH_CACHE_DISK)"
    ids="$(curl -s -m 5 "http://$LLAMA_HOST:$SPLASH_PORT/v1/models" | python3 -c "import json,sys; print(' '.join(m['id'] for m in json.load(sys.stdin)['data']))" 2>/dev/null)"
    [[ " $ids " == *" $MODEL_ALIAS "* ]] && ok "model id '$MODEL_ALIAS' served" || bad "served ids '$ids' do not include '$MODEL_ALIAS' (serve-splash.sh sets --served-model-name)"
    [[ "$JEV" == "1" ]] && out="$(curl -s -m 120 "http://$LLAMA_HOST:$SPLASH_PORT/v1/systemone" -H 'Content-Type: application/json' -d "{\"model\":\"$MODEL_ALIAS\",\"state\":\"$ npm test\\nFAIL src/auth.test.ts\\nTypeError: Cannot read properties of undefined\",\"questions\":{\"failed\":{\"type\":\"noul\",\"instructions\":\"Did the command fail?\"}}}")"
    [[ "$JEV" == "1" ]] && { python3 -c "import json,sys; sys.exit(0 if json.loads(sys.argv[1])['answers']['failed']['noul'] > 0.5 else 1)" "$out" 2>/dev/null \
      && ok "/v1/systemone works (JEV gates)" || bad "/v1/systemone failed: $(echo "$out" | head -c 200)"; }
  else
    bad "splash not reachable on $LLAMA_HOST:$SPLASH_PORT - run scripts/qwen start"
  fi
fi

head1 "harness"
node_v="$("$NODE_BIN/node" --version 2>/dev/null)"
python3 -c "import sys; v=tuple(map(int,sys.argv[1].lstrip('v').split('.'))); sys.exit(0 if v>=(22,19,0) else 1)" "$node_v" 2>/dev/null \
  && ok "node $node_v (>= 22.19)" || bad "node $node_v at $NODE_BIN is too old or missing (need >= 22.19)"
[[ -x "$DSH_BIN" ]] && ok "dsh $("$DSH_BIN" --version 2>/dev/null)" || bad "dsh missing: run (cd harness && npm install)"
[[ -d "$DSH_HOME" ]] && ok "DSH_HOME: $DSH_HOME" || warn "DSH_HOME not created yet (first run creates it)"
[[ -e "$STACK_ROOT/plugins/node_modules/@deepseek-ai/schemastery" ]] && ok "plugins/node_modules -> harness deps" || bad "plugins/node_modules symlink broken: ln -sfn ../harness/node_modules plugins/node_modules"
[[ "$JEV" == "1" ]] && { (cd "$STACK_ROOT/plugins/dsh-plugin-jev" && "$NODE_BIN/node" -e "import('./index.mjs').then(m=>{if(!m.apply||!m.Config)process.exit(1)})" 2>/dev/null) \
  && ok "dsh-plugin-jev loads" || bad "dsh-plugin-jev failed to import"; }
dump="$(cd "$STACK_ROOT" && "$DSH_BIN" $(dsh_profile_args qwen headless) --dump-config 2>&1)"
[[ "$JEV" == "1" ]] && { grep -q "dsh-plugin-jev/index.mjs" <<<"$dump" && ok "patch composes (jev row present)" || bad "patch did not compose: $(head -c 300 <<<"$dump")"; }
[[ "$JEV" == "1" ]] || ok "JEV gates off (JEV=1 turns them on)"
grep -q "dsh-plugin-runaway/index.mjs" <<<"$dump" && ok "runaway guard loaded (a reply cut by max_tokens continues with thinking off)" \
  || warn "runaway guard not in the composed config: replies that think past max_tokens end the run (config/dsh/qwen.cordis.patch.yml 4b)"
(cd "$STACK_ROOT/plugins/dsh-plugin-runaway" && "$NODE_BIN/node" -e "import('./index.mjs').then(m=>{if(!m.apply||!m.Config)process.exit(1)})" 2>/dev/null) \
  && ok "dsh-plugin-runaway imports" || bad "dsh-plugin-runaway failed to import"
grep -q "provider: llama-local" <<<"$dump" && ok "default model -> llama-local/$MODEL_ALIAS" || bad "agent-default-model not set to llama-local"

head1 "result"
[[ $fails -eq 0 ]] && echo "  all checks passed" || echo "  $fails check(s) failed"
exit $fails
