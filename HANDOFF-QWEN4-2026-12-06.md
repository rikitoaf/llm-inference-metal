# Handoff: Qwen4-35B-A3B on this Mac (2026-12-06)

Read this first. It records every decision, file, finding and open step of the Qwen4 work, so the next session can
continue without this conversation. README section 35 covers usage; `logs/qwen4/` holds the research reports.

## 0. Current state and quick start (2026-12-07; quant default 2026-12-08): start here

**Since 2026-12-20 the qwen4 default is Swift** (`Swift-GSQ-RCO-IQ3_XXS`, quant-mind's draft, the card's settings; user:
"quant mind and swift model should be default"; report §9). `QWEN4_QUANT=GSQ-RCO-IQ3_XXS` serves the base below.
**From 2026-12-08 to 12-20 the qwen4 quant was ISTA's GSQ-RCO IQ3_XXS** (user decision, E4): 5.5% faster decode at equal
measured quality. `QWEN4_QUANT=UD-IQ3_XXS` serves Unsloth's again. Checked 2026-12-09: the Hugging Face files are still
the ones we have (`logs/qwen4/downloads/gsq-update-check-2026-12-09.md`).
**Swift Qwen4 (2026-12-19; the default since 2026-12-20):** `logs/qwen4/research-swift-qwen4-2026-12-19.md`.
- Recommended: ukisai's Swift GSQ-RCO IQ3_XXS (15.54 GB; its n-gram part is our file), at effort xhigh.
- Its profile: qwen4-hybrid, turbo-int4 KV, effort xhigh (dsh, and the server's default for requests naming none),
  quant-mind's DFlash2 draft (`SPLASH_DRAFT_MODEL`, `~/models/Swift-Qwen4-35B-A3B-Dflash2-Agent`; dari-ai's is
  `~/models/Qwen4-35B-A3B-DFlash2-Agent`; `SPLASH_DRAFT_MODEL=` returns to RadixArk's). The card's sampling (T 1.0,
  top_p 0.95, top_k 20, min_p 0, no penalties) and 262,144 context are what Splash already runs.
- Result 2026-12-20 (report §8): Swift 38/38 vs base 37/38, bench 26/28 both, Swift −19% wall time; same tok/s.
- Drafter round (report §9, stopped by the user at 23/28 tasks): quant-mind 130.5 decode tok/s vs RadixArk 119.8 and
  dari-ai 125.2 on the same 23 tasks; pass/fail differences are variance (a draft cannot change answers).
- Still owed: one GPU run with the new defaults (`MODEL_PROFILE=qwen4 scripts/auto-tests.sh --gpu`).
- Tests: `splash/tools/research/swift_qwen4_round.sh` (Swift vs base, RadixArk draft; `logs/qwen4/swift-round/`), then
  `splash/tools/research/swift_drafter_round.sh` (drafts on Swift; `logs/qwen4/swift-drafter-round/`; report §6–7).
- Not recommended: MLX 4-bit. Splash 1.7.7 accepts it, but it streams 1.5× the expert bytes on 24 GB. **`OPERATE.md` is the manual**: how to run, what
loads, every switch, the model files, where each log sits, and the tests.

**Use it.** Don't start a server while a test runs: test scripts call `scripts/stop.sh` between steps. A test run is
over when the newest `logs/qwen4/tuning/<ts>/progress.log` ends with `done; servers stopped`.

Recommended, the hybrid build (release kernels plus turbo-int4 KV, more memory for experts, and the only engine with
the compaction prompt fix below). Add `SPLASH_IDLE_STOP=30m` to free the GPU after 30 idle minutes:
```bash
MODEL_PROFILE=qwen4 SPLASH_ENGINE=qwen4-hybrid SPLASH_IDLE_STOP=30m scripts/qwen
```
The default, the upstream release with int8 KV, the same speed:
```bash
MODEL_PROFILE=qwen4 scripts/qwen
```
- One task headless: `MODEL_PROFILE=qwen4 SPLASH_ENGINE=qwen4-hybrid scripts/qwen run <dir> "<task>"`.
- Status: `MODEL_PROFILE=qwen4 scripts/qwen status`.
- Stop: `scripts/qwen stop`.
- Health checks: `MODEL_PROFILE=qwen4 scripts/doctor.sh`.
- Server only: `MODEL_PROFILE=qwen4 SPLASH_ENGINE=qwen4-hybrid scripts/serve-splash.sh`.

**What `scripts/qwen` loads.** It starts the server if it's down, via `scripts/serve-splash.sh` with the qwen4 profile
from `config/stack.env`:
- the model (ISTA GSQ-RCO IQ3_XXS since 2026-12-08, from `~/models/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS`, with its BF16
  n-gram table on the SSD and a 384M row cache; Unsloth UD-IQ3_XXS before) and the DFlash2 drafter;
- KV int8 (release) or turbo-int4 (hybrid);
- **262,144-token context** (131,072 before 2026-12-07; round 1 E3: ~0.1 GB, 66 expert slots);
- `--max-memory 18G` (capped at 16.8 GiB);
- one request at a time;
- a 64G persistent SSD prefix cache in `~/Library/Caches/Splash-1.7/prefix-cache`;
- weights kept loaded (`--idle-release off`);
- on qwen4-src/hybrid, `SPLASH_NO_THINK_KEEPS_PREFIX=1` (§9i);
- the idle-stop watchdog, only if `SPLASH_IDLE_STOP` is set.

Then `scripts/dsh-env.sh` reads `/status` and sets up dsh (§9i):
- The window is the server's whole limit.
- **Compaction lands just under the RAM-resident KV** (`context_bounds.resident` − 16,384). On hybrid turbo-int4 at
  18G that is 180,209 − 16,384 = ~163.8K tokens, instead of 114.7K, so sessions never spill KV to the SSD.
- The retained tail is 20,000 tokens (pi's `keepRecentTokens`).
- With `DSH_CONTEXT_MANAGER=1`, the qwen4 default, pi's context manager elides stale tool results before any summary.

Then it opens the dsh web UI (http://127.0.0.1:3090). Logs: `logs/splash/serve.log`, `logs/context-manager.jsonl`.
Effort reaches Qwen4 as `high`.

**dsh changes of 2026-12-09** (`DSH-REVIEW-2026-12-09.md`):
- pi's guard and house rules are enforced in dsh (`DSH_GUARD=1`, `OPERATE.md` "dsh guard").
- The runaway rescue no longer leaves thinking off for the rest of the session (the first web session ran 120 of 139
  requests without thinking), and the turn goes on after a rescue (review §5).
- `MODEL_PROFILE=qwen4 scripts/auto-tests.sh --gpu` is the whole Qwen4 test run: CPU checks, platform bench, doctor,
  accuracy eval and speed bench.
  First run 2026-12-09 (`logs/auto-tests/20261209-1039-qwen4-gpu/`): all pass. The default's first accuracy eval
  scored 37/38 (needle 12/12, multi-hop 3/3, short 22/23; miss: code-spiral). It ran with `--verify-rows` auto, so it
  is not yet the repeatable baseline of the accuracy round (item 2 below).

**Not loaded by default** (each waits on a measurement or a decision):
- the hybrid as default (accuracy round first);
- `SPLASH_MAX_MEMORY=16G` to give memory back (round 1: ~2% decode for 0.76 GiB);
- effort xhigh;
- ~~the ISTA GSQ quant~~: the default since 2026-12-08 (E4).

Off switches: `DSH_CONTEXT_MANAGER=0`, `DSH_COMPACT_IN_RESIDENT_KV=0`, `SPLASH_NO_THINK_KEEPS_PREFIX=0`,
`SPLASH_MAX_CONTEXT=131072`.

**Next session, in order:**
1. **Round 2, on the GPU, in your own terminal** (~40–50 min; §9i). Judge it with the README.md the run writes:
   ```bash
   splash/tools/research/qwen4_tuning_round2.sh
   ```
   It checks 160K staying in RAM at full decode speed (R1), the compaction prompt fix (R2: ~1 s vs ~75 s), and one real
   dsh session crossing the compaction point with the context manager (R3). The first run (20261207-111205) failed
   every server start on "missing metallib"; `config/stack.env` now pins `RUNTIME_METAL=1` for the qwen4 engines
   (§9i). The second (20261207-111850, `VERDICT.md` there) passed R1. The rerun (20261207-113310, `VERDICT.md` there)
   passed R2: the summary's first token took 0.35 s against 98.4 s at 178K. Its R3 found that dsh's token meter
   undercounts Qwen4 by up to 45%, so a one-step batch of 30 reads (211K) skipped compaction and spilled. The new
   calibrated meter fixes that (§9i). **R3 passed with it** (20261207-115459): 30 whole reads in two steps; before
   the third request the meter priced 228,974, so the context manager stubbed 12 reads (133,319 estimated against
   129,559 real); the request stayed resident, with no spill, no summary and both keys right. **Round 2 is done:
   all pass.**
2. **Accuracy round** (no server for the KL step):
   ```bash
   git -C splash/splash-qwen4 apply ../../patches/splash-1.7.7-teacher-logits-turbo-int4.patch
   ```
   ```bash
   scripts/stop.sh; scripts/kl-qwen4-kv.sh
   ```
   Then start each server in turn with `SPLASH_EXTRA_ARGS="--verify-rows all"` and run
   `scripts/eval-qwen4-accuracy.sh` against hybrid turbo-int4 and release int8; compare with `--compare`. Apply the
   decision rule in `logs/qwen4/research-accuracy-2026-12-06.md` §3.5.
3. **Decisions to ask the user:**
   - the hybrid as default;
   - the Metal Toolchain download (`xcodebuild -downloadComponent MetalToolchain`; the Xcode license is accepted now,
     but `metal` still needs it; after it, `RUNTIME_METAL=0` selects the offline build; §9i);
   - the memory cap and effort;
   - ~~the GSQ A/B~~: done, and GSQ is the default quant since 2026-12-08 (E4);
   - ~~~15.7 GiB of stale caches~~: deleted 2026-12-09;
   - an IT ticket;
   - the whole 256K window kept in RAM (2026-12-09; user said "Not now", so ask again before preparing it).
     Today only ~180,209 tokens of KV stay in RAM (5,632 pages of 32 tokens at turbo-int4, 5,920 B/token =
     1.067 GB), and dsh compacts at ~163.8K. The plan fixes that number from window and KV format: free memory
     doesn't change it (it was the same at 18G/16G/15G). Idea: size the expert store
     (`SPLASH_EXPERT_MEMORY` ≈ 9700M instead of auto 10,242 MiB) so the leftover ~0.49 GB (+2,560 pages) goes to
     KV and all 262,144 tokens stay in RAM. Compaction would then move to ~245.8K, avoiding the −17 to −20% decode
     measured when spilled at 200K. Expected cost ~1% decode, scaled from E5 (−0.76 GiB of experts = +2%).
     Untested: the leftover-to-KV direction is read from `StreamedMemoryPlan.cpp`, and L7 (11500M) only showed
     the reverse. Test: start hybrid GSQ with 9700M; read `/status` `kv_capacity_tokens`; bench 32K/125K/200K/240K
     against auto; run `NEEDLE_CONTEXTS=200000,240000 scripts/eval-qwen4-accuracy.sh`.
     Going past 256K (the model allows 1M) would spill. Not recommended.
4. **Code:** port PR #1005 and #991 (E6). E0 (decode-profile memory-governor limit) needs a fix before rerunning.
   Round 1 verdict: `logs/qwen4/tuning/20261206-185335/VERDICT.md`.

## 1. Goal and user decisions (in order)

The user asked to analyze and run `unsloth/Qwen4-35B-A3B-GGUF` on this Mac, use agents to research the best sweet
spot (Splash, "strata", llama.cpp or a hybrid), and keep context over 110K.

| # | Decision (user's words in quotes) |
|---|---|
| 1 | Quant: **UD-IQ3_XXS** ("I would prefer to apply UD-IQ3_XXS if possible"). UD-IQ2_M only as a fallback. |
| 2 | KV cache: "focus primarily" on **our TurboQuant research** (splash/TURBOQUANT.md), i.e. port turbo-int4. |
| 3 | Asked for a **TriAttention** research agent (github.com/WeianMao/triattention). The user's own hypothesis: Qwen4's GDN + QSA hybrid already compresses KV and has no uniform-RoPE layers, so it may not apply. |
| 4 | "**splash support. stop llama.cpp related task and focus on splash.**" The upstream llama.cpp track was stopped. |
| 5 | "yes, **download the drafter too**" (RadixArk/Qwen4-35B-A3B-Dflash2), plus a proposed flag set (section 4). |
| 6 | "if we need **Xcode/Homebrew** … make the preparation"; then chose "**release + Xcode**": run the 1.7.7 release tarball now, install Xcode for source builds. |
| 7 | "document all the thing possible then continue setting up" (this file). |

Standing preferences that apply (memory): reasoning effort stays xhigh/high; only long context (≥32K) speed matters;
judge by end-to-end agent wall time; document after every step; keep old paths switchable; ask before GPU runs unless
granted (here running the model was requested); while long tests run, stay silent and read logs after.

## 2. Machine facts found this session

- Apple M5 Pro, 16 GPU cores, 24 GB, macOS 27.0.1. Measured Metal budget with llama.cpp: ~18,186 MiB.
- **The user is not in sudoers** (IT-managed Mac; `sudo` attempts are reported to the admin). So there's no
  `sudo xcode-select`, no `sudo xcodebuild -license`, and no `iogpu.wired_limit_mb` change. Use
  `DEVELOPER_DIR=/Applications/Xcode.app/Contents/Developer` per command instead of xcode-select.
- Power: at the start it was on battery in Low Power mode (`powermode 1`). At handoff time it's on **AC with High Power
  (`powermode 2`)**. Check `pmset -g batt; pmset -g | grep powermode` before any timing.
- Homebrew splash is **1.1.0**, and the venvs of our source builds (`splash/splash-src`, `splash/dev-prefill-attn`)
  run on its Python (`/opt/homebrew/Cellar/splash/1.1.0/libexec/python/bin/python3.13`). **Do not
  `brew upgrade splash`**: the upgrade and its cleanup would break production Splash.
- `gh` CLI is not installed. Git over HTTP/2 to GitHub failed mid-clone ("curl 92 … CANCEL"); use
  `git -c http.version=HTTP/1.1`.
- Xcode: the user is downloading it from the App Store (not installed at handoff; `xcode-select -p` =
  CommandLineTools).

## 3. Model facts (model card + GGUF headers)

- Arch `qwen4exp`: 40 layers, hidden 2048, layout 10 × (3 × Gated DeltaNet → MoE, 1 × Qwen Sparse Attention → MoE).
  - QSA: 16 Q heads / 2 KV heads, head dim 256, RoPE dim 64.
  - Indexer: MQA, 4 query heads / 1 key head, dim 128, budget 2048 tokens (512 blocks).
  - MoE: 256 experts, 8 routed + 1 shared, expert width 512.
  - Gated residual: 4 branches.
  - 20B-value n-gram "PLE/engram" table (`per_layer_token_embd`, 128 × 160,003,584).
  - 1-layer MTP. Native context 1,048,576.
- Every quant is two files: the core (`-00001`) and the PLE table (`-00002`, IQ4_NL, 10.73 GiB, byte-identical across all
  quants up to UD-Q4_K_XL).
- UD-IQ3_XXS core 16.03 GiB. Tensor groups (from `logs/qwen4/research-quant-memory.md`):

  | group | GiB |
  |---|---:|
  | routed experts (3.52 bpw) | 13.20 |
  | DeltaNet | 0.83 |
  | QSA | 0.27 |
  | gated residual | 0.34 |
  | output | 0.39 |
  | MTP | 0.45 |

  Bytes read per token ≈ 2.70 GB.
- KV per token (10 QSA layers + indexer keys): ~13.6 KB int8/q8_0, ~7.2 KB 4-bit. About 1.4 GiB at 110K int8.
- Unsloth quality, mean KLD / top-1 agreement:

  | quant | mean KLD | top-1 |
  |---|---:|---:|
  | UD-IQ2_M | 0.108 | 88.0% |
  | UD-Q2_K_XL | 0.093 | 89.0% |
  | **UD-IQ3_XXS** | **0.076** | **90.0%** |
  | UD-IQ3_S | 0.066 | 90.7% |
  | UD-IQ4_XS | 0.053 | 91.8% |

- Recommended sampling: thinking T 1.0 / top_p 0.95 / top_k 20; reasoning effort xhigh/high/low/off via the template.

## 4. Engine: upstream Splash 1.7.7 (chosen)

- **Support verified in source**: Splash 1.7.7 (tag at commit `26e237f`, 2026-12-05) lists Qwen4-35B-A3B in its
  README and docs.
  - docs/models.md: `qwen4exp`, layout `Qwen4Exp.hpp`.
  - docs/internals.md: block indexer, `_kv2_g8_vt` kernels, PLE history.
  - docs/performance.md: 24 GB Macs stream routed experts and the 11.5 GB PLE table from the SSD
    (`--expert-memory`, `--ple-memory` auto).
  - The draft is `RadixArk/Qwen4-35B-A3B-Dflash2`.
  - Not verified: the claim (from the user's paste) that this was "PR #951" and the pasted benchmark figures. The
    shallow clone has no history to check them.
- **Release build** (runs now, no Xcode needed):
  - `splash/splash-1.7.7-release/splash-1.7.7-arm64-macos26/` is the tarball. It is the exact payload of the Homebrew
    formula; sha256 `22a2dd6e6be1d083ef8f7f3638a2b995109f7291e731ef553ad88020a720c69b` verified OK.
  - Wrapper: `splash/splash-1.7.7-release/splash` (`--version` → `Splash 1.7.7`).
- **Source tree** for kernel work: `splash/splash-qwen4`, a shallow clone of tag 1.7.7 on branch `turboquant-kv` (agent
  work, section 7).
- **Flag check against the 1.7.7 CLI** (user's proposed set):

  | flag | status |
  |---|---|
  | `--language-only`, `--max-memory`, `--max-concurrent-requests`, `--max-cache-disk`, `--persistent-cache`, `--idle-release`, `--activations {auto,bf16}`, `--max-context` | exist |
  | `--ple-memory 0` | **probably refused**: the parser takes auto, off (= load the whole table) or a size, and the engine refuses sizes below its floor. auto is used (a row cache of at most a 128K prompt's rows, streaming the rest from the SSD). |
  | the pasted command | has a blank line after `--max-memory 18G \`, which would cut the command; "19G" in the text vs "18G" in the command; a garbled "requests 1 … 64K" line |
  | `--default-temperature` | **gone** in 1.7.7. Use `--sampling-default temperature=…`; the default is the family's published sampling. |
  | `--kv-format` | **int8 \| bf16 only**: no turbo-int4 upstream |
  | `--expert-memory`, `--sparse-kv-memory` (KV blocks on the SSD with a RAM cache), `--state-format {fp32,bf16}`, `--reasoning-effort`, `--default-reasoning-effort`, `--disable-ane` | also exist |

## 5. Stack wiring done this session (uncommitted; the user's own uncommitted edits are in the same files)

- `config/stack.env`:
  - `MODEL_PROFILE=qwen4` → `SPLASH_MODEL=unsloth/Qwen4-35B-A3B-GGUF:${QWEN4_QUANT:-UD-IQ3_XXS}`, revision pinned to
    `85a51187d937d87d799be9a10fa30732ee31432c`.
  - BACKEND defaults to splash (llama also allowed, lithos refused).
  - New `SPLASH_ENGINE=release-1.7.7` (the qwen4 default) → `SPLASH_SRC=splash/splash-1.7.7-release`. It empties our
    engine-only knobs (draft tree, copy, head rows, temperature 0.6, draft scale, no-think prefix).
  - Sets the user's flags: KV int8, max-context 131072, max-memory 18G, max-concurrent-requests 1, SSD cache 16G,
    idle-release off.
  - New optional knobs, empty by default: `SPLASH_MAX_MEMORY`, `SPLASH_MAX_CONCURRENT_REQUESTS`,
    `SPLASH_EXPERT_MEMORY`, `SPLASH_PLE_MEMORY`, `SPLASH_SPARSE_KV_MEMORY`, `SPLASH_ACTIVATIONS`,
    `SPLASH_DEFAULT_REASONING_EFFORT`.
  - The default profile is verified unchanged (`qwen splash dspine …/dev-prefill-attn kv=turbo-int4 tree=1`).
- `scripts/serve-splash.sh`:
  - passes those optional flags only when set;
  - skips the "needs 16 GiB reclaimable" warning for release engines (1.7.x streams experts).
  - Stub dry run (`MODEL_PROFILE=qwen4 SPLASH_SRC=<stub> SPLASH_LOG_DIR= SPLASH_PERSISTENT_CACHE=0`) printed:
    `serve --model unsloth/Qwen4-35B-A3B-GGUF:UD-IQ3_XXS --served-model-name qwen3.8-27b-local --language-only --host 127.0.0.1 --port 8000 --no-webui --kv-format int8 --max-cache-disk 16G --revision 85a5118… --idle-release off --max-context 131072 --max-memory 18G --max-concurrent-requests 1`.
    With the real launcher, `--persistent-cache` is added too.
- `scripts/dsh-env.sh` and `scripts/status.sh`: the llama-only qwen4 dsh layer is gated on `BACKEND=llama`. On Splash,
  qwen4 uses the splash layer, whose window comes from the running server. status.sh prints a "qwen4 memory" row.
- `scripts/qwen`: comment now says Qwen4 runs on Splash 1.7.7.
- `README.md` section 35: usage, flags table, research pointers.

## 6. Downloads (HF hub cache, where Splash looks)

- Model: `hf download unsloth/Qwen4-35B-A3B-GGUF --revision 85a5118… --include "UD-IQ3_XXS/*"`, both files (26.76 GiB).
  - Log: `logs/qwen4/download-splash.log`, which ends with `exit=0` and a file listing when done.
  - At handoff: 17.0 of 26.8 GiB in `~/.cache/huggingface/hub/models--unsloth--Qwen4-35B-A3B-GGUF/blobs/*.incomplete`.
  - Slow, because it shares bandwidth with the Xcode download and runs without an HF token. A free read token, set by
    the user with `hf auth login`, would speed it up.
- Drafter: `hf download RadixArk/Qwen4-35B-A3B-Dflash2` → `logs/qwen4/download-drafter.log`. It was stuck at 64 MB.
  Splash fetches the draft itself at start if it is missing.
- **`hf` 1.27 does not resume a partial file from another run**: each process writes `<sha256>.<random>.incomplete`
  through Xet. On 2026-12-06 (08:42) the dead run's partials (10.05 + 9.21 GiB, checked: fully allocated, no zero
  windows) were resumed with HTTP byte ranges:
  `curl -C - -o <partial> https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/<rev>/UD-IQ3_XXS/<file>`. Then
  sha256 is checked against the blob name, the file is moved to `blobs/<sha256>`, and `hf download` is rerun to make
  the snapshot links. The script was `/private/tmp/claude-501/s/501267860380/scratchpad/resume_qwen4_download.sh`
  (log: `logs/qwen4/download-splash.log`).
  - Blob → file: `5dd9d1b3…` = `-00001` core (17,214,963,808 B); `419b9385…` = `-00002` PLE table (11,520,258,240 B).
- Drafter: **done** (`exit=0`, 754 MB, snapshot `cb9d9b21871526620506c9a6fb4d3f5ffff1bdc7`).
- Stale leftovers you may delete:
  - `/Users/abdul.rakib/models/Qwen4-35B-A3B-GGUF/.cache/huggingface/download/UD-IQ2_M/*.incomplete` (3.3 GiB);
  - the empty `UD-IQ2_M/`, `UD-IQ3_XXS/` and `engram/` folders there (from the first, local-dir download attempt).

## 7. Background agents at handoff (they die with the session; their docs keep progress)

1. **turbo-int4 → Splash 1.7.7**, in `splash/splash-qwen4`, branch `turboquant-kv`.
   - Docs: `splash/splash-qwen4/TURBOQUANT-1.7.md` (design + "Progress" section); patch
     `patches/0006-splash-1.7.7-turbo-int4-kv.patch`.
   - Plan: map 1.7.7's KV path for Qwen4, design turbo-int4 on the int8 layout (256-point Hadamard on K/V store and Q,
     rotate output back, clipped least-squares scale), implement behind `--kv-format turbo-int4` with int8
     bit-identical, build, test bit-exact against NumPy, and write the A/B commands for the user.
   - Build path: Xcode via `DEVELOPER_DIR` if installed and its license doesn't block, else port our runtime-Metal mode
     from patches/0003.
   - Why it matters: under `--expert-memory auto`, KV memory saved goes to resident experts, so fewer SSD reads per
     token.
2. **TriAttention research**, re-scoped to Splash 1.7.7 QSA and to the 27B on Splash 1.2.1. Report:
   `logs/qwen4/research-triattention.md`. Key angle to test: TriAttention scores used as a **residency policy** (which KV
   blocks stay in RAM vs `--sparse-kv-memory` on the SSD) instead of permanent eviction.

If those files are missing or partial in the next session, restart each agent from its brief above.

## 8. Research reports (finished)

- `logs/qwen4/research-quant-memory.md`: tensor groups per quant; memory at 110K–262K; levers ranked; Unsloth KLD;
  M5 Pro 307 GB/s decode ceilings (IQ3_XXS ~41–60 tok/s at 110–131K on llama.cpp, an estimate). The parser was in
  the old scratchpad (may be gone).
- `logs/qwen4/research-engines.md`:
  - "Strata" = Niko1221/Strata (Atomic Chat's engine; Qwen4 since 0.2.26; int8 KV only; Mac quality-checked only on an
    M5 Max). Optional A/B only.
  - Upstream Splash supports Qwen4 (this was the pivot). Our 1.2.1 can't be ported cheaply (30–50 days).
  - MLX: mlx-lm support only in draft PRs, no expert streaming, doesn't fit 24 GB.
  - llama.cpp: runs QSA as dense FA under a top-k mask and has no expert SSD tier, so IQ3_XXS barely fits.
  - Their Splash estimate for this Mac: 45–90 tok/s decode, 1,000–1,600 tok/s prefill at 32–124K (not measured
    here).

## 9. Stopped llama.cpp track (kept switchable, unfinished; don't delete without asking)

- `llama/llama-upstream`: ggml-org master `7f6ead1`, built with Metal (`logs/qwen4/llama-upstream-build.log`). Notes in
  `llama/QWEN4-LLAMA.md`, `logs/qwen4/llama-upstream-research.log`.
  - Finding: upstream llama.cpp already Hadamard-rotates quantized K/V (PR #21038, `src/llama-kv-cache.cpp` attn_rot;
    K over the full head, V over 64) and always rotates the indexer keys.
- `llama/llama-upstream-tq`: a worktree on branch `turboquant-kv` for an LSQ-scale q4_0 port. Its agent died, so it's
  partial or empty.
- qwen4 llama profile:
  - the `QWEN4_*` block in `config/stack.env`;
  - `scripts/serve-llama-qwen4.sh`, with dispatch from `scripts/serve-llama.sh`;
  - `scripts/bench-qwen4.sh`, `scripts/lib/bench_qwen4_requests.py`, `scripts/lib/stub_llama_server.py`,
    `scripts/test-qwen4-profile.sh`;
  - `config/dsh/qwen4.cordis.patch.yml`;
  - qwen4 lines in `scripts/stop.sh` and `scripts/doctor.sh`.
  Written by an agent that died mid-task, so treat them as untested.

## 9b. Status at 08:50 (2026-12-06): Qwen4 runs

- Downloads complete and sha256-verified: model in the HF cache at snapshot `85a5118…`, drafter at `cb9d9b2…`.
- **First start OK** (`scripts/qwen4-first-start.sh`, log `logs/qwen4/first-start/20261206-084548/`), with Defender at
  ~450% CPU, so the numbers are lower bounds:
  - ready in 45 s;
  - short code prompt: 137 tok/s decode;
  - 29K prompt cold: 14.9 s prefill (~1,950 tok/s), 77 tok/s decode;
  - follow-up: 0.1 s prefill (29,056 cached), 102 tok/s decode.
  - Experts: 68% resident (7,061 of 10,240 slots, 9.87 GiB); decode expert hit rate 97%.
  - PLE: on the SSD with a 198 MiB row cache.
  - KV resident capacity: 147K; spill to the SSD up to 753K.
  - `--max-memory 18G` is capped at 16.8 GiB.
- **dsh end to end OK**: `MODEL_PROFILE=qwen4 scripts/run-task.sh <dir> "<task>"` fixed a bug and ran the test in 21 s
  over 4 steps. dsh reads the window from /status `maximum_context_tokens` (131072), and the alias `qwen3.8-27b-local`
  is served.
- **Incident:** 1.7.7's root-wide cache quota deleted the 27B's persistent prefix caches (26.8 GiB, regenerable).
  Fixed with `SPLASH_CACHE_DIR` (release engines get `~/Library/Caches/Splash-1.7/prefix-cache`). The server was
  restarted with `--cache-dir` and verified: the old root keeps only the 361 MB Qwen4 namespace from the first start,
  which can be deleted.
- At this point the server is **running** on :8000 (`logs/qwen4/serve-qwen4.log`, `--idle-release off`). Stop it with
  `scripts/stop.sh` when done; the user wants the GPU free when it's idle.
- Long-context bench running (started ~08:55): `scripts/bench-qwen4-splash.sh`. It waits for Defender to be quiet (at
  most 20 min), then runs cold, follow-up and needle requests at 32K/64K/110K against the live server. Output:
  `logs/qwen4/bench/<ts>/summary.md`. Rerun the same way; `PROMPT_SIZES=…` changes the sizes.
- Agents resumed after the usage-limit stop: the turbo-int4 port (`splash/splash-qwen4`) and TriAttention
  (`logs/qwen4/research-triattention.md`).

## 9c. TriAttention verdict and the Xcode license (09:00)

- **TriAttention: reject for Qwen4. Not now for the 27B.** Report: `logs/qwen4/research-triattention.md`.
  - Qwen4's QSA rotates only 64 of 256 dims, and 12 of the 32 bands never complete a period inside 110K.
  - Query concentration is weak (median R 0.77, no head above 0.95).
  - QSA already attends 2,048 tokens per row; the indexer is the only cost that grows with context (~1% of decode,
    ~4% of prefill at 110K).
  - Eviction breaks the token-exact prefix cache. Splash 1.7.7 already keeps KV on the SSD with an exact hot-block
    cache.
  - 27B: in theory +23% decode at 64K and +45% at 110K, but only with prefix-cache-compatible page selection, which is
    weeks of kernel work.
  - The useful spin-off is **K1**, a config-only A/B on the release: resident KV vs `--kv-spill always` plus a larger
    `--expert-memory`. Freed KV RAM goes to experts (68% resident now). Script:
    `splash/tools/research/triattention_kill_qwen4_residency.sh`. About 1–1.5 h of GPU, and the live server must be
    stopped first. Optional K2 for the 27B: `splash/tools/research/triattention_kill_27b.sh`. Neither has run.
- **Xcode license.** Xcode finished installing around 08:55, `xcode-select -p` now points at Xcode, and its license is
  not accepted. That needs an admin: `sudo xcodebuild -license accept`, and the user has no sudo. It blocks every
  `/usr/bin` developer shim (`python3`, `git`, `make`, `clang`, `xcrun`) with "You have not agreed to the Xcode
  license agreements".
  - Fix in `config/stack.env`: when `xcrun --find clang` fails and `DEVELOPER_DIR` is unset, export
    `DEVELOPER_DIR=/Library/Developer/CommandLineTools`. Every stack script works again; verified python3 3.9.6 and git.
  - The user's own shells stay blocked until they add `export DEVELOPER_DIR=/Library/Developer/CommandLineTools` to
    `~/.zshrc`, or IT accepts the license.
  - Xcode's metal compiler is blocked too, so source builds keep using our runtime-Metal mode.
  - The first bench start (08:50) was killed because it had sourced stack.env before the fix. It was restarted at ~09:02.

## 9d. Long-context bench result (09:28)

- Log: `logs/qwen4/bench/20261206-090621/`. Table in README 35. int8 KV, Defender at ~200% CPU throughout, so the
  numbers are lower bounds.
- Prefill: 2,085 tok/s at 29K, 1,881 at 58K, 1,857 at 101K (cold). Decode: 84, 80, 78 tok/s cold; follow-ups 77–99.
  Follow-up prefill with the cached prefix: 1.0–1.3 s. DFlash2 acceptance: 38–45%.
- The needle was recalled (`QX-31ECD9` in the reasoning) but scored MISSED: the question had been appended after the
  unanswered summary question, and the 256-token cap was used up. `scripts/bench-qwen4-splash.sh` is fixed: the
  needle question replaces the summary question, it gets 512 tokens, the scorer checks the reasoning too, the token
  estimate is 3.7 characters per token (3.4 gave 101K for "110K"), and the follow-up's tool result comes from unseen
  files.
- KV at 131K is ~1.4 GB int8 (resident capacity 147,456 tokens = 1.63 GB). turbo-int4 can free only ~0.75 GB (≈500
  expert slots, 68% → ~73% resident, estimated). Expect a small prefill gain, little on decode (expert hit 97%).
- The turbo agent held its GPU tests until this bench exited.
- Next: true `PROMPT_SIZES=110000,128000` rerun with the fixed needle, then the turbo-int4 A/B with the same script.

## 9e. turbo-int4 port finished; wired into the stack; A/B started (09:49) — READ THIS FIRST

**Port (done by the agent, tests pass):** `splash/splash-qwen4`, branch `turboquant-kv`, commits 5ffb346 (build
without Xcode: runtime-compiled Metal), 2d8163f (turbo-int4), 678eba0 (doc). Patch: `patches/0006-splash-1.7.7-turbo-int4-kv.patch`
(= `git diff 26e237f HEAD`, 29 files). Design, KV path map and test log: `splash/splash-qwen4/TURBOQUANT-1.7.md`.
GPU check: `make -C splash/splash-qwen4 test-turboquant TURBOQUANT_PYTHON="<release python> -I -B"` (~9 s).
- Design in short: K and V rotate (WHT256 with random signs, the 1.2.1 r2 math) in the fused q/k-prepare store kernel
  after partial RoPE. The query rotates in the same kernel. The sparse gather unpacks nibbles into the int8 threadgroup
  stage, so everything after the gather is the int8 tile. A turbo sparse reduce rotates each output row back before
  the gate. The path commit moves 128-byte rows. The indexer (its own bf16 pooled keys) and DFlash2 are untouched.
- Bytes: int8 is 11,040 B per token (K/V 10,400 + index 640). turbo-int4 is ~5,920 B per token (K/V 5,280 + index).
  At 131K: ~1.45 GB → ~0.78 GB, so ~0.67 GB freed. `--expert-memory auto` gives experts whatever is left after the
  floors and resident KV, so the freed memory should become ~470 more expert slots (1.4 MiB each) automatically.

**Wiring verified by me (host side):** NativeArguments, main.mm usage, serve_options.py choices, PagedKv Layout (data
halved, scales = int8's slot, `valid()` allows turbo only for 256-dim SelectedBlocks with token-major values),
RuntimeResources (refuses other models at start; cache namespace gets a turbo-only line), Status (quantization/scale
fields), AttentionPlanning `kernelFormat` → `turbo_int4`, PagedAttention (turbo sparse reduce). The int8-query
attention (`q8q`) needs `!sparse && format == Int8`, so it can never run on Qwen4 or turbo. The Python server has no
other format assumption. An independent kernel-path review agent was still running at handoff; if its report is lost,
rerun that review: every format-dependent site in runtime/ → OK / REFUSED / BUG.

**Stack wiring added (uncommitted):**
- `config/stack.env`: `SPLASH_ENGINE=qwen4-src` → `splash/splash-qwen4`, KV defaults to turbo-int4, with the same
  flags and cache root as `release-1.7.7` (which stays the qwen4 default until the A/B decides). `SPLASH_KV_FORMAT=int8`
  gives the same build's baseline. The default 27B profile was verified unchanged.
- `scripts/serve-splash.sh`: no 16 GiB warning for qwen4-src.
- `scripts/stop.sh`: the server pattern now also matches the release tarball's Python
  (`splash/[^ ]*/(\.venv/bin/python|python/bin/python3) -u -P -m server.server`). Before, the release server never got
  the SIGINT that flushes its persistent cache.
- `splash/splash-qwen4/.venv`: made with no downloads, as
  `<release>/python/bin/python3.13 -I -m venv --system-site-packages .venv`, then
  `pip install --no-index -r install/requirements.txt`. The release Python has exactly the pinned versions. Then the
  stamp is written: `shasum -a 256 install/requirements.txt` into `.venv/.requirements-installed`. The launcher's
  `make install-environment` is then a no-op, and `make -j4 all` was up to date.
- Serve: `MODEL_PROFILE=qwen4 SPLASH_ENGINE=qwen4-src scripts/serve-splash.sh` (or through `scripts/qwen`).

**A/B (running at handoff, unattended):** `scripts/ab-qwen4-kv.sh` (new). Log `logs/qwen4/kv-ab-console.log`, results
`logs/qwen4/kv-ab/20261206-094912/summary.md`, one directory per arm.
- Arms: qwen4-src int8, qwen4-src turbo-int4, release-1.7.7 int8.
- Per arm: the start-log memory lines (expert slots resident, KV resident/spilled, PLE), two short-prompt decode
  probes, then the fixed bench at 32K/110K/125K (needle at 125K), plus /status and swap before and after.
- Servers are stopped at the end.
- Compare turbo against int8 on the same build. The release arm measures what the missing Xcode offline metallib costs:
  the source build runs runtime-compiled Metal with no host-step metallib ("awake host steps run as plain ones").
- If it died mid-run, rerun the same command; `ARMS=` and `PROMPT_SIZES=` narrow it.

**Findings for further optimization:**
- Experts are the only big memory variable. From the GGUF header (`splash/tools/gguf_tensor_types.py FILE.gguf`, a stdlib header
  reader):
  - experts ~13.9 GB (40 layers × 256; IQ3_XXS/IQ3_S on most layers, IQ4_XS/Q4_K on 9–17 of them);
  - always-loaded weights ~3.2 GB;
  - BF16 only 67.5 MiB, so `--weights auto` saves ~34 MiB: not worth it;
  - the PLE table, 11 GB IQ4_NL, is the second file.
- `--activations` already resolves to bf16 for this model: no lever.
- Decode expert miss estimate: 3% of ~1,600 expert uses a step is ~48 SSD reads × 1.4 MB, which may be ~10 ms of a
  ~30 ms step. So more resident experts (turbo-int4, K1) may help decode too, not only prefill (70% hit). Check this
  against the A/B.
- K1 (TriAttention spin-off, NOT run, ask the user first): `--kv-spill always` exists only as an engine validation
  flag. `splash/tools/research/triattention_kill_qwen4_residency.sh` passes it through a wrapper engine plus a larger
  `--expert-memory`. Combined with turbo, the spilled KV is half the SSD traffic.
- Xcode 27.2 is installed (the user says to use it if it helps), but its license is unaccepted, which needs an admin
  (`sudo xcodebuild -license accept`; the user has no sudo). Once accepted, splash-qwen4's Makefile builds the offline
  -O3 metallib and host-step metallib by itself. The Metal toolchain component may also need
  `xcodebuild -downloadComponent MetalToolchain`. Ask the user/IT; never bypass the license.
- Still pending from the user: the K1 go-ahead, and deleting `~/Library/Caches/Splash/weights` (12 GB) and the stale
  UD-IQ2_M partial.

**Next session:** read `logs/qwen4/kv-ab/20261206-094912/summary.md`. If turbo matches int8 on the needles and isn't
slower, make `qwen4-src` the qwen4 default engine (`_default_engine` in stack.env), and record the numbers in README 35,
this file and memory. Then decide on K1 and the Xcode license with the user.

## 9f. KV A/B result (10:04)

**KV A/B result (2026-12-06 09:49–10:04, `logs/qwen4/kv-ab/20261206-094912/`).** AC power, High Power mode,
Defender at 170–225% CPU. One run per arm, sampling at the model's default temperature, so ±10% is noise.

| | src int8 | src turbo-int4 | release int8 |
|---|---:|---:|---:|
| routed experts resident | 7,061 (68%), 10,302 MiB store | **7,496 (73%)**, 10,910 MiB | 7,061 (68%) |
| resident KV capacity | 147,441 tokens | **163,825** | 147,441 |
| hot block cache (spilled KV) | 487 MiB | 330 MiB | 487 MiB |
| short prompt decode, code / explain | 152.7 / 105.4 tok/s | 134.1 / 130.7 | 152.4 / 118.1 |
| 32K cold: prefill / decode | 15.1 s / 82.8 | 17.2 s / 83.2 | 16.1 s / 84.4 |
| 110K cold: prefill / decode | 58.5 s / 82.7 | 58.8 s / 89.0 | **55.6 s** / 84.9 |
| 125K cold: prefill / decode | 79.1 s / 72.1 | 70.6 s / 80.2 | **65.3 s / 90.1** |
| follow-up (+2K) at 32K / 110K / 125K | 1.1 / 1.4 / 1.6 s | 1.2 / 1.2 / 1.4 s | **1.1 / 1.1 / 1.1 s** |
| needle at 125K, 50% depth | found | found | found |

- **turbo-int4 vs int8, same build:**
  - **Memory:** +435 experts resident (68% → 73%) and +16K tokens of resident KV.
  - **At 125K:** prefill +12% and decode +11%. (Correction, §9h / tuning round: decode time per step was the same; the gain came from draft acceptance in that run.)
  - **At 110K:** about even.
  - **At 32K:** prefill -12% (the rotations' cost, or noise).
  - **Quality:** the needle was recalled at 125K. The kernel tests (`TURBOQUANT-1.7.md`) give attention cosine 0.99999
    against its own reference.
- **The release beats both source arms at 110–125K** (prefill 5–20% faster, follow-ups a flat 1.1 s). The source build
  compiles its Metal at runtime and has no host-step metallib, because Xcode's license is unaccepted. So the qwen4 default
  stays `release-1.7.7` for now, and turbo-int4 is opt-in (`SPLASH_ENGINE=qwen4-src`).
- **Next optimization (no Xcode needed):** a hybrid backend. Load the release's precompiled `engine/splash.metallib`
  (101 MB) and `host-step.metallib` (the same 1.7.7 sources, commit 26e237f) for every stock kernel, and runtime-compile
  only the turbo-int4 kernels. `MetalBackend.mm` already resolves functions per library (`libraryDefining`,
  `librariesByFunctionName`), so it's a small change. Expected: release speed plus turbo's memory, so the 125K decode
  and prefill gains on top of the release's. Alternatively an admin accepts the Xcode license, and the Makefile builds
  the offline metallib itself.

- The A/B left no server running (`scripts/stop.sh` at the end).
- **Kernel-path review (independent, read-only): no bugs.** It found 66 format-dependent site groups (53 host, 12
  kernel, 1 server). Verdicts: 22 OK paths and 4 REFUSED (unreachable: dense page loop, relative attention,
  dimension-major values, non-sparse models), and nothing is silently treated as int8 or bf16. Covered: the store,
  query rotation, sparse split and located split, the gather (sign-extend math checked), every reduce including
  `_table16`, path commit, rollback, page geometry, memory planning, SSD spill records (2,112 B), history staging,
  the hot block cache, persistent-cache identity (no cross-restore either way), the indexer, page copies, and DFlash2.
  Notes, none of them bugs:
  - The guard is by layout, so Qwen3.8-Flash-Next is admitted too (as designed).
  - The server doesn't gate the flag; the engine refuses other models after compiling kernels, which wastes time on a
    runtime-Metal build.
  - The turbo scale can be negative (every reader multiplies it).
  - Missing variants (`_sinks`, `_nope`) would fail loudly at pipeline creation.
- Decide with the user: build the hybrid metallib (recommended), K1, or the Xcode license through IT.

## 9g. Hybrid backend built: `SPLASH_ENGINE=qwen4-hybrid` (15:45) — READ THIS FIRST

The user said "Yes, build hybrid". It's done and verified at kernel level; the A/B started at ~15:50.

- **Root cause found for the release's lead.** Both source-build A/B arms logged `Metal host steps run without keeping the
  GPU awake (unable to read metallib .../splash-qwen4/build/host-step.metallib ...)`; the release did not. A runtime-Metal
  build makes no `host-step.metallib` (Makefile note), so the GPU spin that keeps it awake through short host steps
  (streamed expert loads during decode, `MetalBackend.hpp` ~228) never ran, and the work after each step started late.
  That fits the gap growing with context (more expert misses per step at 125K).
- **Change (uncommitted in splash/splash-qwen4, recorded as `patches/0007-splash-1.7.7-hybrid-prebuilt-metallib.patch`):**
  `runtime/metal/MetalBackend.mm` only.
  - New environment variable `SPLASH_PREBUILT_METALLIB` (`kPrebuiltMetallibVariable`). When `build/splash.metallib` is a
    directory of runtime sources and it's set, the backend loads that offline-compiled metallib as `library`, takes
    `host-step.metallib` from beside it, and keeps the sources directory (`kernelSourceDirectory`).
  - `libraryDefining(name)`: a function the prebuilt metallib defines comes from it; the first function it lacks
    compiles the source directory once (`std::call_once`, `compileFunctionsPrebuiltLacks`), keeps only the libraries of
    missing functions and logs `Metal compiled N functions the prebuilt metallib lacks from ...`. With int8 KV nothing
    compiles. Offline builds and plain runtime builds behave as before.
  - Without the variable a runtime build is unchanged, so `qwen4-src` stays the pure runtime arm.
- **Verified:**
  - `build/turboquant/prebuilt_library_probe` (new, `dev/tests/turboquant/prebuilt_library_probe.mm`): the release
    metallib has 2,757 functions, our sources 2,768. Only in sources: exactly the 11 `attention_turbo_int4_*`
    functions (from `shared__attention_qkv`, `shared__kv_path_commit`, `shared__sparse_attention`). Only in the
    metallib: none. Base commit 26e237f is tag `1.7.7`. Compiling all 42 sources took 52 s the first time and 0.15 s
    after (macOS caches compiles).
  - The turbo kernel suite through the hybrid path (`SPLASH_PREBUILT_METALLIB=<release>/engine/splash.metallib
    build/turboquant/turbo_int4_kv_test build/turboquant/kernels-branch build/turboquant/out/hybrid store|attention|commit`
    plus the NumPy checks): all PASS, same figures as the source build (store bit-exact; attention cosine 0.99999 vs its
    own reconstruction; commit PASS).
  - base-bits: the release's precompiled INT8/BF16 kernels give byte-identical output to kernels runtime-compiled
    from 1.7.7 (`cmp out/base/base_bits.bin out/hybrid/base_bits.bin`).
  - `make -j4 all` is clean with `-Werror`.
- **Stack wiring:**
  - `config/stack.env`: new engine `qwen4-hybrid` = splash/splash-qwen4 with KV defaulting to turbo-int4 and
    `export SPLASH_PREBUILT_METALLIB=<release>/splash-1.7.7-arm64-macos26/engine/splash.metallib`.
    The case unsets the variable first, so `qwen4-src` and `release-1.7.7` never inherit it.
    The qwen4 default is still `release-1.7.7` until the A/B decides.
  - `scripts/serve-splash.sh`: the 16 GiB warning is skipped for `qwen4-*`.
  - `scripts/ab-qwen4-kv.sh`: its header documents the hybrid arms.
- **A/B result (15:47–15:59, `logs/qwen4/kv-ab/20261206-154703/`):**
  `ARMS="qwen4-hybrid:turbo-int4 qwen4-hybrid:int8 release-1.7.7:int8" scripts/ab-qwen4-kv.sh`. AC power, High Power
  mode, Defender quiet (1–3% CPU at each bench's end). One run per arm, so ±5% is noise.

  | | hybrid turbo-int4 | hybrid int8 | release int8 |
  |---|---:|---:|---:|
  | routed experts resident | **7,496 (73%)** | 7,061 (68%) | 7,061 (68%) |
  | resident KV capacity | **163,825 tokens** | 147,441 | 147,441 |
  | short prompt decode, code / explain | 135.8 / 117.0 tok/s | 151.2 / 110.0 | 151.2 / 109.1 |
  | 32K cold: prefill / decode | 15.0 s / 85.2 | 15.0 s / 84.0 | 15.0 s / 85.1 |
  | 110K cold: prefill / decode | 56.1 s / 86.8 | 56.7 s / 85.2 | 54.6 s / 89.1 |
  | 125K cold: prefill / decode | 62.5 s / **96.9** | 63.9 s / 85.4 | 62.6 s / 90.0 |
  | follow-up (+2K) at 32K / 110K / 125K | 1.1 / 1.1 / 1.1 s | 1.1 / 1.1 / 1.1 s | 1.1 / 1.1 / 1.1 s |
  | needle at 125K, 50% depth | found | found | found |
  | ready after | 51 s (see below) | 10 s | 5 s |

  - **The hybrid closed the gap:** hybrid int8 is within 2–5% of the release, so the kernels and host steps now match.
    Hybrid turbo ties the release on prefill and follow-ups, and decodes 7.7% faster at 125K (Correction, §9h / tuning round: decode time per step was the same; the gain came from draft acceptance in that run.). It also keeps turbo's
    memory: +435 experts and +16K tokens of resident KV.
  - **Before and after for turbo-int4, at 125K:** prefill 70.6 → 62.5 s, decode 80.2 → 96.9 tok/s, follow-up
    1.4 → 1.1 s. The morning run had Defender busy, but the release control moved only 65.3 → 62.6 s and 90.1 → 90.0, so
    roughly 7% of the prefill gain and nearly all of the decode gain come from the hybrid.
  - **Start:** the first arm waited for macOS to free memory. The engine retries its start in-process (`main.mm`
    ~345), and swap grew 0.75 → 4.2 GB. The morning run's first arm was slow the same way. The fourth attempt reached
    warm-up and compiled the sources lazily: 25 s, the first compile for this binary. The fifth found them cached
    (1 s) and served. Later starts should be ~10 s, but that's not measured.
  - **Quality:** turbo-int4's attention against exact has mean cosine 0.989 (int8 0.9997; kernel suite); the needle
    was found at 125K in both A/Bs.
  - **Default:** the qwen4 default is still `release-1.7.7`. Switching to `qwen4-hybrid` is the user's call (asked
    at 16:00).

## 9h. Tuning round: "make it faster and more usable" (started ~16:20)

User request: analyze the whole Qwen4 setup and make it faster and more usable, using internet research and multiple
agents for more with less memory, bigger performance and accuracy; more SSD space is allowed (141 GiB free).
- Four agents ran in parallel, none using the GPU. Their reports:
  - `logs/qwen4/research-web-tuning-2026-12-06.md`: model card, quants, Splash releases, MoE offload, speculative
    decoding, KV quantization.
  - `logs/qwen4/research-engine-levers-2026-12-06.md`: time breakdown, memory split, levers with file:line, ranked
    experiments.
  - `logs/qwen4/research-accuracy-2026-12-06.md`, plus `scripts/eval-qwen4-accuracy.sh`: needle, multi-hop, checkable
    tasks; KV precision options.
  - `logs/qwen4/research-usability-2026-12-06.md`: the dsh flow, idle stop, SSD cache size, small script fixes.
- Then: one experiment plan; GPU runs one at a time (I run them); apply the winners to the qwen4 profile. Downloads
  (new quants or Splash releases) and deletions (stale `~/Library/Caches/Splash/weights`, 12 GB) need the user's OK.

**Status (~18:45):** web research and usability are done. The engine-levers and accuracy agents hit the usage limit
and were resumed after the reset; their reports are pending.

**Web research, `logs/qwen4/research-web-tuning-2026-12-06.md`** (8 ranked items, URLs for every claim):
1. **Make `qwen4-hybrid` with turbo-int4 the qwen4 default.**
   - vLLM's recipe and launch blog say Qwen4 was trained (QAT) for a native 4-bit NVFP4 KV cache.
   - llama.cpp on Qwen4 measured KLD 0.081 with q4_0 KV vs 0.078 with f16, and long-context tests at 99–111K pass.
   - Counter-evidence: Splash PR #924 measured Qwen3.8-Flash-Next (same family) with rotated 4-bit KV at ~2.7× int8's
     KL. So measure Qwen4 itself with Splash's `teacher-logits` tool at 32K/110K before trusting it.
2. **A/B a quant with smaller experts.** This is the biggest decode lever: Splash's docs say each extra GiB of expert
   store gives 11–23% decode on 24 GB Macs.
   - Candidate: ISTA-DASLab `Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS` (15.54 GB, published 2026-12-06). Routed experts are
     11.28 GiB vs 13.20 GiB for UD-IQ3_XXS; the publisher reports 99.6% of BF16 on AIME25, GPQA and LiveCodeBench.
     Nobody has compared its KLD with Unsloth's.
   - Estimate: decode +15–30% and prefill −5–8% at 110–125K.
   - It must be served from a local folder with our IQ4_NL PLE table (`--model` fails on its split names, Splash
     issue #1003).
   - Downloading it needs the user's OK. The fallback is UD-IQ2_M (partly downloaded).
3. **Don't move to a bigger quant.** IQ3_XXS is within noise of the 4- to 8-bit quants on task benchmarks, and bigger
   experts mean fewer resident ones.
4. **More memory for experts through settings:** keep the elastic store at its cap (close apps), run K1 (explicit
   `--expert-memory`, KV on the SSD). `iogpu.wired_limit_mb` needs sudo, so it's IT only.
5. **Port Splash PR #1005 change 1:** read each PLE table row as an aligned 4 KiB block in `SourceRowReader::read`.
   Upstream measured decode +2–7% on a cold table (always our case), with identical output.
6. **Fix known Qwen4 agent failure modes in dsh:**
   - `<|endoftext|>` inside open thinking silently ends a turn (Splash issue #978, ~1–2% of long thinking turns).
     Detect a stop with empty content and no tool calls, then retry; normalising the tool schemas also helps.
   - Send the card's non-thinking sampling on effort-`none` requests (T 0.7, top_p 0.8, top_k 20, presence 1.5).
   - The effort mapping (`high` reaches Qwen4 natively as high).
   - dsh's `maxTokens: 16384` vs 20–45K-token reasoning turns.
7. **Port PR #991** (−0.5% prefill, identical output).
8. **Housekeeping:** Defender and Time Machine exclusions (IT), and keep `--cached-states int8`.
- **Not worth it:** `--ple-memory off`, `--activations auto`, the MTP head (Splash doesn't read it, and DFlash2 is
  better), the looped adapter, switching engines.
- **Context:** Splash 1.7.7 is still the latest release (same commit as upstream main). Our 85–97 tok/s at 110–125K is
  the best published figure for this model on a 24 GB Mac (llama.cpp gets 30–44).

**Usability, `logs/qwen4/research-usability-2026-12-06.md`.** Seven small edits, verified: `bash -n` passes, profile
resolution is unchanged (the 27B default, and qwen4 → release int8), and the 27B status/doctor output is identical.
Undo all with `patch -R -p1 < logs/qwen4/research-usability-2026-12-06.diff`.
- **E2, `scripts/idle-stop.sh`:** idle stop watched `steps.jsonl`, which 1.7.x engines don't write, so it could stop a
  busy Qwen4 server. It now watches `serve.log` whenever a 1.7.x engine runs (`splash_engine_without_step_log_running`
  in `scripts/lib/system.sh`).
- **E1, `scripts/lib/system.sh`:**
  - The process check now matches the launcher and the release's bundled-Python server.
  - New `warn_if_running_splash_differs`: a warning, never a stop, when the running server's model or KV format
    differs from the config.
- **E1/E3, `system.sh` and `serve-splash.sh`:** for 1.7.x the misleading "needs ~16 GiB" note becomes a start banner
  with the real ready time (5–50 s).
- **E4, `scripts/status.sh`:** 1.7.x rows: experts, PLE table, KV room, GPU memory, SSD cache use and hit rate. Last
  activity now comes from `serve.log`.
- **E5, `scripts/doctor.sh`:** Splash 1.7.x checks instead of the llama checks for qwen4; int8 KV is no longer flagged
  there.
- **E6, `config/stack.env`:** `SPLASH_ENGINE=qwen4-*` alone selects the qwen4 profile when `MODEL_PROFILE` is unset
  (line 25).
- **E7, `scripts/qwen`:** help text.

Usability items not fixed:
- **F1, the biggest:** compaction and runaway-guard requests use reasoning `none`. Qwen4's template names the effort in
  its first system line, so the cached prompt can't be reused, and each compaction re-reads the whole prompt: ~57–62 s
  at 115K instead of ~1 s. Fix: port `SPLASH_NO_THINK_KEEPS_PREFIX` to `splash/splash-qwen4/server/frontend.py`, or
  A/B compaction at high effort.
- **F3:** effort `high` vs the 27B's effective xhigh. That's the user's call.
- `scripts/test-qwen4-profile.sh` is stale (expects the old llama default) and starts a stub server, so it wasn't run.

**SSD:**
- The 16G quota covers the whole Splash-1.7 cache root, so engines evict each other's prefixes. Recommended:
  `SPLASH_CACHE_DISK=48G`, or 32G with one engine.
- More SSD doesn't help KV spill at 131K: resident KV already fits.
- Removable with the user's OK, ~15.7 GiB: `~/Library/Caches/Splash/weights` 12 GB, the UD-IQ2_M partial 3.3 GiB, the
  old namespace `2b538…` 372 MB, and optionally namespace `fee0…` 6.2 GiB.
  DONE 2026-12-09 (user's disk cleanup): weights, the UD-IQ2_M partial and `~/Library/Caches/Splash/prefix-cache/2b538…`
  deleted (`fee0…` was already gone). The same cleanup removed the old Qwen3.6 models, ~/.mtplx, ~/models/qwen3.8-ridge,
  ~/models/Qwen3.8-27B-GSQ-RCO-IQ2_S.gguf (non-MTP), HF Ternary-Bonsai dspark and incoai DFlash2, all LM Studio models
  and ~/.cache/lithos-metal/packs (BACKEND=lithos repacks on its next start). Free space 51 → 313 GiB.
  A second pass removed pi-agent's Q8 sources, R2 and the DaisyRose-pi Q8 (logged in pi-agent/PROGRESS.md): 404 GiB free.

**Engine levers, `logs/qwen4/research-engine-levers-2026-12-06.md`** (time breakdown, 22-row lever table with file:line,
9 code items, experiments E0–E9 with exact commands).

Where the time goes at 110–125K:
- **Decode** takes 22.1–24.1 ms per cycle at 2.1–2.5 tokens per cycle, flat from 32K to 125K. Estimated split:
  - DRAM weight streaming, ~3.6 GB per cycle: 65–70%;
  - 41 host-step round trips per cycle: ~1.2–2.5 ms of idle GPU;
  - SSD misses: 2–3 per cycle, ~0.5 ms;
  - the PLE stage is mostly hidden, and attention plus the indexer are ~1%.
- **Prefill** is compute-bound at ~2,000 tok/s; its expert reads overlap compute.
- **Follow-ups** take ~1.05 s, compute-bound.

**Correction, checked by me from `logs/qwen4/bench/2026120615{4816,5156,5536}/requests.jsonl`:**
- ms per decode cycle is the same in all three arms. At 125K cold: hybrid turbo 23.1, release 23.6, hybrid int8 24.1.
  At 110K cold: 24.2 / 23.5 / 25.4.
- The "+7.7% decode at 125K" (and the morning's "+11%") came from tokens per cycle in those runs (2.24 vs 2.12 / 2.05),
  i.e. draft acceptance under sampling, not faster steps.
- Expert hit rate is already 99.6%, so more resident experts barely help: turbo's +0.64 GB store changed ms/cycle by
  −0.5%. The docs' "+11–23% per GiB" applies to low-residency setups.
- **So turbo-int4's real benefit here is memory headroom, not speed.** The decode levers left are fewer bytes per cycle
  (quant), more tokens per cycle (acceptance), and host-step boundaries (C1).

Expert-store memory per lever:
| Lever | Effect |
|---|---|
| `SPLASH_MAX_MEMORY=16G` | frees 0.82 GB (68% resident; predicted decode −1 to −3%) |
| `SPLASH_MAX_MEMORY=15G` | frees 1.89 GB (61%; −4 to −8%) |
| `SPLASH_MAX_MEMORY=14G` | frees 2.96 GB (not recommended) |
| `SPLASH_EXPERT_MEMORY=11500M` | +0.62 GB store, taken from resident KV |
| 256K context | costs ~0.1 GB |
| GSQ quant | the same speed with 0.9–1.6 GB freed, or about +3–6% decode (engine estimate; web estimate +15–30%, which the residency data don't support) |
| idle release | frees ~16.8 GB while idle |
| bigger SSD cache | 0 RAM |

Experiments (engine agent's order):
- **E0:** decode-profile census, 15 min of GPU, no server. Measures the host-step boundary cost and decides C1.
- **E1:** make the hybrid the default.
- **E2:** `SPLASH_CACHE_DISK=64G` plus a multi-session reuse probe (`splash/tools/research/qwen4_cache_reuse_probe.py`).
- **E3:** `SPLASH_MAX_CONTEXT=262144` (~0 memory).
- **E4:** the GSQ quant (needs a download).
  - **Checked on 2026-12-08, with no weights downloaded: Splash 1.7.7 accepts it.**
    - Method: the 16 MB header of `Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf` was padded to full size as a
      sparse file. An APFS clone of Unsloth's `UD-IQ3_XXS-00002-of-00002.gguf` (the IQ4_NL n-gram table, its only
      tensor) was renamed as part 2.
    - Result: `install.local.prepare_local_model` (the engine's model check) prepared it in 19.5 s, as family
      Qwen4-35B-A3B with the RadixArk DFlash2 draft and `quantizable_weights: true`.
    - Header against Unsloth's: the same 911 tensor names and shapes, including the 30-tensor MTP head;
      `split.tensors.count` is 912 in both, so Unsloth's n-gram part fits.
    - Metadata: GSQ lacks `tokenizer.ggml.clean_spaces`, which Splash doesn't read. Its chat template renders a past
      assistant turn to the same text.
    - Sizes (GiB, Unsloth → GSQ): routed experts 13.20 → 11.28; dense 2.10 → 1.78; token table IQ4_NL 0.27 → BF16
      0.95, which loads as stored under either `--weights`; MTP head 0.45 in both.
    - **N-gram table (user, 2026-12-08): use GSQ's own BF16 table, not Unsloth's IQ4_NL one.**
      - The card recommends `ngram/Qwen4-35B-A3B-ngram-BF16.gguf` (40.96 GB). It is the checkpoint's table copied
        unchanged, and every result on the card was measured with it. `…-ngram-Q8_0.gguf` (21.76 GB) is the
        smaller option.
      - Both headers: one tensor, `per_layer_token_embd.weight` (128 × 160,003,584), with `split.*` keys.
      - With the BF16 table as a sparse part 2, `prepare_local_model` again accepted it (25.8 s).
      - Splash streams it from the SSD: GSQ has no `prism.hadamard.*` rotation keys, which would force it into RAM.
      - The one RAM cost is the row cache. Auto reserves 2,097,152 rows, which today's IQ4_NL table holds in
        208,142,336 bytes (~99 B a row, 72 of them data). A BF16 row is 256 B, so auto takes ~566 MiB, ~370 MiB
        more, out of the 18G budget.
      - Round 2's own table stats decide the size:
        - At 2.1M rows the cache never evicted, and its biggest set was 998,561 rows (R1, 160K).
        - The PLE stage took ~2% of decode (0.49 s over 921 cycles).
        - Its misses were first reads of new n-grams, which no cache size avoids.
        - The expert store is worth 11–23% decode per GiB (Splash docs).
      - So `SPLASH_PLE_MEMORY=384M`: 1.42M BF16 rows, 1.4× that peak, +185 MiB over today. The ~180 MiB more that
        auto would take goes to the experts. (The user offered the full 370 MiB if it helped; the data say it
        wouldn't.) The A/B's `/status` `streamed_table.evictions` and `hit_rate` say whether to raise it.
      - SSD reads stay the same count of small random reads: ~1.1M rows for a 128K prompt, 282 MB at BF16 against
        79 MB.
    - Plan: download part 1 (15.54 GB) and the BF16 table (40.96 GB), 56.5 GB in all, leaving ~74 GB free, to
      `~/models/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS/`. Link the table as `…-IQ3_XXS-00002-of-00002.gguf`, then serve with
      `--model-dir` (no `--revision`; `--model` stays the API name) and `SPLASH_PLE_MEMORY=384M`. The first start
      reads both files once for their digest. Then A/B decode and prefill at 110–160K, and KL against Unsloth with
      `teacher-logits`.
    - **Wired (2026-12-08):** `QWEN4_QUANT=GSQ-RCO-IQ3_XXS` selects it, with BACKEND=splash only (BACKEND=llama
      refuses).
      - `config/stack.env` sets `SPLASH_MODEL=ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF:IQ3_XXS`, the new
        `SPLASH_MODEL_DIR` (part 1's path), no revision and `SPLASH_PLE_MEMORY=384M`.
      - `scripts/serve-splash.sh` passes `--model-dir` and refuses a missing file or a set `SPLASH_REVISION`.
      - `scripts/doctor.sh` checks part 2.
      - The default (`UD-IQ3_XXS`, Unsloth from the Hub) is unchanged.
      - Download: `logs/qwen4/downloads/gsq-iq3xxs-44ffdcf.{log,sha256}` (commit 44ffdcf, expected SHA-256s).
    - **Downloaded and checked (2026-12-08, 10:45–11:03):**
      - `hf download` took 15 min; its task's "exit 1" was the wrapper's `status=` (read-only in zsh), noted in the log.
      - `shasum -a 256` matched both files (`…verify.log`). The BF16 table is hard-linked as part 2.
      - `python -m install.local --models install/models --language-only`, the launcher's own preparation, took 32.4 s:
        `install/models/.resolved/7569f9e6…`, family Qwen4-35B-A3B, draft RadixArk cb9d9b2. Its digests equal the
        Hub's. The server's first start reuses it.
      - `scripts/doctor.sh` passes the local model, part 2 and the 384M cache.
      - Free disk: 70 GiB.
      - `scripts/ab-qwen4-kv.sh` arms take a quant third. Each arm's summary prints the PLE cache's evictions and hit
        rates.
    - **Next: the A/B, on the GPU, in the user's terminal:**
      `ARMS="qwen4-hybrid:turbo-int4:UD-IQ3_XXS qwen4-hybrid:turbo-int4:GSQ-RCO-IQ3_XXS" PROMPT_SIZES=32000,110000,160000 scripts/ab-qwen4-kv.sh`
      - Judge: the start log's resident experts; short and long decode tok/s; prefill; the needle; draft acceptance;
        PLE evictions.
      - Then quality: NLL of the same text per quant (`KL_MODEL_ROOT=<prepared dir> scripts/kl-qwen4-kv.sh`, one
        format).
    - **A/B run (2026-12-08 11:05–11:15, `logs/qwen4/kv-ab/20261208-110543/VERDICT.md`): GSQ is faster at decode.**
      Same engine (qwen4-hybrid, turbo-int4), one sample each, Unsloth first.
      - Decode: **22.71 against 24.02 ms per cycle (−5.5%)**, faster in 7 of 9 requests; the gain is smallest at 160K.
        Overall 113.7 against 100.7 tok/s, which includes noisier draft acceptance (2.58 against 2.42 tokens a cycle).
      - Experts in RAM: 77% against 72% (7,964 against 7,430 slots), although the store is 576 MiB smaller because of
        the BF16 token table and the 384M PLE cache.
      - Prefill: equal (~1,940–2,100 tok/s). Needle at 160K: found in both. Start: 52 s against 30 s.
      - PLE cache: 384M holds 1,270,615 BF16 rows (~316 B a row, not 1.42M as estimated). The bench filled 1,024,117
        with 0 evictions; 256M would have evicted.
      - Swap went 0 → 5.3 GB during the Unsloth arm.
    - **Next:**
      1. Quality: NLL and KL of the same text per quant. Before making GSQ the default.
      2. Lever: the token table as Q8_0 (rewrite part 1, ~0.45 GiB back to the experts, ~+350 slots, ~81%).
    - Script fixes: `ab-qwen4-kv.sh` keeps one copy of each memory line.
    - **Quality check, set up 2026-12-08 (not run yet; GPU, user's terminal, no server):**
      `KL_ROWS=512 KL_ARMS="bf16@UD-IQ3_XXS bf16@GSQ-RCO-IQ3_XXS" scripts/kl-qwen4-kv.sh`
      - Both quants get the same 127,040 token ids (identical tokenizers, checked), with bf16 KV so only the
        weights differ. Windows at 32K/64K/96K/127K, 512 rows each: 2,052 scored ids, fresh text plus recall of a
        span copied from 10% depth.
      - `logs/qwen4/kv-kl/<ts>/kl-summary.md` reports KL(Unsloth ‖ GSQ), top-1 agreement, each quant's NLL of the
        true ids and ΔNLL ± 2 paired SE, with a verdict line: which predicts the text better, or equal within
        2 SE.
      - Changes:
        - Arms are `FORMAT[@QUANT][#LABEL]`, and each loads its quant's prepared model.
        - `qwen4_kv_kl.py model-root --quant` picks by target name, newest preparation per store.
        - **Bug fixed:** it took the first Qwen4 entry, which became GSQ (`7569f9e6…` sorts before Unsloth's
          `cbfdc411…`), so the KV KL runs would have silently loaded GSQ.
        - A tokenizer mismatch refuses the run.
        - Self-tests: 15 of 15 (+5: quant selection, store order, whole-name match, SE, verdict).
        - Dry runs pass.
        - `teacher-logits` built (13 s, CPU); it had never been built.
      - First real run of the KL script, so the time (~10–15 min) and its memory at 127K bf16 are untested.
      - Optional stage 2, task accuracy, one server per quant:
        `QWEN4_QUANT=… scripts/serve-splash.sh`, then `scripts/eval-qwen4-accuracy.sh`, then `--compare A B`.
    - **Quality check run (2026-12-08 12:38–12:44, `logs/qwen4/kv-kl/20261208-123822/VERDICT.md`): equal quality.**
      - Pooled NLL over 2,052 positions: GSQ 0.5765 against Unsloth 0.5699. ΔNLL is +0.0066 ± 0.0164 (2 SE), not
        significant.
      - Top-1 true: 86.4% against 86.8%. Recall: 98.3% both.
      - Per window: +0.039 ± 0.037 at 32K (GSQ worse, at the edge of 2 SE); flat at 64–127K.
      - KL between them: mean 0.043, median 0.0018 nats.
      - It took 6.2 min. Swap grew 2.9 → 5.9 GB.
      - The first attempt died silently on a bug from before: `run_dir="…$( (( dry_run )) && …)"` exits 1 under
        `set -e` on every real run. Fixed, with an ERR trap.
      - **With the speed A/B, GSQ is faster at equal quality.** Stage 2 (task accuracy) is optional.
    - **The default quant since 2026-12-08 (user decision).**
      - `config/stack.env` sets `QWEN4_QUANT` before the profile: GSQ-RCO-IQ3_XXS on Splash, UD-IQ3_XXS on BACKEND=llama.
        `scripts/serve-llama-qwen4.sh` sets BACKEND=llama itself, so a direct start still gets UD-IQ3_XXS.
      - Checked: before, GSQ was prepared only in the source tree's store (qwen4-hybrid, qwen4-src). It's now prepared
        in the release store too (`~/Library/Application Support/Splash/models/.resolved/63e8cdac…`; 31 s, CPU,
        `logs/qwen4/downloads/gsq-iq3xxs-prepare-release-store.log`), so the default engine has nothing to prepare
        either. Files, hard link (one inode, two names) and checksums are as downloaded.
      - Test tools follow: an A/B or KL arm with no quant uses QWEN4_QUANT (GSQ); `qwen4_kv_kl.py`'s default too.
        `scripts/status.sh` shows a `qwen4 quant` row and a `logs` row.
      - Checked: 10 start combinations resolve as intended (both engines, both quants, llama, the 27B and swift
        profiles unchanged; llama + GSQ refused); doctor passes the local model; KL self-test 15/15.
        `scripts/test-qwen4-profile.sh` keeps its 15 old failures from before 2026-12-06, when qwen4 moved from
        llama.cpp to Splash; its two quant checks pass.
      - Not run on the GPU since the switch: the first `MODEL_PROFILE=qwen4 scripts/qwen` start will show
        `ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF:IQ3_XXS` in `scripts/qwen status`.
- **E5:** memory curve at 16G and 15G.
- **E6:** port upstream PR #1005 change 1 and PR #991 (bit-identical, decode +0–2%, prefill −0.5%).
- **E7:** K1-lite.
- **E8:** lower temperature (a behaviour change; acceptance +5–20%; needs accuracy sign-off).
- **E9:** `--cache-history-spacing 4096`.
- **Not recommended:** `--verify-rows all`, 14G, the margin change, MTP, ANE, `--activations`.
- **Code C1:** skip the per-layer host step when all routed experts are resident. Estimated +5–11% decode, 3–10 days of
  work, risk of GPU hangs; only worth it if E0 shows ≥1.5 ms per cycle.
- **New uncommitted probes:** `splash/tools/research/qwen4_status_deltas.py` (per-request cost from bench /status
  snapshots) and `splash/tools/research/qwen4_cache_reuse_probe.py`.

**Accuracy, `logs/qwen4/research-accuracy-2026-12-06.md`.** Built and tested offline only; nothing has run on the GPU
yet.
- **Eval harness:** `scripts/eval-qwen4-accuracy.sh` with `scripts/lib/eval_qwen4_accuracy.py`.
  - Covers 12 needles (16K/64K/110K/125K × 10/50/90% depth), 3 multi-hop questions at 110K with decoys, and 23 short
    tasks (13 exact-answer problems, 10 Python functions run in a no-network sandbox).
  - An optional `logits` section scores the needles through `/v1/judgments` without generating.
  - Each run gets its own `cache_salt`. Output goes to `logs/qwen4/accuracy/<ts>/`, tagged with the KV format and build
    id.
  - Pass/fail only catches gross regressions (~15 pp); the logits probe and the KL tool are the sensitive measures.
  - Offline tests: `python3 -I scripts/lib/test_eval_qwen4_accuracy.py` gives 25/25 OK (re-run by me).
  - Run it against a server started with `SPLASH_EXTRA_ARGS="--verify-rows all"`, for reproducible outputs:
    ```bash
    SPLASH_ENGINE=qwen4-hybrid scripts/eval-qwen4-accuracy.sh
    ```
    That takes ~15–20 min. `EVAL_SECTIONS=logits` takes ~4 min, and `--compare <runA> <runB>` compares two runs.
- **KL step:** `scripts/kl-qwen4-kv.sh` with `scripts/lib/qwen4_kv_kl.py`.
  - teacher-logits replays the same token ids with bf16, int8 and turbo-int4 KV, and reports KL against bf16, top-1
    agreement and ΔNLL, separately for fresh text and for recall of a span copied from 10% depth.
  - It needs `patches/splash-1.7.7-teacher-logits-turbo-int4.patch` applied to splash/splash-qwen4. `git apply
    --check` passes; I'm holding it until GPU round 1 ends, because round 1 runs make in that tree.
  - Run with `scripts/stop.sh; scripts/kl-qwen4-kv.sh` (~13–15 min, no server). Tests: 10/10 OK with the release's
    NumPy Python (`<release>/python/bin/python3 -I scripts/lib/test_qwen4_kv_kl.py`; system python3 has no NumPy).
- **Decision rule (§3.5), pooled recall rows of turbo-int4 vs bf16:**
  - mean KL ≤ ~3e-3, top-1 ≥ 99%, ΔNLL ≤ +0.01 and no harness loss: keep turbo-int4;
  - 3e-3 to 1e-2: keep it, but implement Lloyd-Max non-uniform 4-bit levels (−18% MSE, same memory, ~1–2 days);
  - > 1e-2, or a reproducible needle/multi-hop regression: build turbo-5 (~3.7× lower error, keeps ¾ of the freed memory,
    3–5 days).
  - K8+V4 is easy, but turbo-6 beats it at the same size. Spill-only turbo gains nothing at 131K.
  - Per-vector error in a CPU simulation is close to NVFP4's, the 4-bit KV Qwen4 was reportedly trained for.
- **Caveat on "what turbo buys":** the report's "+5–9% decode" (geomean of per-request tok/s) is the same
  acceptance-driven effect as the correction above. ms/cycle is equal, so treat turbo's gain as memory headroom.
- **Sampling:** our stack overrides nothing for qwen4, so Splash applies T 1.0 / top_p 0.95 / top_k 20 (the family
  defaults; the GGUF metadata says the same) to every request that sets none.
  - That includes effort-`none` calls (compaction, runaway guard), which should send T 0.7 / top_p 0.8 / presence 1.5
    per request.
  - Latent bug: setting `SPLASH_DEFAULT_TEMPERATURE` breaks a 1.7.x start, because `--default-temperature` is gone.
  - The dsh splash layer has no xhigh entry, and its comment is stale; effort is the user's call.

**GPU round 1 running (started ~19:10):** `splash/tools/research/qwen4_tuning_round1.sh` runs, one server at a time:
- E0: decode-profile census plus a step-rows sweep (1/4/8);
- E5: memory curve on hybrid turbo-int4, at 18G (baseline, same conditions), 16G and 15G, via `scripts/ab-qwen4-kv.sh`;
- E3: 256K context, bench at 32K/125K/200K;
- E2: 64G cache, four 110K sessions, a restart, then resends via `qwen4_cache_reuse_probe.py`.

Output goes to the newest `logs/qwen4/tuning/<ts>/` (`progress.log` first). Each `ab-qwen4-kv.sh` run also writes a
`logs/qwen4/kv-ab/<ts>/`. Compare by ms/cycle and tok/cycle; `qwen4_status_deltas.py` breaks each request down.
Rerun single steps with `STEPS="E3 E2"`.

**Pending user decisions:**
- the qwen4 default engine (hybrid);
- ~~downloading the ISTA GSQ-RCO quant~~ done 2026-12-08 with the BF16 n-gram table (E4);
- `SPLASH_CACHE_DISK` 48G;
- ~~the stale deletions~~ done 2026-12-09;
- effort xhigh vs high for Qwen4;
- an IT ticket (Xcode license, Defender exclusions, wired limit).

## 9i. Longer context without more RAM, pi's compaction, compaction prompt fix (2026-12-07)

User: "xcode license accepted, try to make more efficient. look for my compaction rule, probably i've better strategy
set on pi agent folder. can we increase more context length without pressuring our gpu and ram". All the checks
below ran on the CPU; nothing has run on the GPU yet (round 2 is the user's command, §0).

**Xcode.** The license is accepted (`/usr/bin/python3` works), but `xcrun metal` still says "missing Metal Toolchain;
use: xcodebuild -downloadComponent MetalToolchain". That component is a separate Apple download, not fetched (needs
the user's OK). It would allow an offline `splash.metallib` for splash-qwen4, which would:
- save the one-time ~25 s compile of the 11 turbo-int4 functions after a rebuild;
- allow a source-built `host-step.metallib`, needed for the C1 engine change (§9h).
It makes no token faster: qwen4-hybrid already runs the release's offline-compiled kernels for everything else.

**Accepting the license broke qwen4-src/qwen4-hybrid starts (fixed 2026-12-07).** The user's first round-2 run
(`logs/qwen4/tuning/20261207-111205-round2`) failed every server start: "error: Xcode with Metal tools is required
(missing metallib)", then `make: *** [platform-check] Error 1`. The cause:
- the launcher runs `make platform-check install-environment` and `make -j4 all` at every start;
- the splash-qwen4 Makefile defaults `RUNTIME_METAL` to 0 when `xcrun -f metal` finds a compiler;
- with the license accepted, xcrun resolves through Xcode, whose `metal` is a shim without the Metal Toolchain, and
  `metallib` is missing;
- before that, the stack.env fallback pointed DEVELOPER_DIR at the Command Line Tools, which have no `metal`, so the
  default was 1 (`build/splash.metallib` is a directory of flattened sources).

The fix is `export RUNTIME_METAL="${RUNTIME_METAL:-1}"` in the qwen4 engine branch of `config/stack.env`, which
covers the launcher's `make` and `scripts/kl-qwen4-kv.sh`. It was checked with the CPU only:
- the launcher's two `make` steps pass with Xcode's clang;
- nothing was relinked (`build/splash` still dates from Dec 6 15:45);
- the 27B profiles leave it unset, and `RUNTIME_METAL=0` in the environment wins.

If the Metal Toolchain is downloaded later, `RUNTIME_METAL=0` selects the offline build, which needs a full kernel
rebuild that has never been tested.

**pi's compaction rule** (`~/agentMania/pi-agent`):
- `pi-home/settings.json`: compact at window − 16,384 (`reserveTokens`), keep the last 20,000 tokens
  (`keepRecentTokens`). dsh already compacted at window − 16,384 (since 2026-11-23).
- `extensions/context-manager.ts` (built 2026-11-28 after the user asked for "a better strategy for compaction"):
  - At 100K it replaces stale tool results with stubs down to 70K: superseded first, then the oldest; never the last
    6. Summary compaction stays the fallback.
  - Opt-in there; its A/B never ran (stopped 2026-11-29).

**1. Context: 256K window, compaction inside resident KV.** Splash 1.7.7 keeps a request's KV in RAM when prompt +
4,096 (`kProjectedOutputTokens`, Engine.hpp:47) fits `context_bounds.resident` (EngineMemory.cpp `placement`); past
that it spills to the SSD.
- Round 1, E3: decode is ~20% slower per step at 200K (hot block cache hit rate 88%).
- At `--max-context 262144`, hybrid turbo-int4, 18G: resident = **180,209 tokens**. At 131072 it was 163,825;
  release int8 at 131072, 147,441.
- So the window can be large while sessions stay below the bound:
  - `config/stack.env`: qwen4 `SPLASH_MAX_CONTEXT` 131072 → **262144**. Cost: −66 expert slots (−0.9%, ~0.1 GB).
    Nothing changes up to 125K (E3).
  - `scripts/dsh-env.sh` `splash_patch` reads `memory_plan.budget.context_bounds.resident` from `/status` and writes
    `# kvResidentTokens: N` into the generated splash patch.
  - `compaction_settings` compacts at min(window, resident) − `DSH_COMPACT_MARGIN`. With a 262,144 window that is a
    ratio of 0.6249, i.e. compaction at ~163.8K instead of 114.7K, **+43% usable context, 0 RAM, 0 decode cost**
    (decode is flat to the bound; R1 checks 160K).
  - Retain: `DSH_COMPACT_RETAIN`, default 20000 for qwen4 (pi's `keepRecentTokens`, instead of dsh's 16% = 42K at
    256K).
  - Floor: half the ceiling.
  - Off switch: `DSH_COMPACT_IN_RESIDENT_KV=0`.
  - The 27B's 1.2.1 engines don't report the bound, so their compaction is unchanged (checked: no `context_bounds` in
    `splash/dev-prefill-attn`).
- Requests up to 256K (one big paste) are now served instead of refused, in spill mode (~20% slower decode). The next
  step compacts.
- Why not higher: the spill floors scale with the window (E3: `kv_spill.floor_tokens` = window), so 512K would cost
  experts. A 200K+ prompt also takes ~100 s cold.

**2. pi's context manager in dsh: `plugins/dsh-plugin-context-manager/index.mjs`.**
- How it plugs in: `dsh-compaction-basic` already calls `ctx.get('toolResultPruner').pruneSession(session)` at its
  threshold, measures again, and summarises only if still over. The plugin is a cordis Service named
  `toolResultPruner` in that slot; the shipped pruner row is disabled.
- Order of elision: superseded first (a read of a file later edited or written, or re-read with the same range; any
  call repeated with identical arguments), then the oldest results, down to 60% of the context. It never touches the
  last 6 results, results under 200 tokens, earlier stubs, user or assistant text, or tool calls.
- A batch that would free under 25% is skipped (the summary runs instead). It fails open.
- Stubs say how to recover ("Read the file again …", "Run it again …").
- It logs one JSON line per crossing to `logs/context-manager.jsonl` and a `[context-manager]` stderr line.
- Wiring:
  - headless: `config/dsh/context-manager.cordis.patch.yml`;
  - web: `web_compact_preset_patch` puts it into the generated lean-dynamic preset, inside the isolated compaction
    group;
  - `DSH_CONTEXT_MANAGER` defaults to 1 for qwen4 only. The 27B keeps the pruner off: there a re-prefill takes 4–5 min
    (`qwen.cordis.patch.yml` 3c).
- Rough cost at ~164K (prefill ~1,950 tok/s, decode ~90 tok/s):
  - a 40% batch re-prefills ~98K (~50 s) for 65K of room;
  - a summary costs ~35 s (write) + ~1 s (its request, with fix 3) + ~12 s (re-read 23K), for ~140K of room.
  - So the summary is cheaper per token of room. The manager keeps the user's requests, the reasoning and the
    decisions verbatim instead.
  - Both stay; the 25% rule stops small, churny batches. This is the trade-off to judge in R3 and in daily use.
- Tests:
  - `scripts/test-context-manager.mjs`: 16/16 (fake session).
  - A cordis probe: real cordis loads it as `toolResultPruner` with `tokenMeter` injected.
  - `scripts/test-context-manager-e2e.sh`: 14/14. Real dsh headless runs against `scripts/lib/fake_tool_calling_server.py`
    (no GPU): 24 reads cross a 26K threshold.
    - On: 22.3K → 12.9K with 8 stubs (4 superseded first), no summary request.
    - Off (control): dsh's summary ran.

**3. Compaction prompt fix for Qwen4 (usability F1): `patches/0008-splash-1.7.7-no-think-keeps-prefix.patch`.**
- `splash/splash-qwen4/server/frontend.py`: with `SPLASH_NO_THINK_KEEPS_PREFIX=1`, a thinking-off request renders with
  the session's thinking-on options (the last thinking-on request's effort), then swaps the generation prompt
  `<think>` for `<think></think>`.
- Qwen4's template differs between efforts only in the system turn's first line ("Reasoning effort is set to …",
  chat_template.jinja:120) and in that generation prompt (:216–218). `preserve_thinking` defaults to true (:115), so
  past reasoning renders the same.
- Effect: dsh's compaction summary and the runaway steer reuse the cached session prompt. That is ~1 s instead of ~60 s
  at 115K, or ~80 s at 160K.
- Falls back to the normal render on any template error.
- `config/stack.env` turns it on for qwen4-src/qwen4-hybrid; the stock release doesn't read it. The serve.log banner
  shows it.
- Test: `dev/tests/server/test_no_think_keeps_prefix.py`, 4/4 on the real Qwen4 templates (HF and GGUF):
  - the summary shares all but the generation prompt's tokens;
  - with the knob off it diverges before token 32;
  - the effort follows the last thinking-on request.
  - Run with the release Python plus an `openai` stub: no Python here has the openai client, and the test inserts the
    stub itself.
- Related suites: `test_default_reasoning`, `test_chat_templates` and `test_preparation`, 70/70 together.
- No rebuild: the launcher runs `server/` from the tree.

**Round 2 results** (run 20261207-111850, `logs/qwen4/tuning/20261207-111850-round2/VERDICT.md`).

R1 passed:
- resident bound 180,209; 160K requests stayed in RAM (spill 0); 7,430 expert slots; needle FOUND; 160K cold
  prefill 81.0 s;
- follow-up decode took 21.8, 22.5 and 23.8 ms/cycle at 32K, 125K and 160K. That is +5.8% from 125K to 160K
  (predicted ≤ 3%), and it comes from attention, not spilling. Round 1's spilled 200K took 27.5–28.9 ms/cycle, so
  compacting under the resident bound keeps decode ~15% faster.

R2 was refused: the probe's "150K" was 229,259 real tokens, because its digit-heavy filler runs at 2.3 chars/token,
not 3.6. The probe now sizes at 2.35 JSON chars/token (148,431 tokens) and records the server's error body.

R3 never crossed, peaking at 63K: each KEY was the last line, so the model read files 07–45 as 5-line tails. It now
uses 30 files (~7K tokens per whole read; one crossing after ~23), each KEY on a random middle line, and read-tool-only
whole reads. The progress line reports whole reads, the peak input and crossings (`r3-reads.txt`).

Rerun: `STEPS="R2 R3"`.

**Rerun results** (run 20261207-113310, `VERDICT.md` there).

R2 passed. With the knob on, the summary request (177,606 tokens) reached its first token in 0.35 s, with 177,568
tokens cached; with the knob off, 98.4 s and nothing matched. That saves ~98 s per compaction at ~178K. The session
was 177.6K instead of 150K because the probe put its timestamp nonce in every line; it now keeps it in the system
prompt only (150,630 tokens).

R3 read 30 whole files (the task design held) but in ONE step. dsh's meter priced the batch at 4 characters a token
(~121K, under 163,815) and sent 211,228 tokens: a 110.5 s TTFT and `kv_spill.requests.spill` 1.

What the meter does: `@deepseek-ai/dsh-token-meter` anchors on the server's usage of the last request and adds new
content at a fixed 4 characters a token. Qwen4 makes every digit a token. Against the served tokenizer, the fixed rule
undercounted:

| content | fixed rule |
|---|---:|
| file reads full of numbers | −44% |
| JSON | −45% |
| server log | −38% |
| Chinese | −40% |
| markdown | −26% |
| bash | −20% |
| source code | −1% to −8% |

The fix is `plugins/dsh-plugin-context-manager/token-meter.mjs` (CalibratedTokenMeter, a subclass of dsh's
TokenMeter):
- **Pricing:** digits × 1.3 + other non-ASCII × 0.7 + other characters ÷ 3.5. This was fit on 10 kinds of content;
  it never undercounted and overcounted by at most 17%.
- **Scope:** the total still starts from the server's exact usage, and only the change since the last request is
  re-priced. Stubs count at their real size.
- **Wiring:** `config/dsh/qwen-token-meter.cordis.patch.yml` disables the `token-meter` row and inserts this one; the
  cordis loader skips a patch that changes a row's `name`. `DSH_QWEN_TOKEN_METER` defaults to 1 for qwen4 and to 0
  for the 27B.
- **Displays:** the base meter's session projections (displays only) keep the fixed rule.

Tests (`scripts/test-context-manager-e2e.sh`, 22/22):
- the fake server gained `FAKE_BATCH_READS=1` (every read in one step) and `FAKE_USAGE_MODE=request` (usage covers
  messages and tools, so dsh anchors on usage, as on Splash);
- with the meter, a 24-read step priced at 62,180 is stubbed before it is sent (12 stubs, 35,807 tokens, no
  summary); with `DSH_QWEN_TOKEN_METER=0` it goes out whole;
- `node scripts/test-context-manager.mjs`: 16/16.

`scripts/test-qwen4-profile.sh` still fails its stale llama-track checks (§9h), as before.

**R3 with the meter, PASS** (run 20261207-115459, `VERDICT.md` there): 30 whole reads in two steps of ~15.

| request | input | prefill |
|---|---:|---|
| 2 | 107,926 | 56.4 s, 1,833 tok/s |
| 3 | 129,559 | 84.7 s, 1,477 tok/s |

- **Before request 3:** the meter priced the conversation at 228,974 (real ~212K), so the context manager stubbed
  file_01–12. Its estimate after that was 133,319, against 129,559 real (+2.9%).
- **Result:** 1 crossing, no summary, kv spill 0, both keys right. The model took file_01's key from its kept
  reasoning.
- **Against the fixed-meter run:** that run sent one 211,228-token request, which spilled (TTFT 110.5 s). Wall time
  here was 146 s against 112 s for this one-shot task, because stubbing file_01 re-prefills the tail. The session
  goes on resident.
- **Open:** why request 3 prefilled at 1,477 tok/s, against 1,833 for request 2 (all own prefill, no memory waits).
  Candidates are SSD expert streaming or Defender.

**Round 2 design** (`splash/tools/research/qwen4_tuning_round2.sh`; its first run, 20261207-111205, failed every
start on the Metal check above): R1 bench 32K/125K/160K; R2 prefix probe
(`qwen4_compaction_prefix_probe.py`, knob on vs off); R3 a real dsh session of 30 whole reads (~215K tokens
unelided) that must report keys from file_01 (stubbed by then) and file_30. Predictions and judging rules are in
the README.md it writes.

## 10. Next steps (exact)

1. Wait for `logs/qwen4/download-splash.log` to end with `exit=0`. Don't start Splash before that, or it starts its
   own download of the same files.
2. **First start** (on AC + High Power; close what you can):
   ```bash
   MODEL_PROFILE=qwen4 scripts/serve-splash.sh
   ```
   Then, in another shell:
   ```bash
   curl -s localhost:8000/v1/models
   ```
   ```bash
   curl -s localhost:8000/status
   ```
   Record the advertised context, expert residency (how many GiB of experts are resident vs streamed), PLE cache,
   memory and evictions. Then send a short chat request to confirm the DFlash2 draft loads (tokens per cycle in the
   log).
3. If 131K doesn't fit under `--max-memory 18G`, try in order:
   - `SPLASH_EXPERT_MEMORY` lower (more streaming);
   - `SPLASH_MAX_CONTEXT=112K`;
   - `--sparse-kv-memory`;
   - `SPLASH_MAX_MEMORY=19G`, only with apps closed.
   Reasoning effort: dsh's splash layer sends `reasoning_effort: high`. Splash 1.2.1 rendered that as the 27B template's
   xhigh; on Qwen4, `high` is native and stays high (Splash maps only efforts a template rejects). That's still within the
   user's "xhigh/high" rule. Map `high: xhigh` in a qwen4 dsh layer only if the user wants xhigh. Never use
   `--reasoning-effort`, which overrides per-request `none` (compaction and the runaway guard).
4. dsh against it:
   ```bash
   MODEL_PROFILE=qwen4 scripts/qwen
   ```
   Check that dsh's window follows the server and that reasoning effort reaches the template (xhigh/high).
5. Long-context benchmark: decode and prefill at 32K / 64K / 110K, follow-up turn prefill (prefix-cache reuse),
   needles at ~100K. Compare against the 27B on production Splash (README 31–32 numbers;
   `python3 splash/tools/step_report.py`). Check first whether `splash/tools/kvbench.py` and `prefill_ttft.py` work
   against 1.7.7's API. Hand the user one command for long runs (silent-during-tests).
6. turbo-int4 A/B on the source build once the agent's patch builds; then decide the KV default.
7. Use the TriAttention verdict to decide on a kill experiment or rejection.
8. Then compare `--activations bf16` (accuracy vs speed) and `SPLASH_EXPERT_MEMORY` sizes. Pick the sweet spot, record
   it in README 35, and update memory.
