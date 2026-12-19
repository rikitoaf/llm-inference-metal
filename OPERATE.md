# Operating the local stack, 2026-12-20

Two models run on this Mac. You pick one with `MODEL_PROFILE`:

| | Qwen4-35B-A3B | Qwen3.8-27B |
|---|---|---|
| select with | `MODEL_PROFILE=qwen4`, or any `SPLASH_ENGINE=qwen4-…` | nothing: the stack default |
| quant | UkisAI's Swift fine-tune in ISTA's GSQ-RCO IQ3_XXS build (default since 2026-12-20); base Qwen4: `QWEN4_QUANT=GSQ-RCO-IQ3_XXS` | Unsloth UD-IQ3_XXS |
| engine | Splash 1.7.7 (`splash/splash-qwen4`, `splash/splash-1.7.7-release`) | Splash 1.2.1 + DSpine (`splash/dev-prefill-attn`) |
| manual | [Qwen4](#qwen4-35b-a3b) below | [Qwen3.8-27B](#qwen38-27b-the-stack-default) below |

## How a start works (both models)
```
scripts/qwen [dir]                    (or scripts/work [flags] [dir] for the 27B: adds the code graph)
 └─ config/stack.env                  picks model, quant, engine, memory and cache from the environment variables
 └─ scripts/serve-splash.sh           starts Splash on port 8000 in the background, unless it already runs
      writes logs/splash-console.log (that start's console) and logs/splash/serve.log (config line + server output)
 └─ scripts/dsh-env.sh                reads the server's /status: dsh's context window and compaction point
 └─ dsh web UI on port 3090           opened in the browser on [dir] (default: workspace/)
```
Changing the model, quant, engine or a memory setting needs a restart: `scripts/qwen stop`, then start again.
`scripts/qwen` warns when the running server serves a different model or KV format from what you asked for.

## Qwen4-35B-A3B

### Run it
Since 2026-12-20 this serves Swift with the card's advised settings on the hybrid engine (turbo-int4 KV and the
compaction prompt fix) and quant-mind's draft, with no other variable. `SPLASH_IDLE_STOP=30m` frees the GPU after 30
idle minutes:
```bash
MODEL_PROFILE=qwen4 SPLASH_IDLE_STOP=30m scripts/qwen ~/WebstormProjects
```
Base Qwen4 instead (it runs on the stock release engine with int8 KV unless you add `SPLASH_ENGINE=qwen4-hybrid`):
```bash
MODEL_PROFILE=qwen4 QWEN4_QUANT=GSQ-RCO-IQ3_XXS SPLASH_ENGINE=qwen4-hybrid scripts/qwen ~/WebstormProjects
```
Every command needs the same variables, or the 27B answers. To set them once for a terminal:
```bash
export MODEL_PROFILE=qwen4
```

| command | does |
|---|---|
| `scripts/qwen [dir]` | start the server if it's down, then the dsh web UI on `dir` (http://127.0.0.1:3090) |
| `scripts/qwen run <dir> "<task>"` | one task headless: prints the answer and exits |
| `scripts/qwen status` | what runs: state, model, quant, KV, memory, logs, power |
| `scripts/qwen stop` | stop the server: GPU and memory free |
| `scripts/qwen start` | start the server only |
| `scripts/doctor.sh` | health check: engine, model files, the running server |

Check that it's what you expect: `scripts/qwen status` shows `qwen4 quant Swift-GSQ-RCO-IQ3_XXS`, and while the server
runs, `model ukisai/Swift-Qwen4-35B-A3B-GSQ-RCO-GGUF:IQ3_XXS` and the KV format. `logs/splash/serve.log`'s start line names
the draft in use.

### What gets loaded (Swift on hybrid, the defaults)
| | |
|---|---|
| model | UkisAI's Swift Qwen4-35B-A3B, GSQ-RCO IQ3_XXS build, 15.5 GB, from a local folder (files below) |
| n-gram (PLE) table | BF16, 41 GB, streamed from the SSD; a 384 MiB row cache in RAM (it never evicted in the A/B) |
| drafter | quant-mind's DFlash2 draft for Swift (`~/models/Swift-Qwen4-35B-A3B-Dflash2-Agent`), trained on Swift's own answers: +9% decode tok/s over RadixArk's in the drafter round |
| routed experts | auto: 7,964 of 10,240 slots in RAM (77%), the rest read from the SSD on demand |
| KV cache | turbo-int4 (qwen4-hybrid, qwen4-src); int8 (release-1.7.7) |
| context | 262,144 tokens; ~180K of it fits in RAM, and dsh compacts just under that (~163.8K on hybrid) |
| memory | `--max-memory 18G`, one request at a time, weights kept loaded between requests |
| prefix cache | 64 GB on the SSD, kept across restarts: a known conversation comes back in <1 s instead of ~55 s |
| dsh | context manager on (drops stale tool results before summarising); reasoning effort `xhigh` (the server's default for requests that name none is `xhigh` too) |
| sampling | the card's: temperature 1.0, top_p 0.95, top_k 20, min_p 0, no presence or repetition penalty. That is Splash's own Qwen4 default; dsh sends none |

GSQ against Unsloth's UD-IQ3_XXS (the default until 2026-12-08), both on hybrid:
- **Speed:** 5.5% less time per decode cycle, 113.7 against 100.7 tok/s in the A/B. Prefill was equal, and both found
  the needle at 160K (`logs/qwen4/kv-ab/20261208-110543/VERDICT.md`).
- **Quality:** equal, ΔNLL +0.0066 ± 0.0164 nats a token over 2,052 positions from 32K to 127K
  (`logs/qwen4/kv-kl/20261208-123822/VERDICT.md`).

### Engines (`SPLASH_ENGINE`)
| value | what | KV |
|---|---|---|
| `qwen4-hybrid` (recommended) | our 1.7.7 port (`splash/splash-qwen4`) on the release's compiled kernels; has the compaction prompt fix (summary starts in ~1 s, not ~75 s) | turbo-int4 |
| `release-1.7.7` (used when unset) | the upstream release tarball (`splash/splash-1.7.7-release`), untouched | int8 |
| `qwen4-src` | our port with every kernel compiled at runtime; slower, for A/B only | turbo-int4 |

### Switches (environment variables)
| variable | effect |
|---|---|
| `QWEN4_QUANT=GSQ-RCO-IQ3_XXS` | base Qwen4 in ISTA's GSQ-RCO build (the default 2026-12-08 to 12-20). Its defaults: engine `release-1.7.7` (int8 KV; add `SPLASH_ENGINE=qwen4-hybrid` for turbo-int4), dsh effort `high`, RadixArk's draft. Swift, the default, is about half the thinking tokens: `logs/qwen4/research-swift-qwen4-2026-12-19.md` |
| `DSH_REASONING_EFFORT=xhigh` or `high` | dsh's default effort on Splash (Swift: xhigh; base Qwen4: high) |
| `SPLASH_DEFAULT_REASONING_EFFORT=` | the server's effort for requests that name none (Swift: `xhigh`, the card's; empty: Splash's `high`) |
| `SPLASH_DRAFT_MODEL=<dir>` | A local DFlash2 draft folder (`config.json` + safetensors) in place of RadixArk's; local models only. Swift's default: `~/models/Swift-Qwen4-35B-A3B-Dflash2-Agent` (quant-mind's, 2026-12-20). `~/models/Qwen4-35B-A3B-DFlash2-Agent` is dari-ai's; `SPLASH_DRAFT_MODEL=` (empty) serves RadixArk's. A draft changes speed only. The serve log's start line shows the draft in use |
| `QWEN4_QUANT=UD-IQ3_XXS` | Unsloth's quant again (Hub cache, pinned commit) |
| `SPLASH_IDLE_STOP=30m` | stop the server after 30 idle minutes (`scripts/qwen` starts it again, ~50 s) |
| `SPLASH_MAX_CONTEXT=131072` | a smaller window |
| `SPLASH_MAX_MEMORY=16G` | give ~0.8 GiB back to the apps (measured), for ~2% slower decode |
| `SPLASH_PLE_MEMORY=…` | the n-gram row cache (384M for GSQ; auto for Unsloth) |
| `DSH_CONTEXT_MANAGER=0`, `DSH_COMPACT_IN_RESIDENT_KV=0`, `SPLASH_NO_THINK_KEEPS_PREFIX=0` | turn off the context manager, compaction under the RAM-resident KV, or the compaction prompt fix |
| `BACKEND=llama` | upstream llama.cpp instead of Splash: unfinished track, Unsloth's quant only |

### Model files
| what | where |
|---|---|
| Swift model, part 1 (15.5 GB) | `~/models/Swift-Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS/Swift-Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf`; part 2 is the BF16 n-gram table below, hard-linked (the Hub's part 2 is the same file) |
| DFlash2 drafts (790 MB each) | `~/models/Swift-Qwen4-35B-A3B-Dflash2-Agent` (quant-mind's, Swift's default), `~/models/Qwen4-35B-A3B-DFlash2-Agent` (dari-ai's); checksums in `logs/qwen4/downloads/` |
| GSQ model, part 1 (15.5 GB) | `~/models/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf` |
| BF16 n-gram table (41 GB) | `~/models/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS/ngram/Qwen4-35B-A3B-ngram-BF16.gguf`, hard-linked beside part 1 as `…-00002-of-00002.gguf`: one copy on disk, two names (Splash loads it as part 2) |
| their checksums | `logs/qwen4/downloads/gsq-iq3xxs-44ffdcf.sha256`; `.verify.log`: both MATCH |
| Unsloth's quant and its IQ4_NL table; the DFlash2 drafter | `~/.cache/huggingface/hub/models--unsloth--Qwen4-35B-A3B-GGUF`, `…/models--RadixArk--Qwen4-35B-A3B-Dflash2` |
| prepared for qwen4-hybrid / qwen4-src | `splash/splash-qwen4/install/models/.resolved/`: `7569f9e6…` GSQ, `cbfdc411…` Unsloth |
| prepared for release-1.7.7 | `~/Library/Application Support/Splash/models/.resolved/`: `63e8cdac…` GSQ, `540f7128…` Unsloth |
| prefix cache (64 GB cap) | `~/Library/Caches/Splash-1.7/prefix-cache` |

A prepared folder is links plus small metadata. If one is missing, Splash makes it on that model's first start (~30 s).

### Tests and measurements
Test scripts stop and start servers themselves, so don't use the model while one runs. Read the results when it ends.

| command | what it measures | GPU | time | results |
|---|---|---|---|---|
| `MODEL_PROFILE=qwen4 scripts/doctor.sh` | files, config, the running server | no | seconds | terminal |
| `scripts/kl-qwen4-kv.sh --self-test`, `scripts/eval-qwen4-accuracy.sh --self-test` | the tools themselves, offline | no | seconds | terminal |
| `splash/tools/research/swift_qwen4_round.sh` | Swift vs base Qwen4 on qwen4-hybrid turbo-int4: speed A/B, accuracy eval, all 28 platform-bench tasks each; refuses to start while a server is up | yes | ~2.5 h | `logs/qwen4/swift-round/<time>/summary.md` |
| `splash/tools/research/swift_drafter_round.sh` | DFlash2 drafts on Swift: (stopped by the user 12-20 03:54 once quant-mind's draft was chosen; the speed A/B step never ran) the bench with dari-ai's draft (then quant-mind's, if downloaded), the tasks that failed in `PREVIOUS_LABEL` first; then a speed A/B per draft incl. RadixArk's. Waits up to 6 h for the GPU lock | yes | ~2 h | `logs/qwen4/swift-drafter-round/<time>/summary.md` |
| `scripts/test-runaway-e2e.sh`, `node --test scripts/test-runaway.mjs` | the runaway rescue: thinking off for one request, then back on; the turn goes on (fake model server) | no | ~30 s | terminal |
| `MODEL_PROFILE=qwen4 scripts/auto-tests.sh --gpu` | everything: the CPU checks (guard, runaway, context manager, self-tests), then the platform bench through dsh, the doctor, the accuracy eval and the speed bench on one server start; skipped if your own server is up | yes | ~1–1.5 h | `logs/auto-tests/<time>/summary.md` |
| `scripts/bench-qwen4-splash.sh` | long-context speed of the running server: cold, follow-up, needle | the running server | 10–20 min | `logs/qwen4/bench/<time>/summary.md` |
| `scripts/eval-qwen4-accuracy.sh` | task accuracy of the running server: needles, multi-hop, word problems, code | the running server | 12–20 min | `logs/qwen4/accuracy/<time>/summary.md` |
| `scripts/ab-qwen4-kv.sh` | speed A/B of engines, KV formats or quants; starts a server per arm | yes | ~5–20 min an arm | `logs/qwen4/kv-ab/<time>/summary.md` |
| `scripts/kl-qwen4-kv.sh` | quality between KV formats or quants (teacher-forced); no server may run | yes | ~3–5 min an arm | `logs/qwen4/kv-kl/<time>/kl-summary.md` |

The two runs behind the GSQ decision:
```bash
ARMS="qwen4-hybrid:turbo-int4:UD-IQ3_XXS qwen4-hybrid:turbo-int4:GSQ-RCO-IQ3_XXS" PROMPT_SIZES=32000,110000,160000 scripts/ab-qwen4-kv.sh
```

```bash
scripts/stop.sh; KL_ROWS=512 KL_ARMS="bf16@UD-IQ3_XXS bf16@GSQ-RCO-IQ3_XXS" scripts/kl-qwen4-kv.sh
```
An arm without a quant uses `QWEN4_QUANT`, which is now Swift (`Swift-GSQ-RCO-IQ3_XXS`, 2026-12-20).

## dsh guard (both models, 2026-12-09)
pi-agent's guard and house rules, enforced in dsh too: databases only through `pi-db`, no server access without your
OK, never a push to main/develop/master. On by default; `DSH_GUARD=0 scripts/work …` starts dsh without it. A running
dsh web gets it at its next start.

| dsh wants to … | result |
|---|---|
| tests, builds, git status/log/diff/commit, local servers (localhost) | runs as usual |
| `psql`, `redis-cli`, `pg_dump`, `mysql`, `mongosh`, … | blocked, pointing to `pi-db` |
| `pi-db` read, local database | runs, no question |
| `pi-db` read, server database | asks once per server per session, then read-only |
| `pi-db --write`, local / server | asks for each statement (shows the SQL) / always refused |
| `git push` to main, master, develop (or `PI_PROTECTED_BRANCHES`) | always refused, also from scripts |
| `git push` of a feature branch, `git fetch/pull/clone`, `npm/pip/brew install`, `docker pull` | asks, then that one command runs with network |
| `git commit` on a protected branch | asks |
| `ssh`, `kubectl`, `gh`, cloud CLIs, `curl` to a non-local URL | blocked: dsh writes a script to `<workspace>/agent-scripts/` for you to review and run |
| any other command or script reaching a server (node, python, …) | the sandbox refuses the connection (`Operation not permitted`) |
| reading `~/.ssh`, `~/.pgpass`, cloud credentials; editing the guards or this stack's `plugins/`, `config/`, `scripts/` | refused |

Headless runs (`scripts/run-task.sh`) have no one to ask, so every question counts as a no. How it works:
`plugins/dsh-plugin-guard/index.mjs` checks each tool call with pi's own rules (imported from
`pi-agent/extensions/guard.ts`); its `bin/sandbox-exec` adds pi's network and file rules to dsh's sandbox; pi's `pi-db`
and `git` wrappers are on dsh's PATH; `pi-agent/config/house-rules.md` is a cached prompt section
(`config/dsh/guard.cordis.patch.yml`). `pi-db` connections and their classification: `pi-agent/guard/README.md`.
Test: `scripts/test-guard-e2e.sh` (CPU only, 18 checks, ~15 s).

## Where logs sit (both models)
| file or folder | written by | what's in it |
|---|---|---|
| `logs/guard.jsonl` | dsh's guard | a JSON line per decision: the command, allow / deny / ask, the reason, your answer |
| `logs/splash/serve.log` | every Splash start | a `=== … start:` line with the whole configuration (engine, model, KV, memory, PLE, cache), the exact command, then the server's output: loading, ready, each request |
| `logs/splash-console.log` | `scripts/qwen` / `scripts/work`, when they start the server | that start's console: read it first when a start fails |
| `logs/splash/steps.jsonl` | the 27B engines only | a line per prefill chunk and decode cycle (Qwen4's 1.7.7 writes none) |
| `logs/idle-stop.log` | the idle watchdog (`SPLASH_IDLE_STOP`) | when it stopped the server |
| `logs/context-manager.jsonl` | dsh's context manager (Qwen4) | a JSON line each time it drops old tool results; created the first time |
| `dsh-home/sessions/<folder>/session-<id>/` | dsh | each conversation (`session.v3.jsonl.zstd`) |
| `logs/auto-tests/<time>/summary.md` | `scripts/auto-tests.sh` | the CPU (and `--gpu`) test results |
| `logs/qwen4/kv-ab/<time>/` | `scripts/ab-qwen4-kv.sh` | `summary.md`, `VERDICT.md`, and per arm its `serve.log`, `/status` snapshots, bench console, swap |
| `logs/qwen4/kv-kl/<time>/` | `scripts/kl-qwen4-kv.sh` | `kl-summary.md`, `VERDICT.md`, `commands.txt`, a log per arm; `console-*.log` beside the run folders |
| `logs/qwen4/bench/<time>/` | `scripts/bench-qwen4-splash.sh` | `summary.md`, `requests.jsonl`, `status-*.json` |
| `logs/qwen4/accuracy/<time>/` | `scripts/eval-qwen4-accuracy.sh` | `summary.md`, `results.jsonl`, `replies/` |
| `logs/qwen4/tuning/<time>/` | `splash/tools/research/qwen4_tuning_round*.sh` | `progress.log`, `README.md` / `VERDICT.md` |
| `logs/qwen4/downloads/` | model downloads | download logs, checksums, the release store's preparation |
| `logs/qwen4/research-*.md` | research sessions | reports: engines, quants and memory, accuracy method, tuning |

Where to look:
- **The server doesn't start:** the end of `logs/splash-console.log`, then of `logs/splash/serve.log`.
- **What a server ran with:** the last `start:` line in `logs/splash/serve.log`, or `scripts/qwen status`.
- **Slow or odd replies:** that server's request lines in `serve.log`, then `scripts/qwen status` (memory, swap).
- **Compaction or context questions:** `logs/context-manager.jsonl` and the session in `dsh-home/sessions/`.
- **A command was blocked or asked about:** `logs/guard.jsonl` (and `[guard]` lines in dsh's console).

## Disk (checked 2026-12-08)
- **Free:** 58 GiB.
- **Qwen4 prefix cache:** 47 GiB; Splash keeps it under its 64G cap itself.
- **Stale Splash 1.1 weights:** `~/Library/Caches/Splash/weights` holds 11.5 GiB that nothing reads now; `serve.log` names
  it at every start. Deleting it is your call: `rm -rf ~/Library/Caches/Splash/weights`.

## More detail
- `HANDOFF-QWEN4-2026-12-06.md`: §0 is the Qwen4 quick start; E4 is the GSQ quant.
- `README.md` section 35: Qwen4, every decision and measurement.
- `splash/SPEED_LOG.md`: every engine change, newest last.

## Qwen3.8-27B (the stack default)

No `MODEL_PROFILE` needed. These sections are the 2026-11-10 manual: DSpine engine, `scripts/work` flags.

### Daily use
```bash
scripts/work ~/WebstormProjects
```
Starts Splash if it is down, refreshes the code graph, opens the dsh web UI. Engine (default since 2026-11-18):
`splash/dev-prefill-attn` = DSpine drafter + park lane + 8 verify rows from 64K + faster prefill attention.

```bash
scripts/qwen status        # engine, drafter, park lane, context cap, memory, power
```

```bash
scripts/qwen stop          # free the GPU; also needed before switching engine or flags
```

### Flags (`scripts/work [flags] [dir]`)
| flag | effect | status |
|---|---|---|
| (none) | DSpine + park lane + 8 verify rows from 64K + faster prefill attention (`splash/dev-prefill-attn`) | default since 2026-11-18: +24% tok/s at 68–103K |
| `--old-prefill` | previous prompt-processing attention kernel | fallback if anything looks off |
| `--full-verify` | 16 verify rows at every context length | fallback if long-context output looks off |
| `--no-park` | DSpine without the park lane | fallback if the park lane misbehaves |
| `--compact` | compact at ~56K instead of ~121K | optional; faster steps, more compactions |
| `--max-context 128K` | cap the server's context to leave host memory headroom (16.5 MiB per 1K tokens) | use when apps hold a lot of RAM |
| `--park` | (no-op: the park lane is the default) | kept so old commands still work |
| `--production` | old engine: `splash/splash-src`, DFlash2 | fallback only |

A flag change needs a server restart: `scripts/qwen stop`, then `scripts/work …`. `work` warns when the running
server is a different engine.

Same switches as environment variables (they also work with plain `scripts/qwen`):
`SPLASH_ENGINE=dspine|production`, `SPLASH_MAX_CONTEXT=128K`, `SPLASH_PARK_LANE=1` (with `SPLASH_SRC=splash/dev-park2`),
`DSH_SHORT_CONTEXT=1`, `WORK_AUTOINDEX=0`, `WORK_REPO_MAP=0`, `DSH_XERJ=1` (xerj search, off by default).
Port 3090 is the dsh web UI.

### Compaction (dynamic since 2026-11-13)
Compaction starts when the conversation reaches the **context window minus 16,384 tokens** (pi's reserve, so a reply
always has ≥12K tokens of room). The window is the server's whole context limit (`--max-context`, or what free memory
allows); the reply room is kept by pi-ai and by compaction, not subtracted from the window (until 2026-11-23 the window
was the limit minus 20K and replies near a full context got only ~4–6K tokens). Examples:
`--max-context 150K` → compact at 134K; `--max-context 100K` → compact at 84K.
`DSH_COMPACT_MARGIN=20000` changes the 16K; `--compact` compacts early instead (37% of the window).
So to work in a faster, shorter context: `scripts/work --max-context 90K …`.

### Always on
- Compaction keeps the cached prefix (`SPLASH_NO_THINK_KEEPS_PREFIX=1`): ~300 s saved per compaction.
- Web preset: tool-result pruner off, 400-line reads, graph-first tool rule, fast glob/grep (dependency folders skipped: 8 s → 0.2 s).
- codebase-memory-mcp: 7 repos indexed; re-index 4 min after code stops changing (`scripts/work autoindex status`).
- Graph answers ~50% smaller (cbm-mcp-filter proxy: limit 10, no JSON-schema noise, `@<repo>` names); per-turn reminder adds a scope rule (questions get answers, not edits), a one-off scope check before the first edit of an analysis turn, and a batch-lookups nudge.

### Memory
DSpine uses ~0.4 GiB more than DFlash2. Splash sizes its context from the RAM free when it starts (about 150K for dsh
with apps closed). If the machine is tight (Edge, Teams, OneDrive open), start with `--max-context 128K` or close
apps before starting; `scripts/qwen status` shows the free memory.

### Park lane
```bash
scripts/qwen stop && scripts/work ~/WebstormProjects        # park lane is on by default; --no-park turns it off
```
Full A/B 2026-11-12 (`splash/dev-park2/dev/park-ab-2/summary.md`): DSpine at ~75–90K context, park lane on vs off,
every run faster:
- follow-up prompt processing: **−31% to −44%**;
- turn wall time: **−13% to −21%**;
- tokens processed fresh per turn: about half.

Correctness: generated text identical to a cold run in all three test scenarios; logits differ by a
summation-order amount (1.37 vs a 1.34 allowance, same top choice). A context cap is not needed. The more free RAM,
the more turns keep the saved state (close big apps for the full gain). If anything looks off, restart without
`--park`.

### Tests
```bash
scripts/auto-tests.sh              # CPU checks (~1 min)
```

```bash
scripts/auto-tests.sh --gpu        # + DSpine A/B, park lane A/B, CBM A/B, platform bench (AC power, GPU lock; long)
```
The 27B GPU jobs run only with `MODEL_PROFILE=qwen` (config/stack.env's default). With `MODEL_PROFILE=qwen4` the GPU
jobs are the Qwen4 ones (section "Tests and measurements" above).
Results: `logs/auto-tests/<timestamp>/summary.md`.

### Its documents
`splash/SPEED_LOG.md` (every change, newest last), `PLAN-2026-11-10.md` (what's next), `WORK.md` (CBM and bench),
`splash/SESSIONS-2026-11-10.md` (real-session analysis).
