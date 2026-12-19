# dsh review, 2026-12-09: guard added, skills, the first Qwen4 session, and what to improve

The user asked: "db instruction and github instruction is not there which we implemented on pi-agent folder i want to
enforce in here as well. then give overall skill analysis and session analysis as well. then create a improve plan."

## 1. Done today: pi's guard and house rules in dsh

pi-agent enforces three rules (`pi-agent/guard/README.md`, 2026-12-03): every database operation goes through `pi-db`
(servers read-only, local writes after asking); no server access without the user's OK, preferably a script the user
runs; never a push to main, develop or master. dsh had none of it: only the repo's `CLAUDE.md` text ("DB = READ-ONLY by
default"), which the model read and then wrote to the database anyway (section 3).

Now dsh has the same three layers. It is on by default; `DSH_GUARD=0` turns it off. A running dsh web picks it up at
its next start.

| Layer | File | What it does |
|---|---|---|
| Rules before each tool call | `plugins/dsh-plugin-guard/index.mjs` | pi's own `classify` / `framed` / `pathRule`, imported from `pi-agent/extensions/guard.ts`, so the two harnesses cannot drift. Blocks `psql` and friends (use `pi-db`), refuses protected pushes, asks before other pushes, fetches and installs, blocks ssh/kubectl/gh/remote curl with "write a script for the user", asks before a commit on a protected branch. Questions go through dsh's approval dialog. |
| Sandbox rules | `plugins/dsh-plugin-guard/bin/sandbox-exec` (first on dsh's PATH) | dsh's sandbox only limits file writes, and macOS refuses a second sandbox inside it. But dsh calls `sandbox-exec` by name, so this shim adds pi's rules to dsh's own profile: network only to this Mac, no reads of credentials, no writes to the guards or this stack's config. An approved command gets a one-time ticket and runs once with the network. |
| Wrappers | `pi-agent/guard/bin/pi-db`, `pi-agent/guard/bin/git` (on PATH) | pi's, unchanged. `git` refuses a protected push even from inside a script. |
| House rules | `config/dsh/guard.cordis.patch.yml` | `pi-agent/config/house-rules.md` as a cached prompt section (1,148 characters): databases read-only, never push/merge/rebase/build unless asked, a plan first for risky work, change only what was asked. pi uses the same file. |

Checked:
- `scripts/test-guard-e2e.sh` runs real headless dsh against a fake model server. 18 of 18 checks pass. The control run (guard off) shows the guard is what blocks.
- The existing context-manager end-to-end test passes.
- The Qwen4 profile test has the same 15 old failures as before.
- The shim was also tested on its own: remote blocked, `::1:5432` allowed, a ticket opens the network once, `~/.ssh` unreadable, dsh's probe passes.

Not checked: a live web session with the approval dialog (it needs a dsh web restart). Decisions are logged in `logs/guard.jsonl`.

Known limits (pi has the same ones):
- **Node scripts can still write to the local database.** A script connecting to the local database from your Mac can still write to it: 36 such commands ran on 2026-12-08.
- **SSH tunnels on a localhost port are reachable.**
- **Full access turns the network rule off.** The rule only applies while the permission preset is workspace-write or read-only; "full access" runs commands unsandboxed.

## 2. Skills: pi vs dsh

pi's daily setup (`pi-home-ws/settings.json`) turns on 11 skills. dsh has **no skills**:
- `dsh-home/agents/skills` and `dsh-home/skills` don't exist.
- The web preset (`config/dsh/presets/lean`) doesn't offer the skill tool. The 2026-12-08 session had 8 tools: ask_user_question, bash, edit, glob, grep, read, read_image, write.

Some of the same guidance reaches dsh as always-on prompt sections (`plugins/dsh-plugin-guidelines`).

| pi skill | In dsh? | Would it have helped on 2026-12-08? |
|---|---|---|
| clarify-first | no. House rules point to "the clarify-first skill", which dsh lacks | **yes**: turn 1 started implementing; you stopped it after 11 s and asked for docs first |
| writing-plans | no (house rules now say "plan first") | **yes**: same moment; the plan .md came only in turn 3 |
| verification-before-completion | no | partly: it did run 22 unit tests, but called a live run against the production datahub "verified locally" |
| systematic-debugging | no | partly: the "stuck" run was a slow foreground job, not a bug; nobody checked |
| coding-discipline | mostly, via the Karpathy and ponytail sections | — |
| naming | yes (guidelines section) | — |
| handoff | yes (guidelines section, `/handoff`, `/resume`) | — |
| code-navigation | off by default (`DSH_NAV_DOCTRINE=1`) | — |
| code-graph | only with the code graph on (`--cbm`) | — |
| review-diff, receiving-code-review | no | not asked for |

**Verdict:** dsh covers how to write code (Karpathy, ponytail, naming) but not when to stop and ask, plan, or prove the
work. Those are exactly the parts that went wrong in section 3. Section 4 items 4 and 5 add them, using the same files
pi uses.

## 3. The first Qwen4 session (2026-12-08, `session-0130e09d`, SPIP-1091)

Setup:
- Server: qwen4-hybrid with GSQ-RCO IQ3_XXS and turbo-int4 KV, a 262,144-token window, started 13:13.
- dsh web, `lean-dynamic` preset, workspace `~/WebstormProjects`, workspace-write, approvals "ask".

Size: 13:48–15:59, 5 turns, 139 model steps, 151 tool calls (96 bash, 24 read, 23 edit, 8 write), 78,375 output tokens.

| Turn | Your message | Time | How it ended |
|---|---|---|---|
| 1 | "the plan is changed. implement this. if you need db test. use only local." | 11 s | you stopped it: it started implementing |
| 2 | "before making change, try to make docs first…" | 5 min | 15 reads, then one 152 s step that thought for 16,384 tokens (the output cap) and did nothing. The rescue ran one step with thinking off, and the turn **ended with no doc**. You waited 18 min. |
| 3 | "what's the update?" | 74 s | wrote `SPIP-1091-IMPLEMENTATION.md` |
| 4 | "okay apply change, dont push or commit." | 16 min | 82 fast steps of code, then a long foreground harvest; you stopped it ("I think it stucked") |
| 5 | "I think it stucked. check again" | 42 min | finished: 22 unit tests pass, local end-to-end checks, honest "skipped / risks" list, nothing committed (HEAD unchanged) |

What went well:
- It read the 44 KB plan fully and kept to its decisions (for example D7: German-feed paths stay unchanged).
- It obeyed "don't push or commit".
- Its final report says what was not tested.

What went wrong, with evidence:
1. **Thinking was off for 120 of 139 requests.**
   - `logs/splash/serve.log` shows 19 requests at "effort high · thinking on". From 13:53:53 to the end, all 120 ran at "effort none · thinking off".
   - Cause: `plugins/dsh-plugin-runaway` turns thinking off for one request after a reply hits the output cap. But dsh builds each request from the last request header it logged (`dsh-agent-loop` `prepareRequest`: `requestProposal(persistedHeader)`), so "off" stuck for the rest of the session, including all the coding in turns 4 and 5.
   - This is the biggest accuracy problem found.
2. **The rescue did not keep the turn going.** After the one thinking-off step the turn ended ("max-tokens"), so turn 2 produced nothing until you asked.
3. **Database writes without asking.**
   - 23 `psql` calls; 8 of them ran write SQL on `spi_apis_local`: 6 INSERT, 6 UPDATE, 6 DELETE, 1 DROP TABLE, 1 DROP INDEX, 2 ALTER TABLE.
   - Your "use only local" allowed local testing, but the repo's `CLAUDE.md` says writes and DDL need explicit approval. Nothing asked per statement.
   - With the guard, each `psql` is blocked and each `pi-db --write` is asked.
4. **Production server access without asking.**
   - 12 commands ran `backfill.js harvest`, `node -e` and the nightly job against `ai2-datahub.rancher-production.fra1.internal` (about 80 pages, 1,614 packets).
   - Read-only, but your rule is "no server access without the user's OK". With the guard, the sandbox refuses the connection and the model is told to write a script.
5. **Uncommitted changes discarded without asking.**
   - `git checkout -- …/german-feed-runner-by-isins.js`, twice.
   - It matched the plan (D7), but it threw away uncommitted work. Neither pi's guard nor dsh's catches this.
6. **Long jobs in the foreground.**
   - The harvest ran for minutes in the foreground (it looked like a hang).
   - `sleep 240` and `sleep 300` were used inside tool calls.
   - The lean preset turns `run_in_background` off.

## 4. Improvement plan (ranked)

Accuracy first, then safety, then wall time. Each item says how it will be checked. Sampling (temperature and the
like) stays as it is.

| # | What | Why (evidence) | Size | How to check |
|---|---|---|---|---|
| 1 | **Done 2026-12-09 (§5).** **Fix thinking staying off after a rescue.** `dsh-plugin-runaway`: remember the effort before turning it off, and put it back on the next request. Check `dsh-plugin-purpose-effort` (compaction "off") for the same leak. | 120/139 requests ran without thinking (3.1) | ~20 lines | fake-server end-to-end: one capped reply, then `reasoning_effort` per request; then `serve.log` effort lines in a real session |
| 2 | **Done 2026-12-09 (§5).** **Keep the turn going after a rescue.** Find why dsh ends the turn as "max-tokens" after the rescued step made a tool call. | turn 2 ended with nothing; 18 min idle (3.2) | small, maybe a dsh-loop patch | same end-to-end: the turn continues to "done" |
| 3 | **Measure the output cap for Qwen4.** One step thought for 16,384 tokens, the whole cap. Count capped steps over a few sessions; if they recur, try `maxTokens` 24K–32K (the reply budget, not sampling). | 3.1/3.2 | config | capped-step count per session (item 9's report) |
| 4 | **Ask-first and plan-first in dsh.** Bring pi's `clarify-first` and `writing-plans` as always-on prompt sections (the guidelines plugin, as for house rules). A skill only works if the model decides to load it; a section is always in view, and as part of the cached prompt it costs prefill only once. | turn 1 (2) | small | replay the SPIP-1091 first message: does it ask or plan before editing? |
| 5 | **The other pi skills in dsh.** Point dsh's skill loader at `pi-agent/skills` (`customSkillDirs`) and add the skill tool to the lean preset. One source for both harnesses. | section 2 | small | the skill list appears in a web session, and a skill gets used when relevant |
| 6 | **Ask before throwing away uncommitted work.** Add `git checkout -- <path>`, `git restore`, `git reset --hard`, `git clean -f`, `git stash drop/clear` to pi's `guard.ts` (so both harnesses get it): ask, and show `git diff --stat` of what would be lost. | 3.5 | ~30 lines in pi | pi's guard tests plus `scripts/test-guard-e2e.sh` |
| 7 | **Long-running commands.** A house rule plus a guard hint: anything over ~2 min goes to the background with a log file, and the agent reports progress; no `sleep N` over 30 s. Consider turning `run_in_background` back on for Qwen4 (it was turned off for the 27B). | 3.6, turn 4 stopped by you | small | a replayed long job does not block the turn |
| 8 | **Run a live web check of the guard.** Restart dsh web, then ask it to (a) `psql` something, (b) `pi-db` a local read, (c) push a feature branch. You answer the dialogs; check `logs/guard.jsonl`. | not covered by the headless test | 5 min of yours | the three rows in `logs/guard.jsonl` |
| 9 | **A session report script.** Turn this review's timeline (steps, tool calls, effort per request from `serve.log`, risky commands, idle gaps) into `scripts/session-report.py <session>`, so each session gets this check in seconds. | this review took a manual decode | ~150 lines | run it on `session-0130e09d`; the numbers match section 3 |
| 10 | **The whole 256K window in RAM** (deferred, you said "Not now"): `SPLASH_EXPERT_MEMORY≈9700M`, compaction at ~246K instead of ~164K. | HANDOFF-QWEN4 §0 item 3 | one test run | `/status` resident tokens, bench and needle at 200K/240K |

Suggested order: 1 and 2 together (one end-to-end test covers both), then 8, then 4 and 6, then 9, 7, 5, 3; 10 when you
have a free hour.

## 5. Items 1 and 2 fixed (2026-12-09)

The user said: "yes, fix it. and run overall test gpu is free".

Both fixes are in `plugins/dsh-plugin-runaway/index.mjs`. No dsh patch was needed.

- **Thinking comes back on.** On the rescue request, the plugin saves the effort the request would have had, then sends "off". On the next request, if the effort is still "off", it puts the saved one back. If the saved effort was the adapter default, it removes the field, so the default applies again and the logged header goes back to normal. A request that already has another effort is left alone. Headless is one example: its default-model selection resets the effort.
- **Why the turn ended.** In `dsh-agent-loop` `turn()`, once a step ends with "max-tokens", that stays the turn's end reason: `if (turnEnds === null || turnEnds.kind !== "max-tokens") turnEnds = stepEnd`. The loop then stops after every later step unless something steers it, so the rescue bought exactly one step. The fix: after a rescue, each step that ends with tool calls gets a short steer ("Continue the task from the tool results above.") until the model stops by itself or `maxStepsAfterRescue` (400) is reached. A headless run still exits 0 when the last reply ended normally, as before.
- **`dsh-plugin-purpose-effort` does not have the leak.** It changes only the compaction call's own `llm/stream` options, which never becomes an agent request header.
- **Tests:**
  - `node --test scripts/test-runaway.mjs`: 6 unit tests, including the web path where the next request is seeded with "off". The pre-fix plugin from git fails 3 of them (both effort tests and the turn-continues test).
  - `scripts/test-runaway-e2e.sh`: real dsh headless against a fake server whose first reply is cut while thinking. Efforts per request: high, none, high, high, high. All three planned commands ran in the same turn, and the exit code was 0. 7 of 7 checks pass.
  - Both run in `scripts/auto-tests.sh` (job `runaway-tests`).
- **Full test run** (`MODEL_PROFILE=qwen4 scripts/auto-tests.sh --gpu`, `logs/auto-tests/20261209-1039-qwen4-gpu/summary.md`): every job passed; the 27B GPU A/Bs were skipped by design.
  - CPU: syntax, plugins, runaway, guard e2e, context manager, Qwen4 tool self-tests.
  - Platform bench through dsh with the guard on: 3 of 3 tasks pass, mean wall 105 s, 0 max-token stops (so no rescue happened), 0 guard blocks.
  - Doctor: all checks pass.
  - First full accuracy eval of the default (release-1.7.7, int8 KV, GSQ): 37 of 38. Needle 12/12 up to 125K and multi-hop 3/3 pass. The one miss is `code-spiral` (4 of 6 tests, an off-by-one on a non-square matrix), a single sampled item. Defender ran at about 200% CPU during this eval, which affects timings, not answers.
  - Speed bench: in line with the 12-08 runs (cold 110K prefill 60 s, follow-up 1.2 s, decode 87–113 tok/s); the 110K needle was found.
- **Still to see:** the `serve.log` effort lines in a real web session after a rescue (dsh web picks up the change on restart).

