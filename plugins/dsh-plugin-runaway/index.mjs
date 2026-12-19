// dsh-plugin-runaway: a reply that hits max_tokens ends the whole turn (dsh-agent-loop step(): finish "max-tokens"
// returns before any tool call runs), and headless exits. With reasoning at xhigh the model sometimes deliberates past
// the 16,384-token cap without writing anything (eval 2026-11-02: t2-semver, t4-toposort and t6-mdtoc, 0 hidden tests,
// the starter stub untouched). When the last reply was cut that way, steer the agent back instead of letting the turn
// close, and send that one next request with thinking off (reasoningEffort "off", which the Splash patch maps to
// reasoning_effort "none"): a text nudge alone was ignored, the model thought to the cap twice more (t2, 2026-11-02).
// At most maxContinues per turn: each cut reply stays in history.
//
// Two fixes (2026-12-09, from the first Qwen4 web session, DSH-REVIEW-2026-12-09.md §3):
// - Thinking comes back on. dsh seeds every request from the last request header it logged (dsh-agent-loop
//   prepareRequest: requestProposal(persistedHeader)), and keeps an explicit reasoningEffort there; only an adapter
//   default is dropped. So the rescue's "off" stayed for the rest of the session: 120 of 139 requests ran without
//   thinking. The request after the rescued one now gets back the effort it had before: the same value, or no value
//   at all when it was the adapter's default (the default then applies again and the header returns to normal).
// - The turn goes on. Once a step ended "max-tokens", dsh keeps that as the turn's end for the rest of the turn and
//   stops after every following step unless something steers (dsh-agent-loop turn(): the max-tokens step end is
//   sticky), so a rescue bought exactly one step: turn 2 of that session ended after one bash call with nothing
//   written. After a rescue, each step that ended with tool calls now gets a short "continue" steer, so the turn runs
//   until the model stops by itself (or asks the user), at most maxStepsAfterRescue steps.
// A rescued headless run still exits 1: the turn keeps "max-tokens" as its end reason (dsh-headless exit). When the
// guard continued the run and the last reply ended normally ("stop"), the exit code is set back to 0 from process's
// exit event.
import Schema from '@deepseek-ai/schemastery'
import { createUserMessage } from '@deepseek-ai/dsh-llm'

export const name = 'runaway'

export const Config = Schema.object({
  maxContinues: Schema.number().default(2),
  maxStepsAfterRescue: Schema.number().default(400),
  thinkingOff: Schema.boolean().default(true),
  message: Schema.string().default(''),
  continueMessage: Schema.string().default(''),
  verbose: Schema.boolean().default(true),
})

const SOURCE = { kind: 'plugin', plugin: 'runaway' }
const MESSAGE = 'Your previous reply hit the output limit while you were still thinking, so nothing was done. ' +
  'Thinking is off for this step: act now on the plan from your reasoning above. Make the change with the file ' +
  'tools, then run the tests; you can refine after you see the results.'
const CONTINUE_MESSAGE = 'Continue the task from the tool results above.'

export function apply(ctx, config) {
  const maxContinues = config.maxContinues ?? 2
  const maxStepsAfterRescue = config.maxStepsAfterRescue ?? 400
  const thinkingOff = config.thinkingOff ?? true
  const say = (msg) => { if (config.verbose !== false) process.stderr.write(`[runaway] ${msg}\n`) }
  const state = new WeakMap()
  let rescued = 0
  let lastFinish = ''
  process.on('exit', (code) => {
    if (code === 1 && rescued > 0 && lastFinish === 'stop') process.exitCode = 0
  })
  const stateOf = (agent) => {
    if (!state.has(agent)) {
      state.set(agent, {
        turn: -1, continues: 0, cut: false, lastFinishKind: '', noThink: false,
        isEffortRestorePending: false, effortBeforeRescue: undefined, hadEffortBeforeRescue: false,
        isRescuedThisTurn: false, stepsAfterRescue: 0,
      })
    }
    return state.get(agent)
  }

  ctx.on('agent/pre-step', async (payload, next) => {
    const s = stateOf(payload.agent)
    if (s.turn !== payload.turn) Object.assign(s, { turn: payload.turn, continues: 0, isRescuedThisTurn: false, stepsAfterRescue: 0 })
    s.cut = false
    return next()
  })

  ctx.on('agent/request', async (payload, next) => {
    const cfg = await next()
    const s = stateOf(payload.agent)
    if (s.noThink) {
      s.noThink = false
      s.hadEffortBeforeRescue = Object.hasOwn(cfg, 'reasoningEffort')
      s.effortBeforeRescue = cfg.reasoningEffort
      s.isEffortRestorePending = true
      say('this request runs with thinking off')
      return { ...cfg, reasoningEffort: 'off' }
    }
    if (!s.isEffortRestorePending) return cfg
    s.isEffortRestorePending = false
    if (cfg.reasoningEffort !== 'off') return cfg   // someone else already set an effort for this request
    const { reasoningEffort: _rescueEffort, ...withoutRescueEffort } = cfg
    say(`thinking back on (${s.hadEffortBeforeRescue ? `effort ${s.effortBeforeRescue}` : "the provider's default effort"})`)
    return s.hadEffortBeforeRescue ? { ...withoutRescueEffort, reasoningEffort: s.effortBeforeRescue } : withoutRescueEffort
  })

  ctx.on('agent/assistant-stream', ({ agent, frame }) => {
    if (frame.type !== 'chunk' || frame.chunk?.type !== 'finish') return
    lastFinish = frame.chunk.reason?.kind ?? ''
    const s = stateOf(agent)
    s.lastFinishKind = lastFinish
    s.cut = lastFinish === 'max-tokens'
  })

  ctx.on('agent/turn-stopping', async ({ agent }) => {
    const s = stateOf(agent)
    if (s.cut) {
      if (s.continues >= maxContinues) { say(`reply cut by max_tokens; ${s.continues} continues used, letting the turn end`); return }
      s.continues += 1
      rescued += 1
      s.cut = false
      s.noThink = thinkingOff
      s.isRescuedThisTurn = true
      say(`reply cut by max_tokens while thinking -> continue (${s.continues}/${maxContinues})`)
      agent.steer(createUserMessage({ content: [{ type: 'text', text: config.message || MESSAGE }], source: SOURCE }))
      return
    }
    if (!s.isRescuedThisTurn || s.lastFinishKind !== 'tool-calls') return   // the model stopped by itself
    if (s.stepsAfterRescue >= maxStepsAfterRescue) { say(`${s.stepsAfterRescue} steps after the rescue, letting the turn end`); return }
    s.stepsAfterRescue += 1
    agent.steer(createUserMessage({ content: [{ type: 'text', text: config.continueMessage || CONTINUE_MESSAGE }], source: SOURCE }))
  })
}
