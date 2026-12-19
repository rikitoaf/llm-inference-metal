// dsh-plugin-context-manager (2026-12-07): pi's "elide stale content before summarising" strategy, ported from
// ~/agentMania/pi-agent/extensions/context-manager.ts (built 2026-11-28 at the user's request: "rather than looking at
// the last 20k tokens, we need a better strategy for compaction").
//
// Where it runs: dsh-compaction-basic calls ctx.get('toolResultPruner').pruneSession(session) when the conversation
// reaches its compaction threshold (and on a provider context overflow), measures again, and writes an LLM summary
// only if the conversation is still over the threshold. This service takes that slot; the shipped pruner row is
// disabled (config/dsh/context-manager.cordis.patch.yml, and the generated web preset).
//
// What it does, once per crossing: replace stale tool results with a one-line stub until the estimate is under
// targetRatio x the measured total (default 0.6), in this order:
//   1. superseded: a read of a file later edited or written, or read again with the same range; any call (bash
//      command, grep, glob, MCP query) repeated later with identical arguments;
//   2. older tool results, oldest first.
// Never touched: user messages, assistant text, reasoning and tool calls (they record what was done and decided),
// the last keepRecentResults tool results, results under minResultTokens, and earlier stubs. Everything elided is on
// disk or can be re-run, and the stub says how.
//
// Why this beats summary-only compaction on Qwen4 (MODEL_PROFILE=qwen4):
//   - A summary loses detail and costs a summary generation plus a re-prefill of the retained tail. pi's 2026-11-25
//     daily compaction took 135 s to summarise and 70 s to re-read, dropping 115K to 38K.
//   - Rewriting old results breaks the prompt cache once: everything after the first stub is prefilled again. On the
//     27B (~300 tok/s) that was 246-316 s, so dsh's pruner stays off there (config/dsh/qwen.cordis.patch.yml 3c). On
//     Qwen4 (~1,900-2,000 tok/s, logs/qwen4/bench) a ~100K re-prefill is ~50 s, about one cold summary request.
//   - One batch per crossing, and only when it frees at least minFreeRatio (25%) of the context: a batch that cannot
//     get the conversation well under the threshold is skipped, so it never pays a re-prefill and a summary back to
//     back (the 2026-11-10 web-session failure: a 316 s prune right before a 390 s compaction). Rough cost at the
//     Qwen4 threshold (~164K, ~1,950 tok/s prefill, ~90 tok/s decode): a 40% batch re-prefills ~98K (~50 s) for 65K
//     of room; a summary costs ~35 s to write plus ~84 s to prefill its request (~1 s once the server keeps the
//     thinking-off prefix, patches/0008) and ~12 s to re-read 23K, for ~140K of room. The summary is the cheaper
//     room; this keeps the user's requests, the model's reasoning and its decisions verbatim instead of a summary.
// Fail-open: any error leaves the rest of the context as it is and the summary compaction runs as before.
import { Service } from '@deepseek-ai/cordis'
import Schema from '@deepseek-ai/schemastery'
import { freezeMessage } from '@deepseek-ai/dsh-llm'
import { appendFileSync } from 'node:fs'
import { normalize } from 'node:path'

export const STUB_PREFIX = '[context-manager: '
const FILE_CHANGING_TOOLS = new Set(['edit', 'write', 'multi_edit', 'apply_patch'])
const CHARS_PER_TOKEN_FOR_STUBS = 3.5
const COMMAND_PREVIEW_CHARS = 160

export const DEFAULT_SETTINGS = Object.freeze({
  targetRatio: 0.6,        // elide until the estimate is under this share of the measured total (pi: 70K of 100K)
  minFreeRatio: 0.25,      // skip the batch (summary instead) when it would free less than this share
  keepRecentResults: 6,    // the newest tool results the model is working from (pi: PI_CM_KEEP)
  minResultTokens: 200,    // smaller results are not worth a stub (pi: 800 chars)
  verbose: true,           // one stderr line per crossing
  logFile: '',             // JSON line per crossing when set (scripts/dsh-env.sh points it at logs/context-manager.jsonl)
})

export function resolveSettings(config = {}) {
  const settings = { ...DEFAULT_SETTINGS }
  for (const [key, value] of Object.entries(config ?? {})) if (value !== undefined && key in settings) settings[key] = value
  if (!(settings.targetRatio > 0 && settings.targetRatio < 1)) throw new Error('context-manager: targetRatio must be in (0, 1)')
  if (!(settings.minFreeRatio >= 0 && settings.minFreeRatio < 1)) throw new Error('context-manager: minFreeRatio must be in [0, 1)')
  return Object.freeze(settings)
}

const argumentsOf = (raw) => {
  if (raw && typeof raw === 'object') return raw
  if (typeof raw !== 'string' || raw === '') return {}
  try { const parsed = JSON.parse(raw); return parsed && typeof parsed === 'object' ? parsed : {} } catch { return {} }
}
const textOfBlocks = (blocks) => (Array.isArray(blocks) ? blocks : [])
  .filter((block) => block?.type === 'text').map((block) => block.text ?? '').join('\n')
const pathOf = (args) => {
  const raw = args.file_path ?? args.path
  return typeof raw === 'string' && raw !== '' ? normalize(raw) : undefined
}
const rangeOf = (args) => `${args.offset ?? ''}:${args.limit ?? ''}`
const callKeyOf = (call) => `${call.name}\u0000${JSON.stringify(call.args)}`

// Tool calls in surface order, from the assistant messages' tool-call blocks (and tool/call events when present).
export function collectCalls(surfaceEvents) {
  const calls = new Map()
  let order = 0
  const add = (id, name, rawArguments) => {
    if (typeof id !== 'string' || calls.has(id)) return
    calls.set(id, { id, name: String(name ?? ''), args: argumentsOf(rawArguments), order: order++ })
  }
  for (const { event } of surfaceEvents) {
    if (event?.type === 'assistant/message') {
      for (const block of event.data?.message?.content ?? []) {
        if (block?.type === 'tool-call' || block?.type === 'toolCall') add(block.id, block.name, block.arguments)
      }
    } else if (event?.type === 'tool/call') {
      add(event.data?.callId, event.data?.name, event.data?.arguments)
    }
  }
  return calls
}

// Why a call's result is stale, or '' when it is not: a later call changed its file, read the same range again, or
// repeated it exactly.
export function supersessionReason(call, laterCalls) {
  const path = call.name === 'read' ? pathOf(call.args) : undefined
  const key = callKeyOf(call)
  for (const later of laterCalls) {
    if (path !== undefined && FILE_CHANGING_TOOLS.has(later.name) && pathOf(later.args) === path) return 'the file changed later'
    if (path !== undefined && later.name === 'read' && pathOf(later.args) === path && rangeOf(later.args) === rangeOf(call.args)) {
      return 'read again later'
    }
    if (callKeyOf(later) === key) return 'the same call ran again later'
  }
  return ''
}

export function stubTextFor(call, reason, tokens) {
  const why = reason || 'an older result'
  if (call.name === 'read' && pathOf(call.args)) {
    const range = call.args.offset !== undefined || call.args.limit !== undefined
      ? ` (offset ${call.args.offset ?? 0}, limit ${call.args.limit ?? 'all'})` : ''
    return `${STUB_PREFIX}~${tokens} tokens of a read of ${pathOf(call.args)}${range} were elided: ${why}. ` +
      'Read the file again if you need it.]'
  }
  if (call.name === 'bash' && typeof call.args.command === 'string') {
    const command = call.args.command.length > COMMAND_PREVIEW_CHARS
      ? `${call.args.command.slice(0, COMMAND_PREVIEW_CHARS)}…` : call.args.command
    return `${STUB_PREFIX}~${tokens} tokens of output of \`${command}\` were elided: ${why}. ` +
      'Run it again if you need the output.]'
  }
  return `${STUB_PREFIX}~${tokens} tokens of ${call.name || 'tool'} output were elided: ${why}. ` +
    'Repeat the call if you need it.]'
}

// Elidable tool results in surface order. `estimateTokens(message)` prices one message (the token meter's).
export function collectUnits(surfaceEvents, estimateTokens) {
  const calls = collectCalls(surfaceEvents)
  const callsInOrder = [...calls.values()].sort((a, b) => a.order - b.order)
  const units = []
  for (const { seq, event } of surfaceEvents) {
    if (event?.type !== 'tool/result') continue
    const message = event.data?.message
    const result = message?.content?.[0]
    if (!result || !Array.isArray(result.content)) continue
    const text = textOfBlocks(result.content)
    if (text.startsWith(STUB_PREFIX)) continue
    const callId = message.source?.callId ?? result.toolCallId
    const call = calls.get(callId) ?? { id: callId, name: '', args: {}, order: Number.MAX_SAFE_INTEGER }
    const reason = supersessionReason(call, callsInOrder.filter((other) => other.order > call.order))
    const tokens = estimateTokens(message)
    const stubText = stubTextFor(call, reason, tokens)
    units.push({ seq, event, message, result, callId, tool: call.name, reason, tokens, chars: text.length, stubText,
      stubTokens: Math.ceil(stubText.length / CHARS_PER_TOKEN_FOR_STUBS) + 8 })
  }
  return units
}

// Which units to elide for a conversation of `totalTokens`: superseded first, then the rest, each oldest first.
export function planElisions(units, totalTokens, settings) {
  const targetTokens = Math.floor(totalTokens * settings.targetRatio)
  const candidates = units.slice(0, Math.max(0, units.length - settings.keepRecentResults))
    .filter((unit) => unit.tokens >= settings.minResultTokens && unit.tokens > unit.stubTokens)
  const ordered = [...candidates.filter((unit) => unit.reason), ...candidates.filter((unit) => !unit.reason)]
  const chosen = []
  let freedTokens = 0
  for (const unit of ordered) {
    if (totalTokens - freedTokens <= targetTokens) break
    chosen.push(unit)
    freedTokens += unit.tokens - unit.stubTokens
  }
  if (freedTokens < totalTokens * settings.minFreeRatio) {
    return { chosen: [], freedTokens: 0, targetTokens, skippedReason: `would free only ~${freedTokens} tokens` }
  }
  return { chosen, freedTokens, targetTokens, skippedReason: '' }
}

export default class ContextManager extends Service {
  static inject = ['tokenMeter']
  static Config = Schema.object({
    targetRatio: Schema.number().default(DEFAULT_SETTINGS.targetRatio),
    minFreeRatio: Schema.number().default(DEFAULT_SETTINGS.minFreeRatio),
    keepRecentResults: Schema.number().default(DEFAULT_SETTINGS.keepRecentResults),
    minResultTokens: Schema.number().default(DEFAULT_SETTINGS.minResultTokens),
    verbose: Schema.boolean().default(DEFAULT_SETTINGS.verbose),
    logFile: Schema.string().default(DEFAULT_SETTINGS.logFile),
  })

  settings

  constructor(ctx, config = {}) {
    super(ctx, 'toolResultPruner')
    this.settings = resolveSettings(config)
  }

  // Same contract as dsh-compaction-tool-result-pruner's pruneSession: rewrite surface tool results in place, each
  // replacement preceded by a compaction/prune shadow-price event, and report what landed.
  pruneSession(session) {
    const pruned = []
    let charsRemoved = 0
    const record = { time: new Date().toISOString(), session: session?.id ?? null }
    try {
      const meter = this.ctx.tokenMeter
      const totalTokens = meter.measure(session).totalTokens
      const surfaceEvents = [...session.surface.nodes].map((seq) => ({ seq, event: session.eventAt(seq) }))
      const units = collectUnits(surfaceEvents, (message) => meter.estimateMessage(message))
      const plan = planElisions(units, totalTokens, this.settings)
      Object.assign(record, { totalTokens, targetTokens: plan.targetTokens, toolResults: units.length })
      if (plan.chosen.length === 0) {
        this.report({ ...record, elided: 0, skipped: plan.skippedReason || 'nothing to elide' })
        return { pruned, charsRemoved }
      }
      for (const unit of plan.chosen) {
        const message = freezeMessage({
          ...unit.message,
          content: [{ ...unit.result, content: [{ type: 'text', text: unit.stubText }] }],
        })
        session.append('compaction/prune', {
          shadowedRange: { start: unit.seq, end: unit.seq },
          shadowedSeqs: [unit.seq],
          shadowedTokenCount: unit.tokens,
        })
        const replacement = session.append('tool/result', { ...unit.event.data, message }, {
          surfaceOp: { op: 'replace', startSeq: unit.seq, endSeq: unit.seq },
          sourceEventSeqs: [unit.seq],
        })
        pruned.push({ originalSeq: unit.seq, replacementSeq: replacement.seq, callId: unit.callId,
          charsBefore: unit.chars, charsAfter: unit.stubText.length })
        charsRemoved += unit.chars - unit.stubText.length
      }
      const supersededCount = plan.chosen.filter((unit) => unit.reason).length
      this.report({ ...record, elided: pruned.length, superseded: supersededCount, older: pruned.length - supersededCount,
        freedTokensEstimate: plan.freedTokens, totalTokensAfter: meter.measure(session).totalTokens,
        firstElidedSeq: plan.chosen[0].seq })
    } catch (error) {
      this.report({ ...record, elided: pruned.length, failedOpen: String(error?.message ?? error) })
    }
    return { pruned, charsRemoved }
  }

  report(record) {
    if (this.settings.verbose) {
      const line = record.failedOpen ? `failed open after ${record.elided} stubs: ${record.failedOpen}`
        : record.elided === 0 ? `at ${record.totalTokens} tokens: ${record.skipped}; the summary compaction decides`
        : `at ${record.totalTokens} tokens: elided ${record.elided} tool results (${record.superseded} superseded, ` +
          `${record.older} older), ~${record.freedTokensEstimate} tokens -> ${record.totalTokensAfter}`
      process.stderr.write(`[context-manager] ${line}\n`)
    }
    if (this.settings.logFile) {
      try { appendFileSync(this.settings.logFile, `${JSON.stringify(record)}\n`) } catch { /* logging never blocks */ }
    }
  }
}
