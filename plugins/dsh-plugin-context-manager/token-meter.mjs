// Calibrated token meter for Qwen4 (2026-12-07): dsh's token meter with Qwen's real text density, so compaction
// fires before a request crosses the compaction point instead of after.
//
// Why: dsh-token-meter starts from the server's exact usage of the last request and adds new content at a fixed
// 4 characters a token. Qwen4's tokenizer makes every digit a token and runs denser than that on almost everything an
// agent reads. Measured with the served tokenizer.json on 10 kinds of agent content (round 2, 2026-12-07), the fixed
// rule undercounted:
//   file reads full of numbers -44%, JSON -45%, server logs -38%, Chinese text -40%, markdown notes -26%,
//   bash -20%, JS/Python/C++ source -1% to -8%.
// In round 2's R3 the model read 30 files in one step: dsh priced the batch at ~121K, under the ~163.8K compaction
// point, and sent a 211,228-token request that spilled its KV to the SSD (logs/qwen4/tuning/20261207-113310-round2).
//
// What it does: estimateMessage and measure() price text by character class. Digits cost 1.3 tokens each, other
// non-ASCII characters 0.7, other ASCII characters 3.5 a token. On the 10 samples these never undercounted and
// overcounted by at most 17%. The total still starts from the server's exact usage of the last request, so the
// correction covers only what changed since that request. Stubs that replaced older results count at their real
// (smaller) size too.
//
// Wiring: config/dsh/context-manager.cordis.patch.yml disables the token-meter row and inserts this one in its place.
// The base service's session projections (tokenUsage, contextPressure, contextBreakdown) keep the fixed rule; they
// only feed displays.
import { TokenMeter } from '@deepseek-ai/dsh-token-meter'
import { deriveEventMessage } from '@deepseek-ai/dsh-session'
import { deepFreeze } from '@deepseek-ai/dsh-util-values'

export const TOKENS_PER_DIGIT = 1.3
export const TOKENS_PER_NON_ASCII_CHARACTER = 0.7
export const ASCII_CHARACTERS_PER_TOKEN = 3.5
const BASE_CHARACTERS_PER_TOKEN = 4   // dsh-token-meter's CHARS_PER_TOKEN, which this corrects

// Qwen4 tokens of one text, by character class.
export function estimateTextTokens(text) {
  if (typeof text !== 'string' || text.length === 0) return 0
  let digits = 0
  let nonAscii = 0
  for (let index = 0; index < text.length; index += 1) {
    const code = text.charCodeAt(index)
    if (code >= 48 && code <= 57) digits += 1
    else if (code > 127) nonAscii += 1
  }
  const otherCharacters = text.length - digits - nonAscii
  return Math.ceil(digits * TOKENS_PER_DIGIT + nonAscii * TOKENS_PER_NON_ASCII_CHARACTER +
    otherCharacters / ASCII_CHARACTERS_PER_TOKEN)
}

const baseTextTokens = (text) => (typeof text === 'string' ? Math.ceil(text.length / BASE_CHARACTERS_PER_TOKEN) : 0)
const textCorrection = (text) => estimateTextTokens(text) - baseTextTokens(text)

// Tokens to add to dsh's fixed-rule price of these content blocks. It mirrors dsh-token-meter's estimateContent:
// text, reasoning, tool-call name and arguments, and tool-result content are re-priced. Images, files and other
// structural blocks keep the base price, which route pricing replaces anyway.
export function contentCorrection(blocks) {
  let correction = 0
  for (const block of Array.isArray(blocks) ? blocks : []) {
    switch (block?.type) {
      case 'text':
      case 'reasoning':
        correction += textCorrection(block.text)
        break
      case 'tool-call':
        correction += textCorrection(block.name) + textCorrection(block.arguments)
        break
      case 'tool-result':
        correction += contentCorrection(block.content)
        break
      default:
        break
    }
  }
  return correction
}

// Tokens to add to dsh's fixed-rule price of one model-visible message (its estimateMessage).
export function messageCorrection(message) {
  if (!message || !Array.isArray(message.content)) return 0
  if (message.role === 'system') {
    // The base prices a system prompt as all its characters / 4 in one ceil, plus 4 for framing.
    if (message.content.length === 0) return 0
    const text = message.content.map((block) => (block?.type === 'text' ? block.text ?? '' : JSON.stringify(block))).join('')
    return estimateTextTokens(text) - baseTextTokens(text)
  }
  return contentCorrection(message.content)
}

export class CalibratedTokenMeter extends TokenMeter {
  estimateMessage(message) {
    return super.estimateMessage(message) + messageCorrection(message)
  }

  // dsh's measurement with each node priced at Qwen4's density. When the base anchors on the server's usage, only
  // the change since that request is corrected (current surface minus the anchored one); otherwise every node is.
  measure(session, requestHeader) {
    const base = super.measure(session, requestHeader)
    try {
      const corrections = new Map()
      const correctionOf = (seq) => {
        if (!corrections.has(seq)) {
          const event = session.eventAt(seq)
          corrections.set(seq, event === undefined ? 0 : messageCorrection(deriveEventMessage(event)))
        }
        return corrections.get(seq)
      }
      let surfaceCorrection = 0
      const nodes = base.nodes.map((node) => {
        const correction = correctionOf(node.seq)
        surfaceCorrection += correction
        return correction === 0 ? node : { ...node, tokens: node.tokens + correction }
      })
      let totalCorrection = surfaceCorrection
      if (base.baseline.kind === 'usage') {
        const anchorNodes = this._sync(session).anchor?.nodes ?? []
        totalCorrection -= anchorNodes.reduce((sum, node) => sum + correctionOf(node.seq), 0)
      }
      return deepFreeze({
        ...base,
        nodes,
        surfaceTokens: base.surfaceTokens + surfaceCorrection,
        surfaceDeltaTokens: base.surfaceDeltaTokens + (base.baseline.kind === 'usage' ? totalCorrection : 0),
        baseline: base.baseline.kind === 'estimated'
          ? { ...base.baseline, tokens: base.baseline.tokens + surfaceCorrection } : base.baseline,
        totalTokens: Math.max(0, base.totalTokens + totalCorrection),
      })
    } catch {
      return base   // fail open: dsh's own measurement
    }
  }
}

export default CalibratedTokenMeter
