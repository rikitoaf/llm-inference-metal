// Unit test for plugins/dsh-plugin-context-manager: builds a fake dsh session (surface seqs, events, append with
// surfaceOp replace) and a fake token meter, then checks what pruneSession elides and what it keeps. Run:
//   node scripts/test-context-manager.mjs        exits non-zero on any mismatch
import ContextManager, { collectUnits, planElisions, resolveSettings, STUB_PREFIX } from '../plugins/dsh-plugin-context-manager/index.mjs'

let failures = 0
const check = (label, got, want) => {
  const ok = JSON.stringify(got) === JSON.stringify(want)
  if (!ok) failures++
  console.log(`${ok ? 'ok  ' : 'FAIL'} ${label}: ${JSON.stringify(got)}${ok ? '' : ` (want ${JSON.stringify(want)})`}`)
}

const CHARS_PER_TOKEN = 4
const textOf = (message) => (message.content ?? []).flatMap((block) =>
  block.type === 'text' ? [block.text] : block.type === 'tool-result' ? block.content.map((inner) => inner.text ?? '') : [])
  .join('')
const estimateMessage = (message) => Math.ceil(textOf(message).length / CHARS_PER_TOKEN) + 4

// A session in dsh's shape: assistant/message events with tool-call blocks, tool/result events answering them.
function fakeSession(steps, userText = 'fix the bug') {
  const events = []
  const surface = []
  const push = (type, data) => { const seq = events.length; events.push({ type, seq, data }); surface.push(seq); return seq }
  push('user/message', { message: { role: 'user', content: [{ type: 'text', text: userText }] } })
  steps.forEach((step, index) => {
    const callId = `call-${index}`
    push('assistant/message', { message: { role: 'assistant', content: [
      { type: 'text', text: `step ${index}` },
      { type: 'tool-call', id: callId, name: step.name, arguments: JSON.stringify(step.args) }] } })
    push('tool/result', { turn: 1, step: index, message: { role: 'tool', source: { kind: 'tool', callId },
      content: [{ type: 'tool-result', toolCallId: callId, isError: false, content: [{ type: 'text', text: step.output }] }] } })
  })
  return {
    id: 'session-test',
    events,
    surface: { nodes: surface },
    eventAt: (seq) => events[seq],
    append(type, data, options) {
      const seq = events.length
      events.push({ type, seq, data })
      const op = options?.surfaceOp
      if (op?.op === 'replace') surface.splice(surface.indexOf(op.startSeq), 1, seq)
      return { seq }
    },
  }
}
const meter = { estimateMessage, measure: (session) => ({ totalTokens: session.surface.nodes
  .map((seq) => session.eventAt(seq)).reduce((sum, event) => sum + estimateMessage(event.data.message), 0) }) }
const run = (session, config) => {
  const manager = Object.create(ContextManager.prototype)
  Object.assign(manager, { ctx: { tokenMeter: meter }, settings: resolveSettings({ verbose: false, ...config }) })
  return manager.pruneSession(session)
}
const surfaceTexts = (session) => session.surface.nodes.map((seq) => session.eventAt(seq))
  .filter((event) => event.type === 'tool/result').map((event) => textOf(event.data.message))
const big = (label, kilo) => `${label} `.repeat(Math.ceil(kilo * 1000 / (label.length + 1)))

{ // superseded results go first: a read of a file later edited, and a bash command that ran again
  const steps = [
    { name: 'read', args: { file_path: '/repo/a.js' }, output: big('a-old', 20) },           // 0 superseded (edited)
    { name: 'bash', args: { command: 'npm test' }, output: big('test-run-1', 20) },          // 1 superseded (ran again)
    { name: 'read', args: { file_path: '/repo/b.js' }, output: big('b', 20) },               // 2 older
    { name: 'edit', args: { file_path: '/repo/a.js', old_string: 'x', new_string: 'y' }, output: 'ok' },
    { name: 'bash', args: { command: 'npm test' }, output: big('test-run-2', 20) },
    ...Array.from({ length: 6 }, (_, i) => ({ name: 'grep', args: { pattern: `p${i}` }, output: big(`g${i}`, 4) })),
  ]
  const session = fakeSession(steps)
  const units = collectUnits(session.surface.nodes.map((seq) => ({ seq, event: session.eventAt(seq) })), estimateMessage)
  check('reasons', units.map((unit) => unit.reason), ['the file changed later', 'the same call ran again later', '', '',
    '', '', '', '', '', '', ''])
  const before = meter.measure(session).totalTokens
  const plan = planElisions(units, before, resolveSettings({}))
  check('plan elides the two superseded results before any older one', plan.chosen.map((unit) => unit.tool), ['read', 'bash', 'read'])
  const result = run(session, {})
  check('three stubs landed', result.pruned.length, 3)
  const texts = surfaceTexts(session)
  check('stub for the edited read names the file and how to recover', texts[0].startsWith(`${STUB_PREFIX}`) &&
    texts[0].includes('/repo/a.js') && texts[0].includes('the file changed later') && texts[0].includes('Read the file again'), true)
  check('stub for the repeated command names it', texts[1].includes('`npm test`') && texts[1].includes('Run it again'), true)
  check('the latest npm test output is kept', texts[4].startsWith('test-run-2'), true)
  check('the last 6 results are kept', texts.slice(-6).every((text) => !text.startsWith(STUB_PREFIX)), true)
  const after = meter.measure(session).totalTokens
  check('under 60% of the measured total afterwards', after <= Math.floor(before * 0.6), true)
  check('a prune shadow event precedes each replacement', session.events.filter((event) => event.type === 'compaction/prune').length, 3)
  check('replacement keeps toolCallId and isError', (() => {
    const replaced = session.eventAt(session.surface.nodes[2]).data.message.content[0]
    return [replaced.toolCallId, replaced.isError]
  })(), ['call-0', false])
  check('user message untouched', textOf(session.eventAt(session.surface.nodes[0]).data.message), 'fix the bug')
  // compaction-basic calls the pruner only at a threshold crossing (one batch each); a later call never re-stubs stubs
  const firstReplacements = new Set(result.pruned.map((entry) => entry.replacementSeq))
  const second = run(session, {})
  check('a later call leaves the earlier stubs alone', second.pruned.some((entry) => firstReplacements.has(entry.originalSeq)), false)
}

{ // a batch that cannot free minFreeRatio is skipped, so the summary runs alone (no re-prefill + summary back to back)
  const steps = [
    { name: 'read', args: { file_path: '/repo/small.js' }, output: big('s', 3) },
    ...Array.from({ length: 6 }, (_, i) => ({ name: 'read', args: { file_path: `/repo/new${i}.js` }, output: big(`n${i}`, 20) })),
  ]
  const session = fakeSession(steps, big('a long pasted spec', 200))
  const result = run(session, {})
  check('skipped when it would free too little', result.pruned.length, 0)
}

{ // reads of the same file with a different range are not superseded; the same range is
  const steps = [
    { name: 'read', args: { file_path: '/repo/c.js', offset: 1, limit: 100 }, output: big('c1', 10) },
    { name: 'read', args: { file_path: '/repo/c.js', offset: 200, limit: 100 }, output: big('c2', 10) },
    { name: 'read', args: { file_path: '/repo/c.js', offset: 1, limit: 100 }, output: big('c3', 10) },
  ]
  const session = fakeSession(steps)
  const units = collectUnits(session.surface.nodes.map((seq) => ({ seq, event: session.eventAt(seq) })), estimateMessage)
  check('range-aware supersession', units.map((unit) => unit.reason), ['read again later', '', ''])
}

{ // fail-open: a session that rejects the append keeps its context and pruneSession does not throw
  const steps = Array.from({ length: 10 }, (_, i) => ({ name: 'read', args: { file_path: `/repo/f${i}.js` }, output: big(`f${i}`, 20) }))
  const session = fakeSession(steps)
  session.append = () => { throw new Error('session closed') }
  let threw = false
  let result
  try { result = run(session, {}) } catch { threw = true }
  check('fail-open: no throw, nothing pruned', [threw, result?.pruned.length], [false, 0])
}

check('settings reject a target ratio of 1', (() => { try { resolveSettings({ targetRatio: 1 }); return 'accepted' } catch { return 'rejected' } })(), 'rejected')

console.log(failures === 0 ? 'all passed' : `${failures} failed`)
process.exit(failures === 0 ? 0 : 1)
