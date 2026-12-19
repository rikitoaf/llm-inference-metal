// Unit test of plugins/dsh-plugin-runaway with a fake dsh context (no dsh, no model):
//   node --test scripts/test-runaway.mjs
// Covers the web path that the headless end-to-end test (scripts/test-runaway-e2e.sh) cannot reach. In dsh web the
// request after a rescue is seeded from the last logged header, which still says reasoningEffort "off" (no model
// selection strips it, unlike headless): the plugin must take it back out. 2026-12-08: 120 of 139 requests ran with
// thinking off because nothing did.
import { test } from 'node:test'
import assert from 'node:assert/strict'
import { apply } from '../plugins/dsh-plugin-runaway/index.mjs'

function createFakeDsh() {
  const handlers = new Map()
  const steeredTexts = []
  const agent = { steer: (message) => steeredTexts.push(message.content.map((part) => part.text).join('')) }
  apply({ on: (eventName, handler) => handlers.set(eventName, handler) }, { verbose: false })
  return {
    steeredTexts,
    preStep: (turn) => handlers.get('agent/pre-step')({ agent, turn }, async () => ({ kind: 'enter', messages: [] })),
    finish: (kind) => handlers.get('agent/assistant-stream')({ agent, frame: { type: 'chunk', chunk: { type: 'finish', reason: { kind } } } }),
    turnStopping: () => handlers.get('agent/turn-stopping')({ agent }),
    request: (seedConfig) => handlers.get('agent/request')({ agent }, async () => seedConfig),
  }
}

test('the rescue request runs with thinking off, the next one gets the default effort back (web path)', async () => {
  const dsh = createFakeDsh()
  await dsh.preStep(1)
  dsh.finish('max-tokens')
  await dsh.turnStopping()
  assert.equal(dsh.steeredTexts.length, 1)
  assert.match(dsh.steeredTexts[0], /hit the output limit/)
  const route = { provider: 'llama-local', model: 'qwen3.8-27b-local' }
  assert.deepEqual(await dsh.request({ ...route }), { ...route, reasoningEffort: 'off' })
  // dsh web seeds the next request from the logged header, which now says "off": it must go, so the default applies.
  assert.deepEqual(await dsh.request({ ...route, reasoningEffort: 'off' }), { ...route })
  // and later requests are left alone
  assert.deepEqual(await dsh.request({ ...route, reasoningEffort: 'high' }), { ...route, reasoningEffort: 'high' })
})

test('an explicit effort before the rescue comes back as that effort', async () => {
  const dsh = createFakeDsh()
  await dsh.preStep(1)
  dsh.finish('max-tokens')
  await dsh.turnStopping()
  assert.equal((await dsh.request({ reasoningEffort: 'xhigh' })).reasoningEffort, 'off')
  assert.equal((await dsh.request({ reasoningEffort: 'off' })).reasoningEffort, 'xhigh')
})

test('a request that already has another effort is not touched (headless: the model selection resets it)', async () => {
  const dsh = createFakeDsh()
  await dsh.preStep(1)
  dsh.finish('max-tokens')
  await dsh.turnStopping()
  await dsh.request({})
  assert.deepEqual(await dsh.request({ reasoningEffort: 'high' }), { reasoningEffort: 'high' })
})

test('after a rescue the turn keeps going while the model calls tools, and ends when it stops', async () => {
  const dsh = createFakeDsh()
  await dsh.preStep(1)
  dsh.finish('max-tokens')
  await dsh.turnStopping()
  for (const step of [2, 3, 4]) {
    await dsh.preStep(1)
    dsh.finish('tool-calls')
    await dsh.turnStopping()
    assert.equal(dsh.steeredTexts.length, step, `step ${step} got a continue steer`)
    assert.match(dsh.steeredTexts.at(-1), /^Continue the task/)
  }
  await dsh.preStep(1)
  dsh.finish('stop')
  await dsh.turnStopping()
  assert.equal(dsh.steeredTexts.length, 4, 'no steer once the model stopped by itself')
})

test('a turn without a rescue gets no continue steers', async () => {
  const dsh = createFakeDsh()
  await dsh.preStep(1)
  dsh.finish('max-tokens')
  await dsh.turnStopping()
  await dsh.preStep(2)   // a new turn
  dsh.finish('tool-calls')
  await dsh.turnStopping()
  assert.equal(dsh.steeredTexts.length, 1)
})

test('at most maxContinues rescues per turn', async () => {
  const dsh = createFakeDsh()
  for (let rescue = 0; rescue < 3; rescue += 1) {
    await dsh.preStep(1)
    dsh.finish('max-tokens')
    await dsh.turnStopping()
  }
  assert.equal(dsh.steeredTexts.filter((text) => /hit the output limit/.test(text)).length, 2)
})
