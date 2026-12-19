import { test } from 'node:test';
import assert from 'node:assert/strict';
import { INSTRUMENTS } from '../../src/instruments/index.js';
import { buildGrid } from '../../src/engine/grid.js';
import { makeExcitation, addHit, makeOutput } from '../../src/engine/params.js';
import { coupledCore, rms } from './helpers.js';

const spec = INSTRUMENTS.hihat, G = 32, R = 15.5, fs = 48000;
const grid = buildGrid(spec, G, R, {});
const top = [...grid.ix].filter((k) => grid.fields.top[k]), bottom = [...grid.ix].filter((k) => !grid.fields.top[k]);
const pairs = [...grid.ix].filter((k) => grid.fields.gap[k] < 1e8 && grid.inside[k + G / 2]);

/** Play a script of events ({at: seconds, hit?: strength, pedal?, rate?: Hz}) and record output and worst overlap. */
async function play(ui, script, seconds) {
  const K = spec.steps(ui, fs, R), P = spec.setParams(ui, fs, K, R), core = await coupledCore(spec, grid), ex = makeExcitation(), out = makeOutput(spec, fs);
  const z = spec.rodTarget(script[0]?.pedal0 ?? 0); Object.assign(ex.act, { z, v: 0, T: z, w: 2 * Math.PI * 12 });
  ex.mk = grid.ix.find((k) => k % G === 3 && Math.floor(k / G) === 16);
  for (let b = 0; b < 40; b++) core.run(128, P, ex, K, fs);                      // settle
  const o = []; let t = 0, overlap = 0, topMax = 0, botMax = 0;
  const step = () => {
    o.push(...out(core.run(64, P, ex, K, fs))); t += 64;
    const u = core.getState().cur;
    for (const k of pairs) overlap = Math.max(overlap, -(grid.fields.gap[k] + ex.act.z + u[k] - u[k + G / 2]));
    for (const k of top) topMax = Math.max(topMax, Math.abs(u[k]));
    for (const k of bottom) botMax = Math.max(botMax, Math.abs(u[k]));
  };
  for (const ev of script) {
    while (t < ev.at * fs) step();
    if (ev.hit) addHit(ex, { x: 4.6, y: 17.5, w: 1.0, amp: 0.5 * ev.hit, durS: 8 }, ex.samp);
    if (ev.pedal !== undefined) { ex.act.T = spec.rodTarget(ev.pedal); ex.act.w = 2 * Math.PI * (ev.rate ?? 12); }
  }
  while (t < seconds * fs) step();
  return { o, overlap, topMax, botMax };
}
const level = (x, t, d = 0.02) => rms(x, Math.round(t * fs), Math.round(d * fs));
const UI = { tension: 0.5, damp: 0.3, wash: 0.6 };

test('hi-hat: open, the bottom cymbal stays still when the top is hit (no contact, no leak through the grid)', async () => {
  const r = await play(UI, [{ at: 0.01, hit: 1, pedal0: 0 }], 0.3);
  assert.ok(r.topMax > 0.05, `top moved ${r.topMax}`);
  assert.ok(r.botMax < 1e-3 * r.topMax, `bottom moved ${r.botMax} (top ${r.topMax})`);   // only the air between them couples them
});

test('hi-hat: open rings longer than half-open or closed', async () => {
  const lv = {};
  for (const [name, pedal] of [['open', 0], ['half', 0.88], ['closed', 1]]) {
    const r = await play(UI, [{ at: 0.01, hit: 1, pedal0: pedal }], 0.3);
    lv[name] = level(r.o, 0.08) / level(r.o, 0.012);
  }
  assert.ok(lv.open > 2 * lv.half && lv.open > 1.5 * lv.closed, JSON.stringify(lv));
});

test('hi-hat: the foot closes the cymbals with a chick, and they never overlap more than a fraction of a millimetre', async () => {
  const quiet = await play(UI, [{ at: 0.01, pedal0: 0 }], 0.2);
  const chick = await play(UI, [{ at: 0.01, pedal0: 0 }, { at: 0.05, pedal: 1, rate: 200 }], 0.25);
  const peak = (x) => x.reduce((m, v) => Math.max(m, Math.abs(v)), 0);
  assert.ok(peak(chick.o) > 100 * (peak(quiet.o) + 1e-9), `chick ${peak(chick.o)} vs silence ${peak(quiet.o)}`);
  assert.ok(chick.overlap < 0.35 * 0.14, `overlap ${chick.overlap} units (${(chick.overlap / 0.14).toFixed(2)} mm)`);
});

test('hi-hat: stable at every corner, including slams and clamped crashes', async () => {
  for (const tension of [0, 1]) for (const wash of [0, 1]) for (const damp of [0, 1]) {
    const ui = { tension, damp, wash };
    const r = await play(ui, [{ at: 0.01, hit: 1.5, pedal0: 0.9 }, { at: 0.03, pedal: 1, rate: 300 }, { at: 0.06, hit: 1.5 }, { at: 0.1, pedal: 0, rate: 40 }], 0.5);
    assert.ok(r.o.every(Number.isFinite), JSON.stringify(ui));
    assert.ok(level(r.o, 0.46) < level(r.o, 0.07), `${JSON.stringify(ui)}: grows`);
    assert.ok(r.overlap < 0.6 * 0.14, `${JSON.stringify(ui)}: overlap ${r.overlap}`);
  }
});

test('hi-hat GPU schedule: skips the exchange only while the cymbals are apart, and the crash only once open and quiet', async () => {
  const run = async (pedal) => {
    const K = spec.steps(UI, fs, R), P = spec.setParams(UI, fs, K, R), core = await coupledCore(spec, grid), ex = makeExcitation(), mem = {};
    const z = spec.rodTarget(pedal); Object.assign(ex.act, { z, v: 0, T: z, w: 2 * Math.PI * 12 });
    for (let b = 0; b < 20; b++) core.run(128, P, ex, K, fs);
    addHit(ex, { x: 4.6, y: 17.5, w: 1.0, amp: 0.5, durS: 8 }, ex.samp);
    const seen = [];
    // 1.25 s: an open hat's stretching is still above the limit half a second on (as on the 88² grid it was tuned on)
    for (let b = 0; b < 150; b++) { seen.push(spec.schedule(P, grid, ex, { u: core.getState().cur }, fs, mem)); core.run(400, P, ex, K, fs); }
    return seen;
  };
  const open = await run(0), closed = await run(1);
  assert.ok(open.every((d) => d.cx === 0), 'open: the cymbals never come close, no exchange');
  assert.ok(open[0].vk === undefined && open.at(-1).vk === 0, 'open: the crash runs through the hit, then stops once quiet');
  assert.ok(closed.every((d) => d.cx === 1 && d.vk === undefined), 'closed: exchange and crash always on');
});
