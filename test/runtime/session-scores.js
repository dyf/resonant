/** A score held against the frozen render of it, for session.test.js and session-long.test.js. */
import assert from 'node:assert/strict';
import { skip } from '../engine.js';
import { frozen } from '../fixtures/frozen.js';
import { elsewhere } from './elsewhere.js';

const RUNS = new URL('./session-runs.js', import.meta.url);
const peak = (x) => x.reduce((m, v) => Math.max(m, Math.abs(v)), 0);
const check = skip ? null : frozen('session');
/** A score rendered by the C++, beside the mix and over the wire, each as the JavaScript's Offline rendered it. */
export async function same(name, score, { rate = 48000, seed = score.seed ?? 1 } = {}) {
  const both = await Promise.all([false, true].map((wire) => elsewhere(RUNS, 'native', score, rate, seed, wire)));
  for (const [i, b] of both.entries()) {
    const wire = !!i, what = wire ? `${name} (over the wire)` : name;
    for (const [p, x] of Object.entries(b.stems)) assert.ok(peak(x) > 0, `${what}: stem ${p} is silent`);
    check(`${name}: stems`, Object.keys(b.stems).sort());
    for (const [p, x] of Object.entries(b.stems)) check(`${name}: stem ${p}`, x);
    for (const ch of ['left', 'right']) check(`${name}: ${ch}`, b[ch]);
  }
}
export const hit = (t, piece, vel = 1, more = {}) => ({ t, piece, gesture: 'strike', vel, ...more });
