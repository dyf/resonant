import { test } from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync, readdirSync, statSync } from 'node:fs';
import { join } from 'node:path';
import { ROOT } from './helpers.js';
import { skip, render as renderOn } from '../engine.js';
import { PIECES } from '../../src/core/kit.js';

// The engine headless (docs/headless.md): its offline renderer (CPU voices) in plain Node, with no browser globals.
// Its GPU voices offline: test/runtime/gpu-offline.test.js (they need Dawn as navigator.gpu before the engine loads).
const RATE = 48000;
const render = async (score, { stems = false } = {}) => renderOn(score, { rate: RATE, stems });
/** What each kind of piece plays: a stroke, a note, a chord. */
const playOf = (piece, t) => piece === 'bass' || piece === 'piano' ? [{ t, piece, gesture: 'note', on: true, pitch: 40, vel: 0.9 }]
  : piece === 'guitar' ? [{ t, piece, gesture: 'chord', on: true, frets: [0, 2, 2, 1, 0, 0], vel: 0.9 }]
  : [{ t, piece, gesture: 'strike', vel: 1 }];
const peak = (x, i0 = 0, i1 = x.length) => { let m = 0; for (let i = i0; i < i1; i++) m = Math.max(m, Math.abs(x[i])); return m; };
const onset = (x, frac = 0.05) => { const thr = frac * peak(x); return x.findIndex((v) => Math.abs(v) > thr); };

test('headless: no browser globals here', () => {
  for (const name of ['window', 'document', 'requestAnimationFrame', 'AudioContext', 'AudioWorkletProcessor']) assert.equal(globalThis[name], undefined, name);
  assert.equal(globalThis.navigator?.gpu, undefined);
});

test('headless: nothing below the page names the page', () => {
  const dirs = readdirSync(join(ROOT, 'src')).filter((d) => d !== 'app' && statSync(join(ROOT, 'src', d)).isDirectory());
  assert.ok(dirs.includes('engine') && dirs.includes('instruments'));
  const files = (d) => readdirSync(d).flatMap((f) => (statSync(join(d, f)).isDirectory() ? files(join(d, f)) : f.endsWith('.js') ? [join(d, f)] : []));
  for (const d of dirs) for (const f of files(join(ROOT, 'src', d))) {
    if (f.endsWith('worklet.js') || f.endsWith('voice-worker.js')) continue;   // the thread entry points
    const code = readFileSync(f, 'utf8').replace(/\/\*[\s\S]*?\*\/|\/\/.*$/gm, '');   // code, not comments
    assert.doesNotMatch(code, /\b(window|document|requestAnimationFrame|navigator\.gpu)\b|from '\.\.\/app\//, f);
  }
});

test('headless: every piece of the kit plays on the CPU', { skip }, async () => {
  const pieces = Object.keys(PIECES);
  const res = await render({ seconds: 0.6, kit: Object.fromEntries(pieces.map((p) => [p, {}])), events: pieces.flatMap((p) => playOf(p, 0.05)) }, { stems: true });
  assert.equal(res.left.length, Math.ceil(0.6 * RATE));
  assert.ok(res.left.every(Number.isFinite) && res.right.every(Number.isFinite));
  assert.ok(peak(res.left) > 0.01 && peak(res.right) > 0.01, 'the mix is silent');
  for (const p of pieces) {
    const x = res.stems[p];
    assert.ok(peak(x, 0, Math.round(0.045 * RATE)) < 0.01 * peak(x), `${p} sounds before its stroke`);   // (the snare's wires settle on the head at the start: a whisper)
    assert.ok(peak(x) > 1e-3, `${p} is silent (peak ${peak(x)})`);
  }
});

test('headless: a stroke sounds at its time, to the millisecond', { skip }, async () => {
  for (const piece of ['snare', 'kick', 'bass']) {
    const t = 0.3137;
    const res = await render({ seconds: 0.5, kit: { [piece]: {} }, events: playOf(piece, t) }, { stems: true });
    const at = onset(res.stems[piece]) / RATE;
    assert.ok(at >= t && at < t + 0.003, `${piece}: onset at ${at.toFixed(4)} s for a stroke at ${t} s`);
  }
});

test('headless: the same score and seed give the same samples', { skip }, async () => {
  const score = {
    seconds: 1, seed: 7, kit: { snare: {}, kick: {}, guitar: {} },
    events: [...playOf('kick', 0), ...playOf('snare', 0.25), ...playOf('guitar', 0.4), { t: 0.5, piece: 'snare', set: { tension: 0.8 } }, ...playOf('snare', 0.6)],
  };
  const a = await render(score), b = await render(score);
  assert.deepEqual(a.left, b.left);
  assert.deepEqual(a.right, b.right);
  const c = await render({ ...score, seed: 8 });   // the strokes' scatter and the strum differ
  assert.notDeepEqual(a.left, c.left);
});

test('headless: a setting changed mid-score changes the sound from then on', { skip }, async () => {
  const score = (tension) => ({ seconds: 1.2, kit: { snare: {} }, events: [...playOf('snare', 0.05), { t: 0.6, piece: 'snare', set: { tension } }, ...playOf('snare', 0.65)] });
  const a = await render(score(0.2)), b = await render(score(0.9));
  const cut = Math.round(0.6 * RATE);
  assert.deepEqual(a.left.subarray(0, cut - 2048), b.left.subarray(0, cut - 2048));   // the same until the change
  assert.notDeepEqual(a.left.subarray(cut), b.left.subarray(cut));
});
