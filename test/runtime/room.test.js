/**
 * The room the band plays in (runtime/src/room.cpp), held against what is known of rooms. Needs npm run runtime.
 *
 * Each room's answer to one click is measured: how long it takes to fall 60 dB, against Eyring's formula (sound going
 * every way at once) and against every mirror image summed one by one (nothing scattered); how loud it all is, against
 * the formula for a room full of sound; where and how loud the first reflections are, against the mirror images.
 */
import assert from 'node:assert/strict';
import { test } from 'node:test';
import { rt, skip } from '../engine.js';

const RATE = 48000, C = 343;
const enc = new TextEncoder();
const str = (s, f) => { const b = enc.encode(s), p = rt._malloc(b.length + 1); rt.HEAPU8.set(b, p); rt.HEAPU8[p + b.length] = 0; try { return f(p); } finally { rt._free(p); } };
const echo = (room, octave) => str(JSON.stringify(room), (p) => rt._rs_room_echo(p, octave));
/** What a room adds to a sound (left, right). */
function inRoom(room, x, { pan = 0, rate = RATE } = {}) {
  const n = x.length, p = rt._malloc(12 * n), h = () => new Float32Array(rt.HEAPU8.buffer, p, 3 * n);
  h().fill(0);
  h().set(x);
  str(JSON.stringify(room), (r) => rt._rs_room_run(r, rate, pan, p, p + 4 * n, p + 8 * n, n));
  const out = h().slice();
  rt._free(p);
  return [out.subarray(n, 2 * n), out.subarray(2 * n)];
}
const click = (s, rate = RATE) => { const x = new Float32Array(Math.round(s * rate)); x[0] = 1; return x; };
/** An octave of it: a two-pole band-pass run twice. */
function octave(x, f) {
  const w = 2 * Math.PI * f / RATE, a = Math.sin(w) / (2 * 1.4), b0 = a / (1 + a), a1 = -2 * Math.cos(w) / (1 + a), a2 = (1 - a) / (1 + a);
  const once = (v) => { const y = new Float64Array(v.length); for (let i = 0; i < v.length; i++) y[i] = b0 * (v[i] - (v[i - 2] ?? 0)) - a1 * (y[i - 1] ?? 0) - a2 * (y[i - 2] ?? 0); return y; };
  return once(once(x));
}
const energy = (x) => x.reduce((s, v) => s + v * v, 0), dB = (e) => 10 * Math.log10(e);
/** How long it takes to fall 60 dB (s), by its fall from 5 to 25 dB under all of it. */
function falls(x) {
  const all = energy(x);
  let left = all, from = -1;
  for (let i = 0; i < x.length; i++) {
    left -= x[i] * x[i];
    if (from < 0 && left < all * 10 ** -0.5) from = i;
    if (left < all * 10 ** -2.5) return 3 * (i - from) / RATE;
  }
  return NaN;
}
const ROOMS = {
  studio: {},
  bare: { length: 5, width: 4, height: 2.6, distance: 2, walls: 'concrete', floor: 'concrete', ceiling: 'concrete' },
  parlour: { length: 7, width: 5, height: 3.2, distance: 2.5, walls: 'plaster', floor: 'carpet', ceiling: 'plaster' },
  dead: { length: 4, width: 3, height: 2.4, distance: 1.5, walls: 'curtain', floor: 'carpet', ceiling: 'acoustic' },
  hall: { length: 30, width: 18, height: 12, distance: 6, walls: 'plaster', floor: 'audience', ceiling: 'plaster' },
};
// how long every mirror image, summed, takes to fall 60 dB at 250 Hz, 1 kHz and 4 kHz (s; worked out once, apart from the engine)
const IMAGES = { studio: [1.04, 1.15, 1.0], bare: [3.81, 3.67, 1.55], parlour: [1.33, 1.69, 1.28], dead: [0.2, 0.08, 0.09], hall: [4.51, 5.72, 3.01] };

test('room: it echoes as long as the formulas have it', { skip }, () => {
  for (const [name, room] of Object.entries(ROOMS)) {
    [1, 3, 5].forEach((o, i) => {
      const formula = echo(room, o), ours = falls(octave(inRoom(room, click(Math.max(0.3, 3 * formula)))[0], 125 * 2 ** o));
      assert.ok(ours > 0.65 * formula - 0.02 && ours < 1.15 * Math.max(IMAGES[name][i], formula) + 0.04, `${name} at ${125 * 2 ** o} Hz: ${ours.toFixed(2)} s, by formula ${formula.toFixed(2)}, by images ${IMAGES[name][i]}`);
    });
  }
});

test('room: as loud as a room full of sound is', { skip }, () => {
  for (const [name, room] of Object.entries(ROOMS)) {
    const r = { length: 6, width: 5, height: 2.7, distance: 1, ...room }, V = r.length * r.width * r.height, S = 2 * (r.length * r.width + r.length * r.height + r.width * r.height);
    for (const o of [1, 3, 5]) {
      const T = echo(room, o), a = 1 - Math.exp(-24 * Math.LN10 / C * V / T / S), x = click(Math.max(0.3, 2.5 * T)), f = 125 * 2 ** o;
      const theory = dB(16 * Math.PI * (1 - a) / (S * a) * r.distance ** 2);
      const ours = dB(energy(octave(inRoom(room, x)[0], f)) / energy(octave(x, f)));
      assert.ok(Math.abs(ours - theory) < 5.5, `${name} at ${f} Hz: ${ours.toFixed(1)} dB over the straight sound, by formula ${theory.toFixed(1)}`);
    }
  }
});

test('room: a hard floor is heard where the mirror image in it is, and as loud', { skip }, () => {
  // the band 0.8 m up, the listener 1.2 m, 3 m apart; every other surface far off
  const room = { length: 20, width: 20, height: 20, distance: 3, walls: 'acoustic', floor: 'concrete', ceiling: 'acoustic' };
  const x = click(0.02), [l] = inRoom(room, x), straight = Math.hypot(3, 0.4), by = Math.hypot(3, 2.0), at = Math.round((by - straight) / C * RATE);
  const top = l.reduce((m, v, i) => (Math.abs(v) > Math.abs(l[m]) ? i : m), 0);
  assert.ok(Math.abs(top - at) <= 1, `${top} samples after the straight sound, not ${at}`);
  const loud = Math.sqrt(energy(octave(l, 1000)) / energy(octave(x, 1000)));
  assert.ok(Math.abs(loud / (3 / by * Math.sqrt(0.98)) - 1) < 0.05, `${loud} as loud as the straight sound`);
});

test('room: more of it from farther off, its own in each ear, and it dies away to nothing', { skip }, () => {
  const x = click(1), all = (r) => dB(energy(inRoom(r, x)[0]));
  const more = all({ distance: 4 }) - all({ distance: 0.5 });
  assert.ok(more > 13 && more < 23, `eight times as far: ${more.toFixed(1)} dB more room`);   // (18 dB, by distance squared)
  // high up, the late echoes in the two ears are mostly their own
  const ears = inRoom(ROOMS.parlour, x).map((v) => octave(v, 4000).subarray(RATE * 0.05));
  const both = ears[0].reduce((s, v, i) => s + v * ears[1][i], 0) / Math.sqrt(energy(ears[0]) * energy(ears[1]));
  assert.ok(Math.abs(both) < 0.5, `the two ears alike by ${both.toFixed(2)}`);
  // nothing hangs on, however low: not in a dead room, nor at other rates
  for (const rate of [32000, 48000, 192000]) {
    const end = inRoom(ROOMS.dead, click(1, rate), { rate, pan: 0.4 }).map((v) => energy(v.subarray(rate * 0.6)) / energy(v));
    assert.ok(end.every((e) => e < 1e-6), `after 0.6 s at ${rate} Hz: ${end}`);
  }
});
