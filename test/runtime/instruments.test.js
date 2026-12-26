/**
 * The instruments as the session sees them (runtime/src/instruments.cpp, with dist/kit_instruments.inc) against
 * src/instruments and src/core/kit.js (docs/native.md, step 3, module 9). Needs npm run runtime.
 *
 * Every instrument's controls and the kit's pieces as emitted; each instrument's defaults; and over random
 * settings (some unset, taking the formulas' own defaults), to the bit: the kick's, toms' and snare's model parameters,
 * beaters, speeds, holds and mic gains; the strings' tables, amps, plucks and pull-offs on every string and fret,
 * hold damping and where notes are placed; the chords and the pedal's rates.
 */
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { existsSync } from 'node:fs';
import { dirname, join } from 'node:path';
import { fileURLToPath } from 'node:url';
import { INSTRUMENTS } from '../../src/instruments/index.js';
import { kick } from '../../src/instruments/kick.js';
import { snare } from '../../src/instruments/snare.js';
import { tom } from '../../src/instruments/tom.js';
import { bass, guitar, CHORDS } from '../../src/instruments/strings.js';
import { defaultsFor } from '../../src/instruments/controls.js';
import { PEDAL_RATES } from '../../src/instruments/gestures.js';
import { PIECES } from '../../src/core/kit.js';
import { KICK_DEFAULTS } from '../../src/kick/model.js';

const MOD = join(dirname(fileURLToPath(import.meta.url)), '..', '..', 'dist', 'runtime', 'runtime_test.mjs');
const skip = existsSync(MOD) ? false : 'needs the runtime built by Emscripten: npm run runtime';
const rt = skip ? null : await (await import('file://' + MOD.replace(/\\/g, '/'))).default();
const str = (s) => rt.stringToNewUTF8(s);
const f64 = (p, n) => new Float64Array(rt.HEAPU8.buffer, p, n);
const ALL = [...Object.values(INSTRUMENTS), snare, kick, tom, bass, guitar];

function rng(seed) { let a = seed >>> 0; return () => { a = (a + 0x6d2b79f5) >>> 0; let t = Math.imul(a ^ (a >>> 15), 1 | a); t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t; return ((t ^ (t >>> 14)) >>> 0) / 4294967296; }; }
/** Calls f with C strings for each argument that is a string, freeing them after. */
function withStr(args, f) { const ps = args.map((a) => (typeof a === 'string' ? str(a) : a)); try { return f(...ps); } finally { ps.forEach((p, i) => typeof args[i] === 'string' && rt._free(p)); } }
/** C++ settings with these values (over the instrument's defaults, or none). */
function settings(ui, inst = '') {
  const s = withStr([inst], (i) => rt._rs_settings_new(i));
  for (const [k, v] of Object.entries(ui)) {
    if (typeof v === 'number') withStr([k], (kp) => rt._rs_settings_num(s, kp, v));
    else withStr([k, v], (kp, vp) => rt._rs_settings_word(s, kp, vp));
  }
  return s;
}
/** Random settings for an instrument's controls: each in range, at an end now and then, or (some) left unset. */
function randomUi(spec, r, unset = 0.15) {
  const ui = {};
  for (const c of spec.controls ?? []) {
    if (c.kind === 'hold' || r() < unset) continue;
    if (c.kind === 'choice') { ui[c.id] = c.options[Math.floor(r() * c.options.length)][0]; continue; }
    const u = r();
    ui[c.id] = u < 0.05 ? c.min : u < 0.1 ? c.max : c.min + (c.max - c.min) * r();
  }
  return ui;
}
const same = (a, b, what) => assert.ok(Object.is(a, b), `${what}: ${a} (C++) vs ${b} (JS)`);

test('the controls and the pieces, as emitted', { skip }, () => {
  const got = JSON.parse(rt.UTF8ToString(rt._rs_instruments_json()));
  assert.deepEqual(got.instruments, ALL.map((s) => ({
    id: s.id, name: s.name, kind: s.kind ?? 'grid', cpuOnly: s.cpuOnly ?? false, detail: s.detail ? [s.detail.live, s.detail.fine, s.detail.min, s.detail.max] : null,
    controls: (s.controls ?? []).map((c) => ({ kind: c.kind, id: c.id, def: c.def ?? null, on: c.on ?? '', min: c.min ?? 0, max: c.max ?? 1, options: (c.options ?? []).map(([v]) => v) })),
  })));
  assert.deepEqual(got.pieces, Object.entries(PIECES).map(([id, p]) => ({ id, inst: p.inst, name: p.name, preset: p.preset ?? {}, mic: p.mic ?? null, at: p.at ?? null, gain: p.gain ?? 1, pan: p.pan ?? 0 })));
  for (const s of ALL) {
    const h = settings({}, s.id);
    assert.deepEqual(JSON.parse(rt.UTF8ToString(rt._rs_settings_json(h))), defaultsFor(s), `${s.id}'s defaults`);
    rt._rs_settings_free(h);
  }
  assert.deepEqual(JSON.parse(rt.UTF8ToString(rt._rs_chords_json())), CHORDS);
  const o = rt._malloc(32); rt._rs_pedal_rates(o);
  assert.deepEqual([...f64(o, 4)], [PEDAL_RATES.calm, PEDAL_RATES.follow, PEDAL_RATES.stamp, PEDAL_RATES.release]);
  rt._free(o);
});

for (const spec of [kick, tom, snare]) {
  test(`the ${spec.id}'s model, beater and mics from its controls`, { skip }, () => {
    const r = rng(spec.id.length * 31), o = rt._malloc(24);
    for (let i = 0; i < 3000; i++) {
      // the formulas' own fallbacks are only for some settings (reso, port, size, the snare's wires): leave those unset now and then
      const ui = randomUi(spec, r, 0), opt = ['reso', 'port', 'size', 'snares', 'wires'];
      for (const k of opt) if (r() < 0.2) delete ui[k];
      const h = settings(ui);
      const want = { ...KICK_DEFAULTS, ...spec.modelParams(ui) };
      const got = JSON.parse(withStr([spec.id], (n) => rt.UTF8ToString(rt._rs_kick_params_json(n, h))));
      for (const k of Object.keys(want)) assert.deepEqual(got[k], want[k], `${spec.id} ${k} at ${JSON.stringify(ui)}`);
      rt._rs_settings_free(h);
      const hard = i % 10 ? r() : i % 20 ? 0 : 1, b = spec.beater(hard);
      withStr([spec.id], (n) => rt._rs_kick_beater(n, hard, o));
      same(f64(o, 3)[0], b.K, 'K'); same(f64(o, 3)[1], b.p, 'p'); same(f64(o, 3)[2], b.lam, 'lam');
      const vel = r();
      same(withStr([spec.id], (n) => rt._rs_kick_speed(n, vel)), spec.speed(vel), 'speed');
    }
    same(withStr([spec.id], (n) => rt._rs_kick_hold(n)), spec.hold, 'hold');
    for (const [mic, g] of Object.entries(spec.outGain)) same(withStr([spec.id, mic], (n, m) => rt._rs_kick_out_gain(n, m)), g, `${mic} gain`);
    assert.equal(withStr([spec.id], (n) => rt.UTF8ToString(rt._rs_kick_mic_default(n))), spec.mic ?? 'inside');
    rt._free(o);
  });
}

for (const spec of [bass, guitar]) {
  test(`the ${spec.id}'s tables, amp, hands and notes from its controls`, { skip }, () => {
    const r = rng(spec.id.length * 77), o = rt._malloc(48), nS = spec.open.length;
    const hands = [...new Set([...spec.controls.find((c) => c.id === 'hand').options.map(([v]) => v), 'thumb', 'slap', 'pop', 'nonsense'])];
    for (let i = 0; i < 1500; i++) {
      const ui = randomUi(spec, r, 0.3);
      if (r() < 0.3) ui.hand = hands[Math.floor(r() * hands.length)];
      if (spec.id === 'bass' && r() < 0.3) ui.palm = r();
      const h = settings(ui), where = JSON.stringify(ui);
      withStr([spec.id], (n) => rt._rs_string_tables_for(n, h, o));
      const t = spec.tables(ui);
      same(f64(o, 4)[0], t.age, `age at ${where}`); same(f64(o, 4)[1], t.pickup, 'pickup'); same(f64(o, 4)[2], t.action, 'action');
      withStr([spec.id], (n) => rt._rs_string_amp_for(n, h, o));
      const a = spec.amp(ui);
      same(f64(o, 4)[0], a.tone, 'tone'); same(f64(o, 4)[1], a.drive, 'drive'); same(f64(o, 4)[2], a.mid, 'mid'); same(f64(o, 4)[3], a.inGain, 'inGain');
      same(withStr([spec.id], (n) => rt._rs_string_hold_damp(n, h)), spec.holdDamp(ui), `hold damping at ${where}`);
      for (let k = 0; k < 4; k++) {
        const s = Math.floor(r() * nS), fret = Math.floor(r() * (spec.maxFret + 1)), vel = k ? r() : 1, pull = k === 3;
        withStr([spec.id], (n) => rt._rs_string_pluck_how(n, h, s, fret, vel, pull ? 1 : 0, o));
        const p = pull ? spec.pullHow(ui, s, fret) : spec.pluckHow(ui, s, fret, vel), w = `${pull ? 'pull' : 'pluck'} ${s} ${fret} ${vel} at ${where}`;
        same(f64(o, 5)[0], p.x, `${w}: x`); same(f64(o, 5)[1], p.width, 'width'); same(f64(o, 5)[2], p.angle, 'angle');
        same(f64(o, 5)[3], p.force, `${w}: force`); same(f64(o, 6)[4], p.time, 'time'); same(f64(o, 6)[5], p.slip, 'slip');
      }
      rt._rs_settings_free(h);
      // a note: any pitch around the range, with the hand anywhere, strings busy, the last one, a legato string
      const pitch = spec.open[0] - 3 + Math.floor(r() * (spec.open.at(-1) - spec.open[0] + spec.maxFret + 6)), hand = r() * 20;
      const busyMask = Math.floor(r() * (1 << nS)) & (r() < 0.5 ? 0 : -1), busy = spec.open.map((_, s) => !!((busyMask >> s) & 1));
      const last = Math.floor(r() * (nS + 1)) - 1, legato = r() < 0.5 ? -1 : Math.floor(r() * nS);
      withStr([spec.id], (n) => rt._rs_string_place(n, pitch, hand, last, busyMask, legato, o));
      const want = spec.place(pitch, hand, last, busy, legato), w = `place ${pitch} ${hand} ${last} ${busyMask} ${legato}`;
      if (!want) { assert.equal(f64(o, 3)[0], -1, w); continue; }
      assert.equal(f64(o, 3)[0], want.s, w); assert.equal(f64(o, 3)[1], want.fret, w); same(f64(o, 3)[2], want.cost, w);
    }
    // every whole hand position, last string, legato string and pitch, some strings busy: ties, and the legato's reach
    for (let hand = 0; hand <= 20; hand++) for (let last = -1; last < nS; last++) for (let legato = -1; legato < nS; legato++)
      for (const busyMask of [0, legato >= 0 ? 1 << legato : 1, 0b0101])
        for (let pitch = spec.open[0] - 1; pitch <= spec.open.at(-1) + spec.maxFret + 1; pitch++) {
          const busy = spec.open.map((_, s) => !!((busyMask >> s) & 1));
          withStr([spec.id], (n) => rt._rs_string_place(n, pitch, hand, last, busyMask, legato, o));
          const want = spec.place(pitch, hand, last, busy, legato), w = `place ${pitch} ${hand} ${last} ${busyMask} ${legato}`;
          if (!want) { assert.equal(f64(o, 3)[0], -1, w); continue; }
          assert.equal(f64(o, 3)[0], want.s, w); assert.equal(f64(o, 3)[1], want.fret, w);
        }
    rt._free(o);
  });
}
