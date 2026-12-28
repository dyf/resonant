/**
 * The instruments as the session sees them (runtime/src/instruments.cpp, with dist/kit_instruments.inc). Needs npm run
 * runtime.
 *
 * Against src/instruments and src/core/kit.js: every instrument's controls and the kit's pieces as emitted, each
 * instrument's defaults, the string instruments' necks, the chords and the pedal's rates. And to the bit, as the
 * JavaScript's formulas had them, frozen before they went (test/fixtures/instruments.json), over random settings (some
 * unset, taking the formulas' own defaults): the kick's, toms' and snare's model parameters, beaters, speeds, holds and
 * mic gains; the strings' tables, amps, plucks and pull-offs on every string and fret, hold damping and where notes are
 * placed.
 */
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { INSTRUMENTS } from '../../src/instruments/index.js';
import { kick } from '../../src/instruments/kick.js';
import { snare } from '../../src/instruments/snare.js';
import { tom } from '../../src/instruments/tom.js';
import { bass, guitar, CHORDS } from '../../src/instruments/strings.js';
import { piano } from '../../src/instruments/piano.js';
import { defaultsFor } from '../../src/instruments/controls.js';
import { PEDAL_RATES } from '../../src/instruments/gestures.js';
import { PIECES } from '../../src/core/kit.js';
import { BASS_NECK, GUITAR_NECK } from '../../src/strings/necks.js';
import { rt, skip, f64, withSettings, drum, strings } from '../engine.js';
import { frozen } from '../fixtures/frozen.js';

const ALL = [...Object.values(INSTRUMENTS), snare, kick, tom, bass, guitar, piano];

function rng(seed) { let a = seed >>> 0; return () => { a = (a + 0x6d2b79f5) >>> 0; let t = Math.imul(a ^ (a >>> 15), 1 | a); t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t; return ((t ^ (t >>> 14)) >>> 0) / 4294967296; }; }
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
/** What was seen of each thing over a test's cases: see(what, value), then all checked against the frozen ones, thing by thing. */
function seen(id) {
  const all = {}, check = frozen('instruments');
  return { see: (what, v) => { (all[what] ??= []).push(v); }, check: () => { for (const [k, v] of Object.entries(all)) check(`${id}: ${k}`, v); } };
}

test('the controls and the pieces, as emitted', { skip }, () => {
  const got = JSON.parse(rt.UTF8ToString(rt._rs_instruments_json()));
  assert.deepEqual(got.instruments, ALL.map((s) => ({
    id: s.id, name: s.name, kind: s.kind ?? 'grid', cpuOnly: s.cpuOnly ?? false, detail: s.detail ? [s.detail.live, s.detail.fine, s.detail.min, s.detail.max] : null,
    controls: (s.controls ?? []).map((c) => ({ kind: c.kind, id: c.id, def: c.def ?? null, on: c.on ?? '', min: c.min ?? 0, max: c.max ?? 1, options: (c.options ?? []).map(([v]) => v) })),
  })));
  assert.deepEqual(got.pieces, Object.entries(PIECES).map(([id, p]) => ({ id, inst: p.inst, name: p.name, preset: p.preset ?? {}, mic: p.mic ?? null, at: p.at ?? null, gain: p.gain ?? 1, pan: p.pan ?? 0 })));
  for (const s of ALL) {
    withSettings({}, (h) => assert.deepEqual(JSON.parse(rt.UTF8ToString(rt._rs_settings_json(h))), defaultsFor(s), `${s.id}'s defaults`), s.id);
  }
  assert.deepEqual(JSON.parse(rt.UTF8ToString(rt._rs_chords_json())), CHORDS);
  const o = rt._malloc(32); rt._rs_pedal_rates(o);
  assert.deepEqual([...f64(o, 4)], [PEDAL_RATES.calm, PEDAL_RATES.follow, PEDAL_RATES.stamp, PEDAL_RATES.release]);
  rt._free(o);
});

test('the necks the page and the kernels are given are the engine\'s', { skip }, () => {
  for (const [spec, neck] of [[bass, BASS_NECK], [guitar, GUITAR_NECK]]) assert.deepEqual(strings(spec.id).info(), { ...neck, open: spec.open }, spec.id);
});

for (const spec of [kick, tom, snare]) {
  test(`the ${spec.id}'s model, beater and mics from its controls`, { skip }, () => {
    const r = rng(spec.id.length * 31), d = drum(spec.id), { see, check } = seen(spec.id);
    for (let i = 0; i < 3000; i++) {
      // the formulas' own fallbacks are only for some settings (reso, port, size, the snare's wires): leave those unset now and then
      const ui = randomUi(spec, r, 0), opt = ['reso', 'port', 'size', 'snares', 'wires'];
      for (const k of opt) if (r() < 0.2) delete ui[k];
      for (const [k, v] of Object.entries(d.params(ui))) see(k, v);
      see('beater', d.beater(i % 10 ? r() : i % 20 ? 0 : 1));
      see('speed', d.speed(r()));
    }
    see('hold', d.hold);
    for (const mic of spec === kick ? ['inside', 'front'] : ['inside', 'front', 'top', 'over']) see(`${mic} gain`, d.outGain(mic));
    see('mic', d.mic);
    check();
  });
}

for (const spec of [bass, guitar]) {
  test(`the ${spec.id}'s tables, amp, hands and notes from its controls`, { skip }, () => {
    const r = rng(spec.id.length * 77), nS = spec.open.length, I = strings(spec.id), { see, check } = seen(spec.id);
    const hands = [...new Set([...spec.controls.find((c) => c.id === 'hand').options.map(([v]) => v), 'thumb', 'slap', 'pop', 'nonsense'])];
    const busyOf = (mask) => spec.open.map((_, s) => !!((mask >> s) & 1));
    for (let i = 0; i < 1500; i++) {
      const ui = randomUi(spec, r, 0.3);
      if (r() < 0.3) ui.hand = hands[Math.floor(r() * hands.length)];
      if (spec.id === 'bass' && r() < 0.3) ui.palm = r();
      see('tables', I.tables(ui)); see('amp', I.amp(ui)); see('hold damping', I.holdDamp(ui));
      for (let k = 0; k < 4; k++) {
        const s = Math.floor(r() * nS), fret = Math.floor(r() * (spec.maxFret + 1)), vel = k ? r() : 1;
        if (k === 3) see('pull-offs', I.pullHow(ui, s, fret)); else see('plucks', I.pluckHow(ui, s, fret, vel));
      }
      // a note: any pitch around the range, with the hand anywhere, strings busy, the last one, a legato string
      const pitch = spec.open[0] - 3 + Math.floor(r() * (spec.open.at(-1) - spec.open[0] + spec.maxFret + 6)), hand = r() * 20;
      const mask = Math.floor(r() * (1 << nS)) & (r() < 0.5 ? 0 : -1), last = Math.floor(r() * (nS + 1)) - 1, legato = r() < 0.5 ? -1 : Math.floor(r() * nS);
      see('places', I.place(pitch, hand, last, busyOf(mask), legato));
    }
    // every whole hand position, last string, legato string and pitch, some strings busy: ties, and the legato's reach
    for (let hand = 0; hand <= 20; hand++) for (let last = -1; last < nS; last++) for (let legato = -1; legato < nS; legato++)
      for (const mask of [0, legato >= 0 ? 1 << legato : 1, 0b0101])
        for (let pitch = spec.open[0] - 1; pitch <= spec.open.at(-1) + spec.maxFret + 1; pitch++) {
          const p = I.place(pitch, hand, last, busyOf(mask), legato);
          see('every place', p && [p.s, p.fret]);
        }
    check();
  });
}
