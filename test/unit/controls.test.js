import { test } from 'node:test';
import assert from 'node:assert/strict';
import { INSTRUMENTS } from '../../src/instruments/index.js';
import { kick } from '../../src/instruments/kick.js';
import { tom } from '../../src/instruments/tom.js';
import { snare } from '../../src/instruments/snare.js';
import { bass, guitar } from '../../src/instruments/strings.js';
import { piano } from '../../src/instruments/piano.js';
import { defaultsFor } from '../../src/instruments/controls.js';
import { drum, skip } from '../engine.js';
import { GRIDS } from '../grids.js';

const ALL = { ...INSTRUMENTS, snare, kick, tom, bass, guitar, piano };
const ON = new Set(['params', 'rebuild', 'next', 'rod']);

test('every instrument declares well-formed controls', () => {
  for (const spec of Object.values(ALL)) {
    assert.ok(spec.controls?.length, `${spec.id} has controls`);
    const ids = spec.controls.map((c) => c.id);
    assert.equal(new Set(ids).size, ids.length, `${spec.id}: control ids are unique`);
    for (const c of spec.controls) {
      assert.ok(['slider', 'choice', 'hold'].includes(c.kind), c.id);
      assert.ok(c.label, c.id);
      // what it does, for the page's tooltip and for scripts (resonant pieces --controls): a sentence, not a label
      assert.ok(typeof c.about === 'string' && c.about.length > 20 && /[.!]$/.test(c.about), `${spec.id}.${c.id}: about`);
      if (c.kind === 'slider') assert.ok(c.min <= c.def && c.def <= c.max && c.lo && c.hi, `${spec.id}.${c.id}`);
      if (c.kind === 'choice') assert.ok(c.options.some(([v]) => v === c.def), `${spec.id}.${c.id}: default is an option`);
      if (c.kind !== 'hold') assert.ok(ON.has(c.on) || /^set[A-Z]/.test(c.on), `${spec.id}.${c.id}: on ${c.on}`);
    }
  }
});

test('the defaults are the settings the instruments were tuned with', () => {
  assert.deepEqual(defaultsFor(INSTRUMENTS.drum), { shape: 'round', tension: 0.4, damp: 0.3, hard: 0.55 });
  assert.deepEqual(defaultsFor(INSTRUMENTS.cymbal), { shape: 'crash', size: 18, tension: 0.4, wash: 0.5, damp: 0, hard: 1 });
  assert.deepEqual(defaultsFor(INSTRUMENTS.hihat), { shape: 'round', tension: 0.4, wash: 0.5, pedal: 0.58, damp: 0, hard: 1 });
  assert.deepEqual(defaultsFor(kick), { shape: 'round', tension: 0.45, reso: 0.67, port: 6.7, kmic: 'inside', damp: 0.45, hard: 0.7 });
  assert.deepEqual(defaultsFor(snare), { shape: 'round', tension: 0.55, reso: 0.5, snares: 1, wires: 0.5, damp: 0, hard: 0.8, kmic: 'over' });
});

test("each instrument's physics runs on its defaults alone", { skip }, () => {
  for (const spec of Object.values(GRIDS)) {
    const ui = defaultsFor(INSTRUMENTS[spec.id]), { R } = spec.grid.cpu, K = spec.steps(ui, 48000, R);
    const P = spec.setParams(ui, 48000, K, R);
    for (const [k, v] of Object.entries(P)) assert.ok(Number.isFinite(v), `${spec.id}.${k} = ${v}`);
  }
  for (const spec of [kick, tom, snare]) assert.ok(drum(spec.id).model(defaultsFor(spec)).M > 0, spec.id);
});

test("the kit's pieces: each is an instrument with settings its controls have", async () => {
  const { PIECES, midiMap } = await import('../../src/core/kit.js');
  const keys = new Set();
  for (const [id, p] of Object.entries(PIECES)) {
    const spec = ALL[p.inst];
    assert.ok(spec, `${id}: instrument ${p.inst}`);
    const ids = new Set(spec.controls.map((c) => c.id));
    for (const k of Object.keys(p.preset ?? {})) assert.ok(ids.has(k), `${id}: preset ${k} is one of its controls`);
    if (p.key) { assert.ok(!keys.has(p.key), `${id}: key ${p.key} is its own`); keys.add(p.key); }
  }
  const { BASS_KEYS } = await import('../../src/core/kit.js'), { CHORD_KEYS, SCRATCH_KEY } = await import('../../src/app/chords.js');
  for (const k of [...Object.keys(BASS_KEYS), ...CHORD_KEYS, SCRATCH_KEY, 'KeyF']) { assert.ok(!keys.has(k), `the key ${k} plays one thing`); keys.add(k); }
  const notes = Object.values(PIECES).flatMap((p) => Object.keys(p.gm ?? {}));
  assert.equal(new Set(notes).size, notes.length, 'a note plays one piece');
  const map = midiMap();
  for (const { piece, gesture } of [...map.notes.values(), ...map.cc.values()]) {
    assert.ok((ALL[PIECES[piece].inst].gestures ?? ['strike', 'press']).includes(gesture), `${piece} takes ${gesture}`);
  }
});

test("the guitar's keys: ten chords a set, each the notes its name says, wherever they are moved on the neck", async () => {
  const { CHORD_SETS, CHORD_KEYS, MOST_UP, chordsOn } = await import('../../src/app/chords.js');
  const ROOTS = ['C', 'C♯', 'D', 'D♯', 'E', 'F', 'F♯', 'G', 'G♯', 'A', 'A♯', 'B'];
  const KINDS = { 5: [0, 7], '': [0, 4, 7], m: [0, 3, 7], 7: [0, 4, 7, 10], m7: [0, 3, 7, 10], 9: [0, 2, 4, 7, 10] };
  assert.equal(MOST_UP, 10);
  for (const chordSet of Object.keys(CHORD_SETS)) for (let neck = 0; neck <= MOST_UP; neck++) {
    const chords = chordsOn({ chordSet, neck });
    assert.equal(chords.length, CHORD_KEYS.length, chordSet);
    for (const { name, frets } of chords) {
      const [, root, kind] = /^([A-G]♯?)(.*)$/.exec(name), tones = KINDS[kind].map((i) => (ROOTS.indexOf(root) + i) % 12);
      const played = frets.flatMap((f, s) => (f == null ? [] : [(guitar.open[s] + f) % 12]));
      assert.ok(frets.length === 6 && frets.every((f) => f == null || (f >= 0 && f <= guitar.maxFret)), `${name}: ${frets}`);
      assert.ok(played.every((p) => tones.includes(p)), `${name} has only its own notes: ${frets}`);
      assert.ok(played.includes(tones[1]) && (kind === '9' || played.includes(tones[0])), `${name}: ${frets}`);
    }
  }
});

test('a larger cymbal is lower: the ride rings below the crash', { skip }, () => {
  const { cymbal } = GRIDS, K = 4, R = cymbal.grid.gpu.R;   // the grid it was tuned on: the most steps
  const mu2 = (size) => cymbal.setParams({ tension: 0.4, damp: 0.3, wash: 0, size }, 48000, K, R).mu2;
  assert.ok(Math.abs(Math.sqrt(mu2(21) / mu2(17)) - (17 / 21) ** 2) < 1e-12);
  assert.ok(cymbal.steps({ tension: 1, size: 14 }, 48000, R) > cymbal.steps({ tension: 1, size: 22 }, 48000, R));
});

test('every grid plays the same plate: a coarser one is as stiff per cell as its bigger cells make it', { skip }, () => {
  // the plate's tones go as mu / R^2 (mu per step, R in cells), so mu goes as R^2 for the same tones, times the
  // grid's own factor (runtime/src/plate_spec.hpp GridTune: what its outline and fields falling on the cells cost its lowest tones)
  const { cymbal, hihat } = GRIDS, own = { cymbal: 1.1133, hihat: 1.1139 }, ui = { tension: 0.4, damp: 0.3, wash: 0.5, size: 18 }, K = 4;
  for (const s of [cymbal, hihat]) {
    const T = s.grid.fine;   // the grid it was tuned on
    const fine = (T * s.grid.gpu.R) / s.grid.gpu.G, coarse = (s.grid.min * s.grid.gpu.R) / s.grid.gpu.G, a = s.setParams(ui, 48000, K, fine), b = s.setParams(ui, 48000, K, coarse);
    assert.ok(Math.abs(Math.sqrt(b.mu2 / a.mu2) - (coarse / fine) ** 2 * own[s.id]) < 1e-12, s.id);
    assert.ok(Math.abs(b.vk / a.vk - (coarse / fine) ** 4) < 1e-12, `${s.id}: the stretching per cell`);
    assert.ok(s.steps(ui, 48000, coarse) <= s.steps(ui, 48000, fine), `${s.id}: no more steps on a coarser grid`);
  }
});

test('the page has the grids the engine has, and says the note the drum plays', { skip }, () => {
  for (const [id, { grid: { cpu, gpu, min } }] of Object.entries(GRIDS)) assert.deepEqual({ min: 16, ...INSTRUMENTS[id].grid }, { cpu, gpu, min }, id);
  // a membrane's waves at a speed c go round at j01 c / (2 pi R), and across a square at c / (sqrt 2 side)
  const { drum: page } = INSTRUMENTS, { drum: engine } = GRIDS, { R } = engine.grid.cpu;
  for (const tension of [0, 0.3, 1]) {
    const c = Math.sqrt(engine.setParams({ tension }, 48000, 2, R).c2) * 96000;
    assert.ok(Math.abs(page.pitch({ shape: 'round', tension }) / ((2.404826 * c) / (2 * Math.PI * R)) - 1) < 1e-3);
    assert.ok(Math.abs(page.pitch({ shape: 'square', tension }) / (c / (Math.SQRT2 * 1.772 * R)) - 1) < 1e-3);
  }
  assert.equal(page.pitch({ shape: 'star', tension: 0.5 }), null);
});
