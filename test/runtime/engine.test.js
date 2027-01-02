/**
 * The engine as the page's threads hold it: the page's module (dist/runtime/engine-page.mjs:
 * the session) with the mix in another module (dist/runtime/engine.wasm, through src/engine/host.js),
 * every message crossing as bytes, as between the page and the audio worklet. It must play what
 * the page's module plays with the mix inside it, to the bit. Needs npm run runtime.
 */
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { join } from 'node:path';
import { Engine, MIX } from '../../src/engine/host.js';
import { elsewhere } from './elsewhere.js';
import { L, RATE, ROOT, WASM, page, skip } from './engine-runs.js';

const RUNS = new URL('./engine-runs.js', import.meta.url);
/** A run in a worker thread, so that a test's many go side by side. */
const run = (opts) => elsewhere(RUNS, 'run', opts), rebuiltAt = (opts) => elsewhere(RUNS, 'rebuiltAt', opts);
const STRUCK = 0.52;   // seconds rendered where a stroke is listened to: its levels up to the fifth 0.1 s (of whole blocks)

const bits = (x) => new Uint32Array(x.buffer, x.byteOffset, x.length);
function firstDiff(a, b) { const x = bits(a), y = bits(b); for (let i = 0; i < x.length; i++) if (x[i] !== y[i]) return i; return -1; }
const peak = (x) => x.reduce((m, v) => Math.max(m, Math.abs(v)), 0);

test('engine: the page\'s controls through the session\'s set: new parameters, a rebuild where the page placed it', { skip, timeout: 600000 }, async () => {
  const { M, call, str } = await page();
  const p = call('pg_new', RATE, 1, 1);
  const info = () => JSON.parse(str(call('pg_info', p, 'drum')));
  // the page's Auto put the drum on the CPU, though the setting says the GPU (and this session has none)
  assert.ok(call('pg_put_shared', p, JSON.stringify({ backend: 'gpu' })), str(M._pg_error()));
  assert.ok(str(call('pg_build', p, 'drum', 'cpu')), str(M._pg_error()));
  const before = info();
  // a slider (on: params): the voice's parameters change, the voice stays (a crash, whose steps a sample the page sees)
  assert.ok(str(call('pg_build', p, 'crash', 'cpu')), str(M._pg_error()));
  const crash = () => JSON.parse(str(call('pg_info', p, 'crash'))), thin = crash();
  assert.equal(call('pg_set', p, 'crash', JSON.stringify({ tension: 1 }), -1), 1, str(M._pg_error()));
  const thick = crash();
  assert.equal(thick.id, thin.id, 'the same voice');
  assert.ok(thick.K > thin.K, `new parameters: a thicker plate's step is shorter (${thin.K} to ${thick.K} a sample)`);
  assert.equal(call('pg_steps_at', p, 'crash', RATE), thick.K);
  assert.ok(call('pg_steps_at', p, 'crash', RATE / 2) > thick.K, 'and at half the rate there are more of them a sample');
  // a choice that rebuilds (the shape): a new voice, still on the CPU
  assert.equal(call('pg_set', p, 'drum', JSON.stringify({ shape: 'star' }), -1), 1, str(M._pg_error()));
  const rebuilt = info();
  assert.ok(rebuilt.cfg > before.cfg, 'rebuilt (in place: the same engine)');
  assert.equal(rebuilt.backend, 'cpu', 'where the page placed it');
  assert.notEqual(rebuilt.cells, before.cells, 'its new shape');
});

test('engine: a string built again (Auto lowering the rate) plays its note on: before it is due, late, and ringing', { skip, timeout: 600000 }, async () => {
  const alone = await rebuiltAt({});
  assert.ok(alone[3] > 0.01 && alone[13] < 0.05 * alone[8], `it plays, and is let go: ${alone}`);
  const cases = {
    'before it is due': { at: 0.1 },
    'due by the page\'s clock, not yet played (it was lost)': { lag: 0.15, at: 0.3 },
    'the same, its release due too': { lag: 0.9, at: 1.05 },
    'ringing (it was cut)': { at: 0.5 },
  };
  await Promise.all(Object.entries(cases).flatMap(([name, c]) => [RATE, 40000, 32000].map(async (rate) => {
      const got = await rebuiltAt({ ...c, rate });
      for (const i of [3, 5, 6, 8]) {   // once, not twice, and as loud as without
        const dB = 20 * Math.log10(got[i] / alone[i]);
        assert.ok(Math.abs(dB) < 1.5, `${name}, ${rate} Hz: ${dB.toFixed(1)} dB at ${i / 10} s`);
      }
      assert.ok(got[13] < 0.05 * got[8], `${name}, ${rate} Hz: let go (${got[13]} against ${got[8]})`);
      if (name.startsWith('ringing')) assert.ok(got.jump < 0.004, `${rate} Hz: no click where it changes over: ${got.jump}`);
    })));
});

test('engine: a kick and a tom built again play their stroke and ring on: before it is due, late, and ringing', { skip, timeout: 600000 }, async () => {
  await Promise.all([['kick', [0.1, 0]], ['tom1', [0.05, 0.1]], ['floor', [0.2, 0.3]]].map(async ([piece, u]) => {
    const gestures = [{ gesture: 'strike', u, vel: 0.9, t: 0.2 }], look = 0.26, seconds = STRUCK;
    // the same at each rate all along: what is yet to come sounds as it does there
    const [alone, at40, at32] = await Promise.all([{ look }, { at: 0, rate: 40000 }, { at: 0, rate: 32000 }].map((c) => rebuiltAt({ piece, gestures, seconds, ...c })));
    const at = { [RATE]: alone, 40000: at40, 32000: at32 };
    assert.ok(alone[2] > 0.01, `${piece} plays: ${alone}`);
    const cases = { 'before it is due': { at: 0.1 }, 'late': { lag: 0.15, at: 0.3 }, 'ringing': { at: look } };
    await Promise.all(Object.entries(cases).flatMap(([name, c]) => [RATE, 40000, 32000].map(async (rate) => {
        const got = await rebuiltAt({ piece, gestures, seconds, ...c, rate });
        for (const i of [2, 3, 4]) {
          const dB = 20 * Math.log10(got[i] / (name === 'ringing' ? alone : at[rate])[i]);
          assert.ok(Math.abs(dB) < 1.5, `${piece}, ${name}, ${rate} Hz: ${dB.toFixed(1)} dB at ${i / 10} s`);
        }
        // no click where it changes over (a resampler or an amp started from silence: 0.03 to 0.1)
        if (name === 'ringing') assert.ok(got.jump < 1.5 * alone.jump + 0.004, `${piece}, ${rate} Hz: a corner of ${got.jump}, ${alone.jump} alone`);
      })));
  }));
});

/** The stroke at 0.2 s, once, as loud as it should be while it rings: as one of `wants` is, or between them (one
 * built again at another rate as it rings goes from the one's level towards the other's: a rate alone changes the ride's first 0.1 s by up to 5 dB). */
function near(got, wants, what) {
  for (const i of [2, 3, 4]) {
    const over = wants.map((want) => 20 * Math.log10(got[i] / want[i])), most = Math.max(...over), least = Math.min(...over);
    const dB = most > 0 && least < 0 ? 0 : Math.abs(most) < Math.abs(least) ? most : least;
    assert.ok(Math.abs(dB) < 1.5, `${what}: ${dB.toFixed(1)} dB at ${i / 10} s`);
  }
}

test('engine: a snare and cymbals built again play their stroke and ring on: before it is due, late, and ringing', { skip, timeout: 600000 }, async () => {
  await Promise.all([['snare', [0.1, 0.2]], ['crash', [0.6, 0.3]], ['ride', [0.6, 0.3]], ['hihat', [-0.5, 0.2]]].map(async ([piece, u]) => {
    // (the ride softer: a hard stroke's click drives the master's limiter, by how much depending on where between
    // samples it falls, and the ringing after it was up to 1.7 dB quieter or louder with it)
    const gestures = [{ gesture: 'strike', u, vel: piece === 'ride' ? 0.4 : 0.9, t: 0.2 }], look = 0.26, seconds = STRUCK;
    const [alone, at40, at32] = await Promise.all([{ look }, { at: 0, rate: 40000 }, { at: 0, rate: 32000 }].map((c) => rebuiltAt({ piece, gestures, seconds, ...c })));
    const at = { [RATE]: alone, 40000: at40, 32000: at32 };
    assert.ok(alone[2] > 1e-3, `${piece} plays: ${alone}`);
    const cases = { 'before it is due': { at: 0.1 }, 'late': { lag: 0.15, at: 0.3 }, 'ringing': { at: look } };
    await Promise.all(Object.entries(cases).flatMap(([name, c]) => [RATE, 40000, 32000].map(async (rate) => {
        const got = await rebuiltAt({ piece, gestures, seconds, ...c, rate });
        near(got, name === 'ringing' ? [alone, at[rate]] : [at[rate]], `${piece}, ${name}, ${rate} Hz`);
        if (name === 'ringing') assert.ok(got.jump < 1.2 * alone.jump, `${piece}, ${rate} Hz: a corner of ${got.jump}, ${alone.jump} alone`);
      })));
    // another grid (the snare: its bottom head to another pitch, kHz): what rings is cut (its motion is that grid's), but a late stroke still comes, where it was
    const grid = piece === 'snare' ? 8 : 44, [there, late] = await Promise.all([{ at: 0 }, { lag: 0.15, at: 0.3 }].map((c) => rebuiltAt({ piece, gestures, seconds, grid, ...c })));
    near(late, [there], `${piece}, late, on a grid of ${grid}`);
  }));
});

test('engine: a voice thread that fell behind and carries on from now still plays the note queued on it', { skip }, async () => {
  for (const rebuilt of [false, true]) {
  const { M, call, str } = await page();
  const en = new Engine(new WebAssembly.Module(readFileSync(WASM)));
  const p = call('pg_new', RATE, 1, 0), slot = en.x.en_sim_new(RATE);
  const deliver = () => {
    for (let i = 0; i < M._pg_out_count(p); i++) {
      const ptr = M._pg_out_ptr(p, i), b = M.HEAPU8.slice(ptr, ptr + M._pg_out_len(p, i));
      en.with([b], (q, n) => en.check(en.x.en_sim_receive(slot, q, n)));
    }
    M._pg_out_clear(p);
  };
  const note = (on, t) => assert.equal(call('pg_perform', p, 'bass', JSON.stringify({ gesture: 'note', on, pitch: 40, ...(on ? { vel: 0.9 } : {}), t })), 1);
  assert.ok(str(call('pg_build', p, 'bass', 'cpu')), str(M._pg_error()));
  // the page plays a short note at 3 s; the thread's next sample is for 0.5 s, so the note waits there 2.5 s of samples
  M._pg_now(p, 3); en.x.en_sim_now(slot, 0.5);
  note(true, 3.02); deliver();
  // the thread gives up what it missed (voice-worker.js: a gap), Auto lowers the rate, and the note is let go
  M._pg_now(p, 3.1); en.x.en_sim_now(slot, 3.11);
  if (rebuilt) { call('pg_put_shared', p, JSON.stringify({ simRate: 40000 })); assert.ok(str(call('pg_build', p, 'bass', 'cpu'))); deliver(); }
  note(false, 3.12); deliver();
  let peak = 0;
  for (let k = 0; k < 75; k++) {   // 0.2 s
    en.x.en_sim_now(slot, 3.11 + (k * L) / RATE);
    const q = en.check(en.x.en_sim_make(slot, 1));
    for (const v of en.f32.subarray(q / 4, q / 4 + L)) peak = Math.max(peak, Math.abs(v));
  }
  assert.ok(peak > 0.05, `the note is heard, and now (rebuilt: ${rebuilt}): ${peak}`);
  }
});

/**
 * A bass note on a voice thread, which gives up `gap` seconds (voice-worker.js: a gap) once the note waits there.
 * on, off: the note's times; early: the release waits there too when the gap comes. The level (rms) of each 0.02 s.
 */
async function noteOverGap({ on, off, gap = 0, early = false }) {
  const { M, call, str } = await page();
  const en = new Engine(new WebAssembly.Module(readFileSync(WASM)));
  const p = call('pg_new', RATE, 1, 0), slot = en.x.en_sim_new(RATE);
  const note = (down, t) => {
    assert.equal(call('pg_perform', p, 'bass', JSON.stringify({ gesture: 'note', on: down, pitch: 40, ...(down ? { vel: 0.9 } : {}), t })), 1);
    deliver();
  };
  const deliver = () => {
    for (let i = 0; i < M._pg_out_count(p); i++) {
      const ptr = M._pg_out_ptr(p, i), b = M.HEAPU8.slice(ptr, ptr + M._pg_out_len(p, i));
      en.with([b], (q, n) => en.check(en.x.en_sim_receive(slot, q, n)));
    }
    M._pg_out_clear(p);
  };
  assert.ok(str(call('pg_build', p, 'bass', 'cpu')), str(M._pg_error()));
  M._pg_now(p, 3); en.x.en_sim_now(slot, 3);
  note(true, on);
  if (early) note(false, off);
  en.x.en_sim_now(slot, 3 + gap);
  if (!early) note(false, off);
  const levels = [], per = Math.round((0.02 * RATE) / L);
  for (let k = 0, sum = 0; k < 60 * per; k++) {
    en.x.en_sim_now(slot, 3 + gap + (k * L) / RATE);
    const q = en.check(en.x.en_sim_make(slot, 1));
    for (const v of en.f32.subarray(q / 4, q / 4 + L)) sum += v * v;
    if ((k + 1) % per === 0) { levels.push(Math.sqrt(sum / (per * L))); sum = 0; }
  }
  return levels;
}

test('engine: a short note survives a voice thread falling behind, however little, and keeps its length', { skip }, async () => {
  const loudest = (x) => Math.max(...x), dB = (a, b) => 20 * Math.log10(a / b);
  // a click: down and up 2 ms apart. A gap shorter than what the clock lets pass (5 ms) put the release before the note,
  // which was then taken for one never reached: the bass was silent (test_kit_view, on CI, now and then)
  const click = { on: 3.015, off: 3.017 }, heard = loudest(await noteOverGap(click));
  assert.ok(heard > 1e-3, `a click is heard: ${heard}`);
  for (const gap of [0.0027, 0.004, 0.0049, 0.0053, 0.012, 0.03, 0.4]) {
    const got = loudest(await noteOverGap({ ...click, gap }));
    assert.ok(Math.abs(dB(got, heard)) < 3, `a click, ${1000 * gap} ms given up: ${got} against ${heard}`);
  }
  // held for 0.3 s, both ends waiting when more than that is given up: they came at once, a pluck damped as it began
  const held = { on: 3.02, off: 3.32, early: true }, whole = await noteOverGap(held);
  const late = await noteOverGap({ ...held, gap: 0.5 });
  assert.ok(Math.abs(dB(loudest(late), loudest(whole))) < 1.5, `as loud: ${loudest(late)} against ${loudest(whole)}`);
  assert.ok(late[12] > 0.3 * whole[12] && late[40] < 0.1 * late[12], `held, then let go: ${late[12]} (${whole[12]}), ${late[40]}`);
});

test('engine: a score read for the page: the notation as timed events, a mistake said as natively', { skip }, async () => {
  const { M, call, str } = await page(), p = call('pg_new', RATE, 1, 1);
  const read = (s) => str(call('pg_score', p, typeof s === 'string' ? s : JSON.stringify(s)));
  for (const name of ['funk.txt', 'song.txt', 'groove.json']) {
    const s = JSON.parse(read(readFileSync(join(ROOT, 'examples', name), 'utf8')) || assert.fail(str(M._pg_error())));
    assert.ok(s.events.length > 10 && s.events.every((e) => e.t >= 0 && e.piece), name);
  }
  const { events } = JSON.parse(read('resonant 2\nbar 1/4 60\nsnare . X . .\nbass E1 . . .'));
  assert.deepEqual(events.map((e) => [e.t, e.piece, e.on]), [[0, 'bass', true], [0.25, 'snare', undefined], [0.25, 'bass', false]]);
  assert.equal(read({ events: [{ t: 1, piece: 'snare', gesture: 'strike', velocty: 1 }] }), '');
  assert.match(str(M._pg_error()), /event 1 \(at 1 s\): snare strike has no field 'velocty'/);
  assert.equal(read('{'), '');
  assert.equal(read('resonant 2\nbar 4/4 60\nsnare X | X'), '');
  assert.match(str(M._pg_error()), /snare/);
});

test('engine: the mix in another module plays the same, to the bit', { skip, timeout: 600000 }, async () => {
  const pieces = ['kick', 'snare', 'hihat', 'tom1', 'crash', 'bass', 'guitar', 'piano'];
  const gestures = [
    ['kick', { gesture: 'strike', u: [0.1, 0], vel: 1, t: 0.04 }], ['snare', { gesture: 'strike', u: [0.1, 0.05], vel: 0.9, t: 0.05 }],
    ['hihat', { gesture: 'strike', u: [0.2, 0.1], vel: 0.8, t: 0.1 }], ['tom1', { gesture: 'strike', u: [0.05, 0.1], vel: 1, t: 0.12 }],
    ['crash', { gesture: 'strike', u: [0.3, 0.1], vel: 1, t: 0.15 }], ['bass', { gesture: 'note', on: true, pitch: 40, vel: 0.9, t: 0.2 }],
    ['guitar', { gesture: 'chord', on: true, frets: [0, 2, 2, 1, 0, 0], vel: 0.9, t: 0.25 }],
    ['piano', { gesture: 'pedal', value: 1, t: 0.02 }], ['piano', { gesture: 'note', on: true, pitch: 60, vel: 0.9, t: 0.22 }],
  ];
  const opts = { pieces, gestures, blocks: Math.ceil((1.5 * RATE) / L), seed: 5 };
  const [a, b] = await Promise.all([true, false].map((local) => run({ ...opts, local })));
  for (const ch of ['left', 'right']) {
    const i = firstDiff(a[ch], b[ch]);
    assert.equal(i, -1, `${ch} differs from sample ${i} (${a[ch][i]} against ${b[ch][i]})`);
  }
  assert.ok(peak(a.left) > 0.01, 'it plays');
  assert.deepEqual(b.views, a.views, 'what the voices draw');
  for (const k of [MIX.voice, MIX.to, MIX.mix, MIX.master]) assert.ok(b.seen.has(k), `message kind ${k} crossed`);
});
