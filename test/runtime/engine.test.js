/**
 * The engine as the page's threads hold it (docs/native.md, step 4): the page's module (dist/runtime/engine-page.mjs:
 * the session) with the mix and the modes in another module (dist/runtime/engine.wasm, through src/engine/host.js),
 * every message crossing as bytes, as between the page, the audio worklet and the modes worker. It must play what
 * the page's module plays with the mix inside it, to the bit. Needs npm run runtime.
 */
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { existsSync, readFileSync } from 'node:fs';
import { dirname, join } from 'node:path';
import { fileURLToPath } from 'node:url';
import { Engine, head, MIX } from '../../src/engine/host.js';

const ROOT = join(dirname(fileURLToPath(import.meta.url)), '..', '..');
const PAGE = join(ROOT, 'dist', 'runtime', 'engine-page.mjs'), WASM = join(ROOT, 'dist', 'runtime', 'engine.wasm');
const skip = existsSync(PAGE) && existsSync(WASM) ? false : 'needs the engine built: npm run runtime';
const RATE = 48000, L = 128;

/** The page's module, with C strings handled. */
async function page() {
  const M = await (await import('file://' + PAGE.replace(/\\/g, '/'))).default();
  const call = (name, ...args) => {
    const strs = [];
    const a = args.map((x) => (typeof x === 'string' ? (strs.push(M.stringToNewUTF8(x)), strs.at(-1)) : x));
    try { return M[`_${name}`](...a); } finally { for (const p of strs) M._free(p); }
  };
  return { M, call, str: (p) => M.UTF8ToString(p) };
}

/** The modes the page asked for (the request's bytes), solved by the other module and handed over. */
function solve({ M, call, str }, p, en, b) {
  const dv = new DataView(b.buffer), s = (o) => { const n = dv.getUint32(o, true); return [new TextDecoder().decode(b.subarray(o + 4, o + 4 + n)), o + 4 + n]; };
  const [key, o1] = s(0), [inst, o2] = s(o1), G = dv.getUint32(o2, true), R = dv.getFloat64(o2 + 4, true), [shape] = s(o2 + 12);
  en.with([inst, shape], (a, na, b2, nb) => en.check(en.x.en_solve(a, na, G, R, b2, nb)));
  const [solved] = en.out(), q = M._malloc(solved.length);
  M.HEAPU8.set(solved, q);
  try { assert.ok(call('pg_provide', p, key, q, solved.length), str(M._pg_error())); } finally { M._free(q); }
}

/** A run of the session: the pieces built, the master posted, the gestures given; then n blocks rendered. */
async function run({ local, pieces, gestures, blocks, seed = 1 }) {
  const { M, call, str } = await page();
  const en = new Engine(new WebAssembly.Module(readFileSync(WASM)));
  const p = call('pg_new', RATE, seed, local ? 1 : 0);
  assert.ok(p, str(M._pg_error()));
  const mix = local ? null : en.check(en.x.en_mix_new(RATE));
  const seen = new Set();
  /** Deliver what the page said: to the mix (its bytes), modes requests (solved by the other module). */
  const deliver = () => {
    for (let i = 0; i < M._pg_out_count(p); i++) {
      const ptr = M._pg_out_ptr(p, i), b = M.HEAPU8.slice(ptr, ptr + M._pg_out_len(p, i));
      if (M._pg_out_tag(p, i) === 0) {
        seen.add(head(b).kind);
        en.with([b], (q, n) => en.check(en.x.en_mix_receive(mix, q, n)));
      } else {
        solve({ M, call, str }, p, en, b);
      }
    }
    M._pg_out_clear(p);
  };
  for (const piece of pieces) assert.ok(str(call('pg_build', p, piece, 'cpu')), `${piece}: built`);
  M._pg_master(p);
  const left = new Float32Array(blocks * L), right = new Float32Array(blocks * L);
  for (let k = 0; k < blocks; k++) {
    const t = (k * L) / RATE;
    M._pg_now(p, t);
    if (!local) en.x.en_mix_now(mix, t);   // the worklet's clock as its messages arrive
    // each gesture a little before it is due, with its time (as the page schedules them)
    for (const [piece, g] of gestures) if (g.t <= t + 0.03 && g.t > t + 0.03 - L / RATE) assert.equal(call('pg_perform', p, piece, JSON.stringify(g)), 1, `${piece}: played`);
    deliver();
    let lr;
    if (local) { const q = M._pg_render(p, L); lr = M.HEAPF32.subarray(q / 4, q / 4 + 2 * L); }
    else {
      const q = en.check(en.x.en_mix_render(mix, L));
      lr = en.f32.subarray(q / 4, q / 4 + 2 * L);
      for (const b of en.out()) { const q2 = M._malloc(b.length); M.HEAPU8.set(b, q2); try { M._pg_receive(p, q2, b.length); } finally { M._free(q2); } }
    }
    left.set(lr.subarray(0, L), k * L); right.set(lr.subarray(L), k * L);
  }
  const views = Object.fromEntries(pieces.map((x) => [x, { engine: str(call('pg_engine', p, x)), modes: call('pg_modes', p, x), n: call('pg_surface_n', p, x) }]));
  return { left, right, views, seen };
}

const bits = (x) => new Uint32Array(x.buffer, x.byteOffset, x.length);
function firstDiff(a, b) { const x = bits(a), y = bits(b); for (let i = 0; i < x.length; i++) if (x[i] !== y[i]) return i; return -1; }
const peak = (x) => x.reduce((m, v) => Math.max(m, Math.abs(v)), 0);

test('engine: the page\'s controls through the session\'s set: new parameters, a rebuild where the page placed it', { skip, timeout: 120000 }, async () => {
  const { M, call, str } = await page();
  const p = call('pg_new', RATE, 1, 1);
  const info = () => JSON.parse(str(call('pg_info', p, 'drum')));
  // the page's Auto put the drum on the CPU, though the setting says the GPU (and this session has none)
  assert.ok(call('pg_put_shared', p, JSON.stringify({ backend: 'gpu' })), str(M._pg_error()));
  assert.ok(str(call('pg_build', p, 'drum', 'cpu')), str(M._pg_error()));
  const before = info();
  // a slider (on: params): the voice's parameters change, the voice stays
  assert.equal(call('pg_set', p, 'drum', JSON.stringify({ tension: 0.9 }), -1), 1, str(M._pg_error()));
  const tuned = info();
  assert.equal(tuned.id, before.id, 'the same voice');
  assert.notDeepEqual(tuned.P, before.P, 'new parameters');
  // a choice that rebuilds (the shape): a new voice, still on the CPU
  assert.equal(call('pg_set', p, 'drum', JSON.stringify({ shape: 'star' }), -1), 1, str(M._pg_error()));
  const rebuilt = info();
  assert.ok(rebuilt.cfg > tuned.cfg, 'rebuilt (in place: the same engine)');
  assert.equal(rebuilt.backend, 'cpu', 'where the page placed it');
  assert.notEqual(rebuilt.cells, before.cells, 'its new shape');
});

/**
 * A piece's gestures (a bass note, on at 0.2 s, off at 1 s) with the sound `lag` seconds behind the session's clock, as
 * on a machine too slow for real time; at `at` (the session's time) built again at `rate`. The level (rms) of each
 * 0.1 s of sound; and jump, the sharpest corner (second difference) around the build, over the loudest sample.
 */
const NOTE = [{ gesture: 'note', on: true, pitch: 40, vel: 0.9, t: 0.2 }, { gesture: 'note', on: false, pitch: 40, t: 1 }];
async function rebuiltAt({ piece = 'bass', gestures = NOTE, lag = 0, at = Infinity, rate = RATE, look = at, grid }) {
  const { M, call, str } = await page();
  const en = new Engine(new WebAssembly.Module(readFileSync(WASM)));
  const p = call('pg_new', RATE, 1, 0), mix = en.check(en.x.en_mix_new(RATE));
  const deliver = () => {
    for (let i = 0; i < M._pg_out_count(p); i++) {
      const ptr = M._pg_out_ptr(p, i), b = M.HEAPU8.slice(ptr, ptr + M._pg_out_len(p, i));
      if (M._pg_out_tag(p, i) === 0) en.with([b], (q, n) => en.check(en.x.en_mix_receive(mix, q, n)));
      else solve({ M, call, str }, p, en, b);
    }
    M._pg_out_clear(p);
  };
  assert.ok(str(call('pg_build', p, piece, 'cpu')), str(M._pg_error()));
  M._pg_master(p);
  for (const g of gestures) assert.equal(call('pg_perform', p, piece, JSON.stringify(g)), 1);
  const levels = [], blocks = Math.ceil((1.6 * RATE) / L), per = Math.round((0.1 * RATE) / L);
  let built = false, sum = 0, x1 = 0, x2 = 0, top = 0;
  levels.jump = 0;
  for (let k = 0; k < blocks; k++) {
    const t = (k * L) / RATE;
    M._pg_now(p, t + lag); en.x.en_mix_now(mix, t);
    if (!built && t + lag >= at) {
      built = true;
      if (grid) assert.equal(call('pg_set', p, piece, JSON.stringify({ gridSize: { cpu: grid } }), -1), 1, str(M._pg_error()));   // (it rebuilds)
      else {
        assert.ok(call('pg_put_shared', p, JSON.stringify({ simRate: rate })), str(M._pg_error()));
        assert.ok(str(call('pg_build', p, piece, 'cpu')), str(M._pg_error()));
      }
    }
    deliver();
    const q = en.check(en.x.en_mix_render(mix, L)), x = en.f32.subarray(q / 4, q / 4 + L);
    for (const v of x) {
      sum += v * v; top = Math.max(top, Math.abs(v));
      if (Math.abs(t + lag - look) < 0.02) levels.jump = Math.max(levels.jump, Math.abs(v - 2 * x1 + x2));
      x2 = x1; x1 = v;
    }
    en.out();   // its reports: not wanted here
    if ((k + 1) % per === 0) { levels.push(Math.sqrt(sum / (per * L))); sum = 0; }
  }
  levels.jump /= top;
  return levels;
}

test('engine: a string built again (Auto lowering the rate) plays its note on: before it is due, late, and ringing', { skip, timeout: 120000 }, async () => {
  const alone = await rebuiltAt({});
  assert.ok(alone[3] > 0.01 && alone[13] < 0.05 * alone[8], `it plays, and is let go: ${alone}`);
  const cases = {
    'before it is due': { at: 0.1 },
    'due by the page\'s clock, not yet played (it was lost)': { lag: 0.15, at: 0.3 },
    'the same, its release due too': { lag: 0.9, at: 1.05 },
    'ringing (it was cut)': { at: 0.5 },
  };
  for (const [name, c] of Object.entries(cases))
    for (const rate of [RATE, 40000, 32000]) {
      const got = await rebuiltAt({ ...c, rate });
      for (const i of [3, 5, 6, 8]) {   // once, not twice, and as loud as without
        const dB = 20 * Math.log10(got[i] / alone[i]);
        assert.ok(Math.abs(dB) < 1.5, `${name}, ${rate} Hz: ${dB.toFixed(1)} dB at ${i / 10} s`);
      }
      assert.ok(got[13] < 0.05 * got[8], `${name}, ${rate} Hz: let go (${got[13]} against ${got[8]})`);
      if (name.startsWith('ringing')) assert.ok(got.jump < 0.004, `${rate} Hz: no click where it changes over: ${got.jump}`);
    }
});

test('engine: a kick and a tom built again play their stroke and ring on: before it is due, late, and ringing', { skip, timeout: 120000 }, async () => {
  for (const [piece, u] of [['kick', [0.1, 0]], ['tom1', [0.05, 0.1]], ['floor', [0.2, 0.3]]]) {
    const gestures = [{ gesture: 'strike', u, vel: 0.9, t: 0.2 }], look = 0.26;
    const alone = await rebuiltAt({ piece, gestures, look });
    const at = {};   // the same at each rate all along: what is yet to come sounds as it does there
    for (const rate of [40000, 32000]) at[rate] = await rebuiltAt({ piece, gestures, at: 0, rate });
    at[RATE] = alone;
    assert.ok(alone[2] > 0.01, `${piece} plays: ${alone}`);
    const cases = { 'before it is due': { at: 0.1 }, 'late': { lag: 0.15, at: 0.3 }, 'ringing': { at: look } };
    for (const [name, c] of Object.entries(cases))
      for (const rate of [RATE, 40000, 32000]) {
        const got = await rebuiltAt({ piece, gestures, ...c, rate });
        for (const i of [2, 3, 4]) {
          const dB = 20 * Math.log10(got[i] / (name === 'ringing' ? alone : at[rate])[i]);
          assert.ok(Math.abs(dB) < 1.5, `${piece}, ${name}, ${rate} Hz: ${dB.toFixed(1)} dB at ${i / 10} s`);
        }
        // no click where it changes over (a resampler or an amp started from silence: 0.03 to 0.1)
        if (name === 'ringing') assert.ok(got.jump < 1.5 * alone.jump + 0.004, `${piece}, ${rate} Hz: a corner of ${got.jump}, ${alone.jump} alone`);
      }
  }
});

/** The stroke at 0.2 s, once, as loud as it should be while it rings (a rate alone changes these by up to 1.3 dB). */
function near(got, want, what) {
  for (const i of [2, 3, 4]) {
    const dB = 20 * Math.log10(got[i] / want[i]);
    assert.ok(Math.abs(dB) < 1.5, `${what}: ${dB.toFixed(1)} dB at ${i / 10} s`);
  }
}

test('engine: a snare and cymbals built again play their stroke and ring on: before it is due, late, and ringing', { skip, timeout: 300000 }, async () => {
  for (const [piece, u] of [['snare', [0.1, 0.2]], ['crash', [0.6, 0.3]], ['ride', [0.6, 0.3]], ['hihat', [-0.5, 0.2]]]) {
    // (the ride softer: a hard stroke's click drives the master's limiter, by how much depending on where between
    // samples it falls, and the ringing after it was up to 1.7 dB quieter or louder with it)
    const gestures = [{ gesture: 'strike', u, vel: piece === 'ride' ? 0.4 : 0.9, t: 0.2 }], look = 0.26;
    const alone = await rebuiltAt({ piece, gestures, look });
    const at = { [RATE]: alone };
    for (const rate of [40000, 32000]) at[rate] = await rebuiltAt({ piece, gestures, at: 0, rate });
    assert.ok(alone[2] > 1e-3, `${piece} plays: ${alone}`);
    const cases = { 'before it is due': { at: 0.1 }, 'late': { lag: 0.15, at: 0.3 }, 'ringing': { at: look } };
    for (const [name, c] of Object.entries(cases))
      for (const rate of [RATE, 40000, 32000]) {
        const got = await rebuiltAt({ piece, gestures, ...c, rate });
        near(got, name === 'ringing' ? alone : at[rate], `${piece}, ${name}, ${rate} Hz`);
        if (name === 'ringing') assert.ok(got.jump < 1.2 * alone.jump, `${piece}, ${rate} Hz: a corner of ${got.jump}, ${alone.jump} alone`);
      }
    // another grid (the snare: its bottom head to another pitch, kHz): what rings is cut (its motion is that grid's), but a late stroke still comes, where it was
    const grid = piece === 'snare' ? 8 : 44, there = await rebuiltAt({ piece, gestures, at: 0, grid });
    near(await rebuiltAt({ piece, gestures, lag: 0.15, at: 0.3, grid }), there, `${piece}, late, on a grid of ${grid}`);
  }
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

test('engine: a score read for the page: patterns as timed events, a mistake said as natively', { skip }, async () => {
  const { M, call, str } = await page(), p = call('pg_new', RATE, 1, 1);
  const read = (s) => str(call('pg_score', p, typeof s === 'string' ? s : JSON.stringify(s)));
  for (const name of ['funk', 'song', 'patterns', 'groove']) {
    const s = JSON.parse(read(readFileSync(join(ROOT, 'examples', `${name}.json`), 'utf8')) || assert.fail(str(M._pg_error())));
    assert.ok(s.events.length > 10 && !s.patterns && s.events.every((e) => e.t >= 0 && e.piece), name);
  }
  const { events } = JSON.parse(read({ tempo: 60, patterns: { snare: '-X', bass: 'E1 .' } }));
  assert.deepEqual(events.map((e) => [e.t, e.piece, e.on]), [[0, 'bass', true], [0.25, 'snare', undefined], [0.25, 'bass', false]]);
  assert.equal(read({ events: [{ t: 1, piece: 'snare', gesture: 'strike', velocty: 1 }] }), '');
  assert.match(str(M._pg_error()), /event 1 \(at 1 s\): snare strike has no field 'velocty'/);
  assert.equal(read('{'), '');
});

test('engine: the mix and the modes in another module play the same, to the bit', { skip, timeout: 600000 }, async () => {
  const pieces = ['kick', 'snare', 'hihat', 'tom1', 'crash', 'bass', 'guitar'];
  const gestures = [
    ['kick', { gesture: 'strike', u: [0.1, 0], vel: 1, t: 0.04 }], ['snare', { gesture: 'strike', u: [0.1, 0.05], vel: 0.9, t: 0.05 }],
    ['hihat', { gesture: 'strike', u: [0.2, 0.1], vel: 0.8, t: 0.1 }], ['tom1', { gesture: 'strike', u: [0.05, 0.1], vel: 1, t: 0.12 }],
    ['crash', { gesture: 'strike', u: [0.3, 0.1], vel: 1, t: 0.15 }], ['bass', { gesture: 'note', on: true, pitch: 40, vel: 0.9, t: 0.2 }],
    ['guitar', { gesture: 'chord', on: true, frets: [0, 2, 2, 1, 0, 0], vel: 0.9, t: 0.25 }],
  ];
  const opts = { pieces, gestures, blocks: Math.ceil((1.5 * RATE) / L), seed: 5 };
  const a = await run({ ...opts, local: true }), b = await run({ ...opts, local: false });
  for (const ch of ['left', 'right']) {
    const i = firstDiff(a[ch], b[ch]);
    assert.equal(i, -1, `${ch} differs from sample ${i} (${a[ch][i]} against ${b[ch][i]})`);
  }
  assert.ok(peak(a.left) > 0.01, 'it plays');
  assert.deepEqual(b.views, a.views, 'what the voices draw');
  for (const k of [MIX.voice, MIX.to, MIX.mix, MIX.master]) assert.ok(b.seen.has(k), `message kind ${k} crossed`);
});
