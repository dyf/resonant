/**
 * The session's messages as bytes (runtime/src/wire.cpp; docs/native.md, step 4) and what comes back. Needs npm run
 * runtime.
 *
 * The audio over the wire is session.test.js's (every score there renders over the wire too, to the bit). Here: the
 * voices' reports, which become what the page draws (View), are the same over the wire as beside the mix; and modes
 * solved elsewhere (as the page's modes worker will) load when they arrive, and only into the grid they were asked
 * for.
 */
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { existsSync, readFileSync } from 'node:fs';
import { dirname, join } from 'node:path';
import { fileURLToPath } from 'node:url';

const ROOT = join(dirname(fileURLToPath(import.meta.url)), '..', '..');
const MOD = join(ROOT, 'dist', 'runtime', 'runtime_test.mjs');
const skip = existsSync(MOD) ? false : 'needs the runtime built by Emscripten: npm run runtime';
const rt = skip ? null : await (await import('file://' + MOD.replace(/\\/g, '/'))).default();

/** Each piece's view after the score; wire: over the wire; delay: modes answered that many chunks late (-1: at once). */
function views(score, { wire = false, delay = -1 } = {}) {
  const sp = rt.stringToNewUTF8(JSON.stringify(score));
  const r = rt._rs_views(sp, 48000, score.seed ?? 1, wire ? 1 : 0, delay);
  rt._free(sp);
  try {
    const v = JSON.parse(rt.UTF8ToString(r));
    if (v.error) throw new Error(v.error);
    return v;
  } finally { rt._free(r); }
}

const PIECES = ['kick', 'snare', 'hihat', 'tom1', 'crash', 'drum', 'bass', 'guitar'];
const play = (p, t) => p === 'bass' ? { t, piece: p, gesture: 'note', on: true, pitch: 40, vel: 0.9 }
  : p === 'guitar' ? { t, piece: p, gesture: 'chord', on: true, frets: [0, 2, 2, 1, 0, 0], vel: 0.9 }
  : { t, piece: p, gesture: 'strike', vel: 1 };
const ALL = { seconds: 1.2, seed: 3, kit: Object.fromEntries(PIECES.map((p) => [p, {}])), events: PIECES.map((p, i) => play(p, 0.01 * i)) };
const EMPTY = '14650fb0739d0383';   // the hash of nothing

test('wire: every voice reports the same over the wire', { skip, timeout: 600000 }, () => {
  const groove = JSON.parse(readFileSync(join(ROOT, 'examples', 'groove.json'), 'utf8'));
  for (const [name, score] of [['all', ALL], ['groove', { ...groove, seconds: 2 }]]) {
    const a = views(score), b = views(score, { wire: true });
    assert.deepEqual(b, a, name);
    for (const [p, v] of Object.entries(a)) {
      assert.ok(v.engine, `${name}: ${p} reported nothing`);
      if (p === 'bass' || p === 'guitar') assert.notEqual(v.strings, EMPTY, `${name}: ${p} drew no strings`);
      else assert.ok(v.n > 0 && v.u !== EMPTY, `${name}: ${p} drew no surface`);
    }
  }
  const a = views(ALL);
  assert.ok(a.kick.beater && a.tom1.beater, 'the kick and tom draw their beaters');
  assert.ok(a.crash.modes > 0 && a.kick.modes > 0 && a.bass.modes > 0, 'the voices report their modes');
});

test('wire: modes solved elsewhere load when they arrive', { skip, timeout: 600000 }, () => {
  const now = views(ALL), late = views(ALL, { wire: true, delay: 8 }), never = views(ALL, { wire: true, delay: 1e6 });
  assert.deepEqual(late.crash.engines, ['grid', 'modal'], 'the crash moves to its modes once they come');
  assert.equal(late.crash.modes, now.crash.modes);
  assert.deepEqual(never.crash.engines, ['grid'], 'without its modes the crash stays on the grid');
  assert.equal(never.crash.modes, 0);
  for (const p of ['kick', 'tom1', 'bass', 'guitar', 'snare', 'drum', 'hihat'])
    assert.deepEqual(late[p], now[p], `${p} needs no solved modes`);
});

test('wire: modes asked for a grid since rebuilt are not loaded into the new one', { skip, timeout: 600000 }, () => {
  // the crash rebuilt to another grid while its first modes are on their way: those are dropped, the new grid's load
  // (2.5 s: the struck crash quiet enough for its modes some time after it, as on any grid)
  const score = { ...ALL, seconds: 2.5, events: [...ALL.events, { t: 0.05, piece: 'crash', set: { gridSize: { cpu: 24 } } }, { t: 0.3, piece: 'crash', gesture: 'strike', vel: 1 }] };
  // (offline, a rebuild after the start gets only modes already solved: the reference has the new grid from the start)
  const small = views({ ...ALL, kit: { ...ALL.kit, crash: { gridSize: { cpu: 24 } } } }), late = views(score, { wire: true, delay: 8 });
  assert.equal(late.crash.n, small.crash.n, 'the new grid');
  assert.equal(late.crash.modes, small.crash.modes, 'its own modes');
  assert.ok(late.crash.engines.includes('modal'));
  assert.notEqual(small.crash.modes, views(ALL).crash.modes, 'another grid has other modes');
});
