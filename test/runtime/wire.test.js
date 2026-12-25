/**
 * The session's messages as bytes (runtime/src/wire.cpp; docs/native.md, step 4) and what comes back. Needs npm run
 * runtime.
 *
 * The audio over the wire is session.test.js's (every score there renders over the wire too, to the bit). Here: the
 * voices' reports, which become what the page draws (View), are the same over the wire as beside the mix.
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

/** Each piece's view after the score; wire: over the wire. */
function views(score, { wire = false } = {}) {
  const sp = rt.stringToNewUTF8(JSON.stringify(score));
  const r = rt._rs_views(sp, 48000, score.seed ?? 1, wire ? 1 : 0, -1);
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
  assert.ok(a.kick.modes > 0 && a.bass.modes > 0, 'the voices with modes report them');
  assert.deepEqual(a.crash.engines, ['grid'], 'a cymbal plays on its grid alone');
});
