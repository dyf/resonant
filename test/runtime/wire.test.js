/**
 * The session's messages as bytes (runtime/src/wire.cpp; docs/native.md, step 4) and what comes back. Needs npm run
 * runtime.
 *
 * The audio over the wire is session.test.js's (every score there renders over the wire too, to the bit). Here: the
 * voices' reports, which become what the page draws (View), are the same over the wire as beside the mix.
 */
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { join } from 'node:path';
import { ROOT, skip } from '../engine.js';
import { elsewhere } from './elsewhere.js';

const views = (score, wire) => elsewhere(new URL('./session-runs.js', import.meta.url), 'views', score, { wire });
const PIECES = ['kick', 'snare', 'hihat', 'tom1', 'crash', 'drum', 'bass', 'guitar', 'piano'];
const play = (p, t) => p === 'bass' || p === 'piano' ? { t, piece: p, gesture: 'note', on: true, pitch: 40, vel: 0.9 }
  : p === 'guitar' ? { t, piece: p, gesture: 'chord', on: true, frets: [0, 2, 2, 1, 0, 0], vel: 0.9 }
  : { t, piece: p, gesture: 'strike', vel: 1 };
const ALL = { seconds: 1.2, seed: 3, kit: Object.fromEntries(PIECES.map((p) => [p, {}])), events: PIECES.map((p, i) => play(p, 0.01 * i)) };
const EMPTY = '14650fb0739d0383';   // the hash of nothing

test('wire: every voice reports the same over the wire', { skip, timeout: 600000 }, async () => {
  const groove = JSON.parse(readFileSync(join(ROOT, 'examples', 'groove.json'), 'utf8'));
  const scores = [['all', ALL], ['groove', { ...groove, seconds: 2 }]];
  const seen = await Promise.all(scores.map(([, score]) => Promise.all([views(score, false), views(score, true)])));
  for (const [i, [name]] of scores.entries()) {
    const [a, b] = seen[i];
    assert.deepEqual(b, a, name);
    for (const [p, v] of Object.entries(a)) {
      assert.ok(v.engine, `${name}: ${p} reported nothing`);
      if (p === 'bass' || p === 'guitar') assert.notEqual(v.strings, EMPTY, `${name}: ${p} drew no strings`);
      else if (p === 'piano') assert.ok(v.u !== EMPTY && v.modes > 0, `${name}: the piano drew no keys`);
      else assert.ok(v.n > 0 && v.u !== EMPTY, `${name}: ${p} drew no surface`);
    }
  }
  const a = seen[0][0];
  assert.ok(a.kick.beater && a.tom1.beater, 'the kick and tom draw their beaters');
  assert.ok(a.kick.modes > 0 && a.bass.modes > 0, 'the voices with modes report them');
  assert.deepEqual(a.crash.engines, ['grid'], 'a cymbal plays on its grid alone');
});
