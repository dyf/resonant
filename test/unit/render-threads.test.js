/**
 * bin/render.js --threads (docs/native.md, step 10): a score's CPU voices simulating side by side in Node's worker
 * threads (src/cpu/offline-worker.js), mixed on the main thread. The same bytes as one thread, the mix and every
 * stem, for any count: the groove (every drum and the bass, voices asleep and woken), the toms, ride, shaped drum
 * and guitar with settings changed on the way, and a score whose voices are set up again in their places mid-way.
 * Needs npm run runtime.
 */
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { spawnSync } from 'node:child_process';
import { existsSync, mkdtempSync, readFileSync, readdirSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { ROOT } from './helpers.js';

const BIN = join(ROOT, 'bin', 'render.js');
const skip = existsSync(join(ROOT, 'dist', 'runtime', 'engine-page.mjs')) && existsSync(join(ROOT, 'dist', 'runtime', 'engine.wasm'))
  ? false : 'needs the engine: npm run runtime';
const hit = (t, piece, vel = 1) => ({ t, piece, gesture: 'strike', vel });

const SCORES = {
  groove: () => ({ ...JSON.parse(readFileSync(join(ROOT, 'examples', 'groove.json'), 'utf8')), seconds: 3 }),
  more: () => ({
    seconds: 3, seed: 4,
    kit: { tom1: {}, floor: {}, ride: { hard: 0.3 }, drum: { shape: 'star' }, guitar: {} },
    events: [
      hit(0, 'tom1'), hit(0.3, 'floor', 0.8), hit(0.6, 'ride', 0.7), hit(0.9, 'drum'),
      { t: 0, piece: 'guitar', gesture: 'chord', on: true, frets: [null, 3, 2, 0, 1, 0], vel: 0.8 },
      { t: 1.0, piece: 'guitar', gesture: 'chord', on: false },
      { t: 1.1, piece: 'drum', set: { tension: 0.8 } }, hit(1.2, 'drum', 0.6),
      { t: 1.4, piece: 'guitar', gesture: 'note', on: true, pitch: 64, vel: 0.9 }, { t: 1.6, piece: 'guitar', gesture: 'bend', semis: 1 },
      hit(2.3, 'ride', 0.9),
    ],
  }),
  // a new shape, a new size: the voice set up again in its place, from a sample mid-score
  again: () => ({
    seconds: 2, seed: 3, kit: { drum: { shape: 'star' }, snare: {} },
    events: [
      hit(0, 'drum'), hit(0.1, 'snare'), { t: 0.5, piece: 'drum', set: { shape: 'circle' } }, hit(0.6, 'drum', 0.7),
      { t: 0.9, piece: 'snare', set: { size: 0.8 } }, hit(1.0, 'snare', 0.9), { t: 1.2, piece: 'drum', set: { tension: 0.3 } }, hit(1.3, 'drum', 0.5),
    ],
  }),
};

/** The WAV's bytes and each stem's, rendered with these options. */
function render(dir, name, score, args) {
  const out = join(dir, `${name}.wav`), stems = join(dir, name);
  writeFileSync(join(dir, 'score.json'), JSON.stringify(score));
  const r = spawnSync('node', [BIN, join(dir, 'score.json'), '-o', out, '--stems', stems, ...args], { cwd: ROOT });
  assert.equal(r.status, 0, r.stderr.toString());
  const log = r.stderr.toString();
  return { mix: readFileSync(out), stems: Object.fromEntries(readdirSync(stems).map((f) => [f, readFileSync(join(stems, f))])), log };
}

for (const [name, make] of Object.entries(SCORES)) {
  test(`render --threads: ${name}, the same bytes as one thread`, { skip }, () => {
    const dir = mkdtempSync(join(tmpdir(), 'resonant-threads-'));
    try {
      const score = make(), one = render(dir, 'one', score, []);
      assert.ok(Object.keys(one.stems).length >= 2);
      for (const n of ['2', '3', '0']) {
        const many = render(dir, `t${n}`, score, ['--threads', n]);
        assert.match(many.log, /voices on \d+ threads/);
        assert.ok(one.mix.equals(many.mix), `${name}, --threads ${n}: the mix differs`);
        assert.deepEqual(Object.keys(many.stems).sort(), Object.keys(one.stems).sort());
        for (const f of Object.keys(one.stems)) assert.ok(one.stems[f].equals(many.stems[f]), `${name}, --threads ${n}: ${f} differs`);
      }
    } finally { rmSync(dir, { recursive: true, force: true }); }
  });
}

test('render --threads: the CPU\'s voices only', { skip }, () => {
  const dir = mkdtempSync(join(tmpdir(), 'resonant-threads-'));
  try {
    writeFileSync(join(dir, 'score.json'), JSON.stringify({ seconds: 0.5, backend: 'gpu', kit: { snare: {} }, events: [hit(0, 'snare')] }));
    const r = spawnSync('node', [BIN, join(dir, 'score.json'), '-o', join(dir, 'x.wav'), '--threads', '2'], { cwd: ROOT });
    assert.notEqual(r.status, 0);
    assert.match(r.stderr.toString(), /--threads: the CPU's voices only/);
  } finally { rmSync(dir, { recursive: true, force: true }); }
});
