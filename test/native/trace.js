/**
 * Traces of the grid instruments' steps in WebAssembly (the engine's grid core, its test build: npm run runtime), for the native build to replay.
 * Each grid instrument is set up as a voice is (its default settings and grid), struck twice, and run for a second in 128-sample calls. A trace holds:
 *
 *   <id>.bin: the state as it is before the first call (the instrument's struct: grid, mask, fields, everything;
 *   it has no pointers, so its bytes mean the same natively), then for every call the parameter block the host
 *   wrote (the hits and the finger ride in it) and the samples the call gave;
 *   <id>.snap.bin: the state again before every SNAP-th call, the checkpoints.
 *
 * A replay copies a state into a struct of its own, and for each call writes the block and runs. Nothing of the
 * engine around them is needed: it checks the steps alone. The cymbals are chaotic,
 * so a native replay of the whole second drifts from this one; from each checkpoint, a few calls still match.
 *
 *   node test/native/trace.js       writes dist/native/traces/<id>.bin, <id>.snap.bin, traces.json, and steps.sha256:
 *                                   the steps they are of, so that a replay can tell when they are out of date
 */
import { createHash } from 'node:crypto';
import { mkdirSync, readFileSync, writeFileSync } from 'node:fs';
import { dirname, join } from 'node:path';
import { fileURLToPath } from 'node:url';
import { INSTRUMENTS } from '../../src/instruments/index.js';
import { buildGrid } from '../../src/engine/grid.js';
import { makeExcitation, addHit, layout } from '../../src/engine/params.js';
import { defaultsFor } from '../../src/instruments/controls.js';
import { coreOn } from '../unit/helpers.js';

const ROOT = join(dirname(fileURLToPath(import.meta.url)), '..', '..');
export const TRACES = join(ROOT, 'dist', 'native', 'traces');
export const GRID = ['drum', 'cymbal', 'hihat'];
const SOURCES = ['step.hpp', 'grid_state.hpp', 'grid_step.hpp', 'plate_step.hpp', 'membrane_step.cpp', 'cymbal_step.cpp', 'hihat_step.cpp'];   // in runtime/src
const RATE = 48000, CHUNK = 128, CALLS = 375, K = 4, SNAP = 25;   // 1 s, a checkpoint every 67 ms

export async function record(id) {
  const spec = INSTRUMENTS[id], ui = defaultsFor(spec), grid = buildGrid(spec, spec.grid.cpu.G, spec.grid.cpu.R, ui);
  const core = coreOn(spec, grid), lay = layout(spec);
  const P = spec.setParams(ui, RATE, K, grid.R), ex = makeExcitation(); ex.mk = grid.ix[grid.ix.length >> 2];
  // a silent batch first: the engine puts the cymbal's microphone and stick in the state as it runs, not the kernel
  core.run(CHUNK, P, Object.assign(makeExcitation(), { mk: ex.mk }), K, RATE);
  const G = grid.G;
  addHit(ex, { x: G / 2 + 2, y: G / 2, w: 1.5, amp: 0.4, durS: 20 }, 0);
  addHit(ex, { x: G / 2 - 3, y: G / 2 + 2, w: 1.2, amp: 0.3, durS: 15 }, Math.round(0.4 * RATE));
  const state = () => core.raw(), size = state().length;
  const parts = [state()], snaps = [];
  for (let c = 0; c < CALLS; c++) {
    if (c % SNAP === 0) snaps.push(state());
    const out = core.run(CHUNK, P, ex, K, RATE);
    parts.push(core.paramBlock(lay.size), new Uint8Array(out.slice().buffer));
  }
  return { id, size, paramBytes: lay.size, chunk: CHUNK, calls: CALLS, rate: RATE, snap: SNAP, bytes: Buffer.concat(parts), snaps: Buffer.concat(snaps) };
}

if (process.argv[1] === fileURLToPath(import.meta.url)) {
  mkdirSync(TRACES, { recursive: true });
  const index = {};
  for (const id of GRID) {
    const { bytes, snaps, ...t } = await record(id);
    writeFileSync(join(TRACES, `${id}.bin`), bytes);
    writeFileSync(join(TRACES, `${id}.snap.bin`), snaps);
    index[id] = t;
    console.log(`${id}: ${((bytes.length + snaps.length) / 1048576).toFixed(1)} MB`);
  }
  writeFileSync(join(TRACES, 'traces.json'), JSON.stringify({ sources: SOURCES, traces: index }, null, 1));
  const hash = createHash('sha256');
  for (const f of SOURCES) hash.update(readFileSync(join(ROOT, 'runtime', 'src', f)));
  writeFileSync(join(TRACES, 'steps.sha256'), hash.digest('hex'));
}
