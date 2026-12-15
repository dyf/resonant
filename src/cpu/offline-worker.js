/**
 * A worker thread of a headless render (bin/render.js --threads, docs/native.md step 10): some of a score's CPU
 * voices, each simulated whole in the engine's WebAssembly (runtime/engine/engine.cpp en_sim_*, through
 * src/engine/host.js), side by side with the other threads' voices, while the main thread mixes what they make.
 *
 * workerData: {module (engine.wasm), rate}. From the main thread: voices {voices: [{id, msgs: [{at, b}]}], end,
 * step}: each voice's messages from the session (wire.hpp ToMix bytes: its setup, what it is told, its drop), each
 * with the sample the mix was at when it was sent. Each message reaches the voice's sim when it has made that many
 * samples, with its clock there, as in the mix (Offline): so the samples are the ones it would have made there.
 * To the main thread: samples {id, from, s} (a stretch of a voice's samples), upto {n} (every voice has sent all
 * of its samples before n), err {m}.
 */
import { parentPort, workerData } from 'node:worker_threads';
import { Engine, head, MIX } from '../engine/host.js';

const BLOCK = 128;
const en = new Engine(workerData.module);
const rate = workerData.rate;

function render({ voices, end, step }) {
  const live = voices.map((v) => ({ ...v, sim: 0, made: v.msgs[0].at, next: 0, done: false }));
  for (let to = step; ; to += step) {
    const upto = Math.min(to, end);
    for (const v of live) {
      if (v.done) continue;
      const out = new Float32Array(Math.max(0, upto - v.made));
      const from = v.made;
      let k = 0;
      while (v.made < upto && !v.done) {
        // the messages due here, then a block
        while (v.next < v.msgs.length && v.msgs[v.next].at <= v.made) {
          const m = v.msgs[v.next++];
          if (head(m.b).kind === MIX.drop) { v.done = true; break; }
          if (!v.sim) v.sim = en.x.en_sim_new(rate);
          en.x.en_sim_now(v.sim, v.made / rate);
          en.with([m.b], (p, n) => en.check(en.x.en_sim_receive(v.sim, p, n)));
        }
        if (v.done) break;
        // then the blocks up to the next message (a sim reads its clock as a message comes, as the page's threads)
        const until = Math.min(upto, v.next < v.msgs.length ? v.msgs[v.next].at : Infinity);
        const n = Math.max(1, Math.ceil((until - v.made) / BLOCK));
        en.x.en_sim_now(v.sim, v.made / rate);
        const q = en.check(en.x.en_sim_make(v.sim, n));
        out.set(en.f32.subarray(q / 4, q / 4 + n * BLOCK), k);
        k += n * BLOCK;
        v.made += n * BLOCK;
        en.x.en_out_clear();   // its reports: the mix here has no use for them
      }
      if (v.made >= end) v.done = true;
      if (v.done && v.sim) { en.x.en_sim_free(v.sim); v.sim = 0; }
      if (k) parentPort.postMessage({ t: 'samples', id: v.id, from, s: out.subarray(0, k) }, [out.buffer]);
    }
    parentPort.postMessage({ t: 'upto', n: upto });
    if (upto >= end) return;
  }
}

parentPort.on('message', (d) => {
  try {
    if (d.t === 'voices') render(d);
  } catch (err) { parentPort.postMessage({ t: 'err', m: String(err?.stack || err) }); }
});
