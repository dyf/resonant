/**
 * The mix worker (docs/native.md, step 11): the band's whole mix, every CPU voice and the GPU voices' rings, in the
 * engine's threaded module (dist/runtime/engine-mix.mjs, runtime/engine/mix.cpp). Its voices simulate side by side
 * on Emscripten's pthreads (Mixer::threads, as natively); it writes the mix a little ahead of playback into the
 * shared ring (src/cpu/ring.js) the audio worklet plays from, waiting on the worklet's read count between blocks.
 * A block's audio time is the ring's: t0 + frames written / rate.
 *
 * From the page: init {src (engine-mix.mjs's text), rate, threads, sab?}; b {b} (wire.hpp ToMix); peaks; and, for
 * the benchmark (init without sab: no ring, no playback), bench {n} (n blocks as fast as they go).
 * To the page: ready {threads}, b {b} (wire.hpp FromMix), load {load, ahead, threads}, peaks {v}, bench {ms}, err {m}.
 */
import { ringOn, CTL, FRAMES, lead } from './ring.js';

const BLOCK = 128;
const AHEAD = { start: 512, max: 4096, up: 256, down: 64, calm: 3000 };   // frames kept ahead of playback
const MASK = FRAMES - 1;

let M = null, mix = 0, ring = null, rate = 48000, threads = 1;
let written = 0, ahead = AHEAD.start, unders = 0, lastUnder = 0;
let busy = 0, made = 0, lastLoad = 0;   // ms rendering, frames made, since the last load
const queue = [];   // messages until the module is ready, and (with a ring) until playback has started

const post = (m, transfer) => self.postMessage(m, transfer ?? []);
const heap = () => M.wasmMemory.buffer;   // (shared memory may have grown on another thread)
function check(ok) {
  if (!ok) throw new Error(M.UTF8ToString(M._mx_error()));
  return ok;
}
/** What the mix has to say, to the page. */
function flush() {
  const n = M._mx_out_count();
  for (let i = 0; i < n; i++) {
    const p = M._mx_out_ptr(i), b = new Uint8Array(heap(), p, M._mx_out_len(i)).slice();
    post({ t: 'b', b }, [b.buffer]);
  }
  M._mx_out_clear();
}
const now = () => (ring ? ring.t0[0] : 0) + written / rate;
function receive(b) {
  const p = M._malloc(Math.max(1, b.length));
  new Uint8Array(heap(), p, b.length).set(b);
  try {
    M._mx_now(mix, now());
    check(M._mx_receive(mix, p, b.length));
  } finally { M._free(p); }
  flush();
}
/** The next block, into the ring (or nowhere: the benchmark). */
function block() {
  M._mx_now(mix, now());
  const q = check(M._mx_render(mix, BLOCK)) >> 2, f = new Float32Array(heap());
  if (ring) {
    for (let i = 0; i < BLOCK; i++) {
      const k = (written + i) & MASK;
      ring.left[k] = f[q + i]; ring.right[k] = f[q + BLOCK + i];
    }
    Atomics.store(ring.ctl, CTL.written, (written + BLOCK) | 0);
  }
  written += BLOCK;
  flush();
}

function handle(d) {
  if (d.t === 'b') receive(d.b);
  else if (d.t === 'peaks') post({ t: 'peaks', v: JSON.parse(M.UTF8ToString(M._mx_peaks(mix))) });
  else if (d.t === 'bench') {
    const t0 = performance.now();
    for (let i = 0; i < d.n; i++) block();
    post({ t: 'bench', ms: performance.now() - t0 });
  }
}
let live = false;   // queued messages handled: the rest as they come
const ready = () => live;

async function start(d) {
  rate = d.rate; threads = Math.max(1, d.threads | 0);
  const url = URL.createObjectURL(new Blob([d.src], { type: 'text/javascript' }));
  const { default: create } = await import(url);
  // its pthreads start with it (each loads the same module, from the same URL: build.js): the mix never waits on a
  // new thread
  M = await create({ pool: threads - 1 });
  mix = check(M._mx_new(rate));
  M._mx_threads(mix, threads);
  threads = M._mx_thread_count(mix);
  post({ t: 'ready', threads });
  if (!d.sab) { for (const m of queue.splice(0)) handle(m); live = true; return; }
  ring = ringOn(d.sab);
  pump().catch(fail);
}

/** Keep the ring `ahead` frames ahead of playback, for as long as the page lives. */
async function pump() {
  const { ctl } = ring;
  while (!Atomics.load(ctl, CTL.started)) await sleep(2);
  // frame 0 is playing: the messages that came before start from here
  written = Atomics.load(ctl, CTL.read);
  for (const m of queue.splice(0)) handle(m);
  live = true;
  lastLoad = performance.now();
  for (;;) {
    const t = performance.now(), u = Atomics.load(ctl, CTL.unders);
    if (u !== unders) {   // it ran dry: keep further ahead
      unders = u;
      if (t - lastUnder > 250) ahead = Math.min(AHEAD.max, ahead + AHEAD.up);
      lastUnder = t;
    } else if (t - lastUnder > AHEAD.calm && ahead > AHEAD.start) {
      ahead = Math.max(AHEAD.start, ahead - AHEAD.down);
      lastUnder = t - AHEAD.calm / 2;
    }
    let l = lead(ctl);
    if (l < 0) { written -= l; l = 0; }   // behind: on from where playback is
    while (l < ahead) { block(); l += BLOCK; made += BLOCK; }
    busy += performance.now() - t;
    if (t - lastLoad > 500) {
      post({ t: 'load', load: made ? busy / (1000 * made / rate) : 0, ahead, threads });
      busy = 0; made = 0; lastLoad = t;
    }
    await readMoved(ctl);
  }
}
const sleep = (ms) => new Promise((res) => setTimeout(res, ms));
/** Until the worklet plays its next block (or a while: a suspended context plays none). */
function readMoved(ctl) {
  const at = Atomics.load(ctl, CTL.read);
  if (Atomics.waitAsync) {
    const w = Atomics.waitAsync(ctl, CTL.read, at, 50);
    return w.async ? w.value : Promise.resolve();
  }
  return sleep(2);
}
function fail(err) { post({ t: 'err', m: String(err?.stack || err) }); }

self.onmessage = (e) => {
  const d = e.data;
  try {
    if (d.t === 'init') start(d).catch(fail);
    else if (ready()) handle(d);
    else queue.push(d);
  } catch (err) { fail(err); }
};
