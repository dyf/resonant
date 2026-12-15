/**
 * Development benchmark (dev build, open with #bench, or the ` key): the kit's pieces as the engine plays them,
 * no audio. Every piece is built through the page's session (src/app/engine.js) and kept ringing:
 *
 *   on the GPU   the session's own GPU voices, the clock driven ahead batch by batch; each batch's wall time on the
 *                GPU and, where the GPU has timestamps, the kit kernel's own time (what the GPU host measures)
 *   on the CPU   the session's messages for the voices, given to a mix worker of the benchmark's own
 *                (src/cpu/mix-worker.js, no ring), which mixes n blocks as fast as it can on its threads
 *
 * Each instrument at each simulation rate, then the kit together: the grids in the GPU's kit kernel and in the mix
 * on one thread and on all of its threads, the whole kit on the GPU, and the whole kit as Auto places it (plates on
 * the GPU and heads in the mix, both at once). Real-time factors: above 1 keeps up.
 */
import { PIECES } from '../core/kit.js';
import { specOf } from './engine.js';
import { mixThreads } from './audio.js';

const RATES = [48000, 40000, 32000];
const BATCH = 800;
const GRIDS = ['drum', 'crash', 'hihat'];       // a piece of each grid instrument: the drum, the cymbal, the hi-hat
const HEADS = ['snare', 'kick', 'tom1', 'tom2', 'floor'];
const PLATES = ['crash', 'ride', 'hihat'];

/** mix(threads): a new mix worker, started without a ring (src/app/audio.js startMix), or null. */
export async function runBench({ band, output, mix }) {
  const box = document.createElement('pre');
  box.style.cssText = 'white-space:pre-wrap;font:13px/1.45 ui-monospace,monospace;margin:0;padding:10px;border:1px solid var(--line);border-radius:10px';
  output.after(box);
  const lines = [];
  const log = (t) => { lines.push(t); console.log('[bench] ' + t); box.textContent = lines.join('\n'); };
  const gpu = band.env.gpu, software = !!gpu?.software;
  log(gpu ? `GPU: ${gpu.name}${software ? ' (software: the plain cases only)' : ''}` : 'GPU: none');
  const x = (v) => (Number.isFinite(v) ? `${v.toFixed(2)}×` : '?');

  band.close();
  band.capture = [];   // what the session sends to the mix stays here: no audio, and the CPU voices' setups for the threads
  const strike = (piece) => band.perform(piece, { gesture: 'strike', u: [0.3, 0.1], vel: 0.8 });
  /** f() with the pieces' settings changed (each piece's own), then as they were. */
  const withSettings = async (pieces, values, f) => {
    const was = pieces.map((p) => { const s = band.settingsFor(p); return Object.fromEntries(Object.keys(values).map((k) => [k, s[k]])); });
    for (const p of pieces) Object.assign(band.settingsFor(p), values);
    try { return await f(); } finally { pieces.forEach((p, i) => Object.assign(band.settingsFor(p), was[i])); }
  };
  /** f() at a simulation rate: the session's, for every piece (a piece's own would be overwritten at its build). */
  const withRate = async (fs, f) => {
    const was = band.shared.simRate;
    band.shared.simRate = fs;
    try { return await f(); } finally { band.shared.simRate = was; }
  };

  /** GPU: the pieces built on the GPU and struck, the clock driven on until each has n batches timed. */
  async function onGpu(pieces, n = software ? 2 : 15, hold = false) {
    for (const p of pieces) {
      await band.build(p, 'gpu'); await strike(p);
      if (hold) await band.perform(p, { gesture: 'press', on: true, u: [0.5, -0.2], rub: 0 });   // a finger: on the grid
    }
    const vs = pieces.map((p) => band.voices.get(p));
    if (vs.some((v) => !v || v.backend !== 'gpu')) return null;
    const rate = 48000, loads = [], gpuLoads = [];
    let now = 0;
    const timed = () => Math.min(...vs.map((v) => v.info.timings ?? 0));
    const tick = () => { band.tick({ running: true, now, rate, ahead: BATCH / rate, maxBatch: BATCH }); band.capture.length = 0; };
    const until = async (k) => {
      const t0 = performance.now(), from = timed();
      while (timed() - from < k && performance.now() - t0 < 60000) { tick(); now += BATCH / rate; await new Promise((r) => setTimeout(r, 0)); }
      for (const p of pieces) if (band.voices.get(p).info.asleep) await strike(p);   // keep them ringing
    };
    await until(3);
    for (let i = 0; i < n; i++) {
      const before = vs[0].info.timings;
      await until(1);
      if (vs[0].info.timings === before) break;   // no batch in a minute (ringing on its modes, off the GPU): done
      loads.push(vs[0].info.load);
      if (vs[0].info.gpuLoad >= 0) gpuLoads.push(vs[0].info.gpuLoad);
    }
    const best = (a) => (a.length ? 1 / Math.min(...a) : NaN), med = (a) => (a.length ? 1 / a.slice().sort((p, q) => p - q)[a.length >> 1] : NaN);
    return { wall: med(loads), own: best(gpuLoads), vs };
  }

  /**
   * CPU: the pieces in a mix worker of their own on n threads, given the session's messages for them; bench(k) mixes
   * k blocks as fast as they go (ms).
   */
  async function onMix(pieces, n = 1) {
    const w = await mix(n);
    if (!w) return null;
    const ask = (m) => new Promise((res, rej) => {
      w.onmessage = (e) => {
        if (e.data.t === 'bench') res(e.data.ms);
        else if (e.data.t === 'err') rej(new Error(e.data.m));
        else if (e.data.t === 'b') band.fromMix(e.data.b);   // its voices' reports (their engine, modes, load)
      };
      w.postMessage(m);
    });
    band.capture.length = 0;
    for (const p of pieces) {
      await band.build(p, 'cpu');
      // a plate with modes: once they are solved (as it plays after its first moments), so every rate runs alike
      const t0 = performance.now();
      while (band.solving && performance.now() - t0 < 30000) await new Promise((r) => setTimeout(r, 50));
      await strike(p);
      // a finger on it: it keeps simulating, on the grid (awaited: the message must be among those the mix is given)
      await band.perform(p, { gesture: 'press', on: true, u: [0.5, -0.2], rub: 0 });
    }
    for (const b of band.capture) w.postMessage({ t: 'b', b });
    band.capture.length = 0;
    return { bench: (k) => ask({ t: 'bench', n: k }), close: () => w.terminate() };
  }
  const blocks = 750, audioMs = (blocks * 128 * 1000) / 48000, all = mixThreads();

  try {
    // each instrument: on the GPU at every rate, in the mix on one thread at two
    for (const piece of [...GRIDS, 'kick', 'floor', 'bass', 'guitar']) {
      const grid = GRIDS.includes(piece), spec = specOf(piece);
      const name = grid ? spec.name : PIECES[piece].name;   // a grid by its instrument (the crash is the cymbal)
      if (gpu) {
        // a grid at every rate, and a cymbal both crashing (its wash) and ringing clean (without it a hit rings on
        // its modes, off the GPU, so a finger holds it on the grid); the rest at 48 kHz
        const runs = grid ? [...RATES.map((fs) => [fs, spec.coupling ? 'crash' : 'full', {}]), ...(spec.coupling ? [[48000, 'no wash', { wash: 0 }, true]] : [])] : [[48000, '', {}]];
        for (const [fs, label, values, hold] of runs) {
          const r = await withRate(fs, () => withSettings([piece], values, () => onGpu([piece], undefined, hold)));
          const v = r?.vs[0], head = `${name} GPU${label ? ' ' + label : ''} at ${fs / 1000} kHz`;
          if (!r) { log(`${head}: not built`); continue; }
          const what = grid ? `${v.info.K} steps/sample (${v.info.G}×${v.info.G})` : `${v.info.modes.toLocaleString()} modes`;
          log(`${head}, ${what}: wall ${x(r.wall)} real time${Number.isFinite(r.own) ? `; GPU alone ${x(r.own)}` : ''}`);
          band.drop(piece);
        }
      }
      for (const fs of [48000, 40000]) {
        const t = await withRate(fs, () => onMix([piece]));
        if (!t) { log('CPU: no mix worker (the page is not cross-origin isolated)'); break; }
        await t.bench(50);
        const ms = await t.bench(blocks), v = band.voices.get(piece);
        const what = grid ? `${v.info.K} steps/sample (${v.info.G}×${v.info.G}, max ${v.info.maxG})` : `${(v.info.modes ?? 0).toLocaleString()} modes`;
        // a grid held by the finger stays on it; if it went to its modes, this timed the modes, not the grid
        const off = grid && v.info.engine === 'modal' ? ' (ended on its modes: not the grid\'s cost)' : '';
        log(`${name} CPU at ${fs / 1000} kHz, ${what}: ${x(audioMs / ms)} real time${off}`);
        t.close(); band.drop(piece);
      }
    }

    // the grids together: in the GPU's kit kernel (what the page does), and in the mix on one thread and on all
    if (gpu && !software) {
      const r = await onGpu(GRIDS);
      if (r) log(`Kit GPU (${r.vs.map((v) => v.spec.name).join(', ')}), one kernel: wall ${x(r.wall)} real time${Number.isFinite(r.own) ? `; GPU alone ${x(r.own)}` : ''}`);
      for (const p of GRIDS) band.drop(p);
      const whole = [...GRIDS, 'kick', 'tom1', 'tom2', 'floor'];
      const w = await onGpu(whole);
      if (w) log(`Whole kit GPU (${w.vs.map((v) => v.name).join(', ')}), one kernel: wall ${x(w.wall)} real time${Number.isFinite(w.own) ? `; GPU alone ${x(w.own)}` : ''}`);
      for (const p of whole) band.drop(p);
    }
    const names = (ps) => ps.map((p) => band.voices.get(p)?.name ?? p).join(', ');
    for (const n of [...new Set([1, all])]) {
      const t = await onMix(GRIDS, n);
      if (!t) break;
      await t.bench(50);
      const ms = await t.bench(blocks);
      log(`Kit CPU (${names(GRIDS)}), the mix on ${n} thread${n > 1 ? 's' : ''}: ${x(audioMs / ms)} real time (${navigator.hardwareConcurrency ?? '?'} logical cores)`);
      t.close();
      for (const p of GRIDS) band.drop(p);
    }

    // the whole kit as Auto places it, all ringing at once: the plates on the GPU, the heads in the mix on its threads
    if (gpu && !software) {
      const h = await onMix(HEADS, all);
      if (h) {
        await h.bench(50);
        let stop = false, result = null;
        const gpuLoop = (async () => { while (!stop) result = await onGpu(PLATES, 4); })();
        const cpuMs = await h.bench(blocks);
        stop = true; await gpuLoop;
        log(`Whole kit, Auto (plates on the GPU, heads in the mix on ${all} threads), all ringing: GPU ${x(result?.wall)} real time; the mix ${x(audioMs / cpuMs)} (${names(HEADS)})`);
        h.close();
      }
    }
  } catch (err) {
    log(`failed: ${err?.stack || err}`);
  } finally {
    band.capture = null;
    band.close();
  }
}
