/**
 * Development benchmark (dev build, open with #bench, or the ` key): the kit's pieces as the engine plays them,
 * no audio. Every piece is built through the page's session (src/app/engine.js) and kept ringing:
 *
 *   on the GPU   the session's own GPU voices, the clock driven ahead batch by batch; each batch's wall time on the
 *                GPU and, where the GPU has timestamps, the kit kernel's own time (what the GPU host measures)
 *   on the CPU   the session's messages for the voice, given to a voice thread of its own (src/cpu/voice-worker.js),
 *                which simulates n blocks as fast as it can
 *
 * Each instrument at each simulation rate (on the GPU, the grid instruments: the rest have no GPU engine), then
 * together: the grids in the GPU's kit kernel and on CPU threads (one after another, and all at once), and the whole
 * band as Auto places it (plates on the GPU, the rest on CPU threads, both at once) and with no GPU. Real-time factors:
 * above 1 keeps up. "Worst" is the slowest batch on the GPU, and on a thread the slowest 11 ms of sound (what it keeps
 * ahead of playback): under 1, and it could be heard. The aim is TARGET for the whole band.
 */
import { PIECES } from '../core/kit.js';
import { DRUM_GESTURES } from '../instruments/gestures.js';
import { specOf } from './engine.js';

const RATES = [48000, 40000, 32000];
const GRIDS = ['drum', 'crash', 'hihat'];       // a piece of each grid instrument: the drum, the cymbal, the hi-hat
const PLATES = ['crash', 'ride', 'hihat'];
const REST = ['snare', 'kick', 'tom1', 'tom2', 'floor', 'bass', 'guitar', 'piano'];   // no GPU engine
const takes = (piece, gesture) => (specOf(piece).gestures ?? DRUM_GESTURES).includes(gesture);
const TARGET = 1.5;   // times real time: what the whole band should make, for room to spare

export async function runBench({ band, output, threads }) {
  const box = document.createElement('pre');
  box.style.cssText = 'white-space:pre-wrap;font:13px/1.45 ui-monospace,monospace;margin:0;padding:10px;border:1px solid var(--line);border-radius:10px';
  output.after(box);
  const lines = [];
  const log = (t) => { lines.push(t); console.log('[bench] ' + t); box.textContent = lines.join('\n'); };
  const gpu = band.env.gpu, software = !!gpu?.software;
  log(gpu ? `GPU: ${gpu.name}${software ? ' (software: the plain cases only)' : ''}` : 'GPU: none');
  const batch = software ? 128 : 800;   // samples at a time (800 of a cymbal's take a software GPU seven seconds)
  const x = (v) => (Number.isFinite(v) ? `${v.toFixed(2)}×` : '?');

  band.close();
  band.capture = [];   // what the session sends to the mix stays here: no audio, and the CPU voices' setups for the threads
  /** A piece played, loud: a drum or cymbal struck, all the strings of a bass or guitar strummed, a chord of ten keys. */
  async function play(piece) {
    if (takes(piece, 'strike')) return band.perform(piece, { gesture: 'strike', u: [0.3, 0.1], vel: 0.8 });
    if (takes(piece, 'chord')) return band.perform(piece, { gesture: 'chord', on: true, frets: specOf(piece).open.map(() => 2), vel: 0.9 });
    await band.perform(piece, { gesture: 'pedal', which: 'sustain', value: 1 });
    for (const pitch of [36, 43, 48, 52, 55, 60, 64, 67, 72, 76]) await band.perform(piece, { gesture: 'note', on: true, pitch, vel: 0.8 });
  }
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
      await band.build(p, 'gpu'); await play(p);
      if (hold) await band.perform(p, { gesture: 'press', on: true, u: [0.5, -0.2], rub: 0 });   // a finger: on the grid
    }
    const vs = pieces.map((p) => band.voices.get(p));
    if (vs.some((v) => !v || v.backend !== 'gpu')) return null;
    const rate = 48000, loads = vs.map(() => []), own = vs.map(() => []);   // each voice's batches: what each says is of all that ran in it
    let now = 0;
    const timed = () => Math.min(...vs.map((v) => v.info.timings ?? 0));
    const tick = () => { band.tick({ running: true, now, rate, ahead: batch / rate, maxBatch: batch }); band.capture.length = 0; };
    const until = async (k) => {
      const t0 = performance.now(), from = timed();
      while (timed() - from < k && performance.now() - t0 < 60000) { tick(); now += batch / rate; await new Promise((r) => setTimeout(r, 0)); }
      for (const p of pieces) if (band.voices.get(p).info.asleep) await play(p);   // keep them ringing
    };
    await until(3);
    for (let i = 0; i < n; i++) {
      const before = timed();
      await until(1);
      if (timed() === before) break;   // no batch in a minute: done
      vs.forEach((v, j) => { loads[j].push(v.info.load); if (v.info.gpuLoad >= 0) own[j].push(v.info.gpuLoad); });
    }
    // the slowest voice's: another's batch may have run without the rest
    const med = (a) => a.slice().sort((p, q) => p - q)[a.length >> 1] ?? NaN, slowest = (all) => 1 / Math.max(...all.map(med));
    return { wall: slowest(loads), own: slowest(own), worst: 1 / Math.max(...loads.flat()), vs };
  }

  /** CPU: a voice thread for each piece, given the session's messages for it; then n blocks each, as fast as they go. */
  async function onThreads(pieces) {
    const ws = pieces.map(() => threads?.());
    if (!ws.length || !ws.every(Boolean)) { ws.forEach((w) => w?.terminate()); return null; }
    const ask = (w, m) => new Promise((res, rej) => {
      w.onmessage = (e) => {
        if (e.data.t === 'bench') res(e.data);
        else if (e.data.t === 'err') rej(new Error(e.data.m));
        else if (e.data.t === 'vis') band.fromMix(e.data.b);   // its reports, to its voice (its engine, modes, load)
      };
      w.postMessage(m);
    });
    for (const [i, p] of pieces.entries()) {
      band.capture.length = 0;
      await band.build(p, 'cpu');
      await play(p);
      // a finger on it: it keeps simulating (awaited: the message must be among those the thread is given)
      if (takes(p, 'press')) await band.perform(p, { gesture: 'press', on: true, u: [0.5, -0.2], rub: 0 });
      const port = new MessageChannel().port1, w = ws[i];
      w.postMessage({ t: 'init', bytes: band.env.wasm, rate: 48000, port }, [port]);
      for (const b of band.capture) w.postMessage({ t: 'b', b });
      w.onmessage = (e) => e.data.t === 'vis' && band.fromMix(e.data.b);
    }
    band.capture.length = 0;
    return {
      ws,
      bench: (w, n) => ask(w, { t: 'bench', n }),
      close: () => { for (const w of ws) w.terminate(); },
    };
  }
  const blocks = 750, audioMs = (blocks * 128 * 1000) / 48000;
  const spoken = (b) => `${x(audioMs / b.ms)} real time, worst ${x(audioMs / b.worst)}${b.peak > 1e-5 ? '' : ' (SILENT: not a fair figure)'}`;
  /** Pieces on a thread each, all at once: the slowest one's average, the worst stretch of any, and each one's average. */
  async function together(t, pieces) {
    await Promise.all(t.ws.map((w) => t.bench(w, 50)));
    const all = await Promise.all(t.ws.map((w) => t.bench(w, blocks)));
    return { slowest: audioMs / Math.max(...all.map((b) => b.ms)), worst: audioMs / Math.max(...all.map((b) => b.worst)),
      each: pieces.map((p, i) => `${PIECES[p].name} ${x(audioMs / all[i].ms)}${all[i].peak > 1e-5 ? '' : ' (SILENT)'}`).join(', ') };
  }
  const aim = (v) => (v >= TARGET ? 'meets' : 'short of') + ` the ${TARGET}× aim`;

  try {
    // each instrument: a grid on the GPU at every rate, all on a CPU thread at two
    for (const piece of [...GRIDS, 'kick', 'snare', 'floor', 'bass', 'guitar', 'piano']) {
      const grid = GRIDS.includes(piece), spec = specOf(piece), wash = spec.controls.some((c) => c.id === 'wash');
      const name = grid ? spec.name : PIECES[piece].name;   // a grid by its instrument (the crash is the cymbal)
      if (gpu && grid) {
        // at every rate, and a cymbal both crashing (its wash) and ringing clean (a finger on it)
        // (a software GPU at 48 kHz only: its grids take many seconds a rate, and its rates tell nothing)
        const runs = [...(software ? [48000] : RATES).map((fs) => [fs, wash ? 'crash' : 'full', {}]), ...(wash ? [[48000, 'no wash', { wash: 0 }, true]] : [])];
        for (const [fs, label, values, hold] of runs) {
          const r = await withRate(fs, () => withSettings([piece], values, () => onGpu([piece], undefined, hold)));
          const v = r?.vs[0], head = `${name} GPU ${label} at ${fs / 1000} kHz`;
          if (!r) { log(`${head}: not built`); continue; }
          log(`${head}, ${v.info.K} steps/sample (${v.info.G}×${v.info.G}): wall ${x(r.wall)} real time, worst ${x(r.worst)}${Number.isFinite(r.own) ? `; GPU alone ${x(r.own)}` : ''}`);
          band.drop(piece);
        }
      }
      for (const fs of [48000, 40000]) {
        const t = await withRate(fs, () => onThreads([piece]));
        if (!t) { log('CPU threads: none (the page may not start workers)'); break; }
        await t.bench(t.ws[0], 50);
        const b = await t.bench(t.ws[0], blocks), v = band.voices.get(piece);
        // (the rate the voice simulated, as it says: a grid's steps per sample may be the same at both)
        const what = grid ? `${v.info.K} steps/sample at ${v.fs / 1000} kHz (${v.info.G}×${v.info.G}, max ${v.info.maxG})` : `${(v.info.modes ?? 0).toLocaleString()} modes`;
        log(`${name} CPU at ${fs / 1000} kHz, ${what}: ${spoken(b)}`);
        t.close(); band.drop(piece);
      }
    }

    // the grids together: in the GPU's kit kernel (what the page does), and on CPU threads
    if (gpu && !software) {
      const r = await onGpu(GRIDS);
      if (r) log(`Kit GPU (${r.vs.map((v) => v.spec.name).join(', ')}), one kernel: wall ${x(r.wall)} real time, worst ${x(r.worst)}${Number.isFinite(r.own) ? `; GPU alone ${x(r.own)}` : ''}`);
      for (const p of GRIDS) band.drop(p);
    }
    const t = await onThreads(GRIDS);
    if (t) {
      await Promise.all(t.ws.map((w) => t.bench(w, 50)));
      let one = 0;
      const each = [];
      for (const w of t.ws) { const { ms } = await t.bench(w, blocks); one += ms; each.push(x(audioMs / ms)); }
      const t0 = performance.now(); await Promise.all(t.ws.map((w) => t.bench(w, blocks))); const all = performance.now() - t0;
      const names = GRIDS.map((p) => band.voices.get(p).name).join(', ');
      log(`Kit CPU (${names}), one after another (one thread's worth): ${x(audioMs / one)} real time (each: ${each.join(', ')})`);
      log(`Kit CPU (${names}), a thread each, together: ${x(audioMs / all)} real time (${navigator.hardwareConcurrency ?? '?'} logical cores)`);
      t.close();
      for (const p of GRIDS) band.drop(p);
    }

    // the whole band as Auto places it, all ringing at once: the plates on the GPU, the rest on CPU threads
    if (gpu && !software) {
      const h = await onThreads(REST);
      if (h) {
        let stop = false, result = null;
        const gpuLoop = (async () => { while (!stop) result = await onGpuRound(); })();
        async function onGpuRound() { const r = await onGpu(PLATES, 4); return r; }
        const c = await together(h, REST);
        stop = true; await gpuLoop;
        const least = Math.min(result?.wall ?? NaN, c.slowest);
        log(`Whole band, Auto (plates on the GPU, the rest on CPU threads), all ringing: ${x(least)} real time, ${aim(least)}. GPU ${x(result?.wall)}, worst ${x(result?.worst)}; slowest CPU thread ${x(c.slowest)}, worst ${x(c.worst)} (${c.each})`);
        h.close();
        for (const p of [...PLATES, ...REST]) band.drop(p);
      }
    }
    const all = [...PLATES, ...REST], b = await onThreads(all);
    if (b) {
      const c = await together(b, all);
      log(`Whole band, no GPU (a thread each), all ringing: slowest ${x(c.slowest)} real time, ${aim(c.slowest)}; worst ${x(c.worst)} (${c.each})`);
      b.close();
    }
    log('done');
  } catch (err) {
    log(`failed: ${err?.stack || err}`);
  } finally {
    band.capture = null;
    band.close();
  }
}
