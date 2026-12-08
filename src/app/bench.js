import { INSTRUMENTS } from '../instruments/index.js';
import { buildGrid } from '../engine/grid.js';
import { layout, makeExcitation, packParams } from '../engine/params.js';
import { CpuCore } from '../cpu/core.js';
import { probeOperators } from '../modal/modes.js';
import { airyModes } from '../engine/coupling.js';
import { kick } from '../instruments/kick.js';
import { KickEngine } from '../kick/engine.js';
import { StringEngine, stringPluck } from '../strings/engine.js';
import { bassModel, guitarModel } from '../strings/model.js';
import { kindFor, stringLayout, stringRestState } from '../strings/wgsl.js';
import { tom } from '../instruments/tom.js';
import { kickLayout, kickRestState, kickParams, kickEvents } from '../kick/wgsl.js';

/**
 * Development benchmark (dev build, open with #bench): every instrument on
 * both engines, no audio. GPU variants separate the maths from the syncs.
 */
export async function runBench({ gpu, wasm, wasmMeta, ui, output, threads }) {
  const box = document.createElement('pre');
  box.style.cssText = 'white-space:pre-wrap;font:13px/1.45 ui-monospace,monospace;margin:0;padding:10px;border:1px solid var(--line);border-radius:10px';
  output.after(box);
  const lines = [];
  const log = (t) => { lines.push(t); console.log('[bench] ' + t); box.textContent = lines.join('\n'); };
  const batch = 800, RATES = [48000, 40000, 32000];
  log(gpu ? `GPU: ${gpu.name}${gpu.subgroups ? ' (subgroups)' : ''}` : 'GPU: none');
  const instance = new WebAssembly.Instance(new WebAssembly.Module(wasm));

  const airyFor = (spec, grid) => (spec.coupling ? airyModes(spec.coupling.kind === 'stretch' ? null : probeOperators(new CpuCore(instance, spec), spec, grid).L, grid, spec.coupling.airyModes, spec.coupling.kind) : null);
  for (const spec of Object.values(INSTRUMENTS)) {
    const u = { ...ui, shape: 'round', wash: 0.6 };
    if (gpu) {
      const { G, R } = spec.grid.gpu, grid0 = buildGrid(spec, G, R, u), WG = gpu.wgFor(spec);
      const airy0 = airyFor(spec, grid0);
      // every simulation rate at the page's settings; for the cymbal also the clean ring (no wash)
      const runs = [...RATES.map((fs) => [fs, spec.coupling ? 'crash' : 'full', u.wash, WG]), ...(spec.coupling ? [[48000, 'no wash', 0, WG]] : []),
        // two workgroups in contact: compare thread counts
        // two plates in contact: without the edge exchange (open), and without either
        ...(spec.contact ? [[48000, 'crash, no exchange', u.wash, WG], [48000, 'no wash, no exchange', 0, WG], [48000, 'pressed shut', u.wash, WG], [48000, 'pressed shut, no wash', 0, WG], [48000, 'pressed shut, no exchange', u.wash, WG], [48000, 'pressed shut @96', u.wash, WG], [48000, 'pressed shut @112', u.wash, WG]] : [])];
      // a software GPU (the tests) runs only the plain cases: the others take minutes there
      for (const [fs, label, wash, WG] of gpu.software ? runs.filter(([, l]) => !/pressed|@/.test(l)) : runs) {
        // a label ending '@N' runs on an N-wide grid instead of the default
        const at = /@(\d+)$/.exec(label), Gr = at ? +at[1] : G, Rr = at ? (R * Gr) / G : R;
        const grid = at ? buildGrid(spec, Gr, Rr, u) : grid0, airy = at ? airyFor(spec, grid) : airy0;
        const k = await gpu.build(spec, grid, 0, WG); gpu.setAiry(airy, k);
        const K = spec.steps(u, fs, Rr);
        const lay = layout(spec), block = new ArrayBuffer(lay.size), ex = makeExcitation();
        ex.mk = grid.ix[grid.ix.length >> 1];
        if (label.startsWith('pressed')) { const z = spec.rodTarget(1); Object.assign(ex.act, { z, v: 0, T: z, w: 2 * Math.PI * 12 }); }
        const P = spec.setParams({ ...u, wash }, fs, K, Rr); if (label.includes('no exchange')) P.cx = 0;
        packParams(spec, lay, ex, P, K, batch, fs, new Float32Array(block), new Uint32Array(block));
        const time = async (n) => { const t0 = performance.now(); for (let i = 0; i < n; i++) gpu.submit(k, block); await gpu.device.queue.onSubmittedWorkDone(); return (performance.now() - t0) / n; };
        await time(gpu.software ? 1 : label.startsWith('pressed') ? 120 : 3);   // pressed: let the cymbals settle into contact
        const ms = await time(gpu.software ? 2 : 15);              // software WebGPU: just check it runs
        // the kernel's own GPU time (timestamps): what it would take with the GPU to itself; best of several
        let own = Infinity;
        for (let i = 0; i < (gpu.software ? 1 : 15); i++) { const t = await gpu.timedSubmit(k, block); if (t != null) own = Math.min(own, t); }
        const rt = (x) => `${(((batch / fs) * 1000) / x).toFixed(2)}× real time (${((x * 1000) / (batch * K)).toFixed(2)} µs/step)`;
        log(`${spec.name} GPU ${label} at ${fs / 1000} kHz, ${K} steps/sample (${Gr}×${Gr}, ${WG} threads): wall ${rt(ms)}${Number.isFinite(own) ? `; GPU alone ${rt(own)}` : ''}`);
      }
    }
    const { G, R } = spec.grid.cpu, grid = buildGrid(spec, G, R, u);
    for (const fs of [48000, 40000]) {
      const K = spec.steps(u, fs, R);
      const core = new CpuCore(instance, spec); core.setup(grid); core.setAiry(airyFor(spec, grid));
      const P = spec.setParams(u, fs, K, R), ex = makeExcitation(); ex.mk = grid.ix[grid.ix.length >> 1];
      for (let i = 0; i < 20; i++) core.run(128, P, ex, K, fs);
      const t0 = performance.now();
      for (let i = 0; i < 100; i++) core.run(128, P, ex, K, fs);
      log(`${spec.name} CPU at ${fs / 1000} kHz, ${K} steps/sample: ${((100 * 128 * 1000) / fs / (performance.now() - t0)).toFixed(2)}× real time (${G}×${G}, max ${wasmMeta[spec.id].GMAX})`);
    }
  }
  // the kit on the GPU: drum, cymbal and hi-hat each frame, as separate submits, as passes in one submit, as
  // dispatches in one pass, and as one kernel (what the page does)
  if (gpu && !gpu.software) {
    const fs = 48000, kit = [], one = gpu.newKit();
    for (const spec of Object.values(INSTRUMENTS)) {
      const u = { ...ui, shape: 'round', wash: 0.6 }, { G, R } = spec.grid.gpu, grid = buildGrid(spec, G, R, u);
      const K = spec.steps(u, fs, R), P = spec.setParams(u, fs, K, R), k = await gpu.build(spec, grid);
      gpu.setAiry(airyFor(spec, grid), k);
      const lay = layout(spec), block = new ArrayBuffer(lay.size), ex = makeExcitation();
      ex.mk = grid.ix[grid.ix.length >> 1]; ex.hits = [{ x: G * 0.3, y: G / 2, w: 1.5, amp: 0.5, durS: 8, startS: 0 }];
      if (spec.rodTarget) { const z = spec.rodTarget(0); Object.assign(ex.act, { z, v: 0, T: z, w: 70 }); }
      packParams(spec, lay, ex, P, K, batch, fs, new Float32Array(block), new Uint32Array(block));
      gpu.device.queue.writeBuffer(k.params, 0, block);
      kit.push(k);
      // the same voice in a kit of its own: one kernel, every instrument's workgroups in one dispatch
      const kk = await gpu.addVoice(spec, grid, one);
      gpu.setAiry(airyFor(spec, grid), kk);
      gpu.device.queue.writeBuffer(kk.params, 0, block); kk.block = block;
    }
    const dev = gpu.device;
    const ways = {
      'separate submits': () => { for (const k of kit) { const e = dev.createCommandEncoder(); gpu.encodeRun(e, k); dev.queue.submit([e.finish()]); } },
      'one submit, a pass each': () => { const e = dev.createCommandEncoder(); for (const k of kit) gpu.encodeRun(e, k); dev.queue.submit([e.finish()]); },
      'one pass': () => {
        const e = dev.createCommandEncoder();
        for (const k of kit) if (k.split) e.clearBuffer(k.xb, 0, 16);
        const p = e.beginComputePass();
        for (const k of kit) { p.setPipeline(k.pipeline); p.setBindGroup(0, k.bind); p.dispatchWorkgroups(k.groups); }
        p.end(); dev.queue.submit([e.finish()]);
      },
      'one kernel (the page)': () => { const e = dev.createCommandEncoder(); gpu.encodeKitRun(e, one); dev.queue.submit([e.finish()]); },
    };
    for (const [name, go] of Object.entries(ways)) {
      for (let i = 0; i < 3; i++) go();
      await dev.queue.onSubmittedWorkDone();
      const t0 = performance.now(), n = 15;
      for (let i = 0; i < n; i++) go();
      await dev.queue.onSubmittedWorkDone();
      const ms = (performance.now() - t0) / n;
      log(`Kit GPU (${kit.map((k) => k.spec.name).join(', ')}), ${name}: ${(((batch / fs) * 1000) / ms).toFixed(2)}× real time`);
    }
    // the whole kit in one kernel: those, plus the kick and three toms on the modal kernel
    const toms = [['Kick', kick, { ...ui, tension: 0, reso: 0.2, port: 0 }], ...[10, 12, 16].map((size) => [`${size}" tom`, tom, { size, tension: 0.45, damp: 0.25, hard: 0.8, reso: 0.1 }])];
    for (const [name, spec, u] of toms) {
      const m = spec.build(u, fs), kk = await gpu.addModalVoice(name, one);
      gpu.loadModal(kk, m, kickRestState(kickLayout(m)));
      kk.block = kickParams(m, kk.lay, batch, kickEvents({ sAt: 0, sV: spec.speed(1) }), { beater: spec.beater(0.6) });
      dev.queue.writeBuffer(kk.params, 0, kk.block);
    }
    await one.building;
    {
      const go = ways['one kernel (the page)'];
      for (let i = 0; i < 3; i++) go();
      await dev.queue.onSubmittedWorkDone();
      const t0 = performance.now(), n = 15;
      for (let i = 0; i < n; i++) go();
      await dev.queue.onSubmittedWorkDone();
      const ms = (performance.now() - t0) / n;
      log(`Whole kit GPU (${kit.map((k) => k.spec.name).concat(toms.map((t) => t[0])).join(', ')}), one kernel: ${(((batch / fs) * 1000) / ms).toFixed(2)}× real time`);
    }
    for (const k of one.slots.slice()) gpu.release(k);
  }
  // the kit on the CPU: drum, cymbal (crash) and hi-hat grids, each in a worker thread of its own (as the page
  // runs them), one after another and all at once
  const ws = threads ? Object.values(INSTRUMENTS).map(() => threads()) : [];
  if (ws.length && ws.every(Boolean)) {
    const rate = 48000, blocks = 750, ask = (w, m) => new Promise((res) => { w.onmessage = (e) => e.data.t === 'bench' && res(e.data.ms); w.postMessage(m); });
    Object.values(INSTRUMENTS).forEach((spec, i) => {
      const u = { ...ui, shape: 'round', wash: 0.6 }, { G, R } = spec.grid.cpu, fs = 48000, grid = buildGrid(spec, G, R, u), K = spec.steps(u, fs, R), w = ws[i];
      const act = spec.rodTarget ? (() => { const z = spec.rodTarget(0); return { z, v: 0, T: z, w: 0 }; })() : null;
      const port = new MessageChannel().port1; w.postMessage({ t: 'init', bytes: wasm, rate, port }, [port]);
      w.postMessage({ t: 'voice', kind: 'grid', inst: spec.id, G, R, ui: { shape: 'round' }, K, fs, frad: 0.05 * R, mk: grid.ix[grid.ix.length >> 1], cfg: 1, act });
      w.postMessage({ t: 'params', P: spec.setParams(u, fs, K, R), K });
      w.postMessage({ t: 'hit', h: { x: G / 2 + 0.3 * R, y: G / 2, w: 1.5, amp: 0.5, durS: 600 } });   // a long press keeps it simulating
    });
    await Promise.all(ws.map((w) => ask(w, { t: 'bench', n: 50 })));   // warm up
    const audioMs = (blocks * 128 * 1000) / rate;
    let one = 0;
    const each = [];
    for (const w of ws) { const ms = await ask(w, { t: 'bench', n: blocks }); one += ms; each.push((audioMs / ms).toFixed(2) + '×'); }
    const t0 = performance.now(); await Promise.all(ws.map((w) => ask(w, { t: 'bench', n: blocks }))); const all = performance.now() - t0;
    const names = Object.values(INSTRUMENTS).map((s) => s.name).join(', ');
    log(`Kit CPU (${names}), one after another (one thread's worth): ${(audioMs / one).toFixed(2)}× real time (each: ${each.join(', ')})`);
    log(`Kit CPU (${names}), a thread each, together: ${(audioMs / all).toFixed(2)}× real time (${navigator.hardwareConcurrency ?? '?'} logical cores)`);
  }
  for (const w of ws) w?.terminate();
  // the kick: modal, CPU only; the slackest batter has the most modes
  for (const fs of [48000, 40000]) {
    const e = new KickEngine(instance), u = { ...ui, tension: 0, reso: 0.2, port: 0 };
    e.setModel(kick.build(u, fs)); e.setBeater(kick.beater(0.5)); e.stroke(kick.speed(1));
    e.run(Math.round(fs * 0.05));
    const t0 = performance.now(), n = Math.round(fs * 0.5); e.run(n);
    log(`Kick CPU at ${fs / 1000} kHz: ${((n / fs) * 1000 / (performance.now() - t0)).toFixed(2)}× real time (${e.count} modes)`);
  }
  // the bass and the guitar: every string plucked (each still ringing), on the CPU and on the GPU
  for (const [name, make] of [['Bass', bassModel], ['Guitar', guitarModel]]) {
    const fs = 48000, e = new StringEngine(instance), m = make({}, fs), S = m.Ns.length;
    e.setModel(m); for (let s = 0; s < S; s++) e.pluck(s, { force: 3 });
    e.run(Math.round(fs * 0.05));
    const t0 = performance.now(), n = Math.round(fs * 0.5); e.run(n);
    log(`${name} CPU at 48 kHz: ${((n / fs) * 1000 / (performance.now() - t0)).toFixed(2)}× real time (${m.M} modes)`);
    if (gpu && !gpu.software) {
      const batch = 2048, gm = make({}, fs), K = await gpu.buildModal(kindFor(gm));
      gpu.loadModal(K, gm, stringRestState(stringLayout(gm)));
      const run = (events) => new Promise((res) => { let ms = null; gpu.dispatchModal(K, batch, events, null, { timing: (w, g) => { ms = g; }, vis: () => res(ms) }); });
      const plucks = gm.Ns.map((_, s) => { const p = stringPluck(gm, s, { force: 3 }); for (const w of p.writes) gpu.writeModal(K, w.name, w.data, w.at); return p.event; });
      await run(plucks);
      const t1 = performance.now(); let g = 0; const k = 10;
      for (let i = 0; i < k; i++) g += (await run([])) ?? NaN;
      const wall = (performance.now() - t1) / k, audio = (batch / fs) * 1000;
      log(`${name} GPU at 48 kHz: wall ${(audio / wall).toFixed(2)}× real time; GPU alone ${(audio / (g / k)).toFixed(2)}× (${gm.M} modes)`);
      gpu.release(K);
    }
  }
  // the kick and toms on the GPU's modal kernel: batches one after another, as a voice runs them
  if (gpu && !gpu.software) {
    const fs = 48000, batch = 2048;
    for (const [name, spec, u] of [['Kick', kick, { ...ui, tension: 0, reso: 0.2, port: 0 }], ['Floor tom', tom, { size: 16, tension: 0.4, damp: 0.25, hard: 0.8, reso: 0.1 }], ['10" tom', tom, { size: 10, tension: 0.5, damp: 0.25, hard: 0.8, reso: 0.1 }]]) {
      const m = spec.build(u, fs), K = await gpu.buildModal();
      gpu.loadModal(K, m, kickRestState(kickLayout(m)));
      const run = (events) => new Promise((res) => { let ms = null; gpu.dispatchModal(K, batch, kickEvents(events), { beater: spec.beater(0.6) }, { timing: (w, g) => { ms = g; }, vis: () => res(ms) }); });
      await run({ sAt: 0, sV: spec.speed(1) });
      const t0 = performance.now(); let g = 0; const n = 10;
      for (let i = 0; i < n; i++) g += (await run({})) ?? NaN;
      const wall = (performance.now() - t0) / n, audio = (batch / fs) * 1000;
      log(`${name} GPU at 48 kHz: wall ${(audio / wall).toFixed(2)}× real time; GPU alone ${(audio / (g / n)).toFixed(2)}× (${m.M} modes, ${m.NC} air modes)`);
      gpu.release(K);
    }
  }

  // the whole kit placed as Auto places it, all of it ringing at once: the plates (crash, ride, hi-hat) in the GPU's
  // kit kernel and the heads (snare, kick, three toms) in a CPU thread each, both running at the same time
  if (gpu && !gpu.software && threads) {
    const fs = 48000, rate = 48000, batch = 800, kitG = gpu.newKit(), dev = gpu.device;
    const plates = [[INSTRUMENTS.cymbal, { size: 17, tension: 0.3, wash: 0.75, damp: 0.3 }], [INSTRUMENTS.cymbal, { size: 21, tension: 0.7, wash: 0.25, damp: 0.25 }], [INSTRUMENTS.hihat, { tension: 0.4, wash: 0.6, damp: 0.3 }]];
    for (const [spec, u0] of plates) {
      const u = { ...ui, shape: 'round', ...u0 }, { G, R } = spec.grid.gpu, grid = buildGrid(spec, G, R, u);
      const K = spec.steps(u, fs, R), P = spec.setParams(u, fs, K, R), k = await gpu.addVoice(spec, grid, kitG);
      gpu.setAiry(airyFor(spec, grid), k);
      const lay = layout(spec), block = new ArrayBuffer(lay.size), ex = makeExcitation();
      ex.mk = grid.ix[grid.ix.length >> 1]; ex.hits = [{ x: G * 0.3, y: G / 2, w: 1.5, amp: 0.5, durS: 8, startS: 0 }];
      if (spec.rodTarget) { const z = spec.rodTarget(0); Object.assign(ex.act, { z, v: 0, T: z, w: 70 }); }
      packParams(spec, lay, ex, P, K, batch, fs, new Float32Array(block), new Uint32Array(block));
      dev.queue.writeBuffer(k.params, 0, block); k.block = block;
    }
    await kitG.building;
    const heads = [['grid', INSTRUMENTS.snare, { tension: 0.55, damp: 0.3, hard: 0.6, snares: 1, wires: 0.5 }],
      ['kick', kick, { tension: 0.4, damp: 0.3, hard: 0.55, reso: 0.2, port: 0 }],
      ...[10, 12, 16].map((size) => ['kick', tom, { size, tension: 0.45, damp: 0.25, hard: 0.8, reso: 0.1 }])];
    const ws = heads.map(() => threads());
    if (ws.every(Boolean)) {
      const ask = (w, m) => new Promise((res) => { w.onmessage = (e) => e.data.t === 'bench' && res(e.data.ms); w.postMessage(m); });
      heads.forEach(([kind, spec, u], i) => {
        const w = ws[i], port = new MessageChannel().port1;
        w.postMessage({ t: 'init', bytes: wasm, rate, port }, [port]);
        if (kind === 'grid') {
          const { G, R } = spec.grid.cpu, grid = buildGrid(spec, G, R, u), K = spec.steps(u, fs, R);
          w.postMessage({ t: 'voice', kind: 'grid', inst: spec.id, G, R, ui: { shape: 'round' }, K, fs, frad: 0.05 * R, mk: grid.ix[grid.ix.length >> 1], cfg: 1, act: null });
          w.postMessage({ t: 'params', P: spec.setParams(u, fs, K, R), K });
          w.postMessage({ t: 'hit', h: { x: G / 2 + 0.3 * R, y: G / 2, w: 1.5, amp: 0.5, durS: 600 } });
        } else {
          const { G, R } = spec.grid.cpu, grid = buildGrid(spec, G, R, { shape: 'round' }), model = spec.build(u, fs), d = spec.display(model, grid);
          const { kept, cav, P, ...plain } = model;
          w.postMessage({ t: 'voice', kind: 'kick', model: plain, beater: spec.beater(u.hard), gain: 1, NN: grid.NN, display: { idx: d.idx, basis: d.basis, ix: grid.ix, scale: 1 } });
          w.postMessage({ t: 'stroke', v: spec.speed(1), hold: spec.hold });   // held on the head: it keeps simulating
        }
      });
      await Promise.all(ws.map((w) => ask(w, { t: 'bench', n: 50 })));
      const blocks = 750, audioMs = (blocks * 128 * 1000) / rate;
      // the GPU kit for as long as the threads take, alongside them
      let gpuRuns = 0, stop = false;
      const gpuLoop = (async () => {
        const t0 = performance.now();
        while (!stop) {
          for (let i = 0; i < 4; i++) { const e = dev.createCommandEncoder(); gpu.encodeKitRun(e, kitG); dev.queue.submit([e.finish()]); }
          await dev.queue.onSubmittedWorkDone(); gpuRuns += 4;
        }
        return performance.now() - t0;
      })();
      const t0 = performance.now();
      const cpuMs = await Promise.all(ws.map((w) => ask(w, { t: 'bench', n: blocks })));
      const cpuWall = performance.now() - t0;
      stop = true;
      const gpuWall = await gpuLoop;
      const gpuX = ((gpuRuns * batch) / fs) * 1000 / gpuWall;
      log(`Whole kit, Auto (plates on the GPU, heads on CPU threads), all ringing: GPU ${gpuX.toFixed(2)}× real time; CPU threads ${(audioMs / cpuWall).toFixed(2)}× together (slowest ${(audioMs / Math.max(...cpuMs)).toFixed(2)}×: ${heads.map((h, i) => `${h[1] === tom ? `${h[2].size}" tom` : h[1].name} ${(audioMs / cpuMs[i]).toFixed(1)}×`).join(', ')})`);
    }
    for (const w of ws) w?.terminate();
    for (const k of kitG.slots.slice()) gpu.release(k);
  }
}
