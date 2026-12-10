/**
 * Browser test harness: runs the same scenario on the GPU kernel and the CPU
 * (WebAssembly) engine and returns both mic recordings. Bundled by conftest.py.
 */
import { INSTRUMENTS } from '../../src/instruments/index.js';
import { buildGrid } from '../../src/engine/grid.js';
import { makeExcitation, addHit, packParams, retime, carriesFor, rampTo } from '../../src/engine/params.js';
import { GpuEngine } from '../../src/core/gpu.js';
import { CpuCore } from '../../src/cpu/core.js';
import { probeOperators, solveModes } from '../../src/modal/modes.js';
import { lambdaBound } from '../../src/modal/bank.js';
import { ModalEngine } from '../../src/modal/engine.js';
import { airyModes } from '../../src/engine/coupling.js';
import { kick as kickSpec } from '../../src/instruments/kick.js';
import { tom as tomSpec } from '../../src/instruments/tom.js';
import { KickEngine } from '../../src/kick/engine.js';
import { kickLayout, kickRestState, kickMoveState, kickEvents } from '../../src/kick/wgsl.js';
import { strikeWeights, micWeights } from '../../src/kick/model.js';
import { bassModel, guitarModel } from '../../src/strings/model.js';
import { StringEngine, stringFret, stringPluck, stringDamp, stringBend } from '../../src/strings/engine.js';
import { kindFor, stringLayout, stringRestState } from '../../src/strings/wgsl.js';
import { Offline } from '../../src/core/offline.js';

let gpu, wasm, wasmModule;
async function setup() {
  gpu ??= await GpuEngine.create();
  wasmModule ??= new WebAssembly.Module(await (await fetch('/dist/kit.wasm')).arrayBuffer());
  wasm ??= new WebAssembly.Instance(wasmModule);
}

/** scenario: {instrument, G, R, ui, batches: [{k, finger?: [x,y], rub?, K? (change the step count first)}], hits: [{x,y,w,amp,durS,startS}], mic (fraction into the cell list)} */
async function runBoth(sc) {
  await setup();
  if (!gpu) throw new Error('no WebGPU');
  const spec = INSTRUMENTS[sc.instrument], grid = buildGrid(spec, sc.G, sc.R, sc.ui);
  const K0 = spec.stepsPerSample.gpu, fs = 48000;
  let ui = sc.ui;
  const Pfor = (K) => spec.setParams(ui, fs, K, sc.R);
  // b.ui: the controls change before this batch; the ramped parameters glide there (on both, the same line)
  const retune = (ex, b, K) => { if (!b.ui) return; const prev = Pfor(K); ui = { ...ui, ...b.ui }; rampTo(ex, spec, Pfor(K), prev, fs); };
  const fresh = () => {
    const ex = makeExcitation(); ex.mk = grid.ix[Math.floor(grid.ix.length * sc.mic)]; ex.frad = 0.05 * sc.R;
    if (sc.act) Object.assign(ex.act, sc.act);
    for (const h of sc.hits) addHit(ex, h, h.startS);
    return ex;
  };
  const steer = (ex, b) => {
    if (b.act) Object.assign(ex.act, b.act);   // hi-hat pedal: new target and rate
    ex.finger = !!b.finger;
    if (b.finger) ex.fpos = b.finger;
    if (b.rub) ex.rub = b.rub;
  };

  const airy = spec.coupling ? airyModes(spec.coupling.kind === 'stretch' ? null : probeOperators(new CpuCore(wasm, spec), spec, grid).L, grid, spec.coupling.airyModes, spec.coupling.kind) : null;
  // GPU
  // sc.subgroups === false: build the kernel without subgroup operations (the path for GPUs/browsers without them)
  const sg = gpu.subgroups; if (sc.subgroups === false) gpu.subgroups = false;
  const k = await gpu.build(spec, grid).finally(() => { gpu.subgroups = sg; }), dev = gpu.device, exG = fresh(), outG = [];
  gpu.setAiry(airy, k);
  let K = K0;
  for (const b of sc.batches) {
    steer(exG, b);
    if (b.K && b.K !== K) { gpu.retime(b.K / K, k); K = b.K; }
    retune(exG, b, K);
    packParams(spec, k.lay, exG, Pfor(K), K, b.k, fs, new Float32Array(k.block), new Uint32Array(k.block));
    gpu.submit(k, k.block);
    const rb = dev.createBuffer({ size: b.k * 4, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
    const enc = dev.createCommandEncoder(); enc.copyBufferToBuffer(k.tape, 0, rb, 0, b.k * 4); dev.queue.submit([enc.finish()]);
    await rb.mapAsync(GPUMapMode.READ); outG.push(...new Float32Array(rb.getMappedRange())); rb.unmap();
  }

  // CPU
  const core = new CpuCore(wasm, spec); core.setup(grid); core.setAiry(airy);
  const exC = fresh(), outC = [];
  K = K0; ui = sc.ui;
  for (const b of sc.batches) {
    steer(exC, b);
    if (b.K && b.K !== K) {
      const st = core.getState(), prev = retime(st.cur, st.prev, b.K / K);
      core.setState({ cur: st.cur, prev, carries: carriesFor(spec, grid, st.cur, prev) }); K = b.K;
    }
    retune(exC, b, K);
    outC.push(...core.run(b.k, Pfor(K), exC, K, fs));
  }

  return { gpu: outG, cpu: outC, cells: grid.ix.length, gpuName: gpu.name, subgroups: gpu.subgroups };
}
window.runBoth = runBoth;

/**
 * Several scenarios as one kit: every GPU voice in the single kit kernel, batch i of each voice in frame
 * i + join (a voice with join > 0 is added mid-run, so the kit is rebuilt and the others' state moved).
 * Each voice must still match its own CPU run.
 */
async function runKit(scs) {
  await setup();
  const fs = 48000;
  const vs = scs.map((sc) => {
    const spec = INSTRUMENTS[sc.instrument], grid = buildGrid(spec, sc.G, sc.R, sc.ui);
    const ex = makeExcitation(); ex.mk = grid.ix[Math.floor(grid.ix.length * sc.mic)]; ex.frad = 0.05 * sc.R;
    if (sc.act) Object.assign(ex.act, sc.act);
    for (const h of sc.hits) addHit(ex, h, h.startS);
    const airy = spec.coupling ? airyModes(spec.coupling.kind === 'stretch' ? null : probeOperators(new CpuCore(wasm, spec), spec, grid).L, grid, spec.coupling.airyModes, spec.coupling.kind) : null;
    return { sc, spec, grid, airy, ex, exC: structuredClone(ex), K: spec.stepsPerSample.gpu, out: [], join: sc.join ?? 0 };
  });
  const steer = (ex, b) => {
    if (b.act) Object.assign(ex.act, b.act);
    ex.finger = !!b.finger;
    if (b.finger) ex.fpos = b.finger;
    if (b.rub) ex.rub = b.rub;
  };
  const join = async (v) => { v.k = await gpu.addVoice(v.spec, v.grid); gpu.setAiry(v.airy, v.k); };
  for (const v of vs) if (!v.join) await join(v);
  const frames = Math.max(...vs.map((v) => v.join + v.sc.batches.length));
  for (let f = 0; f < frames; f++) {
    for (const v of vs) if (v.join === f && f > 0) await join(v);
    await gpu.kit.building;
    const waits = [];
    gpu.beginFrame();
    for (const v of vs) {
      const b = v.sc.batches[f - v.join];
      if (!b || !v.k) continue;
      steer(v.ex, b);
      if (b.K && b.K !== v.K) { gpu.retime(b.K / v.K, v.k); v.K = b.K; }
      const P = v.spec.setParams(v.sc.ui, fs, v.K, v.sc.R);
      waits.push(new Promise((res) => {
        const ok = gpu.dispatch(v.k, b.k, { ex: v.ex, P, K: v.K, fs }, { samples: (s) => { v.out.push(...s); res(); } });
        if (!ok) throw new Error('kit dispatch refused');
      }));
    }
    gpu.endFrame();
    await Promise.all(waits);
  }
  return vs.map((v) => {
    const core = new CpuCore(wasm, v.spec); core.setup(v.grid); core.setAiry(v.airy);
    const out = []; let K = v.spec.stepsPerSample.gpu;
    for (const b of v.sc.batches) {
      steer(v.exC, b);
      if (b.K && b.K !== K) {
        const st = core.getState(), prev = retime(st.cur, st.prev, b.K / K);
        core.setState({ cur: st.cur, prev, carries: carriesFor(v.spec, v.grid, st.cur, prev) }); K = b.K;
      }
      out.push(...core.run(b.k, v.spec.setParams(v.sc.ui, fs, K, v.sc.R), v.exC, K, fs));
    }
    return { gpu: v.out, cpu: out, gpuName: gpu.name };
  });
}
window.runKit = runKit;

/**
 * Modes play a hit for 'pre' samples, then hand over to the grid on the GPU and
 * on the CPU; both must continue identically (checks GPU state and carry layout).
 */
async function runHandover({ G, R, ui, pre, post }) {
  await setup();
  const spec = INSTRUMENTS.cymbal, grid = buildGrid(spec, G, R, ui), K = spec.stepsPerSample.gpu, fs = 48000, P = spec.setParams(ui, fs, K, R);
  const ops = probeOperators(new CpuCore(wasm, spec), spec, grid), modes = solveModes(ops.B, ops.L, grid, { lambdaMax: lambdaBound(spec) });
  const m = new ModalEngine(wasm, spec); m.setModes(modes, grid, ops); m.setParams(P, K, fs);
  const mk = grid.ix[Math.floor(grid.ix.length * 0.3)]; m.setMic(mk);
  const ex = makeExcitation(); ex.mk = mk; addHit(ex, { x: G / 2 + 0.3 * R, y: G / 2 - 0.2 * R, w: 1.2, amp: 0.8, durS: 6 }, 0);
  m.run(pre, ex); ex.samp += pre; ex.hits = [];
  const st = m.toGrid();
  const k = await gpu.build(spec, grid); gpu.writeState(st, k);
  const block = new ArrayBuffer(k.lay.size), exG = { ...ex, hits: [] };
  packParams(spec, k.lay, exG, P, K, post, fs, new Float32Array(block), new Uint32Array(block));
  gpu.submit(k, block);
  const rb = gpu.device.createBuffer({ size: post * 4, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
  const enc = gpu.device.createCommandEncoder(); enc.copyBufferToBuffer(k.tape, 0, rb, 0, post * 4); gpu.device.queue.submit([enc.finish()]);
  await rb.mapAsync(GPUMapMode.READ); const outG = Array.from(new Float32Array(rb.getMappedRange())); rb.unmap();
  const core = new CpuCore(wasm, spec); core.setup(grid); core.setState(st);
  const outC = Array.from(core.run(post, P, { ...ex, hits: [] }, K, fs));
  return { gpu: outG, cpu: outC, modes: modes.count };
}
window.runHandover = runHandover;
window.harnessReady = true;


/** Debug: GPU and CPU states after one batch of k samples of a scenario (no finger). */
async function runStates(sc, k) {
  await setup();
  const spec = INSTRUMENTS[sc.instrument], grid = buildGrid(spec, sc.G, sc.R, sc.ui), K = spec.stepsPerSample.gpu, fs = 48000, P = spec.setParams(sc.ui, fs, K, sc.R);
  const fresh = () => { const ex = makeExcitation(); ex.mk = grid.ix[0]; if (sc.act) Object.assign(ex.act, sc.act); for (const h of sc.hits) addHit(ex, h, h.startS); return ex; };
  const airy = spec.coupling ? airyModes(null, grid, 0, 'stretch') : null;
  const kk = await gpu.build(spec, grid), dev = gpu.device, exG = fresh(); gpu.setAiry(airy, kk);
  packParams(spec, kk.lay, exG, P, K, k, fs, new Float32Array(kk.block), new Uint32Array(kk.block)); gpu.submit(kk, kk.block);
  const rb = dev.createBuffer({ size: grid.NN * 4, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
  const enc = dev.createCommandEncoder(); enc.copyBufferToBuffer(kk.state, 0, rb, 0, grid.NN * 4); dev.queue.submit([enc.finish()]);
  await rb.mapAsync(GPUMapMode.READ); const g = Array.from(new Float32Array(rb.getMappedRange())); rb.unmap();
  const core = new CpuCore(wasm, spec); core.setup(grid); core.setAiry(airy); core.run(k, P, fresh(), K, fs);
  const c = Array.from(core.getState().cur);
  const diffs = []; for (const q of grid.ix) diffs.push([q % sc.G, Math.floor(q / sc.G), g[q], c[q], grid.fields.gap?.[q] ?? 0]);
  diffs.sort((a, b) => Math.abs(b[2] - b[3]) - Math.abs(a[2] - a[3]));
  return diffs.slice(0, 12);
}
window.runStates = runStates;

/**
 * A kick or tom on the GPU's modal kernel (src/kick/wgsl.js) and on the CPU's (KickEngine), batch by batch:
 * sc {inst: 'kick'|'tom', ui, batches: [{k, stroke?: {at, v, hold}, release?: at, retune?: ui}]}.
 * Returns both mics' recordings from each.
 */
async function runModalBoth(sc) {
  await setup();
  const spec = { kick: kickSpec, tom: tomSpec }[sc.inst], fs = 48000;
  let ui = sc.ui, model = spec.build(ui, fs);
  const beater = spec.beater(ui.hard);
  const cpu = new KickEngine(new WebAssembly.Instance(wasmModule));
  cpu.setModel(model); cpu.setBeater(beater);
  const outside = sc.outside ?? { front: 1, top: 0 };
  cpu.setOutside(outside);
  const K = await gpu.buildModal();
  let lay = gpu.loadModal(K, model, kickRestState(kickLayout(model)));
  const out = { gpu: { inside: [], front: [] }, cpu: { inside: [], front: [] }, M: model.M, NC: model.NC };
  let last = null;
  for (const b of sc.batches) {
    if (b.retune) {   // a new model mid-run: both keep the motion of the modes they share
      ui = { ...ui, ...b.retune };
      const m2 = spec.build(ui, fs), lay2 = kickLayout(m2);
      const st = kickMoveState(model, lay, last, m2, lay2);
      model = m2; lay = gpu.loadModal(K, model, st); cpu.setModel(model);
    }
    // the CPU: up to the stroke, the stroke, the rest (as the voice does)
    const ev = {};
    let done = 0;
    const runCpu = (n) => { if (n <= 0) return; const o = cpu.run(n); out.cpu.inside.push(...o.inside); out.cpu.front.push(...o.front); done += n; };
    const marks = [];
    if (b.stroke) {
      ev.sAt = b.stroke.at; ev.sV = b.stroke.v; ev.sHold = b.stroke.hold ?? 0;
      let land = null;
      if (b.stroke.where) {   // [distance from the centre (fraction), angle]: as the page sends a click
        land = { kin: strikeWeights(model, b.stroke.where[0]), top: micWeights(model, b.stroke.where[1]) };
        gpu.setModalKin(K, land.kin, land.top); ev.land = true;
      }
      marks.push([b.stroke.at, () => { if (land) { cpu.setKin(land.kin); if (land.top) cpu.setTop(land.top); } cpu.stroke(b.stroke.v, b.stroke.hold ?? 0); }]);
    }
    if (b.release != null) { ev.rAt = b.release; marks.push([b.release, () => cpu.release()]); }
    marks.sort((x, y) => x[0] - y[0]);
    for (const [at, fn] of marks) { runCpu(at - done); fn(); }
    runCpu(b.k - done);
    await new Promise((res, rej) => {
      const ok = gpu.dispatchModal(K, b.k, kickEvents(ev), { beater, outside }, { samples: (s) => { out.gpu.inside.push(...s.subarray(0, b.k)); out.gpu.front.push(...s.subarray(b.k, 2 * b.k)); }, vis: (v) => { last = v; res(); } });
      if (!ok) rej(new Error('modal dispatch refused'));
    });
  }
  return out;
}
window.runModalBoth = runModalBoth;

/**
 * A kick or tom inside the kit's kernel (beside a grid voice, sc.with: a runKit scenario), against the CPU's
 * KickEngine. sc as runModalBoth; returns the kit's recordings of the modal voice and the CPU's.
 */
async function runModalInKit(sc) {
  await setup();
  const spec = { kick: kickSpec, tom: tomSpec }[sc.inst], fs = 48000, model = spec.build(sc.ui, fs), beater = spec.beater(sc.ui.hard);
  const kit = gpu.kit;
  // a grid voice too, so the kick shares the kernel (and its workgroup memory) with one
  const g = sc.with, gs = INSTRUMENTS[g.instrument], grid = buildGrid(gs, g.G, g.R, g.ui), ex = makeExcitation();
  ex.mk = grid.ix[grid.ix.length >> 1]; for (const h of g.hits) addHit(ex, h, h.startS);
  const gk = await gpu.addVoice(gs, grid);
  const K = await gpu.addModalVoice(sc.inst);
  await kit.building;
  gpu.loadModal(K, model, kickRestState(kickLayout(model)));
  const cpu = new KickEngine(new WebAssembly.Instance(wasmModule));
  cpu.setModel(model); cpu.setBeater(beater);
  const out = { gpu: [], cpu: [], grid: [] };
  for (const b of sc.batches) {
    const ev = b.stroke ? { sAt: b.stroke.at, sV: b.stroke.v, sHold: 0 } : {};
    let done = 0;
    if (b.stroke) { const o = cpu.run(b.stroke.at); out.cpu.push(...o.inside); done = b.stroke.at; cpu.stroke(b.stroke.v, 0); }
    out.cpu.push(...cpu.run(b.k - done).inside);
    const waits = [];
    gpu.beginFrame();
    waits.push(new Promise((res) => { if (!gpu.dispatchModal(K, b.k, kickEvents(ev), { beater }, { samples: (s) => { out.gpu.push(...s.subarray(0, b.k)); }, vis: res })) throw new Error('modal dispatch refused'); }));
    const P = gs.setParams(g.ui, fs, gs.stepsPerSample.gpu, g.R);
    waits.push(new Promise((res) => { if (!gpu.dispatch(gk, b.k, { ex, P, K: gs.stepsPerSample.gpu, fs }, { samples: (s) => { out.grid.push(...s); }, vis: res })) throw new Error('grid dispatch refused'); }));
    gpu.endFrame();
    await Promise.all(waits);
  }
  gpu.release(K); gpu.release(gk);
  return out;
}
window.runModalInKit = runModalInKit;

/**
 * A string instrument (sc.inst: bass, guitar) on the GPU (its own kernel, or in the kit's) and on the CPU
 * (StringEngine), batch by batch: sc { batches: [{ k, ev: [{ kind: 'pluck'|'fret'|'damp', s, at, ...how }] }] }.
 * Returns both pickups' signals.
 */
async function runStringsBoth(sc) {
  await setup();
  const fs = 48000, make = sc.inst === 'guitar' ? guitarModel : bassModel, gm = make({}, fs), cm = make({}, fs);
  const cpu = new StringEngine(new WebAssembly.Instance(wasmModule)); cpu.setModel(cm);
  let K;
  if (sc.inKit) {
    K = await gpu.addModalVoice(sc.inst ?? 'bass', gpu.kit, kindFor(gm));
  } else K = await gpu.buildModal(kindFor(gm));
  gpu.loadModal(K, gm, stringRestState(stringLayout(gm)));
  const out = { gpu: [], cpu: [], M: gm.M };
  for (const b of sc.batches) {
    const events = [];
    for (const e of b.ev ?? []) {
      if (e.kind === 'damp') { cpu.damp(e.s, e.rate, e.at); events.push(stringDamp(e.s, e.rate, e.at)); continue; }
      if (e.kind === 'bend') { cpu.bend(e.s, e.semis, e.vib ?? 0, e.at); events.push(stringBend(gm, e.s, e.semis, e.vib ?? 0, e.at)); continue; }
      const step = e.kind === 'fret' ? stringFret(gm, e.s, e.fret, e.at) : stringPluck(gm, e.s, e, e.at);
      for (const w of step.writes) gpu.writeModal(K, w.name, w.data, w.at);
      events.push(step.event);
      if (e.kind === 'fret') cpu.fret(e.s, e.fret, e.at); else cpu.pluck(e.s, e, e.at);
    }
    out.cpu.push(...cpu.run(b.k).pickup);
    await new Promise((res, rej) => {
      const ok = gpu.dispatchModal(K, b.k, events, null, { samples: (s) => out.gpu.push(...s.subarray(0, b.k)), vis: (v) => { out.vis = Array.from(v.slice(0, 40)); res(); } });
      if (!ok) rej(new Error('modal dispatch refused'));
    });
  }
  return out;
}
window.runStringsBoth = runStringsBoth;

/**
 * The offline renderer (src/core/offline.js) on this page's WebGPU, against the same score on the CPU: per piece,
 * where its sound starts (s) and its RMS, and how many GPU batches came late. Its only use of the browser is the GPU.
 */
async function runOffline(score) {
  await setup();
  if (!gpu) throw new Error('no WebGPU');
  const bytes = await (await fetch('/dist/kit.wasm')).arrayBuffer(), meta = await (await fetch('/dist/wasm-meta.json')).json();
  const out = {};
  for (const backend of ['cpu', 'gpu']) {
    const r = await Offline.create({ wasm: bytes, meta, rate: 48000, gpu: backend === 'gpu' ? gpu : null });
    const res = await r.render({ ...score, backend }, { stems: true });
    const where = Object.fromEntries([...r.session.voices].map(([p, v]) => [p, v.backend]));
    r.close();
    out[backend] = { unders: res.unders, pieces: {} };
    for (const [p, x] of Object.entries(res.stems)) {
      let pk = 0, ss = 0; for (const v of x) { pk = Math.max(pk, Math.abs(v)); ss += v * v; }
      const on = x.findIndex((v) => Math.abs(v) > 0.05 * pk);
      out[backend].pieces[p] = { onset: on / 48000, rms: Math.sqrt(ss / x.length), backend: where[p] };
    }
  }
  return out;
}
window.runOffline = runOffline;
