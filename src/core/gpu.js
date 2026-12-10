import { genWGSL, genRetimeWGSL, WG_BINDINGS, reductionFloats } from '../engine/wgsl.js';
import { splitCounts, splitFloats } from '../engine/wgsl-split.js';
import { kitFromTemplates, retimeFromTemplate, STORAGE } from '../engine/wgsl-kit.js';
import { VK_EPS } from '../engine/coupling.js';
import { layout, packParams } from '../engine/params.js';
import { DRUM2_KIND } from '../kick/wgsl.js';

export const TAPE_CAPACITY = 4096; // most audio samples one dispatch can produce
const MAX_IN_FLIGHT = 3;
const MAX_FRAME_JOBS = 16;          // batches one frame can carry with their own GPU timings

export const isSoftwareRenderer = (name) => /swiftshader|llvmpipe|software|basic render|microsoft basic/i.test(name || '');

/**
 * WebGPU backend: compiles each voice's generated kernel and runs them once per animation frame, reading back
 * the mic samples and the grid. Between beginFrame() and endFrame() every voice's batch goes into one command
 * buffer and one submit (a pass each, so each still gets its own GPU timing).
 */
export class GpuEngine {
  /** api: a WebGPU entry point (navigator.gpu in a browser; headless, Dawn's: src/core/node-gpu.js). */
  static async create(api = globalThis.navigator?.gpu) {
    try {
      if (!api) return null;
      const adapter = await api.requestAdapter({ powerPreference: 'high-performance' });
      if (!adapter) return null;
      const engine = new GpuEngine();
      // held as long as the engine: Dawn for Node frees its instance with this object, under a device still in use
      engine.api = api;
      return await engine.init(adapter);
    } catch (e) {
      console.warn('WebGPU unavailable', e);
      return null;
    }
  }

  async init(adapter) {
    const info = adapter.info || {};
    this.name = info.description || [info.vendor, info.architecture].filter(Boolean).join(' ') || 'unnamed GPU';
    this.software = !!info.isFallbackAdapter || isSoftwareRenderer(this.name);
    const L = adapter.limits;
    this.workgroupBytes = Math.min(L.maxComputeWorkgroupStorageSize, 32768);
    this.WG = L.maxComputeInvocationsPerWorkgroup >= 1024 && L.maxComputeWorkgroupSizeX >= 1024 ? 1024 : 256;
    const requiredLimits = { maxComputeWorkgroupStorageSize: this.workgroupBytes };
    if (this.WG === 1024) Object.assign(requiredLimits, { maxComputeInvocationsPerWorkgroup: 1024, maxComputeWorkgroupSizeX: 1024 });
    this.timestamps = adapter.features.has('timestamp-query');
    this.subgroups = adapter.features.has('subgroups');
    const requiredFeatures = [...(this.timestamps ? ['timestamp-query'] : []), ...(this.subgroups ? ['subgroups'] : [])];
    this.device = await adapter.requestDevice({ requiredLimits, requiredFeatures });
    this.lost = this.device.lost;
    if (this.timestamps) {
      this.querySet = this.device.createQuerySet({ type: 'timestamp', count: 2 * MAX_FRAME_JOBS });
      this.queryBuf = this.device.createBuffer({ size: 16 * MAX_FRAME_JOBS, usage: GPUBufferUsage.QUERY_RESOLVE | GPUBufferUsage.COPY_SRC });
    }
    const S = GPUShaderStage.COMPUTE;
    this.bindLayout = this.device.createBindGroupLayout({
      entries: WG_BINDINGS.map((type, binding) => ({ binding, visibility: S, buffer: { type } })),
    });
    this.pipeLayout = this.device.createPipelineLayout({ bindGroupLayouts: [this.bindLayout] });
    this.kit = this.newKit();   // the page's kit (the benchmark makes its own)
    return this;
  }

  /** Largest grid side whose kernel fits in workgroup memory (two grids, or one plus reduction space for coupled instruments). */
  maxGrid(spec) {
    const floats = this.workgroupBytes / 4;
    if (spec?.contact) {   // two plates, one workgroup each: each holds a (G/2)^2 window
      let G = 4; while (G + 4 <= 160 && splitFloats(G + 4, this.wgFor(spec)) <= floats) G += 4;
      return G;
    }
    const NN = spec?.coupling ? floats - reductionFloats(spec, this.wgFor(spec)) : floats / 2;
    return Math.min(64, Math.floor(Math.sqrt(NN) / 4) * 4);
  }

  /**
   * Threads per workgroup for an instrument. Coupled kernels (the cymbal crash) run
   * fastest at 512 on an RTX 2080 Ti (4.30 vs 4.57 us/step at 1024, 5.28 at 256):
   * fewer threads make the per-step sum cheaper.
   */
  wgFor(spec) { return spec.coupling ? Math.min(512, this.WG) : this.WG; }

  /** Compile and allocate a kernel for this instrument and grid (genWGSL picks which kind). VAR is for benchmarks only. */
  async build(spec, grid, VAR = 0, WG = this.wgFor(spec)) {
    const dev = this.device, U = GPUBufferUsage, NN = grid.NN, NI = grid.ix.length;
    const split = !!spec.contact;   // two plates, one workgroup each (wgsl-split.js): two groups and the exchange buffer
    const module = dev.createShaderModule({ code: genWGSL(spec, grid, WG, { subgroups: this.subgroups }) });
    const info = await module.getCompilationInfo();
    const errors = info.messages.filter((m) => m.type === 'error');
    if (errors.length) throw new Error(`${spec.name} GPU kernel failed to compile: ${errors.map((m) => m.message).join('; ')}`);
    const pipeline = await dev.createComputePipelineAsync({ layout: this.pipeLayout, compute: { module, entryPoint: 'main', constants: { VAR } } });
    const buf = (size, usage) => dev.createBuffer({ size: Math.max(16, size), usage });
    const lay = layout(spec);
    const k = {
      spec, grid, lay, pipeline, NN,
      params: buf(lay.size, U.UNIFORM | U.COPY_DST),
      state: buf(NN * 12 + 32, U.STORAGE | U.COPY_SRC | U.COPY_DST),   // [u | u_prev | energy | coupling r, stress-mode count (per plate)]
      fields: buf(spec.fields.length * NN * 4, U.STORAGE | U.COPY_DST),
      tape: buf(TAPE_CAPACITY * 4, U.STORAGE | U.COPY_SRC),
      index: buf(NI * 4, U.STORAGE | U.COPY_DST),
      carries: buf(spec.carries.length * NI * 4, U.STORAGE | U.COPY_DST),
      psi: buf(!spec.coupling ? 16 : spec.coupling.kind === 'stretch' ? NN * 4 : (spec.coupling.airyModes + 2) * NI * 4, U.STORAGE | U.COPY_DST),
      cp: buf(spec.coupling ? 3 * NN * 4 : 16, U.STORAGE),
      na: 0, split, groups: split ? 2 : 1,
      order: split ? splitCounts(grid).order : grid.ix,     // inside cells in the order the kernel (and the carries) use
      xb: buf(split ? (4 + 4 * NN) * 4 : 16, U.STORAGE | U.COPY_DST),
      block: new ArrayBuffer(lay.size), inFlight: 0, pool: [], seq: 0, next: 0, pending: new Map(), lastDone: 0,
    };
    // where each array lives: its own buffer here (in the kit, a region of a shared one)
    k.at = { st: [k.state, 0], fld: [k.fields, 0], tape: [k.tape, 0], ix: [k.index, 0], cr: [k.carries, 0], psi: [k.psi, 0], cp: [k.cp, 0], xb: [k.xb, 0] };
    this.initData(k);
    k.bind = dev.createBindGroup({
      layout: this.bindLayout,
      entries: [k.params, k.state, k.fields, k.tape, k.index, k.carries, k.psi, k.cp, k.xb].map((buffer, binding) => ({ binding, resource: { buffer } })),
    });
    // the step-length change pass (see retime)
    k.rtParams = buf(16, U.UNIFORM | U.COPY_DST);
    k.rtPipeline = await dev.createComputePipelineAsync({ layout: 'auto', compute: { module: dev.createShaderModule({ code: genRetimeWGSL(spec, grid) }), entryPoint: 'main' } });
    k.rtBind = dev.createBindGroup({
      layout: k.rtPipeline.getBindGroupLayout(0),
      entries: [k.rtParams, k.state, k.index, k.carries].map((buffer, binding) => ({ binding, resource: { buffer } })),
    });
    return k;
  }

  /** Write data into one of a kernel's arrays (name as in its regions: st, fld, tape, ix, cr, psi, cp, xb). */
  put(k, name, byteOffset, data) { const [buf, off] = k.at[name]; this.device.queue.writeBuffer(buf, off + byteOffset, data); }
  /** A new kernel's constant data: fields and inside-cell list; the coupling's r. */
  initData(k) {
    const { spec, grid, NN } = k;
    if (spec.fields.length) {
      const f = new Float32Array(spec.fields.length * NN);
      spec.fields.forEach((n, i) => f.set(grid.fields[n], i * NN));
      this.put(k, 'fld', 0, f);
    }
    this.put(k, 'ix', 0, k.order);
    this.writeCoupling(k, Math.sqrt(2 * VK_EPS));
  }

  /** A kernel no longer wanted (its voice was rebuilt or removed): results still in flight are dropped. */
  release(k) {
    if (!k || k.dropped) return;
    k.dropped = true;
    if (k.kit) { k.kit.slots = k.kit.slots.filter((x) => x !== k); this.rebuildKit(k.kit); }
  }

  /** Stress modes for the plate coupling (airyModes() output, scaled); null turns it off. */
  setAiry(airy, k) {
    if (!k?.spec.coupling) return;
    if (k.spec.coupling.kind === 'stretch') {        // no stress modes: the table holds the inside-cell mask
      const mask = new Float32Array(k.NN); for (const c of k.grid.ix) mask[c] = 1;
      this.put(k, 'psi', 0, mask); k.na = 1;
      this.writeCoupling(k, Math.sqrt(2 * VK_EPS));
      return;
    }
    k.na = airy ? airy.na : 0;
    if (airy) this.put(k, 'psi', 0, airy.psi);
    this.writeCoupling(k, Math.sqrt(2 * VK_EPS));
  }
  /** The coupling's SAV variable r (consistent with the displacement) and the stress-mode count. */
  writeCoupling(k, r, vk = -1, q2 = 0) {
    const v = new Float32Array([r, k.na, vk, q2]);
    for (let p = 0; p < k.groups; p++) this.put(k, 'st', k.NN * 12 + 16 * p, v);
  }
  /** Encode one batch: split kernels start with the exchange's barrier counter at zero. */
  encodeRun(enc, k, timestamps) {
    if (k.split) enc.clearBuffer(k.xb, 0, 16);
    const pass = enc.beginComputePass(timestamps);
    pass.setPipeline(k.pipeline); pass.setBindGroup(0, k.bind); pass.dispatchWorkgroups(k.groups); pass.end();
  }

  clear(k) {
    if (!k) return;
    this.put(k, 'st', 0, new Float32Array(k.NN * 3));
    this.writeCoupling(k, Math.sqrt(2 * VK_EPS));
    this.put(k, 'cr', 0, new Float32Array(Math.max(4, k.spec.carries.length * k.grid.ix.length)));
  }

  /** Load a state (from the modal engine): displacement, previous step, carried values by name, glow. */
  writeState({ cur, prev, carries = {}, e, r = Math.sqrt(2 * VK_EPS), vk = -1 }, k) {
    if (!k) return;
    this.writeCoupling(k, r, vk);   // vk: the strength r was computed for (else the kernel recomputes r)
    const NN = k.NN, ix = k.order, NI = ix.length, st = new Float32Array(3 * NN);
    st.set(cur, 0); st.set(prev, NN); if (e) st.set(e, 2 * NN);
    this.put(k, 'st', 0, st);
    const cr = new Float32Array(Math.max(4, k.spec.carries.length * NI));
    k.spec.carries.forEach((c, ci) => { const g = carries[c]; if (g) for (let n = 0; n < NI; n++) cr[ci * NI + n] = g[ix[n]]; });
    this.put(k, 'cr', 0, cr);
  }

  /**
   * The step length changes (ratio = old step / new step, e.g. new K / old K):
   * keep the grid's motion. Queued like a batch, so it lands exactly between the
   * batches submitted before and after it; nothing waits.
   */
  retime(ratio, k) {
    if (!k || ratio === 1) return;
    const dev = this.device;
    dev.queue.writeBuffer(k.rtParams, 0, new Float32Array([ratio, 0, 0, 0]));
    const enc = dev.createCommandEncoder(), pass = enc.beginComputePass();
    pass.setPipeline(k.rtPipeline); pass.setBindGroup(0, k.rtBind); pass.dispatchWorkgroups(Math.ceil(k.grid.ix.length / 64)); pass.end();
    dev.queue.submit([enc.finish()]);
  }

  /** Run one batch synchronously in submission order with the given block; used by the benchmark. */
  submit(k, block) {
    this.device.queue.writeBuffer(k.params, 0, block);
    const enc = this.device.createCommandEncoder();
    this.encodeRun(enc, k);
    this.device.queue.submit([enc.finish()]);
  }

  /** Run one batch and return the kernel's own GPU time in ms (timestamp queries), or null without them. */
  async timedSubmit(k, block) {
    if (!this.timestamps) { this.submit(k, block); return null; }
    const dev = this.device;
    dev.queue.writeBuffer(k.params, 0, block);
    const rb = dev.createBuffer({ size: 16, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
    const enc = dev.createCommandEncoder();
    this.encodeRun(enc, k, { timestampWrites: { querySet: this.querySet, beginningOfPassWriteIndex: 0, endOfPassWriteIndex: 1 } });
    enc.resolveQuerySet(this.querySet, 0, 2, this.queryBuf, 0); enc.copyBufferToBuffer(this.queryBuf, 0, rb, 0, 16);
    dev.queue.submit([enc.finish()]);
    await rb.mapAsync(GPUMapMode.READ);
    const t = new BigUint64Array(rb.getMappedRange()), ms = Number(t[1] - t[0]) / 1e6;
    rb.unmap(); rb.destroy();
    return ms;
  }

  /* ------------------------------ the kit ------------------------------ */

  /**
   * A voice's kernel as part of the kit: every kit voice runs in one dispatch (wgsl-kit.js), side by side.
   * Its arrays are regions of four shared buffers; adding or removing a voice rebuilds the kit's kernel and
   * moves every other voice's state to its new place, keeping the motion.
   */
  newKit() { return { slots: [], ready: true }; }

  async addVoice(spec, grid, kit = this.kit) {
    const dev = this.device, U = GPUBufferUsage, NN = grid.NN, NI = grid.ix.length, lay = layout(spec), split = !!spec.contact;
    const words = {   // each array's size in 4-byte words (at least 4: clear() writes 4)
      st: NN * 3 + 8, tape: TAPE_CAPACITY, cr: spec.carries.length * NI, cp: spec.coupling ? 3 * NN : 0,
      fld: spec.fields.length * NN, psi: !spec.coupling ? 0 : spec.coupling.kind === 'stretch' ? NN : (spec.coupling.airyModes + 2) * NI,
      ix: NI, xb: split ? 4 + 4 * NN : 0,
    };
    for (const n in words) words[n] = Math.max(4, Math.ceil(words[n] / 4) * 4);
    const k = {
      kit, spec, grid, lay, NN, words, na: 0, split, groups: split ? 2 : 1,
      order: split ? splitCounts(grid).order : grid.ix,
      params: dev.createBuffer({ size: lay.size, usage: U.UNIFORM | U.COPY_DST }), rtParams: dev.createBuffer({ size: 16, usage: U.UNIFORM | U.COPY_DST }),
      block: new ArrayBuffer(lay.size), inFlight: 0, pool: [], seq: 0, next: 0, pending: new Map(), lastDone: 0,
    };
    kit.slots.push(k);
    await this.rebuildKit(kit);
    if (k.dropped) return k;
    this.initData(k);
    return k;
  }

  /** Rebuild the kit's kernel for its current voices (queued: one rebuild at a time). */
  rebuildKit(kit) {
    kit.ready = false;
    kit.building = (kit.building ?? Promise.resolve()).then(() => this.buildKit(kit)).catch((e) => { console.warn('kit build failed', e); throw e; });
    return kit.building;
  }

  async buildKit(kit) {
    // two-plate voices first: their two workgroups wait for each other every step, so they must be running at
    // the same time, and GPUs start workgroups roughly in order (a software GPU may run only a few at once)
    const dev = this.device, U = GPUBufferUsage, slots = kit.slots.slice().sort((a, b) => b.groups - a.groups);
    if (!slots.length) { kit.ready = true; return; }
    // lay the regions out in the four shared buffers
    const ARENA = STORAGE, size = { rw: 0, ro: 0, rou: 0, xba: 0 };
    const bases = slots.map((k) => { const b = {}; for (const n in k.words) { b[n] = size[ARENA[n]]; size[ARENA[n]] += k.words[n]; } return b; });
    const WG = Math.min(512, this.WG);
    const { code, groups } = kitFromTemplates(slots.map((k, i) => (k.modal ? { modal: true, kind: k.kind, name: k.name, bases: bases[i], groups: 1 }
      : { spec: k.spec, grid: k.grid, bases: bases[i], groups: k.groups })), WG, { subgroups: this.subgroups });
    const module = dev.createShaderModule({ code });
    const errors = (await module.getCompilationInfo()).messages.filter((m) => m.type === 'error');
    if (errors.length) {
      const lines = code.split('\n');
      throw new Error(`The kit's GPU kernel failed to compile: ${errors.map((m) => `line ${m.lineNum}: ${m.message} [${lines[m.lineNum - 1]?.trim()}]`).join('; ')}`);
    }
    const S = GPUShaderStage.COMPUTE, n = slots.length;
    const layoutK = dev.createBindGroupLayout({ entries: [
      ...slots.map((_k, i) => ({ binding: i, visibility: S, buffer: { type: 'uniform' } })),
      { binding: n, visibility: S, buffer: { type: 'storage' } }, { binding: n + 1, visibility: S, buffer: { type: 'read-only-storage' } },
      { binding: n + 2, visibility: S, buffer: { type: 'read-only-storage' } }, { binding: n + 3, visibility: S, buffer: { type: 'storage' } }] });
    const pipeline = await dev.createComputePipelineAsync({ layout: dev.createPipelineLayout({ bindGroupLayouts: [layoutK] }), compute: { module, entryPoint: 'main' } });
    const arena = {};
    for (const a in size) arena[a] = dev.createBuffer({ size: Math.max(16, size[a] * 4), usage: U.STORAGE | U.COPY_SRC | U.COPY_DST });
    // the voices already playing keep their state, fields and modes: copy their regions across
    const enc = dev.createCommandEncoder();
    slots.forEach((k, i) => {
      if (!k.at) return;
      for (const nm in k.words) enc.copyBufferToBuffer(k.at[nm][0], k.at[nm][1], arena[ARENA[nm]], bases[i][nm] * 4, k.words[nm] * 4);
    });
    dev.queue.submit([enc.finish()]);
    const old = kit.arena;
    slots.forEach((k, i) => {
      k.bases = bases[i];
      k.at = Object.fromEntries(Object.keys(k.words).map((nm) => [nm, [arena[ARENA[nm]], bases[i][nm] * 4]]));
      if (k.modal) return;
      // the step-length change pass, on the shared buffers
      k.rtPipeline = dev.createComputePipeline({ layout: 'auto', compute: { module: dev.createShaderModule({ code: retimeFromTemplate(k.spec, k.grid, bases[i]) }), entryPoint: 'main' } });
      k.rtBind = dev.createBindGroup({ layout: k.rtPipeline.getBindGroupLayout(0), entries: [k.rtParams, arena.rw, arena.rou].map((buffer, binding) => ({ binding, resource: { buffer } })) });
    });
    Object.assign(kit, {
      arena, pipeline, groups, n,
      bind: dev.createBindGroup({ layout: layoutK, entries: [...slots.map((k) => k.params), arena.rw, arena.ro, arena.rou, arena.xba].map((buffer, binding) => ({ binding, resource: { buffer } })) }),
      order: slots, ready: true,
    });
    if (old) dev.queue.onSubmittedWorkDone().then(() => { for (const b of Object.values(old)) b.destroy(); });
  }

  /** The kit's dispatch for this frame: voices without a batch run 0 steps (their last parameters, steps = 0). */
  encodeKit(f) {
    const jobs = f.jobs.filter((j) => j.K.kit === this.kit);
    if (!jobs.length) return;
    const busy = new Set(jobs.map((j) => j.K));
    for (const k of this.kit.order) {
      if (busy.has(k)) continue;
      const u32 = new Uint32Array(k.block); u32[k.modal ? k.kind.nWord : k.lay.off.steps] = 0;   // no steps (a kick: n = 0)
      this.device.queue.writeBuffer(k.params, 0, k.block);
    }
    const q = jobs[0].q;
    this.encodeKitRun(f.enc, this.kit, q != null ? { timestampWrites: { querySet: this.querySet, beginningOfPassWriteIndex: 2 * q, endOfPassWriteIndex: 2 * q + 1 } } : undefined);
  }

  /** One run of a kit (each voice with the parameter block last written for it). */
  encodeKitRun(enc, kit, passDesc) {
    for (const k of kit.order) if (k.split) enc.clearBuffer(kit.arena.xba, k.bases.xb * 4, 16);
    const pass = enc.beginComputePass(passDesc);
    pass.setPipeline(kit.pipeline); pass.setBindGroup(0, kit.bind); pass.dispatchWorkgroups(kit.groups); pass.end();
  }

  /* ------------------------ modal assemblies (kick, toms, bass) ------------------------ */

  /**
   * A modal kernel: an assembly (src/parts) of some kind (DRUM2_KIND, BASS_KIND, GUITAR_KIND: its kernel, its layout, its
   * batches' parameters), in one workgroup. Its own dispatch in the frame (beside the kit's). loadModal() gives
   * it a model and a state; dispatchModal() runs a batch like dispatch() does.
   */
  async buildModal(kind = DRUM2_KIND) {
    const dev = this.device;
    this.modalPipes ??= {};
    if (!this.modalPipes[kind.name]) {
      const code = kind.wgsl({ subgroups: this.subgroups, WG: this.WG }), module = dev.createShaderModule({ code });
      const errors = (await module.getCompilationInfo()).messages.filter((m) => m.type === 'error');
      if (errors.length) { const lines = code.split('\n'); throw new Error(`The ${kind.name}'s GPU kernel failed to compile: ${errors.map((m) => `line ${m.lineNum}: ${m.message} [${lines[m.lineNum - 1]?.trim()}]`).join('; ')}`); }
      this.modalPipes[kind.name] = await dev.createComputePipelineAsync({ layout: 'auto', compute: { module, entryPoint: 'main' } });
    }
    return { modal: true, kind, NN: 0, inFlight: 0, pool: [], seq: 0, next: 0, pending: new Map(), lastDone: 0, groups: 1,
      params: dev.createBuffer({ size: kind.words * 4, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST }) };
  }
  /** A modal voice as part of the kit: its kernel among the kit's workgroups, its data in the shared buffers. */
  async addModalVoice(name, kit = this.kit, kind = DRUM2_KIND) {
    const dev = this.device, cap = kind.capacity;
    const k = { kit, modal: true, kind, name, groups: 1, words: { st: cap.st, tape: kind.tapes * TAPE_CAPACITY, md: cap.md, ix: cap.ix },
      NN: cap.read / 3, params: dev.createBuffer({ size: kind.words * 4, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST }),
      block: new ArrayBuffer(kind.words * 4), inFlight: 0, pool: [], seq: 0, next: 0, pending: new Map(), lastDone: 0 };
    kit.slots.push(k);
    await this.rebuildKit(kit);
    return k;
  }
  /** Give a modal kernel its model and state (Float32Array, its layout's stateWords long); replaces its buffers. */
  loadModal(K, model, state) {
    const lay = K.kind.layout(model);
    if (K.kit) {   // a kit slot: write into its regions (sized for any kick or tom)
      this.put(K, 'md', 0, lay.floats); this.put(K, 'ix', 0, lay.indices); this.put(K, 'st', 0, state);
      K.model = model; K.lay = lay; K.st = true;
      return lay;
    }
    const dev = this.device, U = GPUBufferUsage;
    const old = [K.st, K.md, K.ix, K.tape, ...K.pool.flatMap((rb) => [rb.state, rb.tape, rb.time])].filter(Boolean);
    if (old.length) dev.queue.onSubmittedWorkDone().then(() => { for (const b of old) b.destroy(); });
    const mk = (data, usage) => { const b = dev.createBuffer({ size: data.byteLength, usage: usage | U.COPY_DST }); dev.queue.writeBuffer(b, 0, data); return b; };
    K.md = mk(lay.floats, U.STORAGE); K.ix = mk(lay.indices, U.STORAGE);
    K.st = mk(state, U.STORAGE | U.COPY_SRC);
    K.tape = dev.createBuffer({ size: TAPE_CAPACITY * 4 * K.kind.tapes, usage: U.STORAGE | U.COPY_SRC });
    K.bind = dev.createBindGroup({ layout: this.modalPipes[K.kind.name].getBindGroupLayout(0), entries: [K.params, K.st, K.md, K.ix, K.tape].map((buffer, binding) => ({ binding, resource: { buffer } })) });
    K.pipeline = this.modalPipes[K.kind.name]; K.model = model; K.lay = lay;
    K.NN = K.kind.capacity.read / 3;   // the read-back copies 3 NN words: the state that changes
    K.at = { tape: [K.tape, 0], st: [K.st, 0] };
    K.pool = [];                   // read-back buffers sized for this model
    return lay;
  }
  /** Where a modal kernel's strokes land from its next batch: the batter modes' weights (strikeWeights). */
  setModalKin(K, w, top) {
    if (!K?.lay || w.length !== K.model.M) return;
    // the next stroke's landing (the kernel switches to it at that stroke's sample: pass land: true with it)
    const put = (off, v) => (K.kit ? this.put(K, 'st', off * 4, v) : this.device.queue.writeBuffer(K.st, off * 4, v));
    put(K.lay.off.okinN, w);
    if (top?.length === w.length) put(K.lay.off.otopN, top);   // the close mic, turned with the stroke
  }
  /** Write a modal kernel's state array (by name, from word `at` within it): the next tables a bass string takes. */
  writeModal(K, name, data, at = 0) {
    if (!K?.lay) return;
    const off = (K.lay.off[name] + at) * 4;
    if (K.kit) this.put(K, 'st', off, data); else this.device.queue.writeBuffer(K.st, off, data);
  }
  /** One batch of a modal kernel: k samples (each of its outputs), what the batch needs (its kind's params()). */
  dispatchModal(K, k, a, b, on) {
    if (!K?.st || K.dropped || K.inFlight >= MAX_IN_FLIGHT) return false;
    const own = !this.frame;
    if (own) this.beginFrame();
    if (K.kit && (K.kit !== this.kit || !K.kit.ready || this.frame?.jobs.some((j) => j.K === K))) { if (own) this.endFrame(); return false; }
    const dev = this.device, f = this.frame;
    K.block = K.kind.params(K, k, a, b);
    dev.queue.writeBuffer(K.params, 0, K.block);
    let rb = K.pool.find((b) => !b.busy);
    if (!rb) {
      const R = GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST;
      rb = { tape: dev.createBuffer({ size: TAPE_CAPACITY * 4 * K.kind.tapes, usage: R }), state: dev.createBuffer({ size: K.NN * 12, usage: R }),
        time: this.timestamps ? dev.createBuffer({ size: 16, usage: R }) : null };
      K.pool.push(rb);
    }
    const timedSoFar = new Set(f.jobs.filter((j) => j.q != null).map((j) => j.q)).size;
    let q = null;
    if (rb.time && K.kit) q = f.kitQ ??= timedSoFar < MAX_FRAME_JOBS ? timedSoFar : null;
    else if (rb.time && timedSoFar < MAX_FRAME_JOBS) q = timedSoFar;
    if (!K.kit) this.encodeRun(f.enc, K, q != null ? { timestampWrites: { querySet: this.querySet, beginningOfPassWriteIndex: 2 * q, endOfPassWriteIndex: 2 * q + 1 } } : undefined);
    K.inFlight++; rb.busy = true;
    f.jobs.push({ K, k, rb, q, on, fs: K.model.fs, seq: K.seq++, tapeWords: K.kind.tapes * k });
    if (own) this.endFrame();
    return true;
  }

  /** Collect the batches dispatched until endFrame() into one command buffer. */
  beginFrame() { this.frame = { enc: this.device.createCommandEncoder(), jobs: [] }; }
  /** Submit the frame's batches together, then read each back. */
  endFrame() {
    const f = this.frame; this.frame = null;
    if (!f?.jobs.length) return;
    this.encodeKit(f);
    const timed = f.jobs.filter((j) => j.q != null), nq = new Set(timed.map((j) => j.q)).size;
    if (timed.length) {
      f.enc.resolveQuerySet(this.querySet, 0, 2 * nq, this.queryBuf, 0);
      for (const j of timed) f.enc.copyBufferToBuffer(this.queryBuf, 16 * j.q, j.rb.time, 0, 16);
    }
    for (const j of f.jobs) {
      const [tb, to] = j.K.at.tape, [sb, so] = j.K.at.st;
      f.enc.copyBufferToBuffer(tb, to, j.rb.tape, 0, (j.tapeWords ?? j.k) * 4);
      f.enc.copyBufferToBuffer(sb, so, j.rb.state, 0, j.K.NN * 12);
    }
    this.device.queue.submit([f.enc.finish()]);
    const t0 = performance.now();
    for (const j of f.jobs) this.readBack(j, t0);
  }

  /**
   * Simulate k audio samples on kernel K (run: ex, P, K, fs). Results arrive in submission order through
   * on.samples(Float32Array), on.vis({u, e}) and on.timing(wallMs, gpuMs|null): wallMs is the whole frame's
   * time on the GPU (every voice's), gpuMs this batch's own. Returns false (and does nothing) when too many
   * batches are already in flight. Outside beginFrame()/endFrame() it is a frame of its own.
   */
  dispatch(K, k, run, on) {
    if (!K || K.dropped || K.inFlight >= MAX_IN_FLIGHT) return false;
    if (K.kit && (K.kit !== this.kit || !K.kit.ready || this.frame?.jobs.some((j) => j.K === K))) return false;   // one batch per kit voice per frame
    const own = !this.frame;
    if (own) this.beginFrame();
    const dev = this.device, NN = K.NN, f = this.frame;
    packParams(K.spec, K.lay, run.ex, run.P, run.K, k, run.fs, new Float32Array(K.block), new Uint32Array(K.block));
    dev.queue.writeBuffer(K.params, 0, K.block);   // lands before the submit: queue writes go first

    let rb = K.pool.find((b) => !b.busy);
    if (!rb) {
      const R = GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST;
      rb = { tape: dev.createBuffer({ size: TAPE_CAPACITY * 4, usage: R }), state: dev.createBuffer({ size: NN * 12, usage: R }),
        time: this.timestamps ? dev.createBuffer({ size: 16, usage: R }) : null };
      K.pool.push(rb);
    }
    // the kit's voices share one dispatch and one timing (encoded at endFrame); others get a pass and a timing each
    const timedSoFar = new Set(f.jobs.filter((j) => j.q != null).map((j) => j.q)).size;
    let q = null;
    if (rb.time && K.kit) q = f.kitQ ??= timedSoFar < MAX_FRAME_JOBS ? timedSoFar : null;
    else if (rb.time && timedSoFar < MAX_FRAME_JOBS) q = timedSoFar;
    if (!K.kit) this.encodeRun(f.enc, K, q != null ? { timestampWrites: { querySet: this.querySet, beginningOfPassWriteIndex: 2 * q, endOfPassWriteIndex: 2 * q + 1 } } : undefined);
    K.inFlight++; rb.busy = true;
    f.jobs.push({ K, k, rb, q, on, fs: run.fs, seq: K.seq++ });
    if (own) this.endFrame();
    return true;
  }

  /** Resolves once every batch submitted so far has been read back and delivered (the offline renderer waits). */
  async settle() { while (this.reading?.size) await Promise.all([...this.reading]); }

  readBack({ K, k, rb, q, on, fs, seq, tapeWords = k }, t0) {
    const maps = [rb.tape.mapAsync(GPUMapMode.READ, 0, tapeWords * 4), rb.state.mapAsync(GPUMapMode.READ)];
    if (q != null) maps.push(rb.time.mapAsync(GPUMapMode.READ));
    const NN = K.NN;
    const p = Promise.all(maps).then(() => {
      const samples = new Float32Array(rb.tape.getMappedRange(0, tapeWords * 4)).slice();
      const sv = new Float32Array(rb.state.getMappedRange());
      const vis = K.modal ? sv.slice() : { u: sv.slice(0, NN), prev: sv.slice(NN, 2 * NN), e: sv.slice(2 * NN, 3 * NN) };
      let gpuMs = null;
      if (q != null) { const t = new BigUint64Array(rb.time.getMappedRange()); gpuMs = Number(t[1] - t[0]) / 1e6; rb.time.unmap(); }
      rb.tape.unmap(); rb.state.unmap(); rb.busy = false; K.inFlight--;
      const now = performance.now(), wall = now - Math.max(t0, K.lastDone); K.lastDone = now;
      if (K.dropped) return;                             // its voice was rebuilt or removed meanwhile
      on.timing?.(wall, gpuMs, (k / fs) * 1000);
      K.pending.set(seq, { samples, vis });
      while (K.pending.has(K.next)) {                      // deliver in submission order
        const it = K.pending.get(K.next); K.pending.delete(K.next); K.next++;
        on.samples?.(it.samples); on.vis?.(it.vis);
      }
    }).catch((e) => { K.inFlight--; rb.busy = false; console.warn('GPU readback failed', e); });
    (this.reading ??= new Set()).add(p);
    p.finally(() => this.reading.delete(p));
  }
}
