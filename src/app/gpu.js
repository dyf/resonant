import { genWGSL, genRetimeWGSL, WG_BINDINGS, reductionFloats } from '../engine/wgsl.js';
import { splitCounts, splitFloats } from '../engine/wgsl-split.js';
import { VK_EPS } from '../engine/coupling.js';
import { layout, packParams } from '../engine/params.js';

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
  static async create() {
    try {
      if (!navigator.gpu) return null;
      const adapter = await navigator.gpu.requestAdapter({ powerPreference: 'high-performance' });
      if (!adapter) return null;
      return await new GpuEngine().init(adapter);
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
    if (spec.fields.length) {
      const f = new Float32Array(spec.fields.length * NN);
      spec.fields.forEach((n, i) => f.set(grid.fields[n], i * NN));
      dev.queue.writeBuffer(k.fields, 0, f);
    }
    dev.queue.writeBuffer(k.index, 0, k.order);
    this.writeCoupling(k, Math.sqrt(2 * VK_EPS));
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

  /** A kernel no longer wanted (its voice was rebuilt or removed): results still in flight are dropped. */
  release(k) { if (k) k.dropped = true; }

  /** Stress modes for the plate coupling (airyModes() output, scaled); null turns it off. */
  setAiry(airy, k) {
    if (!k?.spec.coupling) return;
    if (k.spec.coupling.kind === 'stretch') {        // no stress modes: the table holds the inside-cell mask
      const mask = new Float32Array(k.NN); for (const c of k.grid.ix) mask[c] = 1;
      this.device.queue.writeBuffer(k.psi, 0, mask); k.na = 1;
      this.writeCoupling(k, Math.sqrt(2 * VK_EPS));
      return;
    }
    k.na = airy ? airy.na : 0;
    if (airy) this.device.queue.writeBuffer(k.psi, 0, airy.psi);
    this.writeCoupling(k, Math.sqrt(2 * VK_EPS));
  }
  /** The coupling's SAV variable r (consistent with the displacement) and the stress-mode count. */
  writeCoupling(k, r, vk = -1, q2 = 0) {
    const v = new Float32Array([r, k.na, vk, q2]);
    for (let p = 0; p < k.groups; p++) this.device.queue.writeBuffer(k.state, k.NN * 12 + 16 * p, v);
  }
  /** Encode one batch: split kernels start with the exchange's barrier counter at zero. */
  encodeRun(enc, k, timestamps) {
    if (k.split) enc.clearBuffer(k.xb, 0, 16);
    const pass = enc.beginComputePass(timestamps);
    pass.setPipeline(k.pipeline); pass.setBindGroup(0, k.bind); pass.dispatchWorkgroups(k.groups); pass.end();
  }

  clear(k) {
    if (!k) return;
    this.device.queue.writeBuffer(k.state, 0, new Float32Array(k.NN * 3));
    this.writeCoupling(k, Math.sqrt(2 * VK_EPS));
    this.device.queue.writeBuffer(k.carries, 0, new Float32Array(Math.max(4, k.spec.carries.length * k.grid.ix.length)));
  }

  /** Load a state (from the modal engine): displacement, previous step, carried values by name, glow. */
  writeState({ cur, prev, carries = {}, e, r = Math.sqrt(2 * VK_EPS), vk = -1 }, k) {
    if (!k) return;
    this.writeCoupling(k, r, vk);   // vk: the strength r was computed for (else the kernel recomputes r)
    const NN = k.NN, ix = k.order, NI = ix.length, st = new Float32Array(3 * NN);
    st.set(cur, 0); st.set(prev, NN); if (e) st.set(e, 2 * NN);
    this.device.queue.writeBuffer(k.state, 0, st);
    const cr = new Float32Array(Math.max(4, k.spec.carries.length * NI));
    k.spec.carries.forEach((c, ci) => { const g = carries[c]; if (g) for (let n = 0; n < NI; n++) cr[ci * NI + n] = g[ix[n]]; });
    this.device.queue.writeBuffer(k.carries, 0, cr);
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

  /** Collect the batches dispatched until endFrame() into one command buffer. */
  beginFrame() { this.frame = { enc: this.device.createCommandEncoder(), jobs: [] }; }
  /** Submit the frame's batches together, then read each back. */
  endFrame() {
    const f = this.frame; this.frame = null;
    if (!f?.jobs.length) return;
    const timed = f.jobs.filter((j) => j.q != null);
    if (timed.length) {
      f.enc.resolveQuerySet(this.querySet, 0, 2 * timed.length, this.queryBuf, 0);
      for (const j of timed) f.enc.copyBufferToBuffer(this.queryBuf, 16 * j.q, j.rb.time, 0, 16);
    }
    for (const j of f.jobs) {
      f.enc.copyBufferToBuffer(j.K.tape, 0, j.rb.tape, 0, j.k * 4);
      f.enc.copyBufferToBuffer(j.K.state, 0, j.rb.state, 0, j.K.NN * 12);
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
    const q = rb.time && f.jobs.filter((j) => j.q != null).length < MAX_FRAME_JOBS ? f.jobs.filter((j) => j.q != null).length : null;
    this.encodeRun(f.enc, K, q != null ? { timestampWrites: { querySet: this.querySet, beginningOfPassWriteIndex: 2 * q, endOfPassWriteIndex: 2 * q + 1 } } : undefined);
    K.inFlight++; rb.busy = true;
    f.jobs.push({ K, k, rb, q, on, fs: run.fs, seq: K.seq++ });
    if (own) this.endFrame();
    return true;
  }

  readBack({ K, k, rb, q, on, fs, seq }, t0) {
    const maps = [rb.tape.mapAsync(GPUMapMode.READ, 0, k * 4), rb.state.mapAsync(GPUMapMode.READ)];
    if (q != null) maps.push(rb.time.mapAsync(GPUMapMode.READ));
    const NN = K.NN;
    Promise.all(maps).then(() => {
      const samples = new Float32Array(rb.tape.getMappedRange(0, k * 4)).slice();
      const sv = new Float32Array(rb.state.getMappedRange());
      const vis = { u: sv.slice(0, NN), prev: sv.slice(NN, 2 * NN), e: sv.slice(2 * NN, 3 * NN) };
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
  }
}
