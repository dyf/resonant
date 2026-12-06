import { genWGSL, genRetimeWGSL, WG_BINDINGS, reductionFloats } from '../engine/wgsl.js';
import { splitCounts, splitFloats } from '../engine/wgsl-split.js';
import { VK_EPS } from '../engine/coupling.js';
import { layout, packParams } from '../engine/params.js';

export const TAPE_CAPACITY = 4096; // most audio samples one dispatch can produce
const MAX_IN_FLIGHT = 3;

export const isSoftwareRenderer = (name) => /swiftshader|llvmpipe|software|basic render|microsoft basic/i.test(name || '');

/**
 * WebGPU backend: compiles an instrument's generated kernel and runs it one
 * dispatch per animation frame, reading back the mic samples and the grid.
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
      this.querySet = this.device.createQuerySet({ type: 'timestamp', count: 2 });
      this.queryBuf = this.device.createBuffer({ size: 16, usage: GPUBufferUsage.QUERY_RESOLVE | GPUBufferUsage.COPY_SRC });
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

  /** Switch to a new kernel. Results from the old one that are still in flight are dropped. */
  async use(spec, grid) { this.kernel = await this.build(spec, grid); }

  /** Stress modes for the plate coupling (airyModes() output, scaled); null turns it off. */
  setAiry(airy, k = this.kernel) {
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

  clear() {
    const k = this.kernel; if (!k) return;
    this.device.queue.writeBuffer(k.state, 0, new Float32Array(k.NN * 3));
    this.writeCoupling(k, Math.sqrt(2 * VK_EPS));
    this.device.queue.writeBuffer(k.carries, 0, new Float32Array(Math.max(4, k.spec.carries.length * k.grid.ix.length)));
  }

  /** Load a state (from the modal engine): displacement, previous step, carried values by name, glow. */
  writeState({ cur, prev, carries = {}, e, r = Math.sqrt(2 * VK_EPS), vk = -1 }) {
    const k = this.kernel; if (!k) return;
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
  retime(ratio, k = this.kernel) {
    if (!k || ratio === 1) return;
    const dev = this.device;
    dev.queue.writeBuffer(k.rtParams, 0, new Float32Array([ratio, 0, 0, 0]));
    const enc = dev.createCommandEncoder(), pass = enc.beginComputePass();
    pass.setPipeline(k.rtPipeline); pass.setBindGroup(0, k.rtBind); pass.dispatchWorkgroups(Math.ceil(k.grid.ix.length / 64)); pass.end();
    dev.queue.submit([enc.finish()]);
  }

  /** Batches submitted but not yet read back. */
  get busy() { return this.kernel ? this.kernel.inFlight : 0; }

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

  /**
   * Simulate k audio samples. Results arrive in submission order through
   * on.samples(Float32Array), on.vis({u, e}) and on.timing(wallMs, gpuMs|null).
   * Returns false (and does nothing) when too many batches are already in flight.
   */
  dispatch(k, run, on) {
    const K = this.kernel;
    if (!K || K.inFlight >= MAX_IN_FLIGHT) return false;
    const dev = this.device, NN = K.NN;
    packParams(K.spec, K.lay, run.ex, run.P, run.K, k, run.fs, new Float32Array(K.block), new Uint32Array(K.block));
    dev.queue.writeBuffer(K.params, 0, K.block);

    let rb = K.pool.find((b) => !b.busy);
    if (!rb) {
      const R = GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST;
      rb = { tape: dev.createBuffer({ size: TAPE_CAPACITY * 4, usage: R }), state: dev.createBuffer({ size: NN * 12, usage: R }),
        time: this.timestamps ? dev.createBuffer({ size: 16, usage: R }) : null };
      K.pool.push(rb);
    }
    const enc = dev.createCommandEncoder();
    this.encodeRun(enc, K, this.timestamps ? { timestampWrites: { querySet: this.querySet, beginningOfPassWriteIndex: 0, endOfPassWriteIndex: 1 } } : undefined);
    if (rb.time) { enc.resolveQuerySet(this.querySet, 0, 2, this.queryBuf, 0); enc.copyBufferToBuffer(this.queryBuf, 0, rb.time, 0, 16); }
    enc.copyBufferToBuffer(K.tape, 0, rb.tape, 0, k * 4);
    enc.copyBufferToBuffer(K.state, 0, rb.state, 0, NN * 12);
    dev.queue.submit([enc.finish()]);

    K.inFlight++; rb.busy = true;
    const seq = K.seq++, t0 = performance.now();
    const maps = [rb.tape.mapAsync(GPUMapMode.READ, 0, k * 4), rb.state.mapAsync(GPUMapMode.READ)];
    if (rb.time) maps.push(rb.time.mapAsync(GPUMapMode.READ));
    Promise.all(maps).then(() => {
      const samples = new Float32Array(rb.tape.getMappedRange(0, k * 4)).slice();
      const sv = new Float32Array(rb.state.getMappedRange());
      const vis = { u: sv.slice(0, NN), prev: sv.slice(NN, 2 * NN), e: sv.slice(2 * NN, 3 * NN) };
      let gpuMs = null;
      if (rb.time) { const t = new BigUint64Array(rb.time.getMappedRange()); gpuMs = Number(t[1] - t[0]) / 1e6; rb.time.unmap(); }
      rb.tape.unmap(); rb.state.unmap(); rb.busy = false; K.inFlight--;
      const now = performance.now(), wall = now - Math.max(t0, K.lastDone); K.lastDone = now;
      if (K !== this.kernel) return;                     // switched instrument or grid meanwhile
      on.timing?.(wall, gpuMs, (k / run.fs) * 1000);
      K.pending.set(seq, { samples, vis });
      while (K.pending.has(K.next)) {                      // deliver in submission order
        const it = K.pending.get(K.next); K.pending.delete(K.next); K.next++;
        on.samples?.(it.samples); on.vis?.(it.vis);
      }
    }).catch((e) => { K.inFlight--; rb.busy = false; console.warn('GPU readback failed', e); });
    return true;
  }
}
