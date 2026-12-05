/**
 * Browser test harness: runs the same scenario on the GPU kernel and the CPU
 * (WebAssembly) engine and returns both mic recordings. Bundled by conftest.py.
 */
import { INSTRUMENTS } from '../../src/instruments/index.js';
import { buildGrid } from '../../src/engine/grid.js';
import { makeExcitation, addHit, packParams } from '../../src/engine/params.js';
import { GpuEngine } from '../../src/app/gpu.js';
import { CpuCore } from '../../src/cpu/core.js';

let gpu, wasm;
async function setup() {
  gpu ??= await GpuEngine.create();
  wasm ??= new WebAssembly.Instance(new WebAssembly.Module(await (await fetch('/dist/kit.wasm')).arrayBuffer()));
}

/** scenario: {instrument, G, R, ui, batches: [{k, finger?: [x,y], rub?}], hits: [{x,y,w,amp,durS,startS}], mic (fraction into the cell list)} */
async function runBoth(sc) {
  await setup();
  if (!gpu) throw new Error('no WebGPU');
  const spec = INSTRUMENTS[sc.instrument], grid = buildGrid(spec, sc.G, sc.R, sc.ui);
  const K = spec.stepsPerSample.gpu, fs = 48000, P = spec.setParams(sc.ui, fs, K, sc.R);
  const fresh = () => {
    const ex = makeExcitation(); ex.mk = grid.ix[Math.floor(grid.ix.length * sc.mic)]; ex.frad = 0.05 * sc.R;
    for (const h of sc.hits) addHit(ex, h, h.startS);
    return ex;
  };
  const steer = (ex, b) => {
    ex.finger = !!b.finger;
    if (b.finger) ex.fpos = b.finger;
    if (b.rub) ex.rub = b.rub;
  };

  // GPU
  const k = await gpu.build(spec, grid), dev = gpu.device, exG = fresh(), outG = [];
  for (const b of sc.batches) {
    steer(exG, b);
    packParams(spec, k.lay, exG, P, K, b.k, fs, new Float32Array(k.block), new Uint32Array(k.block));
    gpu.submit(k, k.block);
    const rb = dev.createBuffer({ size: b.k * 4, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
    const enc = dev.createCommandEncoder(); enc.copyBufferToBuffer(k.tape, 0, rb, 0, b.k * 4); dev.queue.submit([enc.finish()]);
    await rb.mapAsync(GPUMapMode.READ); outG.push(...new Float32Array(rb.getMappedRange())); rb.unmap();
  }

  // CPU
  const core = new CpuCore(wasm, spec); core.setup(grid);
  const exC = fresh(), outC = [];
  for (const b of sc.batches) { steer(exC, b); outC.push(...core.run(b.k, P, exC, K, fs)); }

  return { gpu: outG, cpu: outC, cells: grid.ix.length, gpuName: gpu.name };
}
window.runBoth = runBoth;
window.harnessReady = true;
