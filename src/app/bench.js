import { INSTRUMENTS } from '../instruments/index.js';
import { buildGrid } from '../engine/grid.js';
import { layout, makeExcitation, packParams } from '../engine/params.js';
import { CpuCore } from '../cpu/core.js';

/**
 * Development benchmark (dev build, open with #bench): every instrument on
 * both engines, no audio. GPU variants separate the maths from the syncs.
 */
export async function runBench({ gpu, wasm, wasmMeta, ui, output }) {
  const box = document.createElement('pre');
  box.style.cssText = 'white-space:pre-wrap;font:13px/1.45 ui-monospace,monospace;margin:0;padding:10px;border:1px solid var(--line);border-radius:10px';
  output.after(box);
  const lines = [];
  const log = (t) => { lines.push(t); console.log('[bench] ' + t); box.textContent = lines.join('\n'); };
  const fs = 48000, batch = 800;
  log(gpu ? `GPU: ${gpu.name}, ${gpu.WG} threads` : 'GPU: none');
  const instance = new WebAssembly.Instance(new WebAssembly.Module(wasm));

  for (const spec of Object.values(INSTRUMENTS)) {
    const u = { ...ui, shape: 'round', wash: 0.6 };
    if (gpu) {
      const { G, R } = spec.grid.gpu, grid = buildGrid(spec, G, R, u), K = spec.stepsPerSample.gpu;
      for (const [VAR, label] of [[0, 'full'], [2, 'syncs only'], [3, 'maths only']]) {
        const k = await gpu.build(spec, grid, VAR), lay = layout(spec), block = new ArrayBuffer(lay.size), ex = makeExcitation();
        ex.mk = grid.ix[grid.ix.length >> 1];
        packParams(spec, lay, ex, spec.setParams(u, fs, K, R), K, batch, fs, new Float32Array(block), new Uint32Array(block));
        const time = async (n) => { const t0 = performance.now(); for (let i = 0; i < n; i++) gpu.submit(k, block); await gpu.device.queue.onSubmittedWorkDone(); return (performance.now() - t0) / n; };
        await time(3);
        const ms = await time(15);
        log(`${spec.name} GPU ${label}: ${(((batch / fs) * 1000) / ms).toFixed(2)}× real time (${G}×${G}, ${((ms * 1000) / (batch * K)).toFixed(2)} µs/step)`);
      }
    }
    const { G, R } = spec.grid.cpu, grid = buildGrid(spec, G, R, u), K = spec.stepsPerSample.cpu;
    const core = new CpuCore(instance, spec); core.setup(grid);
    const P = spec.setParams(u, fs, K, R), ex = makeExcitation(); ex.mk = grid.ix[grid.ix.length >> 1];
    for (let i = 0; i < 20; i++) core.run(128, P, ex, K, fs);
    const t0 = performance.now();
    for (let i = 0; i < 100; i++) core.run(128, P, ex, K, fs);
    log(`${spec.name} CPU: ${((100 * 128 * 1000) / fs / (performance.now() - t0)).toFixed(2)}× real time (${G}×${G}, max ${wasmMeta[spec.id].GMAX})`);
  }
}
