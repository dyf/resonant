import { INSTRUMENTS } from '../instruments/index.js';
import { buildGrid } from '../engine/grid.js';
import { layout, makeExcitation, packParams } from '../engine/params.js';
import { CpuCore } from '../cpu/core.js';
import { probeOperators } from '../modal/modes.js';
import { airyModes } from '../engine/coupling.js';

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

  const airyFor = (spec, grid) => (spec.coupling ? airyModes(probeOperators(new CpuCore(instance, spec), spec, grid).L, grid, spec.coupling.airyModes, spec.coupling.kind) : null);
  for (const spec of Object.values(INSTRUMENTS)) {
    const u = { ...ui, shape: 'round', wash: 0.6 };
    if (gpu) {
      const { G, R } = spec.grid.gpu, grid = buildGrid(spec, G, R, u), K = spec.stepsPerSample.gpu;
      const airy = airyFor(spec, grid);
      // thread counts to compare: the default, and smaller workgroups with more cells per thread
      const wgs = spec.coupling ? [...new Set([gpu.WG, 512, 256].filter((w) => w <= gpu.WG))] : [gpu.WG];
      const runs = spec.coupling
        ? [...wgs.map((w) => [0, `crash, ${w} threads${gpu.subgroups ? ' (subgroups)' : ''}`, u.wash, w]), ...wgs.map((w) => [0, `no wash, ${w} threads`, 0, w])]
        : [[0, 'full', u.wash, gpu.WG], [2, 'syncs only', u.wash, gpu.WG], [3, 'maths only', u.wash, gpu.WG]];
      for (const [VAR, label, wash, WG] of runs) {
        const k = await gpu.build(spec, grid, VAR, WG); gpu.setAiry(airy, k);
        const lay = layout(spec), block = new ArrayBuffer(lay.size), ex = makeExcitation();
        ex.mk = grid.ix[grid.ix.length >> 1];
        packParams(spec, lay, ex, spec.setParams({ ...u, wash }, fs, K, R), K, batch, fs, new Float32Array(block), new Uint32Array(block));
        const time = async (n) => { const t0 = performance.now(); for (let i = 0; i < n; i++) gpu.submit(k, block); await gpu.device.queue.onSubmittedWorkDone(); return (performance.now() - t0) / n; };
        await time(gpu.software ? 1 : 3);
        const ms = await time(gpu.software ? 2 : 15);              // software WebGPU: just check it runs
        // the kernel's own GPU time (timestamps): what it would take with the GPU to itself; best of several
        let own = Infinity;
        for (let i = 0; i < (gpu.software ? 1 : 15); i++) { const t = await gpu.timedSubmit(k, block); if (t != null) own = Math.min(own, t); }
        const rt = (x) => `${(((batch / fs) * 1000) / x).toFixed(2)}× real time (${((x * 1000) / (batch * K)).toFixed(2)} µs/step)`;
        log(`${spec.name} GPU ${label} (${G}×${G}): wall ${rt(ms)}${Number.isFinite(own) ? `; GPU alone ${rt(own)}` : ''}`);
      }
    }
    const { G, R } = spec.grid.cpu, grid = buildGrid(spec, G, R, u), K = spec.stepsPerSample.cpu;
    const core = new CpuCore(instance, spec); core.setup(grid); core.setAiry(airyFor(spec, grid));
    const P = spec.setParams(u, fs, K, R), ex = makeExcitation(); ex.mk = grid.ix[grid.ix.length >> 1];
    for (let i = 0; i < 20; i++) core.run(128, P, ex, K, fs);
    const t0 = performance.now();
    for (let i = 0; i < 100; i++) core.run(128, P, ex, K, fs);
    log(`${spec.name} CPU: ${((100 * 128 * 1000) / fs / (performance.now() - t0)).toFixed(2)}× real time (${G}×${G}, max ${wasmMeta[spec.id].GMAX})`);
  }
}
