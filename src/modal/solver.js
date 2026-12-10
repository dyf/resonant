/**
 * Page-side access to mode shapes: probes the instrument's operators with the
 * CPU engine (fast), solves in a Web Worker (about a second for a 64x64
 * cymbal), and caches results per instrument and grid.
 */
import { CpuCore } from '../cpu/core.js';
import { probeOperators, solveModes } from './modes.js';
import { lambdaBound } from './bank.js';
import { airyModes } from '../engine/coupling.js';

export class ModeSolver {
  constructor({ wasmInstance, workerSource }) {
    this.instance = wasmInstance; this.src = workerSource;
    this.cache = new Map(); this.waiting = new Map(); this.seq = 0; this.worker = null;
  }

  /** Resolves to { modes, ops, airy } for this instrument and grid (airy: the plate coupling's stress modes, or null). */
  get(spec, grid, K) {
    const key = `${spec.id}:${grid.G}:${grid.R}`;
    if (this.cache.has(key)) return this.cache.get(key);
    const p = this.solve(spec, grid, K);
    this.cache.set(key, p);
    p.catch(() => this.cache.delete(key));
    return p;
  }

  async solve(spec, grid, K) {
    const ops = probeOperators(new CpuCore(this.instance, spec), spec, grid);
    const job = { B: ops.B, L: ops.L, G: grid.G, ix: grid.ix, lambdaMax: lambdaBound(spec), airy: spec.coupling?.airyModes ?? 0, kind: spec.coupling?.kind };
    const w = this.startWorker();
    if (!w) {
      await new Promise((r) => setTimeout(r, 0));
      return { modes: solveModes(job.B, job.L, grid, job), ops, airy: job.airy ? airyModes(ops.L, grid, job.airy, job.kind) : null };
    }
    const id = ++this.seq;
    const { modes, airy } = await new Promise((resolve, reject) => { this.waiting.set(id, { resolve, reject }); w.postMessage({ id, ...job }); });
    return { modes, ops, airy };
  }

  startWorker() {
    if (this.worker !== null) return this.worker;
    if (!this.src) return (this.worker = false);   // no worker source (headless): solve in this thread
    try {
      this.worker = new Worker(URL.createObjectURL(new Blob([this.src], { type: 'application/javascript' })));
    } catch {
      try { this.worker = new Worker('data:application/javascript;charset=utf-8,' + encodeURIComponent(this.src)); } catch { this.worker = false; }
    }
    if (this.worker) this.worker.onmessage = (e) => {
      const { id, modes, airy, error } = e.data, w = this.waiting.get(id);
      if (!w) return;
      this.waiting.delete(id);
      error ? w.reject(new Error(error)) : w.resolve({ modes, airy });
    };
    return this.worker;
  }
}
