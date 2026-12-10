#!/usr/bin/env node
/**
 * Render a score to a WAV file, headless (docs/headless.md):
 *
 *   node bin/render.js score.json -o out.wav [--backend cpu|gpu] [--stems dir] [--rate 48000]
 *                                             [--seconds s] [--seed n] [--pcm16]
 *
 * Needs the built engine (npm run build: dist/kit.wasm). --backend gpu (or a piece's own backend: gpu) needs
 * Dawn's WebGPU for Node (npm install webgpu).
 */
import { readFileSync, writeFileSync, mkdirSync } from 'node:fs';
import { dirname, join } from 'node:path';
import { fileURLToPath } from 'node:url';
import { parseArgs } from 'node:util';
import { Offline, wavBytes } from '../src/core/offline.js';
import { GpuEngine } from '../src/core/gpu.js';
import { nodeGpu } from '../src/core/node-gpu.js';

const ROOT = join(dirname(fileURLToPath(import.meta.url)), '..');
const { values: o, positionals } = parseArgs({
  allowPositionals: true,
  options: {
    out: { type: 'string', short: 'o' }, backend: { type: 'string' }, stems: { type: 'string' },
    rate: { type: 'string' }, seconds: { type: 'string' }, seed: { type: 'string' }, pcm16: { type: 'boolean' },
    help: { type: 'boolean', short: 'h' },
  },
});
if (o.help || positionals.length !== 1) {
  console.log('usage: node bin/render.js score.json -o out.wav [--backend cpu|gpu] [--stems dir] [--rate 48000] [--seconds s] [--seed n] [--pcm16]');
  process.exit(o.help ? 0 : 1);
}

const score = JSON.parse(readFileSync(positionals[0], 'utf8'));
if (o.backend) score.backend = o.backend;
if (o.seconds) score.seconds = +o.seconds;
const rate = +(o.rate ?? score.rate ?? 48000), seed = +(o.seed ?? score.seed ?? 1);
const wantsGpu = score.backend === 'gpu' || Object.values(score.kit ?? {}).some((k) => k.backend === 'gpu');

let wasm, meta;
try {
  wasm = readFileSync(join(ROOT, 'dist', 'kit.wasm'));
  meta = JSON.parse(readFileSync(join(ROOT, 'dist', 'wasm-meta.json'), 'utf8'));
} catch { console.error('no built engine: run npm run build first'); process.exit(1); }

let gpu = null;
if (wantsGpu) {
  gpu = await GpuEngine.create(await nodeGpu());
  if (!gpu) { console.error('no usable GPU adapter'); process.exit(1); }
  console.error(`GPU: ${gpu.name}${gpu.software ? ' (software)' : ''}`);
}

const r = await Offline.create({ wasm, meta, rate, gpu, seed });
const t0 = performance.now();
let shown = -1;
const res = await r.render(score, {
  stems: !!o.stems,
  onProgress: (f) => { const p = Math.floor(f * 20); if (p !== shown && process.stderr.isTTY) { shown = p; process.stderr.write(`\r${'#'.repeat(p)}${'.'.repeat(20 - p)} ${Math.round(100 * f)}%`); } },
});
const secs = res.left.length / rate, wall = (performance.now() - t0) / 1000;
if (process.stderr.isTTY) process.stderr.write('\n');
const out = o.out ?? positionals[0].replace(/\.json$/i, '') + '.wav';
writeFileSync(out, wavBytes([res.left, res.right], rate, { pcm16: o.pcm16 }));
console.error(`${out}: ${secs.toFixed(2)} s rendered in ${wall.toFixed(2)} s (${(secs / wall).toFixed(1)}x real time)`);
if (o.stems) {
  mkdirSync(o.stems, { recursive: true });
  for (const [p, x] of Object.entries(res.stems)) writeFileSync(join(o.stems, `${p}.wav`), wavBytes([x], rate, { pcm16: o.pcm16 }));
  console.error(`stems in ${o.stems}: ${Object.keys(res.stems).join(', ')}`);
}
if (res.unders) console.error(`warning: ${res.unders} GPU batches came late`);
r.close();
gpu?.device?.destroy?.();
process.exit(0);
