/**
 * A score rendered on the CPU by the engine built for WebAssembly (its test build, test/engine.js), for the native
 * tests to compare with (test/native/renders.py): the mix and each piece's stem as float32 WAV files.
 *
 *   node test/native/wasm_render.mjs score.json out.wav stems/
 */
import { mkdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
import { render, skip } from '../engine.js';
import { wavBytes } from '../../src/core/wav.js';

const [scoreFile, out, stems] = process.argv.slice(2);
if (skip) { console.error(skip); process.exit(1); }
const score = JSON.parse(readFileSync(scoreFile, 'utf8'));
const rate = score.rate ?? 48000;
let r;
try { r = render(score, { rate, stems: true }); } catch (e) { console.error(e.message); process.exit(1); }
writeFileSync(out, wavBytes([r.left, r.right], rate));
mkdirSync(stems, { recursive: true });
for (const [p, x] of Object.entries(r.stems)) writeFileSync(join(stems, `${p}.wav`), wavBytes([x], rate));
