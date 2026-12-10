/** The JavaScript's offline renderer with the engine's own WebAssembly, for test/runtime/session.test.js. */
import { readFileSync } from 'node:fs';
import { dirname, join } from 'node:path';
import { fileURLToPath } from 'node:url';
import { Offline as JsOffline } from '../../src/core/offline.js';
import { masterGain } from '../../src/core/session.js';
import { panGains } from '../../src/core/mixer.js';

const ROOT = join(dirname(fileURLToPath(import.meta.url)), '..', '..');
const wasm = () => readFileSync(join(ROOT, 'dist', 'kit.wasm'));
const meta = () => JSON.parse(readFileSync(join(ROOT, 'dist', 'wasm-meta.json'), 'utf8'));

export const Offline = { create: ({ rate, seed }) => JsOffline.create({ wasm: wasm(), meta: meta(), rate, seed }) };
export const masterGainOf = masterGain;
export const panGainsOf = panGains;
