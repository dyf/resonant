/**
 * Web Worker that solves for a grid's modes off the page's main thread, in the engine's WebAssembly
 * (runtime/engine/engine.cpp en_solve, through src/engine/host.js).
 * In:  init { bytes (engine.wasm) }; solve { key, inst, G, R, shape }
 * Out: { key, b } (the modes as bytes, for the page's session: wire.hpp encodeSolved) or { key, error }
 */
import { Engine } from '../engine/host.js';

let en = null;
self.onmessage = (e) => {
  const d = e.data;
  if (d.t === 'init') { en = new Engine(new WebAssembly.Module(d.bytes)); return; }
  try {
    en.with([d.inst, d.shape], (a, na, s, ns) => en.check(en.x.en_solve(a, na, d.G, d.R, s, ns)));
    const [b] = en.out();
    self.postMessage({ key: d.key, b }, [b.buffer]);
  } catch (err) {
    self.postMessage({ key: d.key, error: String(err?.stack || err) });
  }
};
