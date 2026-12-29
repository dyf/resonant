/**
 * Frozen outputs: what the JavaScript runtime produced, kept as fingerprints now that it is gone.
 * Each test file has its own fixture file (test/fixtures/<name>.json), keyed by what was checked.
 *
 *   const check = frozen('kick-engine');
 *   check('kick batch 3 inside', floats);     // passes if the value is what was recorded under that key
 *
 * A value is fingerprinted to the bit: typed arrays by their bytes (SHA-256, with their length and peak, so a failure
 * says what changed), numbers by their float64 bits (so -0 and NaN count), strings, booleans, null, and arrays and
 * plain objects of these (keys sorted).
 *
 * The fixtures were recorded from the C++ engine at the commit where each of these checks compared it with the
 * JavaScript, on the inputs those tests had: equal to the bit, so the fixtures are the JavaScript's outputs, except
 * where the JavaScript's own test allowed a tolerance (dsp.json: two compilers of one C, within -120 dB), where they
 * are the engine's outputs that met it. (control.json's pow, grid.json, params.json and the rest of control.json came later,
 * when the grid instruments' JavaScript went: from the engine, which had matched it to the bit in the commit before.) A deliberate change to what the engine produces re-records them:
 * RESONANT_RECORD=1 node --test --test-concurrency=1 test/runtime/<file>, then review the diff. Recording writes the keys a
 * run checked over those there: another test file may have its own beside them (session.json has two). Delete a file first to
 * drop the keys nothing checks any more.
 */
import { createHash } from 'node:crypto';
import { existsSync, readFileSync, writeFileSync } from 'node:fs';
import { dirname, join } from 'node:path';
import { fileURLToPath } from 'node:url';
import assert from 'node:assert/strict';

const DIR = dirname(fileURLToPath(import.meta.url));
export const RECORDING = process.env.RESONANT_RECORD === '1';

const f64 = new Float64Array(1), b64 = new Uint8Array(f64.buffer);

/** A fingerprint of a value: { sha, n?, peak? } for arrays of numbers, else { sha }. */
export function fingerprint(v) {
  const h = createHash('sha256');
  let n = 0, peak = 0, numeric = true;
  const walk = (x) => {
    if (ArrayBuffer.isView(x)) {
      h.update(`<${x.constructor.name}:${x.length}>`);
      h.update(new Uint8Array(x.buffer, x.byteOffset, x.byteLength));
      n += x.length;
      if (x instanceof Float32Array || x instanceof Float64Array) for (const y of x) { const a = Math.abs(y); if (a > peak || Number.isNaN(a)) peak = a; }
      return;
    }
    if (typeof x === 'number') { f64[0] = x; h.update('n'); h.update(b64); n++; const a = Math.abs(x); if (a > peak || Number.isNaN(a)) peak = a; return; }
    numeric = false;
    if (typeof x === 'string') { h.update(`s${x.length}:${x}`); return; }
    if (typeof x === 'boolean' || x === null || x === undefined) { h.update(`v${String(x)}`); return; }
    if (Array.isArray(x)) { h.update(`[${x.length}`); for (const y of x) walk(y); h.update(']'); return; }
    if (typeof x === 'object') {
      const keys = Object.keys(x).sort();
      h.update(`{${keys.length}`);
      for (const k of keys) { h.update(`k${k.length}:${k}`); walk(x[k]); }
      h.update('}');
      return;
    }
    throw new TypeError(`can't fingerprint a ${typeof x}`);
  };
  walk(v);
  const out = { sha: h.digest('hex').slice(0, 32) };
  if (n && numeric || ArrayBuffer.isView(v)) Object.assign(out, { n, peak: Number.isNaN(peak) ? 'NaN' : peak });
  return out;
}

const files = new Map();
let hooked = false;
function load(name) {
  if (files.has(name)) return files.get(name);
  const path = join(DIR, `${name}.json`);
  const f = { path, stored: existsSync(path) ? JSON.parse(readFileSync(path, 'utf8')) : {}, seen: {} };
  files.set(name, f);
  if (RECORDING && !hooked) {
    hooked = true;
    process.on('exit', () => {
      for (const g of files.values()) {
        const all = { ...(existsSync(g.path) ? JSON.parse(readFileSync(g.path, 'utf8')) : {}), ...g.seen };
        const sorted = Object.fromEntries(Object.keys(all).sort().map((k) => [k, all[k]]));
        writeFileSync(g.path, JSON.stringify(sorted, null, 1) + '\n');
      }
    });
  }
  return f;
}

/** The checker for one fixture file: check(key, value) passes if value is what was recorded under key. */
export function frozen(name) {
  const f = load(name);
  return function check(key, value) {
    const fp = fingerprint(value);
    if (RECORDING) {
      if (key in f.seen) assert.deepEqual(fp, f.seen[key], `${name}: ${key} checked twice with different values`);
      f.seen[key] = fp;
      return;
    }
    const want = f.stored[key];
    assert.ok(want, `${name}: nothing recorded for ${key} (RESONANT_RECORD=1 to record)`);
    if (fp.sha === want.sha) return;
    const more = 'n' in want ? ` (now ${fp.n} values, peak ${fp.peak}; recorded ${want.n}, peak ${want.peak})` : '';
    assert.fail(`${name}: ${key} differs from its fixture${more} (test/fixtures/frozen.js says what they hold)`);
  };
}
