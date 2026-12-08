import { test } from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { join } from 'node:path';
import { SCENES, BANDS, PEAK_N, fingerprint, power, levelNear } from '../spectra/render.js';
import { ROOT } from './helpers.js';

// Golden spectra (test/spectra): each modal instrument's scene sounds as it did when the goldens were made, to
// rounding. After a change meant to alter the sound: node test/spectra/make.js, and look at what moved.
const golden = JSON.parse(readFileSync(join(ROOT, 'test', 'spectra', 'golden.json'), 'utf8'));
const mod = new WebAssembly.Module(readFileSync(join(ROOT, 'dist', 'kit.wasm')));

for (const [name, render] of Object.entries(SCENES)) {
  test(`spectra: ${name}`, () => {
    const g = golden[name], x = render(new WebAssembly.Instance(mod)), now = fingerprint(x), p = power(x, 0, PEAK_N);
    assert.ok(g, `no golden for ${name}: node test/spectra/make.js`);
    const level = 20 * Math.log10(now.peak / g.peak);
    assert.ok(Math.abs(level) < 0.5, `peak level moved ${level.toFixed(2)} dB`);
    // the strongest pitches: still there (within 5 cents), as loud (within 3 dB)
    for (const q of g.peaks) {
      const d = levelNear(p, q.hz) - q.db;
      assert.ok(Math.abs(d) < 3, `the ${q.hz} Hz peak: ${d.toFixed(1)} dB within 5 cents of it (now ${now.peaks.map((r) => r.hz).join(', ')})`);
    }
    // the colour, frame by frame: bands within 50 dB of the frame's loudest, within 1.5 dB
    g.bands.forEach((row, f) => {
      const top = Math.max(...row);
      row.forEach((v, b) => {
        if (v < top - 50) return;
        const d = now.bands[f][b] - v;
        assert.ok(Math.abs(d) < 1.5, `frame ${f}, ${BANDS[b].toFixed(0)} Hz band moved ${d.toFixed(2)} dB`);
      });
    });
  });
}
