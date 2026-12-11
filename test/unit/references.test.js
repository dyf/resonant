import { test } from 'node:test';
import assert from 'node:assert/strict';
import { renderAll, names, load, errorDb, bandError, CHAOTIC, BAND_LIMIT } from '../reference/renders.js';
import { skip } from '../engine.js';

// The engine against its reference renders (test/reference/renders.js; docs/native.md, step 0). The references
// are 24-bit, so even the same engine is ~-105 dB off in its waveform; WAVE_LIMIT allows for a rebuilt engine
// rounding differently. The chaotic pieces are checked by their bands instead (see renders.js).
const WAVE_LIMIT = -80;

test('references: every piece and the groove sound as they did', { skip }, async () => {
  const now = await renderAll(), report = [];
  for (const name of names()) {
    const ref = load(name), x = now[name];
    if (CHAOTIC.includes(name)) {
      const e = bandError(ref, x);
      report.push(`${name} spectrum ${e.spectrum.toFixed(2)} envelope ${e.envelope.toFixed(2)}`);
      assert.ok(e.spectrum <= BAND_LIMIT.spectrum && e.envelope <= BAND_LIMIT.envelope,
        `${name}: ${e.spectrum.toFixed(2)} dB from its reference's spectrum, ${e.envelope.toFixed(2)} dB from its envelope (limits ${BAND_LIMIT.spectrum}, ${BAND_LIMIT.envelope})`);
    } else {
      const db = errorDb(ref, x);
      report.push(`${name} ${db.toFixed(1)}`);
      assert.ok(db < WAVE_LIMIT, `${name}: ${db.toFixed(1)} dB from its reference (limit ${WAVE_LIMIT})`);
    }
  }
  console.log(`against the references (waveform error, dB; or the chaotic pieces' spectrum and envelope, dB): ${report.join(', ')}`);
});
