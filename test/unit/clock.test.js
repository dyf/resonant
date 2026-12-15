import { test } from 'node:test';
import assert from 'node:assert/strict';
import { Clock, placeVoice } from '../../src/app/clock.js';

// Auto's placement and the output delay (src/app/clock.js)
test('auto: the heads on the CPU while it has room, else the GPU; the plates on the GPU; no GPU, all CPU', () => {
  const head = { prefer: 'cpu', cpuCost: 0.3 }, plate = { prefer: 'gpu' };
  assert.equal(placeVoice(head, 'auto', true, () => true), 'cpu');
  assert.equal(placeVoice(head, 'auto', true, () => false), 'gpu');
  assert.equal(placeVoice(plate, 'auto', true, () => true), 'gpu');
  assert.equal(placeVoice(head, 'gpu', true, () => true), 'gpu');
  assert.equal(placeVoice(plate, 'cpu', true, () => false), 'cpu', 'a choice made is kept');
  assert.equal(placeVoice(plate, 'auto', false), 'cpu');
});

test('clock: the delay is the mix\'s lead and a little, or the GPU\'s look-ahead on top of the lead', () => {
  const audio = { sampleRate: 48000, mix: { ahead: 960 } }, c = new Clock(audio);
  assert.ok(Math.abs(c.delay - (0.02 + 0.005)) < 1e-12, String(c.delay));
  c.frame(0, [{ backend: 'gpu' }]);
  assert.ok(Math.abs(c.delay - (0.02 + 0.04)) < 1e-12, String(c.delay));
  audio.mix.ahead = 1920;   // the mix keeps further ahead (it ran dry): every voice waits as much longer
  assert.ok(Math.abs(c.delay - (0.04 + 0.04)) < 1e-12, String(c.delay));
});
