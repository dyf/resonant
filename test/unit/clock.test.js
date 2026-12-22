/** The page's clock (src/app/clock.js): when a gesture sounds. */
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { Clock, CPU_DELAY } from '../../src/app/clock.js';

test('a gesture sounds one output delay after it is made', () => {
  const audio = { ready: false, now: 0 }, clock = new Clock(audio);
  assert.equal(clock.at(), null, 'no time before the sound starts');
  Object.assign(audio, { ready: true, now: 2 });
  assert.equal(clock.at(), 2 + CPU_DELAY);
});

test('gestures keep their order when the output delay shrinks between them', () => {
  const audio = { ready: true, now: 2 }, clock = new Clock(audio);
  clock.frame(0, [{ backend: 'gpu' }]);
  const on = clock.at();
  audio.now = 2.002;
  clock.frame(0, [{ backend: 'cpu' }]);   // Auto moved the last GPU voice: 40 ms to 15
  assert.ok(audio.now + clock.delay < on, 'the delay shrank by more than the time between them');
  assert.equal(clock.at(), on, 'the release: with its note, not before it');
  audio.now = 2.1;
  assert.equal(clock.at(), 2.1 + CPU_DELAY, 'and the new delay from then on');
});
