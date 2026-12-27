/** The session's longest scores, as session.test.js's (in a file of their own, for a machine of their own on GitHub). */
import { describe, test } from 'node:test';
import { readFileSync } from 'node:fs';
import { join } from 'node:path';
import { ROOT, skip } from '../engine.js';
import { hit, same } from './session-scores.js';

describe('session: long scores', { concurrency: true }, () => {
test('session: the groove example', { skip, timeout: 900000 }, async () => {
  const score = JSON.parse(readFileSync(join(ROOT, 'examples', 'groove.json'), 'utf8'));
  await same('groove', { ...score, seconds: 2.5 });
});

test('session: cymbals made as the other kind mid-score, and ties in time', { skip, timeout: 900000 }, async () => {
  // each rebuilt as another plate on a grid of the same size: it starts from rest
  const ties = ['kick', 'snare', 'hihat', 'tom1', 'floor', 'crash', 'drum'].flatMap((p) => [0.3, 0.35, 0.4, 0.45, 0.5, 0.55, 0.6, 0.65].map((v) => hit(0.6, p, v)));
  await same('kinds', {
    seconds: 2.4, seed: 21, kit: { ride: {}, crash: {} },
    events: [
      hit(0, 'ride', 0.6), { t: 0.3, piece: 'ride', set: { shape: 'crash' } }, hit(0.35, 'ride', 0.5),
      { t: 0.5, piece: 'crash', set: { shape: 'ride' } }, hit(0.55, 'crash', 0.4),
      ...ties,   // events at one time keep the score's order (they draw the scatter in turn)
    ],
  });
});
});
