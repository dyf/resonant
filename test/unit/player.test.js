/** The page's song player (src/app/player.js) against a clock of its own: what it gives the voices, and when. */
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { Player } from '../../src/app/player.js';

/** A player whose clock the test moves; got: what it gave, with when. */
function rig(delay = 0.04) {
  const r = { now: 10, got: [], changes: 0 };
  r.player = new Player({
    now: () => r.now, delay: () => delay,
    gesture: (e, at) => r.got.push({ ...e, at, given: r.now }),
    set: (piece, values, at) => r.got.push({ piece, set: values, at, given: r.now }),
    changed: () => { r.changes++; },
  });
  r.run = (until, step = 0.02) => { while (r.now < until - 1e-9) { r.now += step; r.player.tick(); } };
  return r;
}

test('player: every event once, at its time, before it is due', () => {
  const r = rig(), events = Array.from({ length: 50 }, (_, i) => ({ t: i * 0.06, piece: 'snare', gesture: 'strike', vel: 0.5 }));
  r.player.play({ events: [...events].reverse() }, 10.2);
  r.run(16);
  assert.equal(r.got.length, 50);
  r.got.forEach((e, i) => {
    assert.ok(Math.abs(e.at - (10.2 + i * 0.06)) < 1e-9, `event ${i} at ${e.at}`);
    assert.ok(e.at - e.given > 0.09 && e.at - e.given < 0.13, `event ${i} given ${(e.at - e.given).toFixed(3)} s ahead`);
  });
  assert.ok(!r.player.playing, 'over, two seconds after its last event');
  assert.equal(r.changes, 2);
});

test('player: what a voice does when told (pedal, foot, settings) waits until it is due', () => {
  const r = rig();
  r.player.play({ events: [{ t: 1, piece: 'hihat', gesture: 'pedal', value: 1 }, { t: 1, piece: 'hihat', gesture: 'strike' }, { t: 1, piece: 'snare', set: { tension: 0.2 } }] }, 10);
  r.run(13.5);
  const ahead = (f) => { const e = r.got.find(f); return e.at - e.given; };
  assert.ok(ahead((e) => e.gesture === 'pedal') <= 0.04 && ahead((e) => e.set) <= 0.04);
  assert.ok(ahead((e) => e.gesture === 'strike') > 0.09);
});

test('player: stopping lets go of what is held, after what was already given, and gives nothing more', () => {
  const r = rig();
  r.player.play({ events: [
    { t: 0, piece: 'bass', gesture: 'note', on: true, pitch: 40 }, { t: 0, piece: 'guitar', gesture: 'chord', on: true, frets: [0, 2, 2, null, null, null] },
    { t: 0, piece: 'guitar', gesture: 'note', on: true, pitch: 60 }, { t: 0.2, piece: 'guitar', gesture: 'note', on: false, pitch: 60 },
    { t: 0.5, piece: 'bass', gesture: 'note', on: true, pitch: 43 }, { t: 3, piece: 'kick', gesture: 'strike' },
  ] }, 10);
  r.run(10.4);
  const before = r.got.length, last = Math.max(...r.got.map((e) => e.at));
  r.player.stop();
  const offs = r.got.slice(before);
  assert.deepEqual(offs.map((e) => [e.piece, e.gesture, e.pitch, e.on]), [['bass', 'note', 40, false], ['guitar', 'chord', undefined, false], ['bass', 'note', 43, false]]);
  assert.ok(offs.every((e) => e.at >= last));
  r.run(14);
  assert.equal(r.got.length, before + 3);
});

test('player: after the page was held up, strokes long past are left out, letting go is not', () => {
  const r = rig();
  r.player.play({ events: [{ t: 0, piece: 'bass', gesture: 'note', on: true, pitch: 40 }, { t: 1, piece: 'kick', gesture: 'strike' },
    { t: 1, piece: 'bass', gesture: 'note', on: false, pitch: 40 }, { t: 3, piece: 'snare', gesture: 'strike' }] }, 10);
  r.run(10.1);
  r.now = 12.5;
  r.run(13.1);
  assert.deepEqual(r.got.map((e) => `${e.piece} ${e.gesture} ${e.on ?? ''}`.trim()), ['bass note true', 'bass note false', 'snare strike']);
});
