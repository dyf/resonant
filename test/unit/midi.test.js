import { test } from 'node:test';
import assert from 'node:assert/strict';
import { MidiIn } from '../../src/app/midi.js';

const collect = () => {
  const got = [];
  // MIDI arrives as gesture events (instruments/gestures.js) for the kit's pieces
  const m = new MidiIn({
    gesture: (piece, e, ms) => {
      if (e.gesture === 'strike') got.push(['play', piece, +e.vel.toFixed(3), ms, e.u]);
      else if (e.gesture === 'pedal') got.push(['pedal', piece, +e.value.toFixed(3), e.fast]);
      else got.push([e.gesture, piece, e.down, ms]);
    },
    status: () => {},
  });
  return { m, got, send: (bytes, ms = 0) => m.message({ data: bytes, timeStamp: ms }) };
};

test('MIDI: General MIDI drum notes play the kit with their velocity and time', () => {
  const { got, send } = collect();
  send([0x99, 36, 127], 10);    // kick, channel 10
  send([0x99, 38, 64], 20);     // snare
  send([0x99, 42, 100], 30);    // closed hi-hat
  send([0x99, 49, 127], 40);    // crash
  send([0x99, 51, 127], 50);    // ride: a little softer
  send([0x89, 38, 0], 60);      // note off: nothing
  send([0x99, 38, 0], 70);      // note on at velocity 0 is a note off
  send([0x99, 99, 127], 80);    // not a drum note
  assert.deepEqual(got.map((g) => g.slice(0, 4)), [
    ['play', 'kick', 1, 10], ['play', 'snare', 0.504, 20], ['play', 'hihat', 0.787, 30],
    ['play', 'crash', 1, 40], ['play', 'ride', 0.85, 50],
  ]);
  assert.equal(got[4][4], null);   // where the ride is played, unless a note says otherwise
});

test('MIDI: the hi-hat pedal follows controller 4, fast when it jumps; the pedal note is the foot down and up', () => {
  const { got, send } = collect();
  send([0xb9, 4, 0]); send([0xb9, 4, 20]); send([0xb9, 4, 127]);
  send([0x99, 44, 90], 5);
  assert.deepEqual(got, [['pedal', 'hihat', 0, false], ['pedal', 'hihat', 0.157, false], ['pedal', 'hihat', 1, true],
    ['foot', 'hihat', true, 5], ['foot', 'hihat', false, 95]]);   // the pedal note: the foot down, then up
});
