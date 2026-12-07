import { test } from 'node:test';
import assert from 'node:assert/strict';
import { MidiIn } from '../../src/app/midi.js';

const collect = () => {
  const got = [];
  const m = new MidiIn({
    play: (inst, vel, ms, where) => got.push(['play', inst, +vel.toFixed(3), ms, where]),
    pedal: (p, fast) => got.push(['pedal', +p.toFixed(3), fast]),
    chick: (ms) => got.push(['chick', ms]),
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
  send([0x99, 51, 127], 50);    // ride: further in, a little softer
  send([0x89, 38, 0], 60);      // note off: nothing
  send([0x99, 38, 0], 70);      // note on at velocity 0 is a note off
  send([0x99, 99, 127], 80);    // not a drum note
  assert.deepEqual(got.map((g) => g.slice(0, 4)), [
    ['play', 'kick', 1, 10], ['play', 'drum', 0.504, 20], ['play', 'hihat', 0.787, 30],
    ['play', 'cymbal', 1, 40], ['play', 'cymbal', 0.8, 50],
  ]);
  assert.deepEqual(got[4][4], [0.45, 0.1]);
});

test('MIDI: the hi-hat pedal follows controller 4, fast when it jumps; the pedal note is a chick', () => {
  const { got, send } = collect();
  send([0xb9, 4, 0]); send([0xb9, 4, 20]); send([0xb9, 4, 127]);
  send([0x99, 44, 90], 5);
  assert.deepEqual(got, [['pedal', 0, false], ['pedal', 0.157, false], ['pedal', 1, true], ['chick', 5]]);
});
