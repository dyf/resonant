/** The piano's keyboard on the page (src/app/keyboard.js), and the MIDI that plays it (src/app/midi.js). */
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { HIGH, LOW, PIANO_KEYS, isBlack, keyAt, keyRects, wholeKeyboard } from '../../src/app/keyboard.js';
import { MidiIn } from '../../src/app/midi.js';

const RECT = { x: 10, y: 20, w: 520, h: 100 };

test('keyboard: 88 keys, 52 of them white, side by side over the whole width', () => {
  const keys = keyRects(RECT), white = keys.filter((k) => !k.black);
  assert.equal(keys.length, 88);
  assert.equal(white.length, 52);
  assert.deepEqual(keys.map((k) => k.pitch).sort((a, b) => a - b), Array.from({ length: 88 }, (_, i) => LOW + i));
  white.forEach((k, i) => assert.ok(Math.abs(k.x - (RECT.x + 10 * i)) < 1e-9));
  assert.ok(Math.abs(white.at(-1).x + white.at(-1).w - (RECT.x + RECT.w)) < 1e-9);
  assert.equal(white.at(-1).pitch, HIGH);
});

test('keyboard: a point is on the key drawn there, a black one over the white', () => {
  for (const k of keyRects(RECT)) {
    const at = keyAt(k.x + k.w / 2, k.y + k.h * (k.black ? 0.5 : 0.95), RECT);
    assert.equal(at.pitch, k.pitch);
    assert.equal(k.black, isBlack(k.pitch));
  }
  const c = keyRects(RECT).find((k) => k.pitch === 60);
  assert.ok(keyAt(c.x + 4, c.y + 60, RECT).vel > keyAt(c.x + 4, c.y + 50, RECT).vel, 'harder nearer the front');
  assert.equal(keyAt(300, 25, RECT), null, 'the strings are not keys');
  assert.equal(keyAt(5, 100, RECT), null);
  assert.equal(keyAt(300, 130, RECT), null);
});

test('keyboard: alone, it fits its view', () => {
  for (const [w, h] of [[1200, 700], [400, 800], [1600, 200]]) {
    const r = wholeKeyboard(w, h);
    assert.ok(r.x >= 0 && r.y >= 0 && r.x + r.w <= w && r.y + r.h <= h, `${w} by ${h}`);
  }
});

test("keyboard: the computer's keys: two rows, white and black where a piano's are", () => {
  assert.deepEqual(['KeyZ', 'KeyS', 'KeyX', 'KeyM', 'KeyQ', 'Digit2', 'KeyP'].map((c) => PIANO_KEYS[c]), [48, 49, 50, 59, 60, 61, 76]);
  for (const [code, p] of Object.entries(PIANO_KEYS)) {
    const upper = 'QWERTYUIOP'.split('').map((c) => `Key${c}`).includes(code) || code.startsWith('Digit');
    if (upper) assert.equal(code.startsWith('Digit'), isBlack(p), code);
  }
});

test('midi: the piano has channel 3, any channel with a piano program, and any that it is on show for', () => {
  const seen = [];
  let show = null;
  const m = new MidiIn({ gesture: (piece, e) => seen.push([piece, e]), status() {}, takes: () => show });
  const send = (...data) => m.message({ data, timeStamp: 0 });
  const last = () => seen.at(-1);
  send(0x92, 60, 100); assert.equal(last()[0], 'piano');
  send(0x90, 40, 100); assert.equal(last()[0], 'bass');
  show = 'piano';
  send(0x90, 64, 100); assert.equal(last()[0], 'piano');
  send(0x80, 40, 0); assert.deepEqual([last()[0], last()[1].on], ['bass', false], 'let go where it was played');
  show = null;
  send(0x80, 64, 0); assert.equal(last()[0], 'piano');
  send(0xc4, 0); send(0x94, 50, 90); assert.equal(last()[0], 'piano');
  send(0xc4, 33); send(0x94, 50, 90); assert.equal(last()[0], 'bass', 'a bass program again');
  for (const [cc, which] of [[64, 'sustain'], [66, 'sostenuto'], [67, 'soft']]) {
    send(0xb2, cc, 127);
    assert.deepEqual(last(), ['piano', { gesture: 'pedal', which, value: 1 }]);
  }
  const n = seen.length;
  send(0xe2, 0, 0x60); send(0xb2, 1, 90);
  assert.equal(seen.length, n, 'it does not bend');
  send(0x99, 38, 100); assert.equal(last()[0], 'snare');
});
