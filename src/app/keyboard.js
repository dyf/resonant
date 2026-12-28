/**
 * The piano's keyboard on the page: where its 88 keys are drawn, which one a point is on, and which the computer's keys play.
 * Pitches are MIDI notes. A keyboard's rect { x, y, w, h } (CSS px) holds the strings above (STRINGS of its height) and the
 * keys below; a black key covers BLACK of a white one's length.
 */
export const LOW = 21, HIGH = 108;
export const STRINGS = 0.34;
const BLACK = 0.62, WHITES = 52;
export const isBlack = (pitch) => [1, 3, 6, 8, 10].includes(pitch % 12);
/** How many white keys are left of a key. */
const whitesBefore = (pitch) => { let n = 0; for (let p = LOW; p < pitch; p++) if (!isBlack(p)) n++; return n; };

/** Every key: { pitch, black, x, y, w, h }, the white ones first (the black ones lie over them). */
export function keyRects({ x, y, w, h }) {
  const one = w / WHITES, top = y + h * STRINGS, long = h * (1 - STRINGS), out = [];
  for (const black of [false, true]) {
    for (let p = LOW; p <= HIGH; p++) {
      if (isBlack(p) !== black) continue;
      const at = x + whitesBefore(p) * one;
      out.push(black ? { pitch: p, black, x: at - one * 0.3, y: top, w: one * 0.6, h: long * BLACK } : { pitch: p, black, x: at, y: top, w: one, h: long });
    }
  }
  return out;
}
/** The key at (px, py): { pitch, vel } (struck harder the nearer its front edge it is pressed), or null. */
export function keyAt(px, py, rect) {
  const on = (k) => px >= k.x && px < k.x + k.w && py >= k.y && py <= k.y + k.h;
  const k = keyRects(rect).reverse().find(on);
  return k ? { pitch: k.pitch, vel: 0.25 + 0.7 * ((py - k.y) / k.h) } : null;
}
/** The keyboard alone in a view W by H: as wide as it goes, a real one's shape or a little deeper. */
export function wholeKeyboard(W, H) {
  const w = W * 0.96, h = Math.min(H * 0.6, w * 0.24);
  return { x: (W - w) / 2, y: (H - h) / 2, w, h };
}

/** The computer's keys while the piano is on show: two rows of white keys with their black ones above, from C3 and from C4. */
export const PIANO_KEYS = Object.fromEntries([
  [48, ['KeyZ', 'KeyS', 'KeyX', 'KeyD', 'KeyC', 'KeyV', 'KeyG', 'KeyB', 'KeyH', 'KeyN', 'KeyJ', 'KeyM', 'Comma', 'KeyL', 'Period', 'Semicolon', 'Slash']],
  [60, ['KeyQ', 'Digit2', 'KeyW', 'Digit3', 'KeyE', 'KeyR', 'Digit5', 'KeyT', 'Digit6', 'KeyY', 'Digit7', 'KeyU', 'KeyI', 'Digit9', 'KeyO', 'Digit0', 'KeyP']],
].flatMap(([from, codes]) => codes.map((c, i) => [c, from + i])));
