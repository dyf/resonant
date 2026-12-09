/**
 * When a voice may sleep (stop simulating until a message could make it sound again): once its output has stayed
 * under SILENT for SLEEP_AFTER seconds with nothing pushing it (a hit under way, a finger, a beater on the head).
 * One rule for every voice, wherever it simulates (src/cpu/sim.js, src/core/voices.js).
 */
export const SILENT = 1e-5;       // output below this (about -100 dB of a full hit) counts as silence
export const SLEEP_AFTER = 0.5;   // seconds of silence, with nothing pushing, before a voice sleeps

/** The loudest of the first n samples of x. */
export function peakOf(x, n = x.length) {
  let p = 0; for (let i = 0; i < n; i++) p = Math.max(p, Math.abs(x[i]));
  return p;
}

/** Seconds of silence after `seconds` more output whose peak was `peak` (back to 0 on any sound or push). */
export const quietAfter = (quiet, peak, seconds, pushing) => (peak < SILENT && !pushing ? quiet + seconds : 0);
