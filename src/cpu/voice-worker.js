/**
 * A worker thread for one CPU voice (src/cpu/sim.js), so that the instruments of a kit simulate side by side on
 * the CPU's cores rather than one after another in the audio thread. It produces the voice's samples a little
 * ahead of playback and sends them over a port straight to its player in the audio worklet (a 'port' voice in
 * src/cpu/worklet.js), which says after every block how far playback has got.
 *
 * From the page: init {bytes (the WebAssembly module), rate (the sound card's), port}; voice {kind, ...setup}
 * (adds or replaces the voice); and the voice's own messages (see sim.js). To the page: the voice's reports (vis).
 */
import { GridVoice, KickVoice, StringVoice } from './sim.js';

const BLOCK = 128;
const AHEAD = { start: 512, max: 4096, up: 256, down: 64, calm: 3000 };   // samples kept ahead of playback

let module, rate, port, voice = null;
let made = 0, played = 0, playAt = 0;   // samples sent; samples played by audio time playAt (when sample `played` plays)
let ahead = AHEAD.start, lastUnder = 0, idle = false;
let heard = false, early = [];   // until the player first reports, the audio clock is unknown: timed messages wait
const block = new Float32Array(BLOCK);
const post = (m) => self.postMessage(m);
// audio time at which the next sample made plays
const host = { rate: 48000, now: () => playAt + (made - played) / rate };

self.onmessage = (e) => {
  const d = e.data;
  try {
    if (d.t === 'init') {
      module = new WebAssembly.Module(d.bytes); rate = host.rate = d.rate;
      port = d.port; port.onmessage = (m) => fromPlayer(m.data);
    } else if (d.t === 'voice') {
      const inst = new WebAssembly.Instance(module);
      voice = d.kind === 'kick' ? new KickVoice('w', post, inst, d, host) : d.kind === 'strings' ? new StringVoice('w', post, inst, d, host) : new GridVoice('w', post, inst, d, host);
    } else if (d.t === 'bench') {   // the benchmark: n blocks as fast as they come, nothing sent
      const t0 = performance.now();
      for (let i = 0; i < d.n; i++) { block.fill(0); voice.mixInto(block, BLOCK); }
      post({ t: 'bench', ms: performance.now() - t0 });
    } else if (d.at != null && !heard) early.push(d);
    else voice?.onMessage(d);
  } catch (err) { post({ t: 'err', m: String(err?.stack || err) }); }
};

function fromPlayer(d) {
  const now = performance.now();
  if (d.t === 'under') {
    if (now - lastUnder > 250) ahead = Math.min(AHEAD.max, ahead + AHEAD.up);
    lastUnder = now; return;
  }
  if (d.t !== 'played') return;
  played = d.C; playAt = d.T;
  if (!heard) { heard = true; if (made < played) made = played; for (const m of early.splice(0)) voice?.onMessage(m); }
  if (now - lastUnder > AHEAD.calm && ahead > AHEAD.start) { ahead = Math.max(AHEAD.start, ahead - AHEAD.down); lastUnder = now - AHEAD.calm / 2; }
  if (made < played) made = played;   // a gap (it slept, or ran late): carry on from now
  if (!voice) return;
  // asleep: nothing to send; still one pass a block, so it keeps reporting
  if (voice.asleep && voice.fn === 0) {
    if (!idle) { port.postMessage({ t: 'idle' }); idle = true; }
    voice.mixInto(block, BLOCK); return;
  }
  const n = Math.floor(Math.max(0, played + ahead - made) / BLOCK);
  if (!n) return;
  const out = new Float32Array(n * BLOCK);
  for (let i = 0; i < n; i++) {
    block.fill(0); voice.mixInto(block, BLOCK);
    out.set(block, i * BLOCK);
  }
  made += out.length; idle = false;
  port.postMessage({ t: 'samples', s: out }, [out.buffer]);
}
