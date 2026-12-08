/**
 * A worker thread for CPU voices (src/cpu/sim.js), so that the instruments of a kit simulate side by side on the
 * CPU's cores rather than one after another in the audio thread. A thread of the page's pool (src/app/pool.js)
 * holds one voice or several (when there are more voices than cores to give them), each in a slot of its own:
 * it produces the voice's samples a little ahead of playback and sends them over the slot's port straight to its
 * player in the audio worklet (a 'port' voice in src/cpu/worklet.js), which says after every block how far
 * playback has got.
 *
 * From the page: init {bytes (the WebAssembly module), rate (the sound card's), port?}; open {slot, port};
 * close {slot}; voice {slot, kind, ...setup} (adds or replaces the slot's voice); and the voices' own messages
 * (see sim.js), each with its slot. A message with no slot is for slot 0 (init's port: one voice, as the
 * benchmark uses it). To the page: the voices' reports (vis), each with its slot.
 */
import { SIM_VOICES } from './sim.js';

const BLOCK = 128;
const AHEAD = { start: 512, max: 4096, up: 256, down: 64, calm: 3000 };   // samples kept ahead of playback

let module, rate = 48000;
const slots = new Map();
const block = new Float32Array(BLOCK);

class Slot {
  constructor(id, port) {
    this.id = id; this.port = port; this.voice = null;
    this.made = 0; this.played = 0; this.playAt = 0;   // samples sent; samples played by audio time playAt
    this.ahead = AHEAD.start; this.lastUnder = 0; this.idle = false;
    this.heard = false; this.early = [];               // until the player first reports, timed messages wait
    // audio time at which the next sample made plays
    this.host = { rate, now: () => this.playAt + (this.made - this.played) / rate };
    this.post = (m) => self.postMessage({ ...m, slot: id });
    port.onmessage = (m) => { try { this.fromPlayer(m.data); } catch (err) { this.post({ t: 'err', m: String(err?.stack || err) }); } };
  }
  close() { this.port.close(); this.voice = null; }
  setVoice(d) {
    const Sim = SIM_VOICES[d.kind];
    if (!Sim) throw new Error(`unknown voice kind ${d.kind}`);
    this.voice = new Sim('w', this.post, new WebAssembly.Instance(module), d, this.host);
  }
  onMessage(d) {
    if (d.at != null && !this.heard) this.early.push(d);
    else this.voice?.onMessage(d);
  }
  bench(n) {
    const t0 = performance.now();
    for (let i = 0; i < n; i++) { block.fill(0); this.voice.mixInto(block, BLOCK); }
    this.post({ t: 'bench', ms: performance.now() - t0 });
  }
  fromPlayer(d) {
    const now = performance.now();
    if (d.t === 'under') {
      if (now - this.lastUnder > 250) this.ahead = Math.min(AHEAD.max, this.ahead + AHEAD.up);
      this.lastUnder = now; return;
    }
    if (d.t !== 'played') return;
    this.played = d.C; this.playAt = d.T;
    if (!this.heard) { this.heard = true; if (this.made < this.played) this.made = this.played; for (const m of this.early.splice(0)) this.voice?.onMessage(m); }
    if (now - this.lastUnder > AHEAD.calm && this.ahead > AHEAD.start) { this.ahead = Math.max(AHEAD.start, this.ahead - AHEAD.down); this.lastUnder = now - AHEAD.calm / 2; }
    if (this.made < this.played) this.made = this.played;   // a gap (it slept, or ran late): carry on from now
    const v = this.voice;
    if (!v) return;
    // asleep: nothing to send; still one pass a block, so it keeps reporting
    if (v.asleep && v.fn === 0) {
      if (!this.idle) { this.port.postMessage({ t: 'idle' }); this.idle = true; }
      v.mixInto(block, BLOCK); return;
    }
    const n = Math.floor(Math.max(0, this.played + this.ahead - this.made) / BLOCK);
    if (!n) return;
    const out = new Float32Array(n * BLOCK);
    for (let i = 0; i < n; i++) {
      block.fill(0); v.mixInto(block, BLOCK);
      out.set(block, i * BLOCK);
    }
    this.made += out.length; this.idle = false;
    this.port.postMessage({ t: 'samples', s: out }, [out.buffer]);
  }
}

self.onmessage = (e) => {
  const d = e.data, id = d.slot ?? 0;
  try {
    if (d.t === 'init') {
      module = new WebAssembly.Module(d.bytes); rate = d.rate;
      if (d.port) slots.set(0, new Slot(0, d.port));
    } else if (d.t === 'open') slots.set(id, new Slot(id, d.port));
    else if (d.t === 'close') { slots.get(id)?.close(); slots.delete(id); }
    else if (d.t === 'voice') slots.get(id).setVoice(d);
    else if (d.t === 'bench') slots.get(id).bench(d.n);
    else slots.get(id)?.onMessage(d);
  } catch (err) { self.postMessage({ t: 'err', slot: id, m: String(err?.stack || err) }); }
};
