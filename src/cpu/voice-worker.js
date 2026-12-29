/**
 * A worker thread for CPU voices, so that the instruments of a kit simulate side by side on the CPU's cores rather
 * than one after another in the audio thread. A thread of the page's pool (src/app/pool.js) holds one voice or
 * several (when there are more voices than cores to give them), each in a slot of its own: the engine's WebAssembly
 * (runtime/engine/engine.cpp en_sim_*, through src/engine/host.js) simulates it a little ahead of playback, and its
 * samples go over the slot's port straight to its player in the audio worklet (a port voice there,
 * src/cpu/worklet.js), which says after every block how far playback has got.
 *
 * From the page: init {bytes (engine.wasm), rate (the sound card's), port?}; open {slot, port}; close {slot};
 * b {slot, b} (the session's message for the slot's voice: its setup, or a message to it; wire.hpp ToMix); bench
 * {slot, n}. A message with no slot is for slot 0 (init's port: one voice, as the benchmark uses it). To the page:
 * vis {slot, load, b} (the voice's report: wire.hpp FromMix), bench {slot, ms, worst, peak}, err.
 */
import { Engine, head, MIX } from '../engine/host.js';

const BLOCK = 128;
const AHEAD = { start: 512, max: 4096, up: 256, down: 64, calm: 3000 };   // samples kept ahead of playback

let en = null, rate = 48000;
const slots = new Map();

class Slot {
  constructor(id, port) {
    this.id = id; this.port = port; this.sim = en.x.en_sim_new(rate); this.has = false;
    this.made = 0; this.played = 0; this.playAt = 0;   // samples sent; samples played by audio time playAt
    this.ahead = AHEAD.start; this.lastUnder = 0; this.idle = false;
    this.heard = false; this.early = [];               // until the player first reports, messages to the voice wait
    this.post = (m, transfer) => self.postMessage({ ...m, slot: id }, transfer ?? []);
    port.onmessage = (m) => { try { this.fromPlayer(m.data); } catch (err) { this.post({ t: 'err', m: String(err?.stack || err) }); } };
  }
  close() { this.port.close(); en.x.en_sim_free(this.sim); this.sim = 0; }
  /** Audio time at which the next sample made plays. */
  now() { return this.playAt + (this.made - this.played) / rate; }
  receive(b) {
    en.x.en_sim_now(this.sim, this.now());
    en.with([b], (p, n) => en.check(en.x.en_sim_receive(this.sim, p, n)));
    this.reports();
  }
  onMessage(b) {
    // its setup at once; what it is told waits until the player has said when it is (the events' times count from then)
    if (head(b).kind === MIX.voice) { this.has = true; this.receive(b); }
    else if (!this.heard) this.early.push(b);
    else this.receive(b);
  }
  reports() {
    const load = en.x.en_sim_load(this.sim);
    for (const b of en.out()) this.post({ t: 'vis', load, b }, [b.buffer]);
  }
  make(n) {
    en.x.en_sim_now(this.sim, this.now());
    const q = en.check(en.x.en_sim_make(this.sim, n));
    const wide = en.x.en_sim_wide(this.sim), out = en.f32.slice(q / 4, q / 4 + n * BLOCK * (wide ? 2 : 1));   // (a wide voice's: both channels)
    this.reports();
    return out;
  }
  bench(n) {
    if (!this.heard) { this.heard = true; for (const b of this.early.splice(0)) this.receive(b); }   // no player: it is now
    const at = [performance.now()], outs = [];
    for (let i = 0; i < n; i++) { outs.push(this.make(1)); at.push(performance.now()); }
    // the slowest stretch as long as what is kept ahead of playback: longer than that sound lasts, and it is a dropout
    const stretch = AHEAD.start / BLOCK;
    let worst = 0, peak = 0;
    for (let i = stretch; i <= n; i++) worst = Math.max(worst, at[i] - at[i - stretch]);
    for (const out of outs) for (const v of out) peak = Math.max(peak, Math.abs(v));
    this.post({ t: 'bench', ms: at[n] - at[0], worst: worst / stretch * n, peak });   // (worst: had they all been as slow)
  }
  fromPlayer(d) {
    const now = performance.now();
    if (d.t === 'under') {
      if (now - this.lastUnder > 250) this.ahead = Math.min(AHEAD.max, this.ahead + AHEAD.up);
      this.lastUnder = now; return;
    }
    if (d.t !== 'played') return;
    this.played = d.C; this.playAt = d.T;
    if (!this.heard) { this.heard = true; if (this.made < this.played) this.made = this.played; for (const b of this.early.splice(0)) this.receive(b); }
    if (now - this.lastUnder > AHEAD.calm && this.ahead > AHEAD.start) { this.ahead = Math.max(AHEAD.start, this.ahead - AHEAD.down); this.lastUnder = now - AHEAD.calm / 2; }
    if (this.made < this.played) this.made = this.played;   // a gap (it slept, or ran late): carry on from now
    if (!this.has) return;
    // asleep: nothing to send; still one pass a block, so it keeps reporting
    if (en.x.en_sim_idle(this.sim)) {
      if (!this.idle) { this.port.postMessage({ t: 'idle' }); this.idle = true; }
      this.make(1); return;
    }
    const n = Math.floor(Math.max(0, this.played + this.ahead - this.made) / BLOCK);
    if (!n) return;
    const out = this.make(n);
    this.made += n * BLOCK; this.idle = false;
    this.port.postMessage({ t: 'samples', s: out, wide: out.length > n * BLOCK }, [out.buffer]);
  }
}

self.onmessage = (e) => {
  const d = e.data, id = d.slot ?? 0;
  try {
    if (d.t === 'init') {
      en = new Engine(new WebAssembly.Module(d.bytes)); rate = d.rate;
      if (d.port) slots.set(0, new Slot(0, d.port));
    } else if (d.t === 'open') slots.set(id, new Slot(id, d.port));
    else if (d.t === 'close') { slots.get(id)?.close(); slots.delete(id); }
    else if (d.t === 'b') slots.get(id)?.onMessage(d.b);
    else if (d.t === 'bench') slots.get(id).bench(d.n);
  } catch (err) { self.postMessage({ t: 'err', slot: id, m: String(err?.stack || err) }); }
};
