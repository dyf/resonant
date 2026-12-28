/**
 * MIDI input (Web MIDI): an electronic drum kit plays the simulated kit.
 *
 * Notes follow the General MIDI drum map, which e-kits send by default: kick, snare, toms,
 * hi-hat (closed, pedal, open), crash and ride; the pieces' notes and controllers are in kit.js. Velocity is the stroke's strength. The hi-hat pedal's
 * position arrives as controller 4 (foot controller), 0 open to 127 closed; kits that send only the pedal note
 * (44) get a quick chick instead.
 *
 * Events carry their own time stamps; each is placed on the audio clock at its time plus a fixed delay, so
 * strokes keep their spacing exactly instead of moving with when the page happened to see them.
 */

import { midiMap } from '../core/kit.js';

const CHICK_MS = 90;   // a pedal note (no position controller): the foot down this long, then up

/**
 * on.gesture(piece, e, ms): a gesture event (instruments/gestures.js) for a piece of the kit, played at ms on the
 * performance clock; on.status(text); on.takes(channel): the piece that takes a channel's notes just now, over the map's
 * (the piano while it is on show), or null. map: from the kit (kit.js midiMap): notes and controllers to gestures.
 */
export class MidiIn {
  constructor(on, map = midiMap()) { this.on = on; this.map = map; this.access = null; this.inputs = []; this.last = new Map(); this.held = new Map(); this.programs = new Map(); }

  /** Ask for MIDI (needs a click: the browser may ask the user). Resolves with a line for the status. */
  async connect() {
    if (!navigator.requestMIDIAccess) return this.on.status('This browser has no Web MIDI. Chrome and Edge have it.');
    try { this.access = await navigator.requestMIDIAccess(); } catch (e) {
      return this.on.status(`MIDI was refused (${e.name}). In an embedded page the frame may not allow it: download the page and open it directly.`);
    }
    this.access.onstatechange = () => this.listen();
    this.listen();
  }
  listen() {
    for (const i of this.inputs) i.onmidimessage = null;
    this.inputs = [...this.access.inputs.values()];
    for (const i of this.inputs) i.onmidimessage = (e) => this.message(e);
    this.on.status(this.inputs.length ? `MIDI: ${this.inputs.map((i) => i.name).join(', ')}. Play the kit.` : 'MIDI is on, but no device is connected. Plug in the kit.');
  }
  message(e) {
    const [st, a, b] = e.data, kind = st & 0xf0, ms = e.timeStamp, ch = st & 0x0f;
    if (kind === 0xc0) { this.programs.set(ch, a); return; }
    // the melodic instruments take notes on their channels (the guitar 2, the piano 3, the bass the rest but the drums' 10);
    // General MIDI's first eight programs are pianos on any channel
    const { piano, pedals } = this.map, own = ch !== 9 && (this.programs.get(ch) < 8 ? piano : this.on.takes?.(ch));
    let mel = own || this.map.melodic?.(ch);
    if (mel && (kind === 0x90 || kind === 0x80)) {
      const k = ch * 128 + a, on = kind === 0x90 && b > 0;   // let go where it was played, whatever is on show by then
      if (on) this.held.set(k, mel); else { mel = this.held.get(k) ?? mel; this.held.delete(k); }
      this.on.gesture(mel, { gesture: 'note', on: kind === 0x90 && b > 0, pitch: a, vel: b / 127 }, ms);
      return;
    }
    if (mel && mel === piano) {
      if (kind === 0xb0 && pedals.has(a)) { this.on.gesture(mel, { gesture: 'pedal', which: pedals.get(a), value: b / 127 }, ms); return; }
      if (kind === 0xe0 || (kind === 0xb0 && a === 1)) return;   // (it can't bend)
    }
    // the pitch wheel bends (two semitones either way), the mod wheel (CC 1) adds vibrato, on that channel's strings
    if (mel && (kind === 0xe0 || (kind === 0xb0 && a === 1))) {
      const k = (this.wheels ??= new Map()).get(ch) ?? { semis: 0, vib: 0 };
      if (kind === 0xe0) k.semis = ((((b << 7) | a) - 8192) / 8192) * 2; else k.vib = (b / 127) * 0.6;
      this.wheels.set(ch, k);
      this.on.gesture(mel, { gesture: 'bend', semis: k.semis, vib: k.vib }, ms);
      return;
    }
    if (kind === 0x90 && b > 0) {
      const m = this.map.notes.get(a); if (!m) return;
      if (m.gesture === 'foot') {   // a pedal note: a quick chick
        this.on.gesture(m.piece, { gesture: 'foot', down: true }, ms);
        this.on.gesture(m.piece, { gesture: 'foot', down: false }, ms + CHICK_MS);
        return;
      }
      this.on.gesture(m.piece, { gesture: m.gesture, u: m.where, vel: Math.min(1, (b / 127) * m.scale) }, ms);
    } else if (kind === 0xb0) {
      const m = this.map.cc.get(a); if (!m) return;
      // a pedal's travel: a big jump between messages is the foot slamming it (a chick), so follow it fast
      const v = b / 127, before = this.last.get(a), fast = before != null && Math.abs(v - before) > 0.25;
      this.last.set(a, v);
      this.on.gesture(m.piece, { gesture: m.gesture, value: v, fast, follow: true }, ms);
    }
  }
}
