/**
 * MIDI input (Web MIDI): an electronic drum kit plays the simulated kit.
 *
 * Notes follow the General MIDI drum map, which e-kits send by default: kick, snare, toms (the drum for now),
 * hi-hat (closed, pedal, open), crash and ride (the cymbal). Velocity is the stroke's strength. The hi-hat pedal's
 * position arrives as controller 4 (foot controller), 0 open to 127 closed; kits that send only the pedal note
 * (44) get a quick chick instead.
 *
 * Events carry their own time stamps; each is placed on the audio clock at its time plus a fixed delay, so
 * strokes keep their spacing exactly instead of moving with when the page happened to see them.
 */

// General MIDI percussion: note -> [instrument, where on it (instrument units), velocity scale]
const GM = new Map([
  [35, ['kick', null, 1]], [36, ['kick', null, 1]],
  [37, ['drum', [0.85, 0.2], 0.4]],                  // side stick: a light hit near the rim
  [38, ['drum', null, 1]], [40, ['drum', [0.5, 0.3], 1]],   // snare, rim shot
  [41, ['drum', null, 1]], [43, ['drum', null, 1]], [45, ['drum', null, 1]],   // toms, until the kit has its own
  [47, ['drum', null, 1]], [48, ['drum', null, 1]], [50, ['drum', null, 1]],
  [42, ['hihat', null, 1]], [46, ['hihat', null, 1]], [44, ['pedal', null, 1]],
  [22, ['hihat', null, 1]], [26, ['hihat', null, 1]],   // Roland's hi-hat edge notes
  [49, ['cymbal', null, 1]], [57, ['cymbal', null, 1]], [52, ['cymbal', null, 1]], [55, ['cymbal', null, 1]],
  [51, ['cymbal', [0.45, 0.1], 0.8]], [59, ['cymbal', [0.45, 0.1], 0.8]],   // ride: further in
  [53, ['cymbal', [0.1, 0.05], 0.9]],                                       // ride bell
]);

/**
 * on.play(inst, vel, at, where), on.pedal(position 0..1, fast), on.chick(at), on.status(text).
 * toAudioTime(ms on the performance clock) -> seconds on the AudioContext clock.
 */
export class MidiIn {
  constructor(on) { this.on = on; this.access = null; this.inputs = []; this.lastCC4 = null; }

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
    const [st, a, b] = e.data, kind = st & 0xf0;
    if (kind === 0x90 && b > 0) {
      const m = GM.get(a); if (!m) return;
      const [inst, where, scale] = m;
      if (inst === 'pedal') return this.on.chick(e.timeStamp);
      this.on.play(inst, Math.min(1, (b / 127) * scale), e.timeStamp, where);
    } else if (kind === 0xb0 && a === 4) {
      // the pedal's travel: a big jump between messages is the foot slamming it (a chick), so follow it fast
      const p = b / 127, fast = this.lastCC4 != null && Math.abs(p - this.lastCC4) > 0.25;
      this.lastCC4 = p; this.on.pedal(p, fast);
    }
  }
}
