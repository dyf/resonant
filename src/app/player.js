/**
 * A song, live: a score (docs/headless.md, docs/notation.md) played on the page's kit. The engine reads it (the same
 * checks as the native renderers), and this hands its events to the voices a little before they are due, each with
 * its audio time, so they land on their sample however unevenly the page's timers run.
 *
 * Strokes, notes, chords and bends carry their time. What a voice does at once when told (the finger, the pedal, the
 * foot, a setting) is given when it is due instead.
 *
 * host: { now() (audio time, s), delay() (the output delay, s), gesture(event, at), set(piece, values, at),
 *         piano(piece) (whether it is one: its pedals carry their time too), changed() (playing or stopped) }.
 */
const AHEAD = 0.08;         // s past the output delay that timed events are given
const LATE = 0.1;           // s: a stroke this late (the page was held up) is left out; letting go never is
const TIMED = new Set(['strike', 'note', 'chord', 'bend']);

export class Player {
  constructor(host) { this.host = host; this.song = null; }
  get playing() { return !!this.song; }
  /** Where the song is and how long it lasts (s). */
  get position() { return this.song ? Math.max(0, Math.min(this.song.end, this.host.now() - this.song.start)) : 0; }
  get length() { return this.song?.end ?? 0; }

  /** Play a score (Band.readScore) from audio time start. */
  play(score, start) {
    if (this.song) this.stop();
    const events = [...(score.events ?? [])].map((e) => ({ ...e, t: e.t ?? 0 })).sort((a, b) => a.t - b.t);
    const last = events.at(-1)?.t ?? 0, timed = (e) => !e.set && (TIMED.has(e.gesture) || this.pedal(e));
    this.song = { start, end: score.seconds ?? last + (score.tail ?? 2), ahead: events.filter(timed), due: events.filter((e) => !timed(e)), held: new Map() };
    this.host.changed();
    this.tick();
  }
  /** Give the events that are near enough; call it often (every 20 ms or so). */
  tick() {
    const s = this.song;
    if (!s) return;
    const now = this.host.now() - s.start, delay = this.host.delay();
    const take = (list, until) => { let n = 0; while (n < list.length && list[n].t < until && list[n].t < s.end) n++; return list.splice(0, n); };
    for (const e of take(s.due, now + delay)) {
      if (e.set) this.host.set(e.piece, e.set, s.start + e.t);
      else { this.hold(e); this.host.gesture(e, s.start + e.t); }
    }
    for (const e of take(s.ahead, now + delay + AHEAD)) {
      if (e.t < now - LATE && (e.gesture === 'strike' || e.on)) continue;
      this.hold(e);
      this.host.gesture(e, s.start + e.t);
    }
    if (now >= s.end) this.stop();
  }
  /** Stop, letting go of whatever is held (after the notes already given); struck pieces ring out. */
  stop() {
    const s = this.song;
    if (!s) return;
    this.song = null;
    const at = this.host.now() + this.host.delay() + AHEAD;
    for (const e of s.held.values()) this.host.gesture(e, at);
    this.host.changed();
  }
  /** Whether an event is a piano's pedal. */
  pedal(e) { return e.gesture === 'pedal' && !!this.host.piano?.(e.piece); }
  /** Remember what an event leaves held, as the event that lets go of it. */
  hold(e) {
    const { held } = this.song, { piece, gesture } = e, key = `${piece} ${gesture}${gesture === 'note' ? ` ${e.pitch ?? `${e.s} ${e.fret}`}` : e.which ?? ''}`;
    const letGo = { note: { on: false, pitch: e.pitch }, chord: { on: false }, press: { on: false, u: e.u }, foot: { down: false }, bend: { semis: 0, vib: 0 },
      pedal: this.pedal(e) && { value: 0, ...(e.which && { which: e.which }) } }[gesture];
    if (!letGo) return;
    held.delete(key);
    if (gesture === 'bend' ? e.semis || e.vib : gesture === 'foot' ? e.down : gesture === 'pedal' ? e.value : e.on) held.set(key, { piece, gesture, ...letGo });
  }
}
