import { QUALITY } from './quality.js';
/**
 * Auto's solver: where each piece runs and how finely, for the whole kit at once, from the room the CPU's threads
 * and the GPU have and what each choice sounds like.
 *
 * An option is a backend and, for a grid instrument, a grid size (for the snare, how high its bottom head goes, in kHz). What it sounds like is its err (src/app/quality.js:
 * dB from what the offline renders play, measured natively by test/reference/make_quality.py); what it costs on
 * the CPU, a fraction of a thread, is measured live (a voice's busiest load on its option), or estimated from the
 * table's relative costs, or from the instrument's cpuCost (src/instruments) before anything is measured. A grid's
 * size is the plate or head it plays, not only its detail: a coarse CPU hi-hat has lost its tones under 1 kHz.
 *
 *   Start  each piece where it runs best (spec.prefer, the CPU only while it has room: src/app/clock.js) on that
 *          backend's default, the piece's own grid size there (def in the table: on a CPU the cymbals' 48, the hi-hat's
 *          coarsest, the drum's 64; on the GPU the finest).
 *   Room   once a second, of the voices that are quiet (asleep: a rebuild cuts nothing off) the one move that buys
 *          the most, err gained per thread used, weighted by how recently the piece was played, if it still fits:
 *          its busiest load at most UP.share of its share of a thread, the threads together under their cap, and
 *          on the GPU only while the GPU isn't overloaded. A grid size up, or the other backend if that sounds
 *          better (only the grid instruments play there). A CPU voice must have played its option a while first.
 *   Over   the CPU's busiest voice goes a size down; at its coarsest a grid moves to the GPU (Auto); with nowhere to go,
 *          the whole kit's simulation rate goes a step down (48, 40, 32 kHz; what it costs each piece is small:
 *          quality.js rates). The GPU overloaded (batches over GPU_OVER.load of their sound's time for a few seconds):
 *          its finest grid a size down, then the rate. What was stepped down stays at most there, and what moved stays
 *          moved, until the engine choice changes: nothing goes back and forth.
 *
 * What the page fixes stays fixed: a size set with the grid slider, a backend chosen with the engine buttons (the
 * solver then only sizes), a simulation rate chosen with its buttons.
 */
export const UP = { share: 0.75, seconds: 2 };
export const GPU_OVER = { load: 0.95, seconds: 3 };
export const ACTIVE = { recent: 30000, weight: 0.25 };   // ms played counts fully; after, it counts a quarter
export const RATES = [48000, 40000, 32000];

/** Whether a lower simulation rate than fs would let a piece of this load keep up. stepsAt(rate): the steps a sample it takes there, more
 *  for a stiff one (the hi-hat). */
export const rateSaves = (load, fs, stepsAt) => RATES.some((r) => r < fs && load * r * stepsAt(r) < fs * stepsAt(fs));
/** What the page says of pieces ([name, load, cpuOnly]) no choice of Auto's lets this computer play in time; hasGpu: there is one, not used. */
export function cantText(pieces, hasGpu) {
  if (!pieces.length) return '';
  const names = pieces.map(([n]) => n).join(' and '), one = pieces.length === 1, most = Math.max(...pieces.map(([, l]) => l));
  // only the grid instruments can go to the graphics card
  const could = pieces.filter(([, , cpuOnly]) => !cpuOnly).map(([n]) => n), all = could.length === pieces.length, those = could.join(' and ');
  return `${names}: too much for this computer's processor (${most.toFixed(1)} times what one thread can do), so ${one ? 'it breaks' : 'they break'} up. ` +
    (!could.length ? 'It takes a faster one.'
      : hasGpu ? `Set Engine to Auto to play ${!all ? those : one ? 'it' : 'them'} on the graphics card.`
        : `${all ? 'It' : those} take${all || could.length === 1 ? 's' : ''} a graphics card, and a browser with WebGPU.`);
}

const key = (piece, backend) => `${piece}:${backend}`;

export class Solver {
  constructor(quality = QUALITY) { this.q = quality; this.reset(); }
  reset() {
    this.at = new Map();        // piece:backend -> the option's G (where the solver moved it)
    this.cap = new Map();       // piece:backend -> the largest G allowed after a step down
    this.moved = new Map();     // piece -> backend it was moved to for good (overloaded)
    this.seen = new Map();      // piece -> { backend, G, peak, seconds, fresh }: its busiest on its option
    this.cost = new Map();      // piece:backend:G -> the busiest load measured there (kept across moves)
    this.last = new Map();      // piece -> when it was last heard awake (ms)
    this.gpuSum = this.gpuBatches = 0; this.gpuStrikes = 0; this.rateDown = 0;
  }

  /** A piece's options on a backend ([{ backend, G, err, cost, def }], coarsest first), or one without a grid. */
  options(piece, backend) {
    const t = this.q.pieces[piece];
    if (!t) return [{ backend, G: null, err: 0, cost: 1 }];
    return t.filter((o) => o.backend === backend);
  }
  /** The option a piece plays on a backend. */
  option(piece, backend) {
    const os = this.options(piece, backend), G = this.at.get(key(piece, backend));
    return os.find((o) => o.G === G) ?? os.find((o) => o.def) ?? (backend === 'gpu' ? os[os.length - 1] : os[0]);
  }
  /** The grid sizes for a piece ({ cpu, gpu }, where it has options), under its own. */
  sizes(piece, own = {}) {
    const out = {};
    if (!this.q.pieces[piece]) return out;
    for (const b of ['cpu', 'gpu']) if (own[b] == null && this.options(piece, b).length) out[b] = this.option(piece, b).G;
    return out;
  }
  /** Where Auto puts a piece: where an overload moved it, else where the solver moved it, else first. */
  backendOf(piece, first) { return this.moved.get(piece) ?? this.at.get(`${piece}:where`) ?? first; }

  /* ------------------------------ what it hears ------------------------------ */

  /** A voice's load report while it plays (awake). */
  sample(piece, backend, G, load, now = Date.now()) {
    this.last.set(piece, now);
    if (backend !== 'cpu' || !Number.isFinite(load)) return;
    let s = this.seen.get(piece);
    if (!s || s.backend !== backend || s.G !== G) this.seen.set(piece, (s = { backend, G, peak: 0, seconds: 0, fresh: false }));
    s.peak = Math.max(s.peak, load); s.fresh = true;
    const k = `${piece}:cpu:${G}`;
    this.cost.set(k, Math.max(this.cost.get(k) ?? 0, load));
  }
  gpuSample(load) { if (Number.isFinite(load)) { this.gpuSum += load; this.gpuBatches++; } }
  /** Once a second: true when the GPU has been overloaded long enough. */
  second() {
    for (const s of this.seen.values()) { if (s.fresh) s.seconds++; s.fresh = false; }
    // the second's mean: one batch may take long, a short one looks it, and neither means the GPU can't keep up
    this.gpuStrikes = this.gpuBatches && this.gpuSum / this.gpuBatches > GPU_OVER.load ? this.gpuStrikes + 1 : 0;
    this.gpuSum = this.gpuBatches = 0;
    if (this.gpuStrikes < GPU_OVER.seconds) return false;
    this.gpuStrikes = 0;
    return true;
  }
  get gpuBusy() { return this.gpuStrikes > 0; }
  weight(piece, now = Date.now()) { return now - (this.last.get(piece) ?? -Infinity) < ACTIVE.recent ? 1 : ACTIVE.weight; }

  /**
   * What an option would cost on a CPU thread: measured there, or the piece's busiest measured option scaled by
   * the table's relative costs, or the instrument's estimate scaled the same way.
   */
  cpuCost(piece, spec, o) {
    const m = this.cost.get(`${piece}:cpu:${o.G}`);
    if (m != null) return m;
    const os = this.options(piece, 'cpu'), rel = (x) => x.cost ?? (x.G && os[0].G ? (x.G / os[0].G) ** 2 : 1);
    for (const x of os) {
      const c = this.cost.get(`${piece}:cpu:${x.G}`);
      if (c != null) return (c * rel(o)) / rel(x);
    }
    return (spec.cpuCost ?? 0.3) * rel(o);
  }

  /* ------------------------------ moves ------------------------------ */

  /**
   * The best move with room, or null. vs: the voices [{ piece, spec, backend, G, asleep, busy, own: { cpu, gpu }
   * (sizes of their own), fixed (the backend is the page's choice), share (of its thread if on the CPU: 1 alone,
   * 1/n shared, 0 in the audio thread) }]; cpu: { used (what the CPU voices use together), cap, threads (the
   * pool's size), spare (threads without a voice) }; gpu: whether there is a GPU.
   */
  best(vs, cpu, gpu, now = Date.now()) {
    let best = null;
    for (const v of vs) {
      if (v.busy || !v.asleep) continue;
      const cur = this.option(v.piece, v.backend), here = v.backend === 'cpu' ? this.seen.get(v.piece) : null;
      // a CPU voice's measured load on what it plays: what its moves are judged by
      if (v.backend === 'cpu' && !(here && here.G === v.G && here.seconds >= UP.seconds)) continue;
      const load = v.backend === 'cpu' ? this.cpuCost(v.piece, v.spec, cur) : 0;
      const backends = v.fixed || this.moved.has(v.piece) || !gpu || v.spec.cpuOnly ? [v.backend] : ['cpu', 'gpu'];
      for (const b of backends) {
        if (v.own?.[b] != null && b === v.backend) continue;   // its size is its own
        if (b === 'gpu' && this.gpuBusy) continue;
        for (const o of this.options(v.piece, b)) {
          if (o.err >= cur.err - 0.25 || (o.G != null && o.G > (this.cap.get(key(v.piece, b)) ?? Infinity))) continue;
          let extra = 0;
          if (b === 'cpu') {
            const c = this.cpuCost(v.piece, v.spec, o), share = v.backend === 'cpu' ? v.share : (cpu.spare > 0 ? 1 : 1 / 2);
            if (!(share > 0) || c > UP.share * share || cpu.used - load + c > cpu.cap) continue;
            extra = Math.max(c - load, 0.01);
          } else extra = 0.01;   // the GPU's voices run side by side: one more costs about nothing until it is the slowest
          const score = (this.weight(v.piece, now) * (cur.err - o.err)) / extra;
          if (!best || score > best.score) best = { piece: v.piece, backend: b, G: o.G, score, from: cur };
        }
      }
    }
    return best;
  }
  /** Take a move (the caller rebuilds the piece). */
  take(m) {
    if (m.G != null) this.at.set(key(m.piece, m.backend), m.G);
    this.at.set(`${m.piece}:where`, m.backend);
    this.seen.delete(m.piece);
  }

  /** Overloaded: the piece's option a size down on a backend; false at its coarsest. */
  down(piece, backend) {
    const os = this.options(piece, backend), cur = this.option(piece, backend), i = os.indexOf(cur);
    if (i <= 0) return false;
    this.at.set(key(piece, backend), os[i - 1].G);
    this.cap.set(key(piece, backend), os[i - 1].G);
    this.seen.delete(piece);
    return true;
  }
  /** Overloaded at its coarsest: moved to the other backend for good. */
  move(piece, backend) { this.moved.set(piece, backend); this.at.delete(`${piece}:where`); this.seen.delete(piece); }
  /** Of the GPU's voices, the one to step down: the finest that has a size below, not its own. */
  gpuToStep(vs) {
    let pick = null;
    for (const v of vs) {
      const os = this.options(v.piece, 'gpu');
      if (v.own?.gpu == null && os.indexOf(this.option(v.piece, 'gpu')) > 0 && (!pick || v.G > pick.G)) pick = v;
    }
    return pick;
  }
  /** Nothing left to step down: the simulation rate a step down (from the one playing), or null at the lowest. */
  lowerRate(rate) {
    const i = RATES.indexOf(rate);
    if (i < 0 || i + 1 >= RATES.length) return null;
    this.rateDown++;
    return RATES[i + 1];
  }
}
