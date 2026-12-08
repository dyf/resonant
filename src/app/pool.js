/**
 * The CPU voices' worker threads (src/cpu/voice-worker.js), shared: as many as the machine has cores to spare
 * (navigator.hardwareConcurrency less the page's and the audio thread's), each holding one voice or, once there
 * are more voices than threads, several. A voice opens a slot and gets a handle that behaves like a worker of its
 * own (postMessage, onmessage, onerror, terminate). A new voice goes to a new thread while there are threads to
 * spare, then to the thread with the most room (what its voices report they use, or their estimates until they
 * have).
 */
export class ThreadPool {
  /** start(): a new Worker of voice-worker.js (null if the page may not have them); bytes: the engine's module. */
  constructor({ start, bytes, rate, size = ThreadPool.cores() }) {
    Object.assign(this, { start, bytes, rate, size, threads: [], next: 1 });
  }
  /** Threads to use: the cores less two (the page, the audio thread), at least one, at most twelve. */
  static cores() { return Math.max(1, Math.min(12, (globalThis.navigator?.hardwareConcurrency ?? 4) - 2)); }
  /** A thread's load: what its voices use of it (a fraction of real time). */
  static load(t) { let s = 0; for (const h of t.slots.values()) s += h.load ?? h.cost; return s; }
  /** How much of the CPU the voices use, together and on the busiest thread. */
  usage() {
    const per = this.threads.map(ThreadPool.load);
    return { total: per.reduce((a, b) => a + b, 0), busiest: Math.max(0, ...per), threads: this.threads.length, size: this.size };
  }

  /** A slot for a voice that will use about `cost` of a thread; port: its end of the channel to its player. */
  open(port, cost = 0.25) {
    let t = null;
    if (this.threads.length < this.size) t = this.spawn();
    if (!t) t = this.threads.reduce((a, b) => (ThreadPool.load(b) < ThreadPool.load(a) ? b : a), this.threads[0]);
    if (!t) return null;
    const slot = this.next++, h = this.handle(t, slot, cost);
    t.slots.set(slot, h);
    t.w.postMessage({ t: 'open', slot, port }, [port]);
    return h;
  }
  spawn() {
    const w = this.start();
    if (!w) return null;
    const t = { w, slots: new Map() };
    w.postMessage({ t: 'init', bytes: this.bytes, rate: this.rate });
    w.onmessage = (e) => {
      const h = t.slots.get(e.data.slot);
      if (!h) return;
      if (e.data.t === 'vis' && Number.isFinite(e.data.load)) h.load = h.load == null ? e.data.load : 0.8 * h.load + 0.2 * e.data.load;
      h.onmessage?.(e);
    };
    w.onerror = (e) => {   // the thread failed (its script refused, say): every voice on it
      this.threads = this.threads.filter((x) => x !== t);
      w.terminate();
      for (const h of t.slots.values()) h.onerror?.(e);
      t.slots.clear();
    };
    this.threads.push(t);
    return t;
  }
  handle(t, slot, cost) {
    const pool = this;
    return {
      slot, cost, load: null, onmessage: null, onerror: null, thread: t,
      postMessage(m, transfer) { t.w.postMessage({ ...m, slot }, transfer ?? []); },
      terminate() {
        if (!t.slots.delete(slot)) return;
        t.w.postMessage({ t: 'close', slot });
        if (!t.slots.size) { t.w.terminate(); pool.threads = pool.threads.filter((x) => x !== t); }   // an empty thread goes
      },
    };
  }
  /** Every thread stopped (the audio output was made again: the voices open new slots). */
  close() { for (const t of this.threads) t.w.terminate(); this.threads = []; }
}
