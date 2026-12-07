/**
 * Load meter: share of each audio frame's time spent computing it, with an
 * 8-second history. For the GPU, also the simulation's own GPU time when the
 * browser supports timestamp queries.
 */
export class Meter {
  constructor(el) { this.el = el; this.reset(); }
  reset() { this.load = 0; this.own = 0; this.hist = []; this.last = 0; }
  sample(load, own = null) {
    if (!isFinite(load)) return;
    this.load = this.load ? this.load * 0.85 + load * 0.15 : load;
    if (own != null) this.own = this.own ? this.own * 0.85 + own * 0.15 : own;
  }
  /** backend: 'gpu' | 'cpu'; software: GPU runs in software; engine: 'grid' | 'modal' | 'asleep' (what is sounding) */
  draw(now, backend, software, engine = 'grid') {
    if (now - this.last < 100) return;
    this.last = now;
    const { pct, bar, note, hist, title } = this.el, L = this.load * 100;
    this.engine = engine;
    title.textContent = engine === 'asleep' ? (backend === 'gpu' ? 'GPU load · asleep' : 'CPU load · asleep')
      : engine === 'modal' ? (backend === 'gpu' ? 'Load · modes (on the page)' : 'CPU load · modes') : backend === 'gpu' ? 'GPU load · grid' : 'CPU load · grid';
    this.hist.push(L); if (this.hist.length > 80) this.hist.shift();
    pct.textContent = this.load ? Math.round(L) + '%' : '–';
    const col = L >= 95 ? '#c8371e' : L >= 70 ? '#d69a2d' : '#3f9a5a';
    bar.style.width = Math.min(100, L) + '%'; bar.style.background = col;
    note.textContent = this.explain(backend, software);
    this.plot(hist, col);
  }
  explain(backend, software) {
    const busy = this.load >= 0.95;
    if (this.engine === 'asleep') return 'Silent, so not simulating: it wakes at the next hit.';
    if (this.engine === 'modal') return busy ? 'Even the modes cannot keep up. Make the grid smaller.' : 'Playing the cymbal as modes: cheap. Crashes and the finger switch to the grid.';
    if (backend === 'cpu') return busy ? 'The CPU cannot keep up at this grid size. Make the grid smaller, or switch to GPU.' : 'Share of each audio frame spent computing it. Over 100% means dropouts.';
    if (this.own && this.load > 0.6 && this.load > 2 * this.own)
      return `The simulation itself needs only ${Math.round(this.own * 100)}% of the GPU's time; the rest is waiting behind other GPU work, such as a training job. Try CPU.`;
    if (busy && software) return 'Not keeping up: the browser is running the GPU code in software. Try CPU.';
    if (busy) return 'Not keeping up, so you will hear dropouts. Other GPU work is the usual cause. Try CPU or a smaller grid.';
    if (this.own) return `GPU time for the simulation alone: ${Math.round(this.own * 100)}% of real time.`;
    return 'Share of each audio frame spent computing it. Over 100% means dropouts.';
  }
  plot(c, col) {
    const dpr = Math.min(devicePixelRatio || 1, 2), W = c.clientWidth, H = c.clientHeight;
    if (!W) return;
    if (c.width !== Math.round(W * dpr)) { c.width = Math.round(W * dpr); c.height = Math.round(H * dpr); }
    const x = c.getContext('2d'); x.setTransform(dpr, 0, 0, dpr, 0, 0); x.clearRect(0, 0, W, H);
    const y = (v) => H - 2 - (Math.min(v, 150) / 150) * (H - 4);
    x.strokeStyle = 'rgba(200,55,30,.55)'; x.setLineDash([3, 3]); x.beginPath(); x.moveTo(0, y(100)); x.lineTo(W, y(100)); x.stroke(); x.setLineDash([]);
    x.strokeStyle = col; x.lineWidth = 1.5; x.beginPath();
    this.hist.forEach((v, i) => { const px = W - (this.hist.length - 1 - i) * (W / 79); i ? x.lineTo(px, y(v)) : x.moveTo(px, y(v)); });
    x.stroke();
  }
}
