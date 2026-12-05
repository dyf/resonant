import { INSTRUMENTS } from '../instruments/index.js';
import { SHAPE_NAMES } from '../instruments/shapes.js';
import { buildGrid, nearestInside } from '../engine/grid.js';
import { makeExcitation, makeOutput, addHit, ENGINE } from '../engine/params.js';
import { GpuEngine, TAPE_CAPACITY } from './gpu.js';
import { AudioOut } from './audio.js';
import { Renderer } from './draw.js';
import { Meter } from './meter.js';
import { runBench } from './bench.js';

/* global __DEV__ */ // replaced at build time: true in the dev build, false in production
const $ = (id) => document.getElementById(id);
const NOTES = ['C', 'C♯', 'D', 'D♯', 'E', 'F', 'F♯', 'G', 'G♯', 'A', 'A♯', 'B'];
const GPU_LATENCY = 0.1;            // seconds of audio the GPU engine computes ahead
const MIC_DEFAULT = { drum: [0.3, -0.15], cymbal: [0.55, -0.3] };
const FINGER_DRAW_RADIUS = 0.059;   // in instrument radii

/* ------------------------------- state ------------------------------- */

const ui = { inst: 'drum', backend: 'gpu', shape: 'round', tool: 'stick', snapshot: false,
  tension: 0.4, damp: 0.3, hard: 0.55, vol: 0.6, wash: 0.6, gridSize: {} };
const run = { spec: null, grid: null, P: null, K: 1, fs: 48000, ex: makeExcitation(), out: null,
  backend: 'gpu', busy: true, paused: false, produced: 0, mic: MIC_DEFAULT.drum, finger: null, surface: null };

const wasm = Uint8Array.from(atob($('wasm').textContent.trim()), (c) => c.charCodeAt(0));
const wasmMeta = JSON.parse($('wasm-meta').textContent);
const status = $('stat');
const setStatus = (text, bad = false) => { status.textContent = text; status.classList.toggle('bad', bad); };
const fail = (m) => { const e = $('err'); e.textContent = m; e.style.display = 'grid'; };

const renderer = new Renderer($('gl'), $('ov'), fail);
const meter = new Meter({ pct: $('gpuPct'), bar: $('gpuBar'), note: $('gpuNote'), hist: $('gpuHist'), title: $('mTitle') });
const audio = new AudioOut({ workletSource: $('worklet-src').textContent, wasm, onMessage: onWorkletMessage });
let gpu = null;

/* --------------------------- grid coordinates -------------------------- */

const toGrid = ([ux, uy]) => [ux * run.grid.R + run.grid.G / 2, uy * run.grid.R + run.grid.G / 2];
function insideAt(u) {
  const [x, y] = toGrid(u), i = Math.floor(x), j = Math.floor(y), G = run.grid.G;
  return i >= 0 && j >= 0 && i < G && j < G && run.grid.inside[j * G + i] === 1;
}
const micCell = () => nearestInside(run.grid, ...toGrid(run.mic));

/* ---------------------------- configuration ---------------------------- */

function gridFor(spec, backend) {
  const base = spec.grid[backend];
  const max = backend === 'gpu' ? gpu.maxGrid() : wasmMeta[spec.id].GMAX;
  const G = Math.max(16, Math.min(max, ui.gridSize[spec.id]?.[backend] ?? base.G));
  return { G, R: (base.R * G) / base.G, max };
}

let cfgToken = 0;
/** Rebuild the simulation after any change of instrument, engine, shape, grid size or sample rate. */
async function configure() {
  const token = ++cfgToken;
  run.busy = true;
  const spec = (run.spec = INSTRUMENTS[ui.inst]);
  const backend = (run.backend = ui.backend === 'gpu' && gpu ? 'gpu' : 'cpu');
  const { G, R, max } = gridFor(spec, backend);
  run.K = spec.stepsPerSample[backend];
  run.grid = buildGrid(spec, G, R, { shape: ui.shape });
  run.fs = audio.sampleRate;
  run.P = spec.setParams(ui, run.fs, run.K, R);
  run.out = makeOutput(spec);
  Object.assign(run.ex, makeExcitation(), { frad: ENGINE.fingerRadius * R, mk: micCell() });
  renderer.setGrid(run.grid);
  const slider = $('gridsz'); slider.max = max; slider.value = G;

  if (backend === 'gpu') {
    try { await gpu.use(spec, run.grid); } catch (e) { fail(e.message); return; }
    audio.post({ t: 'ring' });
  } else {
    audio.post({ t: 'cpu', id: spec.id, G, R, ui: { shape: ui.shape }, K: run.K, frad: run.ex.frad, mk: run.ex.mk });
    audio.post({ t: 'params', P: run.P });
  }
  if (token !== cfgToken) return;  // a newer configure() superseded this one
  meter.reset();
  run.busy = false;
  showPitch(); describe();
}

function updateParams() {
  run.P = run.spec.setParams(ui, run.fs, run.K, run.grid.R);
  if (run.backend === 'cpu') audio.post({ t: 'params', P: run.P });
  showPitch();
}

function showPitch() {
  const s = run.spec, f = s.pitch(ui, run.fs, run.K, run.grid.R, run.P);
  if (!f) { $('hz').textContent = s.noPitch[0]; $('note').textContent = s.noPitch[1]; return; }
  const n = Math.round(12 * Math.log2(f / 440) + 69);
  $('hz').textContent = Math.round(f) + ' Hz';
  $('note').textContent = `fundamental · near ${NOTES[((n % 12) + 12) % 12]}${Math.floor(n / 12) - 1}`;
}

function describe() {
  const g = run.grid, onGpu = run.backend === 'gpu';
  $('gridLab').textContent = `${g.G}×${g.G} · ${g.ix.length.toLocaleString()} cells`;
  const where = onGpu ? `GPU (${gpu.name}${gpu.software ? ', software mode, will be slow' : ''})` : 'CPU (WebAssembly in the audio thread)';
  setStatus(`${run.spec.name} on the ${where}: ${g.G}×${g.G} grid, ${g.ix.length.toLocaleString()} cells, ` +
    `${(run.fs * run.K).toLocaleString()} steps a second.` + (audio.ready ? '' : ' Sound starts on your first hit.') +
    (ui.backend === 'gpu' && !gpu ? ' No WebGPU in this browser, so the CPU engine is running.' : ''), onGpu && gpu.software);
}

/* -------------------------------- audio -------------------------------- */

function ensureAudio() {
  if (audio.ctx) return audio.start();
  return audio.start().then(() => {
    audio.post({ t: 'gain', g: volumeGain() });
    run.produced = audio.now * audio.sampleRate;
    return configure();
  }).catch((e) => { console.warn(e); setStatus('Could not start audio in this browser.', true); });
}
const volumeGain = () => 0.4 + 4 * ui.vol ** 2;

function onWorkletMessage(d) {
  if (d.t === 'vis' && run.backend === 'cpu') { run.surface = d; meter.sample(d.load); }
  else if (d.t === 'err') { console.warn('audio engine:', d.m); setStatus('Audio engine error: ' + d.m.split('\n')[0], true); }
}

/* --------------------------- hits, finger, mic -------------------------- */

function strike(u, vel) {
  if (run.busy || !insideAt(u)) return;
  ensureAudio();
  const s = run.spec, [x, y] = toGrid(u), R = run.grid.R;
  const h = { x, y, w: s.hit.width(ui.hard) * R, amp: s.hit.amp * vel, durS: Math.max(3, Math.round(run.fs * s.hit.seconds(ui.hard))) };
  if (run.backend === 'gpu') addHit(run.ex, h, run.ex.samp + 1);
  else audio.post({ t: 'hit', h });
}

function setFinger(on, u, rub = 0) {
  run.finger = on ? u : null;
  if (!run.grid) return;
  const pos = on ? toGrid(u) : run.ex.fpos;
  if (run.backend === 'gpu') { run.ex.finger = on; run.ex.fpos = pos; if (rub) run.ex.rub = Math.max(run.ex.rub, rub); }
  else audio.post({ t: 'finger', on, pos, rub });
}

function setMic(u) {
  if (!insideAt(u)) return;
  run.mic = u; run.ex.mk = micCell();
  if (run.backend === 'cpu') audio.post({ t: 'mic', mk: run.ex.mk });
}

/* ------------------------------ main loop ------------------------------- */

function frame(now) {
  requestAnimationFrame(frame);
  try { tick(now); } catch (e) { console.warn(e); }
}

function tick(now) {
  if (!run.paused && !run.busy && run.backend === 'gpu') {
    // keep the GPU engine exactly in step with the audio clock, GPU_LATENCY ahead
    const fs = run.fs, send = audio.ready;
    let k;
    if (send) { const t = audio.now * fs; if (run.produced < t) run.produced = t; k = Math.min(TAPE_CAPACITY, Math.round(t + GPU_LATENCY * fs - run.produced)); }
    else k = Math.round(fs / 60);
    const out = run.out;
    if (k > 0 && gpu.dispatch(k, run, {
      samples: (s) => { if (send) audio.post({ t: 'samples', s: out(s) }); },
      vis: (v) => { run.surface = v; },
      timing: (wallMs, gpuMs, audioMs) => meter.sample(wallMs / audioMs, gpuMs != null ? gpuMs / audioMs : null),
    }) && send) run.produced += k;
  }
  if (run.surface) { renderer.setSurface(run.surface); run.surface = null; }
  if (run.grid) renderer.draw({ look: run.spec.look, shape: run.spec.look ? 0 : SHAPE_NAMES.indexOf(ui.shape), snapshot: ui.snapshot,
    mic: run.mic, finger: run.finger, fingerRadius: FINGER_DRAW_RADIUS });
  meter.draw(now, run.backend, run.backend === 'gpu' && gpu.software);
}

/* -------------------------------- input --------------------------------- */

const fig = $('fig');
new ResizeObserver(() => renderer.resize(fig.clientWidth, fig.clientHeight)).observe(fig);
const pointer = (e) => { const r = fig.getBoundingClientRect(); return renderer.toUnit(e.clientX - r.left, e.clientY - r.top); };
let drag = null;

fig.addEventListener('contextmenu', (e) => e.preventDefault());
fig.addEventListener('pointerdown', (e) => {
  fig.setPointerCapture(e.pointerId);
  const u = pointer(e), tool = e.button === 2 || e.shiftKey ? 'finger' : ui.tool, t = performance.now();
  drag = { tool, u, t };
  if (tool === 'stick') strike(u, 1);
  else if (tool === 'finger') { ensureAudio(); setFinger(true, u); }
  else setMic(u);
});
fig.addEventListener('pointermove', (e) => {
  if (!drag) return;
  const u = pointer(e), t = performance.now();
  if (drag.tool === 'finger') {
    const speed = Math.hypot(u[0] - drag.u[0], u[1] - drag.u[1]) / Math.max(0.001, (t - drag.t) / 1000); // radii per second
    drag.u = u; drag.t = t;
    setFinger(true, u, Math.min(1, speed / 1.8));
  } else if (drag.tool === 'mic') setMic(u);
  else if (t - drag.t > 90 && Math.hypot(u[0] - drag.u[0], u[1] - drag.u[1]) > 0.045) { strike(u, 0.75); drag.u = u; drag.t = t; } // drum roll
});
const lift = () => { if (drag?.tool === 'finger') setFinger(false); drag = null; };
fig.addEventListener('pointerup', lift);
fig.addEventListener('pointercancel', lift);
document.addEventListener('keydown', (e) => {
  if (e.code !== 'Space' || e.target !== document.body) return;
  e.preventDefault();
  for (let n = 0; n < 50; n++) { const u = [Math.random() * 2 - 1, Math.random() * 2 - 1]; if (insideAt(u)) { strike(u, 1); break; } }
});

function segmented(id, onPick) {
  const el = $(id);
  el.addEventListener('click', (e) => {
    const b = e.target.closest('button');
    if (!b || b.disabled) return;
    for (const x of el.children) x.setAttribute('aria-pressed', String(x === b));
    onPick(b.dataset.v);
  });
}
const pressSegment = (id, v) => { for (const b of $(id).children) b.setAttribute('aria-pressed', String(b.dataset.v === v)); };

segmented('engine', (v) => { ui.backend = v; configure(); });
segmented('shape', (v) => { ui.shape = v; configure(); });
segmented('tool', (v) => { ui.tool = v; });
segmented('view', (v) => { ui.snapshot = v === '1'; });
segmented('inst', (v) => {
  ui.inst = v;
  const cym = v === 'cymbal';
  $('shapeGrp').hidden = cym; $('washGrp').hidden = !cym;
  $('tLab').textContent = cym ? 'Thickness' : 'Tension';
  $('tLo').textContent = cym ? 'thin, dark' : 'slack, low';
  $('tHi').textContent = cym ? 'thick, bright' : 'tight, high';
  if (cym) { ui.shape = 'round'; pressSegment('shape', 'round'); }
  run.mic = MIC_DEFAULT[v];
  configure();
});
for (const id of ['tension', 'damp', 'hard', 'vol', 'wash']) {
  $(id).addEventListener('input', (e) => {
    ui[id] = +e.target.value;
    if (id === 'vol') audio.post({ t: 'gain', g: volumeGain() });
    else if (id !== 'hard') updateParams();
  });
}
const gridSlider = $('gridsz');
gridSlider.addEventListener('input', () => { $('gridLab').textContent = `${gridSlider.value}×${gridSlider.value} · release to rebuild`; });
gridSlider.addEventListener('change', () => { (ui.gridSize[ui.inst] ||= {})[run.backend] = +gridSlider.value; configure(); });
$('clear').addEventListener('click', () => {
  if (run.backend === 'gpu') gpu.clear(); else audio.post({ t: 'clear' });
  renderer.setSurface(null);
});

/* -------------------------------- start --------------------------------- */

(async () => {
  renderer.resize(fig.clientWidth, fig.clientHeight);
  gpu = await GpuEngine.create();
  if (gpu) gpu.lost.then(() => { gpu = null; if (run.backend === 'gpu') setStatus('The GPU was lost. Switch to CPU, or reload.', true); });
  else { ui.backend = 'cpu'; pressSegment('engine', 'cpu'); $('engine').querySelector('[data-v=gpu]').disabled = true; }
  await configure();
  if (run.backend === 'gpu') { // a gentle first ripple so the page isn't static
    const { G, R } = run.grid;
    addHit(run.ex, { x: G / 2 + 0.4 * R, y: G / 2 - 0.2 * R, w: 0.045 * R, amp: 0.5, durS: 60 }, 2);
  }
  requestAnimationFrame(frame);
  if (__DEV__ && location.hash === '#bench') {
    run.paused = true;
    await runBench({ gpu, wasm, wasmMeta, ui, output: status });
    run.paused = false;
    configure();
  }
})();
