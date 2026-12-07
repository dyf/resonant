import { INSTRUMENTS } from '../instruments/index.js';
import { kick } from '../instruments/kick.js';
import { SHAPE_NAMES } from '../instruments/shapes.js';
import { addHit } from '../engine/params.js';
import { ModeSolver } from '../modal/solver.js';
import { GpuEngine, TAPE_CAPACITY } from './gpu.js';
import { AudioOut } from './audio.js';
import { Renderer } from './draw.js';
import { Meter } from './meter.js';
import { runBench } from './bench.js';
import { makeVoice } from './voices.js';

/* global __DEV__ */ // replaced at build time: true in the dev build, false in production
const $ = (id) => document.getElementById(id);
// seconds of audio the GPU engine computes ahead: what a hit waits before it sounds. Starts low; each time the
// worklet runs dry it grows (up to the max), and it creeps back down after a while without dropouts.
const LATENCY = { min: 0.04, max: 0.15, up: 0.02, down: 0.005, calm: 8000 };
let gpuLatency = LATENCY.min, lastUnder = 0;
const MIC_DEFAULT = { drum: [0.3, -0.15], cymbal: [0.55, -0.3], kick: [0.18, 0], hihat: [-0.86, -0.1] };
const ALL = { ...INSTRUMENTS, kick };   // the kick is modal (src/kick), outside the grid instruments' code generators
const FINGER_DRAW_RADIUS = 0.059;   // in instrument radii

/* ------------------------------- state ------------------------------- */

const ui = { inst: 'drum', backend: 'gpu', shape: 'round', tool: 'stick', snapshot: false, simRate: 48000,
  tension: 0.4, damp: 0.3, hard: 0.55, vol: 0.6, wash: 0.6, gridSize: {},
  reso: 0.2, port: 0, kmic: 'inside', pedal: 0.15, foot: false };
// the voices playing (one for now: the instrument on show), and the one the controls and the picture are for
const voices = new Map();
let voice = null, paused = false, mic = MIC_DEFAULT.drum;

const wasm = Uint8Array.from(atob($('wasm').textContent.trim()), (c) => c.charCodeAt(0));
const wasmMeta = JSON.parse($('wasm-meta').textContent);
const status = $('stat');
const setStatus = (text, bad = false) => { status.textContent = text; status.classList.toggle('bad', bad); };
const fail = (m) => { const e = $('err'); e.textContent = m; e.style.display = 'grid'; };

const renderer = new Renderer($('gl'), $('ov'), fail);
const meter = new Meter({ pct: $('gpuPct'), bar: $('gpuBar'), note: $('gpuNote'), hist: $('gpuHist'), title: $('mTitle') });
const audio = new AudioOut({ workletSource: $('worklet-src').textContent, wasm, onMessage: onWorkletMessage });
let gpu = null, solver = null;
const wasmReady = WebAssembly.instantiate(wasm).then((r) => r.instance);
// what voices share
const env = {
  get gpu() { return gpu; }, audio, wasmReady, wasmMeta,
  solver: async () => (solver ??= new ModeSolver({ wasmInstance: await wasmReady, workerSource: $('modes-worker').textContent })),
  load: (v, wall, gpuFrac) => { if (v === voice) meter.sample(wall, gpuFrac); },
  changed: (v) => { if (v === voice) { showPitch(); describe(); } },
};

/* ---------------------------- configuration ---------------------------- */

/* hi-hat pedal: the rod moves towards the pedal's position, critically damped; the foot closes it fast */
const PEDAL_RATE = 2 * Math.PI * 12, FOOT_RATE = 2 * Math.PI * 200, RELEASE_RATE = 2 * Math.PI * 25;
const rod = (spec, rate = PEDAL_RATE) => (spec.rodTarget ? { T: spec.rodTarget(ui.foot ? 1 : ui.pedal), w: rate } : null);

let cfgToken = 0;
/** Rebuild after any change of instrument, engine, shape, grid size or sample rate. */
async function configure() {
  const token = ++cfgToken, spec = ALL[ui.inst];
  const backend = ui.backend === 'gpu' && gpu ? 'gpu' : 'cpu';
  // the same kind of voice rebuilds in place; another replaces it
  let v = voice;
  if (!v || v.spec !== spec || (spec.kind !== 'kick' && v.backend !== backend)) {
    if (v) { v.drop(); voices.delete(v.id); }
    v = makeVoice(`v${token}`, spec, backend, env);
    voices.set(v.id, v); voice = v;
  }
  let ok;
  try { ok = await v.configure(ui, { mic, rod: rod(spec) }); } catch (e) { fail(e.message); return; }
  if (!ok || token !== cfgToken) return;  // a newer configure() superseded this one
  renderer.setGrid(v.grid);
  const slider = $('gridsz'); slider.max = v.maxG; slider.value = v.grid.G;
  meter.reset();
  showPitch(); describe();
}

function movePedal(rate) {
  if (!voice?.spec.rodTarget) return;
  const r = rod(voice.spec, rate); voice.setRod(r.T, r.w);
}
function setFoot(down) {
  if (ui.foot === down || !voice?.spec.rodTarget) return;
  ui.foot = down; ensureAudio(); movePedal(down ? FOOT_RATE : RELEASE_RATE);
  $('foot').setAttribute('aria-pressed', String(down));
}

function updateParams() { if (!voice || voice.busy) return; voice.update(ui); showPitch(); describe(); }

function showPitch() { const p = voice.pitch(); $('hz').textContent = p.hz; $('note').textContent = p.text; }

function describe() {
  if (!voice?.grid) return;
  $('gridLab').textContent = voice.gridLabel();
  const noGpu = ui.backend === 'gpu' && !gpu ? ' No WebGPU in this browser, so the CPU engine is running.' : '';
  setStatus(voice.status('') + (audio.ready ? '' : ' Sound starts on your first hit.') + noGpu, voice.backend === 'gpu' && gpu.software);
}

/* -------------------------------- audio -------------------------------- */

function ensureAudio() {
  if (audio.ctx) return audio.start();
  return audio.start().then(() => {
    audio.post({ t: 'gain', g: volumeGain() });
    return configure();
  }).catch((e) => { console.warn(e); setStatus('Could not start audio in this browser.', true); });
}
const volumeGain = () => 0.4 + 4 * ui.vol ** 2;

function onWorkletMessage(d) {
  if (d.t === 'under') { gpuLatency = Math.min(LATENCY.max, gpuLatency + LATENCY.up); lastUnder = performance.now(); }
  else if (d.t === 'err') { console.warn('audio engine:', d.m); setStatus('Audio engine error: ' + d.m.split('\n')[0], true); }
  else if (d.id) voices.get(d.id)?.onWorklet(d);
}

/* --------------------------- hits, finger, mic -------------------------- */

function strike(u, vel) {
  if (!voice || voice.busy || !voice.insideAt(u)) return;
  ensureAudio();
  voice.strike(u, vel);
}
function setFinger(on, u, rub = 0) { if (voice?.grid) voice.setFinger(on, u, rub); }
function setMic(u) { if (!voice?.grid || !voice.insideAt(u) || voice.spec.kind === 'kick') return; mic = u; voice.setMic(u); }

/* ------------------------------ main loop ------------------------------- */

function frame(now) {
  requestAnimationFrame(frame);
  try { tick(now); } catch (e) { console.warn(e); }
}

function tick(now) {
  if (!paused) {
    if (now - lastUnder > LATENCY.calm && gpuLatency > LATENCY.min) { gpuLatency = Math.max(LATENCY.min, gpuLatency - LATENCY.down); lastUnder = now; }
    // page-side engines keep gpuLatency ahead of the audio clock
    const clock = { running: audio.ready, now: audio.ready ? audio.now : 0, rate: audio.sampleRate, ahead: gpuLatency, maxBatch: TAPE_CAPACITY };
    for (const v of voices.values()) v.tick(clock);
  }
  if (!voice?.grid) return;
  if (voice.surface) { renderer.setSurface(voice.surface); voice.surface = null; }
  renderer.draw({ look: voice.spec.look, shape: voice.spec.look ? 0 : SHAPE_NAMES.indexOf(ui.shape), snapshot: ui.snapshot,
    mic: voice.mic, finger: voice.finger, fingerRadius: FINGER_DRAW_RADIUS, draw: voice.spec.draw });
  meter.draw(now, voice.backend, voice.backend === 'gpu' && gpu.software, voice.engine);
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
  for (let n = 0; n < 50; n++) { const u = [Math.random() * 2 - 1, Math.random() * 2 - 1]; if (voice?.grid && voice.insideAt(u)) { strike(u, 1); break; } }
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
segmented('rate', (v) => { ui.simRate = +v; configure(); });
segmented('shape', (v) => { ui.shape = v; configure(); });
segmented('tool', (v) => { ui.tool = v; });
segmented('view', (v) => { ui.snapshot = v === '1'; });
segmented('inst', (v) => {
  ui.inst = v;
  const cym = v === 'cymbal', kk = v === 'kick';
  const hh = v === 'hihat', plate = cym || hh;
  $('shapeGrp').hidden = plate || kk; $('washGrp').hidden = !plate; $('kickGrp').hidden = !kk; $('hhGrp').hidden = !hh;
  $('tLab').textContent = plate ? 'Thickness' : kk ? 'Batter tuning' : 'Tension';
  $('tLo').textContent = plate ? 'thin, dark' : 'slack, low';
  $('tHi').textContent = plate ? 'thick, bright' : 'tight, high';
  $('dLab').textContent = kk ? 'Muffling' : 'Damping';
  $('hLab').textContent = kk ? 'Beater' : 'Mallet';
  $('hLo').textContent = kk ? 'felt' : 'felt';
  $('hHi').textContent = kk ? 'plastic' : 'wood stick';
  if (kk || hh) { ui.shape = 'round'; pressSegment('shape', 'round'); }
  if (cym) { ui.shape = 'round'; pressSegment('shape', 'round'); }
  mic = MIC_DEFAULT[v];
  configure();
});
for (const id of ['tension', 'damp', 'hard', 'vol', 'wash', 'reso']) {
  $(id).addEventListener('input', (e) => {
    ui[id] = +e.target.value;
    if (id === 'vol') audio.post({ t: 'gain', g: volumeGain() });
    else if (id === 'hard') voice?.setBeater?.(ui);   // the mallet changes with the next hit; the kick's beater now
    else updateParams();
  });
}
segmented('port', (v) => { ui.port = +v; updateParams(); });
$('pedal').addEventListener('input', (e) => { ui.pedal = +e.target.value; movePedal(PEDAL_RATE); });
$('foot').addEventListener('pointerdown', (e) => { e.preventDefault(); setFoot(true); });
for (const ev of ['pointerup', 'pointerleave', 'pointercancel']) $('foot').addEventListener(ev, () => setFoot(false));
document.addEventListener('keydown', (e) => { if (e.code === 'KeyF' && !e.repeat && e.target === document.body) setFoot(true); });
document.addEventListener('keyup', (e) => { if (e.code === 'KeyF') setFoot(false); });
segmented('kmic', (v) => { ui.kmic = v; voice?.setKickMic?.(ui); });
const gridSlider = $('gridsz');
gridSlider.addEventListener('input', () => { $('gridLab').textContent = `${gridSlider.value}×${gridSlider.value} · release to rebuild`; });
gridSlider.addEventListener('change', () => { (ui.gridSize[ui.inst] ||= {})[voice.backend] = +gridSlider.value; configure(); });
$('clear').addEventListener('click', () => {
  voice?.clear();
  renderer.setSurface(null);
});

/* -------------------------------- start --------------------------------- */

(async () => {
  renderer.resize(fig.clientWidth, fig.clientHeight);
  gpu = await GpuEngine.create();
  if (gpu) gpu.lost.then(() => { gpu = null; if (voice?.backend === 'gpu') setStatus('The GPU was lost. Switch to CPU, or reload.', true); });
  else { ui.backend = 'cpu'; pressSegment('engine', 'cpu'); $('engine').querySelector('[data-v=gpu]').disabled = true; }
  await configure();
  if (voice?.backend === 'gpu') { // a gentle first ripple so the page isn't static
    const { G, R } = voice.grid;
    addHit(voice.ex, { x: G / 2 + 0.4 * R, y: G / 2 - 0.2 * R, w: 0.045 * R, amp: 0.5, durS: 60 }, 2);
  }
  requestAnimationFrame(frame);
  // dev build: #bench, or the ` key (an artifact's address can't carry the #)
  if (__DEV__) document.addEventListener('keydown', async (e) => {
    if (e.code !== 'Backquote' || paused) return;
    paused = true; await runBench({ gpu, wasm, wasmMeta, ui, output: status }); paused = false; configure();
  });
  if (__DEV__ && location.hash === '#bench') {
    paused = true;
    await runBench({ gpu, wasm, wasmMeta, ui, output: status });
    paused = false;
    configure();
  }
})();
