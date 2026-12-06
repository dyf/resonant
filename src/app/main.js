import { INSTRUMENTS } from '../instruments/index.js';
import { kick } from '../instruments/kick.js';
import { SHAPE_NAMES } from '../instruments/shapes.js';
import { buildGrid, nearestInside } from '../engine/grid.js';
import { makeExcitation, makeOutput, addHit, advance, retime, ENGINE } from '../engine/params.js';
import { Resampler } from '../engine/resample.js';
import { ModeSolver } from '../modal/solver.js';
import { ModalEngine } from '../modal/engine.js';
import { needsGrid, canUseModes } from '../modal/policy.js';
import { airyModes } from '../engine/coupling.js';
import { GpuEngine, TAPE_CAPACITY } from './gpu.js';
import { AudioOut } from './audio.js';
import { Renderer } from './draw.js';
import { Meter } from './meter.js';
import { runBench } from './bench.js';

/* global __DEV__ */ // replaced at build time: true in the dev build, false in production
const $ = (id) => document.getElementById(id);
const NOTES = ['C', 'C♯', 'D', 'D♯', 'E', 'F', 'F♯', 'G', 'G♯', 'A', 'A♯', 'B'];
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
const run = { spec: null, grid: null, P: null, K: 1, fs: 48000, ex: makeExcitation(), out: null,
  backend: 'gpu', busy: true, paused: false, produced: 0, mic: MIC_DEFAULT.drum, finger: null, surface: null,
  // hybrid playing (src/modal): which engine is sounding, and the page's modal engine for the GPU backend
  engine: 'grid', modal: null, modes: '', gridSince: 0, draining: false, lastVis: null, frames: 0 };

const wasm = Uint8Array.from(atob($('wasm').textContent.trim()), (c) => c.charCodeAt(0));
const wasmMeta = JSON.parse($('wasm-meta').textContent);
const status = $('stat');
const setStatus = (text, bad = false) => { status.textContent = text; status.classList.toggle('bad', bad); };
const fail = (m) => { const e = $('err'); e.textContent = m; e.style.display = 'grid'; };

const renderer = new Renderer($('gl'), $('ov'), fail);
const meter = new Meter({ pct: $('gpuPct'), bar: $('gpuBar'), note: $('gpuNote'), hist: $('gpuHist'), title: $('mTitle') });
const audio = new AudioOut({ workletSource: $('worklet-src').textContent, wasm, onMessage: onWorkletMessage });
let gpu = null;
const wasmReady = WebAssembly.instantiate(wasm).then((r) => r.instance);
let solver = null;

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
  const max = backend === 'gpu' ? gpu.maxGrid(spec) : wasmMeta[spec.id].GMAX;
  const G = Math.max(16, Math.min(max, ui.gridSize[spec.id]?.[backend] ?? base.G));
  return { G, R: (base.R * G) / base.G, max };
}

let cfgToken = 0;
/** Rebuild the simulation after any change of instrument, engine, shape, grid size or sample rate. */
async function configure() {
  const token = ++cfgToken;
  run.busy = true;
  const spec = (run.spec = ALL[ui.inst]);
  if (spec.kind === 'kick') return configureKick(token, spec);
  const backend = (run.backend = ui.backend === 'gpu' && gpu ? 'gpu' : 'cpu');
  const { G, R, max } = gridFor(spec, backend);
  run.grid = buildGrid(spec, G, R, { shape: ui.shape });
  run.fs = ui.simRate;                                  // simulation rate; the output is resampled to the sound card's
  run.K = spec.steps(ui, run.fs, R);
  run.P = spec.setParams(ui, run.fs, run.K, R);
  run.out = makeOutput(spec, run.fs); run.rs = null;
  Object.assign(run.ex, makeExcitation(), { frad: ENGINE.fingerRadius * R, mk: micCell() });
  if (spec.rodTarget) { const z = rodTarget(); run.ex.act = { z, v: 0, T: z, w: PEDAL_RATE }; }
  renderer.setGrid(run.grid);
  Object.assign(run, { engine: 'grid', modal: null, draining: false, lastVis: null, schedMem: {}, modes: spec.modal ? 'computing modes…' : '' });
  const slider = $('gridsz'); slider.max = max; slider.value = G;

  if (backend === 'gpu') {
    try { await gpu.use(spec, run.grid); } catch (e) { fail(e.message); return; }
    if (spec.coupling?.kind === 'stretch' && !spec.modal) gpu.setAiry(airyModes(null, run.grid, 0, 'stretch'));
    audio.post({ t: 'ring' });
  } else {
    audio.post({ t: 'cpu', id: spec.id, G, R, ui: { shape: ui.shape }, K: run.K, fs: run.fs, frad: run.ex.frad, mk: run.ex.mk, cfg: token, act: run.ex.act });
    audio.post({ t: 'params', P: run.P, K: run.K });
  }
  if (token !== cfgToken) return;  // a newer configure() superseded this one
  meter.reset();
  run.busy = false;
  showPitch(); describe();
  if (spec.modal) loadModes(token, spec, run.grid, backend);
}

/* hi-hat pedal: the rod moves towards the pedal's position, critically damped; the foot closes it fast */
const PEDAL_RATE = 2 * Math.PI * 12, FOOT_RATE = 2 * Math.PI * 200, RELEASE_RATE = 2 * Math.PI * 25;
const rodTarget = () => run.spec.rodTarget(ui.foot ? 1 : ui.pedal);
function movePedal(rate) {
  if (!run.spec?.rodTarget) return;
  const act = { T: rodTarget(), w: rate };
  if (run.backend === 'gpu') Object.assign(run.ex.act, act);
  else audio.post({ t: 'act', act });
}
function setFoot(down) {
  if (ui.foot === down || !run.spec?.rodTarget) return;
  ui.foot = down; ensureAudio(); movePedal(down ? FOOT_RATE : RELEASE_RATE);
  $('foot').setAttribute('aria-pressed', String(down));
}

/** The kick: its modal engine runs in the audio worklet whichever engine is chosen; the page draws the batter. */
function configureKick(token, spec) {
  const { G, R } = spec.grid.cpu;
  run.backend = 'cpu'; run.K = 1; run.fs = ui.simRate;
  run.grid = buildGrid(spec, G, R, { shape: 'round' });
  Object.assign(run, { engine: 'modes', modal: null, draining: false, lastVis: null, modes: '' });
  Object.assign(run.ex, makeExcitation(), { mk: micCell() });
  renderer.setGrid(run.grid);
  const slider = $('gridsz'); slider.max = G; slider.value = G;
  sendKick(true);
  if (token !== cfgToken) return;
  meter.reset(); run.busy = false;
  showPitch(); describe();
}

/** Build the kick model for the current controls and send it to the worklet (which keeps the motion). */
function sendKick(first = false) {
  const spec = run.spec, model = spec.build(ui, run.fs), display = spec.display(model, run.grid);
  run.kick = model; run.kickTones = spec.tones(model);
  const { kept, cav, P, ...plain } = model;                 // what the engine needs
  const dmax = 2e-3;                                        // draw 2 mm of head motion as full scale
  audio.post({ t: 'kick', model: plain, beater: spec.beater(ui.hard), gain: spec.outGain[ui.kmic],
    display: { idx: display.idx, basis: display.basis, ix: run.grid.ix, scale: 1 / (30 * dmax) }, NN: run.grid.NN });
  if (first) audio.post({ t: 'kickMic', mic: ui.kmic, gain: spec.outGain[ui.kmic] });
  run.modes = `${model.M.toLocaleString()} modes`;
}
let kickTimer = 0;
const kickLater = () => { clearTimeout(kickTimer); kickTimer = setTimeout(() => { if (run.spec.kind === 'kick') { sendKick(); showPitch(); describe(); } }, 60); };

/** Solve for the instrument's modes (cached), then hand them to whichever engine plays. */
async function loadModes(token, spec, grid, backend) {
  try {
    solver ??= new ModeSolver({ wasmInstance: await wasmReady, workerSource: $('modes-worker').textContent });
    const { modes, ops, airy } = await solver.get(spec, grid, run.K);
    if (token !== cfgToken) return;
    if (backend === 'gpu') {
      const m = new ModalEngine(await wasmReady, spec);
      m.setModes(modes, grid, ops, airy); m.setParams(run.P, run.K, run.fs); m.setMic(run.ex.mk);
      if (token !== cfgToken) return;
      gpu.setAiry(airy);
      run.modal = m;
    } else audio.post({ t: 'modes', cfg: token, modes, ops, airy });
    run.modes = `${modes.count.toLocaleString()} modes`;
  } catch (e) {
    console.warn('modes unavailable', e);
    run.modes = 'modes unavailable, grid only';
  }
  if (token === cfgToken) describe();
}

function updateParams() {
  if (run.spec.kind === 'kick') { kickLater(); return; }
  const K = run.spec.steps(ui, run.fs, run.grid.R);
  if (K !== run.K && run.backend === 'gpu' && !run.busy) {
    // the step length changes: retime the modes and (queued between batches) the GPU grid, keeping the motion
    run.modal?.retime(K / run.K); gpu.retime(K / run.K);
  }
  run.K = K;
  run.P = run.spec.setParams(ui, run.fs, run.K, run.grid.R);
  run.modal?.setParams(run.P, run.K, run.fs);
  if (run.backend === 'cpu') audio.post({ t: 'params', P: run.P, K: run.K });
  showPitch(); describe();
}

/** Resample the simulation's output to the sound card's rate and send it. */
function sendSamples(s) {
  if (!run.rs || run.rs.outRate !== audio.sampleRate || run.rs.inRate !== run.fs) run.rs = new Resampler(run.fs, audio.sampleRate);
  audio.post({ t: 'samples', s: run.rs.push(run.out(s)).slice() });   // a compact copy: those are views of reused buffers
}

function showPitch() {
  if (run.spec.kind === 'kick') {
    const t = run.kickTones ?? {};
    $('hz').textContent = t.boom ? `${Math.round(t.boom)} Hz` : '—';
    $('note').textContent = t.punch ? `boom · punch near ${Math.round(t.punch)} Hz (air in the shell)` : 'boom';
    return;
  }
  const s = run.spec, f = s.pitch(ui, run.fs, run.K, run.grid.R, run.P);
  if (!f) { $('hz').textContent = s.noPitch[0]; $('note').textContent = s.noPitch[1]; return; }
  const n = Math.round(12 * Math.log2(f / 440) + 69);
  $('hz').textContent = Math.round(f) + ' Hz';
  $('note').textContent = `fundamental · near ${NOTES[((n % 12) + 12) % 12]}${Math.floor(n / 12) - 1}`;
}

function describe() {
  const g = run.grid, onGpu = run.backend === 'gpu';
  if (run.spec.kind === 'kick') {
    $('gridLab').textContent = 'drawing only';
    setStatus(`Kick on the CPU (WebAssembly in the audio thread): both heads, the air in the shell and the room as ${run.modes}, ` +
      `${run.fs.toLocaleString()} steps a second. Click or press space to kick; the finger buries the beater.` + (audio.ready ? '' : ' Sound starts on your first hit.'));
    return;
  }
  $('gridLab').textContent = `${g.G}×${g.G} · ${g.ix.length.toLocaleString()} cells`;
  const crash = run.spec.coupling && run.modes === 'computing modes…' ? ' The crash (wash) starts once the modes are ready.' : '';
  const where = onGpu ? `GPU (${gpu.name}${gpu.software ? ', software mode, will be slow' : ''})` : 'CPU (WebAssembly in the audio thread)';
  setStatus(`${run.spec.name} on the ${where}: ${g.G}×${g.G} grid, ${g.ix.length.toLocaleString()} cells, ` +
    `${(run.fs * run.K).toLocaleString()} steps a second` + (run.modes ? `; ${run.modes} for clean ringing (the grid plays crashes and the finger).` : '.') + crash + (audio.ready ? '' : ' Sound starts on your first hit.') +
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
  if (d.t === 'vis' && run.backend === 'cpu') { run.surface = d; run.engine = d.engine; meter.sample(d.load); }
  else if (d.t === 'under') { gpuLatency = Math.min(LATENCY.max, gpuLatency + LATENCY.up); lastUnder = performance.now(); }
  else if (d.t === 'err') { console.warn('audio engine:', d.m); setStatus('Audio engine error: ' + d.m.split('\n')[0], true); }
}

/* --------------------------- hits, finger, mic -------------------------- */

function strike(u, vel) {
  if (run.busy || !insideAt(u)) return;
  ensureAudio();
  if (run.spec.kind === 'kick') { audio.post({ t: 'kickStroke', v: run.spec.speed(vel), hold: 0 }); return; }
  const s = run.spec, [x, y] = toGrid(u), R = run.grid.R;
  const h = { x, y, w: s.hit.width(ui.hard) * R, amp: s.hit.amp * vel, durS: Math.max(3, Math.round(run.fs * s.hit.seconds(ui.hard))) };
  if (run.backend === 'gpu') addHit(run.ex, h, run.ex.samp + 1);
  else audio.post({ t: 'hit', h });
}

function setFinger(on, u, rub = 0) {
  run.finger = on ? u : null;
  if (!run.grid) return;
  if (run.spec.kind === 'kick') {   // a buried stroke: the foot keeps the beater on the head while the finger is down
    if (on && !rub) audio.post({ t: 'kickStroke', v: run.spec.speed(0.8), hold: run.spec.hold });
    else if (!on) audio.post({ t: 'kickRelease' });
    return;
  }
  const pos = on ? toGrid(u) : run.ex.fpos;
  if (run.backend === 'gpu') { run.ex.finger = on; run.ex.fpos = pos; if (rub) run.ex.rub = Math.max(run.ex.rub, rub); }
  else audio.post({ t: 'finger', on, pos, rub });
}

function setMic(u) {
  if (!insideAt(u) || run.spec.kind === 'kick') return;
  run.mic = u; run.ex.mk = micCell();
  run.modal?.setMic(run.ex.mk);
  if (run.backend === 'cpu') audio.post({ t: 'mic', mk: run.ex.mk });
}

/* ------------------------------ main loop ------------------------------- */

function frame(now) {
  requestAnimationFrame(frame);
  try { tick(now); } catch (e) { console.warn(e); }
}

function tick(now) {
  if (!run.paused && !run.busy && run.backend === 'gpu') {
    if (now - lastUnder > LATENCY.calm && gpuLatency > LATENCY.min) { gpuLatency = Math.max(LATENCY.min, gpuLatency - LATENCY.down); lastUnder = now; }
    // keep the engines exactly in step with the audio clock, gpuLatency ahead
    // run.produced counts output samples (the sound card's rate); k is in simulation samples
    const fs = run.fs, out = audio.sampleRate, send = audio.ready;
    let k;
    if (send) { const t = audio.now * out; if (run.produced < t) run.produced = t; k = Math.min(TAPE_CAPACITY, Math.round(((t + gpuLatency * out - run.produced) * fs) / out)); }
    else k = Math.round(fs / 60);
    if (k > 0) (run.engine === 'modal' ? playModes : playGrid)(k, send);
  }
  if (run.surface) { renderer.setSurface(run.surface); run.surface = null; }
  if (run.grid) renderer.draw({ look: run.spec.look, shape: run.spec.look ? 0 : SHAPE_NAMES.indexOf(ui.shape), snapshot: ui.snapshot,
    mic: run.mic, finger: run.finger, fingerRadius: FINGER_DRAW_RADIUS, draw: run.spec.draw });
  meter.draw(now, run.backend, run.backend === 'gpu' && gpu.software, run.engine);
}

/** GPU backend, modes sounding: run them here on the page; hand over to the GPU grid when needed. */
function playModes(k, send) {
  const m = run.modal;
  if (!m?.ready || needsGrid(run.spec, run.P, run.ex, k)) {
    if (m?.ready) gpu.writeState(m.toGrid());
    run.engine = 'grid'; run.gridSince = run.ex.samp;
    return playGrid(k, send);
  }
  const t0 = performance.now();
  const s = m.run(k, run.ex);
  advance(run.ex, k, run.fs);
  if (send) { sendSamples(s); run.produced += (k * audio.sampleRate) / run.fs; }
  if (++run.frames % 3 === 0) run.surface = m.field(Math.exp(-0.05 / ENGINE.glowTime));
  meter.sample((performance.now() - t0) / ((k / run.fs) * 1000));
}

/** A read-back state's previous step, retimed if the step count has changed since it was simulated. */
const prevAtK = (v) => (v.K === run.K ? v.prev : retime(v.u, v.prev, run.K / v.K));

/** GPU backend, grid sounding. Once the crash has faded, stop submitting, let the GPU finish, and hand its state to the modes. */
function playGrid(k, send) {
  if (run.draining) {
    if (gpu.busy || !run.lastVis) return;
    const v = run.lastVis;
    run.modal.fromGrid(v.u, prevAtK(v)); run.modal.setGlow(v.e);
    run.engine = 'modal'; run.draining = false;
    return playModes(k, send);
  }
  const Kd = run.K;
  // instruments that know when parts of the GPU work don't matter (the hi-hat) say so per batch
  const P0 = run.P;
  if (run.spec.schedule) run.P = { ...P0, ...run.spec.schedule(P0, run.grid, run.ex, run.lastVis, run.fs, (run.schedMem ??= {})) };
  const sent = gpu.dispatch(k, run, {
    samples: (s) => { if (send) sendSamples(s); },
    vis: (v) => {
      v.K = Kd;                      // the step count this state was simulated with
      run.surface = v; run.lastVis = v;
      if (run.modal?.ready && run.engine === 'grid' && !run.draining &&
          canUseModes(run.spec, run.P, run.grid, run.ex, v.u, prevAtK(v), (run.ex.samp - run.gridSince) / run.fs, 128, run.modal.ctx)) run.draining = true;
    },
    timing: (wallMs, gpuMs, audioMs) => meter.sample(wallMs / audioMs, gpuMs != null ? gpuMs / audioMs : null),
  });
  run.P = P0;
  if (sent && send) run.produced += (k * audio.sampleRate) / run.fs;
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
  run.mic = MIC_DEFAULT[v];
  configure();
});
for (const id of ['tension', 'damp', 'hard', 'vol', 'wash', 'reso']) {
  $(id).addEventListener('input', (e) => {
    ui[id] = +e.target.value;
    if (id === 'vol') audio.post({ t: 'gain', g: volumeGain() });
    else if (id === 'hard') { if (run.spec?.kind === 'kick') audio.post({ t: 'kickBeater', beater: run.spec.beater(ui.hard) }); }
    else updateParams();
  });
}
segmented('port', (v) => { ui.port = +v; updateParams(); });
$('pedal').addEventListener('input', (e) => { ui.pedal = +e.target.value; movePedal(PEDAL_RATE); });
$('foot').addEventListener('pointerdown', (e) => { e.preventDefault(); setFoot(true); });
for (const ev of ['pointerup', 'pointerleave', 'pointercancel']) $('foot').addEventListener(ev, () => setFoot(false));
document.addEventListener('keydown', (e) => { if (e.code === 'KeyF' && !e.repeat && e.target === document.body) setFoot(true); });
document.addEventListener('keyup', (e) => { if (e.code === 'KeyF') setFoot(false); });
segmented('kmic', (v) => { ui.kmic = v; if (run.spec?.kind === 'kick') audio.post({ t: 'kickMic', mic: v, gain: run.spec.outGain[v] }); });
const gridSlider = $('gridsz');
gridSlider.addEventListener('input', () => { $('gridLab').textContent = `${gridSlider.value}×${gridSlider.value} · release to rebuild`; });
gridSlider.addEventListener('change', () => { (ui.gridSize[ui.inst] ||= {})[run.backend] = +gridSlider.value; configure(); });
$('clear').addEventListener('click', () => {
  if (run.backend === 'gpu') { gpu.clear(); run.modal?.reset(); } else audio.post({ t: 'clear' });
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
  // dev build: #bench, or the ` key (an artifact's address can't carry the #)
  if (__DEV__) document.addEventListener('keydown', async (e) => {
    if (e.code !== 'Backquote' || run.paused) return;
    run.paused = true; await runBench({ gpu, wasm, wasmMeta, ui, output: status }); run.paused = false; configure();
  });
  if (__DEV__ && location.hash === '#bench') {
    run.paused = true;
    await runBench({ gpu, wasm, wasmMeta, ui, output: status });
    run.paused = false;
    configure();
  }
})();
