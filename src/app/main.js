import { INSTRUMENTS } from '../instruments/index.js';
import { kick } from '../instruments/kick.js';
import { tom } from '../instruments/tom.js';
import { SHAPE_NAMES } from '../instruments/shapes.js';
import { defaultsFor } from '../instruments/controls.js';
import { addHit } from '../engine/params.js';
import { ModeSolver } from '../modal/solver.js';
import { GpuEngine, TAPE_CAPACITY } from './gpu.js';
import { AudioOut } from './audio.js';
import { Renderer } from './draw.js';
import { Meter } from './meter.js';
import { runBench } from './bench.js';
import { makeVoice } from './voices.js';
import { MidiIn } from './midi.js';
import { PIECES, keyName } from './kit.js';
import { startThread, refuseThreads } from './thread.js';

/* global __DEV__ */ // replaced at build time: true in the dev build, false in production
const $ = (id) => document.getElementById(id);
// seconds of audio the GPU engine computes ahead: what a hit waits before it sounds. Starts low; each time the
// worklet runs dry it grows (up to the max), and it creeps back down after a while without dropouts.
const LATENCY = { min: 0.04, max: 0.15, up: 0.02, down: 0.005, calm: 8000 };
let gpuLatency = LATENCY.min, lastUnder = 0;
const ALL = { ...INSTRUMENTS, kick, tom };   // the kick and toms are modal (src/kick), outside the grid instruments' code generators
const specOf = (piece) => ALL[PIECES[piece].inst];
const FINGER_DRAW_RADIUS = 0.059;   // in instrument radii

/* ------------------------------- state ------------------------------- */

// settings for the whole page; each instrument's own (below) fall back to these
const shared = { inst: 'drum', backend: 'gpu', tool: 'stick', snapshot: false, simRate: 48000, vol: 0.6, room: 0.15, foot: false };
// per piece of the kit (kit.js): its controls' values (spec.controls, then the piece's preset) and mic, over the shared settings
const settings = {};
const settingsFor = (inst) => (settings[inst] ??= Object.assign(Object.create(shared), defaultsFor(specOf(inst)), PIECES[inst].preset, { mic: PIECES[inst].mic ?? [0.3, 0] }));
let ui = settingsFor('drum');   // the instrument on show: the controls read and write its settings
// the voices playing, one per instrument once it has been played, and the one on show
const voices = new Map();
let voice = null, paused = false;

const wasm = Uint8Array.from(atob($('wasm').textContent.trim()), (c) => c.charCodeAt(0));
const wasmMeta = JSON.parse($('wasm-meta').textContent);
const status = $('stat');
const setStatus = (text, bad = false) => { status.textContent = text; status.classList.toggle('bad', bad); };
const fail = (m) => { const e = $('err'); e.textContent = m; e.style.display = 'grid'; };

const renderer = new Renderer($('gl'), $('ov'), fail);
const meter = new Meter({ pct: $('gpuPct'), bar: $('gpuBar'), note: $('gpuNote'), hist: $('gpuHist'), title: $('mTitle') });
const audio = new AudioOut({ workletSource: $('worklet-src').textContent, wasm, onMessage: onWorkletMessage });
let gpu = null, solver = null;
const wasmModule = WebAssembly.compile(wasm), wasmReady = wasmModule.then((m) => WebAssembly.instantiate(m));
// what voices share
const env = {
  get gpu() { return gpu; }, audio, wasmMeta, wasmBytes: wasm,
  threads: () => startThread($('voice-worker').textContent),
  // a voice's worker thread could not start after all: no more threads; rebuild it in the audio thread
  threadFailed: (v) => { refuseThreads(); for (const [inst, x] of voices) if (x === v) build(inst); },
  instance: async () => WebAssembly.instantiate(await wasmModule),
  solver: async () => (solver ??= new ModeSolver({ wasmInstance: await wasmReady, workerSource: $('modes-worker').textContent })),
  load: (v, wall, gpuFrac) => { if (v === voice) meter.sample(wall, gpuFrac); },
  changed: (v) => { if (v === voice) { showPitch(); describe(); } },
};

/* ---------------------------- configuration ---------------------------- */

/* hi-hat pedal: the rod moves towards the pedal's position, critically damped; the foot closes it fast */
const PEDAL_RATE = 2 * Math.PI * 12, FOOT_RATE = 2 * Math.PI * 200, RELEASE_RATE = 2 * Math.PI * 25;
const rod = (spec, s, rate = PEDAL_RATE) => (spec.rodTarget ? { T: spec.rodTarget(shared.foot ? 1 : s.pedal), w: rate } : null);

let vid = 0;
/**
 * (Re)build one instrument's voice: after a change of engine, shape, grid size or sample rate. The same kind of
 * voice rebuilds in place (keeping its id, level and pan); another replaces it.
 */
async function build(inst) {
  const spec = specOf(inst), s = settingsFor(inst), backend = shared.backend === 'gpu' && gpu ? 'gpu' : 'cpu';
  let v = voices.get(inst);
  if (!v || v.backend !== backend) {
    if (v) v.drop();
    v = makeVoice(`v${++vid}`, spec, backend, env);
    voices.set(inst, v);
    const k = PIECES[inst]; v.mix = { gain: k.gain, pan: k.pan }; v.name = k.name;
  }
  try { return (await v.configure(s, { mic: s.mic, rod: rod(spec, s) })) ? v : null; } catch (e) { fail(e.message); return null; }
}
/** Show an instrument: its picture, controls and readouts (building its voice the first time). */
let showToken = 0;
async function show(inst) {
  const token = ++showToken;
  shared.inst = inst; ui = settingsFor(inst); syncControls();
  const v = voices.get(inst)?.grid ? voices.get(inst) : await build(inst);
  if (!v || token !== showToken) return;
  voice = v;
  renderer.setGrid(v.grid); renderer.setSurface(null);
  const slider = $('gridsz'); slider.max = v.maxG; slider.value = v.grid.G;
  meter.reset();
  showPitch(); describe();
}
/** Rebuild the instrument on show (a change that only it needs). */
async function configure() {
  const token = ++showToken, inst = shared.inst, v = await build(inst);
  if (!v || token !== showToken) return;
  voice = v;
  renderer.setGrid(v.grid);
  const slider = $('gridsz'); slider.max = v.maxG; slider.value = v.grid.G;
  meter.reset();
  showPitch(); describe();
}
/** Rebuild every voice (engine or sample rate changed). */
async function configureAll() {
  const others = [...voices.keys()].filter((i) => i !== shared.inst);
  await configure();
  for (const i of others) await build(i);
}

/** The hi-hat's rod follows the pedal (and the foot), whether or not the hi-hat is on show. */
function movePedal(rate) {
  const v = voices.get('hihat'); if (!v || v.busy) return;
  const r = rod(v.spec, settingsFor('hihat'), rate); v.setRod(r.T, r.w);
}
function setFoot(down) {
  if (shared.foot === down) return;
  shared.foot = down; ensureAudio(); movePedal(down ? FOOT_RATE : RELEASE_RATE);
  $('foot')?.setAttribute('aria-pressed', String(down));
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
    audio.post({ t: 'gain', g: volumeGain() }); audio.post({ t: 'room', v: shared.room });
    return configureAll();   // the worklet sides of the voices are made now
  }).catch((e) => { console.warn(e); setStatus('Could not start audio in this browser.', true); });
}
const volumeGain = () => 0.4 + 4 * shared.vol ** 2;

// for tests: each instrument's loudest output sample since the last call, as the worklet mixed it
let peaksWanted = null;
window.kitPeaks = () => new Promise((res) => { peaksWanted = res; audio.post({ t: 'peaks' }); })
  .then((v) => Object.fromEntries([...voices].map(([inst, x]) => [inst, { peak: v[x.id] ?? 0, where: x.backend === 'gpu' ? 'gpu' : x.thread() }])));

function onWorkletMessage(d) {
  if (d.t === 'peaks') { peaksWanted?.(d.v); peaksWanted = null; return; }
  if (d.t === 'under') { gpuLatency = Math.min(LATENCY.max, gpuLatency + LATENCY.up); lastUnder = performance.now(); }
  else if (d.t === 'err') { console.warn('audio engine:', d.m); setStatus('Audio engine error: ' + d.m.split('\n')[0], true); }
  else if (d.id) { for (const v of voices.values()) if (v.id === d.id) v.onWorklet(d); }
}

/* --------------------------- hits, finger, mic -------------------------- */

function strike(u, vel, v = voice, at) {
  if (!v || v.busy || !v.insideAt(u)) return;
  ensureAudio();
  v.strike(u, vel, at);
}
/** Play an instrument whether or not it is on show (keys, MIDI): at its usual spot, building it the first time. */
async function play(inst, vel, at, where) {
  let v = voices.get(inst);
  if (!v) { v = await build(inst); if (!v) return; }
  const [x, y] = where ?? PIECES[inst].at ?? [0.3, 0.1], j = 0.04;   // a little scatter, as real sticks have
  for (let n = 0; n < 20; n++) { const u = [x + j * (Math.random() * 2 - 1), y + j * (Math.random() * 2 - 1)]; if (v.insideAt(u)) return strike(u, vel, v, at); }
}
function setFinger(on, u, rub = 0) { if (voice?.grid) voice.setFinger(on, u, rub); }
function setMic(u) { if (!voice?.grid || !voice.insideAt(u) || voice.spec.kind === 'kick') return; ui.mic = u; voice.setMic(u); }

/* --------------------------------- MIDI --------------------------------- */

const MIDI_CPU_DELAY = 0.012;   // s: a MIDI stroke sounds this long after it was played on the CPU engine (the GPU's look-ahead on the GPU)
/** A time on the performance clock (ms) on the audio clock (s). */
function toAudioTime(ms) {
  const ts = audio.ctx?.getOutputTimestamp?.();
  return ts?.performanceTime ? ts.contextTime + (ms - ts.performanceTime) / 1000 : audio.now;
}
const midi = new MidiIn({
  play: (inst, vel, ms, where) => {
    const v = voices.get(inst), delay = v?.backend === 'gpu' ? gpuLatency : MIDI_CPU_DELAY;
    play(inst, vel, toAudioTime(ms) + delay, where);
  },
  pedal: (p, fast) => {
    settingsFor('hihat').pedal = p;
    if (shared.inst === 'hihat' && $('pedal')) $('pedal').value = p;
    movePedal(fast ? FOOT_RATE : 2 * Math.PI * 40);   // follow the foot closely: the kit sends its position often
  },
  chick: () => { setFoot(true); setTimeout(() => setFoot(false), 90); },
  status: (t) => { $('midiStat').textContent = t; },
});
$('midi').addEventListener('click', async () => {
  await ensureAudio();
  for (const inst of Object.keys(PIECES)) if (!voices.get(inst)) await build(inst);   // the whole kit, ready for the first stroke
  midi.connect();
});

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
    gpu?.beginFrame();   // every GPU voice's batch in one submit
    try { for (const v of voices.values()) v.tick(clock); } finally { gpu?.endFrame(); }
  }
  if (!voice?.grid) return;
  if (voice.surface) { renderer.setSurface(voice.surface); voice.surface = null; }
  renderer.draw({ look: voice.spec.look, shape: voice.spec.look ? 0 : SHAPE_NAMES.indexOf(ui.shape), snapshot: ui.snapshot,
    mic: voice.mic, finger: voice.finger, fingerRadius: FINGER_DRAW_RADIUS, draw: voice.spec.draw });
  meter.draw(now, voice.backend, voice.backend === 'gpu' && gpu.software, voice.asleep ? 'asleep' : voice.engine);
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
// the kit's keys work wherever the focus is (a control just clicked, say), except where typing goes
const typing = (t) => t.isContentEditable || t.tagName === 'TEXTAREA' || (t.tagName === 'INPUT' && t.type !== 'range');
document.addEventListener('keydown', (e) => {
  if (e.repeat || typing(e.target)) return;
  if (e.code === 'Space') {
    if (e.target !== document.body) return;   // space presses a focused button
    e.preventDefault();
    for (let n = 0; n < 50; n++) { const u = [Math.random() * 2 - 1, Math.random() * 2 - 1]; if (voice?.grid && voice.insideAt(u)) { strike(u, 1); break; } }
    return;
  }
  // the kit's keys play each instrument, on show or not
  for (const [inst, k] of Object.entries(PIECES)) if (e.code === k.key) { e.preventDefault(); play(inst, e.shiftKey ? 0.5 : 1); }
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

/**
 * The instrument on show's own controls, drawn from its declaration (spec.controls, src/instruments/controls.js)
 * with its current values. A change goes into its settings and is applied as the control says (on).
 */
function syncControls() {
  pressSegment('inst', shared.inst);
  const box = $('instControls'), spec = specOf(shared.inst);
  box.replaceChildren(...(spec.controls ?? []).map((c) => control(c)));
}
const HOLDS = { foot: setFoot };   // the page actions a held button can drive
function control(c) {
  const el = (tag, props = {}, ...kids) => { const e = Object.assign(document.createElement(tag), props); e.append(...kids); return e; };
  if (c.kind === 'slider') {
    const input = el('input', { id: c.id, type: 'range', min: c.min, max: c.max, step: c.step, value: ui[c.id] });
    input.addEventListener('input', () => { ui[c.id] = +input.value; apply(c); });
    return el('label', { className: 'sl', id: `${c.id}Grp` }, el('span', { textContent: c.label }), input,
      el('small', {}, el('span', { textContent: c.lo }), el('span', { textContent: c.hi })));
  }
  if (c.kind === 'choice') {
    const seg = el('div', { className: 'seg', id: c.id }, ...c.options.map(([v, label]) => {
      const b = el('button', { type: 'button', textContent: label });
      b.dataset.v = String(v); b.setAttribute('aria-pressed', String(v === ui[c.id]));
      return b;
    }));
    seg.addEventListener('click', (e) => {
      const b = e.target.closest('button'); if (!b) return;
      const v = c.options.find(([x]) => String(x) === b.dataset.v)[0];
      for (const x of seg.children) x.setAttribute('aria-pressed', String(x === b));
      ui[c.id] = v; apply(c);
    });
    return el('div', { className: 'grp', id: `${c.id}Grp` }, el('span', { textContent: c.label }), seg);
  }
  if (c.kind === 'hold') {
    const b = el('button', { type: 'button', id: c.id, textContent: c.text });
    b.setAttribute('aria-pressed', 'false');
    const act = HOLDS[c.action];
    b.addEventListener('pointerdown', (e) => { e.preventDefault(); act(true); });
    for (const ev of ['pointerup', 'pointerleave', 'pointercancel']) b.addEventListener(ev, () => act(false));
    return el('div', { className: 'grp', id: `${c.id}Grp` }, el('span', { textContent: c.label }), el('div', { className: 'seg' }, b));
  }
  throw new Error(`unknown control kind ${c.kind}`);
}
/** Apply a control's change to the instrument on show, as its declaration says. */
function apply(c) {
  if (c.on === 'params') updateParams();
  else if (c.on === 'rebuild') configure();
  else if (c.on === 'rod') movePedal(PEDAL_RATE);
  else if (c.on !== 'next') voice?.[c.on]?.(ui);
}

segmented('engine', (v) => { shared.backend = v; configureAll(); });
segmented('rate', (v) => { shared.simRate = +v; configureAll(); });
segmented('tool', (v) => { shared.tool = v; });
segmented('view', (v) => { shared.snapshot = v === '1'; });
// the picker and the key hint, from the kit
$('inst').replaceChildren(...Object.entries(PIECES).map(([id, p]) => {
  const b = document.createElement('button'); b.dataset.v = id; b.textContent = p.name; b.setAttribute('aria-pressed', String(id === shared.inst)); return b;
}));
$('keys').innerHTML = `Keys: ${Object.values(PIECES).filter((p) => p.key).map((p) => `<kbd>${keyName(p.key)}</kbd> ${p.name.toLowerCase()}`).join(', ')}, <kbd>F</kbd> hi-hat foot; with shift, softer. They play an instrument even while another is on show.`;
segmented('inst', (v) => { show(v); });
$('vol').addEventListener('input', (e) => { shared.vol = +e.target.value; audio.post({ t: 'gain', g: volumeGain() }); });
$('room').addEventListener('input', (e) => { shared.room = +e.target.value; audio.post({ t: 'room', v: shared.room }); });
document.addEventListener('keydown', (e) => { if (e.code === 'KeyF' && !e.repeat && !typing(e.target)) setFoot(true); });
document.addEventListener('keyup', (e) => { if (e.code === 'KeyF') setFoot(false); });
const gridSlider = $('gridsz');
gridSlider.addEventListener('input', () => { $('gridLab').textContent = `${gridSlider.value}×${gridSlider.value} · release to rebuild`; });
gridSlider.addEventListener('change', () => { (ui.gridSize ??= {})[voice.backend] = +gridSlider.value; configure(); });
$('clear').addEventListener('click', () => {
  voice?.clear();
  renderer.setSurface(null);
});

/* -------------------------------- start --------------------------------- */

(async () => {
  renderer.resize(fig.clientWidth, fig.clientHeight);
  gpu = await GpuEngine.create();
  if (gpu) gpu.lost.then(() => { gpu = null; if (voice?.backend === 'gpu') setStatus('The GPU was lost. Switch to CPU, or reload.', true); });
  else { shared.backend = 'cpu'; pressSegment('engine', 'cpu'); $('engine').querySelector('[data-v=gpu]').disabled = true; }
  await show(shared.inst);
  if (voice?.backend === 'gpu') { // a gentle first ripple so the page isn't static
    const { G, R } = voice.grid;
    addHit(voice.ex, { x: G / 2 + 0.4 * R, y: G / 2 - 0.2 * R, w: 0.045 * R, amp: 0.5, durS: 60 }, 2);
  }
  requestAnimationFrame(frame);
  // dev build: #bench, or the ` key (an artifact's address can't carry the #)
  if (__DEV__) document.addEventListener('keydown', async (e) => {
    if (e.code !== 'Backquote' || paused) return;
    paused = true; await runBench({ gpu, wasm, wasmMeta, ui: { ...shared, ...ui }, output: status, threads: env.threads }); paused = false; configureAll();
  });
  if (__DEV__ && location.hash === '#bench') {
    paused = true;
    await runBench({ gpu, wasm, wasmMeta, ui: { ...shared, ...ui }, output: status, threads: env.threads });
    paused = false;
    configureAll();
  }
})();
