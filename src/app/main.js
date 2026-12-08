import { INSTRUMENTS } from '../instruments/index.js';
import { kick } from '../instruments/kick.js';
import { tom } from '../instruments/tom.js';
import { bass, guitar, CHORDS } from '../instruments/strings.js';
import { SHAPE_NAMES } from '../instruments/shapes.js';
import { defaultsFor } from '../instruments/controls.js';
import { addHit } from '../engine/params.js';
import { ModeSolver } from '../modal/solver.js';
import { GpuEngine, TAPE_CAPACITY } from './gpu.js';
import { AudioOut } from './audio.js';
import { Renderer } from './draw.js';
import { Meter } from './meter.js';
import { runBench } from './bench.js';
import { makeVoice, cpuCost } from './voices.js';
import { ThreadPool } from './pool.js';
import { MidiIn } from './midi.js';
import { PIECES, keyName, BASS_KEYS, GUITAR_KEYS } from './kit.js';
import { Clock, placeVoice } from './clock.js';
import { startThread, refuseThreads, threadsAllowed } from './thread.js';

/* global __DEV__ */ // replaced at build time: true in the dev build, false in production
const $ = (id) => document.getElementById(id);
// seconds of audio the GPU engine computes ahead: what a hit waits before it sounds. Starts low; each time the
// worklet runs dry it grows (up to the max), and it creeps back down after a while without dropouts.
const ALL = { ...INSTRUMENTS, kick, tom, bass, guitar };   // the kick, toms, bass and guitar are modal assemblies (src/parts), outside the grid instruments' code generators
const specOf = (piece) => ALL[PIECES[piece].inst];
const FINGER_DRAW_RADIUS = 0.059;   // in instrument radii

/* ------------------------------- state ------------------------------- */

// settings for the whole page; each instrument's own (below) fall back to these
// the engine at start: Auto, unless the address says (#engine=gpu, cpu or auto)
const startEngine = /[#?&]engine=(auto|gpu|cpu)/.exec(location.href)?.[1] ?? 'auto';
const shared = { inst: 'drum', backend: startEngine, tool: 'stick', snapshot: false, simRate: 48000, vol: 0.6, room: 0.15, foot: false };
// per piece of the kit (kit.js): its controls' values (spec.controls, then the piece's preset) and mic, over the shared settings
const settings = {};
const settingsFor = (inst) => (settings[inst] ??= Object.assign(Object.create(shared), defaultsFor(specOf(inst)), PIECES[inst].preset, { mic: PIECES[inst].mic ?? [0.3, 0] }));
let ui = settingsFor('drum');   // the instrument on show: the controls read and write its settings
// the voices playing, one per instrument once it has been played, and the one on show
const voices = new Map();
let voice = null, paused = false;
const isStrings = (v) => v?.spec.kind === 'strings';
const drawable = (v) => !!v && (!!v.grid || isStrings(v));
/** How a string instrument is drawn and pointed at: its strings' count and names, scale, frets, pickups. */
const stringLook = (spec) => ({ n: spec.open.length, names: spec.stringNames, scale: spec.scale, frets: spec.maxFret, pickups: [spec.def.pickups.neck, spec.def.pickups.bridge] });
/** The picture for a voice: its grid, or (a string instrument) none: it draws its strings. */
function showVoice(v) {
  if (v.grid) { renderer.setGrid(v.grid); const slider = $('gridsz'); slider.max = v.maxG; slider.value = v.grid.G; }
  else renderer.grid = null;
  $('gridsz').closest('label').style.display = v.grid ? '' : 'none';
}

const wasm = Uint8Array.from(atob($('wasm').textContent.trim()), (c) => c.charCodeAt(0));
const wasmMeta = JSON.parse($('wasm-meta').textContent);
const status = $('stat');
const setStatus = (text, bad = false) => { status.textContent = text; status.classList.toggle('bad', bad); };
const fail = (m) => { const e = $('err'); e.textContent = m; e.style.display = 'grid'; };

const renderer = new Renderer($('gl'), $('ov'), fail);
const meter = new Meter({ pct: $('gpuPct'), bar: $('gpuBar'), note: $('gpuNote'), hist: $('gpuHist'), title: $('mTitle') });
const audio = new AudioOut({ workletSource: $('worklet-src').textContent, wasm, onMessage: onWorkletMessage });
const clock = new Clock(audio);   // one output delay for every voice
let gpu = null, solver = null, pool = null, poolFor = null;
const wasmModule = WebAssembly.compile(wasm), wasmReady = wasmModule.then((m) => WebAssembly.instantiate(m));
// what voices share
const env = {
  get gpu() { return gpu; }, audio, wasmMeta, wasmBytes: wasm,
  threads: () => startThread($('voice-worker').textContent),
  pool: () => {   // the CPU voices' threads, for the audio output there is now
    if (!audio.ready) return null;
    if (poolFor !== audio.node) { pool?.close(); pool = new ThreadPool({ start: env.threads, bytes: wasm, rate: audio.sampleRate }); poolFor = audio.node; }
    return pool;
  },
  // a voice's worker thread could not start after all: no more threads; rebuild it in the audio thread
  threadFailed: (v) => { refuseThreads(); for (const [inst, x] of voices) if (x === v) build(inst); },
  instance: async () => WebAssembly.instantiate(await wasmModule),
  solver: async () => (solver ??= new ModeSolver({ wasmInstance: await wasmReady, workerSource: $('modes-worker').textContent })),
  load: (v, wall, gpuFrac) => {
    if (v.backend === 'cpu' && Number.isFinite(wall)) v.cpuLoad = v.cpuLoad == null ? wall : 0.8 * v.cpuLoad + 0.2 * wall;
    if (v === voice) meter.sample(wall, gpuFrac);
  },
  changed: (v) => { if (v === voice) { showPitch(); describe(); } },
};

/* ---------------------------- configuration ---------------------------- */


let vid = 0;
/**
 * (Re)build one instrument's voice: after a change of engine, shape, grid size or sample rate. The same kind of
 * voice rebuilds in place (keeping its id, level and pan); another replaces it.
 */
async function build(inst) {
  const spec = specOf(inst), s = settingsFor(inst), backend = moved.has(inst) && shared.backend === 'auto' && gpu ? 'gpu' : placeVoice(spec, shared.backend, !!gpu, (sp) => cpuRoom(inst, sp));
  let v = voices.get(inst);
  if (!v || v.backend !== backend) {
    if (v) v.drop();
    v = makeVoice(`v${++vid}`, spec, backend, env);
    voices.set(inst, v);
    const k = PIECES[inst]; v.mix = { gain: k.gain, pan: k.pan }; v.name = k.name;
  }
  try { return (await v.configure(s, { mic: s.mic })) ? v : null; } catch (e) { fail(e.message); return null; }
}
/**
 * Budget-aware Auto. An instrument that prefers the CPU goes there if the CPU voices (what they use, measured, or
 * their estimates) leave room for it: a share of the pool's threads, or of the audio thread without them; else
 * the GPU. And when the CPU is overloaded all the same (measured: the busiest thread, or all of them together, for
 * a few seconds), the busiest CPU voice moves to the GPU and stays there until the engine choice changes.
 */
const CPU_SHARE = 0.7;
const moved = new Set();
function cpuRoom(inst, spec) {
  // before the sound starts there is no pool yet: the one it will be
  const threads = threadsAllowed() ? (env.pool()?.size ?? ThreadPool.cores()) : 0, cap = threads ? CPU_SHARE * threads : 0.5;
  let used = 0;
  for (const [i, v] of voices) if (i !== inst && v.backend === 'cpu') used += v.cpuLoad ?? cpuCost(v.spec);
  return used + cpuCost(spec) <= cap;
}
let strikes = 0;
setInterval(() => {
  if (shared.backend !== 'auto' || !gpu || !pool?.threads.length) { strikes = 0; return; }
  const u = pool.usage(), over = u.busiest > 0.9 || u.total > 0.85 * u.size;
  strikes = over ? strikes + 1 : 0;
  if (strikes < 3) return;
  strikes = 0;
  let worst = null;
  for (const [i, v] of voices) if (v.backend === 'cpu' && !v.busy && (!worst || (v.cpuLoad ?? 0) > (worst[1].cpuLoad ?? 0))) worst = [i, v];
  if (!worst) return;
  moved.add(worst[0]);
  console.info(`Auto: the CPU is overloaded (busiest thread ${(100 * u.busiest).toFixed(0)}%); ${worst[1].name ?? worst[0]} moves to the GPU`);
  build(worst[0]).then((v) => { if (v && worst[0] === shared.inst) { voice = v; showVoice(v); describe(); } });
}, 1000);
window.cpuUsage = () => ({ ...(pool?.usage() ?? {}), moved: [...moved] });   // for tests

/** Show an instrument: its picture, controls and readouts (building its voice the first time). */
let showToken = 0;
async function show(inst) {
  const token = ++showToken;
  shared.inst = inst; ui = settingsFor(inst); syncControls();
  const v = drawable(voices.get(inst)) ? voices.get(inst) : await build(inst);
  if (!v || token !== showToken) return;
  voice = v;
  showVoice(v); if (v.grid) renderer.setSurface(null);
  meter.reset();
  showPitch(); describe();
}
/** Rebuild the instrument on show (a change that only it needs). */
async function configure() {
  const token = ++showToken, inst = shared.inst, v = await build(inst);
  if (!v || token !== showToken) return;
  voice = v;
  showVoice(v);
  meter.reset();
  showPitch(); describe();
}
/** Rebuild every voice (engine or sample rate changed). */
async function configureAll() {
  const others = [...voices.keys()].filter((i) => i !== shared.inst);
  await configure();
  for (const i of others) await build(i);
}

/**
 * Every way of playing (keys, the pointer, MIDI, the controls that are gestures) comes here: a gesture event
 * (instruments/gestures.js) for a piece of the kit, building its voice the first time, at its time (performance
 * clock ms, or now) plus the one output delay every voice keeps.
 */
async function perform(piece, e, ms) {
  if (!piece) return;
  let v = voices.get(piece);
  if (!v) { v = await build(piece); if (!v) return; }
  if (v.busy) return;
  ensureAudio();
  if (v.spec.kind === 'strings' && (e.gesture === 'note' || e.gesture === 'chord')) lastStrings = piece;
  v.gesture({ ...e, at: e.at ?? clock.at(ms) });
}
/** The piece with a pedal the foot works (the hi-hat): the F key and the foot button play it. */
const footPiece = () => Object.keys(PIECES).find((p) => specOf(p).gestures?.includes('foot'));
function setFoot(down) {
  if (shared.foot === down) return;
  shared.foot = down;
  perform(footPiece(), { gesture: 'foot', down });
  $('foot')?.setAttribute('aria-pressed', String(down));
}

function updateParams() { if (!voice || voice.busy) return; voice.update(ui); showPitch(); describe(); }

function showPitch() { const p = voice.pitch(); $('hz').textContent = p.hz; $('note').textContent = p.text; }

function describe() {
  if (!drawable(voice)) return;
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
window.kitVoices = voices;   // for tests and debugging
window.kitPeaks = () => new Promise((res) => { peaksWanted = res; audio.post({ t: 'peaks' }); })
  .then((v) => Object.fromEntries([...voices].map(([inst, x]) => [inst, { peak: v[x.id] ?? 0, where: x.backend === 'gpu' ? 'gpu' : x.thread() }])));

function onWorkletMessage(d) {
  if (d.t === 'peaks') { peaksWanted?.(d.v); peaksWanted = null; return; }
  if (d.t === 'under') clock.under();
  else if (d.t === 'err') { console.warn('audio engine:', d.m); setStatus('Audio engine error: ' + d.m.split('\n')[0], true); }
  else if (d.id) { for (const v of voices.values()) if (v.id === d.id) v.onWorklet(d); }
}

/* --------------------------- hits, finger, mic -------------------------- */

/** The instrument on show, struck at u (the pointer, space). */
function strike(u, vel) { if (voice?.grid && voice.insideAt(u)) perform(shared.inst, { gesture: 'strike', u, vel }); }
/** A piece struck where its player usually lands (keys, MIDI without a place), with a little scatter as real sticks have. */
async function play(inst, vel, ms, where) {
  let v = voices.get(inst);
  if (!v) { v = await build(inst); if (!v) return; }
  const [x, y] = where ?? PIECES[inst].at ?? [0.3, 0.1], j = 0.04;
  for (let n = 0; n < 20; n++) { const u = [x + j * (Math.random() * 2 - 1), y + j * (Math.random() * 2 - 1)]; if (v.insideAt(u)) return perform(inst, { gesture: 'strike', u, vel }, ms); }
}
function setFinger(on, u, rub = 0) { if (voice?.grid) perform(shared.inst, { gesture: 'press', on, u, rub }); }
function setMic(u) { if (!voice?.grid || !voice.insideAt(u) || voice.spec.kind === 'kick') return; ui.mic = u; voice.setMic(u); }

/* --------------------------------- MIDI --------------------------------- */

const midi = new MidiIn({
  gesture: (piece, e, ms) => {
    if (e.gesture === 'strike') return play(piece, e.vel, ms, e.u);   // without a place: where its player usually hits
    if (e.gesture === 'note') return perform(piece, e, ms);
    if (e.gesture === 'pedal') { settingsFor(piece).pedal = e.value; if (shared.inst === piece && $('pedal')) $('pedal').value = e.value; }
    if (e.gesture === 'foot') { shared.foot = e.down; $('foot')?.setAttribute('aria-pressed', String(e.down)); }
    perform(piece, e, ms);
  },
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
    clock.frame(now, voices.values());
    // GPU voices keep the output delay's worth of audio computed ahead of the audio clock
    const c = { running: audio.ready, now: audio.ready ? audio.now : 0, rate: audio.sampleRate, ahead: clock.delay, maxBatch: TAPE_CAPACITY };
    gpu?.beginFrame();   // every GPU voice's batch in one submit
    try { for (const v of voices.values()) v.tick(c); } finally { gpu?.endFrame(); }
  }
  if (isStrings(voice)) {
    renderer.drawStrings(voice.strings, stringLook(voice.spec));
    meter.draw(now, voice.backend, voice.backend === 'gpu' && gpu.software, voice.asleep ? 'asleep' : voice.engine);
    return;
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
// a string instrument on show: a string at a fret (past the frets: open), held while the pointer is down
let stringPointer = null, lastStrings = null;
const arrows = { ArrowUp: false, ArrowDown: false };
function stringNote(on, at) {
  if (on) {
    const spec = voice.spec, v = 0.65 + 0.2 * Math.random();
    stringPointer = { piece: shared.inst, pitch: spec.open[at.s] + at.fret, ...at };
    perform(shared.inst, { gesture: 'note', on: true, pitch: stringPointer.pitch, s: at.s, fret: at.fret, vel: v });
  } else if (stringPointer) { perform(stringPointer.piece, { gesture: 'note', on: false, pitch: stringPointer.pitch }); stringPointer = null; }
}
const stringPoint = (e) => { const r = fig.getBoundingClientRect(); return renderer.stringAt(e.clientX - r.left, e.clientY - r.top, stringLook(voice.spec)); };
fig.addEventListener('pointerdown', (e) => {
  fig.setPointerCapture(e.pointerId);
  if (isStrings(voice)) { const at = stringPoint(e); if (at) { ensureAudio(); stringNote(true, at); drag = { tool: 'strings', at, y0: e.clientY }; } return; }
  const u = pointer(e), tool = e.button === 2 || e.shiftKey ? 'finger' : ui.tool, t = performance.now();
  drag = { tool, u, t };
  if (tool === 'stick') strike(u, 1);
  else if (tool === 'finger') { ensureAudio(); setFinger(true, u); }
  else setMic(u);
});
fig.addEventListener('pointermove', (e) => {
  if (!drag) return;
  if (drag.tool === 'strings') {
    // along the string: a slide to the fret under the pointer; across it, within its row: a bend (half a row up
    // or down: two semitones); onto another string: a new note there
    const at = stringPoint(e);
    if (at && at.s === drag.at.s && at.fret !== drag.at.fret && at.fret > 0) {
      const old = stringPointer;
      stringPointer = { ...old, pitch: voice.spec.open[at.s] + at.fret, ...at };
      perform(old.piece, { gesture: 'note', on: true, pitch: stringPointer.pitch, s: at.s, fret: at.fret, slide: true });
      perform(old.piece, { gesture: 'note', on: false, pitch: old.pitch });
      drag.at = at;
    } else if (at && at.s !== drag.at.s) { stringNote(false); stringNote(true, at); drag.at = at; drag.y0 = e.clientY; }
    if (at && at.s === drag.at.s && stringPointer) {
      const gap = renderer.stringGeometry(voice.spec.open.length).gap, semis = Math.min(1, Math.abs(e.clientY - drag.y0) / (0.5 * gap)) * 2;
      if (Math.abs(semis - (drag.bend ?? 0)) > 0.05) { drag.bend = semis; perform(stringPointer.piece, { gesture: 'bend', semis, vib: 0 }); }
    }
    return;
  }
  const u = pointer(e), t = performance.now();
  if (drag.tool === 'finger') {
    const speed = Math.hypot(u[0] - drag.u[0], u[1] - drag.u[1]) / Math.max(0.001, (t - drag.t) / 1000); // radii per second
    drag.u = u; drag.t = t;
    setFinger(true, u, Math.min(1, speed / 1.8));
  } else if (drag.tool === 'mic') setMic(u);
  else if (t - drag.t > 90 && Math.hypot(u[0] - drag.u[0], u[1] - drag.u[1]) > 0.045) { strike(u, 0.75); drag.u = u; drag.t = t; } // drum roll
});
const lift = () => {
  if (drag?.tool === 'finger') setFinger(false);
  if (drag?.tool === 'strings') { if (drag.bend) perform(stringPointer.piece, { gesture: 'bend', semis: 0, vib: 0 }); stringNote(false); }
  drag = null;
};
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
  if (BASS_KEYS[e.code] != null) { e.preventDefault(); perform('bass', { gesture: 'note', on: true, pitch: BASS_KEYS[e.code], vel: e.shiftKey ? 0.45 : 0.85 }); }
  // the number row strums the guitar's chords: down, or up with shift
  // the arrows bend (up: a whole step) and shake (down: vibrato) whichever strings were played last
  if ((e.code === 'ArrowUp' || e.code === 'ArrowDown') && !e.repeat && lastStrings) {
    e.preventDefault();
    arrows[e.code] = true;
    perform(lastStrings, { gesture: 'bend', semis: arrows.ArrowUp ? 2 : 0, vib: arrows.ArrowDown ? 0.35 : 0 });
  }
  const ch = GUITAR_KEYS[e.code];
  if (ch) { e.preventDefault(); perform('guitar', { gesture: 'chord', on: true, frets: CHORDS[ch], name: ch, up: e.shiftKey, vel: e.shiftKey ? 0.7 : 0.9 }); }
});
document.addEventListener('keyup', (e) => {
  if (BASS_KEYS[e.code] != null) perform('bass', { gesture: 'note', on: false, pitch: BASS_KEYS[e.code] });
  if (GUITAR_KEYS[e.code]) perform('guitar', { gesture: 'chord', on: false });
  if ((e.code === 'ArrowUp' || e.code === 'ArrowDown') && lastStrings && arrows[e.code]) {
    arrows[e.code] = false;
    perform(lastStrings, { gesture: 'bend', semis: arrows.ArrowUp ? 2 : 0, vib: arrows.ArrowDown ? 0.35 : 0 });
  }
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
  else if (c.on === 'rod') perform(shared.inst, { gesture: 'pedal', value: ui[c.id] });   // a control that is a gesture
  else if (c.on !== 'next') voice?.[c.on]?.(ui);
}

segmented('engine', (v) => { shared.backend = v; moved.clear(); configureAll(); });
segmented('rate', (v) => { shared.simRate = +v; configureAll(); });
segmented('tool', (v) => { shared.tool = v; });
segmented('view', (v) => { shared.snapshot = v === '1'; });
// the picker and the key hint, from the kit
$('inst').replaceChildren(...Object.entries(PIECES).map(([id, p]) => {
  const b = document.createElement('button'); b.dataset.v = id; b.textContent = p.name; b.setAttribute('aria-pressed', String(id === shared.inst)); return b;
}));
{  // the keyboard's help: each piece's key, then the foot, the bass and the guitar
  const kbd = (k) => `<kbd>${k}</kbd>`;
  const drums = Object.values(PIECES).filter((p) => p.key).map((p) => `${kbd(keyName(p.key))} ${p.name.toLowerCase()}`);
  $('keys').innerHTML = [
    `Keys: ${[...drums, `${kbd('F')} hi-hat foot`].join(', ')}`,
    `${kbd('Z')}…${kbd('/')} bass notes (E minor pentatonic)`,
    `${kbd('1')}…${kbd('0')} guitar chords (${Object.values(GUITAR_KEYS).join(' ')}; shift: an upstroke)`,
    `${kbd('↑')} bends, ${kbd('↓')} vibrato`,
    'hold a bass key and press another: legato',
    'with shift, softer. They play an instrument even while another is on show.',
  ].join('; ');
}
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
  pressSegment('engine', shared.backend);
  if (!gpu) { shared.backend = 'cpu'; pressSegment('engine', 'cpu'); for (const v of ['gpu', 'auto']) $('engine').querySelector(`[data-v=${v}]`).disabled = true; }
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
  if (__DEV__ && /[#&]bench\b/.test(location.hash)) {
    paused = true;
    await runBench({ gpu, wasm, wasmMeta, ui: { ...shared, ...ui }, output: status, threads: env.threads });
    paused = false;
    configureAll();
  }
})();
