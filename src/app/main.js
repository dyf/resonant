import { SHAPE_NAMES } from '../instruments/shapes.js';
import { AudioOut } from './audio.js';
import { Renderer } from './draw.js';
import { Meter } from './meter.js';
import { runBench } from './bench.js';
import { Band, specOf, cpuCost, TAPE_CAPACITY, openGpu } from './engine.js';
import { ThreadPool } from './pool.js';
import { MidiIn } from './midi.js';
import { PIECES, keyName, BASS_KEYS } from '../core/kit.js';
import { CHORD_CONTROLS, CHORD_KEYS, SCRATCH_KEY, chordName, chordsOn } from './chords.js';
import { Player } from './player.js';
import { SONGS } from './songs.js';
import { Clock, placeVoice } from './clock.js';
import { rateSaves, cantText, Solver } from './solver.js';
import { startThread, refuseThreads, threadsAllowed } from './thread.js';
import { KIT_PIECES, kitTiles, tileAt } from './kit-view.js';
import { PIANO_KEYS, keyAt, wholeKeyboard } from './keyboard.js';

/* global __DEV__ */ // replaced at build time: true in the dev build, false in production
const $ = (id) => document.getElementById(id);
const FINGER_DRAW_RADIUS = 0.059;   // in instrument radii

/* ------------------------------- state ------------------------------- */

// settings for the whole page; each piece's own (the session's settingsFor) fall back to these
// the engine at start: Auto, unless the address says (#engine=gpu, cpu or auto)
const startEngine = /[#?&]engine=(auto|gpu|cpu)/.exec(location.href)?.[1] ?? 'auto';
// what the picture shows: the whole kit (the default), or one piece large (#view=piece; the benchmark's too)
let layout = /[#?&]view=(kit|piece)/.exec(location.href)?.[1] ?? (/[#&]bench\b/.test(location.hash) ? 'piece' : 'kit');
const HINTS = {
  kit: 'Click a piece to play it and show its controls · click its name to see it alone · the keys play the kit',
  grid: 'Bright = vibrating, dark lines = nodes · Space strikes at random · first click turns sound on',
  strings: 'Click a string at a fret to play it · drag along the neck to slide, up or down to bend · first click turns sound on',
  piano: 'Click a key, harder nearer its front, or drag along them · Space is the right pedal · first click turns sound on',
};
const showHint = () => { $('hint').textContent = layout === 'kit' ? HINTS.kit : HINTS[specOf(shared.inst).kind] ?? HINTS.grid; };
const shared = { inst: layout === 'kit' ? 'snare' : 'drum', backend: startEngine, tool: 'stick', snapshot: false, simRate: 48000, vol: 0.6, foot: false };
/** The room the band plays in, or null (none); what the page's room is made of, kept while there is none. */
let room = null;
const ROOM = { length: 6, width: 5, height: 2.7, distance: 1, walls: 'plaster', floor: 'wood', ceiling: 'acoustic' }, roomUi = { ...ROOM };   // (as runtime/include/resonant/room.hpp RoomSpec)
// the voice on show
let voice = null, paused = false;
const isStrings = (v) => v?.spec.kind === 'strings';
const isPiano = (v) => v?.spec.kind === 'piano';
const drawable = (v) => !!v && (!!v.grid || isStrings(v) || isPiano(v));
/** How a string instrument is drawn and pointed at: its strings' count and names, scale, frets, pickups. */
const stringLook = (spec) => ({ n: spec.open.length, names: spec.stringNames, scale: spec.scale, frets: spec.maxFret, pickups: spec.pickups });
/** The picture for a voice: its grid, or (a string instrument) none: it draws its strings. */
let shownGrid = null;
function showVoice(v) {
  shownGrid = v.grid;
  if (v.grid) { renderer.setGrid(v.grid); const slider = $('gridsz'); const d = v.spec.detail; slider.step = d ? 1 : v.backend === 'gpu' ? 4 : 2; slider.min = d?.min ?? v.spec.grid?.min ?? 16; slider.max = d?.max ?? v.maxG; slider.value = v.size; }
  else renderer.setGrid(null);
  $('gridsz').closest('label').style.display = v.grid ? '' : 'none';
}

const wasm = Uint8Array.from(atob($('wasm').textContent.trim()), (c) => c.charCodeAt(0));
const status = $('stat');
const setStatus = (text, bad = false) => { status.textContent = text; status.classList.toggle('bad', bad); };
const fail = (m) => { const e = $('err'); e.textContent = m; e.style.display = 'grid'; };

const renderer = new Renderer($('gl'), $('ov'), fail);
const meter = new Meter({ pct: $('gpuPct'), bar: $('gpuBar'), note: $('gpuNote'), hist: $('gpuHist'), title: $('mTitle') });
const audio = new AudioOut({ workletSource: $('worklet-src').textContent, wasm, onMessage: onWorkletMessage });
const clock = new Clock(audio);   // one output delay for every voice
const solver = new Solver();      // Auto: where each piece runs and how finely (src/app/solver.js)
let gpu = null, pool = null, poolFor = null;
// the session (src/app/engine.js: the engine's) runs the band; the page is its realtime driver: the sound card, threads, Auto
const env = {
  get gpu() { return gpu; }, audio, wasm,
  threads: () => startThread($('voice-worker').textContent),
  pool: () => {   // the CPU voices' threads, for the audio output there is now
    if (!audio.ready) return null;
    if (poolFor !== audio.node) { pool?.close(); pool = new ThreadPool({ start: env.threads, bytes: wasm, rate: audio.sampleRate }); poolFor = audio.node; }
    return pool;
  },
  // a voice's worker thread could not start after all: no more threads (the session rebuilds it in the audio thread)
  threadFailed: () => refuseThreads(),
  place: (inst, spec) => {
    const first = placeVoice(spec, shared.backend, !!gpu, (sp) => cpuRoom(inst, sp));
    return shared.backend === 'auto' && gpu ? solver.backendOf(inst, first) : first;
  },
  // the grid sizes the solver chose, under a piece's own
  gridSize: (inst) => solver.sizes(inst, settingsFor(inst).gridSize ?? {}),
  fail,
  under: () => clock.under(),
  load: (v, wall, gpuFrac) => {
    if (v.backend === 'cpu' && Number.isFinite(wall)) v.cpuLoad = v.cpuLoad == null ? wall : 0.8 * v.cpuLoad + 0.2 * wall;
    // what the solver goes by: a voice's busiest while it plays (and that it is being played); the GPU's batches
    if (!session.capture) {
      if (!v.asleep) solver.sample(v.piece, v.backend, v.size, wall);
      // (its own time where it can be told: a batch's round trip is a few ms more, which are not work)
      if (v.backend === 'gpu') solver.gpuSample(gpuFrac ?? wall);
    }
    if (v === voice) meter.sample(wall, gpuFrac);
  },
  changed: (v) => { if (v === voice) { showPitch(); describe(); } },
};
const session = new Band(env, { shared });
const voices = session.voices;   // one per piece once it has been played
const settingsFor = (inst) => session.settingsFor(inst);
let ui = settingsFor('drum');   // the instrument on show: the controls read and write its settings

/* ---------------------------- configuration ---------------------------- */

/** (Re)build one piece's voice (the session's build: in place, or replaced when its engine changes). */
const build = (inst) => session.build(inst);
/**
 * Budget-aware Auto. A grid instrument that prefers the CPU goes there first if the CPU voices (what they use, measured,
 * or their estimates) leave room for it: a share of the pool's threads, or of the audio thread without them; else
 * the GPU. From then on the solver (src/app/solver.js) moves pieces between backends and grid sizes for the whole
 * kit, by what each choice sounds like and the room there is; overloaded, it steps sizes down, moves a grid to
 * the GPU, or lowers the simulation rate, and keeps it so until the engine choice changes.
 */
const CPU_SHARE = 0.7;
let rateOwn = false;   // the simulation rate chosen with its buttons: the solver leaves it alone
function cpuRoom(inst, spec) {
  // before the sound starts there is no pool yet: the one it will be
  const threads = threadsAllowed() ? (env.pool()?.size ?? ThreadPool.cores()) : 0, cap = threads ? CPU_SHARE * threads : 0.5;
  let used = 0;
  for (const [i, v] of voices) if (i !== inst && v.backend === 'cpu') used += v.cpuLoad ?? cpuCost(v.spec);
  return used + cpuCost(spec) <= cap;
}
let strikes = 0;
const rebuild = (inst) => build(inst).then((v) => { if (v && inst === shared.inst) { voice = v; showVoice(v); describe(); } });
const ownGrid = (inst) => settingsFor(inst).gridSize ?? {};
const nameOf = (i) => PIECES[i]?.name ?? i;
const sizeText = (i, G) => (specOf(i).detail ? `${G} kHz` : `a ${G}² grid`);
/** A CPU voice's share of its thread: 1 alone, 1/n shared with others, 0 in the audio thread. */
const shareOf = (v) => { const t = session.threads.get(v.id); return t ? 1 / (t.thread?.slots.size ?? 1) : 0; };
/** Nothing left to step down or move: the whole kit's simulation rate a step down, unless it is the page's own. */
function lowerRate(why) {
  const r = rateOwn ? null : solver.lowerRate(shared.simRate);
  if (!r) return;
  console.info(`Auto: ${why}; the simulation rate goes to ${r / 1000} kHz`);
  shared.simRate = r; pressSegment('rate', String(r)); configureAll();
}
// pieces a CPU thread can't play in time at any setting left: piece -> { load, as (what they were then) }
const cant = new Map(), asNow = (v) => `${v.backend} ${v.size} ${v.info.fs}`;
function showCant() {
  for (const [i, c] of cant) { const v = voices.get(i); if (!v || asNow(v) !== c.as) cant.delete(i); }
  const text = cantText([...cant].map(([i, c]) => [nameOf(i), c.load, specOf(i).cpuOnly]), !!gpu);
  if ($('cant').textContent !== text) $('cant').textContent = text;
  $('cant').hidden = !text;
}
setInterval(() => {
  if (session.capture) return;   // the benchmark's: everything as it is
  const all = [...voices];
  showCant();
  // the GPU overloaded for a while: its finest grid a size down, else the rate
  if (solver.second()) {
    const g = solver.gpuToStep(all.filter(([, v]) => v.backend === 'gpu' && !v.busy).map(([i, v]) => ({ piece: i, G: v.size, own: ownGrid(i) })));
    if (g && solver.down(g.piece, 'gpu')) {
      console.info(`Auto: the GPU is overloaded; ${nameOf(g.piece)} goes to a ${solver.option(g.piece, 'gpu').G}² grid`);
      rebuild(g.piece);
    } else lowerRate('the GPU is overloaded');
    return;
  }
  const u = pool?.threads.length ? pool.usage() : null, over = !!u && (u.busiest > 0.9 || u.total > 0.85 * u.size);
  strikes = over ? strikes + 1 : 0;
  if (over) {
    if (strikes < 3) return;
    strikes = 0;
    let worst = null;
    for (const [i, v] of all) if (v.backend === 'cpu' && !v.busy && !cant.has(i) && (!worst || (v.cpuLoad ?? 0) > (worst[1].cpuLoad ?? 0))) worst = [i, v];
    if (!worst || (cant.size && (worst[1].cpuLoad ?? 0) < 0.9 && u.total <= 0.85 * u.size)) return;   // (the rest is fine)
    const [i] = worst, why = `the CPU is overloaded (busiest thread ${(100 * u.busiest).toFixed(0)}%)`;
    if (ownGrid(i).cpu == null && solver.down(i, 'cpu')) {
      console.info(`Auto: ${why}; ${nameOf(i)} goes to ${sizeText(i, solver.option(i, 'cpu').G)}`);
      rebuild(i);
    } else if (shared.backend === 'auto' && gpu && !worst[1].spec.cpuOnly) {
      solver.move(i, 'gpu');
      console.info(`Auto: ${why}; ${nameOf(i)} moves to the GPU`);
      rebuild(i);
    } else {
      const [, v] = worst;
      if (v.cpuLoad > 0.9 && (rateOwn || !rateSaves(v.cpuLoad, v.info.fs, (fs) => v.stepsAt(fs)))) { cant.set(i, { load: v.cpuLoad, as: asNow(v) }); showCant(); } else lowerRate(why);
    }
    return;
  }
  // room to spare: the move that buys the most (one a second)
  const size = u?.size ?? 0, cpuVoices = all.filter(([, v]) => v.backend === 'cpu').length;
  const m = solver.best(all.map(([i, v]) => ({ piece: i, spec: v.spec, backend: v.backend, G: v.size, asleep: v.asleep, busy: v.busy,
    own: ownGrid(i), fixed: shared.backend !== 'auto', share: shareOf(v) })),
  { used: u?.total ?? 0, cap: CPU_SHARE * size, threads: size, spare: threadsAllowed() ? size - cpuVoices : 0 }, !!gpu);
  if (!m) return;
  const was = voices.get(m.piece)?.backend;
  solver.take(m);
  const where = m.backend !== was ? ` on the ${m.backend.toUpperCase()}` : '';
  console.info(`Auto: room for it; ${nameOf(m.piece)} goes to ${m.G ? sizeText(m.piece, m.G) : 'its best'}${where} (${m.from.err} dB from the reference to ${solver.option(m.piece, m.backend).err})`);
  rebuild(m.piece);
}, 1000);
window.cpuUsage = () => ({ ...pool?.usage(), moved: [...solver.moved.keys()] });   // for tests
window.autoGrids = () => Object.fromEntries([...voices].map(([i, v]) => [i, {   // for tests
  backend: v.backend, G: v.size, auto: solver.sizes(i, ownGrid(i)), engine: v.engine, asleep: v.asleep, share: shareOf(v),
  seen: solver.seen.get(i) ?? null, err: solver.option(i, v.backend).err }]));

/** Show an instrument: its picture, controls and readouts (building its voice the first time). */
let showToken = 0;
async function show(inst) {
  const token = ++showToken;
  shared.inst = inst; ui = settingsFor(inst); syncControls(); showHint();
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
/** Show the whole kit, or one piece (inst) large. */
async function setLayout(l, inst = shared.inst) {
  layout = l;
  pressSegment('layout', l);
  if (l === 'kit') {
    await show(KIT_PIECES.includes(inst) ? inst : 'snare');
    buildKit();
  } else {
    for (const p of pictures.values()) renderer.drop(p.pic);
    pictures.clear();
    await show(inst);
  }
}
/** Every piece of the kit view built, one after another (once). */
let kitBuilding = null;
function buildKit() {
  return (kitBuilding ??= (async () => { for (const p of KIT_PIECES) if (!voices.get(p)) await build(p); })().finally(() => { kitBuilding = null; }));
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
  const v = await session.voiceFor(piece);
  if (!v || v.busy) return;
  ensureAudio();
  if (v.spec.kind === 'strings' && (e.gesture === 'note' || e.gesture === 'chord')) lastStrings = piece;
  session.perform(piece, { ...e, at: e.at ?? clock.at(ms) });
}
/** The piano's pedals: held by the space bar while it is on show, or kept down by its buttons. */
const PIANO = Object.keys(PIECES).find((p) => specOf(p).kind === 'piano'), pianoPedals = { sustain: false, sostenuto: false, soft: false };
function setPianoPedal(which, down) {
  if (pianoPedals[which] === down) return;
  pianoPedals[which] = down;
  perform(PIANO, { gesture: 'pedal', which, value: down ? 1 : 0 });
  $(which)?.setAttribute('aria-pressed', String(down));
}
/** The piece with a pedal the foot works (the hi-hat): the F key and the foot button play it. */
const footPiece = () => Object.keys(PIECES).find((p) => specOf(p).gestures?.includes('foot'));
function setFoot(down) {
  if (shared.foot === down) return;
  shared.foot = down;
  perform(footPiece(), { gesture: 'foot', down });
  $('foot')?.setAttribute('aria-pressed', String(down));
}

function showPitch() { const p = voice.pitch(); $('hz').textContent = p.hz; $('note').textContent = p.text; }

function describe() {
  if (!drawable(voice)) return;
  $('gridLab').textContent = voice.gridLabel();
  const noGpu = ui.backend === 'gpu' && !gpu ? ' No WebGPU in this browser, so the CPU engine is running.' : '';
  setStatus(voice.status('') + (audio.ready ? '' : ' Sound starts on your first hit.') + noGpu, voice.backend === 'gpu' && gpu.software);
}

/* -------------------------------- audio -------------------------------- */

let soundOn = null;   // the sound started and every voice made for it
function ensureAudio() {
  if (audio.ctx) { audio.start(); return soundOn; }
  return soundOn = audio.start().then(() => {
    session.setRate(audio.sampleRate);
    session.postMaster();
    setRoom(room);
    return configureAll();   // the worklet sides of the voices are made now
  }).catch((e) => { console.warn(e); setStatus('Could not start audio in this browser.', true); });
}

// for tests: each instrument's loudest output sample since the last call, as the worklet mixed it
let peaksWanted = null;
window.kitVoices = voices;   // for tests and debugging
window.kitPeaks = () => new Promise((res) => { peaksWanted = res; audio.post({ t: 'peaks' }); })
  .then((v) => Object.fromEntries([...voices].map(([inst, x]) => [inst, { peak: v[x.id] ?? 0, where: x.backend === 'gpu' ? 'gpu' : x.thread() }])));

function onWorkletMessage(d) {
  if (d.t === 'peaks') { peaksWanted?.(d.v); peaksWanted = null; return; }
  if (d.t === 'err') { console.warn('audio engine:', d.m); setStatus('Audio engine error: ' + d.m.split('\n')[0], true); }
  else session.fromAudio(d);   // a voice's report
}

/* --------------------------- hits, finger, mic -------------------------- */

// a: what the pointer aims at (aim(), below): { piece, v (its voice, or null), u (a place on it) or at (a string) }
/** A piece struck at u (the pointer, space). */
function strike(a, u, vel) { if (a.v?.grid && a.v.insideAt(u)) perform(a.piece, { gesture: 'strike', u, vel }); }
/** A piece struck where its player usually lands (keys, MIDI without a place), with a little scatter as real sticks have. */
async function play(inst, vel, ms, where) {
  const v = await session.voiceFor(inst);
  if (!v || v.busy) return;
  ensureAudio();
  return session.play(inst, vel, clock.at(ms), where);
}
function setFinger(a, on, u, rub = 0) { if (a.v?.grid) perform(a.piece, { gesture: 'press', on, u, rub }); }
function setMic(a, u) {
  if (!a.v?.grid || !a.v.insideAt(u) || a.v.spec.kind === 'kick') return;
  settingsFor(a.piece).mic = u; a.v.setMic(u);
}

/* --------------------------------- MIDI --------------------------------- */

const midi = new MidiIn({
  gesture: (piece, e, ms) => {
    if (e.gesture === 'strike') return play(piece, e.vel, ms, e.u);   // without a place: where its player usually hits
    if (e.gesture === 'note') return perform(piece, e, ms);
    if (e.which) { pianoPedals[e.which] = e.value >= 0.5; $(e.which)?.setAttribute('aria-pressed', String(e.value >= 0.5)); return perform(piece, e, ms); }
    if (e.gesture === 'pedal') { settingsFor(piece).pedal = e.value; if (shared.inst === piece && $('pedal')) $('pedal').value = e.value; }
    if (e.gesture === 'foot') { shared.foot = e.down; $('foot')?.setAttribute('aria-pressed', String(e.down)); }
    perform(piece, e, ms);
  },
  takes: (ch) => (shared.inst === PIANO && ch !== 1 ? PIANO : null),   // (channel 2 stays the guitar's)
  status: (t) => { $('midiStat').textContent = t; },
});
$('midi').addEventListener('click', async () => {
  await ensureAudio();
  for (const inst of Object.keys(PIECES)) if (!voices.get(inst)) await build(inst);   // the whole kit, ready for the first stroke
  midi.connect();
});

/* --------------------------------- songs -------------------------------- */

const player = new Player({
  now: () => audio.now, delay: () => clock.delay, piano: (piece) => piece === PIANO,
  gesture: ({ t, piece, ...e }, at) => {
    if (e.gesture === 'strike' && !e.u) return session.play(piece, e.vel ?? 1, at, e.where, e.buzz);
    if (e.gesture === 'strike') e.vel ??= 1;
    if (e.gesture === 'press') e.u ??= [0, 0];
    if (e.gesture === 'chord' && e.on) e.name ??= chordName(e.frets);
    if (e.gesture === 'pedal' && piece !== PIANO) pedalled.add(piece);
    if (e.gesture === 'foot') { shared.foot = e.down; $('foot')?.setAttribute('aria-pressed', String(e.down)); }
    return session.perform(piece, { ...e, at });
  },
  set: (piece, values, at) => songSets(piece, values, at),
  changed: () => { if (!player.playing) songOver(); showSong(); },
});
window.songPlayer = player;   // for tests
let songNow = null;           // the song starting or playing: { name }
let songTimer = 0, opened = null;
/** What a song has changed, to put back after it: piece -> { setting: [was, the song's] } ('': the page's own). */
const changedBySong = new Map(), pedalled = new Set();
let roomBefore, roomOfSong;   // the page's room (undefined: no song's has replaced it), and the song's
const PAGES_OWN = ['backend', 'gridSize', 'simRate'];   // where and how finely a piece runs is the page's choice
function remember(piece, k, was, now) {
  if (!changedBySong.has(piece)) changedBySong.set(piece, {});
  const c = changedBySong.get(piece);
  c[k] = [c[k] ? c[k][0] : was, now];
}
function setMaster(k, v) { shared[k] = v; $(k).value = v; session.postMaster(); }
/** The room's controls: its size and the listener's distance (m), and its surfaces. */
const METRES = [['length', 'Length', 2, 60], ['width', 'Width', 2, 60], ['height', 'Height', 2, 30], ['distance', 'You are', 0.3, 30]];
const SURFACES = ['concrete', 'brick', 'plaster', 'wood', 'glass', 'carpet', 'curtain', 'acoustic', 'audience'];
/** Put the band in a room (a score's room: what it leaves out is as the page began; null: none), and show it. */
function setRoom(r) {
  room = r;
  const s = session.room(r);
  pressSegment('roomOn', r ? '1' : '0');
  $('roomControls').hidden = $('roomStat').hidden = !r;
  if (!r) return;
  for (const [id] of METRES) {
    const e = $(`room-${id}`);
    e.value = Math.log(r[id] / e.dataset.lo) / Math.log(e.dataset.hi / e.dataset.lo);
    $(`room-${id}-m`).textContent = `${+r[id].toFixed(1)} m`;
  }
  for (const id of ['walls', 'floor', 'ceiling']) $(`room-${id}`).value = r[id];
  $('roomStat').textContent = s > 0 ? `Echoes last about ${s < 1 ? s.toFixed(2) : s.toFixed(1)} s.` : '';
}
function roomControls() {
  const el = (tag, props = {}, ...kids) => { const e = Object.assign(document.createElement(tag), props); e.append(...kids); return e; };
  const change = (k, v) => setRoom({ ...Object.assign(roomUi, room, { [k]: v }) });
  $('roomControls').replaceChildren(
    ...METRES.map(([id, label, lo, hi]) => {   // (by ratio: a metre matters more in a small room)
      const input = el('input', { id: `room-${id}`, type: 'range', min: 0, max: 1, step: 0.005 });
      input.dataset.lo = lo; input.dataset.hi = hi;
      input.addEventListener('input', () => change(id, +(lo * (hi / lo) ** +input.value).toFixed(1)));
      return el('label', { className: 'sl' }, el('span', {}, label, ' ', el('span', { id: `room-${id}-m`, className: 'gl' }), id === 'distance' ? ' from the band' : ''), input);
    }),
    ...['walls', 'floor', 'ceiling'].map((id) => {
      const pick = el('select', { id: `room-${id}` }, ...SURFACES.map((s) => new Option(s, s)));
      pick.addEventListener('change', () => { change(id, pick.value); pick.blur(); });   // the letter keys play the kit again
      return el('div', { className: 'grp' }, el('span', { textContent: `${id[0].toUpperCase()}${id.slice(1)}` }), el('div', { className: 'song one' }, pick));
    }));
}
/** Change a piece's settings and what the page shows of them, as its controls would. */
async function setPiece(inst, values, at) {
  Object.assign(settingsFor(inst), values);
  const v = await session.set(inst, values, at);
  if (inst !== shared.inst) return;
  syncControls();
  if (v && voice) { if (v !== voice || v.grid !== shownGrid) { voice = v; showVoice(v); meter.reset(); } showPitch(); describe(); }
}
function songSets(piece, values, at) {
  const own = {}, s = settingsFor(piece);
  for (const [k, v] of Object.entries(values)) {
    if (PAGES_OWN.includes(k)) continue;
    if (k === 'vol') { remember('', k, shared[k], v); setMaster(k, v); } else { remember(piece, k, s[k], v); own[k] = v; }
  }
  return Object.keys(own).length ? setPiece(piece, own, at) : null;
}
/** The song is over: what it set goes back, but for what was changed by hand since. */
function songOver() {
  songNow = null;
  clock.song(false);
  clearInterval(songTimer);
  if (roomBefore !== undefined && room === roomOfSong) setRoom(roomBefore);
  roomBefore = undefined;
  for (const [piece, c] of changedBySong) {
    const s = piece ? settingsFor(piece) : shared, back = Object.fromEntries(Object.entries(c).filter(([k, [, its]]) => s[k] === its).map(([k, [was]]) => [k, was]));
    if (!piece) for (const [k, v] of Object.entries(back)) setMaster(k, v);
    else if (Object.keys(back).length) setPiece(piece, back);
  }
  changedBySong.clear();
  for (const p of pedalled) session.perform(p, { gesture: 'pedal', value: settingsFor(p).pedal });
  pedalled.clear();
}
const minutes = (s) => `${Math.floor(s / 60)}:${String(Math.floor(s % 60)).padStart(2, '0')}`;
function showSong(problem = '') {
  const text = problem || (player.playing ? `${minutes(player.position)} of ${minutes(player.length)}` : songNow ? 'Getting the kit ready…' : 'The kit plays it live; play along if you like.');
  if ($('songStat').textContent !== text) $('songStat').textContent = text;
  $('songStat').classList.toggle('bad', !!problem);
  $('play').textContent = songNow ? 'Stop' : 'Play';
  $('play').setAttribute('aria-pressed', String(!!songNow));
}
async function startSong({ name, score }) {
  const mine = songNow = { name };
  showSong();
  const left = () => songNow !== mine;   // stopped meanwhile
  try {
    const on = ensureAudio(), s = await session.readScore(score);
    await on;
    if (left()) return;
    if (!audio.ready) throw new Error('The sound could not start in this browser.');
    const pieces = [...new Set([...Object.keys(s.kit ?? {}), ...(s.events ?? []).map((e) => e.piece)])];
    if (s.master?.volume != null) { remember('', 'vol', shared.vol, s.master.volume); setMaster('vol', s.master.volume); }
    if (s.room) {
      roomBefore = room;
      setRoom(roomOfSong = { ...ROOM, ...s.room });
    }
    for (const [p, values] of Object.entries(s.kit ?? {})) { await songSets(p, values); if (left()) return; }
    for (const p of pieces) { await session.voiceFor(p); if (left()) return; }
    // every voice in place
    for (const t = performance.now(); performance.now() - t < 15000 && pieces.some((p) => voices.get(p)?.refresh().busy ?? true);) await new Promise((r) => setTimeout(r, 50));
    if (left()) return;
    clock.song(true);
    songTimer = setInterval(() => {
      player.tick();
      if (performance.now() - lastAhead > 20) keepAhead(performance.now());   // few frames or none (the page covered, another tab in front): the song goes on
      if (player.playing) showSong();
    }, 20);
    player.play(s, audio.now + clock.delay + 0.2);
  } catch (e) {
    if (left()) return;
    songOver();
    showSong(e.message);
  }
}
$('song').replaceChildren(...Object.entries(SONGS).map(([id, s]) => new Option(s.name, id)), new Option('Open a score…', 'open'));
let songPicked = $('song').value;
$('song').addEventListener('change', () => {
  const pick = $('song').value;
  $('song').blur();   // the letter keys play the kit again
  if (pick === 'open') { $('song').value = songPicked; $('songFile').click(); return; }
  songPicked = pick;
  stopSong();
});
$('songFile').addEventListener('change', async () => {
  const f = $('songFile').files[0];
  if (!f) return;
  stopSong();
  opened = { name: f.name, score: await f.text() };
  $('songFile').value = '';
  $('song').querySelector('[value=file]')?.remove();
  $('song').insertBefore(new Option(f.name, 'file'), $('song').lastChild);
  $('song').value = songPicked = 'file';
  startSong(opened);
});
function stopSong() { if (player.playing) player.stop(); else if (songNow) { songOver(); } showSong(); }
$('play').addEventListener('click', () => { if (songNow) stopSong(); else startSong(songPicked === 'file' ? opened : SONGS[songPicked]); });

/* ------------------------------ main loop ------------------------------- */

/** The output delay kept up to date, and the GPU voices' audio computed that far ahead of the audio clock. */
let lastAhead = 0;
function keepAhead(now) {
  if (paused) return;
  lastAhead = performance.now();
  clock.frame(now, voices.values());
  session.tick({ running: audio.ready, now: audio.ready ? audio.now : 0, rate: audio.sampleRate, ahead: clock.delay, maxBatch: TAPE_CAPACITY });   // every GPU voice's batch in one submit
}

function frame(now) {
  requestAnimationFrame(frame);
  try { tick(now); } catch (e) { console.warn(e); }
}

function tick(now) {
  keepAhead(now);
  if (layout === 'kit') { drawKit(now); return; }
  if (isStrings(voice)) {
    renderer.clear();
    renderer.drawStrings(voice.strings, stringLook(voice.spec));
    meter.draw(now, voice.backend, voice.backend === 'gpu' && gpu.software, voice.asleep ? 'asleep' : voice.engine);
    return;
  }
  if (isPiano(voice)) {
    renderer.clear();
    renderer.drawKeys(voice.keys, wholeKeyboard(renderer.view.W, renderer.view.H));
    meter.draw(now, voice.backend, false, voice.asleep ? 'asleep' : voice.engine);
    return;
  }
  if (!voice?.grid) return;
  if (voice.surface) { renderer.setSurface(voice.surface); voice.surface = null; }
  renderer.draw({ look: voice.spec.look, shape: voice.spec.look ? 0 : SHAPE_NAMES.indexOf(ui.shape), snapshot: ui.snapshot,
    mic: voice.mic, finger: voice.finger, fingerRadius: FINGER_DRAW_RADIUS, draw: voice.spec.draw });
  meter.draw(now, voice.backend, voice.backend === 'gpu' && gpu.software, voice.asleep ? 'asleep' : voice.engine);
}

/* ------------------------------- the kit view ------------------------------ */

const pictures = new Map();   // piece -> { grid, pic }: each piece's picture in the kit view
let tiles = [];               // where each piece is drawn, this frame (kit-view.js)
function pictureOf(v) {
  let p = pictures.get(v.piece);
  if (p?.grid !== v.grid) {   // first drawn, or rebuilt with another grid
    renderer.drop(p?.pic);
    p = { grid: v.grid, pic: renderer.picture(v.grid) };
    pictures.set(v.piece, p);
  }
  return p.pic;
}
/** Every piece of the kit, each with its own picture, label and where it runs; the one selected ringed. */
function drawKit(now) {
  const { W, H } = renderer.view, ink = getComputedStyle(fig).color;
  tiles = kitTiles(W, H, (p) => specOf(p).draw);
  renderer.clear();
  for (const t of tiles) {
    const v = voices.get(t.piece), sel = t.piece === shared.inst, p = PIECES[t.piece];
    const key = p.key ? ` · ${keyName(p.key)}` : '', where = !v ? 'loading…' : v.busy ? 'building…' : `${v.backend === 'gpu' ? 'GPU' : 'CPU'}${v.asleep ? ' · asleep' : ''}`;
    if (t.rect) {
      const { x, y, w, h } = t.rect;
      if (v && t.kind === 'keys') renderer.drawKeys(v.keys, t.rect);
      else if (v) renderer.drawStrings(v.strings, stringLook(v.spec), t.rect);
      else renderer.ring(x + w / 2, y + h / 2, w, { h, color: ink, dash: [4, 6], width: 1 });
      t.name = renderer.label(`${p.name}${key}`, x + w / 2, y - (t.kind === 'keys' ? 17 : 2), { color: ink, alpha: sel ? 1 : 0.8, underline: t.piece === hoverName });
      renderer.label(where, x + w / 2, y + h + (t.kind === 'keys' ? 17 : 8), { color: ink, size: 11, weight: 400, alpha: 0.7 });
      if (sel) renderer.ring(x + w / 2, y + h / 2, w + (t.kind === 'keys' ? 20 : 10), { h: h + (t.kind === 'keys' ? 16 : 22) });
      continue;
    }
    if (v?.grid) {
      const pic = pictureOf(v);
      if (v.surface) { renderer.surface(pic, v.surface); v.surface = null; }
      renderer.drawPicture(pic, t.pcx, t.cy, t.r, { clip: t.clip, look: v.spec.look, shape: v.spec.look ? 0 : SHAPE_NAMES.indexOf(settingsFor(t.piece).shape),
        snapshot: shared.snapshot, mic: sel ? v.mic : null, finger: v.finger, fingerRadius: FINGER_DRAW_RADIUS, draw: v.spec.draw });
    } else renderer.ring(t.cx, t.cy, t.hy, { color: ink, dash: [4, 6], width: 1 });
    t.name = renderer.label(`${p.name}${key}`, t.cx, t.cy + t.hy + 13, { color: ink, alpha: sel ? 1 : 0.8, underline: t.piece === hoverName });
    renderer.label(where, t.cx, t.cy + t.hy + 28, { color: ink, size: 11, weight: 400, alpha: 0.7 });
    if (sel) {
      if (t.hx > t.hy * 1.2) renderer.ring(t.cx, t.cy, 2 * t.hx + 16, { h: 2 * t.hy + 16 });
      else renderer.ring(t.cx, t.cy, t.hy + 7);
    }
  }
  if (voice) meter.draw(now, voice.backend, voice.backend === 'gpu' && gpu.software, voice.asleep ? 'asleep' : voice.engine);
}
// for tests: each piece's place in the kit view, and its name's (CSS px in the figure)
window.kitTiles = () => tiles.map((t) => ({ piece: t.piece, x: t.kind === 'disc' ? t.cx : t.rect.x + t.rect.w / 2, y: t.kind === 'disc' ? t.cy : t.rect.y + t.rect.h / 2,
  name: t.name ? { x: t.name.x + t.name.w / 2, y: t.name.y + t.name.h / 2 } : null }));
// the kit view: the piece whose name is under (px, py), a little past the text so it is easy to hit; or null
let hoverName = null;
function nameAt(px, py) {
  if (layout !== 'kit') return null;
  for (const t of tiles) {
    const b = t.name;
    if (b && px >= b.x - 6 && px <= b.x + b.w + 6 && py >= b.y - 3 && py <= b.y + b.h + 3) return t.piece;
  }
  return null;
}

/* -------------------------------- input --------------------------------- */

const fig = $('fig');
new ResizeObserver(() => renderer.resize(fig.clientWidth, fig.clientHeight)).observe(fig);
/**
 * What the pointer is over: the piece on show (one piece), or the kit view's tile under it (or tile, the one a drag
 * began on): { piece, v, tile, u: a place on a drum or cymbal, at: a string and fret }, or null (no piece there).
 */
function aim(e, tile) {
  const r = fig.getBoundingClientRect(), px = e.clientX - r.left, py = e.clientY - r.top;
  if (layout !== 'kit' && isPiano(voice)) return { piece: shared.inst, v: voice, key: keyAt(px, py, wholeKeyboard(r.width, r.height)) };
  if (layout !== 'kit') return { piece: shared.inst, v: voice, u: renderer.toUnit(px, py), at: isStrings(voice) ? renderer.stringAt(px, py, stringLook(voice.spec)) : null };
  const t = tile ?? tileAt(tiles, px, py);
  if (!t) return null;
  const v = voices.get(t.piece) ?? null;
  if (t.kind === 'keys') return { piece: t.piece, v, tile: t, key: keyAt(px, py, t.rect) };
  if (t.kind === 'strip') return { piece: t.piece, v, tile: t, at: isStrings(v) ? renderer.stringAt(px, py, stringLook(v.spec), t.rect) : null };
  return { piece: t.piece, v, tile: t, u: [(px - t.pcx) / t.r, (py - t.cy) / t.r] };
}
let drag = null;

fig.addEventListener('contextmenu', (e) => e.preventDefault());
fig.addEventListener('pointerleave', () => { if (hoverName) { hoverName = null; fig.style.cursor = ''; } });
// a string instrument on show: a string at a fret (past the frets: open), held while the pointer is down
let stringPointer = null, lastStrings = null;
const arrows = { ArrowUp: false, ArrowDown: false };
// the guitar's keys (chords.js): which chords they strum, the key whose chord rings, the chord played last
const chordKeys = Object.fromEntries(CHORD_CONTROLS.map((c) => [c.id, c.def]));
let chordHeld = null, lastChord = null;
function stringNote(a, on, at) {
  if (on) {
    const spec = a.v.spec, v = 0.65 + 0.2 * Math.random();
    stringPointer = { piece: a.piece, pitch: spec.open[at.s] + at.fret, ...at };
    perform(a.piece, { gesture: 'note', on: true, pitch: stringPointer.pitch, s: at.s, fret: at.fret, vel: v });
  } else if (stringPointer) { perform(stringPointer.piece, { gesture: 'note', on: false, pitch: stringPointer.pitch }); stringPointer = null; }
}
/** The piano's key under the pointer: along the keys, one after another. */
function pressKey(key) {
  const was = drag.key;
  if (key?.pitch === was?.pitch) return;
  drag.key = key;
  if (key) perform(PIANO, { gesture: 'note', on: true, pitch: key.pitch, vel: key.vel });
  if (was) perform(PIANO, { gesture: 'note', on: false, pitch: was.pitch });
}
fig.addEventListener('pointerdown', (e) => {
  const r = fig.getBoundingClientRect(), named = nameAt(e.clientX - r.left, e.clientY - r.top);
  if (named) { ensureAudio(); hoverName = null; fig.style.cursor = ''; setLayout('piece', named); return; }   // a piece's name: that piece alone
  fig.setPointerCapture(e.pointerId);
  const a = aim(e);
  if (layout === 'kit') {
    ensureAudio();   // a click anywhere on the kit turns the sound on
    if (!a) return;
    if (a.piece !== shared.inst) show(a.piece);   // its controls and readouts; the kit keeps drawing every piece
  }
  if (!a?.v) return;   // (not built yet: show builds it)
  if (isStrings(a.v)) { if (a.at) { ensureAudio(); stringNote(a, true, a.at); drag = { tool: 'strings', a, at: a.at, y0: e.clientY }; } return; }
  if (isPiano(a.v)) { ensureAudio(); drag = { tool: 'keys', a, key: null }; pressKey(a.key); return; }
  const u = a.u, tool = e.button === 2 || e.shiftKey ? 'finger' : shared.tool, t = performance.now();
  drag = { tool, a, u, t };
  if (tool === 'stick') strike(a, u, 1);
  else if (tool === 'finger') { ensureAudio(); setFinger(a, true, u); }
  else setMic(a, u);
});
fig.addEventListener('pointermove', (e) => {
  if (!drag) {   // the kit view: a name under the pointer is a link
    const r = fig.getBoundingClientRect(), n = nameAt(e.clientX - r.left, e.clientY - r.top);
    if (n !== hoverName) { hoverName = n; fig.style.cursor = n ? 'pointer' : ''; }
    return;
  }
  if (hoverName) { hoverName = null; fig.style.cursor = ''; }
  const a = aim(e, drag.a.tile);   // on the piece the drag began on, wherever the pointer has gone
  if (drag.tool === 'keys') { pressKey(a.key); return; }
  if (drag.tool === 'strings') {
    // along the string: a slide to the fret under the pointer; across it, within its row: a bend (half a row up
    // or down: two semitones); onto another string: a new note there
    const at = a.at, spec = drag.a.v.spec;
    if (at && at.s === drag.at.s && at.fret !== drag.at.fret && at.fret > 0) {
      const old = stringPointer;
      stringPointer = { ...old, pitch: spec.open[at.s] + at.fret, ...at };
      perform(old.piece, { gesture: 'note', on: true, pitch: stringPointer.pitch, s: at.s, fret: at.fret, slide: true });
      perform(old.piece, { gesture: 'note', on: false, pitch: old.pitch });
      drag.at = at;
    } else if (at && at.s !== drag.at.s) { stringNote(drag.a, false); stringNote(drag.a, true, at); drag.at = at; drag.y0 = e.clientY; }
    if (at && at.s === drag.at.s && stringPointer) {
      const gap = renderer.stringGeometry(spec.open.length, drag.a.tile?.rect).gap, semis = Math.min(1, Math.abs(e.clientY - drag.y0) / (0.5 * gap)) * 2;
      if (Math.abs(semis - (drag.bend ?? 0)) > 0.05) { drag.bend = semis; perform(stringPointer.piece, { gesture: 'bend', semis, vib: 0 }); }
    }
    return;
  }
  const u = a.u, t = performance.now();
  if (drag.tool === 'finger') {
    const speed = Math.hypot(u[0] - drag.u[0], u[1] - drag.u[1]) / Math.max(0.001, (t - drag.t) / 1000); // radii per second
    drag.u = u; drag.t = t;
    setFinger(drag.a, true, u, Math.min(1, speed / 1.8));
  } else if (drag.tool === 'mic') setMic(drag.a, u);
  else if (t - drag.t > 90 && Math.hypot(u[0] - drag.u[0], u[1] - drag.u[1]) > 0.045) { strike(drag.a, u, 0.75); drag.u = u; drag.t = t; } // drum roll
});
const lift = () => {
  if (drag?.tool === 'finger') setFinger(drag.a, false);
  if (drag?.tool === 'keys') pressKey(null);
  if (drag?.tool === 'strings') { if (drag.bend) perform(stringPointer.piece, { gesture: 'bend', semis: 0, vib: 0 }); stringNote(drag.a, false); }
  drag = null;
};
fig.addEventListener('pointerup', lift);
fig.addEventListener('pointercancel', lift);
// the kit's keys work wherever the focus is (a control just clicked, say), except where typing goes
const typing = (t) => t.isContentEditable || t.tagName === 'TEXTAREA' || t.tagName === 'SELECT' || (t.tagName === 'INPUT' && t.type !== 'range');
// a button clicked with the pointer gives the focus up, so that the space bar plays (one reached by the keyboard keeps it)
document.addEventListener('click', (e) => { if (e.detail > 0) e.target.closest?.('button')?.blur(); });
document.addEventListener('keydown', (e) => {
  if (e.repeat || typing(e.target) || e.ctrlKey || e.metaKey || e.altKey) return;   // (the browser's own shortcuts)
  if (e.code === 'Space') {
    if (e.target !== document.body) return;   // space presses a focused button
    e.preventDefault();
    if (shared.inst === PIANO) { setPianoPedal('sustain', true); return; }
    for (let n = 0; n < 50; n++) { const u = [Math.random() * 2 - 1, Math.random() * 2 - 1]; if (voice?.grid && voice.insideAt(u)) { strike({ piece: shared.inst, v: voice }, u, 1); break; } }
    return;
  }
  // with the piano on show the letters and digits are its keys
  if (shared.inst === PIANO && PIANO_KEYS[e.code] != null) {
    e.preventDefault();
    pianoHeld.add(e.code);
    perform(PIANO, { gesture: 'note', on: true, pitch: PIANO_KEYS[e.code], vel: e.shiftKey ? 0.35 : 0.65 });
    return;
  }
  // the kit's keys play each instrument, on show or not
  for (const [inst, k] of Object.entries(PIECES)) if (e.code === k.key) { e.preventDefault(); play(inst, e.shiftKey ? 0.5 : 1); }
  if (BASS_KEYS[e.code] != null) { e.preventDefault(); bassHeld.add(e.code); perform('bass', { gesture: 'note', on: true, pitch: BASS_KEYS[e.code], vel: e.shiftKey ? 0.45 : 0.85 }); }
  if (e.code === 'KeyF') setFoot(true);
  // the arrows bend (up: a whole step) and shake (down: vibrato) whichever strings were played last
  if ((e.code === 'ArrowUp' || e.code === 'ArrowDown') && !e.repeat && lastStrings) {
    e.preventDefault();
    arrows[e.code] = true;
    perform(lastStrings, { gesture: 'bend', semis: arrows.ArrowUp ? 2 : 0, vib: arrows.ArrowDown ? 0.35 : 0 });
  }
  // the number row strums the guitar's chords, and S scratches the last one's strings: down, or up with shift
  const chord = chordsOn(chordKeys)[CHORD_KEYS.indexOf(e.code)], scratch = e.code === SCRATCH_KEY;
  if (chord || scratch) {
    e.preventDefault();
    if (chord) { lastChord = chord; chordHeld = e.code; }
    perform('guitar', { gesture: 'chord', on: true, ...(lastChord ?? chordsOn(chordKeys)[0]), mute: scratch, up: e.shiftKey, vel: e.shiftKey ? 0.7 : 0.9 });
  }
});
const bassHeld = new Set(), pianoHeld = new Set();
function keyUp(e) {
  if (pianoHeld.delete(e.code)) { perform(PIANO, { gesture: 'note', on: false, pitch: PIANO_KEYS[e.code] }); return; }
  if (e.code === 'Space') setPianoPedal('sustain', false);
  if (bassHeld.delete(e.code)) perform('bass', { gesture: 'note', on: false, pitch: BASS_KEYS[e.code] });
  if (e.code === chordHeld) { chordHeld = null; perform('guitar', { gesture: 'chord', on: false }); }   // (not a chord another has replaced)
  if ((e.code === 'ArrowUp' || e.code === 'ArrowDown') && lastStrings && arrows[e.code]) {
    arrows[e.code] = false;
    perform(lastStrings, { gesture: 'bend', semis: arrows.ArrowUp ? 2 : 0, vib: arrows.ArrowDown ? 0.35 : 0 });
  }
  if (e.code === 'KeyF') setFoot(false);
}
document.addEventListener('keyup', keyUp);
// another window takes the keys: what is held is let go (its keyup goes there)
window.addEventListener('blur', () => { for (const code of [...bassHeld, ...pianoHeld, 'Space', chordHeld, 'ArrowUp', 'ArrowDown', 'KeyF']) if (code) keyUp({ code }); lift(); });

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
  box.replaceChildren(...(spec.controls ?? []).map((c) => control(c)), ...(shared.inst === 'guitar' ? CHORD_CONTROLS.map((c) => control(c, chordKeys, keyHelp)) : []));
}
const HOLDS = { foot: setFoot, ...Object.fromEntries(Object.keys(pianoPedals).map((p) => [p, (down) => setPianoPedal(p, down)])) };   // the page actions a held button can drive
/** One control, drawn: its value kept in values, changed called after each change. */
function control(c, values = ui, changed = apply) {
  const el0 = (tag, props = {}, ...kids) => { const e = Object.assign(document.createElement(tag), props); e.append(...kids); return e; };
  // a control's group carries what it does (spec's about) as its tooltip
  const el = (tag, props = {}, ...kids) => el0(tag, props.id === `${c.id}Grp` && c.about ? { ...props, title: c.about } : props, ...kids);
  if (c.kind === 'slider') {
    const input = el('input', { id: c.id, type: 'range', min: c.min, max: c.max, step: c.step, value: values[c.id] });
    input.addEventListener('input', () => { values[c.id] = +input.value; changed(c); });
    return el('label', { className: 'sl', id: `${c.id}Grp` }, el('span', { textContent: c.label }), input,
      el('small', {}, el('span', { textContent: c.lo }), el('span', { textContent: c.hi })));
  }
  if (c.kind === 'choice') {
    const seg = el('div', { className: 'seg', id: c.id }, ...c.options.map(([v, label]) => {
      const b = el('button', { type: 'button', textContent: label });
      b.dataset.v = String(v); b.setAttribute('aria-pressed', String(v === values[c.id]));
      return b;
    }));
    seg.addEventListener('click', (e) => {
      const b = e.target.closest('button'); if (!b) return;
      const v = c.options.find(([x]) => String(x) === b.dataset.v)[0];
      for (const x of seg.children) x.setAttribute('aria-pressed', String(x === b));
      values[c.id] = v; changed(c);
    });
    return el('div', { className: 'grp', id: `${c.id}Grp` }, el('span', { textContent: c.label }), seg);
  }
  if (c.kind === 'hold') {
    const b = el('button', { type: 'button', id: c.id, textContent: c.text });
    b.setAttribute('aria-pressed', 'false');
    const act = HOLDS[c.action];
    if (c.latch) {   // down until pressed again
      b.setAttribute('aria-pressed', String(!!pianoPedals[c.action]));
      b.addEventListener('click', () => { act(b.getAttribute('aria-pressed') !== 'true'); b.blur(); });
    } else {
      b.addEventListener('pointerdown', (e) => { e.preventDefault(); act(true); });
      for (const ev of ['pointerup', 'pointerleave', 'pointercancel']) b.addEventListener(ev, () => act(false));
    }
    return el('div', { className: 'grp', id: `${c.id}Grp` }, el('span', { textContent: c.label }), el('div', { className: 'seg' }, b));
  }
  throw new Error(`unknown control kind ${c.kind}`);
}
/**
 * A control's change to the instrument on show: the session applies it as the control's declaration says (new
 * parameters, a rebuild, a call to the voice, the rod moved now); the page shows what came of it.
 */
async function apply(c) {
  const inst = shared.inst, token = showToken, cfg = voice?.info.cfg;
  if (c.on === 'rod') ensureAudio();   // a control that is a gesture plays, as any gesture does
  const v = await session.set(inst, { [c.id]: ui[c.id] }, c.on === 'rod' ? clock.at() : undefined);
  if (!v || inst !== shared.inst || token !== showToken) return;
  if (v !== voice || v.info.cfg !== cfg) { voice = v; showVoice(v); meter.reset(); }   // rebuilt (a new voice, or in place)
  showPitch(); describe();
}

segmented('engine', (v) => {
  shared.backend = v;
  if (solver.rateDown && !rateOwn) { shared.simRate = 48000; pressSegment('rate', '48000'); }   // the solver's lowering undone
  solver.reset(); configureAll();
});
segmented('rate', (v) => { shared.simRate = +v; rateOwn = true; configureAll(); });
segmented('tool', (v) => { shared.tool = v; });
segmented('view', (v) => { shared.snapshot = v === '1'; });
// the picker and the key hint, from the kit
$('inst').replaceChildren(...Object.entries(PIECES).map(([id, p]) => {
  const b = document.createElement('button'); b.dataset.v = id; b.textContent = p.name; b.setAttribute('aria-pressed', String(id === shared.inst)); return b;
}));
/** The keyboard's help: each piece's key, then the foot, the bass and the guitar. */
function keyHelp() {
  const kbd = (k) => `<kbd>${k}</kbd>`;
  const drums = Object.values(PIECES).filter((p) => p.key).map((p) => `${kbd(keyName(p.key))} ${p.name.toLowerCase()}`);
  $('keys').innerHTML = [
    `Keys: ${[...drums, `${kbd('F')} hi-hat foot`].join(', ')}`,
    `${kbd('Z')}…${kbd('/')} bass notes (E minor pentatonic)`,
    `${kbd('1')}…${kbd('0')} guitar chords (${chordsOn(chordKeys).map((c) => c.name).join(' ')}; shift: an upstroke), ${kbd(keyName(SCRATCH_KEY))} a muted scratch on the last one's strings`,
    `${kbd('↑')} bends, ${kbd('↓')} vibrato`,
    'hold a bass key and press another: legato',
    'with shift, softer. They play an instrument even while another is on show',
    `but with the piano on show ${kbd('Z')}…${kbd('/')} and ${kbd('Q')}…${kbd('P')} are its white keys, the rows above them its black ones, and ${kbd('space')} its pedal`,
  ].join('; ');
}
keyHelp();
segmented('inst', (v) => { if (layout === 'kit' && !KIT_PIECES.includes(v)) setLayout('piece', v); else show(v); });
segmented('layout', (v) => { setLayout(v); });
roomControls();
segmented('roomOn', (v) => setRoom(v === '1' ? { ...roomUi } : null));
$('vol').addEventListener('input', (e) => { shared.vol = +e.target.value; session.postMaster(); });
const gridSlider = $('gridsz');
gridSlider.addEventListener('input', () => { const G = gridSlider.value; $('gridLab').textContent = `${voice?.spec.detail ? `${G} kHz` : `${G}×${G}`} · release to rebuild`; });
gridSlider.addEventListener('change', () => { (ui.gridSize ??= {})[voice.backend] = +gridSlider.value; configure(); });
$('clear').addEventListener('click', () => {
  voice?.clear();
  renderer.setSurface(null);
  const p = pictures.get(shared.inst);
  if (p) renderer.surface(p.pic, null);
});

/* -------------------------------- start --------------------------------- */

(async () => {
  renderer.resize(fig.clientWidth, fig.clientHeight);
  gpu = await openGpu();
  pressSegment('engine', shared.backend);
  if (!gpu) { shared.backend = 'cpu'; pressSegment('engine', 'cpu'); for (const v of ['gpu', 'auto']) $('engine').querySelector(`[data-v=${v}]`).disabled = true; }
  pressSegment('layout', layout);
  await show(shared.inst);
  if (layout === 'kit') buildKit();
  if (voice?.backend === 'gpu') session.perform(shared.inst, { gesture: 'strike', u: [0.4, -0.2], vel: 0.5 });   // a gentle first ripple so the page isn't static
  requestAnimationFrame(frame);
  // dev build: #bench, or the ` key (an artifact's address can't carry the #)
  if (__DEV__) document.addEventListener('keydown', async (e) => {
    if (e.code !== 'Backquote' || paused) return;
    paused = true; await runBench({ band: session, output: status, threads: env.threads }); paused = false; configureAll();
  });
  if (__DEV__ && /[#&]bench\b/.test(location.hash)) {
    paused = true;
    await runBench({ band: session, output: status, threads: env.threads });
    paused = false;
    configureAll();
  }
})();
