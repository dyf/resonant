# The engine without the browser

Resonant is a simulator first. The browser page is one way to run it: in real time, with controls and a
picture. The same engine also runs headless, as fast as the machine allows: a scene and a score go in, a
recording comes out, on the CPU or the GPU. It runs in Node (the WebAssembly the page runs) and natively (the
same C++ built for the machine). This document says how the engine is divided so that all of these work, and
what each part may depend on.

There is one engine: the C++ in `runtime/` (`docs/native.md`). The page, Node and native builds all run it.
Until step 4 of `docs/native.md` the page ran a JavaScript runtime of its own; the C++ was ported from it, and
matched it to the bit before it was deleted (its outputs are frozen in `test/fixtures`).

## The layers

```
  kernels      dist/kit.c             generated: every instrument's grid kernels, the modal and assembly
                                      engines, the DSP's per-sample C (src/engine, src/modal, src/parts, src/dsp)
     |
  physics      runtime/src/core.cpp, coupling.cpp, modes.cpp, modal.cpp, kick.cpp, strings.cpp, dsp.cpp,
               assembly.cpp           the grid core, the plate coupling, modes, the two-head drums, the
                                      strings, pickups, amps, resampler, master bus (no I/O, no clock)
     |
  voices       sim.cpp                a voice simulating on the CPU (wherever it runs), and sleep
               session.cpp (Voice)    a playing instrument: gestures to messages, grid and modes, the hands
               gpu.cpp, gpu_voices.cpp  the GPU host and its voices: kernels, batches, read-back (on WebGPU's
                                      C API: Dawn natively and in Node, the browser's WebGPU in the page)
     |
  band         session.cpp (Mixer)    the voices mixed: ring and port voices, levels, pans, the master bus
               session.cpp (Session)  the kit: pieces, settings, voices, gestures, control changes
               instruments.cpp        the pieces of the kit and their defaults (from src/core/kit.js, built)
     |
  drivers      session.cpp (Offline)  render a score: in-process, sample-timed, deterministic
               tools/render.cpp       natively: build-native/resonant-render
               python/resonant/cli.py natively: the resonant command (resonant render, resonant pieces)
               python/module.cpp      natively, for Python: resonant._resonant (python/resonant: Session)
               engine/page.cpp        the page's module (engine-page.mjs): the session and the GPU in the
                                      page, and the offline renderer bin/render.js runs in Node
               engine/engine.cpp      engine.wasm: the mix in the audio worklet, CPU voices in threads, modes
               src/app/*              the page: realtime clock, Auto, threads, controls, input, picture
```

The page's JavaScript (`src/app`, and the thin hosts `src/cpu/worklet.js`, `src/cpu/voice-worker.js`,
`src/modal/worker.js`) only routes bytes between the engine's copies on each thread, draws, and listens. The
JavaScript under `src/engine`, `src/modal`, `src/kick`, `src/strings`, `src/parts`, `src/lang` and
`src/instruments` is the build's: it generates the kernels, the WGSL and the instruments' data the engine is
compiled with, and the tests use it as a reference.

### The voices talk in messages

A CPU voice has two halves: the playing half (in the session) turns gestures and controls into messages, and
the simulating half (`sim.cpp`) acts on them. In the page the messages cross to the audio worklet or a voice
thread as bytes (`wire.cpp`); headless they are function calls into the mixer in the same thread. Either way
the session goes through a `Link`, so the offline renderer and the page run the same voices.

A GPU voice runs its batches through the GPU host and posts the samples to a ring voice in the mixer. In the
page the batches keep a little ahead of the sound card; headless, the driver asks for each stretch, waits for
the GPU to finish it, then mixes (`Offline::start`, `advance`, `again`, `mix`, `finish`: in Node and the page
the wait is the event loop's, which is why the steps are separate).

### What differs between places

| | page | Node (`bin/render.js`) | native (`resonant-render`) |
|---|---|---|---|
| the mix | the audio worklet (`engine.wasm`) | in-process | in-process |
| CPU voices | voice threads, or the worklet | the mixer runs them in turn, or side by side in worker threads (`--threads`) | side by side on a thread pool (`--threads`) |
| the GPU | the browser's WebGPU | Dawn (the `webgpu` package), or none | Dawn linked in, or none |
| modes | solved in the modes worker | solved in the same thread | solved in the same thread |
| placing | Auto: CPU or GPU by measured load | the score's choice | the score's choice |
| random | the session's generator, seeded from the clock | seeded | seeded |

### Time

A score's times are seconds of output. The offline renderer renders in blocks of 128 samples (as the worklet
does, so the CPU voices take the same steps); before each stretch it hands the session the events due in it,
each with its time, and the voices place them at their sample exactly as they do live. Realtime, the page
gives a gesture the audio clock's time plus the one output delay (`src/app/clock.js`).

### What only realtime has

Auto (moving a voice to the GPU when the CPU is overloaded), the output delay that grows after a dropout,
voice threads, the meters and the picture belong to the page. Headless, every piece keeps the backend the
score gives it for the whole render, so a render is repeatable: the same score, backend and seed give the
same samples on the same machine. (CPU and GPU differ from each other by rounding, and natively the kernels
round differently from WebAssembly; the snare, hi-hat and cymbals are chaotic, so their differences grow.)

## The score

```json
{
  "rate": 48000, "seconds": 4, "backend": "cpu", "seed": 1,
  "master": { "volume": 0.6, "room": 0.15 },
  "kit": { "kick": {}, "snare": { "tension": 0.7 }, "bass": { "backend": "gpu" } },
  "events": [
    { "t": 0.0, "piece": "kick", "gesture": "strike", "vel": 1 },
    { "t": 0.5, "piece": "snare", "gesture": "strike", "u": [0.2, 0.15], "vel": 0.9 },
    { "t": 1.0, "piece": "bass", "gesture": "note", "on": true, "pitch": 40 },
    { "t": 1.5, "piece": "bass", "gesture": "note", "on": false, "pitch": 40 },
    { "t": 2.0, "piece": "snare", "set": { "tension": 0.4 } }
  ]
}
```

- `kit`: the pieces used (`src/core/kit.js`) and their settings over the piece's defaults (each instrument's
  controls, `spec.controls`); `backend` per piece overrides the score's.
- `events`: gestures (`src/instruments/gestures.js`) at time `t`; a strike without `u` lands where the piece's
  player usually hits, scattered a little (seeded). `set` changes a piece's settings at `t`, as its control
  would.

In Node, on the WebAssembly the page runs:

```
npm run runtime
node bin/render.js score.json -o out.wav [--backend cpu|gpu] [--stems dir] [--rate 48000] [--seconds 4] [--seed n] [--pcm16] [--threads n]
```

Writes a 32-bit float stereo WAV of the mix after the master bus, and with `--stems` one mono WAV per piece
before its level and pan. `--backend gpu` needs Dawn's WebGPU for Node (`npm install webgpu`, an optional
dependency). `--threads n` (0: one per core) simulates the CPU's voices side by side in worker threads, with
the same bytes as one thread (the CPU's voices only).

Natively, without Node (`docs/native.md`, modules 9 and 10):

```
npm run build && cmake --build build-native
build-native/resonant-render score.json out.wav [--backend cpu|gpu] [--rate 48000] [--seed n] [--bits 16|24|32] [--stems dir] [--threads n]
```

`--threads`: how many threads render the voices, each block (default: one per hardware thread). The voices
are mixed in their order after, so the output is the same for any count (`docs/native.md`, step 6).

With the Python package installed (below), the same as a command, with `bin/render.js`'s options and the
same bytes as `resonant-render`:

```
resonant render score.json|song.mid [-o out.wav] [--backend cpu|gpu] [--stems dir] [--rate 48000] [--seconds s] [--seed n]
                [--pcm16 | --bits 16|24|32] [--threads n]
resonant midi song.mid [-o score.json]
resonant pieces [--controls]
```

### MIDI files

A Standard MIDI File plays as a score: `resonant-render`, `resonant render` and Python's `load_score` take one
where they take a score, and `resonant midi` (or `resonant.midi_score`) writes the score it makes, for Node's
`bin/render.js` or for editing. Its notes become gestures the way the page plays live MIDI (`src/app/midi.js`,
with the pieces' `gm` notes and `cc` controllers in `src/core/kit.js`): channel 10 plays the drums by the
General MIDI drum map (a strike lands where the piece's player hits, scattered, unless its note names a spot: a
rim shot, the bell), channel 2 the guitar and every other channel the bass, by pitch; the pitch wheel bends two
semitones either way and the mod wheel adds vibrato; the foot controller (4) moves the hi-hat's pedal, and the
pedal note (44) is a quick chick. Times follow the file's tempo map (or SMPTE frames). The kit is the pieces it
plays, with their defaults: add settings to the written score to change them.

### From Python

The same renderer as a module (`docs/native.md`, step 7). `npm run runtime` builds it into
`build-native/python` when the project's `.venv` has nanobind (`uv sync`); `uv pip install ./python` installs it
as the package `resonant` (`python/pyproject.toml`; `--config-settings=cmake.define.DAWN_DIR=...` for the GPU).

```python
import resonant
sim = resonant.Session(threads=8)                # rate, backend, seed: the score's unless given
sim.load_score("examples/groove.json")           # or sim.add("snare", tension=0.8) and events:
sim.set("snare", tension=0.85, at=2.5)           # set, strike, note, gesture (any of a score's)
sim.strike("snare", velocity=0.9, at=3.0)
mix, stems = sim.render(seconds=6, stems=True, observe=[3.0, 3.1])   # (2, n) float32; {piece: (n,)}
sim.observe("snare")                             # [Observation(t, engine, modes, u, e, strings, ...)]
```

Each render plays the score from the start: the same bytes as `resonant-render`'s. An observation is a piece's
picture at a time, as the page draws it: its field `u` and glow `e` on the grid (G by G), its engine, its
modes, a string instrument's strings, the kick's beater. Sims send one every 12 blocks (32 ms at 48 kHz); an
observation is the latest by the end of the block its time falls in.

For analysis, a piece's own state at any sample: `render(inspect=[times])` (or `{piece: times}`), then
`sim.inspect("snare")`, gives `Inspection`s: what the sim holds at the sample a stroke at that time would start
on (`taken`, `sample`), not a picture of it. A grid instrument: its displacement `u` on every cell, a step
before `up`, its energy `e`, and with modes their amplitudes `x` and `y` (on the grid, its motion projected on
them) and frequencies `freqs`; the kick and toms: their assembly's state arrays (`arrays`: the modes `q`,
`qp`, ...), the beater (`values`) and the batter on its drawing grid; the bass and guitar: their arrays and
each string's shape. The CPU's voices only. Each is taken on a copy of the sim run up to that sample from its
batch's start, so the sound is the same bytes as without.

A render can also go a stretch at a time, with changes on the way (`docs/native.md`, step 10):

```python
with sim.start(stems=False) as run:              # the score so far, with no end
    a = run.render(0.5)                          # the next 0.5 s (whole blocks of 128 samples)
    run.observe("snare")                         # its picture now
    run.set("snare", tension=0.9)                # at=None: now; set, strike, note, gesture as on the session
    run.strike("snare", at=run.now + 0.1)
    run.watch([1.0, 1.2])                        # pictures to take on the way, into run.observations
    run.inspect([1.0, 1.0 + 1 / 48000])          # states to take on the way, into run.inspections
    b = run.render(1.0)
```

An event at or past `run.horizon` (now, plus up to 27 ms: what has been handed to the voices already) plays
as if it had been in the score from the start, so on the CPU the steps join into the bytes of a whole render
of the same events, in any step sizes. One between now and the horizon goes to its voice at once, with its
time: a stroke still lands at its sample (the same bytes again), but a change that acts when it arrives (a
rebuild) acts a little earlier than a whole render would make it. On the GPU the steps cut its batches, so
the samples differ by rounding; an open run holds the process's GPU until it is closed.

## How it is tested

- `test/runtime`: the engine's test build (`dist/runtime/runtime_test.mjs`) in Node: every part against the
  JavaScript's frozen outputs (`test/fixtures`) or the build's JavaScript; its GPU against its CPU on Dawn.
- `test/unit`: the instruments' behaviour on the engine (pitch, decay, rates, the hands, the amps), the NumPy
  goldens, golden spectra and the reference renders (`test/reference`), and `bin/render.js --threads` (the
  same bytes as one thread).
- `test/native`: the native build against the WebAssembly one (`bin/render.js`), its GPU, its threads
  (the same bytes for any count), the Python module (the renderer's bytes; the session's scores;
  observation), the `resonant` command (the renderer's bytes, its options), and MIDI files (`test_midi.py`:
  files written byte by byte, the score each makes, and that they render as it).
- `test/browser`: the page.

## Still to do

- **Speed.** The groove (8 s, step 10's measurements): natively at 5.5 times real time on all threads (1.45 s),
  against 3.9 on one (2.04 s); in Node with `--threads`, 3.6 (2.2 s) against 2.4 (3.35 s). Both stop at the
  slowest voice, the hi-hat (1.19 s alone natively);
  splitting a grid across threads by rows would go further, natively (measured, about 1.4x on the groove,
  saved for later: `docs/native.md`, step 10).
