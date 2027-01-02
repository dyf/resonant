# How the engine is put together

Where things are, how a stroke becomes sound, and where a new instrument goes. For the physics of each instrument
see [instruments.md](instruments.md); for running the engine, [headless.md](headless.md); for building and testing it,
[development.md](development.md).

## The parts

There is one engine, in C++. The browser page runs it as WebAssembly; the command and the Python package run it
natively.

| part | where | what it does |
|---|---|---|
| **the engine** | `runtime/src`, `runtime/include/resonant` | builds each instrument's model, runs its steps, mixes the voices, reads scores |
| **the GPU's kernels** | `runtime/gpu` | the cymbals', the hi-hat's and the shaped drum's steps again, for the GPU (WGSL) |
| **the controls and the kit** | `src/instruments`, `src/core` | what each instrument's controls are, and the kit's pieces: the page and the engine share them |
| **the page** | `src/app`, `src/cpu`, `src/engine` | controls, picture, input and the clock, round the engine |
| **the Python package** | `python/resonant`, `runtime/python` | the `resonant` module and command |
| **the fitting tools** | `fit` | search an instrument's physical values against recordings |

JavaScript is the build's and the page's language. No simulation runs in it. The build writes the controls, the kit and the
kernels' text to `dist/` as two files of C++ data (`kit_instruments.inc`, `kit_wgsl.inc`), which the engine includes.

## Two ways to write an instrument

**Grids** (the crash and ride, the hi-hat, the shaped drum). A plate or a skin is a grid of cells, each moved by its
neighbours. Such an instrument has three parts in `runtime`:

- `src/<name>_spec.cpp`: its outline, what differs from cell to cell, its physical values, and what its controls set in its step.
- its step on the CPU (`membrane_step.cpp`, `cymbal_step.cpp`, `hihat_step.cpp`). `grid_step.hpp` has what they all share (the rows
  cut among threads, the finger), `plate_step.hpp` what the cymbals and the hi-hat do (the plate, the stick, the microphone).
- its step on the GPU, `gpu/<name>.wgsl`, with `plate.wgsl`, `stick.wgsl`, `touch.wgsl` and `ear.wgsl` for the same shared parts.
  `wgsl.cpp` puts the kit's one program together from these texts and fills in the sizes.

**Whole steps** (the kick, toms, snare, bass, guitar and piano). The instrument is a set of modes that meet things: a
beater, a fret, a hammer. Its whole time step is C++ (`drum_step.cpp`, `drum_wires_step.cpp`, `string_step.cpp` and `piano_step.cpp`
in `runtime/src`), on a plain struct of its state (`drum_state.hpp` and so on). These run on the CPU only, where one thread outran a
GPU ([instruments.md](instruments.md), "Playing a kit").

Which to use: a grid if the whole surface matters at every instant and pushes back on itself, as a thin
plate's does when it is struck hard; whole steps if a few hundred modes describe it.

So the grids' physics is written twice, once for each kind of machine, and the two are laid out quite differently: a CPU
thread sweeps rows, a GPU's threads keep a plate in their shared memory and wait for each other at each step. A change to one
is a change to both. `test/runtime/gpu.test.js` plays the same strokes on the two and fails if they part.

## How a stroke becomes sound

1. **A gesture arrives**: from a score (`offline.cpp`; a text in the notation or a MIDI file is made into a score first,
   by `notation.cpp` or `midi.cpp`), from Python, or from the page.
2. **The session** (`session.cpp`) finds the piece's voice and hands it the gesture.
3. **The voice** (`voices.cpp`; on the GPU `gpu_voices.cpp`) turns it into physical terms, such as a stick's speed and
   place or a finger on a string, and sends that as a message with its time.
4. **The simulating voice** (`sim.cpp`) gets the message, and at its sample gives it to the instrument's engine:
   `core.cpp` for the grids, `drum_engine.cpp`, `strings.cpp`, `piano.cpp`. That runs the step, sample by sample.
5. **A microphone, a pickup or an amp** makes a signal of the motion (`ears.cpp`, `dsp.cpp`, or the instrument's own model),
   and it is resampled to the output's rate.
6. **The mixer** (`mixer.cpp`) adds the voices up at their levels and places, with the echoes of the room they play in
   if there is one (`room.cpp`), and the master bus finishes the mix.

A voice has these two halves because they may be far apart. In the page the session is in the page's thread, and the
simulating voices are in others; the messages cross as bytes (`wire.cpp`). Natively they are function calls, and
the voices run side by side on a pool of threads (`pool.cpp`), a slow grid's rows split across several (`crew.cpp`).
The output is the same however many threads there are.

A GPU voice has no simulating half on the CPU. It keeps its batches a little ahead of the clock and sends the samples
to the mixer.

## Where to add an instrument

Either way, start with these:

- **Its description** in `src/instruments/<name>.js`: its controls and their defaults, and the gestures it takes.
- **Its place in the kit** in `src/core/kit.js`: its name, its level and pan, its keys and MIDI notes.

### A grid

`cymbal` is a good model to follow.

1. **The spec**: `runtime/src/<name>_spec.cpp`, declared in `instrument_specs.hpp` and listed in `spec.cpp`.
2. **The step**: its state in `grid_state.hpp`, its step in `<name>_step.cpp`, and its table of functions in `grid_kernels.hpp`
   and `.cpp`, which the core runs it by. List the step in the `steps` library in `runtime/CMakeLists.txt`, the spec with the
   other sources.
3. **The GPU's step**: `runtime/gpu/<name>.wgsl`, and its kind in `wgsl.hpp` and `wgsl.cpp`.
4. Add its description to `src/instruments/index.js`, with the grid sizes the spec has.

[instruments.md](instruments.md), "Adding a grid instrument", has the tests to add.

### Whole steps

The bass and guitar are a good model to follow.

1. **The step**: `runtime/src/<name>_step.cpp`, on a struct of its state. List it in the `steps` library in
   `runtime/CMakeLists.txt`, which compiles it as the kernels are: wide vectors, and sums in any order. `step.hpp` has what
   the steps share.
2. **The description**: add it to `all` in `build/kit-data.js` and `ALL_INSTRUMENTS` in `src/app/engine.js`.
3. **The model**: a header and a source in `runtime` that work out what the step runs on (modes, masses, losses)
   from physical values, and an engine that plays it. List the source in `runtime/CMakeLists.txt`.
4. **The controls as physics**: `instruments.cpp` turns the controls into those values, and `physics.cpp` gives them
   names, so that scores and the fitting tools can set them.
5. **The voice**: its playing half in `voices.cpp` (`cpuVoice` chooses it by its kind), its simulating half in
   `sim.cpp`. Their messages go into `VoiceSetup` and `VoiceMsg` (`session.hpp`), and into `wire.cpp` for the page.

A new drum or string instrument needs less: another set of values for a model that is there, as the toms are for the
kick's.

Then fit its values to recordings ([fitting.md](fitting.md)) rather than by ear, and give each a range that a real
instrument could have.

## How it got here

[history](history) keeps the plans the engine was built from, as a record.
