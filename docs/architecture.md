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
| **the grids' steps** | `src/instruments`, `src/engine` | the physics of one time step of each cymbal, in a small language |
| **their compiler** | `src/lang`, `src/engine`, `build` | turns those steps into C and into GPU code (WGSL), and the controls and the kit into data |
| **the page** | `src/app`, `src/cpu` | controls, picture, input and the clock, round the engine |
| **the Python package** | `python/resonant`, `runtime/python` | the `resonant` module and command |
| **the fitting tools** | `fit` | search an instrument's physical values against recordings |

JavaScript is the build's and the page's language. No simulation runs in it: what the build writes to `dist/`
(`kit.c` and the `kit_*` files) is compiled into the engine.

## Two ways to write an instrument

**Grids** (the crash and ride, the hi-hat, the shaped drum). A plate or a skin is a grid of cells, and the instrument
gives the update of one cell from its neighbours (`src/lang/lang.js`). The compiler writes the sweep over the grid
round it, for the CPU (`src/engine/c.js`) and for the GPU (`src/engine/wgsl*.js`). What happens round the plate (the
stick, the contact between the hi-hat's two, the air, the stretching) is in files of its own in `src/engine`.

**Whole steps** (the kick, toms, snare, bass, guitar and piano). The instrument is a set of modes that meet things: a
beater, a fret, a hammer. Its whole time step is C++ (`drum_step.cpp`, `drum_wires_step.cpp`, `string_step.cpp` and `piano_step.cpp`
in `runtime/src`), on a plain struct of its state (`drum_state.hpp` and so on). These run on the CPU only, where one thread outran a
GPU ([instruments.md](instruments.md), "Playing a kit").

Which to use: a grid if the whole surface matters at every instant and pushes back on itself, as a thin
plate's does when it is struck hard; whole steps if a few hundred modes describe it.

The grids' physics is written once. Where the C and the GPU code work something out the same way, it is a *law*
(`src/engine/laws.js`): a few lines in the language that both take in. Where they use different methods, because
each is quick only where it runs, the source says why, and a case in `test/runtime/gpu.test.js` compares the two.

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
6. **The mixer** (`mixer.cpp`) adds the voices up at their levels and places, and the master bus finishes the mix.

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

1. Write the cell's update, its fields and its outline in the description, as `src/instruments/drum.js` does.
2. Add it to `src/instruments/index.js`.

Both backends, the page's controls and the tests that go through every grid pick it up from there. No C++ is needed unless it does something no grid does yet.
[instruments.md](instruments.md), "Adding an instrument", has the details and the tests to add.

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
