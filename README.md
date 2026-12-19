# Resonant

A physically modelled band that plays in the browser, in real time: drums, cymbals and hi-hat, kick and toms,
bass and guitar. Every sound is the instrument itself (a head, a plate, a string) simulated at audio rate and
picked up by a virtual microphone or pickup; nothing is a recording. Each instrument's physics is written **once**, in a
small checked language, and compiled to two backends:

- **GPU** — WebGPU compute. The whole grid lives in one workgroup's memory; one
  dispatch per animation frame runs every step for that frame's audio.
- **CPU** — C, compiled into the C++ engine (`runtime/`) as WebAssembly and run in worker
  threads beside the AudioWorklet, so hits land on the exact sample and other GPU work (a
  training job) can't cause dropouts.

The page shows the whole kit at once, every piece vibrating live where a drummer sees it (or one piece large),
lets you switch engine, instrument, drum shape and grid size while it plays, and shows a load meter for
whichever engine is running. The same engine
also runs without a browser: built natively, it renders a score to a WAV file,
on the CPU or the GPU, as a command or from Python (see "Headless" below and `docs/headless.md`).

The kit: kick, snare, three toms, hi-hat, crash and ride (and a drum of any
shape to play with on its own), an electric bass and an electric guitar. The kick,
toms, bass and guitar are the exception to "one grid": they are assemblies of modal parts (two heads
and the air between them; four strings), written once in `src/parts` and
compiled to a GPU kernel and to C, like the grid instruments.

## Build and test

Requirements: Node 20+, [emsdk](https://emscripten.org/docs/getting_started/downloads.html) (Emscripten, with
`$EMSDK` set) for the engine's WebAssembly, CMake and Ninja, and [uv](https://docs.astral.sh/uv/) for the Python
tests (it installs NumPy, pytest, Playwright and nanobind, for the Python module, from `pyproject.toml`). On
Windows without admin rights: Node through fnm, and llvm-mingw for the native build (`docs/native.md`, Toolchain).

```sh
npm install
uv run playwright install chromium   # once
npm run build        # dist/resonant.html (production), dist/resonant-dev.html (+ benchmark)
npm test             # build, unit tests (node), browser tests (pytest + headless Chromium)
npm run runtime      # the C++ engine both ways: build-wasm (the engine's tests) and build-native
npm run test:runtime # the engine against frozen outputs, its GPU against its CPU (node)
npm run test:native  # the native build, its threads, the Python module and the command (pytest)
npm run golden       # regenerate test/golden/ from the NumPy reference
npm run golden:spectra  # regenerate test/spectra/golden.json (the modal instruments' fingerprints)
```

CI (`.github/workflows/ci.yml`, on Linux) builds all of it and runs every suite on each pull request and each
push to `main`, in three jobs side by side (the unit and engine tests, the native tests, the browser tests); a push to `main` also keeps the built page (`resonant.html`, `resonant-dev.html`) as an artifact
of the run, for 90 days. There is no GPU there: the native GPU tests skip, and the page's run on software WebGPU.

## Headless

```sh
npm run build && node build/runtime.js native
build-native/resonant-render examples/groove.json groove.wav            # on the CPU
build-native/resonant-render examples/groove.json groove.wav --stems stems --backend gpu
```

Or as a Python package with the `resonant` command (after `npm run build`), in an environment of its own,
not the tests' `.venv` (they import the build in `build-native/python`):

```sh
uv venv ../resonant-env
uv pip install --python ../resonant-env ./python    # then activate ../resonant-env
resonant render examples/groove.json -o groove.wav
resonant render examples/patterns.json --spectrogram patterns.png   # and a picture of the sound
resonant render examples/funk.json -o funk.wav   # a song on the whole kit, played as a person would ("feel")
python -c "import resonant; print(resonant.Session().add('snare').strike('snare', at=0.1).render(seconds=1).mix.shape)"
```

A score is JSON: the pieces of the kit with their settings, then gestures (strokes, notes, chords, the
pedal) and setting changes at times in seconds, or patterns at a tempo (`"snare": "----X---"`), played exactly or with
a person's small misses (`"feel": 0.5`). It renders sample-timed and repeatable: the same score,
backend and seed give the same samples. The output is a 32-bit float stereo WAV of the mix (16- or 24-bit
PCM with `--bits`), and with `--stems` a mono WAV per piece. The GPU engine uses Dawn, linked into the native build. Python can also
render a while, look and change things, then go on (`resonant.Session`). The design, and what is still to come, is in `docs/headless.md`.

`dist/resonant.html` is a single self-contained file. WebGPU only works on secure
pages, so serve it (for example `python3 -m http.server`) and open it from
`localhost` rather than as a file. Open `dist/resonant-dev.html#bench` to
benchmark every instrument on both engines.

## Layout

```
src/
  lang/lang.js          the instrument language: tokenizer, parser + checker, WGSL/C emitters
  lang/neutral.js       the assemblies' neutral language (src/parts): parsed, its names and types checked
                        (an error says which assembly, phase and line), written as C or WGSL
  instruments/          one file per instrument, plus shapes.js, controls.js and index.js
  engine/
    grid.js             masks, per-cell fields, inside-cell lists, draw mask
    params.js           the parameter block shared by both backends; hits, finger, output stage
    wgsl.js             GPU kernel generators: plain, and with a plate coupling (one workgroup)
    wgsl-split.js       GPU kernel for two plates in contact (the hi-hat: one workgroup per plate)
    wgsl-kit.js         one GPU kernel for every GPU voice: the instruments' kernels side by side
    wgsl-tokens.js      WGSL as tokens and top-level declarations, for that rewrite
    wgsl-common.js      WGSL pieces all three kernels share (parameters, hits, rod, sums, SAV step)
    coupling.js         the cymbal crash (stretching, or von Kármán stress modes): JS, C and WGSL
    contact.js          the contact force solve between facing cells, for C and WGSL
    c.js                C generator (compiled into the engine by the build)
    host.js             the engine's WebAssembly in a thread of the page: load it, move bytes in and out
  core/                 kit.js (the kit's pieces), wav.js (WAV files)
  cpu/
    worklet.js          AudioWorklet: the engine's mix as the page's sound
    voice-worker.js     a worker thread for CPU voices (a slot each, in the engine), sending their samples straight to the worklet
  dsp/                  dsp.c: the signal processing after the simulation, per sample (pickups, the string
                        amps, the sample-rate converter, the limiter, the master bus: room, DC blocker,
                        gain), built into the engine with the kernels
  parts/                modal assemblies: assembly.js (parts, components, phases, events; emits C and
                        WGSL; lays models out), components.js (tension modulation, shell air, room,
                        contact, mics), strings.js (string components; bass, guitar), drum2.js (kick, toms)
  kick/                 the two-head drums (kick, toms): bessel.js, model.js (physics → modes and
                        couplings), wgsl.js (GPU): the drum2 assembly
  strings/              the bass and the guitar: model.js (strings → modes, frets, plucks, pickups; each
                        instrument's strings), wgsl.js (GPU kinds)
  modal/                hybrid playing (see below): modes.js (probe the instrument's operators,
                        symmetry-split eigen-solve), eigh.js, bank.js (per-mode tables), kernel.js
                        (C), worker.js (the modes worker: the engine solves)
  app/                  the page, the engine's realtime driver: engine.js (the band: the engine's session
                        and voices, as the page sees them), main.js (controls, input, the picture, Auto),
                        solver.js and quality.js (Auto's choices of engine and grid size, and what each sounds like),
                        clock.js (one output delay; where a voice runs), chords.js (the guitar's keys), player.js and songs.js (songs), audio.js, pool.js and thread.js
                        (worker threads), midi.js, draw.js, kit-view.js (the whole kit's layout), meter.js,
                        bench.js (dev build only), ui.html
                        (markup and styles)
runtime/                the engine, in C++ (docs/native.md): src/ (the grid core, modes, the kick, strings,
                        DSP, voices, session, mixer, GPU host), engine/ (the page's two modules), tools/
                        (resonant-render), python/ (the Python module's C++), test/ (the test build's API,
                        the crew's test)
python/                 the Python package: resonant.Session and the resonant command (docs/headless.md)
examples/               scores to render
build/build.js          generate C; build the engine (runtime.js: Emscripten, and natively); esbuild bundles;
                        inline into one HTML
test/
  unit/                 node --test: language, grids and parameter layout, code generation, the engine
                        against golden recordings, stability, finger muting, the instruments' behaviour
  runtime/              node --test: the engine's parts against the JavaScript's frozen outputs (fixtures/),
                        its GPU against its CPU
  fixtures/             those frozen outputs
  native/               pytest: the native build against the WebAssembly one; its threads; the Python module
                        and the resonant command
  browser/              pytest + Playwright: the page on both engines, threads, Auto, benchmark
  reference/            independent NumPy implementation of the physics; golden generator;
                        kick/ the kick's NumPy prototype (kick.py, sim.py, validate.py)
  golden/               recorded reference outputs
  spectra/              golden spectra: a scene per modal instrument (drums, strings with their amps)
                        rendered on the CPU, reduced to band levels over time and the strongest pitches;
                        a refactor must leave them where they are (unit/spectra.test.js)
```

## The instrument language

The per-cell update is a common subset of WGSL and C, parsed and checked before
code generation, so mistakes are reported with the instrument name, line and column.

| Syntax | Meaning |
|---|---|
| `let x = …;` / `var x = …;` | immutable / mutable local |
| `U(dx,dy)` | displacement at a neighbour, `\|dx\|,\|dy\| ≤ 2` |
| `PREV` | this cell's previous displacement |
| `F_name(dx,dy)` | per-cell constant field (declared in `fields`) |
| `C_name` | value carried to the next step (declared in `carries`) |
| `$name` | instrument parameter (declared in `params`, set by `setParams`) |
| `hitF`, `fingerDamp`, `fingerForce` | excitation from the engine |
| `un = …;` | the new displacement (required) |
| `exp sin cos sqrt abs max min`, helpers | functions |

Numbers must be floats (`2.0`, not `2`). Helpers are small pure functions
(`let … ; return …;`) that may use parameters but not the grid.

The instrument's geometry is in the same language (`spec.geometry`,
`src/lang/geometry.js`): its outline and per-cell fields as bodies of a cell's
place `x, y` (in instrument radii) ending in a `return`, with `atan2`, `hypot`,
`pow`, `floor` and `spot(x, y)` (a fixed pseudo-random number for a place) as
well. They run when a grid is built, in JavaScript and in the C++ runtime.

### Adding an instrument

Create `src/instruments/<name>.js` exporting a spec like `drum.js` or
`cymbal.js` — grid sizes per backend, steps per sample, parameters, fields,
carries, geometry, `setParams`, hit and finger settings, the `update`, and its
`controls` — and add it to `src/instruments/index.js`. The controls
(`instruments/controls.js`) are a list of sliders, choices and held buttons,
each naming the setting it sets (what `setParams` reads), its default, its
labels, and what a change does (new parameters, a rebuild, the next hit, or a
method of the voice); the page draws them for the instrument on show and keeps
each instrument's values, with no page code of its own. The build generates both backends; the unit
tests check that it parses, generates and compiles; add a scenario to
`test/reference/make_golden.py` (and the matching equations to `reference.py`)
for a reference check, and to `test/runtime/gpu.test.js` for GPU/CPU
equivalence.

## The cymbal's crash

The crash (the Wash control) is a stretching energy added to the plate,
time-stepped so that it can never make the plate unstable
(`src/engine/coupling.js`):

- **Local stretching.** Each cell stores membrane strain energy from its own
  slope: V = γ/2 · Σ q², q = |∇w|²/2 with central differences. Because V is a
  sum of squares, a scalar auxiliary variable (SAV) step keeps a modified energy
  that can only fall, however hard the plate is hit. Central differences see the
  grid-scale ripples as flat, which keeps the SAV variable in step with the
  motion; the variable is also restarted when the strength changes, kept
  non-negative, and pulled down if it drifts high (each guard only removes energy).
- **Cost.** One workgroup-wide sum per step on the GPU, everything else from
  workgroup memory: 1.6× real time at 64×64 on an RTX 2080 Ti (512 threads,
  3 steps per 48 kHz sample at the default thickness).
- **Von Kármán variant.** The full in-plane stress coupling (8 stress modes,
  smoothed curvature) is also implemented: `VK_KIND=vk npm run build`. It sounds
  about the same but costs ~5× more on the GPU (0.17× real time on the same card),
  so it is for offline experiments.

## Simulation rate and steps per sample

The page simulates at a chosen rate (32, 40, 44.1 or 48 kHz) and resamples to
the sound card's rate (`dsp/`: 32-tap Kaiser polyphase, in WebAssembly, better
than −78 dB in band). Every instrument parameter is defined per 48 kHz sample
and scaled by the steps per 48 kHz sample (`engine/params.js: stepScale`), so
pitch, decay, hit strength, the finger and the crash do not depend on the rate
or the step count. Each instrument picks the fewest steps per sample that keep
its explicit scheme stable (`steps(ui, fs, R)`); for the cymbal that depends on
thickness, so it changes while you play, and both engines retime their state
(keep the velocity) when it does. On the GPU that is a small pass queued between
two batches, so nothing waits and there is no gap.

The stable step length of a stiff plate is fixed in seconds, so a lower rate
does not make the cymbal cheaper: it needs about 140,000 steps a second at the
default thickness whatever the rate, and whole steps per sample only round that
up. Measured on an RTX 2080 Ti, crash at 64×64: 1.59× real time at 48 kHz
(3 steps), 1.44× at 40 kHz (4 steps), 1.44× at 32 kHz (5 steps). The drum takes
one step per sample, so for it a lower rate is proportionally cheaper.

## Hybrid playing: modes and grid

The cymbal has a second engine. While it is behaving linearly it is played as a
bank of modes, 15–60 times cheaper than the grid; the grid takes over for
anything local or nonlinear and hands back afterwards (`runtime/src/modal.cpp`):

- **Modes from the instrument itself.** `probeOperators` runs single explicit
  steps of the compiled CPU engine on spaced impulses and reads off the plate's
  stiffness and loss operators, so there is no second copy of the physics.
  The grid's mirror symmetries split the eigenproblem into blocks a quarter to an
  eighth the size (under a second for 64×64, in a Web Worker; cached).
- **Exact per mode.** Each mode follows the explicit scheme's own step
  recursion, raised to K steps per sample, with matching hit and mic tables, so
  the two engines agree to a few per cent (the rest is modes above 20 kHz,
  which are dropped) and handovers are seamless in both directions.
- **When the grid plays:** the finger; and, with wash above zero, every hit and
  the crash afterwards until the stretching energy is below 0.3% of the linear
  vibration energy (well under a second after a hard crash at high wash, sooner
  for lighter playing). With wash at zero the cymbal never needs the grid except
  for the finger.
- On the GPU backend the modes run on the page (WebAssembly) and the grid on the
  GPU; on the CPU backend both run in the audio worklet. The load meter's title
  says which engine is sounding.

## The hi-hat

Two 14 inch cymbals facing each other, drawn side by side (top left, bottom
right), in one grid (`instruments/hihat.js`). Each is the cymbal's plate with
its stretching crash; what is new is in the engine:

- **Contact.** The top cymbal's cell (i, j) faces the bottom one's at
  (i + G/2, j) (`spec.contact`). After each step's update, every facing pair
  whose cells would overlap is pushed apart by a stiff Hertz-like force
  (F ∝ overlap^1.5, plus a small viscous part), solved implicitly per pair:
  Newton on the overlap, which comes down onto the root without overshooting
  (the equation is convex), a fixed 4 steps in both backends. Overlap stays a
  fraction of a millimetre under full pedal pressure. The contact has to be
  solved every step: once a sample (one third as often) went unstable when
  pressed, at any stiffness that still sounded right.
- **Losses where they meet:** a rubbing loss on touching cells, and the air
  squeezed between the cymbals (squeeze film), which damps their relative
  motion roughly as 1/gap³ — negligible when open, strong when half-open. It
  counts no gap as narrower than 0.8 mm: the rims aren't true, so the air always
  has a way out. Felt washers damp the plates near the clamp.
- **Shut**, from where the edges touch to a millimetre below, the trapped air
  leaking out and the squashed felts stop the whole face, low tones too: 60 dB
  in 0.35 s at the most, about what closed hats measure.
- **Pedal.** The top cymbal is clamped at its centre to the rod; the bottom
  one sits on the stand. The rod is an actuator in the parameter block
  (critically damped towards the pedal's target, evaluated per step in both
  kernels). The top cymbal is simulated in the rod's frame: it feels the rod's
  acceleration as a body force, and the rod's position enters the gap. The
  rest gap follows the cymbals' bow towards each other, and the bottom one is
  tilted, so the edges meet first on one side (half-open slosh).
- **GPU: one workgroup per cymbal** (`engine/wgsl-split.js`), each holding a
  quarter-size window of the grid, so the default grid can be 88 rather than
  the 64 one workgroup could hold (64 sounded much too clean). Each step the
  facing cells' values are swapped through a storage buffer, with a spin
  barrier between the two workgroups — about 2 µs a step, whatever the grid.
- **Skipping work that can't matter** (`spec.schedule`, decided per batch from
  the last state read back): the swap and contact while the cymbals can't come
  within 1 mm of each other, and the crash while they are apart and its
  stretching is under 3% of the bending stiffness (the crash stays on whenever
  they touch: a closed hat's pressed shape is stiffened by it). On an RTX 2080
  Ti at 48 kHz and grid 88 (GPU time alone): pressed shut 1.15× real time,
  half-open with everything on 1.4×, open and ringing 2×, idle 4×. Grid 112 is
  about 0.9× pressed shut. 48 kHz is the hi-hat's cheapest rate: its step rate
  is fixed by its highest frequencies, and lower rates round up to more steps
  per sample (40 kHz takes 4, 32 kHz 5).
- **Controls:** Pedal (open … pressed), the Foot (button or hold F) for a fast
  close: the chick. Thickness, Wash, Damping as for the cymbal.
- **Units:** displacement 0.14 per mm, set so a full stick hit moves the edge
  about 1.5 mm; the open gap is 9 mm and full pedal presses 1.5 mm past touching. The gap
  closes fast at first (as (1 − pedal)²): half-open, where they sizzle, is about 0.6, and from 0.75 they are shut.

## Playing a kit

Every instrument that has been played stays alive as a **voice** (in the engine's session), whichever engine runs it:
the grid on the GPU with modes on the page, the grid and modes on the CPU, or a modal assembly (the two-head
drums, the strings) on either. Every kind has a CPU and a GPU voice (`runtime/src/session.cpp`,
`gpu_voices.cpp`); the CPU side (`runtime/src/sim.cpp`) runs in a worker or the worklet. The modal GPU voices
share one batching core (`GpuModal`): events at their samples, lowered into table writes and kernel events, a
batch cut short where two events would write the same tables.
The kit's pieces are listed in `src/core/kit.js`: each is an instrument with a preset (the crash and ride are both
the cymbal, at 17" thin and washy and 21" thick and dry), a mic, a level and pan, a key and its General MIDI
notes; the picker, the key hint and the MIDI map all come from it. The page's view is the whole kit
(`app/kit-view.js`: each piece's own picture, laid out as the drummer sees it, with where it runs; a click plays
the piece under it and selects it) or one piece large (a click on its name, or `#view=piece` in the address). The
selected piece's controls and readouts are in the panel; the others keep sounding and keep their own settings. The audio
thread (`cpu/worklet.js`) mixes all voices, each at its level and pan as the drummer hears them, and the mix
gets a small room (Freeverb's combs and allpasses; the Room control), a DC blocker and a look-ahead limiter
(`dsp/`). Everything per sample after the simulations runs in WebAssembly: the CPU voices do their own pickup,
amp and rate conversion in their thread; the GPU voices send the page their raw samples and the audio thread
does it for them, so the page does no per-sample work.

- **Keys:** J kick, K snare, L hi-hat, ; crash, ' ride, U I O the toms, F the hi-hat foot; with shift,
  softer. They play their piece wherever it is (building it the first time), whatever control has focus.
- **Songs** (`app/player.js`): the page plays a score live on the kit, three of `examples/` or one you open (its
  format: [docs/headless.md](docs/headless.md)), and you can play along. The engine reads it as the native renderers do,
  mistakes included; each event goes to its voice about a tenth of a second early, with its time. What the song sets
  (the hi-hat's pedal, say) goes back when it is over.
- **Gestures** (`instruments/gestures.js`): what a performer does to an instrument, as against its controls:
  strike, press (the finger), for the hi-hat pedal and foot, and for the bass and guitar note and chord.
  An instrument lists the gestures it takes. Keys, the pointer, MIDI and the controls that are really gestures
  (the pedal slider, the foot button) all become timed gesture events for a piece, and a voice takes them through
  one method. The pieces' MIDI notes and controllers map to gestures (`kit.js`: the hi-hat's pedal note is the
  foot down and up, controller 4 its pedal).
- **Ramps** (`engine/params.js`): an instrument names the parameters that should glide (`ramps`: the drums'
  wave speed, the cymbals' stiffness). When a control moves while the instrument rings, they go from where they
  were to their new values over 30 ms, step by step: each batch's block carries a start value and a change per
  step, which the update adds up at its step. The ramp is laid out in samples, not batches, so the GPU and the
  CPU, batching differently, follow the same line (every batch starts on it). Strings will bend and slide this way.
- **One clock** (`app/clock.js`): every gesture (a key, a click, a MIDI note) is placed on the audio clock at its
  time plus one output delay that every voice keeps, whichever engine runs it, so a voice on the CPU and one on
  the GPU sound together. The delay is the GPU's look-ahead (40 ms, more after a dropout) while any voice runs
  there, else 15 ms (the CPU threads keep about 11 ms ahead). A new CPU thread holds timed strokes until its player
  first says where playback is.
- **Placement:** the engine switch is Auto, GPU or CPU. Auto (the default; `#engine=gpu` or `cpu` in the
  address picks another) puts each instrument where it runs best (`prefer` in its spec): the cymbals and hi-hat
  on the GPU, where they get big grids, the drums (snare, kick, toms, the shaped drum) on CPU threads, which play
  them at several times real time. With the whole kit ringing the two engines share the work. Auto keeps to the
  CPU's budget: a CPU-preferring instrument goes there only if the CPU voices (what they use, measured, or
  `cpuCost` in their specs until they have run) leave room for it within 70% of the threads the pool has, else to
  the GPU. From there a solver (`app/solver.js`) improves the whole kit a move at a time, at quiet moments: a
  finer grid, or the other engine, where it sounds nearer the offline render (`app/quality.js`, measured) for
  the least CPU, while there is room; overloaded for three seconds (the busiest thread above 90%, or all of them
  above 85%; the GPU's batches above 95% of their sound's time), it steps the busiest piece's grid down, moves it
  to the GPU, or lowers the simulation rate, and keeps it so until the engine choice changes (docs/native.md
  step 14).
- **MIDI:** Connect asks for Web MIDI and plays the kit from an electronic drum kit, by the General MIDI drum
  map: kick, snare and side stick and rim shot, the six tom notes (two to each tom), hi-hat closed, open and
  pedal, crash, china and splash, ride and bell. Controller 4 moves the hi-hat pedal. Each stroke is placed on the audio
  clock at its own time stamp plus the output delay, so a roll keeps its spacing. Inside an embedded page the browser may refuse MIDI; the downloaded page works.
- **Sleeping voices:** a voice that has been silent (below -100 dB) for half a second with nothing driving it
  (no hit under way, no finger, the hi-hat rod at rest) stops simulating until the next hit, finger, pedal or
  control change. A kit of mostly quiet instruments then costs little on either engine.
- **One GPU kernel for the kit** (`engine/wgsl-kit.js`): GPUs run separate dispatches one after another,
  even inside one pass (an RTX 2080 Ti played drum, cymbal and hi-hat together at 0.67× real time however
  they were submitted). So each instrument's kernel is rewritten into a function, `run_i`, and one entry point
  sends each workgroup to its instrument: every GPU voice runs in a single dispatch, side by side (1.30× real
  time on the same card), costing about its slowest instrument rather than the sum. The voices' arrays are
  regions of four shared buffers; adding or removing a voice recompiles the kit and copies the others' state
  across, so they keep ringing. A voice with nothing to do runs 0 steps. Two-plate voices go first, since their
  workgroups wait for each other and must run at the same time. The meter shows the whole kit's GPU time.
- **A pool of threads for the CPU voices** (`app/pool.js`, `cpu/voice-worker.js`): as many threads as the
  machine has cores to spare (less the page's and the audio thread's; at most twelve). Each CPU voice opens a slot
  in one: a thread of its own while there are threads to spare, then the one with the most room, so the kit's
  instruments use the CPU's cores side by side without more threads than cores. Each voice sends its samples
  over a MessagePort straight to a player in the worklet, which says after every block how far playback has got. The worker stays about
  11 ms ahead (more after a dropout, creeping back), and knows from that report which audio time each sample
  is for, so timed hits land on time. On a Ryzen 9 9900X (24 logical cores) drum, crash cymbal and hi-hat
  together go from 1.19× real time on one thread to 2.00× on a thread each (the slowest, the hi-hat, alone is
  2.39×; the dev build's benchmark). Where a frame refuses
  workers (or with `#threads=0`) the voices simulate in the audio thread as before. (One shared-memory mix
  worker instead was no faster and dropped out more, and needed a specially served page: docs/native.md step
  11.) Natively (`resonant render`, the Python module) a grid voice too slow for one thread's share also has
  its rows split across up to six threads on one die, with the same bytes (docs/native.md step 12): the 8 s
  groove renders in 1.01 s on all threads, against 1.50 s with a thread a voice (measured before the hi-hat
  was stiffened to its real pitches: it takes 2.1 times the work since, and the groove about 1.4 times the
  time, docs/headless.md "Speed").
- **Kick and toms in the kit's kernel:** the two-head modal kernel (`kick/wgsl.js`) is one of the kit's
  workgroups too: on the RTX 2080 Ti the whole kit, eight instruments (drum, cymbal, hi-hat, snare, kick and
  three toms), runs at about 1× real time with every one of them ringing at once, no slower than the four grid
  instruments alone. Each modal workgroup keeps its modes' coefficients and previous step in registers and the
  heads in workgroup memory; the air's coupling goes out in 32-entry chunks, a subgroup each. Alone, a kick
  runs at 1.5× real time on that card (a CPU core: 3.8×), a floor tom 1.55×, a 10" tom 1.9×. Its time goes on
  the seven workgroup barriers each sample needs, not on arithmetic.
- **Voices share a thread's WebAssembly:** each voice keeps its state in its own slot of the engine
  (`runtime/engine/engine.cpp`), so one instance per thread holds as many voices as the pool gives it.

## The snare

A 14" head with snare wires lying against it (`instruments/snare.js`), on both engines from the one update.
Each cell under the wires (the middle band of the head) carries a bit of wire: a light mass that the strainer
holds up against the head (a spring towards a rest just past the head) and that can push the head but never pull
it. A soft stroke moves the head less than that preload, and the wires ride along with it. A firm one throws the
head away faster than the wires can follow, and they slap back, over and over and out of step from cell to cell:
the buzz, louder and longer the harder the stroke, and longer with a loose strainer. Each cell's bit of wire
rings at its own frequency (spread over a factor of six), so the slaps land out of step and make a noise above
2 kHz rather than a thud on the head's tone; the head keeps its high partials longer than a tom's for them.
Snares off removes them.
The mic hears the head's velocity (a close mic), which carries the buzz. One head stands for both: on a real
snare the wires touch the bottom head, which the air in the shell drives from the struck one.

## The toms

The kick's two-head model at tom sizes (`instruments/tom.js`): 10, 12, 14 and 16 inch shells, single-ply
batters and thinner resonant heads, tuned by the size's range, and a drumstick for the beater (25 g, a stiff
wooden tip or a soft felt mallet).

- **Where the stick lands** (the kick's beater too): the page works out, for each stroke, how hard that spot
  pushes each batter mode (the mode's mean over the stick's tip, `strikeWeights` in `kick/model.js`), and the
  engine takes them at that stroke's sample. The drum is round, so only the distance from the centre changes the
  sound: a centre stroke sets only the rings going (the m = 0 modes), one off the centre the nodal-diameter
  modes too. The model keeps every mode a stroke anywhere could reach. The picture turns to the stroke.
- **The close mic** (the toms' default; or 1 m in front): Rayleigh's integral over the batter, without the
  travel time: the pressure is a weighted sum of the modes' accelerations, each weight the mode's shape seen
  from the mic. The far front mic hears only the heads' pumping (the m = 0 modes), so it can't tell where a
  stroke landed; the close one hears every mode. The weights are worked out once for the mic at angle 0; for a
  stroke at angle phi each is that times cos(m (psi - phi)). When they change, the mic's last readings are read
  again through the new weights, or its acceleration would jump.

## The bass

A 34-inch-scale electric bass (`src/strings`, `instruments/strings.js`): four roundwound strings, E A D G, as modes.
Each string is pinned at the bridge and at the fret that stops it: a stiff string (inharmonicity B 6e-5 on the
E to 2.2e-4 on the G, open), in two polarizations (vertical, towards the frets and the pickups, a little more
damped; horizontal, a hair higher, so the two beat slowly), losses s0 + s1 f + s2 f² per mode (s1 and s2 grow with
the strings' age; fitted to recorded strings), and Kirchhoff–Carrier tension modulation (a hard pluck starts a few cents sharp and settles).
About 540 modes in all, up to 5 kHz.

- **Hands:** a pluck pulls the string with a force that rises smoothly over a few milliseconds (a pick) to a
  dozen or so (a finger), spread over the fingertip's or pick's width, at an angle between the two
  polarizations, then lets go; while it holds the string it also damps it. Fretting stops the string at the
  fret: the string's tables (frequencies, losses, pickup weights) switch at that sample, its modes keeping
  their motion (a hammer-on). Lifting the finger damps the string (implicitly, so any rate is stable); the
  thumb style rests the palm on the strings.
- **Notes:** a note picks a string and fret near where the fretting hand already is (`bass.place`). Click a
  string at a fret (past the frets: the open string); keys Z X C V B N M , . / play E minor pentatonic over
  two octaves; MIDI notes on any channel but 10 (the drums').
- **Pickups and amp:** two magnetic pickups (neck at 20 cm, bridge at 9 cm from the bridge) read the strings'
  velocity over their poles, blended; then the pickups' resonance with the cable (the tone knob), a preamp
  that saturates smoothly, and a cabinet. The amp is C (`dsp/dsp.c`): in a CPU voice's thread, or the audio thread for the GPU.
- **Engines:** the `bass` assembly (`parts/strings.js`) on the CPU (about 20× real time in a thread) and on
  the GPU (in the kit's kernel). The host computes a string's tables for each fret in double precision and
  writes them to the engine's next arrays before the batch whose event switches to them.
- **Pitch in float32:** every mode advances as u' = 2u − u_prev − K1 u + K2 u_prev, K1 = 2 − 2R cos ωh and
  K2 = 1 − R² kept apart from the 2 and the 1: stored as A1 = 2 − K1 they lose the low modes' pitch to
  rounding (cents at 40 Hz). The C compiler is kept from folding it back (`pa_step`).

## The guitar

A 25.5-inch-scale electric guitar with two humbuckers (`instruments/strings.js`, the same `src/strings` as the
bass): six strings of a light set, three wound and three plain (the plain G is the stiffest), about 500 modes up
to 7 kHz. Each string's pickup signal is weighted by its steel (about its mass per length), so the thin plain
strings, which move fastest, don't drown the wound ones, as staggered poles balance a real guitar.

- **Chords:** the number row strums chords (at first 1–5 power chords E5 G5 A5 C5 D5, 6–0 open chords Em G C D Am), down
  from the low strings, or up with shift: string by string, 6 to 20 ms apart (closer the harder the strum), never
  quite evenly, each a little lighter than the one before. Strings outside the shape are damped by the fretting hand.
  Muted (S, `mute` in a score, `x` in a pattern), a strum is a scratch, on the strings of the chord before: a click
  of about 50 ms. A click on the picture plays one string at a fret; MIDI notes on channel 2 (several at once land on
  different strings).
- **More chords on the keys** (`app/chords.js`): the guitar's "Chords on keys 1 to 0" control swaps the number row for funk's (Am7 A7
  D9 E9 A9, then Am F C G Em on the four thin strings, frets 7 to 12), and "Up the neck" moves either ten up to 10 frets
  higher, as behind a capo.
- **Overtones:** they fade by their number, at the same rate on every string (measured on two guitars), so the thin
  strings stay bright. Each fades fast, then lingers, as theirs do: the up-and-down swing, which the pickups hear best,
  gives its energy to the bridge 2.5 times faster than the swing along the body, which they hear a little. The pick pushes mostly along the body: an ordinary note clears the frets, one dug in growls on them.
- **The bridge** gives a little (1 µm a newton), so the strings ring each other: a note stopped leaves the open strings
  it shares overtones with sounding, 30 to 45 dB down. (How much is judged, not measured.)
- **Palm mute:** a damping on every played string while it rings, from open to chugging.
- **Amp:** the pickups' resonance; a high-passed, mid-pushed input (as a drive pedal tightens one); two gain
  stages, soft then harder and a little lopsided, at twice the sample rate so their harmonics don't fold back;
  bass, mid and treble; a 4×12 cabinet (the speakers' low resonance, their presence peak, a steep roll-off).
  Gain goes evenly from clean (0) through a light crunch (0.25, the default) to high gain, the level kept about even.
- **Techniques** (both instruments):
  - *Bends and vibrato:* extra tension on a string, through the same term tension modulation uses (every
    mode's ω² rises by ΔT k²/μ: a whole-step bend lands within a cent), gliding over ~40 ms; vibrato from one
    oscillator in the kernel (5.5 Hz). Drag across a held string (half a row: two semitones), hold ↑ (a whole
    step) or ↓ (vibrato), or the MIDI pitch and mod wheels.
  - *Slides:* the fretting finger moves a fret at a time (the pitch steps, as on frets), the string's motion
    kept. Drag along a held string, or play legato with Legato set to Slide.
  - *Hammer-ons and pull-offs:* a note while another rings on its string moves the finger without a pluck (a
    pull-off plucks a little as the finger leaves); letting the new note go goes back to the one still held.
  - *Fret buzz:* the next two frets towards the bridge sit under the string by the action (set at the 12th
    fret; the saddle twice that; a little neck relief). A one-sided penalty on the overlap, solved implicitly
    for both frets together, so it is stable however stiff: a hard pluck, a low action or a slap rattles.
  - *Slap and pop* (the bass's "Slap and pop" style): the thumb strikes the low strings down onto the frets
    over the end of the neck; a finger snaps the high strings up and lets them hit the frets.
- A strum is up to eighteen events (a damp, a fret and a pluck per string): a batch takes up to 16, and the
  engines split the rest at the sample they fall on.

## The kick drum

A 22 × 16 inch kick: two Mylar heads, the air in the shell, an optional port in
the front head, the room, and a beater on a pedal (`src/kick`, `instruments/kick.js`).

- **Heads** are the exact modes of a circular membrane fixed at the rim (Bessel
  functions), up to 5 kHz on the batter and 1.5 kHz on the front head. Only the
  cos(mθ) half is needed: the beater and port lie on one axis and nothing else
  breaks the symmetry. The batter modes the beater barely reaches are left out
  (at most 1,200 modes in all).
- **Air in the shell** is the cylinder's pressure modes up to 1.2 kHz, including
  the uniform one (the air spring between the heads), coupled to both heads
  through closed-form overlap integrals in a symmetric form. This gives the
  kick's two families: the **boom**, both heads moving the same way (little air
  compressed), and the **punch**, ~120–220 Hz, where both push into the shell
  together against the air spring. The page shows both frequencies.
- **Port**: the air plug in the hole is a piston with the plug's inertance.
- **Room**: passive networks on each head's volume velocity give radiation
  loading and damping: the compressing modes radiate well and die in tens of
  milliseconds; the boom radiates as a dipole, weakly, and lasts. Without this
  the model rang at ~190 Hz. The front mic is the far field of both heads
  (the batter delayed by the shell); the inside mic is the pressure in the shell,
  and the batter itself at 5 cm (Rayleigh's integral, as the toms' close mic): the beater's click.
- **Radiation off the axis**: the modes with nodal diameters move no net air, so the room's networks miss them; they lose
  up to 9 per second (the toms 14) once the head is no longer small beside the wavelength, as recorded toms do.
- **Pitch glide**: each head's tension rises with its stretch
  (Kirchhoff–Carrier), entered by a scalar auxiliary variable so the energy can
  only fall; a hard stroke starts up to a few semitones sharp.
- **Beater**: a nonlinear felt or plastic contact (Hunt–Crossley) on a 60 g
  beater, solved implicitly each step. A new stroke starts from the head's surface wherever its ringing has it. The finger buries the beater: the foot
  keeps it on the head and the leg soaks up the motion.
- **Scheme**: one explicit step per sample; each head mode has its exact
  frequency and decay; the air modes take the plain central-difference stiffness,
  which keeps the coupled quadratic form non-negative (the exact-frequency
  version made a port or a slack head grow).
- **Cost**: ~4× real time on one CPU core at the slackest tuning (its own worker thread), 1.5× on the GPU
  alone (part of the kit's kernel there, see above). On the GPU the inside mic matches the CPU to 0.2% of the
  peak; the front mic, a second difference of sums over every mode, to a float32 noise floor about 30 dB down.
- **Checked against** a NumPy prototype (same coupled frequencies to 0.15 Hz;
  the WebAssembly engine's output correlates 0.97 with the prototype's for the
  first 50 ms) and, qualitatively, published bass drum measurements (Fletcher &
  Bassett 1978: mode pairs from the coupled heads, a pitch glide of up to ~10%
  on hard strokes, fast-decaying upper partials).

## What the tests establish

- **Physics:** the CPU engine reproduces an independent NumPy implementation of
  the membrane and plate equations (stored golden recordings) to 10⁻⁴ of peak;
  the chaotic crash scenario to 10⁻³.
- **Backends agree:** in headless WebGPU (Dawn, under Node), the GPU kernel matches the CPU engine
  for three drum shapes and the cymbal with and without the crash, with hits and
  the finger active — to 10⁻⁴ of peak for linear cases; chaotic cases tightly
  for the first 40 samples and to 10⁻² over 120. The crash cases also run with
  subgroup operations switched off (the path for GPUs and browsers without them).
- **Stability:** hard rolls at maximum stiffness, zero damping and maximum wash
  fade away afterwards (this test found a lock-up in an earlier crash model, and
  turning the wash up mid-ring once locked the plate before the SAV guards).
- **Modes:** the symmetry-split solve gives the same spectrum as a full solve;
  the modal engine matches the explicit cymbal without wash; handovers both ways
  are seamless; after a crash the hand-back level is within 1.5 dB of the grid
  alone; a state handed from modes into the GPU grid matches the CPU grid; on
  both backends the page switches to the grid for a crash and back afterwards.
- **Simulation rate:** the resampler keeps a tone's pitch and level; the drum
  and the cymbal have the same strongest partial (within 2%), loudness and decay
  at 40 kHz as at 48 kHz; changing the cymbal's step count mid-ring makes no click.
- **Hi-hat:** the GPU kernel matches the CPU engine open, closed, through a
  chick and with the crash on; open, the bottom cymbal stays still (only the
  air couples them); open rings longer than half-open or closed; the foot
  makes a chick and the cymbals never overlap more than 0.35 mm; stable at
  every corner of thickness, wash and damping with slams and clamped crashes;
  the GPU schedule skips the exchange only while the cymbals are apart and the
  crash only once open and quiet; plays on the page on both engines with the
  pedal and foot.
- **Kick:** Bessel functions and zeros; coupled frequencies equal to the NumPy
  prototype's; stable and decaying at every corner of the controls; a harder
  stroke starts sharp and glides to the same boom; same boom and level at
  40 and 48 kHz; a buried stroke mutes the boom; model changes mid-ring keep the
  sound; faster than real time; plays on the page with every control.
- **Page:** switching engine, instrument, shape, grid size, simulation rate and
  (through thickness) the step count works without errors; the production build
  contains no benchmark.

## Known limits

- One GPU workgroup holds the grid, so GPU grids are at most 64×64 (32 KB of
  workgroup memory), and one GPU compute unit does all the work: other GPU jobs
  (training) compete with it. The load meter says when that is happening.
- The CPU cymbals run in real time only on small grids, and a smaller grid is a
  smaller, stiffer plate with fewer, higher partials: on 32 the hi-hat loses its
  tones under 1 kHz. Auto's solver chooses each piece's backend and grid size for
  the whole kit, by what each choice sounds like (measured against the offline
  renders) and the room the CPU and GPU have, and steps sizes, backends and then
  the simulation rate down when overloaded (docs/native.md step 14). Even the
  CPU's finest hi-hat (48) is 35 dB short of the offline renders' grid in the
  octave under 700 Hz, where a real hat's lowest tones are.
- The cymbal is a flat plate held at its edge, and its crash is a local
  stretching model, not full von Kármán plate theory (that variant exists but is
  too slow for real time). On the CPU the crash runs at about 1.5× real time at
  28×28 (the hi-hat at 32×32 was about 1.7×, in Chrome on a desktop core,
  before it was stiffened to its real pitches; it takes 2.1 times the work since,
  more than one core has for it there).
- The crash runs at about 1.6× real time on an RTX 2080 Ti with the GPU to itself;
  heavy other GPU work (training) can push it under.
- The engine skeleton (hits, finger, mic, energy) exists in two hand-written
  forms, WGSL (`engine/wgsl.js`) and C (`engine/c.js`); the browser tests keep
  them in agreement.
- Nothing above half the simulation rate is heard (16 kHz at 32 kHz).
- The hi-hat's cymbals are flat plates (no bell, no cone), so only the outer
  rim band ever meets, and what stops the rest of the face when they are shut is
  one loss, the same everywhere. No friction along the surfaces. The CPU runs it at
  32×32 (the GPU at 88×88), and there is no modal hand-off: contact is always
  possible.
- The kick's click above ~2 kHz is weak: the felt stays on the head 10–15 ms and
  the head's high modes radiate poorly. The beater's own sound and the shell's
  vibration are not modelled. Exterior air loading is only the room networks,
  not a full radiation solution, and the heads are perfectly flexible.
- The whole kit is about at real time on either engine when everything rings at once (crash, ride, hi-hat,
  snare, toms and kick together): on the GPU the kit's kernel is as slow as its slowest instrument (the
  cymbals and hi-hat); on the CPU a thread each still contends for memory. Sleeping voices make ordinary
  playing much cheaper.
- The snare has one head with the wires against it (no air-coupled bottom head); the wires are lumped per
  cell, with no tension along them.
- The kick and toms keep only the modes symmetric about the latest stroke's direction: a stroke at a new angle
  turns the whole head's motion to it (and the close mic with it), so two strokes at different angles don't
  ring side by side as they would on a real head. Only the close mic and the picture show the angle.
- Tested in Chromium. Safari and Firefox are untested.

## License

MIT: see [LICENSE](LICENSE). The recordings the kit was tuned against are not part of this repository; their
measured numbers are, with their sources credited in `docs/headless.md`.
