# Development

Building, testing, and where things are. How the parts fit together, and where to add an instrument, is in
[architecture.md](architecture.md); how the instruments work, in [instruments.md](instruments.md).

## Build and test

Requirements: Node 20+, [emsdk](https://emscripten.org/docs/getting_started/downloads.html) (Emscripten, with
`$EMSDK` set) for the engine's WebAssembly, CMake and Ninja, and [uv](https://docs.astral.sh/uv/) for the Python
tests (it installs NumPy, pytest, Playwright and nanobind, for the Python module, from `pyproject.toml`). On
Windows without admin rights: Node through fnm, and llvm-mingw for the native build ("The toolchain", below).

```sh
npm install
uv run playwright install chromium   # once
npm run build        # dist/resonant.html (production), dist/resonant-dev.html (+ benchmark)
npm test             # everything: the linters, the builds, and the Node, native and browser suites
npm run lint         # oxlint (JavaScript) and ruff (Python): mistakes, not style
npm run test:browser # the page on both engines (pytest + headless Chromium)
npm run runtime      # the C++ engine both ways: build-wasm (the engine's tests) and build-native
npm run test:runtime # the engine against frozen outputs, its GPU against its CPU (node)
npm run test:native  # the native build, its threads, the Python module and the command (pytest)
npm run test:node    # test:unit and test:runtime together, the longest files first, and what each took
npm run golden       # regenerate test/golden/ from the NumPy reference
npm run golden:spectra  # regenerate test/spectra/golden.json (the modal instruments' fingerprints)
```

`node build/runtime.js address && uv run python test/sanitize.py address` renders songs, odd grid sizes and broken
files with clang's address and undefined-behaviour sanitizers in the engine; `thread` in place of `address` looks for data
races (not on Windows). The CPU engine only: neither has the GPU in it.

CI (`.github/workflows/ci.yml`, on Linux) builds all of it and runs the linters, the sanitizers and every suite on each pull request and each
push to `main`, each suite in parts on machines side by side (below); a push to `main` also keeps the built page
(`resonant.html`, `resonant-dev.html`) as an artifact of the run, for 90 days. There is no GPU there: the native GPU
tests skip, and the page's run on software WebGPU.

### The toolchain

- **The native build** uses LLVM's clang: on Windows [llvm-mingw](https://github.com/mstorsjo/llvm-mingw), unpacked in
  `%LOCALAPPDATA%\Programs`, with no Visual Studio; elsewhere the `clang` on PATH, or `$NATIVE_CC` and `$NATIVE_CXX`.
- **WebAssembly**, kernels included, is built by emsdk. On Windows without a `python` on PATH, install it with
  `uv run --no-project python emsdk.py install latest`. `build/runtime.js` finds emsdk's own Python through `$EMSDK`, and
  `test/unit/codegen.test.js` its clang (llvm-mingw's, also on PATH, has no WebAssembly target).
- **WebGPU** is Dawn, fetched by `build/dawn.js` into `.deps/` and pinned by hash: natively a prebuilt library, in the page's build
  Dawn's `emdawnwebgpu` port. Node's tests use the `webgpu` package.
- **Python** goes through uv, with nanobind and scikit-build-core.

### How long the tests take

Nearly all of it is sound being made. So:

- **A native test makes its sounds on one core each,** and many tests run at once. The engine gives the same bits on any
  number of threads (`test_threads.py`), and its waiting threads spin, so more of them than cores is far slower.
  `test/native/together.py` has what a test needs: `rendered(session)` for a sound, `together(f, jobs)` for several at
  once, `once(f)` for one that several tests listen to. A file marked `side_by_side` starts all its tests together; a
  test that times something is marked `alone`, and has the machine to itself.
- **A Node test makes its sounds in worker threads:** `elsewhere(url, name, ...args)` (`test/runtime/elsewhere.js`).
- **Make only as much sound as the check listens to.**

`RESONANT_TEST_CORES=12` leaves the rest of the machine to others.

| | Before issue 85 | December 2026 |
|---|---|---|
| Everything on GitHub, side by side | 39 min | 6.5 min |
| Native suite, Ryzen 9900X | 17 min | 7.4 min |
| Node's tests, there | | 2.1 min |
| Browser suite, there | 8.3 min | 5.3 min |

The longest single sounds set the floor: Node's `references.test.js` renders 8 s of the groove on one thread, two
minutes there and four on GitHub.

On GitHub each suite is split into parts: `pytest --part 2/10 test/native`, `node test/node.js --part 2/5`. Together the
parts are every test, each once, a new one too. They are balanced by what each test took there
(`test/native/times.json` in core-seconds, `test/browser/times.json`, and `SECONDS` in `test/node.js`), and a run warns
of a test that took over twice that and 20 s. When the times have changed for a reason, take them from a run:

```sh
gh run download <run> --repo dyf/resonant --pattern "times-*" --dir times
uv run python test/times.py times
```

The native renderer alone, and the Python package in an environment of its own (not the tests' `.venv`, which
imports the build in `build-native/python`):

```sh
npm run build && node build/runtime.js native
build-native/resonant-render examples/groove.json groove.wav --stems stems --backend gpu
uv venv ../resonant-env && uv pip install --python ../resonant-env ./python
```

`dist/resonant-dev.html#bench` benchmarks every kind of instrument but the piano (`docs/instruments.md` has its speed) on the CPU, and the
grid instruments on the GPU too.

## Releasing

`.github/workflows/release.yml` makes the wheels (with cibuildwheel, set up in `python/pyproject.toml`), installs each
on a machine that built nothing and runs `test/wheel.py` there. It runs on a pull request that touches how the wheels
are made, and by hand. To release:

1. Set the version in `python/resonant/__init__.py` (and `package.json`), write `docs/releases/v<version>.md`, and
   merge that into `main`.
2. Tag that commit and push the tag: `git tag v<version> && git push origin v<version>`.
3. The workflow drafts the release on GitHub, with the page, the wheels and those notes. Check it and publish it.

## Layout

```
src/
  lang/lang.js          the instrument language: tokenizer, parser + checker, WGSL/C emitters
  lang/program.js       programs: an instrument made of modes, its whole step written as one piece (drums, strings,
                        piano), compiled to C; its events; its block
  lang/neutral.js       the language they are written in: parsed, its names and types checked (an error says which
                        program and line), with loops whose turns run side by side
  instruments/          one file per instrument, plus shapes.js, controls.js and index.js
  engine/
    grid.js             masks, per-cell fields, inside-cell lists, draw mask
    params.js           the parameter block shared by both backends; hits, finger, output stage
    wgsl.js             GPU kernel generators: plain, and with a plate coupling (one workgroup)
    wgsl-split.js       GPU kernel for two plates in contact (the hi-hat)
    wgsl-kit.js         one GPU kernel for every GPU voice: the instruments' kernels side by side
    wgsl-tokens.js      WGSL as tokens and top-level declarations, for that rewrite
    wgsl-common.js      WGSL pieces all three kernels share (parameters, bindings, sums)
    laws.js             laws: physics both backends work out alike, written once and put into the C and the WGSL (the rod,
                        a push, the finger; coupling.js, stick.js, air.js and contact.js hold their own)
    coupling.js         the cymbals' crash: a plate stretches as it bends
    shell.js            a dished plate's stiffness (the crash, ride and hi-hat)
    stick.js            a wooden stick, and a microphone in the air (the crash, ride and hi-hat)
    air.js              the air between two plates that face each other (the hi-hat)
    contact.js          the contact force between facing cells (the hi-hat)
    c.js                C generator (compiled into the engine by the build)
    host.js             the engine's WebAssembly in a thread of the page: load it, move bytes in and out
  core/                 kit.js (the kit's pieces), wav.js (WAV files)
  cpu/
    worklet.js          AudioWorklet: the engine's mix as the page's sound
    voice-worker.js     a worker thread for CPU voices (a slot each, in the engine), sending their samples straight to the worklet
  dsp/                  dsp.c: the signal processing after the simulation, per sample (pickups, the string
                        amps, the sample-rate converter, the limiter, the master bus: room, DC blocker,
                        gain), built into the engine with the kernels
  drums/step.js         the step of the kick, the toms and the snare, a program; wires.js (the snare's wires, in C)
  strings/step.js       the step of the bass and the guitar, a program; necks.js (their scales, frets, strings and
                        pickups, for the page and the kernels)
  piano/step.js         the piano's step, a program
  app/                  the page, the engine's realtime driver: engine.js (the band: the engine's session
                        and voices, as the page sees them), main.js (controls, input, the picture, Auto),
                        solver.js and quality.js (Auto's choices of engine and grid size, and what each sounds like),
                        clock.js (one output delay; where a voice runs), chords.js (the guitar's keys), player.js and songs.js (songs), audio.js, pool.js and thread.js
                        (worker threads), midi.js, draw.js, kit-view.js (the whole kit's layout), meter.js,
                        keyboard.js (the piano's keys), bench.js (dev build only), ui.html
                        (markup and styles)
runtime/                the engine, in C++: src/ (the grid core, the drums' and strings' models, the piano
                        (piano.cpp, its strings' measured pitches piano_wires.inc), DSP, voices, session, mixer, GPU host), engine/ (the page's two modules), tools/
                        (resonant-render), python/ (the Python module's C++), test/ (the test build's API,
                        the crew's test)
python/                 the Python package: resonant.Session and the resonant command (docs/headless.md); songs.py
                        makes songs from a seed out of those in library/ (docs/songs.md)
docs/                   notation.md (the music notation), songs.md (songs from a seed), headless.md (scores, the command, Python), instruments.md (the physics),
                        architecture.md (how the parts fit, adding an instrument), fitting.md (fitting to recordings),
                        development.md (this); history/: the plans the engine was built from, as a record
examples/               scores to render; passages/: short pieces in the notation, in different styles
fit/                    fitting instruments to recordings (docs/fitting.md); keys.py, piano.py and piano_wires.py: the piano
build/build.js          generate C; build the engine (runtime.js: Emscripten, and natively); esbuild bundles;
                        inline into one HTML
test/
  unit/                 node --test: language, grids and parameter layout, code generation, the engine
                        against golden recordings, stability, finger muting, the instruments' behaviour
  runtime/              node --test: the engine's parts against their frozen outputs (fixtures/),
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

## What the tests establish

- **Physics:** the CPU engine reproduces an independent NumPy implementation of
  the membrane and of the cymbal, with its stick and microphone (stored golden
  recordings), to 10⁻⁴ of peak; the chaotic crash scenario to 10⁻³.
- **Backends agree:** in headless WebGPU (Dawn, under Node), the GPU kernel matches the CPU engine
  for three drum shapes and the cymbal with and without the crash, with hits and
  the finger active — to 10⁻⁴ of peak for linear cases; chaotic cases tightly
  for the first 40 samples and to 10⁻² over 120. The crash cases also run with
  subgroup operations switched off (the path for GPUs and browsers without them).
- **Stability:** hard rolls at maximum stiffness, zero damping and maximum wash
  fade away afterwards (this test found a lock-up in an earlier crash model, and
  turning the wash up mid-ring once locked the plate before the SAV guards).
- **The eigensolver** (the two-head drums' model) solves random matrices.
- **The drums' and strings' models** are, to the bit, what they were when frozen (`test/fixtures`), over their controls. A change
  meant to alter one records them again: `RESONANT_RECORD=1 node --test test/runtime/kick.test.js`, then read the diff.
- **Simulation rate:** the resampler keeps a tone's pitch and level; the drum
  and the cymbal have the same strongest partial (within 2%), loudness and decay
  at 40 kHz as at 48 kHz; changing the cymbal's step count mid-ring makes no click.
- **Hi-hat:** the GPU kernel matches the CPU engine open, closed, through a
  chick and with the crash on; open, only the air reaches the bottom cymbal;
  open rings longer than half-open or closed; the foot makes a chick; stable
  at every corner of thickness, wash and damping with slams and clamped
  crashes; plays on the page on both engines with the pedal and foot.
- **Kick:** Bessel functions and zeros; coupled frequencies equal to the NumPy
  prototype's; stable and decaying at every corner of the controls; a harder
  stroke starts sharp and glides to the same boom; same boom and level at
  40 and 48 kHz; a buried stroke mutes the boom; model changes mid-ring keep the
  sound; faster than real time; plays on the page with every control.
- **Page:** switching engine, instrument, shape, grid size, simulation rate and
  (through thickness) the step count works without errors; the production build
  contains no benchmark.
