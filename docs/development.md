# Development

Building, testing, and where things are. How the instruments work is in [instruments.md](instruments.md);
the plans the engine was built from, step by step, are [native.md](native.md) and
[band-engine.md](band-engine.md).

## Build and test

Requirements: Node 20+, [emsdk](https://emscripten.org/docs/getting_started/downloads.html) (Emscripten, with
`$EMSDK` set) for the engine's WebAssembly, CMake and Ninja, and [uv](https://docs.astral.sh/uv/) for the Python
tests (it installs NumPy, pytest, Playwright and nanobind, for the Python module, from `pyproject.toml`). On
Windows without admin rights: Node through fnm, and llvm-mingw for the native build ([native.md](native.md), Toolchain).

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

The native renderer alone, and the Python package in an environment of its own (not the tests' `.venv`, which
imports the build in `build-native/python`):

```sh
npm run build && node build/runtime.js native
build-native/resonant-render examples/groove.json groove.wav --stems stems --backend gpu
uv venv ../resonant-env && uv pip install --python ../resonant-env ./python
```

`dist/resonant-dev.html#bench` benchmarks every instrument on both engines.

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
docs/                   headless.md (scores, the command, Python), instruments.md (the physics),
                        development.md (this), native.md and band-engine.md (the plans, as a record)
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
