# Drumkit

A real-time physical drum and cymbal simulator that runs in the browser. Every
sound is the instrument's surface itself, simulated at audio rate and picked up
by a virtual microphone. Each instrument's physics is written **once**, in a
small checked language, and compiled to two backends:

- **GPU** — WebGPU compute. The whole grid lives in one workgroup's memory; one
  dispatch per animation frame runs every step for that frame's audio.
- **CPU** — C compiled to WebAssembly, running inside the AudioWorklet, so hits
  land on the exact sample and other GPU work (a training job) can't cause dropouts.

The page lets you switch engine, instrument, drum shape and grid size while it
plays, and shows a load meter for whichever engine is running.

## Build and test

Requirements: Node 20+, clang 18+ with the `wasm32` target and `wasm-ld`,
Python 3 with NumPy, pytest and Playwright (Chromium).

```sh
npm install
npm run build        # dist/drumkit.html (production), dist/drumkit-dev.html (+ benchmark)
npm test             # build, unit tests (node), browser tests (pytest + headless Chromium)
npm run golden       # regenerate test/golden/ from the NumPy reference
```

`dist/drumkit.html` is a single self-contained file. WebGPU only works on secure
pages, so serve it (for example `python3 -m http.server`) and open it from
`localhost` rather than as a file. Open `dist/drumkit-dev.html#bench` to
benchmark every instrument on both engines.

## Layout

```
src/
  lang/lang.js          the instrument language: tokenizer, parser + checker, WGSL/C emitters
  instruments/          one file per instrument, plus shapes.js and index.js
  engine/
    grid.js             masks, per-cell fields, inside-cell lists, draw mask
    params.js           the parameter block shared by both backends; hits, finger, output stage
    wgsl.js             GPU kernel generator
    c.js                C generator (compiled to WebAssembly by the build)
  cpu/
    core.js             drives one instrument's WebAssembly functions
    worklet.js          AudioWorklet: plays GPU samples or runs the CPU engine
  app/                  page: main.js (state and wiring), gpu.js, audio.js, draw.js, meter.js,
                        bench.js (dev build only), ui.html (markup and styles)
build/build.js          generate C → clang → WebAssembly; esbuild bundles; inline into one HTML
test/
  unit/                 node --test: language, grids and parameter layout, code generation,
                        CPU engine vs golden recordings, stability, finger muting
  browser/              pytest + Playwright: GPU vs CPU equivalence, page smoke test, benchmark
  reference/            independent NumPy implementation of the physics; golden generator
  golden/               recorded reference outputs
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

### Adding an instrument

Create `src/instruments/<name>.js` exporting a spec like `drum.js` or
`cymbal.js` — grid sizes per backend, steps per sample, parameters, fields,
carries, mask, `setParams`, hit and finger settings, and the `update` — and add
it to `src/instruments/index.js`. The build generates both backends; the unit
tests check that it parses, generates and compiles; add a scenario to
`test/reference/make_golden.py` (and the matching equations to `reference.py`)
for a reference check, and to `test/browser/test_gpu_matches_cpu.py` for GPU/CPU
equivalence.

## What the tests establish

- **Physics:** the CPU engine reproduces an independent NumPy implementation of
  the membrane and plate equations (stored golden recordings) to 10⁻⁴ of peak;
  the chaotic crash scenario to 10⁻³.
- **Backends agree:** in headless WebGPU, the GPU kernel matches the CPU engine
  for three drum shapes and the cymbal with and without the crash, with hits and
  the finger active — to 10⁻⁴ of peak for linear cases; chaotic cases tightly
  for the first 40 samples and to 10⁻² over 120.
- **Stability:** hard rolls at maximum thickness, zero damping and maximum wash
  fade away afterwards (this test found a lock-up, fixed by amplitude-dependent
  damping in the cymbal).
- **Page:** switching engine, instrument, shape and grid size works without
  errors; the production build contains no benchmark.

## Known limits

- One GPU workgroup holds the grid, so GPU grids are at most 64×64 (32 KB of
  workgroup memory), and one GPU compute unit does all the work: other GPU jobs
  (training) compete with it. The load meter says when that is happening.
- The CPU cymbal runs in real time only on small grids (about 28×28 on a
  typical desktop core), so it has fewer, higher partials than the GPU one.
- The cymbal is a flat plate held at its edge, and its crash nonlinearity is a
  simplified local model, not full von Kármán plate theory.
- The engine skeleton (hits, finger, mic, energy) exists in two hand-written
  forms, WGSL (`engine/wgsl.js`) and C (`engine/c.js`); the browser tests keep
  them in agreement.
- Tested in Chromium. Safari and Firefox are untested.
