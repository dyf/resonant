# A native build

*The plan the C++ engine was built from, kept as a record of its steps: what each changed, how it was checked,
and what it measured then. The code refers to its steps by number. Many files it names are gone: the JavaScript engine it replaced
(`src/core`, `src/cpu`, `src/dsp/dsp.js`, ...), and the grid instruments' modes and von Kármán stress modes (module 5),
which no instrument used once the cymbals were rebuilt, and the drums' and strings' models (`src/modal/eigh.js`, `src/kick/model.js`,
`src/strings/model.js`), which were kept beside the C++ as its check until their outputs were frozen, and the drums' and
strings' GPU kernels (module 10: `gpu_layout.cpp`, `src/kick/wgsl.js`, `src/strings/wgsl.js`), which a CPU thread outran. For the engine as it is, see `docs/instruments.md` and
`docs/development.md`.*

Resonant is a simulator. Its main home should be a native library, with threads, the machine's own vector
units and a Python module on top. The browser stays a first-class way to run it, in real time with the picture
and the controls. This plan says how one engine serves both: what moves, what stays, in what order, and how
each step is checked.

## Where things stood

Before the port, the engine was in three kinds of code (counts are lines):

| kind | where | size | runs |
|---|---|---|---|
| **the compiler**: the instrument language, assemblies, the C and WGSL emitters | `src/lang`, `src/engine/{c,wgsl*,contact}.js`, `src/parts/{assembly,components}.js` | ~2,000 | at build time |
| **the kernels**: per-step physics, modal banks, assemblies, pickups, amps, resampler, limiter, bus | generated `dist/kit.c` + `src/dsp/dsp.c`; generated WGSL | ~105 KB of C | per sample, in WebAssembly or on the GPU |
| **the runtime**: everything that drives the kernels | `src/core`, `src/cpu`, `src/modal`, `src/kick`, `src/strings`, `src/dsp/dsp.js`, the runtime half of `src/engine` and `src/instruments` | ~4,500 | in JavaScript, at control rate |

The kernels are already C, so they compile natively as they are. The runtime is the problem. It is not just
glue. It builds the grids, packs the parameters, ramps them, decides between grid and modes and hands state
across, solves for mode shapes (`eigh`), designs the kick's and the strings' models and the amps' filters,
schedules events at their samples, and holds the voices, the session and the mix. A native build that leaves
this in JavaScript still needs a JavaScript engine to run. A second copy of it in another language would drift
from the first.

Since step 4 the runtime is C++ only (`runtime/`: about 9,600 lines then, 12,900 now), and the page, Node and native builds all
run it. The JavaScript runtime is deleted (about 3,300 lines). What stays in JavaScript is the compiler and
what it needs at build time (the instruments, the kick's and strings' models, the modal solver), the page (`src/app`) and the thin hosts that load the engine into the audio worklet and the workers.

## The design

**One runtime, written once in C++, compiled two ways.** Natively (clang), it becomes a library with a C
ABI, a Python module and a command-line renderer. With Emscripten, it becomes the WebAssembly the page loads.
The JavaScript runtime is retired, not kept alongside.

```
  build time (Node, as now)       instrument specs ──> compiler ──> kit.c, kit.wgsl, kit.json
                                                                       │
  engine (C++)                    kernels (kit.c, dsp.c) + runtime (voices, modes, models, session, mix)
                                     │                                 │
                     ┌───────────────┴──────────┐            ┌─────────┴───────────┐
  native             │ libresonant  (threads,   │   browser  │ resonant.wasm       │
                     │ Dawn, AVX)               │            │ (Emscripten)        │
                     ├──────────────────────────┤            ├─────────────────────┤
  drivers            │ Python module, CLI       │            │ page, worklet,      │
                     │                          │            │ workers (JS glue)   │
                     └──────────────────────────┘            └─────────────────────┘
```

What decides it:

- **The compiler stays in JavaScript.** It runs at build time and its output is C, WGSL and data. It needs
  Node to build, not to run. Its output gets a third file, `kit.json`: each instrument's parameter layout,
  controls, gestures and grid settings, the data the runtime reads that today comes from importing
  `src/instruments`. Release builds ship the generated files, so the native library builds without Node.
- **The engine's interface is messages.** This is already how a voice's two halves talk
  (`docs/headless.md`). The engine takes commands in (strike, set, place a voice, render n samples) and gives
  audio and observations out. Natively, the commands cross between threads through queues. In the browser,
  they cross as `postMessage` between the page, the worklet and the voice workers, each running its own copy
  of the engine's WebAssembly. That is the arrangement the page has today. The browser build has **no wasm
  threads**: those need `SharedArrayBuffer`, so the page would have to be served with COOP/COEP headers, and
  it could no longer be a single file opened from disk.
- **The GPU host is written against `webgpu.h`**, the C API that Dawn implements natively and Emscripten
  implements over the browser's WebGPU. The same WGSL runs on both, compiled by the same compiler (Tint) as
  in Chrome, so a shader that works in the page works natively. Read-back is asynchronous on both: the host
  is written with callbacks, as `gpu.js` is with promises, not with blocking waits (which would need Asyncify
  in the browser).
- **Voices are independent between events.** Within one chunk, a voice depends only on its own state and
  the events already sent to it. The native driver runs voices on a thread pool and waits at the end of each
  chunk, then mixes in a fixed order. The output is the same whatever the thread count or timing.

### Why C++

- The kernels are C. C++ links them with no boundary in between.
- Dawn is C++, and `webgpu.h` is a C API, the same one for native and the browser.
- Emscripten builds the browser half from the same sources, with its WebGPU port and its AudioWorklet
  support.
- nanobind gives a small, fast Python module.

Rust was the alternative: wgpu, PyO3 and cargo are pleasant to use. Against it:

- It would put a foreign-function boundary between the runtime and every kernel.
- C and Rust together on `wasm32-unknown-unknown` are still delicate.
- wgpu compiles WGSL with naga, not Tint, so it could accept or reject shaders differently from the browser.

## The kernels: what has to change

The generated C is nearly portable already. Four things tie it to WebAssembly:

1. **One instance per module.** *(Done, step 1.)* A grid instrument's state was static (`drum_A`, `drum_Q`,
   ...), so the page gave every voice its own WebAssembly instance. Now the emitter writes a state struct per
   instrument, and every exported function takes a pointer to one: two snares are two structs, in one module
   or one process. Inside, the arrays are `restrict` parameters of an inner function. The compiler mostly
   ignores `restrict` on local pointers, and with only those, the kernels ran ~20% slower. With the
   parameters they run as fast as the static arrays did, within the few percent the order of measuring
   makes.
2. **The heap.** *(Done.)* The page's JavaScript reserved WebAssembly memory with `md_heap` and handed out
   regions 64 bytes aligned (the state arrays are declared so, for AVX-512) from `src/engine/heap.js`. Since
   step 4 the engine allocates for itself, in WebAssembly as natively, and both are gone.
3. **Subnormals.** The kernels flush values near zero by hand, because WebAssembly can't flush them itself.
   Natively `kit_ftz()` (flush-to-zero and denormals-are-zero; native builds only) is there for the
   benchmark. The renderer and its threads (step 6) don't call it: every thread runs with the same default
   flags, and the manual flush keeps both builds the same.
4. **Vector width.** *(Done, step 2.)* `-msimd128` becomes `-march=x86-64-v3` (AVX2 and FMA) natively. One
   change was needed: grid indices were 32-bit `unsigned`, which is pointer-wide in wasm32 but not on x86-64,
   where the vectoriser has to prove that sums like `k - 1u` never wrap, and for the cymbal's and hi-hat's
   main loops gave up ("too many SCEV assumptions"). They are `ix` now, `size_t`: the same in wasm32, and
   every loop vectorises natively.

The hand-written `expf` and `sinf` stay in both builds. They make the two builds agree more closely than the
platform's maths libraries would.

## The runtime port

The port goes from the leaves up. Each module was tested against the JavaScript one on the same inputs, while
the old runtime was there to compare with. Step 4 deleted it; what it produced for those inputs is kept, to the
bit, in `test/fixtures`.

| order | module | from |
|---|---|---|
| 1 | parameters: layout, packing, ramps, excitations, hits *(done)* | `src/engine/params.js` |
| 2 | grids, shapes, masks, row spans *(done)* | `src/engine/grid.js`, `src/instruments/shapes.js` |
| 3 | signal-processing design: amp filters, resampler table, pickup gains *(done)* | `src/dsp/dsp.js` |
| 4 | the grid core and the plate coupling's stress modes *(done; computing von Karman modes in 5)* | `src/cpu/core.js`, `src/engine/coupling.js` |
| 5 | mode shapes: probing the operators, the symmetric split, `eigh`, the modal bank, the policy *(done; and the von Karman stress modes)* | `src/modal` |
| 6 | the kick's model (Bessel roots, air, beater) and engine *(done; and the assemblies' host)* | `src/kick` |
| 7 | the strings' model and engine *(done)* | `src/strings`, `src/parts/cpu.js` |
| 8 | the simulating voices, sleep, resampling to the output rate *(done)* | `src/cpu/sim.js`, `src/engine/sleep.js` |
| 9 | the playing voices, session, mixer and offline driver *(done; the CPU voices)* | `src/core` |
| 10 | the GPU host | `src/core/gpu.js` and the GPU half of `src/core/voices.js` |

The page's own code stays JavaScript: the UI, drawing, MIDI, the realtime clock and Auto. So do the thin
hosts that load the engine's WebAssembly into the worklet and the workers.

## Steps

Each step ends with the full unit and browser suites passing and the page working. Nothing is half-moved
between steps.

0. **References.** *(Done.)* Every piece (alone, 1 s) and `examples/groove.json`, rendered on the CPU by the
   offline renderer, kept as 24-bit WAVs in `test/reference/renders` and checked by
   `test/unit/references.test.js`. Builds won't match bit for bit, and some pieces are chaotic: the cymbals'
   stretching and the snare's wires grow a rounding difference (one part in 10^7, a sum vectorised another
   way) by ~1.5 dB per millisecond, so after ~100 ms two renders share no waveform. So:
   - the kick, toms, shaped drum, bass and guitar: their waveform, error below -80 dB;
   - the snare, hi-hat, crash, ride and the groove: their spectrum over the second (within 1.2 dB) and their
     energy envelope (within 0.6 dB). Calibrated on the engine itself: nudging a stroke by 10^-7 to 10^-5
     moves them by at most 1.05 and 0.36 dB; a stroke 10% softer, more damping or less tension moves at
     least one beyond 1.3 or 0.65 dB. The margin is thin for the crash, which measured 1.11 dB after step 1.
   The GPU references come with step 5, where they are needed.
1. **Portable kernels.** *(Done.)* The emitters write state structs and take the memory from the host. They
   still build to WebAssembly, the JavaScript runtime uses them through the new pointers, and nothing a user
   sees changes: the drums, strings and ride render as before, the crash as rounding allows. The same C
   compiles for 64-bit pointers (`--target=wasm64`, strict cast warnings).
2. **Native kernels.** *(Done.)* `build/native.js` (`npm run native`) compiles the same `kit.c` (with the DSP)
   into `dist/native/kit.dll` (`libkit.so`, `libkit.dylib`) and writes `kit.h`. CMake comes with the C++
   runtime in step 3; one C file didn't need it. On Windows the compiler is llvm-mingw, clang with its own C
   runtime, so no Visual Studio.

   The check (`test/native`): `trace.js` runs the four grid instruments in WebAssembly for a second, two
   strokes each, recording each call's parameter block and samples, and the voice's whole state every 25
   calls. `test_kernels.py` replays them through the library with ctypes. The builds round differently
   (FMA, 8-wide vectors), and turning FMA off doesn't bring them closer. Over the second, the snare and the
   cymbal drift apart as chaos does, and the spectrum and envelope limits from step 0 can't tell that from a
   bug in these traces (a 10^-7 nudge of native against itself moves the snare's envelope 1.9 dB). The snare's
   wires are also a threshold: one cell flipping between touching and not jumps the sound ~20 dB in ~100
   samples. So the tolerance is:
   - from each checkpoint, one call (2.7 ms), within -60 dB of the voice's loudest: an error of 0.1% of a
     stroke. Measured: -69 dB at worst (the cymbal), -81 to -91 for the rest;
   - the drum, which isn't chaotic, over its whole second: within -70 dB (-77 measured).
   A coefficient off by 10^-4 fails all of them by 25 dB or more.

   Speed, one second of sound, best of five on this machine (x86-64-v3, one thread):

   | | WebAssembly (Node) | native | |
   |---|---|---|---|
   | drum | 473 ms | 303 ms | 1.6× |
   | snare | 1155 ms | 592 ms | 2.0× |
   | cymbal | 618 ms | 498 ms | 1.2× |
   | hi-hat | 661 ms | 454 ms | 1.5× |

   Every loop vectorises 8 wide, so the cymbal's smaller gain is in memory or short rows: worth a profile
   later, not now. Threads (step 6) are where the larger gain is: the groove 1.4x faster on 3 threads or more.
3. **The runtime port**, modules 1–9 above. Every module gets a differential test: Node runs the
   JavaScript and the Emscripten build of the C++ module on the same inputs. When module 9 is done, the C++
   offline renderer, built natively, renders the references within tolerance on the CPU.

   The runtime lives in `runtime/` (CMake), built by `npm run runtime` both ways: Emscripten for the tests,
   natively as a compile check (and `runtime_bench`) until the drivers come. The tests are `test/runtime` (`npm run
   test:runtime`), through `runtime/test/api.cpp`, a C interface for tests only. The arithmetic is double, in
   the JavaScript's order, so results match to the bit or, where `exp` and `pow` differ from V8's in a
   double's last bit, to an f32 ulp. Each test is shown to fail on a 0.1% change of a constant it covers.

   The instruments reach the runtime as data the compiler writes (`build/kit-data.js`): `dist/kit.json`, and
   the same as C++ initialisers, `dist/kit_specs.inc`, compiled in, so the runtime needs no JSON parser. It
   grows a module at a time.

   - **Module 1, parameters.** *(Done.)* `runtime/src/params.cpp`: the block, the excitation (hits, finger,
     actuator, ramps), retiming and the carried Laplacian. Its test runs every instrument at four rates and
     step counts through 300 random batches (hits, presses, rubs, actuator moves, parameter changes, odd
     batch sizes) and compares every block and the excitation after each.
   - **Module 2, grids.** *(Done.)* An instrument's outline and fields were JavaScript closures, and a grid
     can be any size the user picks (16 up to the backend's maximum), so they can't be baked at build time.
     They are now written in the instrument language (`spec.geometry`, `src/lang/geometry.js`): bodies of a
     cell's x, y with a few more built-ins (`atan2`, `hypot`, `pow`, `floor`, and `spot`, the snare's hash).
     The compiler emits them as JavaScript, which `buildGrid` runs, and as C++ (`dist/kit_geometry.inc`),
     which `runtime/src/grid.cpp` runs. The page's bundles get the JavaScript precompiled by the build, so
     the workers don't carry the parser (+14 KB to the page). Every grid the old closures built (each
     instrument and outline, sizes 16 to 128) comes out the same to the bit.

     One change was needed to agree: the language's `hypot` is `sqrt(x*x + y*y)` in both, not `Math.hypot`
     and `std::hypot`, which aren't correctly rounded and differ in the last bit: at G 119 the cymbal has
     cells exactly on its rim (45² + 24² = 51²), and they fell inside in one and outside in the other. The
     runtime is built with `-ffp-contract=off`, so no compiler fuses that into an FMA. `atan2`, `pow` and
     `cos` still come from each platform's library. Over the ~1,700 grids tested no outline depends on their
     last bit, but a new outline could, and the test would show it.

     The test compares inside cells, the mask texture, row spans, the nearest inside cell exactly, and the
     fields to an f32 ulp, for every instrument and outline at every size from 16 to 128 at three scales. A
     shifted cell centre, a changed hash constant or a mis-scaled texture each fail it.
   - **Module 3, signal processing.** *(Done.)* `runtime/src/dsp.cpp`: the amps' filter design, the
     resampler's table and the pickup gain, and owners for the per-sample blocks in `dsp.c` (pickup, amp,
     resampler, limiter, bus), which the runtime now links: it builds `dist/kit.c` in, kernels and DSP both,
     through `dist/kit.h`, which the main build now writes too. The design matches the JavaScript to 10
     double ulps (`sin`, `cos`, `pow` and `tanh` come from each side's library), the table exactly; each block
     run end to end, C++ against `dsp.js` on the page's `kit.wasm`, to -120 dB of the signal. A shifted filter
     Q, resampler cutoff, amp output gain or limiter attack each fail it.
   - **Module 4, the grid core.** *(Done.)* `runtime/src/core.cpp`: a voice's state, set up from a grid (mask,
     row spans, fields), the plate coupling's stress modes loaded, batches run (the runtime packs the block),
     the state read and loaded (`setState`, as from the modal engine). The specs carry each instrument's
     kernels as function pointers, its carried values and its coupling.

     The test plays each grid instrument for a second (two drum outlines) through the C++ core and the
     JavaScript one: hits, a finger pressed and rubbed, the hi-hat's rod, a retuning that glides, odd batch
     sizes. Every sample and the state match **to the bit**, and again after a state is moved into fresh
     cores; with `VK_KIND=vk` too, through the von Karman stress modes. Bit for bit needs the very same
     kernels: Emscripten's clang is another LLVM (24, against WASI SDK's 23), and under `-ffast-math` the two
     order some sums differently (a last-bit difference in the first samples; the cymbal, chaotic, drifts).
     So the WebAssembly build of the runtime linked the kernels compiled as the page's were (wasi-sdk), until
     step 9 re-recorded the fixtures on Emscripten's clang. A 0.1% change to the mask, a row span one
     short, one cell of a loaded state, the energy not loaded, or the stress modes 0.1% off each fail it.

     Computing the von Karman stress modes needs the eigensolver, so it moved to module 5; the core loads
     modes it is given. The default cymbal's coupling (stretching) needs none.

     The runtime costs nothing measurable on top of the kernels: natively (`runtime/bench`, `runtime_bench`),
     a second of each instrument in 128-sample calls takes 0–3% longer through `Core::run` than the
     kernels alone on prewritten blocks, within the noise between runs (drum 290 ms, cymbal 460, hi-hat 450,
     snare 620: as step 2 measured the kernels).
   - **Module 5, mode shapes.** *(Done.)* `runtime/src/modes.cpp`, `coupling.cpp`, `modal.cpp`: the operators
     probed off the instrument's own kernels through the core, the split by the grid's mirrors, the
     eigensolver, the modes and their loss weights; the von Karman stress modes (so `VK_KIND=vk` no longer
     needs JavaScript to set a core up); the coefficient tables; the policy (when the grid, when the modes)
     with the energies it weighs; and the modal engine, playing on the `md_*` C in `dist/kit.c`, with its
     hand-overs to and from the grid, carried values, glow and step changes.

     `spec.modal` is JavaScript functions of the parameters. The compiler writes it as data
     (`build/kit-data.js`): `coef` and `nonlinear` must each be one parameter, which it checks on two
     assignments and names by index, and the bound on audible eigenvalues (`lambdaBound`, from `kMin`) is a
     number per instrument. An instrument whose `coef` is a formula would fail the build, and the formula
     would move into the instrument language with `setParams`.

     Everything matches **to the bit**: the eigensolver on random and degenerate matrices, the cymbal's
     probed operators and modes at both its grid sizes (444 and 2,032 modes), modes for every kind of
     symmetry (`xyt`, `xy`, `x`, none: drum outlines and skewed operators), the stress modes for every
     number wanted, the tables at four rates and step counts, the energies and the policy's answers over
     a struck, touched plate, and the engine through a script of eight overlapping hits, two changes of
     parameters (fewer modes, then more during a hit), a change of step length, a hand-over to the grid
     and back. One change was needed: the eigensolver's `Math.hypot` is not correctly rounded, so the C++
     computes it as V8 does (`jsHypot`: scaled by the largest, Kahan-summed), checked on 20,000 inputs. It
     ties the modes to V8's `Math.hypot`; another engine's could move a last bit, which only matters until
     step 4, when the page solves with the C++.

     One fix in the JavaScript: a hit's weights were cached for the bank's modes at the time, so if the
     parameters grew the bank during a hit, the new modes got none. They are now computed for all the
     modes.

     19 deliberate errors (a hypot without its compensation, the QL tolerance, a probe offset, no
     transpose, the stress modes' degenerate pairs, energies 0.01% off, the mic taps, the hit radius,
     the glow's decay, a carry from the wrong step, the step change, stale modes kept, the grid's minimum
     time, ...) each fail it, but three that cannot change a result: the probed operators are already
     symmetric to the bit, the transpose's sign is always +1 for these grids' orbits, and modes past the
     bank are always zero already.

     Natively, probing the cymbal's operators, solving for its modes and its stress modes take 1.5, 4.8
     and 6.1 ms on its CPU grid (28²), and 5.8, 288 and 290 ms on its GPU grid (64²): about 2.8× faster
     than the JavaScript (13.8, 822 and 751 ms in Node).
   - **Module 6, the kick.** *(Done.)* `runtime/src/assembly.cpp`: the host for assemblies (`src/parts`: the
     kick's and toms' drum2, the bass and guitar), which lays out an assembly's block, loads a model into it
     and runs batches with their events, all by name, on the run functions in `dist/kit.c`. The compiler
     writes each assembly as data (`dist/kit_assemblies.inc`: counts, parameters, states, arrays with their
     sizes, events), checking each array's size is a count plus a constant. `runtime/src/kick.cpp`: the
     Bessel functions, the model (head modes from Bessel zeros, the air in the shell, the port, the room,
     the beater's reach, the close mic), where strokes land and the close mic's turns, the drawing's shapes,
     and the engine, retunings that carry the motion over included. Each instrument's `modelParams` (its
     controls to physics) came in module 9.

     The model design calls `sin`, `cos` and `exp` thousands of times, and those are not the same in V8 and
     a C library (V8 against musl: `exp` differs in the last bit on 10% of arguments, `sin` and `cos` on 1%;
     `atan2` and `acos` agree). As module 2 did for `hypot`, the kick's model now uses its own
     (`src/engine/math.js`, `runtime/include/resonant/pmath.hpp`): fdlibm's algorithms in IEEE-rounded
     arithmetic only, the same to the bit in any JavaScript engine and the C++, and checked to be fdlibm's
     (`sin` and `cos` as musl's, `exp` as V8's). The modal engine's hit shapes and forces use them too.

     Everything matches **to the bit**: every assembly's block layout, the Bessel functions, the kick's and
     toms' models over their controls and two rates (modes, air modes, coupling, every coefficient, the
     mics, the room), strokes landing anywhere, the close mic's turns, the drawing, and the engine's whole
     block through strokes, a held stroke, a release, the outside mics' gains, a retuning while it rings,
     and a reset. 25 deliberate errors each fail it, but three that cannot change a result (the kick's
     events all land on a batch's first sample, so their order never matters; no two modes reach alike;
     a rewritten turn of the close mic was the same).

     Natively the kick's model builds in 62 ms (141 in Node), and a second of a stroke plays in 100 ms (233 on
     the page's WebAssembly).
   - **Module 7, the strings.** *(Done.)* `runtime/src/strings.cpp`: the bass's and guitar's strings as modes
     (each string's tables at a fret: frequencies and losses, the tension modulation, the pickups' weights, the
     frets it buzzes on and how far below it they sit), the plucking hand, and the engine on the strings'
     assemblies through module 6's host: frets, plucks, damping, bends with vibrato, slides. The assemblies'
     data now names their parts (the strings), which the engine addresses by name. Fret lengths and bends use
     `2^x`, which engines' `pow` also give differently, so the strings use a portable `pow2` (exact at whole
     powers, `exp` between), in `src/engine/math.js` and `pmath.hpp` with the rest.

     Porting it found a bug in the JavaScript engine. When a string changed twice in one run (a slide's steps,
     a hammer-on then a pull-off), it played ahead to the second change, past the run's end if that was later;
     while those samples were handed out, every other change (a pluck on another string during a slide, a
     damping hand) was dropped, as were changes past a run's end, and a full queue could not be emptied. Now
     changes wait for the run they fall in, and a run is cut where a string's tables would change a second time
     or a batch's events are full (`test/unit/guitar.test.js` has the case). One batch plays as before, so the
     GPU, which takes a batch's events at once, still agrees with it.

     Everything matches **to the bit**: fret lengths, mode counts, the frets' gaps, plucking weights, the models
     over frets, four rates (inert modes included), the tables' options and changed instruments, and the
     engine's whole block and pickups through strums, hammer-ons and pull-offs in one run, two changes at one
     sample, twenty events at one sample, damping, bends past their limits, slides over many runs, changes
     waiting past a run, retabling every string, runs longer than a batch, and reloading high up the neck. 26
     deliberate errors each fail it, but three that cannot change a result (an event on a batch's last sample
     never fires; two that move results by less than a float's last bit).

     Natively a model takes 0.05 ms (0.2 in Node), and a second of a strummed chord plays in 23.5 ms on the
     bass and 26.2 on the guitar (62 and 65 on the page's WebAssembly).
   - **Module 8, the simulating voices.** *(Done.)* `runtime/src/sim.cpp`: the voice that runs one instrument
     at its own rate and resamples it into the output's queue, with sleep (half a second under the silence
     level, nothing pushing it) and waking. Three kinds: a grid instrument, which hands its motion between the
     grid and its modes, carries it over a new step count and glides its controls; the kick; and the strings
     with their amp. Messages are typed (`GridMsg`, `KickMsg`, `StringMsg`); events due later wait for their
     sample. The glow's decay now uses the portable `exp` in `src/cpu/sim.js` too.

     Porting it found a bug in the JavaScript voice. A sleeping voice skipped its work only if its queue was
     exactly empty, but each batch overshoots the block by a few samples, so the queue was almost never empty
     and sleeping voices went on simulating silence at full cost. Now a voice that falls asleep plays out what
     is queued and stops.

     Everything matches **to the bit**, block by block, with the reports: a cymbal at 44.1 kHz on a 48 kHz
     output through the grid and its modes (an older configuration's modes ignored, hits now and later, the
     finger, the mic, a new step count while it rings, a glide, a soft hit's short stay on the grid, sleep,
     waking by a silent message and by a hit due later); the hi-hat's rod closing, creeping and held off its
     target; the kick's strokes now and later, held and released, a new beater, the front mic, a retuning;
     and the guitar's strums, hammer-ons, pull-offs, bends, damping, new tables and amp. 43 deliberate errors
     each fail it, but three that cannot change a result (a ramp's previous value, read only before the
     first ramp; a change on a run's last sample, which plays on the next run's first either way; a grid
     voice's new rate, which never comes).
   - **Module 9, the session.** *(Done.)* Four parts:

     - *The controls as physics.* Each instrument's `steps` and `setParams` (its controls to the engine's
       parameters) are now written in the instrument language (`control: { inputs, extra, steps, params }`,
       `src/lang/control.js`), which the compiler emits as JavaScript and as C++ (`dist/kit_control.inc`),
       as module 2 does the geometry. The language gained `pow`, `ceil` and `floor`, and a mode whose
       outputs are each set once, unconditionally. The portable maths gained `log` (fdlibm's, which V8's is)
       and `pow` (squaring for whole exponents to 64, else `exp(b log a)`), so the two builds agree to the
       bit: step counts on 600,000 random settings, parameters within a few ulps of the old closures.
     - *The instruments as the session sees them* (`runtime/src/instruments.cpp`, with the data emitted in
       `dist/kit_instruments.inc`): each one's controls, defaults, gestures, hit and rod; the kit's pieces;
       the settings, which fall back to the shared ones; the kick's and toms' controls to their model,
       beater, speed, hold and mics; the strings' tables, amp, plucks, pull-offs, damping and where a note
       is played; the chords; the pedal's rates.
     - *The voices, the session and the mix* (`runtime/src/session.cpp`). The voices are the CPU half of
       `src/core/voices.js`: a grid instrument, the kick and toms, the strings with the hands' logic (legato,
       slides, pull-offs, bends, strums). The session keeps the pieces, their settings and voices, and turns
       a control's change into what it needs: new parameters, a rebuild, the pedal, one of the voice's
       setters, the mic, the master, every voice at a new rate. The mix keeps the voices in order with
       their levels and constant-power pans, through the bus. It is synchronous. Where the JavaScript
       solves a voice's modes behind a timer, which the offline renderer waits for only before it starts,
       building queues the solve and `settle()` runs it; a rebuild mid-score gets its modes at once only if
       they are cached (by instrument and grid size), as in the JavaScript.
     - *The offline renderer and the command line.* `Offline` renders a score as `src/core/offline.js`
       does (events a little ahead of their chunk, the mix a block at a time, stems), with a small JSON
       reader that keeps keys in order. `resonant-render score.json out.wav [--rate] [--seed] [--bits]
       [--stems dir]` (`runtime/tools/render.cpp`, native) writes WAV files as `bin/render.js` does.

     Three JavaScript changes so both sides compute the same: the mix pans with the portable `cos` and
     `sin`; the kick's stroke distance uses the language's `hypot` (`Math.hypot` and C++'s differ in the
     last bit); the master gain's `vol ** 2` is the portable `pow`. The hit shapes became data.

     The WebAssembly build matches the JavaScript **to the bit**, the mix and every stem
     (`test/runtime/session.test.js`): every piece struck at once; the groove; the drums with the hi-hat's
     pedal and foot, a press with and without rubbing, strokes placed by the seeded scatter, by hand and
     at a player's own place, and settings changed mid-score in every way (new parameters, a new outline
     whose modes are cached, a new grid size whose modes are not, the mic, the master, the sample rate);
     the kick and toms with their mics, beaters, retunings and buried strokes; notes with legato, slides,
     pull-offs and bends, and chords down and up; another output rate and seed. The pan is checked
     alone over 20,001 pans, and where notes are placed over every whole hand position, string and pitch.
     82 deliberate errors (in the controls, the instruments' code, the voices, session, mix and renderer) each
     fail the tests, but three that cannot change a result: the emitter's `exp`, which no control uses; the
     pan's `cos` from the C library, which agrees with the portable one over the pan's range in WebAssembly
     (natively it need not); and the mix's gain passed to the bus when only the room's change follows it.

     Natively (`test/native/test_render.py`) the kernels round differently, so there are tolerances.
     Each piece's first 2 ms is within -75 dB of the JavaScript (-82 at worst). The kick and toms are within
     -50 dB: the beater's or stick's contact amplifies rounding while it lasts, 400-fold for a tom, then
     holds at about -60 dB. Linear pieces' whole stems are within -40 dB (-46: the floor tom). The chaotic
     ones (snare, hi-hat, cymbals) are within 1.5 dB of spectrum and 1.2 of envelope, set by measuring:
     a 1e-7 nudge of the strokes moves the JavaScript against itself by up to 0.73 and 0.80, and native
     against the JavaScript measured up to 1.22 and 0.97 over four nudges of the groove. The mix is within
     the step 0 limits. Natively the 6 s groove renders in 4.7 s, modes included (the JavaScript: 8.1 s).
   - **Module 10, the GPU.** *(Done; brought forward from step 5.)* Step 4 deletes the JavaScript runtime,
     and the GPU voices were about 20 of its modules (grids, parameters, the modes and the policy, the kick's
     and strings' models, the mix's ring voice), with CPU and GPU voices playing in one session under Auto.
     So the GPU came first, and step 4 deletes the runtime whole. Five parts:
     - *WGSL templates.* The page wrote its WGSL at run time: the language compiled, constants per grid,
       the cell code unrolled per thread slot, each kernel rewritten into the kit. Now the compiler writes,
       at build time, each instrument's kit-ready kernel as a template (bundled into the page,
       `dist/kit_wgsl.inc` for the C++) with the numbers as `__R_name__` placeholders and one block per
       slot, and a small expander fills them in, in JavaScript (`src/engine/wgsl-template.js`) and in C++
       (`runtime/src/wgsl.cpp`).
       `test/unit/wgsl-templates.test.js` checks a kit expanded from the templates equals the old
       generators' output character for character, over every instrument, outline, GPU grid size,
       workgroup and subgroups setting, and the page now runs the templates.
     - *Dawn* (`build/dawn.js`, into `.deps/`, pinned by hash). Natively mmozeiko/build-dawn's
       `webgpu_dawn.dll`: Dawn's own Windows release is a static MSVC library, whose C++ llvm-mingw can't
       link, and the DLL's boundary is `webgpu.h`, which is C. Under Emscripten Dawn's `emdawnwebgpu`
       port; in Node the `webgpu` package (Dawn for Node), which the tests give to emdawnwebgpu as
       `navigator.gpu`.
     - *The host* (`runtime/src/gpu.cpp`): `src/core/gpu.js` against `webgpu.h`. The adapter, limits,
       subgroups and timestamps; the kit's buffers, rebuilt (state carried across) when a voice comes or
       goes; batches, up to three a voice in flight, read back through callbacks. Nothing blocks: natively
       `process()` runs the callbacks that are due (`settle()` until none are pending), under Emscripten
       the event loop does.
     - *The GPU voices* (`runtime/src/gpu_voices.cpp`, `gpu_layout.cpp`), the GPU half of
       `src/core/voices.js`. A grid instrument on the GPU with its modes beside it on the CPU, handing over
       both ways; the hi-hat's batch schedule; the kick, toms and strings as modal kernels, their events
       lowered into table writes and kernel events within a batch. Each keeps a little ahead of the audio
       clock, sleeps when silent, and sends its samples to a ring voice in the mix. The modal layouts are
       data from `build/kit-data.js`. `GpuVoices` gives them to a `Session`, so the session needs no GPU of
       its own, and `Session::tick` puts every voice's batch in one submit. The string hands are shared by
       both engines.
     - *The renderer.* `Offline` renders a chunk at a time, waiting for the GPU's batches before mixing.
       `resonant-render ... [--backend cpu|gpu]` opens Dawn when the score or the flag asks for the GPU
       ("no GPU" without an adapter, or in a build without Dawn).

     Under Emscripten on the same Dawn and GPU as the JavaScript, the C++ matches it **to the bit**. Every
     batch's samples and state read back match in `test/runtime/gpu.test.js`: each grid instrument, the
     whole kit with the kick's modal kernel, a voice released mid-way, a retime, a state written in. Scores
     rendered with backend `gpu` match in `test/runtime/gpu-offline.test.js`, the mix, every stem and the
     underruns (none): each drum alone; strokes and notes after a rest; the strings with legato, a slide, a
     bend and chords; the kit with the hi-hat's pedal and foot, a rebuild, a buried stroke and a retuning.
     Planted errors each fail them: a retime skipped, the kit's state not carried across a rebuild, the
     hi-hat's schedule skipped, a strum's spread ignored, a retuning's motion dropped, and each of the last
     three bugs below put back.

     The comparisons found five bugs in the JavaScript's GPU voices, fixed on both sides (the first two by
     the bit-for-bit test, the rest by the GPU against the CPU and by counting underruns):
     - The hi-hat's schedule kept "the crash is off" under the same key as the offset to the bottom
       cymbal, so both cymbals' clearance was read from the top one.
     - The offline renderer ticked GPU voices while the kit was rebuilding, and every batch was refused
       until it finished.
     - A sleeping modal voice (kick, toms, strings) placed a stroke from the clock where it fell asleep,
       so the first stroke after a rest came late by the rest's length (in the groove, the toms by 1 s).
     - A grid voice playing its modes went to sleep before sending the batch that put it to sleep, so its
       ring, told to go idle, was fed again and counted an underrun every quarter second until the next
       stroke.
     - A batch cut short (an event that must wait for the next one) left its voice behind for the chunk:
       the offline renderer ticks again, once the batches are in, until no voice sends one.

     Natively (`test/native/test_gpu.py`) the GPU differs from the CPU by design (float32 kernels, the
     hi-hat's schedule), so each piece is checked for what is heard, with the CPU on the GPU's grid sizes
     (a finer grid sounds different: the hi-hat's 88 cells ring 8 dB louder than the CPU's 32, on either
     backend). Every 125 ms window's peak is within 6 dB of the CPU's (3.0 measured, in the chaotic
     pieces' decays; a stroke moved or lost is 20 or more), the band spectrum within 2 dB (0.93) and the
     envelope within 1.5 (0.68), and no ring runs dry. The 6 s groove renders in 7.3 s on the RTX 5070 Ti:
     5.7 s to start, which is the modes for the GPU's finer grids solved first, and 1.6 s for the sound.
4. **The browser on the engine.** *(Done.)* The page runs the C++ engine, built by Emscripten, and the
   JavaScript runtime is deleted. Five parts:
   - *A message boundary* (`runtime/src/wire.cpp`). Every message between the session and the mix, and
     every voice's setup and report, as bytes. Natively and offline the voices still call each other
     directly. Checked by rendering scores with every voice behind the wire: the same samples, to the bit.
   - *Two builds for the browser.* `engine.wasm` (361 KB) is standalone, CPU only, with no Emscripten
     JavaScript, so the audio worklet can load it: the mix there, CPU voices in the voice threads, modes in
     the modes worker. `engine-page.mjs` (1.2 MB, its WebAssembly inside) is the page's module: the session
     and the GPU voices on emdawnwebgpu. Both are inlined, so the page is still one file opened from disk:
     2.2 MB, against 1.2 MB before. Each thread runs its own copy, and they talk by `postMessage`.
   - *The page on the engine* (`src/app/engine.js`). What the page saw of the JavaScript session and its
     voices, over `engine-page`: settings, gestures, each voice's picture, strings and readouts. The
     benchmark (`#bench`) runs the engine too.
   - *Tests on the engine.* The JavaScript's outputs were frozen first (`test/fixtures/frozen.js`, which
     says what they hold), and the unit tests, renders and traces re-pointed at the engine's test build.
     GPU-against-JavaScript tests became GPU-against-CPU ones on Dawn (`test/runtime/gpu-offline.test.js`).
     `bin/render.js` runs `engine-page` in Node, at the JavaScript's speed: the groove renders at 1.8 times
     real time on the CPU and 0.8 on the GPU.
   - *The JavaScript runtime deleted:* the session, voices, mixer, GPU host and offline renderer
     (`src/core`), the CPU sims and grid core (`src/cpu`), the modal engine, policy and solver, the kick's and
     strings' engines, the DSP design, sleep and the heap, and the GPU host's helpers for laying models out.
     The build no longer makes `kit.wasm`.

   The browser suite plays every piece on both engines, threads and Auto. Each part was also checked by hand
   in the page, on an RTX 5070 Ti. In the page's benchmark the drum kernel's GPU time is the same as before
   (25.4 times real time). The other lines don't compare: the old benchmark timed kernels directly, the new one whole voices through the
   session.
5. **The GPU, natively.** *(Done early, as module 10, so step 4 could delete the whole runtime.)* Left for
   here: the GPU references (step 0), and the page's own GPU checks (`test/browser`) against the engine; both
   done in step 9.
6. **Threads.** *(Done.)* Natively the mixer renders its voices side by side, each block (128 samples): a
   small pool (`runtime/src/pool.cpp`) hands them out, the slowest of the last block first, each voice into
   its own buffer, and the calling thread takes some too. When all are done, the calling thread mixes them in
   their order, exactly as before, and passes on what they reported meanwhile (picture reports, the GPU
   rings' under-runs), which wait in each voice's entry while the voices run. So the output is the same to
   the bit for any thread count: `test/native/test_threads.py` renders both of `renders.py`'s scores with
   1, 2 and all threads, CPU and GPU, and requires the same bytes in the mix and every stem. A summing order
   that changes with threads, or a pool that returns before its threads finish, each failed it.
   `resonant-render --threads n` (default: one per hardware thread). Under Emscripten the voices run on the
   calling thread, as before: the page has its own voice threads.

   Speed on the Ryzen 9 9900X (12 cores, 24 threads), median of seven, setup included:

   | | 1 thread | 2 | 3 | 8 | 24 |
   |---|---|---|---|---|---|
   | groove (6 s) | 2.20 s | 1.95 | 1.61 | 1.56 | 1.55 s, 3.9x real time |
   | `renders.py`'s other score (3 s) | 0.62 s | 0.56 | 0.48 | 0.49 | 0.49 s, 6.1x real time |

   The gain stops at the slowest voice: the hi-hat alone takes about 1.2 s of the groove's 2.2. More
   threads than that needs cost nothing (a block wakes only as many as there are voices), but don't help.
   Two things were tried and dropped: keeping each voice on one thread (for its caches) and having idle
   threads wait busily for the next block. Neither was faster, and the second doubled the CPU time. The
   next gain is inside a voice: a large grid split across threads by rows.
7. **The Python module.** *(Done.)* `import resonant`:

   ```python
   sim = resonant.Session(rate=48000, backend="cpu", seed=1, threads=8)
   sim.load_score("examples/groove.json")          # or sim.add(piece, **settings) and events
   sim.set("snare", tension=0.85, at=2.5)
   sim.strike("snare", velocity=0.9, at=3.0)
   audio = sim.render(seconds=6).mix                # numpy (2, n) float32; stems=True for per piece (step 13)
   obs = sim.observe("snare", at=[3.0, 3.1])        # field u, energy e, engine, mode count
   ```

   The session is a score (docs/headless.md) with methods to build it; each render plays it from the start
   through `Offline`, so it is deterministic. The module (`runtime/python/module.cpp`, nanobind) takes the
   score as JSON and gives back the mix, the stems and the pictures as NumPy arrays that own their memory,
   without the GIL while it renders. `Offline::observe` takes the pictures: at each time asked for, every
   piece's (or those named) `View` as the page draws it, the latest by the end of that block (sims send
   one every 12 blocks). `python/resonant/__init__.py` is the Python side.

   Built two ways from the same CMake: `npm run runtime` builds it into `build-native/python` with the
   project's `.venv` (nanobind comes with `uv sync`); `uv pip install ./python` builds and installs it
   (scikit-build-core, `python/pyproject.toml`; Dawn by `--config-settings=cmake.define.DAWN_DIR=...`). On
   Windows it is llvm-mingw's clang against uv's CPython, which is built with MSVC: the module is linked
   statically and needs only Python's DLL, the C runtime and Dawn's. `test/native/test_python.py` checks
   the same bytes as `resonant-render` (both scores, 1 and all threads, and the GPU), that the session's
   methods make the score they say, observation (still before a stroke, moving after; strings; by piece),
   and errors. Planted errors (the channels swapped, every piece observed when one was asked for, a
   setting changed on the way) each failed it.
8. **The command line.** *(Done.)* `resonant render score.json -o out.wav`, with `bin/render.js`'s options
   (`--backend`, `--stems`, `--rate`, `--seconds`, `--seed`, `--pcm16`) and the native ones (`--bits`,
   `--threads`); `resonant pieces [--controls]` lists the kit. It is the Python package's script
   (`python/resonant/cli.py`, also `python -m resonant`), installed with it (`uv pip install ./python`), on the
   session of step 7. The WAV writer moved into the library (`resonant/wav.hpp`), so the command writes
   `resonant-render`'s bytes: `test/native/test_cli.py` compares them for both scores, at 32, 24 and 16 bits,
   with stems, and the options against the score's own fields, on the GPU too. Planted errors (a channel
   twice, `--seconds` or `--pcm16` ignored, stems always float) each failed it. `resonant-render` stays as
   the build's own renderer (it now makes its stems folder, as `bin/render.js` does); `bin/render.js` stays
   as long as Node is a supported host: it runs the same engine's WebAssembly.

9. **Fixes.** *(Done.)* What the port turned up and left open:
   - *(Done.)* Offline on the GPU the groove rendered at 0.6 times real time (9.2 s), against 3.9 on the CPU.
     The kit's one fused shader was compiled again at every voice added and every voice released: 3.5 s
     building seven pieces, and 2.9 s releasing them at the end. Now adding or releasing only marks it, and
     it is rebuilt once, at the next frame or batch; what is written to a voice before it is placed waits for
     it. The same bytes; 4.5 s. The rest is real: 0.8 s opening the GPU, a second compiling the kit, and the
     GPU's steps, which a chunk runs one after another (about 7 ms a chunk for one voice, 10 for the kit: so
     longer batches, tried, barely help);
   - *(Done.)* The ride at wash 0 was 15-37% louder on the GPU than on the CPU (older than the port). Not the
     GPU: the comparisons gave both backends one grid size, but the cymbal's two grids put its plate at a
     different R / G (12 of 28 on the CPU, 25.6 of 64 on the GPU), so the same size was another plate there,
     with the mic and the strokes elsewhere on it. Struck once and linear, a plate's level at a point swings
     with that: each backend alone went 37, 33, 36 (×10^-3) at grids 52, 56, 60. The GPU's R is now 64·12/28,
     as the other instruments have theirs alike, and the ride is the same to 0.1% at any grid both run
     (`test_gpu.py`). The GPU's cymbals sound a little different by default (a finer plate); the CPU's not;
   - *(Done.)* The engine page's benchmark: its CPU-thread numbers were too high (the crash 45x against 4.7x
     on the JavaScript page), and the crash's GPU time the same at every rate. Two of its own bugs: the finger
     meant to hold a plate on its grid was sent after the thread had its messages (`perform` became async), so
     the cymbal timed its modes; and it set the rate on a piece, which the session keeps for all of them and
     the next build overwrote, so every rate ran at 48 kHz. Now the cymbal on a CPU thread is 1.8x held (4.7x
     struck, unheld) and the rates take. Timed truly, a held drum ran at 1.3x: the kernels worked out the
     finger's weight with an `expf` per cell per step, though it holds for the batch. The kernels without
     coupling (drum, snare) now make it once a batch and sweep a held finger without a branch per cell: 12.5x
     on the page (natively 7x to 19x), and the whole kit as Auto places it 4.1x on its CPU threads, from 1.0x;
     the same floats in WebAssembly (the fixtures). The cymbals waited for the fixtures to be re-recorded
     (below): any change to their `run` moved their coupling's sums by a rounding under `-ffast-math`;
   - *(Done.)* The page applied its controls' changes itself (`apply()` in `src/app/main.js`), the same work
     the session's `set` does from the controls' declarations. It now calls `set` (`pg_set`, the facade's
     `set`) and only redraws. One difference came up: a rebuild in `set` (the shape) placed the voice from
     its settings, where the page places by its own Auto; it now stays where it runs unless `backend` is what
     changed (the offline renderer places from the settings, so its renders are the same). In
     `engine.test.js`: a slider gives new parameters, a shape rebuilds in place on the CPU though the setting
     says the GPU (placed from the settings, it asks for a GPU the test's session has none of, and fails);
   - *(Done.)* The GPU references (step 0's, for the GPU; step 5's leftover): each piece alone and the groove
     on the GPU, by the native renderer, as 24-bit WAVs in `test/reference/renders/gpu` (3.3 MB;
     `test/native/gpu_references.py` rewrites them), and `test_gpu.py` checks the GPU against them. Another
     GPU rounds differently, so with tolerances, calibrated on the RTX 5070 Ti by changing every velocity by
     a rounding's worth (1e-6, 1e-5): the chaotic pieces' spectra moved 0.30 dB at most, their envelopes
     0.59, the groove 0.16 and 0.28, the rest stayed within -50 dB. Limits 0.6 and 1.0, 0.5 and 0.6, -40 dB.
     A stroke 10% softer fails them for every piece tried (0.90 to 1.46 dB in spectrum; a tom -9 dB). The
     envelope alone could not tell a softer stroke from a rounding;
   - *(Done.)* wasi-sdk is gone: the engine's WebAssembly build compiles the kernels itself, on Emscripten's
     clang (`runtime/CMakeLists.txt`), and the fixtures were re-recorded from it (`core`, `modal`, `sim`,
     `session`: the pieces whose sums it orders differently; the others stayed bit for bit). With that, the
     coupled kernels (cymbal, hi-hat) take fix 3's finger table too. One test's wait was too tight: after
     the glide the cymbal hands back to its modes after 218 blocks (under 200 before), a chaotic plate's
     roundings; its cap is 400. `test/unit/codegen.test.js` compiles generated C with emsdk's clang. All
     suites pass from a clean build with no wasi-sdk on PATH.
10. **Features.** MIDI files as scores; stepping a render from Python (render a while, look, change, go
    on); finer observation (every cell, the modes' amplitudes, at any sample); a grid split across threads by
    rows (the slowest voice sets the floor for step 6's threads); the voices side by side in Node
    (`worker_threads`).
    - *(Done.)* MIDI files as scores (`runtime/src/midi.cpp`): a Standard MIDI File's notes, controllers and
      pitch wheel become the gestures the page makes of live MIDI (`src/app/midi.js`), by the kit's own map,
      which the build now gives the C++ pieces too (`gm`, `cc`, `melodic` from `src/core/kit.js`). Times by the
      file's tempo map, or SMPTE frames; running status, system exclusive messages and other chunks are read
      past. `resonant-render`, `resonant render` and Python's `load_score` take a MIDI file where they take a
      score; `resonant midi` and `resonant.midi_score` write the score (JSON: `Json::dump`, new). In
      `test/native/test_midi.py`: files written byte by byte (two tempos, both kinds of channel, the pedal's
      note and controller, the wheels, a note no piece plays), the exact score each makes, errors, and the
      same bytes as rendering that score. Planted errors (the tempo map ignored, the drums on the wrong
      channel, a note's velocity scale dropped) each failed it.
    - *(Done.)* Stepping a render from Python: `Session.start()` gives a `Running` render with no end:
      `render(seconds)` the next stretch, `set`, `strike`, `note` and `gesture` on the way (at now or later),
      `observe(piece)` its picture now, `watch(times)` pictures to take as it passes. Underneath, `Offline`
      gained `open`, `step`, `add`, `horizon`, `look` and `observeMore`: a step mixes whole blocks and stops
      between them, mid-chunk if it must, and the next chunk hands out its events as a whole render's would.
      An event added at or past the horizon (the end of what was handed out, plus the lead) goes in its place
      among those to come; one before it goes to its voice at once, with its time. So on the CPU the steps
      join into a whole render's bytes: `test/native/test_stepping.py` renders both scores whole and in steps
      (uneven sizes, whole seconds, single blocks), the events from 1 s on added on the way, and requires the
      same mix and stems; a stroke added before the horizon gives them too. On the GPU within the GPU
      references' tolerance. Planted errors (early events queued instead of handed out, the stems written at
      the render's offset instead of the step's, a step's observations given again by the next) each failed
      it.
    - *(Done.)* Finer observation: a piece's own state at any sample (`Inspection`, `resonant/sim.hpp`):
      every cell of a grid instrument (displacement now and a step before, energy) and its modes' amplitudes
      and frequencies (on the grid, its motion projected on them); the kick's, toms' and strings' assembly
      state arrays, the beater, the strings' shapes. Python: `render(inspect=...)` and `Session.inspect`,
      `Running.watch(..., states=True)` (step 13). A sim asked for a time takes it when it simulates that sample, at the sample a
      stroke at that time would start on: on a copy of itself (`Core::copyFrom`, and the kick's and strings'
      engines copy their assemblies) run from the start of its batch, so the batches, the engines' choices
      and the sound stay as they were; `Offline` sends the times a chunk ahead and collects the states after
      each block. CPU voices only. `test/native/test_inspect.py`: the groove's bytes with states taken
      (1 and all threads); on the snare and the shaped drum (one grid step a sample) each displacement is the
      next sample's step before, to the bit, over 400 samples and several batches; a cymbal's modes follow
      their recurrence from state to state (1e-5), at the frequencies reported (0.4%); a stroke due inside a
      batch shows at its sample; a running render's states are a whole render's. Planted errors (the copy
      run a sample short, the modal engine run in place instead of a copy, a due stroke left out, every state
      a sample late) each failed it.
    - *(Built, then dropped.)* The voices side by side in Node (`bin/render.js --threads`): the same bytes
      as one thread, the groove 1.5x faster, the slowest voice the floor. Dropped with the Node
      renderer itself: the native build renders faster (`resonant render`), so Node no longer renders
      scores.
    - *(Done.)* The Node renderer dropped (step 8 kept it "as long as Node is a supported host": it no
      longer is one). `bin/render.js` and the page module's offline entry points (`pg_off_*`,
      `pg_gpu_reading`) are gone; scores render natively, as a command or from Python. Node stays for the
      build (the instrument compiler, the page's bundle) and the WebAssembly tests. The one check that went
      through `bin/render.js`, the native build against the WebAssembly one on whole scores
      (`test/native/test_render.py`), renders the WebAssembly side with the test build now
      (`test/native/wasm_render.mjs`, `test/engine.js`), within the same tolerances.
    - *(Measured, then done natively in step 12.)* A grid split across threads by rows. Natively the groove (8 s) takes
      1.45 s on all threads against 2.04 on one, and the hi-hat alone 1.19 s: it is the floor. Its step costs
      about 3.4 µs a sample (the cymbals' too; the snare 1.7, the shaped drum 0.9). A bare barrier between two
      threads costs 43 ns here, but with real sweeps about 107 ns each (the boundary rows move between
      cores), against several sweeps a step (the coupling's sums, the stress field, the stencil, the contact
      pairs). So two threads might take the hi-hat to about 0.75 s and the groove to about 1.05 s (1.4x).
      What it would take: the kernel generator emitting row ranges with a barrier between sweeps; the
      coupling's sums over a fixed split (so the bytes stay the same at any thread count, which changes the
      native output once); a helper thread spinning inside the pool. Native only: a split needs shared
      memory, and the page's threads are separate WebAssembly copies talking by `postMessage` (shared-memory
      WebAssembly needs a cross-origin isolated page, served with COOP and COEP headers, which a page opened
      from disk cannot be).
11. **The page's mix on shared-memory threads.** *(Built, measured, set aside: the page keeps a worker a
    voice.)* The whole mix in one worker, on Emscripten's pthreads (`Mixer::threads`, as natively), writing a
    little ahead into a ring in shared memory that the worklet plays. It needed the page cross-origin
    isolated: COOP and COEP headers from its own server, and a service worker adding them on hosts that
    can't, with nothing playing from disk. What it gave and cost, against the worker a voice:
    - *Speed: the same.* The dev benchmark (Ryzen 9 9900X), two runs each: the kit's CPU voices together
      2.07 and 1.97× real time with a worker a voice, 2.19 and 2.15× in the mix worker; on one thread 1.1×
      both; the whole kit on Auto 4.10–4.31× against 4.13–4.23×. Both run the slowest voice on a thread of
      its own, and it sets the pace.
    - *Steadiness: worse.* The kit on the CPU, every piece hit in turn every 125 ms for 30 s, counting the
      worklet's blocks that played short: a worker a voice 0 to 7; the mix worker about 2,400 (one in five,
      idle too), keeping 512 frames (11 ms) ahead. Its lead was meant to grow after a shortfall but never
      did (each shortfall restarted the 250 ms it waited for). Kept 2,048 frames ahead it played none
      short, but every hit then sounds about 30 ms later.
    - Built on the branch `native-browser-threads` (PR 27), not merged. Its one fix that stays: the finger's
      table in each voice's state (it was a static, shared between the crash and the ride on threads).
12. **One grid across threads.** *(Done natively; the page keeps a worker a voice.)* The slowest voice, the
    hi-hat, set the pace of every thread count. Now a grid voice that the others would wait for
    runs its rows on several at once, with the same bytes as on one.
    - *Fixed bands.* `reset` cuts a grid's inside rows into `KIT_NB` = 12 bands of about equal cell counts
      (`p_BAND`; the hi-hat's contact pairs by band too, `p_PBAND`). A batch runs as part t of n
      (`p_runPart(S, t, n, sync, ctx)`; `p_run` is part 0 of 1), each part its bands, 12 / n of them, a barrier
      (`sync`) where a phase reads what other bands wrote. Every sum across cells (the coupling's, the
      contact's) is kept by band in the state (`p_PART`) and added up in band order, so n never changes a
      bit. That changed the cymbal's and hi-hat's output once, by rounding (the fixtures re-recorded: only
      they and the mixes holding them moved). The language reads only a cell's own previous value and the
      current step's neighbours, so the sweep splits exactly.
    - *Two barriers a step* for the coupled pieces, one for the others. The hi-hat's stretch sums are
      wanted only at the next step, so they are added up there (two sets by the step's parity), and its
      stress field's slope a row beyond a part's edge is made by that part itself (the same expression of
      the same cells as its neighbour's). The contact presses cells of one row, so a part's pairs are its
      own cells: no barrier before it.
    - *The crew* (`runtime/include/resonant/crew.hpp`): the thread rendering the voice (the owner) and helpers
      the mixer gives it for the block. A batch takes the owner and the helpers already there (the block's
      first waits a few microseconds for them); one that comes late takes the next batch or none, so the
      crew never waits on a thread the pool has not handed out. `Core::runBlock` runs through the calling
      thread's crew when it has one.
    - *Which voices, which threads.* A block takes as long as its slowest voice, so `Mixer::plan` gives whichever
      voice is slowest (by its last block's cost) one more core, again and again, up to 6 parts (`SPLIT_MOST`; 3 and 4
      were slower), till the cores run out. Cores, not hardware threads: two parts on one core hardly run faster than
      one, and the rest wait for them at every barrier. A split voice's cost is wall time by the threads it took, so it
      stays split. The barriers rule where the helpers run: on this Ryzen two parts on one die (CCD) take the hi-hat's
      block 399 µs against 573 on one thread, but on two dies 880. So the pool's threads stay on one cache domain
      each, a thread for every core of them all first (the caller's thread too while it runs the pool), the plan puts
      a voice's parts on one domain, and a helper joins only an owner on its own (`Pool::here`, from Windows' and
      Linux's cache topology; one domain elsewhere). Each thread has one turn a block (`Pool::each`): it looks for
      what it can do (a split voice to play, a helper's place on its domain, a voice on one thread) till nothing is
      left, never more of them on a domain than it has cores. The pool's threads spin about 50 µs before they
      sleep, so the helpers are awake when a block starts.
    - *Not in the page*: its WebAssembly has no threads (step 11). Tried there in step 11's threaded build,
      it was slower: WebAssembly has no pause instruction, so a spinning helper takes its core from the
      thread beside it (the hi-hat alone about 1.5x slower on 4 threads than on one).
    - *Checked.* `test_kernels.py` runs the four grid pieces from two checkpoints as 1, 2, 3, 4 and 6 parts
      on real threads: the same samples and whole state. `test_threads.py` renders the hi-hat alone on 1, 2,
      4, 8 and all threads to the same bytes, and on 4 threads in under 0.8 of its time on 1. Planted errors
      (no end-of-step barrier, the sums in part order, no row beyond a part's edge, parts overlapping a band)
      each failed the kernel test. A helper running a batch it joined after (an id beyond the batch's count)
      takes a race of a few instructions no render reaches, so `runtime/test/crew.cpp` (`crew_test`, run by
      `test_threads.py`) holds that window open with a hook built only into it (`Crew::beforeOffer`) and sends
      a helper in while it is: it must sit that batch out and take part in the next. Without the check the
      barrier hung, three runs of three.
    - *Speed* (best of 3, `resonant render`, Ryzen 9 9900X, 24 threads; before → after):

      | Score (8 s) | 1 thread | 4 threads | all |
      |---|---|---|---|
      | groove | 2.14 → 2.11 s | 1.61 → 1.33 s | 1.50 → 1.01 s (1.49×) |
      | hi-hat alone | 1.19 → 1.22 s | 1.22 → 0.79 s | 1.21 → 0.73 s (1.66×) |
      | crash and ride | 0.92 → 0.89 s | 0.91 → 0.74 s | 0.92 → 0.68 s (1.35×) |
    - *A core each* (later, for the stiffer hi-hat: 14 steps a sample on its 88² grid at the default tension).
      Six parts took 1.7 µs a step on six cores, but 2.5 on three, two to a core on its two hardware threads: and
      the pool kept its threads to a die, not to a core. Now each voice, and each helper of a split one, takes a
      core no other has for the block (`Pool::onOwnCore`), a voice on the die with the most free, a helper on its
      owner's. The bits are the same. `runtime/test/seats.cpp` (`seats_test`) checks that two threads never
      share a core and are put back after. On Windows only: on Linux, on CI's 2 cores (4 hardware threads), the
      same seats made a hi-hat on 4 threads 0.89 of one thread's time, where the test asks for under 0.8, and the
      native suite take an hour, not half. Why is not known; Windows kept to 2 cores gains as on 12.
    - *The kernel's rows and contact*, natively only: clang no longer checks for overlap before each row
      (`KIT_ROW`), and the hi-hat's pairs are solved a vector at a time. The contact rounds otherwise than before,
      so once the plates touch the samples drift apart, as they do for any change of rounding (the same kernels
      built for AVX-512 differ as much); the levels by band stay within 0.5 dB. In WebAssembly the vectorised
      contact was slower (the hat shut at 40²: 1.4× real time against 1.8×), so the page keeps the old loop, and
      its bits.
    - *Seconds of work a second of sound*, before → after (offline grids, strokes at 0.8, all 24 threads): the hi-hat
      1.8 → 1.15, the eight-piece kit 2.6 → 2.0; the kit on 4 threads 3.6 → 2.6.
    - *Tried for the hi-hat and left out*:
      - An implicit step (trapezoidal, conjugate gradients to 1e-6): 76 sweeps a sample at 88² against today's 14.
      - Its modes with contact at the rim: about the sweeps' own arithmetic (524 pairs by some 500 modes, each way).
      - The bending moments made once a cell and kept by row: 3 to 5% faster, for another rounding.
      - Softening only the grid's inaudible ripples (S·B·S, S a polynomial in the Laplacian): 1.4 times fewer steps,
        with four more passes in each and the tones 20 to 50 cents off.
13. **The Python API settled.** *(Done.)* Step 7's sketch, made consistent before anyone depends on it (a
    breaking change: `python/resonant/__init__.py`):
    - *One result.* `Session.render` and `Running.render` give a `Render`: `mix` (2, n), `stems` (with
      `stems=True`; else `None`), the `observations` and `inspections` taken in it, `rate`, `threads`,
      `unders`, `seconds`. Before, the mix or a `(mix, stems)` pair by a flag, and the rest in a dict
      (`sim.last`, now the last `Render`).
    - *One meaning a name.* `Running.inspect(times)` only scheduled, where `Session.inspect` renders and gives
      states: it is `Running.watch(times, pieces, states=True)` now, beside `watch` for pictures.
    - *Names checked where they are named.* A piece or setting the kit doesn't have is a `ValueError` from
      `add`, `set`, `strike`, `note`, `gesture`, `load_score` and the running render's methods, naming what is
      wrong and what there is. A piece's settings are its instrument's controls and `backend`, `mic`,
      `gridSize`, `simRate` (later `level` and `pan` too; what `Session::set` reads); a `set` event may name the master's `vol` and `room`.
      Before, an unknown piece failed at the render and an unknown setting was kept and ignored.
    - `Session.master_` is `master_settings`; `resonant.write_wav(path, audio, rate, bits)` writes the
      command's bytes (it uses it now); `resonant.__version__` (`python/pyproject.toml` reads it from there;
      `resonant --version`), and `py.typed` for type checkers.
    - *Checked.* `test_python.py`, `test_stepping.py`, `test_inspect.py` and `test_cli.py` on the new API, with
      tests of the `Render`, the names, `write_wav` and the version. Planted errors (`add` unchecked,
      `write_wav`'s channels swapped, a stretch's `Render` given every observation so far, `watch` ignoring
      `states`) each failed them.
    - *Cleaned up after* (an audit of the package and its binding): the binding lost what nothing used (`Run`'s
      kept stems flag, `hardware_threads`, its arguments' defaults and the score-reading fallbacks Python never
      reaches) and builds a result in one place for both a render and a step; the names any piece takes and the
      master's come from the engine (`ANY_PIECE_SETTINGS`, `MASTER_SETTINGS` in `resonant/session.hpp`, which
      `Session::set` uses too) instead of a copy in Python. `--pcm16` is gone (`--bits 16`: it mirrored the Node
      renderer's option). The command loads a score through `load_score`. `Session.score()` gives a copy;
      `observe` and `inspect` with no times say so; the types are spelled out for `py.typed`. CMake copies the
      package's Python files whenever one changes, not only when the module relinks (the tests could import a
      stale copy).
    - *Mistakes are errors* (later): a gesture, field or pitch the engine doesn't have, or a value out of its range,
      used to render as silence, or at full velocity. `runtime/src/score.cpp` now checks a score where it comes in
      (`resonant-render`, the Python module), against the controls, gestures and strings the engine is built with; the
      package's own name checks are gone. The engine's tests still hand it odd scores directly (a ride with a shape).
14. **Auto's solver.** *(Done.)* Where each piece runs and how finely, chosen for the whole kit at once from the room
    the CPU's threads and the GPU have and what each choice sounds like (`src/app/solver.js`).

    *Why.* The page played its CPU plates on small grids (crash and ride 28, hi-hat 32), and a grid's size is the
    plate or head it plays, not only its detail: the stiffness is per cell, so a coarser grid is a smaller, stiffer
    plate with fewer, higher partials. Against the fine grids the offline renders use (tuned to the recordings),
    with each CPU grid's cost on one thread (a Ryzen 9 9900X):

    | hi-hat, open | 500 Hz | 4 kHz | level | cost |
    | --- | --- | --- | --- | --- |
    | 32 (was the only size) | −40 dB | −10 | −10 | 1× |
    | 40 | −4 | −5 | −6 | 1.3× |
    | 48 | −6 | −7 | −5.5 | 1.7× |
    | 64 | −1 | −3 | −2 | 2.5× |

    The ride was 5.5 dB loud on 28, 2.8 on 44; the snare's CPU 64 lacks 10 dB at 8 kHz against its 88 (its wires),
    for 1.6× the cost on 88. The ride's excess goes with the stick, not the ride: on 28 a hard stick is 5.5 dB loud
    and a soft one 4 dB quiet (a hard crash too). Not the stroke sampled too narrow (the kernels widen any stroke to
    0.7 of a cell; scaling it to its true area, tried, made the hard ride 9.5 dB loud): a hard stroke's short
    impulse reaches the coarse plate's raised partials, a soft one's doesn't. So a finer grid is the cure, not a
    gain. A lower simulation rate, on the other hand, costs most pieces a decibel or two (the shaped drum and the
    bass more).

    *What a choice sounds like* (`src/app/quality.js`, made by `test/reference/make_quality.py` natively, on the GPU
    too): each piece's options, a backend and a grid size (crash and ride 28, 36, 44 on the CPU, 36, 48, 64 on the
    GPU; hi-hat 32, 40, 48 and 48, 64, 88; a size more on the CPU since step 15; snare 64, 72, 88 and 48, 64; the shaped drum 48, 64 on both), with err,
    the RMS over octave bands (125 Hz to 8 kHz) and two windows of its level's difference from the offline render
    in dB (a band capped at 20), and its CPU time relative to the piece's default; and what each lower rate adds to
    each piece. The kick, toms and strings have no sizes: the same wherever they run.

    *How it chooses.* A piece starts where it runs best (spec.prefer, the CPU while it has room), on its own grid
    size there (the table's `def`: on a CPU the cymbals' coarsest and the drum's 64; on the GPU the finest).
    Once a second, of the quiet voices (asleep: the rebuild cuts nothing off),
    the solver takes the one move that buys the most: err gained per thread used, weighted by how recently the
    piece was played (a quarter after 30 s), if it fits: on the CPU its cost under 0.75 of its share of a thread
    and the threads together under their cap; on the GPU only while it isn't overloaded (one more GPU voice costs
    about nothing: they run side by side, the slowest setting the pace). A CPU voice must have played its option
    two seconds first; its cost is its busiest load measured there, or a measured option's scaled by the table, or
    the instrument's estimate. So the snare goes to 88 on a CPU thread, and a CPU hi-hat to the GPU's 88 (3 dB from
    the reference against 10 on the CPU's best) where there is a GPU, else to the CPU's 40.

    *Overloaded* (the CPU's busiest thread over 0.9, or the threads together over 0.85, for three seconds; the GPU's
    batches over 95% of their sound's time for three): the CPU's busiest voice a size down, then (Auto) to the GPU;
    the GPU's finest grid a size down; with nothing left, the kit's simulation rate a step (48, 40, 32 kHz). What was
    stepped down stays at most there, what moved stays moved, until the engine choice changes (which puts back a
    rate the solver lowered): nothing goes back and forth. What the page fixes stays: a size set with the grid
    slider, a backend chosen with the engine buttons (the solver then only sizes), a rate chosen with its buttons.

    *Measured in the page* on the 9900X (CPU engine, the hi-hat on a thread of its own): busiest at 0.46 of the
    thread on 32, it went to 40 at its first quiet moment, peaked at 0.64 there and stays (48 sounds no better).
    A first limit of 0.6 kept it on 32. *Checked:* `test/unit/solver.test.js` (the rules and the table's shape),
    `test_real.py` (the hi-hat opens and shuts on every CPU size; the finer sizes come nearer the fine grid), and the
    GPU plays every size. *(Step 15 replaced the small, stiff plates this describes.)*

15. **Every grid plays the same plate.** *(Done.)* Played live on the CPU, every cymbal whistled: after the stroke
    a comb of a few dozen bare tones from 1 to 10 kHz, the hi-hat's bending down as it rang (a "laser"), where a
    cymbal rings as a dense wash. The cause was the plates' physics per cell: stiffness, losses (`s1` on the
    Laplacian, `s2` on the biharmonic) and the stretching (`vk`) were fixed per cell, so a coarser grid was a
    smaller, stiffer plate (step 14, *Why*), with a few tones far apart, and its losses, set for the fine grid's
    cells, damped all but a few. Auto's error (octave bands' levels) couldn't hear it.

    *Fixed:* each is scaled to the grid's cells against the grid the plate was tuned on (the offline renders'; the
    cymbal's 64, the hi-hat's 88: `R_TUNED`), from the plate equation discretised: the stiffness per step `mu` and `s1`
    as (R / R_TUNED)^2, `s2` and `vk` as its 4th power; and the
    hi-hat's GPU schedule compares its slopes per cell as the tuned grid's. The tuned grids play as before (the
    references and the GPU's 64 and 88 are unchanged); a coarser grid keeps the plate's tones and loses only those
    above its finest wave, and needs fewer steps a sample: in the page on one thread (a 9900X), a 52² crash or ride
    peaks at about half of it, a 56² hi-hat at 0.55, where a 40² hi-hat took 0.68 before. So the CPU options go
    up a size (crash and ride 28, 36, 44, 52; hi-hat 32, 40, 48, 56) and start a size up (36 and 40).

    *Measured* natively, flatness (the spectrum's geometric over its arithmetic mean, 1 to 6 kHz, 0.3 to 1.5 s
    into the ring; near 0 for bare tones) against the fine grid's (crash 0.056, ride 0.104, hi-hat 0.015):

    | grid | crash before → after | ride | hi-hat |
    | --- | --- | --- | --- |
    | 28 / 32 | 0.000 → 0.031 | 0.000 → 0.010 | 0.000 → 0.005 |
    | 36 / 40 | 0.001 → 0.131 | 0.001 → 0.064 | 0.000 → 0.018 |
    | 44 / 48 | 0.005 → 0.167 | 0.014 → 0.151 | 0.000 → 0.023 |

    The hi-hat's 500 Hz octave, where its lowest tones are, is within 1 dB of the fine grid's on every CPU grid (35 dB
    short before). Auto's error (`make_quality.py`) now adds how much more tonal an option rings than the reference;
    from 28 to 52 the crash goes from 9.8 dB to 1.6, the ride 13.7 to 1.7, the hi-hat from 32 to 56 10.6 to 3.7.
    *Checked:* `test_real.py` (every CPU grid from where Auto starts rings at least 0.4 of the fine grid's flatness;
    before, every one was a tenth or less; the finer grids come nearer the fine one in every octave),
    `controls.test.js` (the scaling), the frozen fixtures re-recorded for the CPU's new default grids.
16. **Rows padded to whole vectors.** *(Done.)* Timed by phase (cycle counters in a copy of `kit.c`, on the
    WebAssembly traces), a cymbal's sweep cost about 7.5 cycles a cell, a drum's 1.5, and the vector width hardly
    mattered (SSE alone 6–12% slower). The rows were short (a 36² cymbal's 23 cells on average, a 40² hi-hat's
    15), and most of a row ran in the vectorised loop's scalar remainder. Now every row loop of a step (the sweep,
    the finger's table, the coupling's passes and their halo rows) widens its span to whole vectors of `KIT_VW` cells
    (8 natively, 4 in WebAssembly), within its row (`KIT_PAD`). The cells added are outside the plate (mask 0,
    displacement 0) and every loop masks what it writes, so they stay 0. Rounded into the row's end and past it,
    a 36-cell row's tail reached the next row and updated its cells twice (the first try: the cymbal 6 dB off).
    - *Speed* (natively, one thread, a 4 s stroke, best of 1; before → after): the hi-hat 32² 9.1 → 10.0× real
      time, 40² 7.0 → 8.0, 56² 4.0 → 4.6, 88² 0.8 → 0.9; the crash 28² 24 → 36, 36² 24 → 28, 52² 12.7 → 15.8,
      64² 5.5 → 5.7. The kernels alone, on the traces: the snare 280 → 221 ms a second of sound, the cymbal (36²)
      322 → 237, the hi-hat (40²) 294 → 237; the drum's long rows barely moved. Tried and dropped: computing the
      biharmonic as the Laplacian of the stiffness-weighted Laplacian (one Laplacian a cell, not five) gained
      nothing, so the sweep is not bound by its arithmetic.
    - *One vector a round* (`KIT_ROW`, a loop pragma on every padded row loop): clang's loop went 4 vectors a round,
      32 cells, which a 24-cell row never reached. The hi-hat's kernel 239 → 212 ms, the cymbal's and the
      others' as before. What is left of the hi-hat's (on its 40² trace): the sweep 55%, the stretching's two
      passes 31%, the contact 10% (its squeeze film and loop 6, the contact solve 4). The step count leaves
      little: the bound used (k λ ≤ 3.6) is 5% in `mu` under the scheme's own (4).
    - *Checked:* against the WebAssembly traces from every checkpoint, as before (the drum −77 dB, the snare −38,
      the cymbal −41, the hi-hat −45); the fixtures re-recorded (the sums' order moved their rounding).
      `cpu.test.js`'s hard rolls are judged over 3.6 s, not 0.9: with the wash at zero damping the level can hold
      for a second and then fall again, either build (by stroke angle, from 1.4 to 2.3 s, 0.57 to 1.06), and
      with the padding the test's one stroke angle landed on 0.99; to 5 s every angle more than halves.
17. **Every grid plays the tuned grid's tones.** *(Done.)* Step 15 scaled the plates' stiffness per cell so that every
    grid plays the plate it was tuned on, but a grid's tones also depend on how the outline and the fields fall on its
    cells. Probed from the kernel itself (one explicit step on spaced impulses, `src/modal/modes.js`), the hi-hat's lowest
    16 tones on its CPU grids against the 88² grid's: 32² 3.4 to 5 semitones flat, 48² 1.5 to 1.8, 56² 0.5 to 1.4, 64²
    under 0.6; the cymbal's 28² 0.4 to 1.9 against its 64², the 36² default's lowest tone 2.1. The 40² hi-hat, the CPU's
    default, was worst: its lowest six tones 8 to 14 semitones flat. Its disc's centre falls on a cell corner, the four
    cells round it were the rod's hole (outside the plate), and the clamp's ring (rho 0.1 to 0.17, 0.84 to 1.43 cells
    from the centre there) held no cell, so the middle was free.
    - *The hole:* the hi-hat's plates have none now (the clamp holds rho < 0.17, the hole with it). Wherever the clamp's
      ring held cells before, nothing changes (the 88²'s tones to every digit, and the 32², 48², 56² and 64²'s); the
      40²'s lowest tones go from 8 to 14 semitones flat to 3.3 to 3.8, as its neighbours'.
    - *The factor:* `test/reference/grid_tune.js` finds, for each grid size, the factor on the stiffness per step that
      puts the plate's lowest 16 tones where the tuned grid has them (the median of their ratios), and writes
      `src/instruments/grid-tune.js`: the hi-hat's from 1.20 (32²) through 1.13 (40²) and 1.06 (56²) to 1 (88²), the
      cymbal's from 1.06 (28²) and 1.02 (36²) to 1 (64²). The controls read it by R (`tuneSource`: linear in R between
      the sizes, the end values past them), in the step count too, so both runtimes take it to the bit. Only the
      stiffness: the losses and the stretching keep their scaling per cell.
    - *Measured* natively (a soft open stroke, its strongest low peaks): the hi-hat's lowest tone on 32² went from
      284 Hz to 341, on 48² from 323 to 354, on 56² 331 to 347, on 64² 350 to 352, against the 88²'s 360. Within a
      grid the spread is left: the factor fits the median, so on 40² the lowest tones stay about a semitone flat and
      the 10th to 13th about as sharp.
    - *Tried and dropped first:* a 4th-order stencil (more accurate in the plate's interior). On a clean clamped disc it
      matched today's 88² on 56² at a quarter of the steps and cells, but on the hi-hat's disc the error is the
      outline's and the fields' (first order in the cell size, whatever the stencil): at equal accuracy it saved about
      1.5 times, less what each cell costs more.
    - *Checked:* `controls.test.js` (the factor, 1 on the tuned grids), the NumPy goldens remade (their parameters),
      the fixtures re-recorded, the modal tests on the plate without the factor (they compare the engines);
      `cpu.test.js`'s hard rolls judged by the fall to 5 s (the factor's stiffer 28² cymbal held its level from 0.5
      to 1.4 s, 0.86, and then fell to a quarter).
18. **The page's CPU hi-hat on 42².** *(Done.)* On 40², its size there until now, the open hat rang barer than on any finer
    grid. One stroke's flatness is within a factor of two either way (the wash is chaotic), so over 16 strokes: 40²
    0.010, 42² 0.022, 48² 0.030, 88² 0.030. Its loudest tones are no louder there; the gaps between them are emptier.
    - *What it isn't:* the stroke's place or strength, the microphone's place, or the stretching's strength (its running
      number is as near the plate's own on 40² as on 56²). The time step is part of it (40² at 6 steps 0.015), and
      how the disc falls on the cells another: at the same size and cost a wider disc filled the gaps some (0.017 to
      0.019, 14 for 13.5), but left no empty column between the two plates.
    - *So:* 42², held to 3 steps a sample as 40² was. Its own factor (step 17) would be 1.018, and a fourth step a third
      more work; at 0.978 it needs three, its tones some 70 cents lower. Flatness 0.017 to 0.023, about 0.7 of the
      88²'s. In the page (WebAssembly, one thread) 1.8× real time open and 1.65× shut, against 40²'s 2.0× and 1.8×.
      48² there is 1.08× and 0.99×: too slow to play live beside anything.
    - *Nothing finer changes:* 44², 48², 56² and 88² give the same bits, open, half-open and shut.
    - *Auto's table* (`make_quality.py`) takes the mean of 24 strokes for the hi-hat: of one, or of 8, the same option's
      err moved by a dB or more, enough to move the hat between the GPU and the CPU. The hi-hat's costs in it are the
      page's: natively 48² costs 1.3 of 42², in WebAssembly 1.66.
    - *Checked:* `test_real.py`'s wash test, now over eight strokes a grid.
## Offline speed

One command measures it, with nothing else running (`runtime/bench/offline.py`; how many threads, as arguments):

```
uv run python runtime/bench/offline.py
```

Seconds of time for a second of sound at 48 kHz, on the grids offline renders take, on a Ryzen 9 9900X (12 cores), before
the speedups of December 2026 and after:

| | all threads (24) | one thread | setup, once a render |
|---|---|---|---|
| all ten | 3.07 → 1.17 | 9.52 → 8.50 | 0.25 s |
| hi-hat | 1.39 → 1.07 | 5.15 → 4.23 | 0.05 s |
| ride | 0.60 → 0.50 | 1.67 → 1.53 | 0.03 s |
| crash | 0.53 → 0.44 | 1.45 → 1.29 | 0.03 s |
| snare | 0.72, 0.76 | 0.71 | 0.09 s |
| the others, each | 0.16 or less | the same | 0.03 s or less |

The bits are the same before and after, and for any number of threads. What made the difference (timed on the way, all ten
starting from 2.68: the old sharing out varied from run to run):

- *Cores, not threads* (step 12, "Which voices, which threads"): all ten from 2.68 to 1.50. Voices had asked for up to 24
  parts on 12 cores, and helpers' places went to threads that could not use them.
- *The microphone's sums* shared out over a split voice's parts, each its own delays: from 1.50 to 1.33.
- *The arrays' places.* Each was 64 KB, so the same cell of twenty of them fell in one set of the first cache, which holds
  twelve: `KIT_STAGGER` puts five cache lines between them (7 to 10% on one thread).
- *Reading less.* The hi-hat's two plates read their smooth shapes, which are the same, once (4%), and a band of rows
  where nothing touches skips the contact (3%).

Then the setup. Most of it was the two-head drums' models, their pictures, and the snare's wires, which are played for 75 ms
until they lie still. All of that follows from the drum's physics and the rate, so natively the last six drums are kept
(`drumMade`), and those a render needs are made side by side. In ms, for a render of 3 ms (so with the first blocks in it):

| | the first in a process | the same drums again |
|---|---|---|
| all ten, all threads | 438 → 300 | 262 → 72 |
| all ten, one thread | 508 → 475 | 335 → 149 |
| snare, one thread | 153 → 147 | 106 → 5 |
| kick, one thread | 110 → 106 | 34 → 1 |

A fit gains where it plays several strokes on one drum. A drum whose physics changed is made again, 4 to 16% faster than
before (the close mic's sums, on AVX2). About 80 ms of a process's first drum are the zeros of the Bessel functions.

Where a step of the hi-hat went on one thread before all this: the sweep 46%, the air 14%, the smooth part of the bending 14%,
stretching 13%, contact 7%, the microphone 5%.

Tried or worked out, and not taken:

- *One big implicit step a sample, by a sparse direct solver.* One plate's factor (2,348 cells) has 113,000 nonzeros by
  minimum degree (136,000 by nested dissection), so the two plates' solves take at least 10.5 µs a sample (blocks of that
  many numbers, streamed; SuperLU itself took 184), against about 43 for the five sweeps. But that step (the trapezoidal
  rule) puts 5 kHz 59 cents flat and 10 kHz 211. One that keeps them (6 cents at 10 kHz) solves in complex numbers, twice
  the data and four times the arithmetic: about what the sweeps take. The contact, the air and the stretching would have
  to do with one step a sample too, and a solve does not split over cores as a sweep does. It should win on much finer
  grids, where the sweeps need more steps.
- *AVX-512* (16 cells at a time): 4 to 6% once the arrays were moved apart, and other bits.
- *More shapes side by side* in the smooth part's sums, and *each gap worked out once* in the air's: nothing.

## Toolchain (Windows first, all per-user)

- LLVM clang for the native build: on Windows llvm-mingw (github.com/mstorsjo/llvm-mingw, per-user, in
  `%LOCALAPPDATA%\Programs`; no Visual Studio). CMake and Ninja from step 3.
- emsdk (Emscripten) builds the engine's WebAssembly, kernels included (step 9: wasi-sdk is no longer
  needed). On Windows without a `python` on PATH, install it with `uv run --no-project python emsdk.py
  install latest`; `build/runtime.js` finds emsdk's own Python through `$EMSDK`, and
  `test/unit/codegen.test.js` its clang (`$EMSDK/upstream/bin`: llvm-mingw's clang, also on PATH, lacks
  the WebAssembly target).
- Dawn, fetched by `build/dawn.js` into `.deps/`, pinned by hash (module 10): natively mmozeiko/build-dawn's
  DLL, which llvm-mingw links through `webgpu.h`; under Emscripten Dawn's `emdawnwebgpu` port. Node's tests
  use the `webgpu` package.
- Python through uv: nanobind and scikit-build-core.

## Risks

As written before the port; how each turned out is in italics.

- **The port is ~4,500 lines of careful numerics.** Model design, `eigh` and the grid-to-modes hand-over are
  where differences would hide. The differential tests per module are the defence, and they are why the
  JavaScript stays until step 4. *(They held: the C++ matched the JavaScript to the bit before it went.)*
- **Emscripten's AudioWorklet and threads.** The browser build avoids wasm threads on purpose, as above. If
  that changes (served pages, cross-origin isolation), the native threading can be reused.
- **The page's size.** *(Step 4: 2.2 MB, from 1.2 MB.)* The engine's two modules are inlined; the page's
  is the larger, with the GPU voices and emdawnwebgpu.
- **The GPU on Emscripten.** `emdawnwebgpu` is the newer of Emscripten's two WebGPU ports. Module 10 checked
  it in Node, on Dawn, against the JavaScript host to the bit; in a browser it is first checked in step 4. *(It was, and the page plays on it.)*

## Decided, and open

- Decided: C++ for the runtime; the instruments as generated data (`kit.json`, `kit_specs.inc`); `setParams`
  in the instrument language (module 9: done); the compiler stays in JavaScript at build time; messages as the engine's
  interface; no wasm threads in the browser; Dawn natively; tolerance-based references (step 2: checkpoints);
  Dawn prebuilt and pinned, natively mmozeiko/build-dawn's DLL (Dawn's own Windows release is a static MSVC
  library llvm-mingw can't link), and WGSL as templates the compiler writes (module 10). Node is not a host
  for rendering scores (step 10): it builds, and runs the WebAssembly's tests.
- Decided: the Python API (step 13): one `Render` from every render, names checked where they are named.
