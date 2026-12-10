# The engine without the browser

Resonant is a simulator first. The browser page is one way to run it: in real time, with controls and a
picture. The same engine also runs headless in Node, as fast as the machine allows: a scene and a score go
in, a recording comes out, on the CPU or the GPU. This document says how the code is divided so that both
work, and what each part may depend on.

## What was in the way

The physics already ran anywhere: the generated WebAssembly (`src/cpu/core.js`), the modal engines
(`src/modal`, `src/kick`, `src/strings`) and the signal processing (`src/dsp`) never touched the page. What
made them a band did not:

- **Time was wall-clock time.** The page advanced the GPU voices in `requestAnimationFrame`, placed gestures
  in milliseconds plus an output delay, and kept the GPU a fixed time ahead of the sound card. A simulator
  counts samples: render the next N, with these events at these sample times, as fast as possible.
- **The mix lived in the audio worklet.** The master bus, the limiter, the room, the ring and port voices and
  the conversion to the sound card's rate were the `AudioWorkletProcessor` itself, using its globals
  (`sampleRate`, `currentTime`).
- **The band lived in the page script.** The voices, each piece's settings, building and rebuilding a voice,
  where a stroke lands, what a control change does: all in `src/app/main.js`, among the controls and drawing.
- **The GPU was looked up**, as `navigator.gpu`, not given.
- **Some things were not repeatable.** Strums and strokes from the keys scatter by `Math.random()`, and a
  new kick tuning waits for a timer.

## The layers

```
  physics      src/cpu/core.js, src/modal, src/kick, src/strings, src/dsp, src/engine, src/parts
     |         (generated kernels, modal engines, pickups and amps; no I/O, no clock)
  voices       src/cpu/sim.js         a voice simulating on the CPU (wherever it runs)
               src/core/voices.js     a playing instrument: gestures to engine events, grid and modes, sleep
               src/core/gpu.js        the GPU host: kernels, batches, read-back (given a WebGPU device)
     |
  band         src/core/mixer.js      the voices mixed: ring and port voices, levels, pans, the master bus
               src/core/session.js    the kit: pieces, settings, voices, gestures, control changes
               src/core/kit.js        the pieces of the kit and their defaults
     |
  drivers      src/core/offline.js    render a score: in-process, sample-timed, deterministic
               bin/render.js          the command line around it (WAV out, per-piece stems)
               src/cpu/worklet.js     the mixer inside an AudioWorklet (the realtime sound)
               src/app/*              the page: realtime clock, Auto, threads, controls, input, picture
```

Everything above the drivers runs in plain Node with no browser globals. The rule is tested: the headless
tests render every piece with nothing but Node's own globals, and nothing under `src/core`, `src/cpu`,
`src/modal`, `src/kick`, `src/strings`, `src/dsp`, `src/engine`, `src/parts`, `src/lang` or
`src/instruments` names `window`, `document` or `requestAnimationFrame`.

### The voices talk in messages

A CPU voice has two halves: the playing half (`src/core/voices.js`) turns gestures and controls into
messages, and the simulating half (`src/cpu/sim.js`) acts on them. In the browser the messages cross to the
audio thread or a worker; headless they are function calls into the mixer in the same thread. The protocol
is the same, so the code is: the offline renderer and the page run the same voices.

A GPU voice runs its batches through the GPU host and posts the samples to a ring voice in the mixer. In the
browser the batches keep a little ahead of the sound card; headless, the driver asks for each stretch, waits
for the GPU to finish it (`GpuEngine.settle()`), then mixes.

### What a driver gives the session

`new Session(env)`; env carries what differs between places:

| env          | browser                                   | headless                                  |
|--------------|-------------------------------------------|-------------------------------------------|
| `audio`      | the AudioWorklet node (`src/app/audio.js`) | the mixer, called directly                |
| `gpu`        | `GpuEngine` on `navigator.gpu`            | `GpuEngine` on Dawn (`webgpu` package), or none |
| `pool`       | worker threads for CPU voices             | none: the mixer runs them in turn         |
| `solver`     | modes solved in a Web Worker              | solved in the same thread                 |
| `place`      | Auto: CPU or GPU by measured load         | fixed: the score's choice                 |
| `random`     | `Math.random`                             | seeded                                    |
| `immediate`  | false: a kick retuning waits for the slider to settle | true: applied at once        |

### Time

A score's times are seconds of output. The offline driver renders in blocks of 128 samples (as the worklet
does, so the CPU voices take the same steps); before each stretch it hands the session the events due in it,
each with its time, and the voices place them at their sample exactly as they do live. Realtime, the page
gives a gesture the audio clock's time plus the one output delay (`src/app/clock.js`).

### What only realtime has

Auto (moving a voice to the GPU when the CPU is overloaded), the output delay that grows after a dropout,
worker threads, the CPU meter and the picture belong to the page. Headless, every piece keeps the backend the
score gives it for the whole render, so a render is repeatable: the same score, backend and seed give the
same samples on the same machine. (CPU and GPU differ from each other by rounding; the crash cymbal is
chaotic, so its difference grows.)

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

```
npm run build
node bin/render.js score.json -o out.wav [--backend cpu|gpu] [--stems dir] [--rate 48000] [--seconds 4]
```

Writes a 32-bit float stereo WAV of the mix after the master bus, and with `--stems` one mono WAV per piece
before its level and pan. `--backend gpu` needs Dawn's WebGPU for Node (`npm install webgpu`, an optional
dependency).

The C++ runtime renders the same scores natively, on the CPU, without Node (`docs/native.md`, module 9):

```
npm run build && npm run runtime
build-native/resonant-render score.json out.wav [--rate 48000] [--seed n] [--bits 16|24|32] [--stems dir]
```

## What changed to get here

- `src/app/voices.js`, `gpu.js` and `kit.js` moved to `src/core`; the mix moved out of the worklet into
  `src/core/mixer.js` (the worklet now only connects it to the sound card).
- The page holds a `Session` for its pieces, settings, voices, gestures and the GPU frame; what stays in
  `src/app/main.js` is the realtime driver (the output delay, Auto and its moves, threads) and the UI.
- The kick and toms on the CPU start a stroke at its own sample. They used to start it at the start of the
  simulation chunk it fell in, up to about 3 ms early; live, that was hidden in the jitter of the input.
- A GPU voice that was asleep places a gesture at its time, from the audio clock, like every other voice. It
  used to play it at once, ahead of the output delay the others keep.
- `GpuEngine.create()` takes the WebGPU entry point; `GpuEngine.settle()` waits for every batch read back.
- The voices draw random numbers from the session (`env.random`), and apply a kick retuning at once when the
  session says (`env.immediate`).

## Still to do

- **Control changes through the session.** The page applies its controls' changes itself (`apply()` in
  `src/app/main.js`, with its readouts); the offline renderer uses `Session.set`, which does the same from
  the controls' declarations. The page should call it too.
- **Dawn under Node, tested.** The GPU path is tested on the browser's WebGPU (`test/browser/test_offline.py`,
  where the browser is only the device); `test/unit/headless.test.js` runs it on Dawn when the `webgpu`
  package is installed, and skips otherwise.
- **Speed.** Headless, the voices take turns in one thread: the full kit with the cymbals on the grid runs at
  about half real time on the CPU. `worker_threads` (the realtime pool's protocol, with the driver waiting
  for each stretch) would put them side by side.
- **Observation.** Snapshots of a piece's field (displacement, energy), its active engine and modes at
  chosen times, beside the audio: the picture the page draws, as data.
- **MIDI files as scores.** The page's MIDI mapping (`src/app/midi.js`, the pieces' `gm` notes) already
  turns notes into gestures.
- **A native build.** Planned in `docs/native.md`: one C++ runtime, built natively (threads, Dawn, a Python
  module) and with Emscripten for the page.
