# The engine without the browser

Resonant is a simulator first. The browser page is one way to run it: in real time, with controls and a
picture. The same engine also runs headless, as fast as the machine allows: a scene and a score go in, a
recording comes out, on the CPU or the GPU. Headless, it runs natively (the C++ built for the machine): as a
command, and from Python. This document says how the engine is divided so that all of these work, and
what each part may depend on.

There is one engine: the C++ in `runtime/` (`docs/native.md`). The page (built for WebAssembly) and the native
build both run it; Node runs the WebAssembly only for the tests.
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
                                      C API: Dawn natively and in Node's tests, the browser's WebGPU in the page)
     |
  band         session.cpp (Mixer)    the voices mixed: ring and port voices, levels, pans, the master bus
               crew.cpp               natively, a slow grid's rows split across threads (docs/native.md, step 12)
               session.cpp (Session)  the kit: pieces, settings, voices, gestures, control changes
               instruments.cpp        the pieces of the kit and their defaults (from src/core/kit.js, built)
     |
  drivers      session.cpp (Offline)  render a score: in-process, sample-timed, deterministic
               tools/render.cpp       natively: build-native/resonant-render
               python/resonant/cli.py natively: the resonant command (resonant render, resonant pieces)
               python/module.cpp      natively, for Python: resonant._resonant (python/resonant: Session)
               engine/page.cpp        the page's module (engine-page.mjs): the session and the GPU in the
                                      page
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
the GPU to finish it, then mixes (`Offline::start`, `advance`, `again`, `mix`, `finish`: in the Node tests on
Dawn the wait is the event loop's, which is why the steps are separate).

### What differs between places

| | page | native (`resonant-render`, `resonant`, Python) |
|---|---|---|
| the mix | the audio worklet (`engine.wasm`) | in-process |
| CPU voices | voice threads, or the worklet | side by side on a thread pool (`--threads`); a slow grid's rows across up to six |
| the GPU | the browser's WebGPU | Dawn linked in, or none |
| modes | solved in the modes worker | solved in the same thread |
| placing | Auto: CPU or GPU by measured load | the score's choice |
| random | the session's generator, seeded from the clock | seeded |

### Time

A score's times are seconds of output. The offline renderer renders in blocks of 128 samples (as the worklet
does, so the CPU voices take the same steps); before each stretch it hands the session the events due in it,
each with its time, and the voices place them at their sample exactly as they do live. Realtime, the page
gives a gesture the audio clock's time plus the one output delay (`src/app/clock.js`).

### A score in the page

The page's Song control plays a score live (`src/app/player.js`), read by the same code (`runtime/src/score.cpp`,
`patterns.cpp`), so the same events at the same times. It doesn't sound the same to the sample: the page chooses where
each piece runs and how fine its grid is (a score's `backend`, `gridSize`, `simRate` and `rate` are passed over), its
random numbers are seeded from the clock, and the pedal, the foot, the finger and settings land to within about 20 ms
rather than on their sample. A voice holds four strokes at a time, so on the GPU, which is given them up to about 0.2 s
early, a roll faster than about 20 a second on one piece would lose some.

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

| gesture | played on | fields |
|---|---|---|
| `strike` | drums, cymbals | `vel` 0 to 1 (1 if not given); `where` [x, y]: near that spot, scattered; or `u` [x, y]: exactly there (the centre is [0, 0], the rim 1 from it) |
| `press` | drums, cymbals | `on`: a finger rests at `u`, or lifts; `rub` 0 to 1: how fast it moves |
| `pedal` | hi-hat | `value` 0 (open) to 1 (closed); `fast`, `follow`: how quickly the rod goes there |
| `foot` | hi-hat | `down`: the foot stamps the pedal (the chick), or lets it go |
| `note` | bass, guitar | `on`; `pitch` (a MIDI note: bass 28 to 63, guitar 40 to 86), or string `s` and `fret`; `vel`; `slide` |
| `chord` | bass, guitar | `on`; `frets`: one a string from the lowest, `null` for a string not played; `vel`; `up`: an upstroke; `mute`: a scratch, the strings held still under the fretting hand |
| `bend` | bass, guitar | `semis`, `vib`: semitones bent, and the vibrato's depth |

A score with a mistake in it doesn't play: a piece, setting, gesture or field that isn't there, a value out of its
range, a pitch no string has or a stroke that lands off its instrument is an error that says which event, and what
would be right (`runtime/src/score.cpp`):

```
event 3 (at 1.5 s): snare strike has no field 'velocty': it takes vel, where, u
```

### Patterns

A score can also say what each piece plays as a pattern, at a tempo, beside its events or instead of them
(`examples/patterns.json`):

```json
{
  "tempo": 100,
  "patterns": [
    { "repeat": 4, "play": {
      "hihat": "x-x-x-x-x-x-x-x-",
      "snare": "----X--g-g--X---",
      "kick":  "X-----x-X-------",
      "bass":  "E1! - . E1 G1 - . .  A1 - - . B1 - D2 ." } },
    { "play": { "crash": "X---", "kick": "X---" } }
  ]
}
```

- `patterns`: a list of sections, played one after another from 0 s, or for one section just its patterns
  (`{"snare": "----X---"}`). A section: `play`, and if wanted `repeat` (1), `steps` to a beat (4: sixteenths; 3:
  triplets), `swing` (0 to 1: how late every second step comes, at 1 as the last of a triplet) and its own `tempo` and `feel`.
- `tempo`: beats a minute, 120 if not given.
- `feel`: how far from exact a person plays it, 0 (the default: exactly as written) to 1; 0.5 is a good player, 1 a
  loose one. At 1 a piece is off the grid by about 13 ms (one standard deviation): 10 of its own, and 8 of a slow
  wander the whole band shares. Never by more than 0.3 of a step, so steps stay in order. Strokes and notes vary in
  strength by about 13%, and are 8% harder on the beat and 8% softer between. At 0.5, half of all that. The score's
  `seed` (or `--seed`) decides it, so a render repeats; another seed is another take. Where a stroke lands is
  scattered with or without it. (The amounts are chosen by judgement, not measured from players.)
- A drum's or cymbal's pattern is a character a step: `x` a stroke (velocity 0.7), `X` an accent (1), `g` a ghost note
  (0.3), `1` to `9` a velocity in tenths, `-` or `.` nothing. Each lands where the piece's player hits.
- The bass's and the guitar's is a word a step: a note (`E1`, `F#2`, `Bb1`; C4 is middle C), or on the guitar a chord
  (`(Em)`, `(G)`, `(A5)`, `(Am7)`, `(D9)`: the shapes in `src/instruments/strings.js`), with `!` for an accent; `-`
  holds it on, `.` lets it go. A chord can also be its frets, one a string from the lowest, `x` for a string not
  played: `(x-x-7-9-10-8)` is an A minor on the guitar's thin strings. Any frets on the neck are taken, also ones no
  hand could reach (a hand spans about four or five); on the bass it is four strings.
- `x` is a scratch: the strings of the chord or note before it, strummed muted (`x!`: harder). The strumming hand swings
  down on the beat and up between, so chords and scratches on odd steps of a beat are upstrokes.
- Spaces and `|` are only for reading. A shorter pattern repeats to fill the section's longest, and must fit it a
  whole number of times (so a miscounted bar is an error).

They become events (`runtime/src/patterns.cpp`) before anything plays.

Natively (`docs/native.md`, modules 9 and 10):

```
npm run build && node build/runtime.js native
build-native/resonant-render score.json out.wav [--backend cpu|gpu] [--rate 48000] [--seed n] [--bits 16|24|32] [--stems dir] [--threads n]
```

Writes a stereo WAV of the mix after the master bus (32-bit float unless `--bits`), and with `--stems` one
mono WAV per piece before its level and pan. `--threads`: how many threads render the voices, each block
(default: one per hardware thread), and a grid voice too slow for its share has its rows split across up to six of
them. The voices are mixed in their order after, and a split grid adds up its sums in a fixed order, so the output
is the same for any count (`docs/native.md`, steps 6 and 12).

With the Python package installed (below), the same as a command, with the same bytes as `resonant-render`:

```
resonant render score.json|song.mid [-o out.wav] [--backend cpu|gpu] [--stems dir] [--rate 48000] [--seconds s] [--seed n]
                [--bits 16|24|32] [--threads n] [--spectrogram out.png]
resonant midi song.mid [-o score.json]
resonant pieces [--controls | --json]
```

`resonant pieces --controls` lists every piece with its gestures and its controls: each control's range and what its
two ends sound like (or a choice's options), the value the piece starts at, and a sentence on what it does, with real
units where there are any (the kick's tuning moves its thump from 35 to 38 Hz; its port is a hole in inches). `--json`
gives the same as data: each control's `label`, `ends`, `options` and `option_labels`, `default` (the instrument's),
`value` (the piece's) and `about`; from Python, `resonant.instruments()` and `resonant.pieces()`. The page shows the
same sentence when the pointer rests on a control. Each one is the control's `about` in `src/instruments`.

### MIDI files

A Standard MIDI File plays as a score: `resonant-render`, `resonant render` and Python's `load_score` take one
where they take a score, and `resonant midi` (or `resonant.midi_score`) writes the score it makes, for editing. Its notes become gestures the way the page plays live MIDI (`src/app/midi.js`,
with the pieces' `gm` notes and `cc` controllers in `src/core/kit.js`): channel 10 plays the drums by the
General MIDI drum map (a strike lands where the piece's player hits, scattered, unless its note names a spot: a
rim shot, the bell), channel 2 the guitar and every other channel the bass, by pitch; the pitch wheel bends two
semitones either way and the mod wheel adds vibrato; a note no string or piece plays is left out, and how many is said; the foot controller (4) moves the hi-hat's pedal, and the
pedal note (44) is a quick chick. Times follow the file's tempo map (or SMPTE frames). The kit is the pieces it
plays, with their defaults: add settings to the written score to change them.

### Seeing the sound

`resonant render --spectrogram out.png` (from Python, `r.spectrogram("out.png")` on a render with `stems=True`) draws
what was rendered: the mix, then a strip a piece, in the kit's order, on one time axis; frequency goes up, in octaves
from 30 Hz to 16 kHz, and louder is darker. Each strip is drawn against its own loudest (70 dB from dark to nothing),
so a quiet piece still shows; how loud it is is written beside it. The ticks over a piece's strip are its strokes and
notes, taller for a harder one. `python/resonant/picture.py` needs only NumPy.

The command also prints each piece's level in dB (`r.levels()`): `loud`, the RMS of its loudest 0.4 s, and `peak`, both
at its level in the mix and before the master, so the pieces compare with each other; and the hits and notes that made
no sound (under -70 dB for the 0.1 s after them: one that comes while the piece still rings is not caught).

### From Python

The same renderer as a module (`docs/native.md`, step 7). `npm run runtime` builds it into
`build-native/python` when the project's `.venv` has nanobind (`uv sync`), for the tests. `uv pip install --python
<env> ./python` installs it as the package `resonant` into an environment of its own (`python/pyproject.toml`;
`--config-settings=cmake.define.DAWN_DIR=...` for the GPU): not the tests' `.venv`, where it would shadow that build.

```python
import resonant
sim = resonant.Session(threads=8)                # rate, backend, seed: the score's unless given
sim.load_score("examples/groove.json")           # or sim.add("snare", tension=0.8) and events:
sim.set("snare", tension=0.85, at=2.5)           # set, strike, note, gesture (any of a score's)
sim.strike("snare", velocity=0.9, at=3.0)
sim.pattern({"hihat": "x-x-x-x-"}, tempo=100, repeat=2, at=3.5, feel=0.5)   # at: else where the last ended
r = sim.render(seconds=6, stems=True, observe=[3.0, 3.1])   # a Render: r.mix (2, n) float32, r.stems {piece: (n,)}
sim.observe("snare")                             # [Observation(t, engine, modes, u, e, strings, ...)]: r.observations
resonant.write_wav("out.wav", r.mix, r.rate)     # resonant render's bytes (bits=32, 24 or 16)
r.spectrogram("out.png")                         # the sound as a picture; r.levels(): how loud each piece is
```

Each render plays the score from the start: the same bytes as `resonant-render`'s. A `Render` holds the mix, the
stems (with `stems=True`), the observations and inspections asked for, the rate, the threads used and `unders`
(GPU batches that came late). A mistake in the score (above) is a `ValueError` where it is made (`add`,
`set`, `strike`, ..., `load_score`), not at the render, but for a stroke off its instrument: a piece's settings are its instrument's controls
(`resonant pieces --controls`) and `backend`, `mic`, `gridSize`, `simRate`; a `set` event may name the
master's `vol` and `room` too. On the CPU an offline render gives the snare and the cymbals finer grids than the
page plays live (`grid.fine` in `src/instruments`, else the GPU's grid: snare 88, hi-hat 88, crash and ride 64; the GPU plays the
hi-hat on 48 live, finer grids being too slow for real time since it was stiffened);
`gridSize={"cpu": 32}` chooses another. An observation is a piece's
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
    a = run.render(0.5)                          # a Render of the next 0.5 s (whole blocks of 128 samples)
    run.observe("snare")                         # its picture now
    run.set("snare", tension=0.9)                # at=None: now; set, strike, note, gesture as on the session
    run.strike("snare", at=run.now + 0.1)
    run.watch([1.0, 1.2])                        # pictures to take on the way: in the Render that passes them
    run.watch([1.0, 1.0 + 1 / 48000], states=True)   # states (Inspection) instead; all also in run.observations,
                                                 # run.inspections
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
  goldens, golden spectra and the reference renders (`test/reference`).
- `test/native`: the native build against the WebAssembly one (`wasm_render.mjs`, the test build), its GPU, its threads
  (the same bytes for any count, a grid split by rows included; the crew's late helper, `runtime/test/crew.cpp`),
  the Python module (the renderer's bytes; the session's scores;
  observation), the `resonant` command (the renderer's bytes, its options), and MIDI files (`test_midi.py`:
  files written byte by byte, the score each makes, and that they render as it).
  `test_real.py` holds the kit to what real instruments measure (below).
- `test/browser`: the page.

### Against real instruments

The defaults and the controls' ranges were set against recordings of real kits, basses and guitars, from
https://github.com/sfzinstruments: Naked Drums (Wilkinson Audio, CC-BY 4.0), Virtuosity Drums (Versilian Studios and
Karoryfer Samples, CC0), and Karoryfer's Black and Blue Basses and Black and Green Guitars (CC0). The recordings are not in this repository; these are the numbers read from them, with what the kit does now
(one stroke at 0.7, an offline render):

| | real | here |
| --- | --- | --- |
| Kick, its loudest tone in the first 0.2 s (the one it was fitted to; Virtuosity's 83–85 Hz) | 30–39 Hz | 35 Hz (35–38 over the tuning) |
| Kick, 60 dB down at 63 Hz | 0.9–2.5 s | 1.7 s |
| Snare, its note | 218–268 Hz | 231 Hz (144–303) |
| Snare, 60 dB down at 250, 500 Hz, 1, 4 kHz | 0.2–2.4, 0.2–2.7, 0.4–0.9, 0.2–0.7 s | 1.2, 1.5, 0.2, 0.2 s |
| Snare's buzz at 4, 8 kHz, from 0.1 to 0.2 s, under its first 0.3 s | 29–34, 31–39 dB | 28, 29 dB |
| Toms 10″, 12″, 16″ | 128, 101, 49 Hz | 137, 110, 57 Hz |
| Toms, 60 dB down at the note | 1.5–5 s | 2.2, 2.6, 4.4 s |
| Kick's click at 4, 8 kHz, under its note | 15–17, 17–20 dB | 26, 27 dB (24, 23 at full force) |
| Kick's click at 2, 4, 8 kHz, from 10 to 30 ms, under its first 0.3 s | 31–43, 25–58, 30–77 dB | 31, 29, 35 dB |
| Kick's click at 8 kHz, from its first 30 ms to the next 70 | falls 15–30 dB | 25 |
| Toms' stick at 4, 8 kHz, under the note (from over the kit) | 20–34, 32–44 dB | 20–26, 25–32 dB |
| Toms' highs, 60 dB down at 4 kHz (from over the kit) | 0.4–0.46 s | 0.18–0.36 s |
| Hi-hat closed, half, open (4 kHz) | 0.3–0.5, 1.6–1.9, ~5 s | 0.35–0.5, 2.4, 3.9 s |
| Hi-hat closed, 250 Hz from 0.3 to 0.6 s, under the stroke's loudest octave | 41–69 dB | 61–76 dB |
| Crash at 1, 4, 8 kHz | 4.7–5, 2.5–3.4, 1.7–2.5 s | 5.1, 3.4, 2.6 s |
| Ride at 1, 4, 8 kHz | 7–23, 4–8, ~2 s | 10, 3.7, 1.7 s |
| Ride at 8 kHz, from its first 30 ms to 0.1–0.3, 0.3–1, 1–2.5 s | falls 14–17, 25–30, 42–47 dB | 9, 22, 48 |
| Crash at 125 Hz, from 0.1 to 0.3, 0.3 to 1 s, under its first 0.3 s | 31–43, 33–50 dB | 28, 39 dB |
| Ride at 125 Hz, the same | 37–46, 40–47 dB | 33, 39 dB |
| Guitar at 1, 4 kHz (low E) | 2.8–5.8, 1.2–2.4 s | 4.6, 1.3 s |
| Guitar's 5th to 9th overtones, over the six strings | fall 9–29 dB a second | 13–19 |
| Guitar's notes, the six strings' average | fall 8.9 dB in the first second, 11.2 in the next two | 8.5, 12.1 |

The cymbals lose their highs to the air with a loss that grows as the frequency's square (`s2` in
`src/instruments/cymbal.js`), as a plate does through its coincidence frequency: that is round 8 kHz for a ride, so
its highs fall fast at first and its octave below rings on, while a thin crash's is above the highs that matter.
Their lowest tones hardly sound: the air runs round the rim from one face to the other, so below some 200 Hz the mic
hears less and less of them (`cancel` in the same file). Until then the lows were up to 16 dB over real cymbals'.
A hi-hat's plates are held only at their middles, the top on its clutch's felts, so their rims swing free and
chatter against each other: that is a real hat's sizzle, the shimmer that rings on after the crash's and ride's
washes. (Until December 2026 the plates' rims were pinned, as every grid's edge was, and the plates barely touched
but where the pedal pressed them.) A free rim needs a ring of cells outside the plate (`edge: 'free'`, built by
`src/engine/grid.js` and `runtime/src/grid.cpp`) and brass's Poisson ratio in the bending (0.3: the plate equation
had only the Laplacian's square, which a free edge lets sag at no cost). The rims are uneven too, a few tenths of a
millimetre round their circle, so they meet in scattered places. Set free, the plates' lowest tones fell 1.4 octaves,
so they are 4.7 times as stiff as the cymbal's (`STIFF` in `src/instruments/hihat.js`): their lowest tones are
two-lobed bends at 180–250 Hz, then a group at 400–450 Hz. That takes 19 steps a sample on 88² (7 before), too
slow for real time on the GPU, which plays 48² live (6 steps). Compared against Karoryfer's The Hat With The Phat
(CC0, a 20″ pair: closed, loose, sizzle, open), 60 dB down at 1, 4, 8, 16 kHz (here an offline render, one stroke
at 0.7):

| | real | here |
| --- | --- | --- |
| Closed (pedal 0.85, 1 here) | 0.65, 0.73, 0.60, 0.40 s | 0.34–0.49, 0.44–0.51, 0.41–0.44, 0.39 s |
| Loose (pedal 0.6) | 1.8, 1.3, 1.1, 0.9 s | 1.3, 2.4, 1.7, 1.4 s |
| Sizzle, open (pedal 0.15, 0) | 2.8–7.9, 2.2–3.1, 1.7–1.8, 0.7–1.4 s | 2.7–2.8, 3.6–3.9, 3.3–3.6, 2.1–2.3 s |

Still short of the real ones:
- The kick's beater bounces on the head 100, 150 and 200 ms after the blow, where the recording has one long thump, and
  after 0.2 s it is too quiet. From 1.4 to 2.8 kHz a hard stroke is about 10 dB short of the recording.
- The kick's tuning hardly moves its note, since the beater rests on the head and outweighs it; and unmuffled (`damp` 0) it
  has no recording to compare with: the recorded ones all have something in them.
- From in front, the kick's middle (above 200 Hz) is stronger than the recorded outside mic's by 10 to 20 dB. That mic was a
  "sub" mic, very likely a loudspeaker's cone, which hears little up there; the kit's is an ideal one.
- The snare's buzz is still 3 to 6 dB too loud at 4 and 8 kHz before 0.1 s (after that it dies within a dB or two of recorded ones, since
  its wires lose some of each slap), and round 1 kHz the head falls too fast at first, though its level is right from
  0.2 s on. Struck very softly, its 250 and 500 Hz ring on some 15 to 20 dB louder than in the one recorded snare
  we have soft strokes of. On the 64² grid the page plays, there is almost nothing at 16 kHz. With the snares off, its head has
  too little above 2 kHz and rings too long at 250 Hz to 1 kHz. Real wires lie on the bottom head; ours press on the
  one the stick hits.
- The ride's highs fall too slowly in their first tenth of a second (above); from 0.3 s they fall as real ones do.
- The guitar's low strings lose their highest overtones a little early.
- The closed hi-hat's lows are too quiet since it was stiffened: its 250 Hz octave is 61–76 dB under the stroke's
  loudest from 0.3 to 0.6 s, where real ones are 41–69 dB under. Its stroke has too much from 500 Hz to 2 kHz and too
  little at 16 kHz (each about 10 dB outside three real kits), and pressed hard (pedal 1) its 1–2 kHz is barer than
  theirs. It rings as long as two of the kits' now, and shorter than The Hat With The Phat (a 20″ pair).
- Half-open and open, the hi-hat's highs are barer than real ones': above 2 kHz a real hat's wash is near noise.
- The hi-hat's highs ring too long: half-open, 2.4 s at 4 kHz against 1.3, and open its 16 kHz 2.1–2.3 s against
  0.7–1.4.
- The crash's and ride's rims are still pinned, as the hi-hat's were. Set free (December 2026), they came no nearer
  the recordings and cost about twice as much, so they stayed pinned.
- The crash's first 30 ms has 3 to 9 dB too much from 2 to 8 kHz, and from 10 to 100 ms 5 to 9 dB too little at
  500 Hz. The ride's stroke is 7 dB short at 16 kHz.
- On the 36² grid the page plays them on without a GPU, the crash and ride have almost nothing at 16 kHz.
- On 88², the hi-hat's 19 steps a sample leave single floats short: a stroke's first 2 ms differ by −50 dB between
  builds (native, WebAssembly, the GPU), where the cymbals' differ by −82 (`test/native/test_render.py`).

`examples/song.json` plays every piece, exactly on the grid: `resonant render examples/song.json --spectrogram song.png`.
`examples/funk.json` does too, swung and with `feel` 0.5.

## Speed

The groove (8 s) renders natively in 1.01 s on all threads (about 8 times real time), against 1.50 s with a
thread a voice: step 12 splits the slowest voice, the hi-hat, by rows (`docs/native.md`, step 12, measured on a
Ryzen 9 9900X). Those are at the grids the page plays live, before the hi-hat was stiffened (above): it takes
2.1 times the work since. `examples/groove.json` run to 8 s on those grids went from 1.39 s on all threads to 1.98
(3.05 to 4.65 s on one), and the hi-hat alone from 1.34 to 2.87 s, best of 3. An offline render now takes the finer ones (above),
at about a third of the speed: `examples/groove.json` (6 s) in 2.9 s, against 1.0 s; `gridSize` has the old ones back.
Since the hi-hat's rims were set free and it was stiffened 4.7 times (December 2026: 19 steps a sample on its offline
88²), the groove takes 13.2 s offline (best of 2, 24 threads); `gridSize={"cpu": 48}` on the hi-hat plays it at the
GPU's live size.
