# Resonant

A physically modelled band: drums, cymbals and hi-hat, kick and toms, an electric bass and an electric guitar.
Every sound is the instrument itself (a head, a plate, a string) simulated at audio rate and heard through a
virtual microphone or pickup. Nothing is a recording.

It plays live in the browser, on the GPU (WebGPU) or the CPU (WebAssembly), with every piece vibrating on screen.
The same engine also renders scores to WAV files, from the command line or from Python.

Each instrument's physics is written once, in a small checked language, and compiled to both a GPU kernel and C.

## Play it in the browser

```sh
npm install && npm run build      # needs Node 20+, emsdk, CMake and Ninja: see docs/development.md
cd dist && python3 -m http.server
```

Open <http://localhost:8000/resonant.html>. WebGPU needs a secure page, so serve it rather than opening the
file. The page shows the whole kit, with keys to play it:

| Key | Piece |
|---|---|
| J, K, L | kick, snare, hi-hat |
| ; and ' | crash and ride |
| U, I, O | the toms |
| F | the hi-hat's foot |
| Z to / | the bass, in E minor pentatonic |
| 1 to 0 | guitar chords (S mutes them) |

Hold shift to play softer. It also plays from MIDI (an electronic kit, or a keyboard for the bass and guitar),
plays songs live, and lets you change every control while it rings.

## Render from the command line or Python

The `resonant` package (`python/`) builds the engine natively, so for now it needs Node, CMake, Ninja and a C++
compiler (`docs/development.md`):

```sh
npm run build                                   # the instruments, compiled to C
uv venv ../resonant-env && uv pip install --python ../resonant-env ./python
resonant render examples/funk.json -o funk.wav --spectrogram funk.png
resonant pieces --controls                      # every piece, its gestures, and what each control does
```

A score is JSON: the pieces with their settings, then strokes, notes and chords at times in seconds, or patterns
at a tempo:

```json
{ "tempo": 100,
  "patterns": { "hihat": "x-x-x-x-x-x-x-x-",
                "snare": "----X--g-g--X---",
                "kick":  "X-----x-X-------" } }
```

From Python:

```python
import resonant
s = resonant.Session()
s.pattern({"kick": "X---X---", "snare": "--X---X-"}, tempo=120, repeat=4)
r = s.render(stems=True)
resonant.write_wav("beat.wav", r.mix, r.rate)
r.spectrogram("beat.png")
```

Renders are repeatable: the same score, backend and seed give the same samples. A mistake in a score is an error
that says what's allowed, never silence. MIDI files render too.

## Documentation

- [docs/headless.md](docs/headless.md): scores, gestures, patterns, MIDI, the command and the Python API, and
  how the kit compares with recordings of real instruments.
- [docs/instruments.md](docs/instruments.md): how each instrument works, how the kit plays together, and the
  known limits.
- [docs/development.md](docs/development.md): building, testing, the layout of the code, and what the tests
  establish.
- [docs/native.md](docs/native.md) and [docs/band-engine.md](docs/band-engine.md): the plans the engine was built
  from, step by step.

## License

MIT: see [LICENSE](LICENSE). The recordings the kit was tuned against are not part of this repository; their
measured numbers are, with their sources credited in `docs/headless.md`.
