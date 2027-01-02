# Resonant

A physically modelled band: drums, cymbals and hi-hat, kick and toms, an electric bass, an electric guitar and a
grand piano. Every sound is the instrument itself (a head, a plate, a string) simulated at audio rate and heard through a
virtual microphone or pickup. Nothing is a recording.

It plays live in the browser, the cymbals and hi-hat on the GPU (WebGPU) where there is one and the rest on the CPU
(WebAssembly), with every piece vibrating on screen.
The same engine also renders scores to WAV files, from the command line or from Python.

The engine is C++. The cymbals, the hi-hat and a drum of any shape have GPU kernels too, written by hand beside their C++ and
tested against it.

## Play it in the browser

Download `resonant.html` from the [releases](https://github.com/dyf/resonant/releases), or build it:

```sh
npm install && npm run build      # dist/resonant.html; needs Node 20+, emsdk, CMake and Ninja: see docs/development.md
```

Then open the file in your browser: everything is inside it, so it needs no server. The page shows the whole kit, with
keys to play it:

| Key | Piece |
|---|---|
| J, K, L | kick, snare, hi-hat |
| ; and ' | crash and ride |
| U, I, O | the toms |
| F | the hi-hat's foot |
| Z to / | the bass, in E minor pentatonic |
| 1 to 0 | guitar chords (S mutes them) |
| Z to / and Q to P, with the rows above them | the piano, when it is the piece on show; the space bar is its pedal |

Hold shift to play softer. It also plays from MIDI (an electronic kit, or a keyboard for the bass, guitar and piano),
plays songs live, and lets you change every control while it rings.

## Render from the command line or Python

Download the wheel for your system from the [releases](https://github.com/dyf/resonant/releases) (Windows or Linux,
x64, Python 3.11 or later) and install it:

```sh
pip install ./resonant-0.1.1-cp312-abi3-win_amd64.whl   # the file you downloaded
resonant render examples/funk.txt -o funk.wav --spectrogram funk.png
resonant render examples/piano.txt -o piano.wav
resonant pieces --controls                      # every piece, its gestures, and what each control does
```

The examples are in this repository, with [ten public-domain songs](examples/songs/README.md) from Bach to a tango. The wheels render on the CPU; to use the GPU (on Windows), build the package
from source ([docs/development.md](docs/development.md)). There is no build for Macs yet.

Music is written as plain text: bars, beats, and what each piece plays on them
([docs/notation.md](docs/notation.md)):

```
resonant 2
bar 4/4 100 x4
kick X | . 7 | X | .
snare . | X . . 3 | . 3 | X
hihat 77 | 77 | 77 | 77
```

A score can also be JSON, with every stroke, note and chord at its time in seconds.

From Python:

```python
import resonant
s = resonant.Session()
s.load_score("""resonant 2
bar 4/4 120 x2
kick X | . | X | .
snare . | X | . | X""")   # or a file's path
r = s.render(stems=True)
resonant.write_wav("beat.wav", r.mix, r.rate)
r.spectrogram("beat.png")
```

Renders are repeatable: the same score, backend and seed give the same samples. A mistake in a score is an error
that says what's allowed, never silence. MIDI files render too.

## Documentation

- [docs/notation.md](docs/notation.md): the music notation, a plain text of bars and beats that plays as a score.
- [docs/songs.md](docs/songs.md): making any number of songs from a seed, with their audio, to train on.
- [docs/headless.md](docs/headless.md): JSON scores, gestures, MIDI, the command and the Python API, and
  how the kit compares with recordings of real instruments.
- [docs/fitting.md](docs/fitting.md): fitting an instrument's physical values to recordings.
- [docs/architecture.md](docs/architecture.md): the parts of the engine, how a stroke becomes sound, and where to add an
  instrument.
- [docs/instruments.md](docs/instruments.md): how each instrument works, how the kit plays together, and the
  known limits.
- [docs/development.md](docs/development.md): building, testing, the layout of the code, and what the tests
  establish.
- [docs/history](docs/history): the plans the engine was built from, kept as a record.

## License

MIT: see [LICENSE](LICENSE). The recordings the kit was tuned against are not part of this repository; their
measured numbers are, with their sources credited in `docs/headless.md`.
