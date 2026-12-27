"""resonant: the kit's engine for Python (docs/native.md, step 7), the native build behind the page and resonant-render.

    import resonant
    sim = resonant.Session(rate=48000, backend="cpu", seed=1, threads=8)
    sim.load_score("examples/groove.json")          # or add pieces and send events
    sim.set("snare", tension=0.85, at=2.5)
    sim.strike("snare", velocity=0.9, at=3.0)
    r = sim.render(seconds=6)                        # a Render: r.mix, numpy (2, n) float32; stems=True for r.stems
    resonant.write_wav("out.wav", r.mix, r.rate)
    obs = sim.observe("snare", at=[3.0, 3.1])        # its field u, glow e, engine, mode count at those times

A session is a score (docs/headless.md): its pieces with their settings, the master, and timed events. Each render
plays it from the start, so the same score and seed give the same samples, whatever the thread count. A mistake (a
piece, setting, gesture or field there isn't, a value out of its range, a pitch no string has) is a ValueError where it
is made (add, set, strike, ..., load_score); only a stroke that lands off its instrument waits for the render.
"""
import copy
import json
import warnings
from collections.abc import Sequence
from dataclasses import dataclass, field
from os import PathLike

import numpy as np

from . import _resonant, picture
from . import beats as _beats
from . import compare as _compare
from .compare import Comparison, Sound

__version__ = '0.1.0'   # (python/pyproject.toml reads it from here)

__all__ = ['Session', 'Running', 'Render', 'Observation', 'Inspection', 'pieces', 'instruments', 'physics', 'midi_score', 'notation_score', 'standard_notation',
           'write_notation',           'compare_scores', 'Comparison', 'Sound',           'write_wav', 'has_gpu', '__version__']

has_gpu: bool = _resonant.has_gpu   # built with the GPU (Dawn); a machine without an adapter still has none


def pieces() -> list[dict]:
    """The kit's pieces: [{id, instrument, name, gain, preset, spots, strings}] (gain: its level in the mix; spots: its
    named places, {name: (x, y)}; strings: their open pitches, as MIDI notes)."""
    return _resonant.pieces()


def write_wav(path: str | PathLike, audio: np.ndarray, rate: float, bits: int = 32) -> None:
    """A WAV file, byte for byte as `resonant render` and resonant-render write it. audio: (channels, n), or (n,) for
    one channel (a stem); bits 32 (float), 24 or 16 (PCM)."""
    if bits not in (16, 24, 32):
        raise ValueError(f'bits is 16, 24 or 32, not {bits!r}')
    a = np.asarray(audio, dtype=np.float32)
    if a.ndim == 1:
        a = a[None, :]
    if a.ndim != 2 or a.shape[0] < 1:
        raise ValueError(f'audio is (channels, n) or (n,), not {a.shape}')
    data = _resonant.wav_bytes([np.ascontiguousarray(c) for c in a], int(rate), bits)
    with open(path, 'wb') as f:
        f.write(data)


# The engine checks what it is given (resonant/score.hpp): a ValueError says what is wrong and what would be right.
# Called where each thing is named, so the mistake shows there and not at the render.

def _check_event(e: dict) -> None:
    _resonant.check_event(json.dumps(e))


def _check_settings(piece: str, settings: dict) -> None:
    _resonant.check_settings(piece, json.dumps(settings))


def _is_notation(text: str) -> bool:
    """Whether the text's first word, past comments, is the notation's."""
    lines = (line.strip() for line in text.lstrip('\ufeff').splitlines())
    return next((line for line in lines if line and not line.startswith('#')), '').startswith('resonant')


def midi_score(data: bytes | str | PathLike) -> dict:
    """A MIDI file (its bytes, or a path) as a score, the way the page plays live MIDI (src/app/midi.js): channel 10
    by the General MIDI drum map, channel 2 the guitar, the others the bass; the foot controller moves the hi-hat's
    pedal, the pitch wheel bends and the mod wheel adds vibrato. Times in seconds by the file's tempo map."""
    if not isinstance(data, (bytes, bytearray)):
        with open(data, 'rb') as f:
            data = f.read()
    return json.loads(_resonant.midi_score(bytes(data))[0])


def notation_score(text: str) -> dict:
    """A text in the music notation (docs/notation.md) as the score it plays: its kit, its events, its seconds."""
    return json.loads(_resonant.notation_score(text))


def standard_notation(text: str) -> str:
    """The same music in the notation's one standard spelling: two texts that say the same come out the same."""
    return _resonant.standard_notation(text)


def write_notation(score: str | PathLike | dict, tempo: float | None = None, metre: str | None = None) -> str:
    """A score that has only times (a path or dict as load_score takes) written in the notation: in bars and beats, each sound on
    the coarsest steps that explain when it is played, and what is left as milliseconds. A MIDI file's bars are its own, unless
    a tempo (beats a minute) or metre ('3/4') is given; another score's are found from its times, at that tempo and metre if
    given: say the tempo if you know it, since a found one can be twice or half what a person would count
    (docs/notation.md). What the notation can't say is left out, with a warning."""
    if tempo is not None and not 10 <= tempo <= 1000:
        raise ValueError(f'a tempo is 10 to 1000 beats a minute, not {tempo!r}')
    if metre is not None:
        n, slash, unit = metre.partition('/')
        if not (slash and n.isdigit() and unit.isdigit() and 1 <= int(n) <= 64 and int(unit) in (1, 2, 4, 8, 16, 32)):
            raise ValueError(f"a metre is beats in the bar / what a beat is ('4/4', '6/8'), not {metre!r}")
        metre = (int(n), int(unit))
    s, own = Session(), None
    if not isinstance(score, dict):
        with open(score, 'rb') as f:
            data = f.read()
        if data[:4] == b'MThd' and tempo is None and metre is None:
            own = json.loads(_resonant.midi_score(data)[2])
    s.load_score(score)
    if tempo is None and isinstance(score, (dict, str, PathLike)) and s.pattern_tempo is not None:
        tempo = s.pattern_tempo
    events = sorted(s.events, key=lambda e: e['t'])
    last = max((e['t'] for e in events), default=0.0)
    if own:
        given = _beats.bars([b['t'] for b in own], [(int(b['beats']), int(b['unit'])) for b in own[:-1]], 0.001)
    else:
        given = _beats.find({'events': events}, _compare.sounds(s.kit, events, last), tempo, metre)
    t, end = given['start'], None
    for b in given['bars']:   # what is never let go rings to the end of the bar the last thing is in
        t += 60 * b['beats'] / b['tempo']
        if end is None and t > last + 1e-6:
            end = t
    while end is None:
        given['bars'].append(dict(given['bars'][-1]))
        t += 60 * given['bars'][-1]['beats'] / given['bars'][-1]['tempo']
        end = t if t > last + 1e-6 else None
    given['bars'].append(dict(given['bars'][-1]))   # (one more: the last thing may be early for it)
    whole = {'kit': s.kit, 'events': events, 'master': s.master_settings, **({'seed': s._score_meta['seed']} if 'seed' in s._score_meta else {})}
    text, left_out, _, _ = _resonant.write_notation(json.dumps(whole), json.dumps({**given, 'end': end}))
    if s.left_out:
        left_out['notes nothing in the kit plays'] = s.left_out
    if left_out:
        warnings.warn('the notation leaves out ' + ', '.join(f'{what} ({n})' for what, n in left_out.items()), stacklevel=2)
    return text


def compare_scores(truth: str | PathLike | dict, guess: str | PathLike | dict, tolerance: float = 0.05) -> Comparison:
    """How far a guessed score is from the true one, by what is heard: .distance is 0 for the same sounds and 1 for nothing
    in common; .f, .precision, .recall, .pieces() and .confusions() say where it went wrong (docs/notation.md). Each is
    a path or dict as load_score takes, or a text in the notation itself. tolerance (s): how far apart in time two
    sounds can be and still be the same one."""
    def heard(x):
        s = Session().load_score(notation_score(x) if isinstance(x, str) and '\n' in x else x)
        end = s.seconds if s.seconds is not None else max((e['t'] for e in s.events), default=0) + 2
        return _compare.sounds(s.kit, s.events, end)
    return _compare.compare(heard(truth), heard(guess), tolerance)


def instruments() -> list[dict]:
    """The instruments: [{id, name, kind, gestures, controls}]. Each control: {id, kind (slider, choice, hold),
    default, min, max, options, option_labels, label, ends, about}: ends is what a slider's two ends sound like (a
    hold's second is its button's text), about what the control does, with real units where there are any. A piece
    may start some controls elsewhere: pieces()' preset."""
    return _resonant.instruments()


def physics(piece: str, **settings) -> dict[str, dict]:
    """The physical values a piece (any but `drum`) plays with, its settings given: {id: {value, unit, min,
    max, about}}. value: a number, or a list of them. A piece takes others by the same names: add(piece,
    physics={'fB': 200, 'mount': [0, 4, 3]}), over what its controls make of them."""
    return {f.pop('id'): f for f in _resonant.physics(piece, json.dumps(settings))}


@dataclass
class Observation:
    """A piece's picture at time t, what the page draws of it then (its sim sends one every 12 blocks: 32 ms at
    48 kHz; this is the latest by the end of the 128-sample block t falls in)."""
    t: float
    piece: str
    backend: str
    engine: str            # grid, modes, asleep, ...
    asleep: bool
    modes: int             # modes in use (the kick, toms, strings), else 0
    load: float            # simulating time over audio time, as last reported
    u: np.ndarray | None = None    # (G, G) displacement on the grid, row by row; None without a grid picture
    e: np.ndarray | None = None    # (G, G) energy (the picture's glow)
    strings: list[tuple] = field(default_factory=list)   # [(fret, y)]: a string instrument's strings
    beater: tuple | None = None    # the kick: (contact force, the beater's position)


@dataclass
class Inspection:
    """A piece's own state at time t (docs/native.md, step 10): what its sim holds at the sample a stroke at t would
    start on, not a picture of it. The CPU's voices only. Taken on a copy, so the sound is the same as without."""
    t: float                # the time asked for (s)
    piece: str
    taken: float            # the time of the sample it was taken at: t to within a sample, unless asked too late
    sample: int             # that sample, counted at the sim's rate fs since its voice was built
    fs: float
    engine: str             # grid, modes (the kick, toms, strings), asleep
    u: np.ndarray | None = None      # (G, G): a grid instrument's displacement; the kick's and toms' batter on
                                        # their drawing grid
    up: np.ndarray | None = None     # (G, G): the grid's displacement one step before
    e: np.ndarray | None = None      # (G, G): the grid's energy
    arrays: dict[str, np.ndarray | None] = field(default_factory=dict)   # an assembly's state arrays by name (kick,
                                                                         # toms, strings)
    values: dict[str, float] = field(default_factory=dict)    # and its scalar states (the kick: beater.force, ...)
    strings: list[np.ndarray | None] = field(default_factory=list)   # a string instrument: each string's shape


@dataclass
class Render:
    """What a render made: Session.render's whole score, or Running.render's next stretch."""
    mix: np.ndarray                  # (2, n) float32: the mix after the master bus
    rate: float                      # its samples a second
    stems: dict[str, np.ndarray] | None = None   # {piece: (n,) float32}, before its level and pan; None unless asked
    observations: list[Observation] = field(default_factory=list)   # the pictures asked for, taken on the way
    inspections: list[Inspection] = field(default_factory=list)     # the states asked for, taken on the way
    threads: int = 0                 # the threads that simulated the voices
    unders: int = 0                  # GPU batches that came late (should be 0 offline)
    events: list[dict] = field(default_factory=list)   # what was played (Session.render: the score's events)

    @property
    def seconds(self) -> float:
        return self.mix.shape[1] / self.rate

    def levels(self) -> dict[str, dict]:
        """How loud the mix and each piece is, in dB (0: full scale): {'mix': {'loud', 'peak'}, piece: {..., 'silent'}}.
        loud: the RMS of its loudest 0.4 s; peak: its highest sample. A piece's are at its level in the mix, before the
        master, so they compare with each other. silent: its hits and notes that made no sound, as their times (s).
        The pieces need the stems: render(stems=True)."""
        gains = {p['id']: p['gain'] for p in _resonant.pieces()}
        return picture.levels(self.mix, self.stems or {}, self.rate, self.events, gains)

    def spectrogram(self, path: str | PathLike, width: int = 1200) -> None:
        """A picture (PNG) of the sound: the mix, then each piece (with stems=True), time across and frequency up, the
        louder the darker, each strip against its own loudest. The ticks over a strip are its hits and notes, taller
        for a harder one."""
        with open(path, 'wb') as f:
            f.write(picture.spectrogram(self.mix, self.stems or {}, self.rate, self.events, self.levels(), width))


def _which(spec) -> tuple[list[float], list[str], dict[str, list[float]] | None]:
    """times, or {piece: times} -> (every time, sorted; the pieces named; {piece: its times} or None)"""
    if spec is None:
        return [], [], None
    if isinstance(spec, dict):
        wanted = {p: sorted(float(t) for t in ts) for p, ts in spec.items()}
        return sorted({t for ts in wanted.values() for t in ts}), list(wanted), wanted
    return sorted(float(t) for t in spec), [], None


class Session:
    def __init__(self, rate: float | None = None, backend: str | None = None, seed: int | None = None,
                 threads: int = 0):
        """rate, backend ('cpu' or 'gpu') and seed: the score's (load_score) unless given here; else 48000, 'cpu'
        and 1. threads: how many simulate the voices (0: one per hardware thread)."""
        if backend not in (None, 'cpu', 'gpu'):
            raise ValueError(f"backend is 'cpu' or 'gpu', not {backend!r}")
        if seed is not None and not (seed == int(seed) and 0 <= seed < 2**32):
            raise ValueError(f'seed is a whole number from 0 to {2**32 - 1}, not {seed!r}')
        if not 0 <= threads <= 1024:
            raise ValueError(f'threads: 0 (one per hardware thread) to 1024, not {threads!r}')
        self.rate, self.backend, self.seed, self.threads = rate, backend, seed, int(threads)
        self.kit: dict[str, dict] = {}        # {piece: its settings}
        self.events: list[dict] = []
        self.master_settings: dict[str, float] = {}   # the master's (volume, room)
        self.seconds: float | None = None
        self.tail: float | None = None
        self.left_out = 0        # the notes of a MIDI file loaded that nothing in the kit plays
        self._pattern_end = 0.0   # when the last pattern ends (s): the next one starts there
        self._score_meta: dict = {}
        self.pattern_tempo: float | None = None   # the tempo a score's patterns were at
        self.last: Render | None = None   # the last render

    # ---- the score ----

    def load_score(self, score: str | PathLike | dict) -> 'Session':
        """A score (docs/headless.md), as a path to its JSON or as a dict: replaces the pieces, master and events.
        A path to a MIDI file, or to a text in the notation, loads the score it makes (midi_score, notation_score)."""
        try:
            return self._load(score)
        except RecursionError:
            raise ValueError('the score is nested too deeply') from None

    def _load(self, score) -> 'Session':
        left_out = 0
        if not isinstance(score, dict):
            with open(score, 'rb') as f:
                data = f.read()
            if data[:4] == b'MThd':
                text, left_out, _ = _resonant.midi_score(data)
                score = json.loads(text)
            else:
                text = data.decode('utf-8')
                score = notation_score(text) if _is_notation(text) else json.loads(text)
        if isinstance(score, dict):   # the kit, a piece's settings, the events or the master may be null: none given
            kit = score.get('kit') or {}
            score = {**score, 'events': score.get('events') or [], 'master': score.get('master') or {},
                     'kit': {p: v or {} for p, v in kit.items()} if isinstance(kit, dict) else kit}
        _resonant.check_score(json.dumps(score))
        self.kit, self.events = copy.deepcopy(score['kit']), copy.deepcopy(score['events'])
        self.left_out, self._pattern_end = left_out, 0.0
        self.pattern_tempo = float(score.get('tempo', 120)) if 'patterns' in score else None
        if 'patterns' in score:
            seed = self.seed if self.seed is not None else score.get('seed', 1)
            events, self._pattern_end = _resonant.pattern_events(
                json.dumps(score['patterns']), float(score.get('tempo', 120)), float(score.get('feel', 0)), int(seed), 0.0)
            self.events += json.loads(events)
        self.master_settings = dict(score['master'])
        self.seconds, self.tail = score.get('seconds'), score.get('tail')
        self._score_meta = {k: score[k] for k in ('rate', 'seed', 'backend') if k in score}
        return self

    def add(self, piece: str, **settings) -> 'Session':
        """A piece in the kit, with settings (its controls' ids: tension=0.8, ...; mic=[x, y]; gridSize={...}; its
        physical values, physics={...}: resonant.physics(piece) has their names)."""
        _check_settings(piece, settings)
        self.kit.setdefault(piece, {}).update(settings)
        return self

    def master(self, volume: float | None = None, room: float | None = None) -> 'Session':
        new = {k: v for k, v in (('volume', volume), ('room', room)) if v is not None}
        _resonant.check_score(json.dumps({'master': new}))
        self.master_settings.update(new)
        return self

    def _add(self, e: dict) -> 'Session':
        _check_event(e)
        self.events.append(e)
        return self

    def set(self, piece: str, at: float = 0, **values) -> 'Session':
        """Change a piece's settings at a time (s)."""
        return self._add({'t': at, 'piece': piece, 'set': values})

    def strike(self, piece: str, velocity: float = 1.0, at: float = 0, where: Sequence[float] | None = None,
               **more) -> 'Session':
        """Strike a piece (where: the spot, in instrument units; else the piece's own)."""
        e = {'t': at, 'piece': piece, 'gesture': 'strike', 'vel': velocity, **more}
        if where is not None:
            e['where'] = list(where)
        return self._add(e)

    def note(self, piece: str, pitch: int, at: float = 0, velocity: float | None = None, on: bool = True,
             **more) -> 'Session':
        """A note on (or off) for a string instrument, by MIDI pitch (velocity: the instrument's own if not given)."""
        e = {'t': at, 'piece': piece, 'gesture': 'note', 'on': on, 'pitch': pitch, **more}
        if velocity is not None:
            e['vel'] = velocity
        return self._add(e)

    def pattern(self, patterns: dict[str, str], tempo: float = 120, steps: int = 4, repeat: int = 1, swing: float = 0,
                at: float | None = None, feel: float = 0) -> 'Session':
        """Play patterns (docs/headless.md), a text a piece, steps to a beat, tempo beats a minute:

            s.pattern({"hihat": "x-x-x-x-x-x-x-x-",     # x a stroke, X an accent, g a ghost note, 1-9 a velocity, - none
                       "snare": "----X-------X---",
                       "kick":  "X-----x-X-------",
                       "bass":  "E1 - - . G1 - . . A1 - - - - - . ."}, tempo=100, repeat=4)   # - holds on, . rests

        A shorter one repeats to fill the longest. swing (0 to 1): how late every second step comes, at 1 as a triplet's.
        feel (0 to 1): how far from exact a person plays it, in time and strength (0.5: a good player; 1: a loose one),
        the same way each time for the session's seed as it is now.
        at: when they start (s); if not given, where the last pattern ended."""
        section = {'play': patterns, 'steps': steps, 'repeat': repeat, 'swing': swing}
        start = self._pattern_end if at is None else float(at)
        if not start >= 0:
            raise ValueError(f'at is 0 s or later, not {start!r}')
        seed = self.seed if self.seed is not None else self._score_meta.get('seed', 1)
        events, self._pattern_end = _resonant.pattern_events(json.dumps(section), float(tempo), float(feel), int(seed), start)
        for e in json.loads(events):
            self._add(e)
        return self

    def gesture(self, piece: str, gesture: str, at: float = 0, **fields) -> 'Session':
        """Any gesture (docs/headless.md: chord, bend, press, ...), with its fields as a score has them."""
        return self._add({'t': at, 'piece': piece, 'gesture': gesture, **fields})

    def score(self, seconds: float | None = None) -> dict:
        """The score a render plays (a copy: changing it changes nothing here)."""
        s = {'kit': copy.deepcopy(self.kit), 'events': copy.deepcopy(self.events)}
        if self.master_settings:
            s['master'] = dict(self.master_settings)
        seconds = seconds if seconds is not None else self.seconds
        if seconds is not None:
            s['seconds'] = seconds
        if self.tail is not None:
            s['tail'] = self.tail
        s['rate'] = self.rate or self._score_meta.get('rate', 48000)
        s['seed'] = self.seed if self.seed is not None else self._score_meta.get('seed', 1)
        s['backend'] = self.backend or self._score_meta.get('backend', 'cpu')
        return s

    # ---- rendering ----

    def render(self, seconds: float | None = None, stems: bool = False,
               observe: Sequence[float] | dict | None = None,
               inspect: Sequence[float] | dict | None = None) -> Render:
        """Play the score from the start (a Render: its mix, (2, n) float32; with stems, each piece's too).
        observe: times (s) to take every piece's picture at, or {piece: times}; then observe(piece) has them.
        inspect: times to take every piece's own state at (Inspection), or {piece: times}; then inspect(piece)."""
        times, which, wanted = _which(observe)
        itimes, iwhich, iwanted = _which(inspect)
        s = self.score(seconds)
        r = _resonant.render(json.dumps(s), float(s['rate']), int(s['seed']), self.threads, bool(stems), times, which,
                             itimes, iwhich)
        obs = [Observation(**o) for o in r['snapshots']]
        if wanted is not None:
            obs = [o for o in obs if o.t in wanted[o.piece]]
        ins = [Inspection(**o) for o in r['inspections']]
        if iwanted is not None:
            ins = [o for o in ins if o.t in iwanted[o.piece]]
        self.last = Render(mix=r['mix'], rate=float(r['rate']), stems=r['stems'] if stems else None,
                           observations=obs, inspections=ins, threads=int(r['threads']), unders=int(r['unders']),
                           events=s['events'])
        return self.last

    def inspect(self, piece: str, at: Sequence[float] | None = None) -> list[Inspection]:
        """A piece's own states (Inspection): at these times (s), from a render of the score up to the last of them
        (or the whole score, if longer), or with no times, those the last render took (render's inspect)."""
        if at is None:
            if self.last is None:
                raise ValueError('nothing rendered yet: render(inspect=...) first, or give times')
            return [o for o in self.last.inspections if o.piece == piece]
        at = [float(t) for t in at]
        return self.render(seconds=self._through(at), inspect={piece: at}).inspections

    def start(self, stems: bool = False) -> 'Running':
        """The score played a stretch at a time (docs/native.md, step 10): its pieces and events so far, with no end.
        Render a while, look, change, go on:

            with sim.start() as run:
                a = run.render(0.5).mix              # the next 0.5 s
                run.strike("snare", at=run.now + 0.1)
                run.observe("snare")                 # its picture now
                b = run.render(1.0)
        """
        return Running(self, stems)

    def observe(self, piece: str, at: Sequence[float] | None = None) -> list[Observation]:
        """A piece's pictures: at these times (s), from a render of the score up to the last of them (or the whole
        score, if longer), or with no times, those the last render took (render's observe)."""
        if at is None:
            if self.last is None:
                raise ValueError('nothing rendered yet: render(observe=...) first, or give times')
            return [o for o in self.last.observations if o.piece == piece]
        at = [float(t) for t in at]
        return self.render(seconds=self._through(at), observe={piece: at}).observations

    def _through(self, at: list[float]) -> float:
        """How long to render to pass these times: the score's length, or a little past the last of them."""
        if not at:
            raise ValueError('give one time or more')
        if self.seconds is not None and self.seconds >= max(at):
            return self.seconds
        return max(at) + 0.01


class Running:
    """A session's score rendered a stretch at a time (Session.start). Events go in on the way, at now or later
    (at=None: now). One at or past `horizon` plays as if it had been in the score from the start: rendering in steps
    gives the bytes a whole render of the same events gives (on the CPU). One between now and the horizon goes to its
    voice at once, with its time. On the GPU a run holds the process's GPU engine until it is closed."""

    def __init__(self, session: Session, stems: bool = False):
        s = session.score()
        s.pop('seconds', None)
        s.pop('tail', None)
        self.rate = float(s['rate'])
        self.stems = bool(stems)
        self.observations: list[Observation] = []   # every picture asked for (watch), as the render passed them
        self.inspections: list[Inspection] = []     # every state asked for (watch, states=True), likewise
        self._run = _resonant.Run(json.dumps(s), self.rate, int(s['seed']), session.threads, self.stems)

    # ---- time ----

    @property
    def now(self) -> float:
        """Seconds rendered so far."""
        return self._run.now

    @property
    def horizon(self) -> float:
        """The time from which an event added now plays as if it had been in the score (now plus up to 27 ms)."""
        return self._run.horizon

    def render(self, seconds: float | None = None, samples: int | None = None) -> Render:
        """The next stretch (whole blocks of 128 samples), as a Render: its mix, (2, n) float32, its stems if the run
        was started with them, and the pictures and states taken in it (also added to observations, inspections)."""
        if (seconds is None) == (samples is None):
            raise ValueError('give seconds or samples')
        n = int(samples) if samples is not None else round(float(seconds) * self.rate)
        if n < 0:
            raise ValueError('a stretch is 0 samples or more')
        r = self._run.step(n)
        obs = [Observation(**o) for o in r['snapshots']]
        ins = [Inspection(**o) for o in r['inspections']]
        self.observations += obs
        self.inspections += ins
        return Render(mix=r['mix'], rate=self.rate, stems=r['stems'] if self.stems else None, observations=obs,
                      inspections=ins, threads=int(self._run.threads), unders=int(r['unders']))

    # ---- events ----

    def _add(self, e: dict, at: float | None) -> 'Running':
        _check_event(e)
        if at is not None:
            e = {'t': float(at), **e}
        self._run.add(json.dumps(e))
        return self

    def set(self, piece: str, at: float | None = None, **values) -> 'Running':
        return self._add({'piece': piece, 'set': values}, at)

    def strike(self, piece: str, velocity: float = 1.0, at: float | None = None,
               where: Sequence[float] | None = None, **more) -> 'Running':
        e = {'piece': piece, 'gesture': 'strike', 'vel': velocity, **more}
        if where is not None:
            e['where'] = list(where)
        return self._add(e, at)

    def note(self, piece: str, pitch: int, at: float | None = None, velocity: float | None = None,
             on: bool = True, **more) -> 'Running':
        e = {'piece': piece, 'gesture': 'note', 'on': on, 'pitch': pitch, **more}
        if velocity is not None:
            e['vel'] = velocity
        return self._add(e, at)

    def gesture(self, piece: str, gesture: str, at: float | None = None, **fields) -> 'Running':
        return self._add({'piece': piece, 'gesture': gesture, **fields}, at)

    # ---- looking ----

    def observe(self, piece: str) -> Observation | None:
        """A piece's picture now (the latest its voice sent: every 12 blocks), or None if it has no voice."""
        o = self._run.look(piece)
        return Observation(**o) if o is not None else None

    def watch(self, times: Sequence[float], pieces: Sequence[str] | None = None, states: bool = False) -> 'Running':
        """What to take as the render passes these times (now or later): every piece's picture (Observation), or
        those named; with states=True their own states (Inspection) instead, at the sample asked for when at or past
        the horizon (nearer, the sim may have passed it: their `taken` says). They come in the Render of the stretch
        that passes each time, and in observations or inspections."""
        for p in pieces or []:
            _check_settings(p, {})
        times, pieces = [float(t) for t in times], list(pieces or [])
        (self._run.inspect if states else self._run.observe)(times, pieces)
        return self

    def close(self) -> None:
        self._run.close()

    def __enter__(self) -> 'Running':
        return self

    def __exit__(self, *exc) -> None:
        self.close()
