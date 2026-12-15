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
plays it from the start, so the same score and seed give the same samples, whatever the thread count. A piece or a
setting the kit doesn't have is a ValueError where it is named (add, set, strike, ..., load_score), not at the render.
"""
import copy
import functools
import json
from collections.abc import Sequence
from dataclasses import dataclass, field
from os import PathLike

import numpy as np

from . import _resonant

__version__ = '0.1.0'   # (python/pyproject.toml reads it from here)

__all__ = ['Session', 'Running', 'Render', 'Observation', 'Inspection', 'pieces', 'instruments', 'midi_score',
           'write_wav', 'has_gpu', '__version__']

has_gpu: bool = _resonant.has_gpu   # built with the GPU (Dawn); a machine without an adapter still has none


def pieces() -> list[dict]:
    """The kit's pieces: [{id, instrument, name}]."""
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


# what a piece's settings may name beside its instrument's controls, and what a set event may name besides: the
# master's volume and room (resonant/session.hpp, as Session::set reads them)
_ANY_PIECE = frozenset(_resonant.any_piece_settings)
_MASTER = frozenset(_resonant.master_settings)


@functools.cache
def _kit() -> dict[str, frozenset]:
    """{piece: its instrument's control ids}"""
    controls = {i['id']: frozenset(c['id'] for c in i['controls']) for i in _resonant.instruments()}
    return {p['id']: controls.get(p['instrument'], frozenset()) for p in _resonant.pieces()}


def _check_piece(piece: str) -> None:
    if piece not in _kit():
        raise ValueError(f'no piece {piece!r} in the kit (resonant.pieces(): {", ".join(_kit())})')


def _check_settings(piece: str, keys, event: bool = False) -> None:
    _check_piece(piece)
    bad = sorted(set(keys) - _kit()[piece] - _ANY_PIECE - (_MASTER if event else frozenset()))
    if bad:
        raise ValueError(f'{piece} has no setting {", ".join(map(repr, bad))}: its controls are '
                         f'{", ".join(sorted(_kit()[piece]))}, and any piece has {", ".join(sorted(_ANY_PIECE))}')


def _check_event(e: dict) -> None:
    if 'set' in e:
        _check_settings(e.get('piece'), e['set'] or {}, event=True)
    else:
        _check_piece(e.get('piece'))


def _check_score(kit: dict, events: list[dict]) -> None:
    for p, settings in kit.items():
        _check_settings(p, settings or {})
    for e in events:
        _check_event(e)


def midi_score(data: bytes | str | PathLike) -> dict:
    """A MIDI file (its bytes, or a path) as a score, the way the page plays live MIDI (src/app/midi.js): channel 10
    by the General MIDI drum map, channel 2 the guitar, the others the bass; the foot controller moves the hi-hat's
    pedal, the pitch wheel bends and the mod wheel adds vibrato. Times in seconds by the file's tempo map."""
    if not isinstance(data, (bytes, bytearray)):
        with open(data, 'rb') as f:
            data = f.read()
    return json.loads(_resonant.midi_score(bytes(data)))


def instruments() -> list[dict]:
    """The instruments: [{id, name, kind, gestures, controls: [{id, kind, default, min, max, options}]}]."""
    return _resonant.instruments()


@dataclass
class Observation:
    """A piece's picture at time t, what the page draws of it then (its sim sends one every 12 blocks: 32 ms at
    48 kHz; this is the latest by the end of the 128-sample block t falls in)."""
    t: float
    piece: str
    backend: str
    engine: str            # grid, modal, modes, asleep, ...
    asleep: bool
    modes: int             # modes in use (a modal engine), else 0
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
    engine: str             # grid, modal (a grid instrument's modes), modes (the kick, toms, strings), asleep
    u: np.ndarray | None = None      # (G, G): a grid instrument's displacement (the modes' field when modal); the
                                        # kick's and toms' batter on their drawing grid
    up: np.ndarray | None = None     # (G, G): the grid's displacement one step before (the grid engine)
    e: np.ndarray | None = None      # (G, G): the grid's energy (modal: the drawn envelope)
    x: np.ndarray | None = None      # the modes' amplitudes now (a grid instrument with modes; on the grid: its
    y: np.ndarray | None = None      # motion projected on them) and one step before
    freqs: np.ndarray | None = None  # the modes' frequencies (Hz)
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

    @property
    def seconds(self) -> float:
        return self.mix.shape[1] / self.rate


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
        self.rate, self.backend, self.seed, self.threads = rate, backend, seed, int(threads)
        self.kit: dict[str, dict] = {}        # {piece: its settings}
        self.events: list[dict] = []
        self.master_settings: dict[str, float] = {}   # the master's (volume, room)
        self.seconds: float | None = None
        self.tail: float | None = None
        self._score_meta: dict = {}
        self.last: Render | None = None   # the last render

    # ---- the score ----

    def load_score(self, score: str | PathLike | dict) -> 'Session':
        """A score (docs/headless.md), as a path to its JSON or as a dict: replaces the pieces, master and events.
        A path to a MIDI file loads the score it makes (midi_score)."""
        if not isinstance(score, dict):
            with open(score, 'rb') as f:
                data = f.read()
            score = midi_score(data) if data[:4] == b'MThd' else json.loads(data.decode('utf-8'))
        kit = {p: dict(v or {}) for p, v in (score.get('kit') or {}).items()}
        events = [dict(e) for e in score.get('events') or []]
        _check_score(kit, events)
        self.kit, self.events = kit, events
        self.master_settings = dict(score.get('master') or {})
        self.seconds, self.tail = score.get('seconds'), score.get('tail')
        self._score_meta = {k: score[k] for k in ('rate', 'seed', 'backend') if k in score}
        return self

    def add(self, piece: str, **settings) -> 'Session':
        """A piece in the kit, with settings (its controls' ids: tension=0.8, ...; mic=[x, y]; gridSize={...})."""
        _check_settings(piece, settings)
        self.kit.setdefault(piece, {}).update(settings)
        return self

    def master(self, volume: float | None = None, room: float | None = None) -> 'Session':
        if volume is not None:
            self.master_settings['volume'] = volume
        if room is not None:
            self.master_settings['room'] = room
        return self

    def set(self, piece: str, at: float = 0, **values) -> 'Session':
        """Change a piece's settings at a time (s)."""
        _check_settings(piece, values, event=True)
        self.events.append({'t': at, 'piece': piece, 'set': values})
        return self

    def strike(self, piece: str, velocity: float = 1.0, at: float = 0, where: Sequence[float] | None = None,
               **more) -> 'Session':
        """Strike a piece (where: the spot, in instrument units; else the piece's own)."""
        _check_piece(piece)
        e = {'t': at, 'piece': piece, 'gesture': 'strike', 'vel': velocity, **more}
        if where is not None:
            e['where'] = list(where)
        self.events.append(e)
        return self

    def note(self, piece: str, pitch: int, at: float = 0, velocity: float | None = None, on: bool = True,
             **more) -> 'Session':
        """A note on (or off) for a string instrument, by MIDI pitch (velocity: the instrument's own if not given)."""
        _check_piece(piece)
        e = {'t': at, 'piece': piece, 'gesture': 'note', 'on': on, 'pitch': pitch, **more}
        if velocity is not None:
            e['vel'] = velocity
        self.events.append(e)
        return self

    def gesture(self, piece: str, gesture: str, at: float = 0, **fields) -> 'Session':
        """Any gesture (docs/headless.md: chord, bend, press, ...), with its fields as a score has them."""
        _check_piece(piece)
        self.events.append({'t': at, 'piece': piece, 'gesture': gesture, **fields})
        return self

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
                           observations=obs, inspections=ins, threads=int(r['threads']), unders=int(r['unders']))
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
            _check_piece(p)
        times, pieces = [float(t) for t in times], list(pieces or [])
        (self._run.inspect if states else self._run.observe)(times, pieces)
        return self

    def close(self) -> None:
        self._run.close()

    def __enter__(self) -> 'Running':
        return self

    def __exit__(self, *exc) -> None:
        self.close()
