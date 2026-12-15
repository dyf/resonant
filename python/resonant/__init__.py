"""resonant: the kit's engine for Python (docs/native.md, step 7), the native build behind the page and resonant-render.

    import resonant
    sim = resonant.Session(rate=48000, backend="cpu", seed=1, threads=8)
    sim.load_score("examples/groove.json")          # or add pieces and send events
    sim.set("snare", tension=0.85, at=2.5)
    sim.strike("snare", velocity=0.9, at=3.0)
    audio = sim.render(seconds=6)                    # numpy (2, n) float32; stems=True for each piece's too
    obs = sim.observe("snare", at=[3.0, 3.1])        # its field u, glow e, engine, mode count at those times

A session is a score (docs/headless.md): its pieces with their settings, the master, and timed events. Each render
plays it from the start, so the same score and seed give the same samples, whatever the thread count.
"""
import json
from dataclasses import dataclass, field
from os import PathLike
from typing import Optional, Sequence, Union

import numpy as np

from . import _resonant

__all__ = ['Session', 'Running', 'Observation', 'Inspection', 'pieces', 'instruments', 'midi_score', 'has_gpu']

has_gpu: bool = _resonant.has_gpu   # built with the GPU (Dawn); a machine without an adapter still has none


def pieces() -> list:
    """The kit's pieces: [{id, instrument, name}]."""
    return _resonant.pieces()


def midi_score(data: Union[bytes, str, PathLike]) -> dict:
    """A MIDI file (its bytes, or a path) as a score, the way the page plays live MIDI (src/app/midi.js): channel 10
    by the General MIDI drum map, channel 2 the guitar, the others the bass; the foot controller moves the hi-hat's
    pedal, the pitch wheel bends and the mod wheel adds vibrato. Times in seconds by the file's tempo map."""
    if not isinstance(data, (bytes, bytearray)):
        with open(data, 'rb') as f:
            data = f.read()
    return json.loads(_resonant.midi_score(bytes(data)))


def instruments() -> list:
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
    u: Optional[np.ndarray] = None    # (G, G) displacement on the grid, row by row; None without a grid picture
    e: Optional[np.ndarray] = None    # (G, G) energy (the picture's glow)
    strings: list = field(default_factory=list)   # [(fret, y)]: a string instrument's strings
    beater: Optional[tuple] = None    # the kick: (contact force, the beater's position)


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
    u: Optional[np.ndarray] = None      # (G, G): a grid instrument's displacement (the modes' field when modal); the
                                        # kick's and toms' batter on their drawing grid
    up: Optional[np.ndarray] = None     # (G, G): the grid's displacement one step before (the grid engine)
    e: Optional[np.ndarray] = None      # (G, G): the grid's energy (modal: the drawn envelope)
    x: Optional[np.ndarray] = None      # the modes' amplitudes now (a grid instrument with modes; on the grid: its
    y: Optional[np.ndarray] = None      # motion projected on them) and one step before
    freqs: Optional[np.ndarray] = None  # the modes' frequencies (Hz)
    arrays: dict = field(default_factory=dict)    # an assembly's state arrays by name (kick, toms, strings)
    values: dict = field(default_factory=dict)    # and its scalar states (the kick: beater.force, beater.position)
    strings: list = field(default_factory=list)   # a string instrument: each string's shape, bridge to fret


def _which(spec):
    """times, or {piece: times} -> (times, pieces, {piece: set of times} or None)"""
    if spec is None:
        return [], [], None
    if isinstance(spec, dict):
        wanted = {p: sorted(float(t) for t in ts) for p, ts in spec.items()}
        return sorted({t for ts in wanted.values() for t in ts}), list(wanted), wanted
    return sorted(float(t) for t in spec), [], None


class Session:
    def __init__(self, rate: Optional[float] = None, backend: Optional[str] = None, seed: Optional[int] = None,
                 threads: int = 0):
        """rate, backend ('cpu' or 'gpu') and seed: the score's (load_score) unless given here; else 48000, 'cpu'
        and 1. threads: how many simulate the voices (0: one per hardware thread)."""
        if backend not in (None, 'cpu', 'gpu'):
            raise ValueError(f"backend is 'cpu' or 'gpu', not {backend!r}")
        self.rate, self.backend, self.seed, self.threads = rate, backend, seed, int(threads)
        self.kit: dict = {}
        self.events: list = []
        self.master_: dict = {}
        self.seconds: Optional[float] = None
        self.tail: Optional[float] = None
        self._score_meta: dict = {}
        self.last: Optional[dict] = None   # the last render's result

    # ---- the score ----

    def load_score(self, score: Union[str, PathLike, dict]) -> 'Session':
        """A score (docs/headless.md), as a path to its JSON or as a dict: replaces the pieces, master and events.
        A path to a MIDI file loads the score it makes (midi_score)."""
        if not isinstance(score, dict):
            with open(score, 'rb') as f:
                data = f.read()
            score = midi_score(data) if data[:4] == b'MThd' else json.loads(data.decode('utf-8'))
        self.kit = {p: dict(v) for p, v in (score.get('kit') or {}).items()}
        self.events = [dict(e) for e in score.get('events') or []]
        self.master_ = dict(score.get('master') or {})
        self.seconds, self.tail = score.get('seconds'), score.get('tail')
        self._score_meta = {k: score[k] for k in ('rate', 'seed', 'backend') if k in score}
        return self

    def add(self, piece: str, **settings) -> 'Session':
        """A piece in the kit, with settings (its controls' ids: tension=0.8, ...; mic=[x, y]; gridSize={...})."""
        self.kit.setdefault(piece, {}).update(settings)
        return self

    def master(self, volume: Optional[float] = None, room: Optional[float] = None) -> 'Session':
        if volume is not None:
            self.master_['volume'] = volume
        if room is not None:
            self.master_['room'] = room
        return self

    def set(self, piece: str, at: float = 0, **values) -> 'Session':
        """Change a piece's settings at a time (s)."""
        self.events.append({'t': at, 'piece': piece, 'set': values})
        return self

    def strike(self, piece: str, velocity: float = 1.0, at: float = 0, where: Optional[Sequence[float]] = None,
               **more) -> 'Session':
        """Strike a piece (where: the spot, in instrument units; else the piece's own)."""
        e = {'t': at, 'piece': piece, 'gesture': 'strike', 'vel': velocity, **more}
        if where is not None:
            e['where'] = list(where)
        self.events.append(e)
        return self

    def note(self, piece: str, pitch: int, at: float = 0, velocity: Optional[float] = None, on: bool = True,
             **more) -> 'Session':
        """A note on (or off) for a string instrument, by MIDI pitch (velocity: the instrument's own if not given)."""
        e = {'t': at, 'piece': piece, 'gesture': 'note', 'on': on, 'pitch': pitch, **more}
        if velocity is not None:
            e['vel'] = velocity
        self.events.append(e)
        return self

    def gesture(self, piece: str, gesture: str, at: float = 0, **fields) -> 'Session':
        """Any gesture (docs/headless.md: chord, bend, press, ...), with its fields as a score has them."""
        self.events.append({'t': at, 'piece': piece, 'gesture': gesture, **fields})
        return self

    def score(self, seconds: Optional[float] = None) -> dict:
        """The score a render plays."""
        s = {'kit': self.kit, 'events': self.events}
        if self.master_:
            s['master'] = self.master_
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

    def render(self, seconds: Optional[float] = None, stems: bool = False,
               observe: Union[None, Sequence[float], dict] = None, inspect: Union[None, Sequence[float], dict] = None):
        """Play the score from the start: the mix, (2, n) float32, or (mix, {piece: (n,)}) with stems.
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
        r['observations'] = obs
        ins = [Inspection(**o) for o in r['inspections']]
        if iwanted is not None:
            ins = [o for o in ins if o.t in iwanted[o.piece]]
        r['inspections'] = ins
        self.last = r
        return (r['mix'], r['stems']) if stems else r['mix']

    def inspect(self, piece: str, at: Optional[Sequence[float]] = None) -> list:
        """A piece's own states (Inspection): at these times (s), from a render of the score up to the last of them
        (or the whole score, if longer), or with no times, those the last render took (render's inspect)."""
        if at is None:
            if self.last is None:
                raise ValueError('nothing rendered yet: render(inspect=...) first, or give times')
            return [o for o in self.last['inspections'] if o.piece == piece]
        at = [float(t) for t in at]
        seconds = self.score().get('seconds')
        if seconds is None or seconds < max(at):
            seconds = max(at) + 0.01
        self.render(seconds=seconds, inspect={piece: at})
        return self.last['inspections']

    def start(self, stems: bool = False) -> 'Running':
        """The score played a stretch at a time (docs/native.md, step 10): its pieces and events so far, with no end.
        Render a while, look, change, go on:

            with sim.start() as run:
                a = run.render(0.5)                  # the next 0.5 s
                run.strike("snare", at=run.now + 0.1)
                run.observe("snare")                 # its picture now
                b = run.render(1.0)
        """
        return Running(self, stems)

    def observe(self, piece: str, at: Optional[Sequence[float]] = None) -> list:
        """A piece's pictures: at these times (s), from a render of the score up to the last of them (or the whole
        score, if longer), or with no times, those the last render took (render's observe)."""
        if at is None:
            if self.last is None:
                raise ValueError('nothing rendered yet: render(observe=...) first, or give times')
            return [o for o in self.last['observations'] if o.piece == piece]
        if piece not in self.kit and not any(e.get('piece') == piece for e in self.events):
            raise ValueError(f'{piece} is not in the score')
        at = [float(t) for t in at]
        whole = self.score()
        seconds = whole.get('seconds')
        if seconds is None or seconds < max(at):
            seconds = max(at) + 0.01
        self.render(seconds=seconds, observe={piece: at})
        return self.last['observations']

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
        self.observations: list = []   # those taken at times asked for (watch), as the render passed them
        self.inspections: list = []    # the states asked for (inspect), as the render passed them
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

    def render(self, seconds: Optional[float] = None, samples: Optional[int] = None):
        """The next stretch (whole blocks of 128 samples): the mix, (2, n) float32, or (mix, {piece: (n,)}) with
        stems."""
        if (seconds is None) == (samples is None):
            raise ValueError('give seconds or samples')
        n = int(samples) if samples is not None else round(float(seconds) * self.rate)
        if n < 0:
            raise ValueError('a stretch is 0 samples or more')
        r = self._run.step(n)
        self.observations += [Observation(**o) for o in r['snapshots']]
        self.inspections += [Inspection(**o) for o in r['inspections']]
        return (r['mix'], r['stems']) if self.stems else r['mix']

    # ---- events ----

    def _add(self, e: dict, at: Optional[float]) -> 'Running':
        if at is not None:
            e = {'t': float(at), **e}
        self._run.add(json.dumps(e))
        return self

    def set(self, piece: str, at: Optional[float] = None, **values) -> 'Running':
        return self._add({'piece': piece, 'set': values}, at)

    def strike(self, piece: str, velocity: float = 1.0, at: Optional[float] = None,
               where: Optional[Sequence[float]] = None, **more) -> 'Running':
        e = {'piece': piece, 'gesture': 'strike', 'vel': velocity, **more}
        if where is not None:
            e['where'] = list(where)
        return self._add(e, at)

    def note(self, piece: str, pitch: int, at: Optional[float] = None, velocity: Optional[float] = None,
             on: bool = True, **more) -> 'Running':
        e = {'piece': piece, 'gesture': 'note', 'on': on, 'pitch': pitch, **more}
        if velocity is not None:
            e['vel'] = velocity
        return self._add(e, at)

    def gesture(self, piece: str, gesture: str, at: Optional[float] = None, **fields) -> 'Running':
        return self._add({'piece': piece, 'gesture': gesture, **fields}, at)

    # ---- looking ----

    def observe(self, piece: str) -> Optional[Observation]:
        """A piece's picture now (the latest its voice sent: every 12 blocks), or None if it has no voice."""
        o = self._run.look(piece)
        return Observation(**o) if o is not None else None

    def watch(self, times: Sequence[float], pieces: Optional[Sequence[str]] = None) -> 'Running':
        """Pictures to take as the render passes these times (now or later), into observations."""
        self._run.observe([float(t) for t in times], list(pieces or []))
        return self

    def inspect(self, times: Sequence[float], pieces: Optional[Sequence[str]] = None) -> 'Running':
        """States to take (Inspection) as the render passes these times (now or later), into inspections: at the
        sample asked for when at or past the horizon; nearer, the sim may have passed it (their `taken` says)."""
        self._run.inspect([float(t) for t in times], list(pieces or []))
        return self

    def close(self) -> None:
        self._run.close()

    def __enter__(self) -> 'Running':
        return self

    def __exit__(self, *exc) -> None:
        self.close()
