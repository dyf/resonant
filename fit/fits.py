"""A fit: an instrument's physical values, searched for against recorded strokes of the real thing on the project's own
engine. The fits themselves are in drums.py."""
import os
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field

import numpy as np

from . import recordings
from .loss import DRUM, HEARD, Target
from .search import Param, cma
from .sounds import FS, cut, ear

FAILED = 1e3          # a try that blew up or made no sound
PITCH = 0.5           # a semitone of error in the note
LOUDNESS = 0.1        # a dB of error in how much louder one stroke is than another, against the loss's own terms


@dataclass(frozen=True)
class Stroke:
    """One recorded stroke: takes = the recording to match, then others like it."""
    name: str
    takes: tuple[str, ...]
    velocity: float
    heard: float = HEARD
    weight: float = 1.0
    settings: dict = field(default_factory=dict)   # controls that differ for it, over the fit's (a snare with its wires off)


@dataclass(frozen=True)
class Fit:
    """One instrument, and one set of values for all its strokes."""
    piece: str                       # the kit's
    strokes: tuple[Stroke, ...]
    params: tuple[Param, ...]
    settings: dict = field(default_factory=dict)   # the piece's controls, as fitted
    held: dict = field(default_factory=dict)       # physical values known, not searched for
    low: float = 50.0                # the lowest pitch compared (Hz): under the instrument's lowest note
    lone: float = DRUM
    note: tuple[float, float] | None = None   # Hz: where its note is; compared on its own, or a fit trades it for the rest

    def start(self) -> dict[str, float]:
        """the values it plays with now"""
        import resonant
        have = resonant.physics(self.piece, **{**self.settings, **({'physics': self.held} if self.held else {})})
        out = {}
        for p in self.params:
            if p.id.startswith('velocity:'):
                out[p.id] = next(s.velocity for s in self.strokes if s.name == p.id[9:])
            else:
                k, _, i = p.id.partition('.')
                out[p.id] = have[k]['value'][int(i)] if i else have[k]['value']
        return out

    def physics(self, values: dict[str, float]) -> dict:
        """the values as the engine's `physics` setting, those of a list not searched for as they are"""
        import resonant
        have = resonant.physics(self.piece, **self.settings)
        out = dict(self.held)
        for k, v in values.items():
            if k.startswith('velocity:'):
                continue
            name, _, i = k.partition('.')
            if i:
                out[name] = list(out.get(name, have[name]['value']))
                out[name][int(i)] = v
            else:
                out[name] = v
        return out

    def play(self, stroke: Stroke, values: dict[str, float] | None = None, seconds: float | None = None) -> np.ndarray:
        """a stroke on the engine: with these values, or (None) as it plays now"""
        import resonant
        s = resonant.Session(rate=FS, backend='cpu', seed=1, threads=1)
        s.add(self.piece, **{**self.settings, **stroke.settings}, **({} if values is None else {'physics': self.physics(values)}))
        s.strike(self.piece, (values or {}).get('velocity:' + stroke.name, stroke.velocity), at=.02)
        return np.asarray(s.render((seconds or stroke.heard) + .03, stems=True).stems[self.piece], float)


def level(x: np.ndarray, seconds: float) -> float:
    """dB, as heard, of a stroke's first `seconds`"""
    x = cut(x)[:int(seconds * FS)]
    X = np.fft.rfft(x) * ear(np.fft.rfftfreq(len(x), 1 / FS))
    return float(10 * np.log10(np.sum(np.abs(X)**2) / len(x)**2 + 1e-20))


def pitch(x: np.ndarray, between: tuple[float, float]) -> float:
    """Hz: the strongest tone between two pitches, 0.03 to 0.4 s in"""
    s = cut(x)[int(.03 * FS):int(.4 * FS)]
    n = 1 << 18
    p = np.abs(np.fft.rfft(s * np.hanning(len(s)), n))
    a, b = (int(np.ceil(f * n / FS)) for f in between)
    return float((a + int(np.argmax(p[a:b]))) * FS / n)


class Judge:
    """How far a fit's values are from its recordings. takes: sounds in place of the recordings' (the tests)."""

    def __init__(self, fit: Fit, takes: dict[str, list[np.ndarray]] | None = None):
        self.fit = fit
        real = {s.name: takes[s.name] if takes else [recordings.load(t) for t in s.takes] for s in fit.strokes}
        # what is heard is as much as our render is long: no recording rings on where ours was not played
        self.real = {s.name: [self._end(x, s.heard) for x in real[s.name]] for s in fit.strokes}
        self.targets = {s.name: Target(self.real[s.name], low=fit.low, heard=s.heard, lone=fit.lone) for s in fit.strokes}
        self.notes = {s.name: pitch(self.real[s.name][0], fit.note) for s in fit.strokes} if fit.note else {}
        self.levels = {s.name: level(self.real[s.name][0], min(s.heard, .4)) for s in fit.strokes}

    @staticmethod
    def _end(x, heard):
        return cut(x)[:int(heard * FS)]

    def stroke(self, i: int, values: dict[str, float] | None) -> tuple[float, float]:
        """(the loss, the level) of one stroke"""
        s = self.fit.strokes[i]
        try:
            x = self._end(self.fit.play(s, values), s.heard)
            off = abs(12 * np.log2(pitch(x, self.fit.note) / self.notes[s.name])) if self.fit.note else 0.0
            out = self.targets[s.name](x) + PITCH * off, level(x, min(s.heard, .4))
        except (ValueError, FloatingPointError, np.linalg.LinAlgError):
            return FAILED, 0.0
        return out if np.isfinite(out).all() else (FAILED, 0.0)

    def total(self, parts: list[tuple[float, float]]) -> float:
        """the strokes' losses together, and how much louder one is than another"""
        w = np.array([s.weight for s in self.fit.strokes])
        t = float(np.array([p[0] for p in parts]) @ w / w.sum())
        off = np.array([p[1] - self.levels[s.name] for p, s in zip(parts, self.fit.strokes)])
        return t + LOUDNESS * float(np.mean(np.abs(off - off.mean())))


_judge: Judge | None = None


def _begin(fit, takes):
    global _judge
    _judge = Judge(fit, takes)


def _one(job):
    return _judge.stroke(*job)


def run(fit: Fit, evaluations: int, seed: int = 1, workers: int | None = None, sigma: float = 0.12, takes=None,
        start: dict[str, float] | None = None, say=None) -> dict:
    """Search: {values, loss, start: {values, loss}, evaluations, seed}. The same seed gives the same values."""
    workers = workers or max(1, (os.cpu_count() or 2) - 4)
    first = start or fit.start()
    os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')   # (the processes are the parallel part)
    judge = Judge(fit, takes)
    k = len(fit.strokes)
    with ProcessPoolExecutor(workers, initializer=_begin, initargs=(fit, takes)) as ex:
        def cost(X):
            tries = [{p.id: p.value(u) for p, u in zip(fit.params, x)} for x in X]
            r = list(ex.map(_one, [(i, v) for v in tries for i in range(k)]))
            return [judge.total(r[k * j:k * j + k]) for j in range(len(X))]
        was = judge.total(list(ex.map(_one, [(i, first) for i in range(k)])))
        best, loss, made = cma(cost, np.array([p.place(first[p.id]) for p in fit.params]), evaluations, sigma,
                               size=max(12, 4 + int(3 * np.log(len(fit.params))) * 2), seed=seed, say=say)
    return {'values': {p.id: p.value(u) for p, u in zip(fit.params, best)}, 'loss': loss, 'start': {'values': first, 'loss': was}, 'evaluations': made, 'seed': seed}
