"""A fit: an instrument's physical values, searched for against recorded strokes of the real thing on the project's own
engine. The fits themselves are in drums.py, strings.py, cymbals.py and piano.py (all.py has them all)."""
import os
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from dataclasses import dataclass, field, replace

import numpy as np

from . import recordings
from .loss import CYMBAL, DRUM, HEARD, NAMES, PASS, PLACED, Target, weights
from .search import Param, cma
from .sounds import FS, background, cut, ear

FAILED = 1e3          # a try that blew up or made no sound
PITCH = 2.0           # a semitone of error in the note: at 0.5 a snare stayed 40 cents flat
# no two strokes land alike: how hard (of the fitted speed) and how far out (of the fitted `strike`) the ones a fit is judged on
# not by its one stroke are, and others that it is then tested on (on six, a hi-hat whose pitch wandered passed by luck)
HITS = ((1., 1.), (.97, 1.01), (.94, .99), (.98, .985), (.92, 1.007), (.955, .997))
OTHERS = ((.95, 1.015), (.92, 1.), (.99, 1.008), (.96, .992), (.93, 1.005), (1., .988), (.975, 1.004), (.91, .994), (1.01, .997), (.945, 1.011))
FAULT = 3.0           # a cymbal's term twice as far as loss.PASS lets it be: without, a search gave up a hi-hat's pitch for a little more of the rest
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
    note: int | None = None          # a string's: the MIDI pitch played
    gesture: str = 'strike'          # or 'buzz': the snare's stick left to bounce; 'foot': the hi-hat's pedal stamped down; 'release': a piano's key let go (takes: what is left, and the note)
    low: float | None = None         # the lowest pitch compared, where it isn't the fit's
    mic: str = ''                    # loudness is compared between strokes that the same microphone heard
    like: str = ''                   # strokes with values of their own in common: `velocity:soft` is every soft one's
    tuned: tuple[float, float] | None = None   # a piano's note as recorded: its pitch (Hz), and how stretched its overtones are (B)

    @property
    def hz(self) -> float | None:
        return 440 * 2**((self.note - 69) / 12) if self.note is not None else None


@dataclass(frozen=True)
class Fit:
    """One instrument, and one set of values for all its strokes."""
    piece: str                       # the kit's
    strokes: tuple[Stroke, ...]
    params: tuple[Param, ...]
    settings: dict = field(default_factory=dict)   # the piece's controls, as fitted
    room: dict = field(default_factory=dict)       # the room it was recorded in, where both microphones are compared: {} none
    held: dict = field(default_factory=dict)       # physical values known, not searched for
    kept: dict = field(default_factory=dict)       # strokes' own values (`pedal:open`), not searched for either
    low: float = 50.0                # the lowest pitch compared (Hz): under the instrument's lowest note
    lone: float = DRUM
    fade: float = 0.0                # how much its dying away counts on its own: loss.RING for a string
    balance: float = 1.0             # how much its thirds' balance counts, over the loss's own weight
    placed: float = PLACED           # how much where each tone lies counts: 0 for a string or a piano
    others: tuple[float, ...] = ()   # Hz: tones of the kit's other drums, ringing along in the recordings: cut out of both before they are compared
    note: tuple[float, float] | None = None   # Hz: where its note is; compared on its own, or a fit trades it for the rest
    recorded: dict = field(default_factory=dict)   # physical values of how it was recorded, for the sound as it is now too (a guitar without its amp)
    notes: tuple[str, ...] = ()      # the values that tune a cymbal: its shape, its metal, and which of its notes are struck and heard (`tuning`)
    tap: dict = field(default_factory=dict)        # settings for the tap it is tuned by
    quick: dict = field(default_factory=dict)      # settings for the search alone: a coarser grid
    rough: dict = field(default_factory=dict)      # settings for a wide search's first stage (`wide`): coarser still
    land: tuple[float, float] | None = None   # a cymbal's middle and radius where strokes land: `strike` radii from it
    hits: tuple[tuple[float, float], ...] = ((1., 1.),)   # the strokes a try is judged on, for one that a single lucky stroke fools: HITS
    judge: str = 'strokes'           # or 'keys': a piano's notes, by more than the loss (keys.py); 'notes': a tapped cymbal's alone
    quiet: tuple[str, ...] = ()      # for 'keys': recordings whose ends have only the recorder's noise

    def lowest(self, stroke: Stroke) -> float:
        """the lowest pitch compared: a string's from just under its note"""
        return stroke.low or (.8 * stroke.hz if stroke.note is not None else self.low)

    def between(self, stroke: Stroke) -> tuple[float, float] | None:
        return (stroke.hz * .92, stroke.hz * 1.08) if stroke.note is not None else self.note

    def _own(self, of: str | None, values: dict[str, float]) -> dict[str, float]:
        """the values that are every stroke's (of: None), or the ones of one stroke, by name"""
        out = {}
        for k, v in values.items():
            name, _, stroke = k.partition(':')
            if (stroke or None) == of:
                out[name] = v
        return out

    def start(self) -> dict[str, float]:
        """the values it plays with now"""
        import resonant
        fixed = {**self.held, **self.recorded}
        have = resonant.physics(self.piece, **{**_controls(self.settings), **({'physics': fixed} if fixed else {})})
        by = {n: s for s in self.strokes for n in (s.name, s.like)}
        out = {}
        for p in self.params:
            name, _, stroke = p.id.partition(':')
            k, _, i = name.partition('.')
            v = by[stroke].velocity if k == 'velocity' else have[k]['value'] if k in have else {**self.settings, **(by[stroke].settings if stroke else {})}[k]
            out[p.id] = float(v[int(i)] if i else v)
        return out

    def of(self, values: dict[str, float], stroke: Stroke | None = None) -> dict[str, float]:
        """what the values come to for a stroke: every stroke's, those of the ones like it, its own"""
        out = self._own(None, values)
        for n in (stroke.like, stroke.name) if stroke else ():
            if n:
                out |= self._own(n, {**self.kept, **values})
        return out

    def split(self, values: dict[str, float], stroke: Stroke | None = None) -> tuple[dict, dict]:
        """(the engine's `physics` setting, controls) that the values come to, a stroke's own over every stroke's; those
        of a list not searched for stay as they are"""
        import resonant
        have = resonant.physics(self.piece, **_controls(self.settings))
        physics, controls = {**self.held, **self.recorded}, {}
        for k, v in self.of(values, stroke).items():
            name, _, i = k.partition('.')
            if name == 'velocity':
                continue
            out, was = (physics, lambda: have[name]['value']) if name in have else (controls, lambda: self.settings[name])
            if i:
                out[name] = list(out.get(name) or was())
                out[name][int(i)] = v
            else:
                out[name] = v
        return physics, controls

    def physics(self, values: dict[str, float], stroke: Stroke | None = None) -> dict:
        return self.split(values, stroke)[0]

    def play(self, stroke: Stroke, values: dict[str, float] | None = None, seconds: float | None = None, quick: bool = False, on: tuple[str, int] | None = None, hit: tuple[float, float] = (1., 1.),
             both: bool = False) -> np.ndarray:
        """a stroke on the engine: with these values, or (None) as it plays now. quick: as the search plays it. on: ('gpu', 72),
        another engine and grid than its own. hit: how hard and how far out, of what is fitted (HITS). both: what each microphone hears, a column each"""
        if stroke.gesture == 'release':
            return self.let_go(stroke, values, seconds or stroke.heard)[0]
        return self._render(stroke, values, seconds or stroke.heard, quick, on, hit, both)

    def let_go(self, stroke: Stroke, values: dict[str, float] | None = None, seconds: float | None = None) -> tuple[np.ndarray, np.ndarray]:
        """a key held for half a second: (what is heard once its damper has settled, the note)"""
        import resonant
        land = (values or {}).get('land') or resonant.physics(self.piece, **_controls(self.settings))['land']['value']
        x = self._render(stroke, values, .5 + land + (seconds or stroke.heard), False)
        return x[int((.52 + land) * FS):], x[:int(.52 * FS)]

    def _render(self, stroke, values, seconds, quick, on=None, hit=(1., 1.), both=False) -> np.ndarray:
        import resonant
        physics, controls = (self.recorded, {}) if values is None else self.split(values, stroke)
        if hit != (1., 1.) and self.land and stroke.gesture == 'strike':
            have = resonant.physics(self.piece, **_controls(self.settings))
            physics = {**physics, **{k: physics.get(k, have[k]['value']) * z for k, z in zip(('speed', 'strike'), hit)}}
        s = resonant.Session(rate=FS, backend=on[0] if on else 'cpu', seed=1, threads=1)
        s.add(self.piece, **{**self.settings, **(self.quick if quick else {}), **stroke.settings, **controls, **({'gridSize': {on[0]: on[1]}} if on else {})}, **({'physics': physics} if physics else {}))
        velocity = self.of(values or {}, stroke).get('velocity', stroke.velocity)
        if stroke.gesture == 'foot':
            s.gesture(self.piece, 'foot', at=.02, down=True)
        elif stroke.note is not None:
            s.note(self.piece, stroke.note, at=.02, velocity=velocity)
            if stroke.gesture == 'release':
                s.note(self.piece, stroke.note, at=.52, on=False)
        elif self.land and 'strike' in physics:
            s.gesture(self.piece, 'strike', at=.02, vel=velocity, u=[self.land[0] - self.land[1] * physics['strike'], 0.0])
        else:
            s.strike(self.piece, velocity, at=.02, **({'buzz': True} if stroke.gesture == 'buzz' else {}))
        if both and self.room:
            s.room(**self.room)
        r = s.render(seconds + .03, stems=not both)
        return np.asarray(r.mix, float).T if both else np.asarray(r.stems[self.piece], float)


def _controls(settings: dict) -> dict:
    """without what isn't a control"""
    return {k: v for k, v in settings.items() if k not in ('mic', 'gridSize')}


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


def without(x: np.ndarray, tones: tuple[float, ...]) -> np.ndarray:
    """a sound with what lies within about 60 cents of these tones taken out"""
    if not tones:
        return x
    n = 2 * len(x)
    f = np.maximum(np.fft.rfftfreq(n, 1 / FS), 1)
    keep = np.ones(len(f))
    for t in tones:
        keep *= np.clip(np.abs(np.log2(f / t)) * 20 - .5, 0, 1)   # (sloped from 90 cents to 30)
    return np.fft.irfft(np.fft.rfft(x, n) * keep, n)[:len(x)]


def only(fit: Fit, strokes: list[str]) -> Fit:
    """the fit of some of its strokes: can the instrument play these at all, or is it the others that hold it back?"""
    keep = tuple(s for s in fit.strokes if s.name in strokes)
    names = {n for s in keep for n in (s.name, s.like)}
    return replace(fit, strokes=keep, params=tuple(p for p in fit.params if ':' not in p.id or p.id.partition(':')[2] in names))


class Judge:
    """How far a fit's values are from its recordings. takes: sounds in place of the recordings' (the tests)."""

    def __init__(self, fit: Fit, takes: dict[str, list[np.ndarray]] | None = None):
        self.fit = fit
        self.takes = real = {s.name: takes[s.name] if takes else [recordings.load(t) for t in s.takes] for s in fit.strokes}
        # what is heard is as much as our render is long: no recording rings on where ours was not played
        self.real = {s.name: [self.compared(x, s) for x in real[s.name]] for s in fit.strokes}
        self.targets = {s.name: Target(self.real[s.name][:1] if s.gesture == 'release' else self.real[s.name], low=fit.lowest(s), heard=s.heard, weights=weights(fit.balance), lone=fit.lone, fade=fit.fade, placed=fit.placed,
                                       background=self.behind(real[s.name][0]) if fit.placed else None) for s in fit.strokes}
        self.notes = {s.name: pitch(self.real[s.name][0], fit.between(s)) for s in fit.strokes if fit.between(s)}
        self.levels = {s.name: level(self.real[s.name][0], min(s.heard, .4)) for s in fit.strokes}

    @staticmethod
    def _end(x, heard):
        return cut(x)[:int(heard * FS)]

    def behind(self, take) -> np.ndarray | None:
        b = background(take)
        return None if b is None else without(b, self.fit.others)

    def compared(self, x, s: Stroke) -> np.ndarray:
        """what of a stroke is compared"""
        return without(self._end(x, s.heard), self.fit.others)

    def stroke(self, i: int, values: dict[str, float] | None) -> tuple[float, float]:
        """(the loss, the level) of one stroke"""
        s = self.fit.strokes[i]
        loss, loud, *terms = np.mean([self._hit(s, values, h) for h in (self.fit.hits if s.gesture == 'strike' else ((1., 1.),))], 0)
        if self.fit.lone == CYMBAL and loss < FAILED:   # (by what the strokes come to together, as a report judges them)
            loss += FAULT * sum(max(terms[NAMES.index(k)] / most - 1, 0.) for k, most in PASS.items())
        return float(loss), float(loud)

    def over(self, s: Stroke, values: dict[str, float] | None, hits=OTHERS, on: tuple[str, int] | None = None) -> dict[str, float]:
        """a stroke's terms, on average over these hits"""
        with ThreadPoolExecutor(len(hits)) as ex:
            T = list(ex.map(lambda h: self.targets[s.name].terms(self.compared(self.fit.play(s, values, on=on, hit=h), s)), hits))
        return {k: float(np.mean([t[k] for t in T])) for k in T[0]}

    def _hit(self, s, values, hit) -> tuple[float, ...]:
        """(the loss, the level, and the loss's terms) of one hit"""
        try:
            x = self.compared(self.fit.play(s, values, quick=True, hit=hit), s)
            off = abs(12 * np.log2(pitch(x, self.fit.between(s)) / self.notes[s.name])) if s.name in self.notes else 0.0
            terms = np.array(list(self.targets[s.name].terms(x).values()))
            out = float(terms @ self.targets[s.name].weights) + PITCH * off, level(x, min(s.heard, .4)), *terms
        except (ValueError, FloatingPointError, np.linalg.LinAlgError):
            return FAILED, 0.0, *np.zeros(len(NAMES))
        return out if np.isfinite(out).all() else (FAILED, 0.0, *np.zeros(len(NAMES)))

    def extra(self, s: Stroke, values: dict[str, float] | None) -> dict[str, float]:
        """what is compared besides, for the report"""
        return {}

    def total(self, parts: list[tuple[float, float]]) -> float:
        """the strokes' losses together, and how much louder one is than another"""
        w = np.array([s.weight for s in self.fit.strokes])
        t = float(np.array([p[0] for p in parts]) @ w / w.sum())
        off = np.array([p[1] - self.levels[s.name] for p, s in zip(parts, self.fit.strokes)])
        for m in {s.mic for s in self.fit.strokes}:
            k = [s.mic == m for s in self.fit.strokes]
            off[k] -= off[k].mean()
        return t + LOUDNESS * float(np.mean(np.abs(off)))


def holding(fit: Fit, some: list[str], values: dict[str, float]) -> Fit:
    """the fit of these values alone, every other one held at `values`, not at how it plays now"""
    rest = {k: v for k, v in values.items() if k not in some and ':' not in k}
    physics, controls = fit.split(rest)
    return replace(fit, settings={**fit.settings, **controls}, params=tuple(p for p in fit.params if p.id in some), held={**fit.held, **physics},
                   kept={**fit.kept, **{k: v for k, v in values.items() if ':' in k and k not in some}})


def tuning(fit: Fit, values: dict[str, float]) -> Fit:
    """The fit of a cymbal's notes alone, by a tap that rings clean. A full stroke's metal stretches, and its notes move and
    spread by that: a change of 2 % in the metal makes how well they match jump about, and a search finds nothing. The first
    stroke's recordings are what it is tuned to; what else it plays with is as `values`."""
    s = fit.strokes[0]
    held = {k: v for k, v in fit.physics(values, s).items() if k not in fit.notes}
    return replace(fit, judge='notes', strokes=(replace(s, velocity=.3, settings={**s.settings, **fit.tap}),), quick={}, held=held,
                   params=tuple(p for p in fit.params if p.id.partition('.')[0] in fit.notes))


class NoteJudge(Judge):
    """only where a tap's notes lie, 10 for not at all at the recording's, and its pitch, 3 a semitone; 0 for as near as another take's"""

    def stroke(self, i, values):
        s = self.fit.strokes[i]
        try:
            x, t = cut(self.fit.play(s, values)), self.targets[s.name]
            return 10 * float(np.average(t.astray(x), weights=(1, 1, .5))) + 3 * t.off(x), 0.0
        except (ValueError, FloatingPointError):
            return FAILED, 0.0

    def total(self, parts):
        return parts[0][0]


def judge(fit: Fit, takes: dict[str, list[np.ndarray]] | None = None) -> Judge:
    if fit.judge == 'notes':
        return NoteJudge(fit, takes)
    if fit.judge == 'keys':
        from .keys import KeyJudge
        return KeyJudge(fit, takes)
    return Judge(fit, takes)


_judge: Judge | None = None


def _begin(fit, takes):
    global _judge
    _judge = judge(fit, takes)


def _one(job):
    return _judge.stroke(*job)


def run(fit: Fit, evaluations: int, seed: int = 1, workers: int | None = None, sigma: float = 0.12, takes=None,
        start: dict[str, float] | None = None, say=None) -> dict:
    """Search: {values, loss, start: {values, loss}, evaluations, seed}. The same seed gives the same values."""
    workers = workers or max(1, (os.cpu_count() or 2) - 4)
    first = start or fit.start()
    os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')   # (the processes are the parallel part)
    total = judge(fit, takes).total
    k = len(fit.strokes)
    with ProcessPoolExecutor(workers, initializer=_begin, initargs=(fit, takes)) as ex:
        was = total(list(ex.map(_one, [(i, first) for i in range(k)])))
        best, loss, made = cma(_costs(ex, fit, total), np.array([p.place(first[p.id]) for p in fit.params]), evaluations, sigma,
                               size=_size(fit), seed=seed, say=say)
    return {'values': {p.id: p.value(u) for p, u in zip(fit.params, best)}, 'loss': loss, 'start': {'values': first, 'loss': was}, 'evaluations': made, 'seed': seed}


def _size(fit: Fit) -> int:
    return max(12, 4 + int(3 * np.log(len(fit.params))) * 2)


def _costs(ex, fit: Fit, total):
    """places in the ranges, a row each -> their losses, worked out by a pool's processes (from any thread)"""
    k = len(fit.strokes)

    def cost(X):
        tries = [{p.id: p.value(u) for p, u in zip(fit.params, x)} for x in X]
        r = list(ex.map(_one, [(i, v) for v in tries for i in range(k)]))
        return [total(r[k * j:k * j + k]) for j in range(len(X))]
    return cost


def _spread(tried: list[tuple[float, np.ndarray]], count: int, apart: float = .1) -> list[np.ndarray]:
    """the best few places that aren't all one: each at least `apart` from the better ones (root mean square, of the ranges)"""
    out = []
    for _, x in sorted(tried, key=lambda t: t[0]):
        if all(np.sqrt(np.mean((x - y)**2)) >= apart for y in out):
            out.append(x)
            if len(out) == count:
                break
    return out


def wide(fit: Fit, searches: int, evaluations: int, polish: int, keep: int = 3, seed: int = 1, workers: int | None = None, takes=None,
         start: dict[str, float] | None = None, say=None) -> dict:
    """A search from many places, for a fit that one search gets stuck in. First `searches` of them on the `rough` grid,
    `evaluations` tries each: the first from `start`, each other from the best of 60 places anywhere in the ranges. Then the best few
    places of each, and `start`, are played as they are heard, and the best `keep` of all searched on from, `polish` tries each. What `run`
    returns, and `finalists`: [{values, loss, search}], best first (search 0: `start`). The same seed gives the same values."""
    workers = workers or max(1, (os.cpu_count() or 2) - 4)
    first = start or fit.start()
    os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
    at = np.array([p.place(first[p.id]) for p in fit.params])
    d, tell = len(at), say or (lambda *_: None)
    rough, full = replace(fit, quick=fit.rough or fit.quick), replace(fit, quick={})
    total = judge(fit, takes).total
    made = [0] * searches

    def search(cost, j):
        rng = np.random.default_rng((seed, j))
        tried = []

        def kept(X):
            f = cost(X)
            tried.extend((v, x.copy()) for v, x in zip(f, X))
            made[j] += len(X)
            return f
        x = at
        if j:
            U = rng.uniform(size=(60, d))
            x = U[int(np.argmin(kept(U)))]
        cma(kept, x, evaluations - made[j], .12 if j == 0 else .2, size=_size(fit), seed=seed * 1000 + j,
            say=lambda _, low: tell(sum(made), low, f'search {j + 1}'))
        return _spread(tried, 5)

    with ThreadPoolExecutor(searches) as lots:   # (a search only waits for the processes: they all share those)
        with ProcessPoolExecutor(workers, initializer=_begin, initargs=(rough, takes)) as ex:
            cost = _costs(ex, rough, total)
            found = [(j, x) for j, xs in enumerate(lots.map(lambda j: search(cost, j), range(searches))) for x in xs]
        with ProcessPoolExecutor(workers, initializer=_begin, initargs=(full, takes)) as ex:
            cost = _costs(ex, full, total)
            was, *heard = cost(np.array([at, *(x for _, x in found)]))
            found, heard = [(-1, at), *found], [was, *heard]   # (where it began may be the best of them yet)
            chosen = []
            for i in np.argsort(heard, kind='stable'):   # (one of each search: two of one are much the same cymbal)
                if found[i][0] not in [found[k][0] for k in chosen]:
                    chosen.append(int(i))
            chosen = chosen[:keep]
            ends = list(lots.map(lambda n: cma(cost, found[chosen[n]][1], polish, .05, size=_size(fit), seed=seed * 1000 + 500 + n,
                                               say=lambda m, low: tell(m, low, f'finalist {n + 1}')), range(len(chosen))))
    named = lambda x: {p.id: p.value(u) for p, u in zip(fit.params, x)}
    finalists = sorted(({'values': named(x), 'loss': loss, 'search': found[i][0] + 1, 'chosen at': heard[i]} for i, (x, loss, _) in zip(chosen, ends)), key=lambda r: r['loss'])
    return {**{k: finalists[0][k] for k in ('values', 'loss')}, 'start': {'values': first, 'loss': was},
            'evaluations': sum(made) + len(found) + sum(e[2] for e in ends), 'seed': seed, 'finalists': finalists}
