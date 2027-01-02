"""What is compared of a piano's notes besides the loss: parts a listener heard wrong while the loss alone was content.

    haze       between a note's tones there is a wash, of every other string and the soundboard: its level by band and
               time, only where the recording's stands over its own background
    overtones  each of the first ten's level against the note's own loudest four, and its pitch: at each microphone by itself,
               for the two together can cancel a tone that either hears well
    falls      how each octave of a note dies away over 3.5 s, against its own beginning
    whine      how much louder than the recording's an overtone of 1 to 8 kHz still rings, half a second on and later
    loudness   of each stroke as it rings, against others of the same key only: the recordings' hardest stroke of every key was
               brought to the same peak, so they don't tell how loud one key is against another
    releases   how what is left dies away once a key is let go, and how loud it is against the note

Each is in units of its own (dB, cents), weighted by how far two fits a listener told apart were from each other.
"""
import numpy as np

from .fits import FAILED, Fit, Judge, Stroke
from . import recordings
from .recordings import load
from .sounds import FS, ear, onset

SECONDS = 3.6                   # of a note, from its onset
HAZE, OVERTONES, CENTS, FALLS, WHINE, LOUD, RELEASE = 1 / 6, 1 / 5, 1 / 4, 1 / 4, 1 / 4, 1 / 4, 1 / 5   # what a dB, or a cent, of each counts
BANDS = ((40, 100), (100, 220), (300, 480), (570, 1000), (1000, 2000), (2000, 4000), (4000, 8000))
TIMES = ((0, .1), (.1, .3), (.3, .8))
AT = (0, .1, .3, .6, 1.0, 1.6, 2.4, 3.3)
OCTAVES = tuple(62.5 * 2**i for i in range(9))   # the falls' edges (Hz), and when (s): the middles of fifths of a second
FALLING = (.15, .4, .7, 1.1, 1.6, 2.3, 3.3)
LATE = ((.5, .8), (1.0, 1.5))
AFTER = (0, .05, .1, .2, .3, .5, .7)
N = 1 << 15
F = np.fft.rfftfreq(N, 1 / FS)


def note(x: np.ndarray) -> np.ndarray:
    """a note from its onset, SECONDS long"""
    x = np.asarray(x, float)
    x = x[onset(x if x.ndim == 1 else x.mean(1)):][:int(SECONDS * FS)]
    return np.concatenate([x, np.zeros((int(SECONDS * FS) - len(x), *x.shape[1:]))])


def partials(stroke: Stroke, count: int) -> np.ndarray:
    """where a stiff string's overtones lie (Hz)"""
    n = np.arange(1, count + 1)
    return n * stroke.tuned[0] * np.sqrt(1 + stroke.tuned[1] * n * n)


def _db(x) -> float:
    return 10 * np.log10(np.mean(x**2) + 1e-20)


def _density(z, keep):
    """dB a hertz in each band, by its middle bin (a haze's mean is 1/ln 2 of its median)"""
    p = np.abs(np.fft.rfft(z * np.hanning(len(z)), N))**2 / len(z)
    out = []
    for lo, hi in BANDS:
        m = (F >= lo) & (F < hi)
        out.append(10 * np.log10(np.median(p[m & keep]) / np.log(2) + 1e-20) if (m & keep).sum() > .25 * m.sum() else np.nan)
    return np.array(out)


def background(names) -> np.ndarray | None:
    """a recorder's own noise, for each stretch of time and band: the ends of notes long gone by then"""
    out = []
    for a, b in TIMES:
        n = int((b - a) * FS)
        d = [_density(x[-k * FS // 2 - n:][:n], np.ones(len(F), bool)) for x in (load(t)[:8 * FS] for t in names) for k in (1, 2, 3)]
        out.append(np.median(d, 0) if d else np.full(len(BANDS), -np.inf))
    return np.concatenate(out)


def haze(x, stroke: Stroke) -> np.ndarray:
    """dB against the note's first 0.3 s"""
    away = np.min(np.abs(F[:, None] - partials(stroke, 59)[None]), 1) > 40
    return np.concatenate([_density(x[int(a * FS):int(b * FS)], away) for a, b in TIMES]) - _db(x[:int(.3 * FS)])


def _octaves(z) -> np.ndarray:
    """dB of each octave, the microphones' powers together"""
    p = (np.abs(np.fft.rfft(z * np.hanning(len(z))[:, None], axis=0))**2).sum(1) / len(z)**2
    f = np.fft.rfftfreq(len(z), 1 / FS)
    return np.array([10 * np.log10(p[(f >= a) & (f < b)].sum() + 1e-20) for a, b in zip(OCTAVES, OCTAVES[1:])])


def falls(x) -> np.ndarray:
    """dB, a row for each of FALLING, of each octave"""
    return np.array([_octaves(x[int((t - .1) * FS):int((t + .1) * FS)]) for t in FALLING])


def tones(x, stroke: Stroke) -> tuple[np.ndarray, np.ndarray]:
    """the first ten overtones' pitches (Hz) and levels (dB), over 1.4 s; by the microphones' powers together"""
    n = 1 << 16
    p = np.sqrt((np.abs(np.fft.rfft(x[FS // 20:][:n] * np.hanning(n)[:, None], 2 * n, axis=0))**2).mean(1))
    df, out = FS / 2 / n, []
    for f in partials(stroke, 10):
        if f > 12000:
            break
        i, w = int(f / df), max(6, int(.02 * f / df))
        j = i - w + int(np.argmax(p[i - w:i + w + 1]))
        a, b, c = np.log(p[j - 1:j + 2] + 1e-9)
        out.append(((j + .5 * (a - c) / (a - 2 * b + c + 1e-12)) * df, 20 * np.log10(p[j] + 1e-9)))
    hz, level = np.array(out).T
    return hz, level


def late(x, stroke: Stroke) -> np.ndarray:
    """dB against the note's first 0.3 s, as heard: each overtone of 1 to 8 kHz at each of LATE"""
    f = partials(stroke, 40)
    out = []
    for a, b in LATE:
        z = x[int(a * FS):int(b * FS)]
        p = (np.abs(np.fft.rfft(z * np.hanning(len(z))[:, None], N, axis=0))**2).mean(1) * ear(F)**2 / len(z)**2
        out.append([10 * np.log10(p[(F > g * .98) & (F < g * 1.02)].max() + 1e-20) for g in f[(f > 1000) & (f < 8000)]])
    z = x[:int(.3 * FS)]
    return np.array(out) - 10 * np.log10((np.abs(np.fft.rfft(z, axis=0))**2 * ear(np.fft.rfftfreq(len(z), 1 / FS))[:, None]**2).sum(0).mean() / len(z)**2 + 1e-20)


def _rms(d) -> float:
    return float(np.sqrt(np.nanmean(d**2)))


class KeyJudge(Judge):
    def __init__(self, fit: Fit, takes: dict[str, list[np.ndarray]] | None = None):
        heard = {s.name: takes[s.name][0] if takes else recordings.load(s.takes[0], both=True) for s in fit.strokes if s.gesture != 'release'}
        super().__init__(fit, {k: [x if x.ndim == 1 else x.mean(1) for x in v] for k, v in takes.items()} if takes else None)
        floor = background(() if takes else fit.quiet) + 3
        ends = [_octaves(x[-k * FS // 2 - FS // 5:][:FS // 5]) for t in (() if takes else fit.quiet) for x in (recordings.load(t, both=True)[:8 * FS],) for k in (1, 2, 3)]
        self.hiss = np.median(ends, 0) + 6 if ends else np.full(len(OCTAVES) - 1, -np.inf)
        self.known = {}
        for s in fit.strokes:
            x = self.takes[s.name][0]
            if s.gesture == 'release':
                self.known[s.name] = self.falling(x[int(.09 * FS):], self.takes[s.name][1])   # it is loudest there, the damper settled
            else:
                two = note(heard[s.name])
                x = two.mean(1)
                self.known[s.name] = haze(x, s), floor - _db(x[:int(.3 * FS)]), tones(two, s), self.over_time(x), falls(two), late(two, s)

    @staticmethod
    def over_time(x) -> np.ndarray:
        return np.array([_db(x[int(a * FS):int((a + .15) * FS)]) for a in AT])

    @staticmethod
    def falling(after, struck) -> np.ndarray:
        """dB against the note's own first 0.3 s"""
        return np.array([_db(after[int(t * FS):][:FS // 25]) for t in AFTER]) - _db(struck[onset(struck):][:int(.3 * FS)])

    def parts(self, s: Stroke, x: np.ndarray) -> dict[str, float]:
        """a note's parts, dB and cents"""
        two = note(x)
        x = two.mean(1)
        real, floor, (hz, level), _, fell, rang = self.known[s.name]
        ours = haze(x, s)
        wash = np.where(real > floor, ours - real, np.maximum(0, ours - floor))   # over nothing but the recorder's noise, only too much counts
        f, got = tones(two, s)
        a, b = (q - np.sort(q)[-4:].mean() for q in (got, level))
        off = np.clip(a - np.maximum(b, -45), -30, 30)
        off[(b < -45) & (off < 0)] = 0   # one the real piano hardly has
        cents = np.clip(1200 * np.log2(f / hz), -40, 40)[b > b.max() - 30]
        over = np.clip(late(two, s) - np.maximum(rang, -75), 0, 30)   # (under that none is heard)
        mine, hiss = falls(two), self.hiss - fell[0]
        mine, fell, loud = mine[1:] - mine[0], fell[1:] - fell[0], fell[0]
        dies = np.where(fell > hiss, mine - fell, np.maximum(0, mine - np.maximum(fell, hiss)))[:, (loud > loud.max() - 45) & (loud > self.hiss + 10)]
        return {'haze': _rms(np.clip(wash, -25, 25)), 'overtones': _rms(off), 'cents': _rms(cents), 'falls': _rms(np.clip(dies, -25, 25)), 'whine': _rms(over) if over.size else 0.}

    def extra(self, s: Stroke, values: dict[str, float] | None) -> dict[str, float]:
        if s.gesture != 'release':
            return self.parts(s, self.fit.play(s, values, SECONDS + .1, both=True))
        after, struck = self.fit.let_go(s, values, AFTER[-1] + .1)
        d = np.clip(self.falling(after, struck) - self.known[s.name], -30, 30)
        return {'fall': float(np.std(d)), 'level': float(np.mean(d))}

    def hear(self, s: Stroke, two: np.ndarray) -> tuple[float, np.ndarray]:
        """(how far a note is, its loudness over time against the recording's); two: as each microphone hears it"""
        p, x = self.parts(s, two), two.mean(1)
        return (self.targets[s.name](self._end(x, s.heard)) + HAZE * p['haze'] + OVERTONES * p['overtones'] + CENTS * p['cents'] + FALLS * p['falls'] + WHINE * p['whine'],
                self.over_time(note(x)) - self.known[s.name][3])

    def stroke(self, i: int, values: dict[str, float] | None) -> tuple[float, np.ndarray]:
        s = self.fit.strokes[i]
        try:
            if s.gesture == 'release':
                e = self.extra(s, values)
                out = RELEASE * (e['fall'] + .25 * abs(e['level'])), np.zeros(len(AT))
            else:
                out = self.hear(s, self.fit.play(s, values, SECONDS + .1, quick=True, both=True))
        except (ValueError, FloatingPointError, np.linalg.LinAlgError):
            return FAILED, np.zeros(len(AT))
        return out if np.isfinite(out[0]) and np.isfinite(out[1]).all() else (FAILED, np.zeros(len(AT)))

    def total(self, parts) -> float:
        """the notes' mean, each key's strokes' loudness against one another, and the releases' mean"""
        hits = [(s.note, *p) for p, s in zip(parts, self.fit.strokes) if s.gesture != 'release']
        gone = [p[0] for p, s in zip(parts, self.fit.strokes) if s.gesture == 'release']
        g = {n: np.mean([d[0] for k, _, d in hits if k == n]) for n, _, _ in hits}
        loud = np.mean([_rms(np.clip(d - g[n], -25, 25)) for n, _, d in hits])
        return float(np.mean([p for _, p, _ in hits]) + LOUD * loud + (np.mean(gone) if gone else 0))
