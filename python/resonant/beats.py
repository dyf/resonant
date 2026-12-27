"""Bars for a score that has only times (docs/notation.md, "From times to beats"): from its tempo if that is known, or
found from when things are played. The engine then writes each sound on the steps of its beat (runtime/src/notation.cpp).
"""
import json
import math

import numpy as np

from . import _resonant
from .compare import Sound

HOP = 0.01                        # s: a frame of the search
SLOWEST, FASTEST = 50, 220        # beats a minute
USUAL = 115                       # beats a minute: a tempo people count in
LOW = {'kick': 1.0, 'bass': 0.8, 'crash': 1.0, 'floor': 0.3, 'guitar': 0.4}   # what marks a bar's first beat
MARGIN = 1e-6


def bars(starts: list[float], metres: list[tuple[int, int]], near: float) -> dict:
    """Bars that begin at these times (one more for the last's end), as they are written: a bar keeps the tempo before it if
    the next then begins within `near` seconds of when it should, and otherwise has the roundest tempo that does."""
    out, now, tempo = [], round(max(0.0, starts[0]), 3), None
    start = now
    for (n, unit), want in zip(metres, starts[1:]):
        if tempo is None or abs(now + 60 * n / tempo - want) > near:
            exact = 60 * n / max(want - now, MARGIN)
            tempo = next((t for t in (round(exact, d) for d in range(6)) if t > 0 and abs(now + 60 * n / t - want) <= near / 2), exact)
            tempo = min(max(tempo, 10), 1000)
        out.append({'beats': n, 'unit': unit, 'tempo': float(tempo)})
        now += 60 * n / tempo
    return {'start': start, 'bars': out}


def _moments(sounds: list[Sound]) -> tuple[np.ndarray, np.ndarray]:
    """when anything begins, and how much does"""
    t = np.array([s.t for s in sounds])
    w = np.array([(0.5 if s.piece in ('hihat', 'ride') else 1.0) * (0.3 + (0.7 if s.vel is None else s.vel)) for s in sounds])
    return t, w


def _track(strength: np.ndarray, period: float) -> np.ndarray:
    """The beats (frames) that fall where most is played, about a period apart"""
    lags = np.arange(max(1, int(period * 0.7)), int(period * 1.4) + 2)
    toll = 8 * np.log2(lags / period) ** 2 * 10
    n = len(strength)
    best, back = np.zeros(n), np.full(n, -1)
    for t in range(n):
        reach = lags[lags <= t]
        if len(reach):
            got = best[t - reach] - toll[:len(reach)]
            k = int(np.argmax(got))
            if got[k] > 0:
                best[t], back[t] = got[k], t - reach[k]
        best[t] += strength[t]
    t = n - 1 - int(np.argmax(best[::-1][:int(period) + 1]))
    out = []
    while t >= 0:
        out.append(t)
        t = back[t]
    return np.array(out[::-1], float)


def _smooth(beats: np.ndarray, t: np.ndarray, w: np.ndarray) -> np.ndarray:
    """Beat times (s) from the frames': each where the things near it say, and those around it, so one late note doesn't move it"""
    n = np.arange(len(beats))
    seen, trust = beats.copy(), np.full(len(beats), 0.05)
    gap = np.median(np.diff(beats)) if len(beats) > 1 else 0.5
    for i, b in enumerate(beats):
        near = np.abs(t - b) < min(0.05, gap / 6)
        if near.any():
            seen[i], trust[i] = np.average(t[near], weights=w[near]), 1
    if len(beats) < 3:
        return seen
    line = np.polyval(np.polyfit(n, seen, 1, w=np.sqrt(trust)), n)
    if np.sqrt(np.average((seen - line) ** 2, weights=trust)) < 0.02:   # one tempo
        return line
    out = np.empty(len(beats))
    for i in n:
        near = np.exp(-((n - i) / 3.0) ** 2) * trust
        c = np.polyfit(n - i, seen, 1, w=np.sqrt(near))
        out[i] = c[1]
    return out


def _fill(beats: np.ndarray, first: float, last: float) -> np.ndarray:
    """on at the ends' tempo, to before the first sound (never before 0) and past the last"""
    out = list(beats)
    head = out[min(4, len(out) - 1)] - out[0]
    head = head / min(4, len(out) - 1) if len(out) > 1 else 0.5
    tail = (out[-1] - out[max(0, len(out) - 5)]) / min(4, len(out) - 1) if len(out) > 1 else 0.5
    while out[0] > first + 0.06 and out[0] - head > -0.02:
        out.insert(0, out[0] - head)
    out[0] = max(out[0], 0.0)
    while out[-1] <= last + 1e-9:
        out.append(out[-1] + tail)
    return np.array(out)


def _marks(sounds: list[Sound], beats: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """on each beat: how much of the low end begins, whether the snare is struck hard, whether anything begins"""
    low, snare, any_ = np.zeros(len(beats)), np.zeros(len(beats)), np.zeros(len(beats))
    gap = np.median(np.diff(beats)) if len(beats) > 1 else 0.5
    for s in sounds:
        i = int(np.argmin(np.abs(beats - s.t)))
        if s.what != 'choke' and abs(beats[i] - s.t) < min(0.07, gap / 6):   # (a finger put down is not a stroke)
            v = 0.7 if s.vel is None else s.vel
            low[i] += LOW.get(s.piece, 0) * v
            any_[i] = 1
            if s.piece == 'snare' and v > 0.45:
                snare[i] = 1
    return np.minimum(low, 2.5), snare, any_


def _metre(low: np.ndarray, snare: np.ndarray, metre: int | None) -> tuple[float, int, int]:
    """(how well it fits, beats in a bar, which beat the first bar begins on): the low drums and the crash on the first, the
    snare on two and four"""
    n = len(low)
    best = None
    for m in ([metre] if metre else [4, 3]):
        for k in range(min(m, n)):
            at = np.arange(k, n, m)
            rest = np.setdiff1d(np.arange(n), at)
            score = low[at].mean() - (low[rest].mean() if len(rest) else 0) - snare[at].mean()
            if m == 4:
                back = np.concatenate([at - 3, at - 1, at + 1, at + 3])
                back = np.unique(back[(back >= 0) & (back < n)])
                score += 0.6 * snare[back].mean() if len(back) else 0
            score = score * len(at) / (len(at) + 1) + 0.25 * (m == 4) - 0.3 * (k > 0)   # (a few bars say little: most music is in four, from the one)
            if best is None or score > best[0] + 1e-9:
                best = (score, m, k)
    return best


# What speaks for a way of counting, and how much. Fitted (a softmax over each song's candidates) on 38 short grooves of 25
# kinds, each as written and with 8 ms of noise; on kinds left out of the fit it picked the right beat about 70% of the time,
# and over 80% but for a factor of two.
WEIGHTS = {'steps': -0.248,     # nats an onset costs to write
           'beats': -2.97,     # beats an onset
           'tempo': 1.201,      # octaves above the usual tempo
           'tempo2': -2.199,    # that squared
           'metre': 2.852,      # how well the bars fit (_metre)
           'onbeat': 1.932,     # the share of what is played that is on a beat
           'empty': -2.592,     # the share of the beats with nothing on them
           'low': 2.247,        # the low end on a beat
           'snare': 5.817,      # the share of the beats with a hard snare stroke
           'shift': -0.243}     # counted between the strongest places


def candidates(events: list[dict], sounds: list[Sound], tempo: float | None = None, metre: int | None = None) -> list[tuple[list[float], np.ndarray]]:
    """Beats it could be counted in, each with what speaks for and against it (WEIGHTS)"""
    t, w = _moments(sounds)
    first, last = t.min(), t.max()
    frames = np.zeros(int(last / HOP) + 3)
    np.add.at(frames, np.round(t / HOP).astype(int), w)
    frames = np.sqrt(np.convolve(frames, np.exp(-np.arange(-4, 5) ** 2 / (2 * 1.5 ** 2)), 'same'))
    frames /= max(frames[frames > 0.1].mean(), 1e-9)
    if tempo:
        tempos = [tempo]
    else:
        lags = np.arange(int(60 / FASTEST / HOP), int(60 / SLOWEST / HOP) + 2)
        x = frames - frames.mean()
        acf = np.array([np.dot(x[:-k], x[k:]) / len(x) if k < len(x) else 0 for k in lags])
        tops = [i for i in range(len(lags)) if acf[i] == acf[max(0, i - 2):i + 3].max()]
        tempos = [60 / HOP / lags[i] for i in sorted(tops, key=lambda i: -acf[i])[:14]] or [120.0]
    moments = len(np.unique(np.round(t / 0.02)))
    begun = json.dumps({'events': events})
    out: list[tuple[list[float], np.ndarray]] = []
    for bpm in tempos:
        track = _track(frames, 60 / bpm / HOP) * HOP
        if len(track) < 2:
            track = np.array([track[0], track[0] + 60 / bpm])
        track = _smooth(track, t, w)
        for shift in (0, 1):
            beats = track if not shift else track[:-1] + np.diff(track) / 2
            if len(beats) < 2:
                continue
            beats = _fill(beats, first, last)
            real = 60 / float(np.median(np.diff(beats)))
            if np.any(np.diff(beats) < 0.06) or (not tempo and not 0.95 * SLOWEST < real < 1.05 * FASTEST):
                continue
            if any(len(b) == len(beats) and np.abs(b - beats).max() < 0.02 for _, b in out):
                continue
            given = bars(list(beats), [(1, 4)] * (len(beats) - 1), 0.004)
            cost = _resonant.write_notation(begun, json.dumps(given))[2]
            low, snare, something = _marks(sounds, beats[:-1])
            on = np.abs(t[:, None] - beats[None, :]).min(1) < min(0.05, 10 / real)
            octaves = math.log2(real / USUAL)
            out.append(([min(cost / moments, 20.0), len(beats) / moments, octaves, octaves ** 2, _metre(low, snare, metre)[0], float(np.average(on, weights=w)),
                         1 - something.mean(), low.mean(), snare.mean(), shift], beats))
    return out


def find(score: dict, sounds: list[Sound], tempo: float | None, metre: tuple[int, int] | None) -> dict:
    """The likeliest bars for a score's events, at the tempo and in the metre given, or at any and in 4/4 or 3/4"""
    beats, unit = metre or (None, 4)
    most = candidates(score['events'], sounds, tempo, beats) if sounds else []
    if not most:
        n, bpm = beats or 4, tempo or 120.0
        last = max((s.t for s in sounds), default=0.0)
        return bars([i * n * 60 / bpm for i in range(math.ceil((last * bpm / 60 + MARGIN) / n) + 2)], [(n, unit)] * (math.ceil((last * bpm / 60 + MARGIN) / n) + 1), 0.004)
    track = max(most, key=lambda c: sum(w * x for w, x in zip(WEIGHTS.values(), c[0])))[1]
    low, snare, _ = _marks(sounds, track[:-1])
    _, m, k = _metre(low, snare, beats)
    if k and min(s.t for s in sounds) > track[k] - 0.06:   # nothing comes before the first whole bar
        track, k = track[k:], 0
    groups = ([(k, unit)] if k else []) + [(m, unit)] * (math.ceil((len(track) - 1 - k) / m) + 1)
    edges = np.cumsum([0] + [n for n, _ in groups])
    gap = track[-1] - track[-2]
    track = np.append(track, track[-1] + gap * np.arange(1, edges[-1] - len(track) + 2)) if edges[-1] >= len(track) else track
    return bars([float(track[i]) for i in edges], groups, 0.012)
