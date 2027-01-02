"""How far one score is from another, by what a listener hears (docs/notation.md, "How close two transcriptions are").

A score becomes its sounds: strokes, the foot's chick, chokes, scratches and notes (a chord is its notes). Each sound of
one score is paired with at most one of the other: the same piece doing the same thing, a note within half a semitone,
begun within the tolerance. A pair costs up to 1, a quarter each for how far apart the two are in time, strength, length
and way of playing; a sound left alone costs 1/2. The pairing is the cheapest there is, and the distance is its cost over
the most it could be: 0 for the same sounds, 1 for nothing in common, and the same both ways round.
"""
from collections import Counter
from dataclasses import dataclass, field

import numpy as np

from . import _resonant

NAMES = ['C', 'C#', 'D', 'D#', 'E', 'F', 'F#', 'G', 'G#', 'A', 'A#', 'B']
PEDAL_SOON = 0.03   # s: a pedal moved this soon after a stroke is where that stroke is heard
NEAR_SPOT = 0.15    # an exact place this close to a named spot is on it


@dataclass
class Sound:
    """One thing heard: a stroke, foot, choke, scratch or note."""
    t: float
    piece: str
    what: str
    vel: float | None = None
    pitch: float | None = None   # where a note starts, bend and all (a MIDI note)
    end: float | None = None     # when a note or choke is let go
    how: str = ''                # the named spot struck; a note 'hammered' or 'slid' to
    shut: float | None = None    # a hi-hat stroke: how far its pedal is down, 0 to 1
    moves: list = field(default_factory=list, repr=False)   # a note's (seconds after it starts, its pitch, its vibrato)

    @property
    def name(self) -> str:
        if self.what == 'note':
            p = round(self.pitch)
            return f'{self.piece} {NAMES[p % 12]}{p // 12 - 1}'
        if self.what == 'stroke':
            return f'{self.piece} {self.how}'.strip()
        return f'{self.piece} {self.what}'


def sounds(kit: dict, events: list[dict], end: float) -> list[Sound]:
    """What a score's events sound, by time. end: when what still rings is over."""
    pieces = {p['id']: p for p in _resonant.pieces()}
    pedal0 = next(c['default'] for i in _resonant.instruments() if i['id'] == 'hihat' for c in i['controls'] if c['id'] == 'pedal')
    out: list[Sound] = []
    events = sorted(events, key=lambda e: e['t'])   # (stable: at one time, in the score's order)
    for piece in dict.fromkeys(e['piece'] for e in events):
        if piece not in pieces:   # (master)
            continue
        info = pieces[piece]
        ringing: list[tuple[Sound, bool]] = []   # a note, and whether it is a chord's
        choke, bend, vib = None, 0.0, 0.0
        feet = {'sustain': 0.0, 'sostenuto': 0.0}   # a piano's pedals: what they keep ringing when its key is let go
        kept: list[tuple[Sound, bool]] = []         # ... in the sostenuto pedal's
        up: list[tuple[Sound, bool]] = []           # ... and its key already up
        pedal, foot, shut = float((kit.get(piece) or {}).get('pedal', info['preset'].get('pedal', pedal0))), False, []

        def let_go(t, which):
            for r in [r for r in ringing if which(*r)]:
                r[0].end = t
                ringing.remove(r)

        def note(t, e, pitch, chord):
            how = '' if chord else 'slid' if e.get('slide') else 'hammered' if 'from' in e else ''
            s = Sound(t, piece, 'note', None if how else float(e.get('vel', 0.8)), pitch + bend, how=how, moves=[(0.0, pitch + bend, vib)])
            out.append(s)
            ringing.append((s, chord))
            base[id(s)] = pitch

        base: dict[int, float] = {}   # a ringing note's pitch without its bend
        for e in (e for e in events if e['piece'] == piece):
            t, g = float(e['t']), e.get('gesture')
            if 'pedal' in e.get('set', {}):
                pedal = float(e['set']['pedal'])
                shut.append((t, 1.0 if foot else pedal))
            if g == 'strike':
                at = e.get('where') or e.get('u')
                near = [n for n, xy in info['spots'].items() if at and np.hypot(xy[0] - at[0], xy[1] - at[1]) <= NEAR_SPOT]
                out.append(Sound(t, piece, 'stroke', float(e.get('vel', 1)), how=' '.join([*near[:1], *(['buzz'] if e.get('buzz') else [])])))
            elif g == 'pedal' and info['kind'] == 'piano':
                which = e.get('which', 'sustain')
                if which == 'soft':
                    continue
                if which == 'sostenuto' and feet[which] < 0.5 <= float(e['value']):
                    kept = list(ringing)
                feet[which] = float(e['value'])
                if feet['sostenuto'] < 0.5:
                    kept = []
                for r in [r for r in up if feet['sustain'] < 0.5 and r not in kept]:   # the dampers come down
                    r[0].end = t
                    up.remove(r)
                    ringing.remove(r)
            elif g == 'pedal':
                pedal = float(e['value'])
                shut.append((t, 1.0 if foot else pedal))
            elif g == 'foot':
                foot = bool(e.get('down', True))
                shut.append((t, 1.0 if foot else pedal))
                if foot:
                    out.append(Sound(t, piece, 'foot'))
            elif g == 'press':
                if choke:
                    choke.end, choke = t, None
                if e.get('on', True):
                    choke = Sound(t, piece, 'choke')
                    out.append(choke)
            elif g == 'bend':
                bend, vib = float(e.get('semis', bend)), float(e.get('vib', vib))
                for s, _ in ringing:
                    s.moves.append((t - s.t, base[id(s)] + bend, vib))
                    if t == s.t:   # (bent as it starts)
                        s.pitch, s.moves = base[id(s)] + bend, s.moves[-1:]
            elif g == 'note':
                pitch = float(e['pitch']) if 'pitch' in e else float(info['strings'][int(e['s'])] + e['fret'])
                if e.get('on', True):
                    let_go(t, lambda s, chord: base[id(s)] == pitch)
                    up = [r for r in up if r in ringing]
                    note(t, e, pitch, False)
                elif feet['sustain'] >= 0.5 or any(base[id(s)] == pitch for s, _ in kept):
                    up += [r for r in ringing if base[id(r[0])] == pitch and r[0].t < t and r not in up]
                else:   # (a note begun at this very time is the next one)
                    let_go(t, lambda s, chord: base[id(s)] == pitch and s.t < t)
            elif g == 'chord':
                if e.get('on', True):
                    let_go(t, lambda s, chord: chord)
                    if e.get('mute'):
                        out.append(Sound(t, piece, 'scratch', float(e.get('vel', 0.8))))
                    else:
                        for s, fret in enumerate(e['frets']):
                            if fret is not None:
                                note(t, e, float(info['strings'][s] + fret), True)
                else:
                    let_go(t, lambda s, chord: chord and s.t < t)
        let_go(max(end, events[-1]['t']), lambda *_: True)
        if choke:
            choke.end = max(end, choke.t)
        if info['instrument'] == 'hihat':
            start = float((kit.get(piece) or {}).get('pedal', info['preset'].get('pedal', pedal0)))
            for s in out:
                if s.piece == piece and s.what == 'stroke':
                    s.shut = next((v for t, v in reversed(shut) if t <= s.t + PEDAL_SOON), start)
    return sorted(out, key=lambda s: (s.t, s.piece, s.pitch or 0))


def _bent(a: Sound, b: Sound) -> float:
    """How far apart two notes' pitches are while both ring, each from its own start: mean semitones, half of what
    their vibratos differ by added"""
    both = min(a.end - a.t, b.end - b.t)
    if both <= 0:
        return 0.0
    edges = sorted({0.0, both} | {m[0] for m in a.moves + b.moves if m[0] < both})
    at = lambda s, t: next(m for m in reversed(s.moves) if m[0] <= t)
    total = 0.0
    for lo, hi in zip(edges, edges[1:]):
        x, y = at(a, lo), at(b, lo)
        total += (hi - lo) * (abs(x[1] - y[1]) + abs(x[2] - y[2]) / 2)
    return total / both


def _cost(a: Sound, b: Sound, tolerance: float) -> float:
    """What a pair costs, 0 to 1; a sound of another kind, or too far off in time, 1 too: as much as leaving both alone"""
    if not _alike(a, b, tolerance):
        return 1.0
    parts = abs(a.t - b.t) / tolerance
    if a.vel is not None and b.vel is not None:
        parts += abs(a.vel - b.vel)
    if a.end is not None and b.end is not None:
        long, short = max(a.end - a.t, b.end - b.t), min(a.end - a.t, b.end - b.t)
        parts += 1 - short / long if long > 0 else 0
    how = float(a.how != b.how)
    if a.shut is not None and b.shut is not None:
        how += abs(a.shut - b.shut)
    if a.what == 'note':
        how += _bent(a, b)
    return (parts + min(how, 1.0)) / 4


def _alike(a: Sound, b: Sound, tolerance: float) -> bool:
    return (a.piece == b.piece and a.what == b.what and abs(a.t - b.t) <= tolerance + 1e-9
            and (a.pitch is None or abs(a.pitch - b.pitch) <= 0.5 + 1e-9))


def assign(cost: np.ndarray) -> list[tuple[int, int]]:
    """The cheapest way to give every row a column of its own, or every column a row (the Hungarian method)."""
    if cost.shape[0] > cost.shape[1]:
        return [(r, c) for c, r in assign(cost.T)]
    n, m = cost.shape
    u, v = np.zeros(n + 1), np.zeros(m + 1)
    row, way = np.zeros(m + 1, int), np.zeros(m + 1, int)   # a column's row (from 1; 0: none), and the column before it
    for i in range(1, n + 1):
        row[0], j = i, 0
        least, used = np.full(m + 1, np.inf), np.zeros(m + 1, bool)
        while row[j]:
            used[j] = True
            r = row[j]
            now = cost[r - 1] - u[r] - v[1:]
            better = ~used[1:] & (now < least[1:])
            least[1:][better], way[1:][better] = now[better], j
            to = int(np.argmin(np.where(used, np.inf, least)))
            step = least[to]
            u[row[used]] += step
            v[used] -= step
            least[~used] -= step
            j = to
        while j:
            row[j], j = row[way[j]], way[j]
    return [(int(row[j]) - 1, j - 1) for j in range(1, m + 1) if row[j]]


def _pairs(a: list[Sound], b: list[Sound], tolerance: float, kind, cost, alike) -> list[tuple[int, int]]:
    """The cheapest pairing: each kind by itself, and each stretch of it with a gap longer than the tolerance around it"""
    groups: dict = {}
    for side, xs in enumerate((a, b)):
        for i, s in enumerate(xs):
            groups.setdefault(kind(s), []).append((s.t, side, i))
    out = []
    for g in groups.values():
        g.sort()
        cuts = [i for i in range(1, len(g)) if g[i][0] - g[i - 1][0] > tolerance + 1e-9]
        for lo, hi in zip([0, *cuts], [*cuts, len(g)]):
            left, right = ([i for _, side, i in g[lo:hi] if side == k] for k in (0, 1))
            if left and right:
                c = np.array([[cost(a[i], b[j], tolerance) for j in right] for i in left])
                out += [(left[r], right[k]) for r, k in assign(c) if alike(a[left[r]], b[right[k]], tolerance)]
    return sorted(out)


@dataclass
class Comparison:
    """What compare() found."""
    distance: float                         # 0: the same sounds; 1: nothing in common
    pairs: list[tuple[Sound, Sound]]        # the sounds found: (the truth's, the guess's)
    missed: list[Sound]                     # the truth's that the guess has not
    extra: list[Sound]                      # the guess's that the truth has not
    confused: list[tuple[Sound, Sound]]     # of those, a missed one and an extra at the same time: heard as something else
    tolerance: float

    @property
    def precision(self) -> float:
        """how much of the guess is there in the truth"""
        return len(self.pairs) / max(1, len(self.pairs) + len(self.extra)) if self.extra or self.pairs else 1.0

    @property
    def recall(self) -> float:
        """how much of the truth is there in the guess"""
        return len(self.pairs) / max(1, len(self.pairs) + len(self.missed)) if self.missed or self.pairs else 1.0

    @property
    def f(self) -> float:
        return 2 * len(self.pairs) / n if (n := 2 * len(self.pairs) + len(self.missed) + len(self.extra)) else 1.0

    def pieces(self) -> dict[str, dict]:
        """Each piece by itself: {'found', 'missed', 'extra', and over the found ones: 'late' (ms, the guess after the
        truth), 'off' (ms, either way), 'vel' (either way, 0 to 1; None: nothing with a strength)}"""
        out = {}
        for p in sorted({s.piece for s in self.missed + self.extra} | {a.piece for a, _ in self.pairs}):
            pairs = [(a, b) for a, b in self.pairs if a.piece == p]
            late = [1000 * (b.t - a.t) for a, b in pairs]
            vel = [abs(a.vel - b.vel) for a, b in pairs if a.vel is not None and b.vel is not None]
            out[p] = {'found': len(pairs), 'missed': sum(s.piece == p for s in self.missed), 'extra': sum(s.piece == p for s in self.extra),
                      'late': float(np.mean(late)) if late else None, 'off': float(np.mean(np.abs(late))) if late else None,
                      'vel': float(np.mean(vel)) if vel else None}
        return out

    def confusions(self) -> dict[str, int]:
        """{'snare -> tom1': 3}: what was heard as something else, the most often first"""
        return dict(Counter(f'{a.name} -> {b.name}' for a, b in self.confused).most_common())


def compare(truth: list[Sound], guess: list[Sound], tolerance: float) -> Comparison:
    if not tolerance > 0:
        raise ValueError(f'the tolerance is a time above 0, not {tolerance!r}')
    pairs = _pairs(truth, guess, tolerance, lambda s: (s.piece, s.what), _cost, _alike)
    mine, theirs = {i for i, _ in pairs}, {j for _, j in pairs}
    missed, extra = [s for i, s in enumerate(truth) if i not in mine], [s for j, s in enumerate(guess) if j not in theirs]
    # what is left at the same time is one sound taken for another: of the same piece rather than of another
    close = lambda a, b, tol: abs(a.t - b.t) <= tol + 1e-9
    mixed = _pairs(missed, extra, tolerance, lambda s: 0, lambda a, b, tol: (abs(a.t - b.t) / tol + (a.piece != b.piece)) / 3 if close(a, b, tol) else 1.0, close)
    total = len(truth) + len(guess)
    cost = 2 * sum(_cost(truth[i], guess[j], tolerance) for i, j in pairs) + len(missed) + len(extra)
    return Comparison(cost / total if total else 0.0, [(truth[i], guess[j]) for i, j in pairs], missed, extra,
                      [(missed[i], extra[j]) for i, j in mixed], tolerance)
