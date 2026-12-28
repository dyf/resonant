"""Songs to train a transcriber on (docs/songs.md): any number of them in the notation, each made from a seed out of the
songs in library/. A person (or a language model) wrote those; here their forms, keys, tempos, grooves, fills, playing,
instruments and mixes are varied, so that no two songs are the same and each still hangs together.

A song is taken apart into bars, lines, beats and steps (the standard spelling, so there is one way to say each thing),
changed there, and put together again. The engine reads every change: one it refuses is taken back.
"""
import random
import re
from dataclasses import dataclass, field, replace
from pathlib import Path

from . import _resonant

LIBRARY = Path(__file__).with_name('library')
STRINGS = {'bass': {'E': 28, 'A': 33, 'D': 38, 'G': 43}, 'guitar': {'E': 40, 'A': 45, 'D': 50, 'G': 55, 'B': 59, 'e': 64}}
FRETS = {'bass': 20, 'guitar': 22}
DRUMS = ('kick', 'snare', 'hihat', 'pedal', 'tom1', 'tom2', 'floor', 'crash', 'ride')   # with the hi-hat's pedal, whose line is its own
TOMS = ('tom1', 'tom2', 'floor')
NAMES = ('C', 'C#', 'D', 'D#', 'E', 'F', 'F#', 'G', 'G#', 'A', 'A#', 'B')
TRIPLETS = ('blues', 'swing')   # the styles whose beats are in three


class Chance:
    """Everything a seed decides. Built on random() alone, which Python keeps the same from version to version."""

    def __init__(self, of: str):
        self.random = random.Random(of).random

    def happens(self, p: float) -> bool:
        return self.random() < p

    def between(self, lo: float, hi: float) -> float:
        return lo + (hi - lo) * self.random()

    def whole(self, lo: int, hi: int) -> int:
        """lo to hi, both included"""
        return min(hi, lo + int(self.random() * (hi - lo + 1)))

    def pick(self, of):
        return of[self.whole(0, len(of) - 1)]

    def weighed(self, of: dict):
        x = self.random() * sum(of.values())
        for k, w in of.items():
            x -= w
            if x < 0:
                return k
        return k

    def shuffled(self, of) -> list:
        left, out = list(of), []
        while left:
            out.append(left.pop(self.whole(0, len(left) - 1)))
        return out

    def normal(self, sd: float = 1) -> float:
        """near enough normal, and never past 3.5 sd"""
        return sd * 1.7320508075688772 * (self.random() + self.random() + self.random() + self.random() - 2)

    def near(self, v: float, sd: float, lo: float, hi: float) -> float:
        return min(hi, max(lo, v + self.normal(sd)))


# ---- a song taken apart ----

@dataclass
class Bar:
    metre: tuple[int, int]
    tempo: float
    name: str = ''
    lines: dict[str, list[list[list[str]]]] = field(default_factory=dict)   # piece -> its voices -> beats -> steps

    def copy(self) -> 'Bar':
        return replace(self, lines={p: [[list(b) for b in v] for v in vs] for p, vs in self.lines.items()})


@dataclass
class Song:
    settings: dict[str, dict[str, str]]
    sections: list[tuple[str, list[Bar]]]


@dataclass
class Made:
    """A generated song: its text, and what it was made of."""
    text: str
    about: dict


STEP = re.compile(r'\{[^}]*\}|\S+')


def parse(text: str) -> Song:
    """a song in the notation, taken apart (a name on a bar begins a section)"""
    settings, sections = {}, []
    metre, tempo = (4, 4), 120.0
    for line in _resonant.standard_notation(text).splitlines()[1:]:
        head, _, rest = line.partition(' ')
        if head == 'set':
            piece, *values = rest.split()
            settings.setdefault(piece, {}).update(v.split('=') for v in values)
        elif head == 'bar':
            name = re.search(r'"(.*)"', rest)
            for w in re.sub(r'".*"', '', rest).split():
                if '/' in w:
                    metre = tuple(int(n) for n in w.split('/'))
                else:
                    tempo = float(w)
            if name or not sections:
                sections.append((name[1] if name else '', []))
            sections[-1][1].append(Bar(metre, tempo))
        elif head not in ('seed', 'start', 'also'):
            sections[-1][1][-1].lines.setdefault(head, []).append([STEP.findall(b) for b in rest.split('|')])
    return Song(settings, sections)


def written(bars: list[Bar], settings: dict = {}, first: tuple[str, ...] = ()) -> str:
    """put together again"""
    out = ['resonant 1', *first]
    out += [f'set {p} ' + ' '.join(f'{k}={v}' for k, v in s.items()) for p, s in settings.items() if s]
    now = (None, None)
    for b in bars:
        out.append('bar' + (f' {b.metre[0]}/{b.metre[1]}' if b.metre != now[0] else '') + (f' {b.tempo:.6g}' if b.tempo != now[1] else '')
                   + (f' "{b.name}"' if b.name else ''))
        now = (b.metre, b.tempo)
        out += [f'{p} ' + ' | '.join(' '.join(beat) for beat in v) for p, vs in b.lines.items() for v in vs]
    return '\n'.join(out) + '\n'


def reads(bars: list[Bar]) -> bool:
    try:
        _resonant.notation_score(written(bars))
    except ValueError:
        return False
    return True


def finer(beat: list[str], n: int) -> list[str]:
    """the same beat in n steps (a multiple of what it has)"""
    out = []
    for w in beat:
        rings = w[0] in '-f' or (w[0] in '(uh/' or w[0].isalpha()) and not re.match(r'u?x|X', w) or w.startswith('{') and re.search(r'[A-G]#?\d', w)
        out += [w] + ['-' if rings else '.'] * (n // len(beat) - 1)
    return out


def rest(bar: Bar) -> list[list[str]]:
    return [['.'] for _ in range(bar.metre[0])]


# ---- keys ----

PITCH = re.compile(r'([A-G]#?)(\d)(?=$|[!:@^~+\-}\s])(?:(!|:\d+)?(?:@([A-Za-z]))?)?')


def _shift(word: str, piece: str, by: int) -> str | None:
    """a step moved by semitones; None: off the neck"""
    if word[0] in '-.' or re.match(r'u?x', word):
        return word
    top = FRETS[piece]
    if '(' in word:
        a, b = word.index('('), word.index(')')
        frets = [f if f == 'x' else int(f) + by for f in word[a + 1:b].split('-')]
        if any(f != 'x' and not 0 <= f <= top - 2 for f in frets):
            return None
        return word[:a + 1] + '-'.join(str(f) for f in frets) + word[b:]
    ok = True

    def moved(m):
        nonlocal ok
        p = NAMES.index(m[1]) + 12 * (int(m[2]) + 1) + by
        opens = STRINGS[piece]
        if m[4]:
            ok &= 0 <= p - opens[m[4]] <= top
        ok &= min(opens.values()) <= p <= max(opens.values()) + top - 2
        return f'{NAMES[p % 12]}{p // 12 - 1}{m[3] or ""}' + (f'@{m[4]}' if m[4] else '')
    out = PITCH.sub(moved, word)
    return out if ok else None


def transposed(bars: list[Bar], piece: str, by: int) -> list[Bar] | None:
    """every note of a piece moved by semitones, if its neck has them all"""
    out = [b.copy() for b in bars]
    for b in out:
        for v in b.lines.get(piece, ()):
            for beat in v:
                for k, w in enumerate(beat):
                    beat[k] = _shift(w, piece, by)
                    if beat[k] is None:
                        return None
    return out


def in_another_key(bars: list[Bar], c: Chance) -> tuple[list[Bar], int]:
    for by in c.shuffled(range(-6, 7)):
        guitar = transposed(bars, 'guitar', by)
        for octave in (0, -12, 12):
            both = guitar and transposed(guitar, 'bass', by + octave)
            if both:
                return both, by
    return bars, 0


# ---- form ----

def in_another_form(song: Song, seconds: float, c: Chance) -> list[tuple[str, list[Bar]]]:
    """the song's sections in an order of its own, about as long as asked: begun and ended as the song is, mostly"""
    first, *middle, last = song.sections
    lasts = lambda bars: sum(60 * b.metre[0] / b.tempo for b in bars)
    form, left = [], seconds
    if c.happens(0.7):
        form.append(first)
        left -= lasts(first[1])
    end = last if c.happens(0.85) else None
    left -= lasts(end[1]) if end else 0
    at = c.whole(0, len(middle) - 1) if c.happens(0.35) else 0
    while True:
        name, bars = middle[at % len(middle)]
        if len(bars) >= 8 and c.happens(0.35):   # its first half, and the bar it ends with
            bars = bars[:len(bars) // 2 - 1] + bars[-1:]
        form.append((name, bars))
        left -= lasts(bars)
        if left < 0.5 * lasts(bars):
            break
        at += c.weighed({1: 0.75, 0: 0.1, 2: 0.15})
    return [(n, [b.copy() for b in bars]) for n, bars in form + ([end] if end else [])]


# ---- the drums ----

def drums_of(bars: list[Bar], donor: list[Bar]) -> None:
    """another song's drums under these bars, where the metre is the same"""
    if any(b.metre != donor[0].metre for b in bars + donor):
        return
    for i, b in enumerate(bars):
        d = donor[-1] if i == len(bars) - 1 else donor[i % max(1, len(donor) - 1)]
        for p in DRUMS:
            b.lines.pop(p, None)
        b.lines.update({p: vs for p, vs in d.copy().lines.items() if p in DRUMS})


def strength(bar: Bar, piece: str) -> int:
    """a drum's hardest stroke in a bar, 1 to 9 (0: none)"""
    return max((9 if w[0] == 'X' else int(w[0]) for v in bar.lines.get(piece, ()) for beat in v for w in beat if w[0].isdigit() or w[0] == 'X'), default=0)


def groove(bars: list[Bar], triplets: bool, c: Chance) -> None:
    """a section's drums varied, the same way in each of its bars"""
    swap = c.weighed({'': 0.8, 'ride': 0.12, 'hihat': 0.08})
    thin, ghosts, side, much = c.happens(0.15), c.happens(0.4), c.happens(0.08), c.pick((0, 1, 1, 2.5))
    places = [(q, k) for q in range(8) for k in range(12)]
    drop, add = {at for at in places if c.happens(0.12 * much)}, {(q, k) for q, k in places if c.happens((0.07 if k else 0.12) * much)}
    soft = {at: c.whole(2, 4) for at in places if c.happens(0.16)}
    for b in bars:
        ls, grid = b.lines, 3 if triplets else 4 if b.metre[1] == 4 and b.tempo < 150 else 2 if b.metre[1] == 4 else 1
        if swap == 'ride' and 'hihat' in ls and 'ride' not in ls:
            ls['ride'] = ls.pop('hihat')
            ls.pop('pedal', None)
        elif swap == 'hihat' and 'ride' in ls and 'hihat' not in ls:
            ls['hihat'] = [[[re.sub('@bell', '', w) for w in beat] for beat in v] for v in ls.pop('ride')]
            ls.pop('pedal', None)
        for p in ('hihat', 'ride'):
            if thin and p in ls and 'pedal' not in ls:
                ls[p] = [[[w if k == 0 else '.' for k, w in enumerate(beat)] for beat in v] for v in ls[p]]
        if much and 'kick' in ls and grid > 1:
            hard = strength(b, 'kick')
            for q, beat in enumerate(ls['kick'][0]):
                if len(beat) in (1, 2, grid):
                    beat[:] = finer(beat, grid) if grid % len(beat) == 0 else beat
                    for k in range(len(beat)):
                        if beat[k] != '.' and k and (q, k) in drop:
                            beat[k] = '.'
                        elif beat[k] == '.' and (q, k) in add:
                            beat[k] = str(max(1, hard - c.whole(1, 3)))
        if 'snare' in ls and len(ls['snare'][0]) == b.metre[0]:
            for q, beat in enumerate(ls['snare'][0]):
                if ghosts and grid > 1 and grid % len(beat) == 0:
                    beat[:] = finer(beat, grid)
                    for k in range(1, grid):
                        if beat[k] == '.' and (q, k) in soft:
                            beat[k] = str(soft[q, k])
                if side:
                    beat[:] = [f'{min(8, int(w))}@side' if w.isdigit() and int(w) > 5 else '7@side' if w == 'X' else w for w in beat]


def fill(bar: Bar, triplets: bool, c: Chance) -> None:
    """the end of a bar given to a fill of its own"""
    beats = bar.metre[0]
    n = min(beats, c.weighed({1: 0.35, 2: 0.4, 3: 0.05, 4: 0.2}) * (1 if bar.metre[1] == 4 else 2))
    most = max(1, int(60 / bar.tempo / 0.075))   # as fast as two hands play it
    ways = {k: w for k, w in ({3: 0.8, 6: 0.2} if triplets else {1: 0.05, 2: 0.25, 3: 0.12, 4: 0.5, 6: 0.08}).items() if k <= most} or {1: 1}
    path, at, busy = ['snare', *TOMS], 0 if c.happens(0.7) else c.whole(0, 3), c.between(0.65, 1)
    top = max(5, strength(bar, 'snare'), strength(bar, 'kick') - 1)   # as hard as the bar is
    walk, out = c.pick((0.15, 0.3, 0.6)), {p: [] for p in ('kick', 'snare', *TOMS)}
    for q in range(n):
        steps = c.weighed(ways)
        cells = {p: ['.'] * steps for p in out}
        for k in range(steps):
            if (q or k) and c.happens(walk):
                at = c.pick((at + 1, at + 1, at - 1, 0)) % 4
            if k == 0 or c.happens(busy):
                v = top + c.whole(-1, 1) if k == 0 or c.happens(0.2) else top - c.whole(1, 4)
                w = 'X' if v == 10 else str(v)
                if k == 0 and c.happens(0.12):   # a flam, or a drag
                    w = f'{{{c.whole(3, 4)}-{c.whole(20, 34)} {w}}}' if c.happens(0.6) else f'{{3-{c.whole(48, 58)} 3-{c.whole(22, 30)} {w}}}'
                cells[path[at]][k] = w
        if c.happens(0.6):
            cells['kick'][0] = str(top - c.whole(0, 2))
        for p in out:
            out[p].append(cells[p])
    for p in DRUMS:
        old = bar.lines.get(p, [rest(bar)])[0]
        new = out.get(p) or [['.'] for _ in range(n)]
        line = old[:beats - n] + new
        if any(w != '.' for beat in line for w in beat):
            bar.lines[p] = [line]
        else:
            bar.lines.pop(p, None)


def crash(bar: Bar, c: Chance) -> None:
    """a crash on the bar's first beat, with the kick under it"""
    hard = max(4, strength(bar, 'snare'), strength(bar, 'kick'))
    line = bar.lines.setdefault('crash', [rest(bar)])[0]
    line[0][0] = str(hard - c.whole(0, 1))
    for p in ('hihat', 'ride'):
        if p in bar.lines:
            bar.lines[p][0][0][0] = '.'
    bar.lines.setdefault('kick', [rest(bar)])[0][0][0] = str(hard)


def feet(bars: list[Bar], shut: float, triplets: bool, c: Chance) -> None:
    """the hi-hat's foot, where the song says nothing of it: on two and four under the ride, or a stroke opened"""
    way = c.weighed({'': 0.55, 'open': 0.25, 'chick': 0.2})
    where = c.whole(0, 3)
    for b in bars:
        if 'pedal' in b.lines or b.metre[1] != 4:
            continue
        if way == 'chick' and 'hihat' not in b.lines and 'ride' in b.lines:
            b.lines['pedal'] = [[['f', '.', '.'] if triplets and q % 2 else ['f', '.'] if q % 2 else ['.'] for q in range(b.metre[0])]]
        elif way == 'open' and 'hihat' in b.lines and shut > 0.7:
            q, line = min(where, b.metre[0] - 1), b.lines['hihat'][0]
            n = len(line[q])
            if n < 2 or len(line) != b.metre[0]:
                continue
            pedal = rest(b)
            pedal[0] = [str(round(100 * shut))]
            pedal[q] = finer(pedal[q], n)
            pedal[q][n - 1] = str(c.whole(15, 45))
            line[q][n - 1] = str(c.whole(7, 9))
            if q + 1 < b.metre[0]:
                pedal[q + 1][0] = str(round(100 * shut))
            b.lines['pedal'] = [pedal]


def foot_rests(bars: list[Bar], shut: float, c: Chance) -> float:
    """The hi-hat's pedal where each bar needs it to be: shut as the song has it under the sticks, a little open where the foot
    plays (stamped when it is down already, it makes no sound). Where it is to begin with."""
    shut, still, now, begins = round(100 * shut), c.whole(8, 20), None, None
    for b in bars:
        line = b.lines.get('pedal', [None])[0]
        steps = [w for beat in line or () for w in beat]
        needs = shut if 'hihat' in b.lines else still if any(w[0] == 'f' for w in steps) else None
        if needs is not None and now is None:
            begins = now = needs
        if needs not in (None, now) and not (steps and steps[0] != '.'):
            if line:
                line[0][0] = str(needs)
            else:
                b.lines['pedal'] = [[[str(needs)], *rest(b)[1:]]]
            now = needs
        now = ([int(re.match(r'\d+', w)[0]) for w in steps if w[0].isdigit()] or [now])[-1]
    return (shut if begins is None else begins) / 100


# ---- the strings ----

STRUMS = {False: ('D - | - U | - U | D U', 'D . | D . | D . | D .', '. U | . U | . U | . U', 'D - | - - | D - | - -', 'D - | D U | - U | D U', 'D - | - - | - - | - .',
                  'D - - U | - U D - | - U D - | D - D U', 'D . . D | . . D . | . D . . | D . D .', 'D D | D D | D D | D D', '. . D . | . . D . | . . D . | . . D U'),
          True: ('D - U | D - U | D - U | D - U', '. . U | . . U | . . U | . . U', 'D - - | - - U | - - - | D - .', 'D . . | D . . | D . . | D . .', 'D - - | - - - | D - - | - - .')}


def _chords(line: list[list[str]]) -> list[str] | None:
    """the chord a line has at each beat, if chords (and scratches) are all it has"""
    out, now = [], None
    for beat in line:
        for w in beat:
            if '(' in w:
                now = w[w.index('('):w.index(')') + 1]
            elif not re.match(r'[-.]|u?x', w):
                return None
        out.append(now)
    first = next((x for x in out if x), None)
    return [x or first for x in out] if first else None


def strummed(bars: list[Bar], triplets: bool, c: Chance) -> None:
    """a section's chords in another rhythm, or picked a note at a time"""
    way = c.weighed({'': 0.55, 'strum': 0.27, 'pick': 0.18})
    pattern = [b.split() for b in c.pick(STRUMS[triplets]).split('|')]
    order, n = c.pick(((0, 2, 1, 3), (0, 1, 2, 3), (0, 3, 2, 1), (0, 2, 3, 2), (3, 2, 1, 0))), 3 if triplets else c.pick((2, 2, 4))
    hard = c.whole(6, 9)
    for b in bars:
        vs = b.lines.get('guitar')
        if not way or not vs or len(vs) > 1 or b.metre[1] != 4 or len(vs[0]) != b.metre[0]:
            continue
        chords = _chords(vs[0])
        if not chords:
            continue
        if n == 4 and b.tempo > 125:
            continue
        line = []
        for q, shape in enumerate(chords):
            if way == 'strum':
                line.append([{'D': f'{shape}:{hard}', 'U': f'u{shape}:{hard - 1}'}.get(w, w) for w in pattern[q % 4]])
                continue
            frets = shape[1:-1].split('-')
            notes = [(s, o + int(f)) for (s, o), f in zip(STRINGS['guitar'].items(), frets) if f != 'x']
            beat = []
            for k in range(n):
                i = (q * n + k) % 4
                s, p = notes[0] if order[i] == 0 else notes[max(0, len(notes) - 4 + order[i])]
                beat.append(f'{NAMES[p % 12]}{p // 12 - 1}:{hard if k == 0 else hard - 1}@{s}')
            line.append(beat)
        b.lines['guitar'] = [line]


MOVES = ((0, 0, 5, 0), (0, 5, 7, 0), (0, 0, 5, 5, 0, 0, 7, 0), (0, -2, 5, 0), (0, 3, 5, 0), (5, 0, 7, 0), (0, 0, -2, -2), (0, -4, -2, 0), (0, 5), (0, 0, 7, 5), (0, 3, -2, 0))


def other_chords(bars: list[Bar], c: Chance) -> None:
    """a section's harmony changed: its bars moved by fourths, fifths and steps, the bass with the guitar"""
    moves, every = c.pick(MOVES), c.pick((1, 1, 2)) if len(bars) >= 8 else 1
    new = []
    for i, b in enumerate(bars):
        by = moves[i // every % len(moves)]
        for way in (by, by - 12 if by > 0 else by + 12):
            both = [b]
            for p in STRINGS:
                both = both and transposed(both, p, way)
            if both:
                break
        new += both or [b]
    if reads(new) or not reads(bars):
        for b, n in zip(bars, new):
            b.lines = n.lines


def ornaments(bars: list[Bar], piece: str, c: Chance) -> None:
    """a note here and there bent into, shaken, hammered, slid to, dropped, moved an octave, or another of the line's own
    instead"""
    much, tune = c.pick((0, 0.5, 1, 1.5)), c.pick((0, 0, 0.15, 0.4))
    own = [m for b in bars for v in b.lines.get(piece, ()) for beat in v for w in beat if (m := re.fullmatch(r'([A-G]#?)(\d)(?:!|:\d+)?(@\w)?', w))]
    high = lambda m: NAMES.index(m[1]) + 12 * int(m[2])
    for i_bar, b in enumerate(bars):
        near = bars[i_bar:i_bar + 2]   # (the next may be hammered from this one's last note)
        if not reads(near):
            continue
        for v in b.lines.get(piece, ()):
            flat = [(q, k) for q, beat in enumerate(v) for k in range(len(beat))]
            for i, (q, k) in enumerate(flat):
                m = re.fullmatch(r'([A-G]#?)(\d)(!|:\d+)?(@\w)?', v[q][k])
                if m and c.happens(tune):
                    other = c.pick([x for x in own if abs(high(x) - high(m)) <= 7])
                    was, v[q][k] = v[q][k], f'{other[1]}{other[2]}{m[3] or ""}{other[3] or ""}'
                    if not reads(near):
                        v[q][k] = was
                    continue
                if not m or not c.happens(0.12 * much):
                    continue
                after = [v[a][z] for a, z in flat[i + 1:i + 3]]
                way = c.pick(('join', 'join', 'shake', 'bend', 'drop', 'octave'))
                was = [list(beat) for beat in v]
                before = v[flat[i - 1][0]][flat[i - 1][1]] if i else '.'
                if way == 'join' and before != '.' and not re.search(r'[({x]', before):
                    v[q][k] = c.pick(('h', 'h', '/')) + m[1] + m[2] + (m[4] or '')
                elif way == 'shake' and after[:1] == ['-']:
                    a, z = flat[i + 1]
                    v[a][z] = f'-~{c.pick((0.2, 0.3, 0.4, 0.5))}'
                elif way == 'bend' and piece == 'guitar' and after[:1] == ['-']:
                    a, z = flat[i + 1]
                    v[q][k] += c.pick(('^-1', '^-2'))
                    v[a][z] = '-^0'
                elif way == 'drop' and i and not after[:1] == ['-']:
                    v[q][k] = '.'
                elif way == 'octave' and piece == 'bass':
                    v[q][k] = f'{m[1]}{int(m[2]) + c.pick((-1, 1))}{m[3] or ""}'
                if v != was and not reads(near):
                    v[:] = was


# ---- how it is played ----

@dataclass
class Player:
    """one piece's: how far ahead or behind (ms), how loose (ms), how evenly (tenths), how hard"""
    push: float
    loose: float
    uneven: float
    hard: float


def _player(c: Chance, tight: float) -> Player:
    return Player(c.normal(6), tight * c.between(0.7, 1.4), c.between(0.2, 0.9), c.normal(0.6))


MS = re.compile(r'(?<!\^)([+-]\d+)$')
VEL = re.compile(r'(!|:\d+)')


def _late(word: str, ms: int) -> str:
    m = MS.search(word) if not word.endswith(')') else None
    was = int(m[1]) if m else 0
    word = word[:m.start()] if m else word
    return f'{word}{was + ms:+d}' if was + ms else word


def _step(word: str, piece: str, ms: int, louder: int) -> str:
    """a step played so much later and harder"""
    if word.startswith('{'):   # (what is together stays as far apart as it was)
        return '{' + ' '.join(_step(w, piece, ms, louder) for w in word[1:-1].split()) + '}'
    if word[0] == '-' and '^' not in word and '~' not in word:
        return word
    if piece in STRINGS:
        if word[0] not in '-.h/':
            scratch, m = bool(re.match(r'u?x', word)), VEL.search(word)
            v = 10 if m and m[1] == '!' else int(m[1][1:]) if m else 7 if scratch else 8
            v = min(10, max(3, v + louder))
            if m:
                word = word[:m.start()] + word[m.end():]
            at = re.match(r'u?\([^)]*\)|u?x|[A-G]#?\d', word).end()
            word = word[:at] + ('!' if v == 10 else f':{v}') + word[at:]
    elif piece != 'pedal' and (word[0].isdigit() or word[0] == 'X'):
        v = 10 if word[0] == 'X' else int(word[0])
        v = min(10, max(2, v + louder)) if v > 1 else v
        word = ('X' if v == 10 else str(v)) + word[1:]
    return _late(word, ms)


def dynamics(sections: list[tuple[str, list[Bar]]], c: Chance) -> tuple[list[float], int]:
    """How much harder (tenths) the band plays each beat than the song says: sections softer and louder, some growing or
    dying away over their last bars or all of them. And how many do."""
    wide, out, swells = c.pick((0, 0.7, 1.4)), [], 0
    levels: dict = {}
    for i, (name, bars) in enumerate(sections):
        base = levels.setdefault(name, c.normal(wide))
        beats = sum(b.metre[0] for b in bars)
        to, over = 0.0, beats
        if c.happens(0.3):
            swells += 1
            growing = i < len(sections) - 1 and c.happens(0.7)
            to = c.between(1.5, 4) * (1 if growing else -1)
            over = min(beats, c.pick((1, 2, 4, 8, len(bars))) * bars[-1].metre[0])
            base -= to / 2 if growing else 0   # (from softer, so that there is room to grow)
        out += [base + to * max(0.0, (q - (beats - over) + 1) / over) for q in range(beats)]
    return out, swells


def played(bars: list[Bar], harder: list[float], triplets: bool, c: Chance) -> dict:
    """every step a little early or late, harder or softer, as this song's band plays it: written into the steps.
    harder: by how much at each beat (dynamics)"""
    tight = c.pick((1.5, 3, 5, 8, 11))
    swing = 0 if triplets or c.happens(0.6) else round(c.between(0.05, 0.6), 2)   # of the way to a triplet's
    who = {p: _player(c, tight) for p in (*DRUMS, *STRINGS)}
    who['pedal'] = who['hihat']
    sway = [c.normal(0.5 * tight) for _ in range(2 + sum(b.metre[0] for b in bars))]   # the band's, together
    beats = 0
    for b in bars:
        beat_s = 60 / b.tempo
        for p, vs in b.lines.items():
            me, together = who[p], {}   # two lines of one hand's keep the same time: a string has to be let go before it plays again
            for v in vs:
                rings = False
                for q, beat in enumerate(v):
                    n = len(beat)
                    for k, w in enumerate(beat):
                        room = 300 * beat_s / n
                        ms = sway[beats + q] + me.push + c.normal(me.loose)
                        if swing and n in (2, 4) and b.metre[1] == 4 and (n == 4 or b.tempo > 150) and k % 2:
                            ms += 1000 * swing * beat_s / n / 3
                        if len(vs) > 1 and p in STRINGS:
                            ms = together.setdefault(q + k / n, ms if q or k else max(0, ms))   # (nor before the last bar's are over)
                        louder = round(me.hard + harder[beats + q] + c.normal(me.uneven))
                        if w == '.':
                            if rings and p in STRINGS and len(vs) > 1:
                                beat[k] = _late(w, round(max(-room, min(room, ms))))
                            elif rings and p in STRINGS and c.happens(0.6):   # let go when it likes, not before the next step's time
                                beat[k] = _late(w, round(max(-room, min(room, ms - abs(c.normal(8))))))
                        elif p == 'pedal' and w[0].isdigit():
                            beat[k] = _late(w, round(max(-room, min(room, ms - 25))))   # the foot moves before the stick
                        else:
                            beat[k] = _step(w, p, round(max(-room, min(room, ms))), louder)
                        rings = w != '.' and not re.match(r'u?x', w)
        beats += b.metre[0]
    return {'loose_ms': tight, 'swing': swing}


# ---- the instruments, the room and the mix ----

def _number(x: float) -> str:
    return f'{round(x, 2) + 0.0:g}'   # (never -0)


def _slider(c: Chance, settings: dict, name: str, default: float, sd: float, lo: float = 0, hi: float = 1) -> None:
    settings[name] = _number(c.near(float(settings.get(name, default)), sd, lo, hi))


# how loud each hand plays the bass and the guitar (dB, on the kit's faders; the same line) with its drive at 0, 0.3, 0.5 and 0.9:
# a player who turns the drive up, or takes a pick, turns the amp down again
LOUD = {'bass': {'finger': (-25, -23, -19, -16), 'pick': (-17, -17, -15, -14), 'thumb': (-31, -29, -25, -19), 'slap': (-27, -25, -21, -16)},
        'guitar': {'pick': (-17, -19, -21, -21), 'finger': (-19, -20, -21, -21)}}


def fader(piece: str, s: dict) -> float:
    """the level (dB) that makes a bass or a guitar as loud as the kit's own, however it is set"""
    drive, loud = float(s.get('drive', 0.15)), LOUD[piece][s.get('hand', 'finger' if piece == 'bass' else 'pick')]
    at = [0, 0.3, 0.5, 0.9]
    i = next((i for i in range(2) if drive < at[i + 1]), 2)
    plays = loud[i] + (loud[i + 1] - loud[i]) * min(1, (drive - at[i]) / (at[i + 1] - at[i]))
    pickup = float(s.get('pickup', 0.6)) - 0.6
    if piece == 'bass':
        return -24.5 - plays + 7 * pickup * (1 - drive)
    return -18.5 - plays + 3 * pickup + 9 * float(s.get('palm', 0)) - 4 * (float(s.get('mid', 0.5)) - 0.5)   # (palm muted: still quieter)


PANS = {p['id']: p['pan'] for p in _resonant.pieces()}


def kit(settings: dict, pieces: set[str], c: Chance) -> dict[str, dict[str, str]]:
    """a kit, an amp, a room and a mix of the song's own, around how the song sets them. The ranges are those of real
    instruments as they are played, narrower than the controls'."""
    out = {p: dict(settings.get(p, {})) for p in sorted(pieces)}
    around = c.weighed({'over': 0.75, 'top': 0.25})   # the drums' microphones
    for p, s in out.items():
        if p == 'kick':
            for a in (('tension', 0.45, 0.15, 0.1, 0.9), ('reso', 0.67, 0.25, -0.5, 1), ('damp', 0.45, 0.15, 0.2, 0.9), ('hard', 0.7, 0.2)):
                _slider(c, s, *a)
            s['port'], s['kmic'] = c.weighed({'6.7': 0.6, '4': 0.2, '0': 0.2}), c.weighed({'inside': 0.75, 'front': 0.25})
        elif p == 'snare':
            for a in (('tension', 0.55, 0.18, 0.15, 0.95), ('reso', 0.5, 0.15), ('wires', 0.5, 0.18, 0.1, 0.9), ('damp', 0.05, 0.12, 0, 0.5), ('hard', 0.8, 0.1, 0.3)):
                _slider(c, s, *a)
            s['kmic'] = around
        elif p in TOMS:
            s['size'] = c.pick({'tom1': ('10', '10', '12'), 'tom2': ('12', '12', '14'), 'floor': ('16', '16', '14')}[p])
            for a in (('tension', 0.25 if p == 'floor' else 0.35, 0.12, 0.05, 0.8), ('reso', 0.51, 0.2, -0.3, 1), ('damp', 0.08, 0.12, 0, 0.5), ('hard', 0.8, 0.1, 0.4)):
                _slider(c, s, *a)
            s['kmic'] = around
        elif p == 'hihat':
            for a in (('tension', 0.4, 0.12, 0.1, 0.8), ('wash', 0.5, 0.06, 0.35, 0.65), ('pedal', 0.8, 0.02, 0.05, 1)):
                _slider(c, s, *a)
        elif p in ('crash', 'ride'):
            _slider(c, s, 'size', 17 if p == 'crash' else 21, 1, 15 if p == 'crash' else 19, 19 if p == 'crash' else 22)
            for a in (('tension', 0.27 if p == 'crash' else 0.86, 0.06, 0.12, 0.98), ('wash', 0.5, 0.06, 0.35, 0.65)):
                _slider(c, s, *a)
        elif p == 'bass':
            s.setdefault('hand', c.weighed({'finger': 0.6, 'pick': 0.25, 'slap': 0.05, 'thumb': 0.1}))
            for a in (('where', 0.7, 0.15), ('action', 0.4, 0.12, 0.15), ('pickup', 0.6, 0.25), ('age', 0.35, 0.2), ('tone', 0.3, 0.15), ('drive', 0.15, 0.1, 0, 0.8)):
                _slider(c, s, *a)
        elif p == 'guitar':
            s.setdefault('hand', c.weighed({'pick': 0.8, 'finger': 0.2}))
            for a in (('where', 0.45, 0.2), ('action', 0.4, 0.12, 0.15), ('pickup', 0.65, 0.25), ('age', 0.3, 0.2), ('tone', 0.5, 0.15, 0.1), ('mid', 0.5, 0.18), ('drive', 0.25, 0.12)):
                _slider(c, s, *a)
        s['level'] = _number(round(c.near(fader(p, s) if p in STRINGS else 0, 1.5, -16, 12), 1))
        if c.happens(0.7):
            s['pan'] = _number(c.near(PANS[p], 0.18, -0.8, 0.8))
    out['master'] = {'volume': f'{c.between(0.4, 0.7):.2f}', 'room': f'{c.weighed({0.0: 0.15, 0.1: 0.35, 0.2: 0.3, 0.35: 0.2}) + c.between(0, 0.1):.2f}'}
    return out


# ---- a song ----

_songs: dict[str, Song] = {}


def library() -> dict[str, Song]:
    """the songs there are to make others from, by style"""
    if not _songs:
        _songs.update({p.stem: parse(p.read_text(encoding='utf-8')) for p in sorted(LIBRARY.glob('*.txt'))})
    return _songs


def _parts(c: Chance) -> tuple[str, ...]:
    """who is in the band: mostly everyone"""
    return c.weighed({('drums', 'bass', 'guitar'): 0.8, ('drums', 'bass'): 0.05, ('drums', 'guitar'): 0.04, ('bass', 'guitar'): 0.04, ('drums',): 0.03, ('guitar',): 0.03, ('bass',): 0.01})


def song(seed: int = 1, number: int = 0, style: str | None = None, seconds: tuple[float, float] = (20, 60)) -> Made:
    """One song (docs/songs.md): the same for the same seed, number, style and seconds. style: a library song's name
    (None: any). seconds: about how long, from and to."""
    if not 0 < seconds[0] <= seconds[1] <= 3600:
        raise ValueError(f'seconds is from and to, above 0 and at most an hour, not {seconds!r}')
    all_songs, c = library(), Chance(f'{seed} {number}')
    if style is not None and style not in all_songs:
        raise ValueError(f'there is no style {style!r}: there are {", ".join(all_songs)}')
    picked = c.pick(list(all_songs))
    style = style or picked
    base, triplets = all_songs[style], style in TRIPLETS
    settings = {p: dict(s) for p, s in base.settings.items()}

    form = in_another_form(base, c.between(*seconds), c)
    bars, key = in_another_key([b for _, bs in form for b in bs], c)
    sections, at = [], 0
    for name, bs in form:
        sections.append((name, bars[at:at + len(bs)]))
        at += len(bs)

    # another song's drums
    drums = style
    others = [s for s in all_songs if s != style and (s in TRIPLETS) == triplets and all_songs[s].sections[1][1][0].metre == base.sections[1][1][0].metre]
    if others and c.happens(0.35):
        drums = c.pick(others)
        lent = {}
        for name, bs in all_songs[drums].sections[1:-1]:
            if any('snare' in b.lines or 'kick' in b.lines for b in bs):
                lent.setdefault(name, bs)
        for name, bs in sections[:-1]:
            if name not in lent:
                lent[name] = c.pick(list(lent.values()))
            drums_of(bs, lent[name])
        settings['hihat'] = dict(all_songs[drums].settings.get('hihat', {}))

    band, shut = _parts(c), float(settings.get('hihat', {}).get('pedal', 0.58))
    shut = shut if shut >= 0.4 else 0.8   # (one whose foot plays throughout)
    quicker, wander = 2 ** c.between(-0.25, 0.25), c.pick((0, 0, 0.004, 0.01))
    lines = {'drums': DRUMS, 'bass': ('bass',), 'guitar': ('guitar',)}
    done: dict = {}
    for i, (name, bs) in enumerate(sections):
        ending = i == len(sections) - 1 and name == 'end'
        keep = [p for p in band if len(band) == 1 or not c.happens(0.06)] or list(band)
        for b in bs:
            b.lines = {p: vs for p, vs in b.lines.items() if any(p in lines[x] for x in keep)}
        if not ending:
            # the same section again is mostly played as it was
            again = Chance(f'{seed} {number} {name}') if name in done and c.happens(0.7) else c
            if name not in done:
                done[name] = True
                again = Chance(f'{seed} {number} {name}')
            groove(bs, triplets, again)
            feet(bs, shut, triplets, again)
            if again.happens(0.45):
                other_chords(bs, again)
            strummed(bs, triplets, again)
            for p in STRINGS:
                ornaments(bs, p, again)
            has = any(p in bs[0].lines for p in ('kick', 'snare', 'hihat', 'ride'))
            if has and c.happens(0.6):
                fill(bs[-1], triplets, c)
            if has and i and 'crash' not in bs[0].lines and c.happens(0.4):
                crash(bs[0], c)
        step = c.normal(0.012) if not ending else 0
        for b in bs:
            b.tempo = round(b.tempo * quicker * (1 + step + c.normal(wander)), 1 if wander else 0) if wander or not ending else round(b.tempo * quicker)
        bs[0].name = name
    # a band of one is silent where its part is: those bars go
    sections = [(n, bs) for n, bs in sections if any(b.lines for b in bs)]
    if not sections:
        return song(seed, number + 1_000_000_007, style, seconds)
    bars = [b for _, bs in sections for b in bs]
    settings.setdefault('hihat', {})['pedal'] = f'{foot_rests(bars, shut, c):.2f}'
    harder, swells = dynamics(sections, c)
    playing = {**played(bars, harder, triplets, c), 'swells': swells}
    pieces = {'hihat' if p == 'pedal' else p for b in bars for p in b.lines}
    start = f'{c.between(0.05, 0.6):.2f}'   # (nothing before 0: what is early in the first bar needs the room)
    text = _resonant.standard_notation(written(bars, kit(settings, pieces, c), (f'start {start}', f'seed {c.whole(1, 9999)}')))
    metres = sorted({f'{b.metre[0]}/{b.metre[1]}' for b in bars})
    return Made(text, {'style': style, 'drums': drums if 'drums' in band else None, 'key': key, 'form': [n for n, _ in sections], 'metres': metres,
                       'tempo': bars[0].tempo, 'bars': len(bars), 'seconds': round(float(start) + sum(60 * b.metre[0] / b.tempo for b in bars), 2),
                       'pieces': [p['id'] for p in _resonant.pieces() if p['id'] in pieces], **playing})


# ---- how varied they are ----

def _plain(bar: Bar) -> frozenset:
    """what a bar plays, whatever its timing, strengths and tempo: (piece, where, what)"""
    out = set()
    for p, vs in bar.lines.items():
        for v in vs:
            for q, beat in enumerate(v):
                for k, w in enumerate(beat):
                    for x in w.strip('{}').split():
                        x = _late(x, 0) if x[0] not in '-.' else '.'
                        if x == '.':
                            continue
                        if p in STRINGS:
                            x = MS.sub('', VEL.sub('', x)) if ')' not in x else re.sub(r'\).*', ')', x)
                            x = re.sub(r'@\w', '', x)
                        else:
                            x = re.sub(r'^[\dX]+', '', MS.sub('', x)) if p != 'pedal' else x[0]
                        out.add((p, round((q + k / len(beat)) * 48), x))
    return frozenset(out)


def _bars(text: str, ids: dict) -> dict[int, int]:
    """a song's bars, each what it plays as the bits of a number (ids: which bit is what), and how many times it comes"""
    out: dict = {}
    for _, bars in parse(text).sections:
        for b in bars:
            x = sum(1 << ids.setdefault(what, len(ids)) for what in _plain(b))
            if x:
                out[x] = out.get(x, 0) + 1
    return out


def _alike(x: dict[int, int], y: dict[int, int]) -> float:
    if not x or not y:
        return 0.0
    like = [[(a & b).bit_count() / (a | b).bit_count() for b in y] for a in x]
    return (sum(n * max(r) for n, r in zip(x.values(), like)) + sum(n * max(r) for n, r in zip(y.values(), zip(*like)))) / (sum(x.values()) + sum(y.values()))


def alike(a: str, b: str) -> float:
    """How much of two songs is the same music, 0 to 1, whatever their tempo, timing and strengths: each bar against the bar
    of the other most like it (what both play over what either does), averaged over both songs' bars."""
    ids: dict = {}
    return _alike(_bars(a, ids), _bars(b, ids))


def variety(made: list[Made]) -> dict:
    """What a set of songs covers: how many there are of each style, metre and piece, their tempos and lengths, how often
    each way of playing is used, and how much each song is like the one most like it (alike)."""
    def count(xs):
        out: dict = {}
        for x in xs:
            out[x] = out.get(x, 0) + 1
        return dict(sorted(out.items(), key=lambda kv: (-kv[1], str(kv[0]))))

    ways = {'ghost notes': r'^snare .*[ {][23](?=[-+ }@]|$)', 'flams and drags': r'^(snare|tom\d|floor) .*\{', 'side stick': '@side', 'rim shot': '@rim', 'ride bell': '@bell',
            'choke': 'choke', 'hi-hat foot': r'^pedal .*\bf', 'hi-hat pedal moved': r'^pedal .*\d\d', 'chords': r'\(', 'upstrokes': r' u\(', 'scratches': r'^(guitar|bass) .*[ {]u?x(?=[ :!+-]|$)',
            'hammered or slid': r' [h/][A-G]', 'bends': r'\^', 'vibrato': '~', 'triplets': r'^(kick|snare|hihat|ride|tom\d|floor|bass|guitar) (.*\| )?[^ |\n]+ [^ |\n]+ [^ |\n]+( \||$)', 'two guitar voices': r'^guitar .*\nguitar '}
    texts, ids = [m.text for m in made], {}
    bars = [_bars(t, ids) for t in texts[:200]]   # (every two are compared: the first 200 are enough to say)
    nearest = [0.0] * len(bars)
    for i, x in enumerate(bars):
        for j, y in enumerate(bars[:i]):
            like = _alike(x, y)
            nearest[i], nearest[j] = max(nearest[i], like), max(nearest[j], like)
    if not made:
        raise ValueError('no songs to measure')
    tempos, lengths = sorted(m.about['tempo'] for m in made), sorted(m.about['seconds'] for m in made)
    spread = lambda v: {'least': v[0], 'middle': v[len(v) // 2], 'most': v[-1]}
    return {'songs': len(made), 'with a crescendo or a fade': sum(m.about['swells'] > 0 for m in made), 'styles': count(m.about['style'] for m in made), 'other drums': sum(m.about['drums'] not in (None, m.about['style']) for m in made),
            'metres': count(x for m in made for x in m.about['metres']), 'keys': len({(m.about['style'], m.about['key']) for m in made}),
            'tempos': spread(tempos), 'seconds': spread(lengths), 'pieces': count(p for m in made for p in m.about['pieces']),
            'ways of playing': {k: sum(bool(re.search(r, t, re.M)) for t in texts) for k, r in ways.items()},
            'most alike': {k: round(x, 2) for k, x in spread(sorted(nearest)).items()}}
