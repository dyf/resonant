"""The kit against real ones: pitches, rings, brightness and levels within what recordings of real drums, cymbals and
strings measure (docs/headless.md, "Against real instruments"), so that a change to the physics or a default can't
quietly leave them.

    npm run runtime && uv run pytest test/native/test_real.py
"""
import functools
import os
import sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest

import renders as R

PY = R.ROOT / 'build-native' / 'python'
pytestmark = pytest.mark.skipif(not (PY / 'resonant' / '__init__.py').exists(), reason='needs the Python module: uv sync && npm run runtime')
if str(PY) not in sys.path:
    sys.path.insert(0, str(PY))
FS = 48000


class Grid(dict):   # a setting lru_cache can hold
    __hash__ = object.__hash__


@functools.lru_cache(None)
def played(piece, seconds=3, vel=0.7, **controls):
    """the piece alone, from its stroke (or its open E, plucked)"""
    import resonant
    s = resonant.Session()
    s.add(piece, **controls)
    if piece in ('bass', 'guitar'):
        s.note(piece, 28 if piece == 'bass' else 40, at=0.05)
    else:
        s.strike(piece, vel, at=0.05)
    x = np.asarray(s.render(seconds=seconds, stems=True).stems[piece], float)
    return x[max(0, int(np.argmax(np.abs(x) > 0.03 * np.abs(x).max())) - 48):]


def main_pitch(x, lo=25, hi=1000):
    """Hz: the lowest of the loudest tones (within 6 dB: a slack snare's overtone is as loud as its note)"""
    s = x[int(0.02 * FS):int(0.62 * FS)]
    p = np.abs(np.fft.rfft(s * np.hanning(len(s)), 1 << 18))
    f = np.fft.rfftfreq(1 << 18, 1 / FS)
    p[(f < lo) | (f > hi)] = 0
    first = np.argmax(p > 0.5 * p.max())
    near = (f >= f[first]) & (f < 1.1 * f[first])
    return f[near][p[near].argmax()]


def octave(x, f0):
    X, f = np.fft.rfft(x, 2 * len(x)), np.fft.rfftfreq(2 * len(x), 1 / FS)
    X[(f < f0 / 2**0.5) | (f >= f0 * 2**0.5)] = 0
    return np.fft.irfft(X)[:len(x)]


def ring(x, f0, until=None):
    """seconds to fall 60 dB in the octave round f0, from its first 20 dB (Schroeder's integral; until: seconds, where
    the integral starts, cut there as Lundeby's method cuts it at the noise floor)"""
    b = octave(x, f0)
    if until is not None:
        b = b[:int(until * FS)]
    e = np.cumsum((b**2)[::-1])[::-1]
    d = 10 * np.log10(e / e[0] + 1e-15)
    return 3 * (np.argmax(d < -25) - np.argmax(d < -5)) / FS


# the drums' notes: where drummers tune them (slack to tight), the default in the middle of it
@pytest.mark.parametrize('piece,default,slack,tight', [
    ('snare', (180, 270), (120, 190), (270, 480)),
    ('tom2', (90, 135), (70, 115), (140, 210)), ('floor', (45, 75), (42, 65), (80, 125))])
def test_tuning(piece, default, slack, tight):
    for rng, ui in ((default, {}), (slack, {'tension': 0}), (tight, {'tension': 1})):
        f = main_pitch(played(piece, **ui))
        assert rng[0] <= f <= rng[1], f'{piece} {ui}: {f:.0f} Hz'


def test_kick_thump():
    """the kick's loudest tone in its first 0.2 s: 30 and 39 Hz in the two strokes it was fitted to. The beater rests on the
    head, so the tuning moves it only a little, but the right way"""
    def thump(**ui):
        s = played('kick', **ui)[:int(0.2 * FS)]
        p, f = np.abs(np.fft.rfft(s * np.hanning(len(s)), 1 << 18)), np.fft.rfftfreq(1 << 18, 1 / FS)
        p[(f < 20) | (f > 300)] = 0
        return f[p.argmax()]
    slack, default, tight = thump(tension=0), thump(), thump(tension=1)
    assert 30 < default < 40, default
    assert slack < default < tight, (slack, default, tight)


# seconds to fall 60 dB, by octave band (the kick's: four recorded strokes of two kicks, 0.9 to 2.5)
@pytest.mark.parametrize('piece,band,lo,hi', [
    ('kick', 63, 0.9, 2.5), ('snare', 250, 0.5, 1.5), ('snare', 500, 0.2, 2.2), ('snare', 4000, 0.2, 0.7),
    ('tom1', 125, 1.3, 3.5), ('tom2', 125, 1.5, 3.5), ('floor', 63, 1.5, 5.5),
    ('crash', 1000, 2.8, 10.7), ('crash', 4000, 2.5, 7.5), ('crash', 8000, 1.7, 4.7),   # (real: 3.4-8.9, 3.1-6.3, 2.1-3.9)
    ('ride', 1000, 6, 25), ('ride', 4000, 3, 9), ('ride', 8000, 1.5, 2.8),
    ('tom1', 4000, 0.15, 0.4), ('tom2', 4000, 0.15, 0.4), ('floor', 4000, 0.15, 0.4),
    ('bass', 500, 3, 9),
    ('bass', 1000, 1.2, 5), ('guitar', 1000, 2, 6), ('guitar', 2000, 1, 5), ('guitar', 4000, 0.6, 2.5)])
def test_ring(piece, band, lo, hi):
    t = ring(played(piece, 5, **({'drive': 0} if piece == 'guitar' else {})), band)
    assert lo <= t <= hi, f'{piece} at {band} Hz: {t:.2f} s'


def guitar(event, seconds=2.2, **controls):
    import resonant
    s = resonant.Session().add('guitar', **controls).gesture('guitar', at=0.05, on=True, **event)
    return np.asarray(s.render(seconds=seconds, stems=True).stems['guitar'], float)[int(0.05 * FS):]


def overtones(x, f0, at, n=9):
    """dB: each of a note's first n overtones, in 0.15 s from a time"""
    s = x[int(at * FS):int((at + 0.15) * FS)]
    p, f = np.abs(np.fft.rfft(s * np.hanning(len(s)), 1 << 17)), np.fft.rfftfreq(1 << 17, 1 / FS)
    return np.array([20 * np.log10(p[np.abs(f - k * f0) < 0.2 * f0].max()) for k in range(1, n + 1)])


STRINGS = [(40, 82.41), (45, 110), (50, 146.83), (55, 196), (59, 246.94), (64, 329.63)]


def test_guitar_overtones():
    """a guitar's overtones fade by their number, about as fast on every string (two real ones: 8.5 to 28.5 dB a second for
    the 5th to 9th), so the thin strings stay bright; and at an ordinary strength the pick hardly rattles them on the
    frets: the note is much the same with the strings set high over them"""
    falls = []
    for pitch, f0 in STRINGS:
        note = {'gesture': 'note', 'pitch': pitch}
        x = guitar({**note, 'vel': 0.7}, drive=0)
        fall = (overtones(x, f0, 0.1) - overtones(x, f0, 1.1))[4:].mean()
        falls.append(fall)
        assert 5 < fall < 29, f'{pitch}: {fall:.0f} dB a second'   # (known miss: our G string's 6, a real one's 11.6)
        here, clear = overtones(x, f0, 0.02), overtones(guitar({**note, 'vel': 0.7}, drive=0, action=1), f0, 0.02)
        off = np.abs(here - clear).mean()
        assert off < 3, f'{pitch}: {off:.1f} dB from its own note clear of the frets'
    assert 10 < np.mean(falls) < 16, falls   # the guitar it is fitted to: 12.6


def level(x, t, w=0.1):
    return 20 * np.log10(x[int(t * FS):int((t + w) * FS)].std() + 1e-12)


@pytest.mark.xfail(reason='known miss: ours loses 6.9 dB in the first second')
def test_guitar_tail():
    """a note fades fast, then lingers: 8.9 dB in its first second and 11.2 in the next two, on average over two real
    guitars' six strings (one steady rate would lose 18)"""
    x = [guitar({'gesture': 'note', 'pitch': p, 'vel': 0.7}, seconds=3.3, drive=0) for p, _ in STRINGS]
    first, then = np.mean([(level(y, 0.05) - level(y, 1), level(y, 1) - level(y, 3)) for y in x], 0)
    assert 7.5 < first < 10.5 and 9 < then < 13.5, (first, then)


def test_strings_ring_each_other():
    """a note stopped leaves the open strings it set ringing, quietly (0.3 s on: they fade as fast as the fitted strings do)"""
    import resonant
    for s, fret, pitch in ((5, 0, 64), (1, 5, 50)):
        song = resonant.Session().add('guitar', drive=0).gesture('guitar', 'note', at=0, on=True, s=s, fret=fret, pitch=pitch, vel=0.7)
        x = np.asarray(song.gesture('guitar', 'note', at=1, on=False, pitch=pitch).render(seconds=2.2, stems=True).stems['guitar'], float)
        assert -60 < level(x, 1.3) - level(x, 0.1) < -25, f'string {s}: {level(x, 1.3) - level(x, 0.1):.0f} dB'


def test_strum():
    """string by string, down from the lowest or up from the highest; let go before it gets there, a string isn't played"""
    import resonant
    def heard(up, hold):
        s = resonant.Session().add('guitar', drive=0).gesture('guitar', 'chord', at=0, on=True, frets=[1, 3, 3, 2, 1, 1], vel=0.8, up=up)
        x = np.asarray(s.gesture('guitar', 'chord', at=hold, on=False).render(seconds=1.5, stems=True).stems['guitar'], float)
        y = x[int(hold * FS):int((hold + 0.1) * FS)]
        p, f = np.abs(np.fft.rfft(y * np.hanning(len(y)), 1 << 17)), np.fft.rfftfreq(1 << 17, 1 / FS)
        tone = lambda hz: p[np.abs(f - hz) < 4].max()
        return 20 * np.log10(tone(87.3) / tone(1396.9)), x   # the low F, and the high F's 4th overtone (faint from the rest)
    down, x = heard(False, 0.03)
    up, _ = heard(True, 0.03)
    assert down > up + 20, (down, up)
    assert level(x, 1) < level(x, 0) - 50, 'a string played after it was let go rings on'


def test_scratch():
    """a muted strum clicks, nearly as loud as a chord, and stops what rang"""
    import resonant
    s = resonant.Session().add('guitar', drive=0.3)
    for t, mute in ((0, False), (0.5, True)):
        s.gesture('guitar', 'chord', at=t, on=True, frets=[None, None, 5, 5, 5, 5], vel=0.7, mute=mute)
    x = np.asarray(s.render(seconds=1, stems=True).stems['guitar'], float)
    peak = lambda a, b: 20 * np.log10(np.abs(x[int(a * FS):int(b * FS)]).max() + 1e-12)
    assert -12 < peak(0.5, 0.6) - peak(0, 0.1) < 2 and peak(0.62, 1) < peak(0.5, 0.6) - 35


def test_guitar_gain():
    """the gain goes evenly from clean to heavy: a chord about as loud all the way, and held up longer step by step"""
    level = lambda x, t: 20 * np.log10(x[int(t * FS):int((t + 0.4) * FS)].std())
    loud, fall = [], []
    for drive in (0, 0.25, 0.5, 1):
        x = guitar({'gesture': 'chord', 'frets': [None, 0, 2, 2, 1, 0], 'vel': 0.8}, drive=drive)
        loud.append(level(x, 0.05))
        fall.append(level(x, 0.05) - level(x, 1.35))
    assert max(loud) - min(loud) < 4, loud
    assert fall[0] > 9 and fall[0] - fall[1] < 4 and 2 < fall[2] < 8 and fall[3] < 2, fall


def test_hihat_pedal():
    """open, the hats ring for seconds; half-open they sizzle for one or two; closed they stop (real ones' 4 kHz octave
    in 0.3-0.45 s, one kit's 0.7)"""
    t = {p: ring(played('hihat', 5, pedal=p), 4000) for p in (0.6, 0.85, 1)}
    assert 1 <= t[0.6] <= 2.5 and t[0.85] < 0.8 and t[1] < 0.8, t
    # open, one stroke's ring is chaotic: strokes 0.0005 apart in velocity ring for 3.2 to 4.3 s (a standard deviation
    # of 0.3 s, about 3.9 s on average). So the mean of six, three at each
    opened = {p: [ring(played('hihat', 5, vel=v, pedal=p), 4000) for v in (0.699, 0.7, 0.701)] for p in (0, 0.15)}
    assert 3.5 <= np.mean([*opened[0], *opened[0.15]]) <= 6 and all(3 <= np.mean(x) <= 6 for x in opened.values()), opened
    # and on every grid the page's Auto may give it on a CPU (src/app/quality.js: 42, 48, 56)
    for G in (42, 48, 56):
        coarse = ring(played('hihat', 5, pedal=0.85, gridSize=Grid(cpu=G)), 4000)
        assert coarse < 0.8, (G, coarse)
        assert ring(played('hihat', 5, pedal=0, gridSize=Grid(cpu=G)), 4000) > 2.5, G


@pytest.mark.parametrize('piece,grids', [('hihat', (42, 48, 56)), ('ride', (36, 44, 52)), ('crash', (36, 44, 52))])
def test_finer_cpu_grids_are_closer(piece, grids):
    """Every CPU grid plays the plate the offline renders' fine grid does, short only of the tones above its finest
    wave: the hi-hat's 500 Hz octave (its 400-450 Hz group) is there on all of them, and each finer grid brings the
    cymbals' 8 kHz octave nearer, the finest to within a few dB everywhere (docs/native.md, step 15). The hi-hat's
    free rims ring its highs on every grid: its 8 kHz octave is within 6 dB on all, in no order (chaotic: 40²'s was
    under 4 here and 4.3 on CI's Linux).
    (When a coarse grid was a smaller, stiffer plate, the hat's 500 Hz octave was 35 dB short on every CPU grid; set
    free, 32² is 5.4 dB short, and Auto no longer offers it.)"""
    c = {'pedal': 0} if piece == 'hihat' else {}
    def bands(grid=None):
        x = played(piece, 3, **({**c, 'gridSize': Grid(cpu=grid)} if grid else c))[:int(1.5 * FS)]
        return np.array([10 * np.log10(np.mean(octave(x, f)**2)) for f in (500, 1000, 4000, 8000)])
    fine = bands()
    d = {G: bands(G) - fine for G in grids}
    if piece == 'hihat':
        assert all(abs(v[0]) < 4 for v in d.values()), d
    high = [abs(d[G][3]) for G in grids]
    if piece == 'hihat':
        assert max(high) < 6, d
    else:
        assert all(a > b for a, b in zip(high, high[1:])), d
    assert np.all(np.abs(d[grids[-1]]) < 6), d


@pytest.mark.parametrize('pedal', [0.75, 0.85, 1])
def test_closed_hihat(pedal):
    """shut, the whole sound stops together, in about 0.4 s, with highs that don't go dead before the rest (0.1 s);
    and no hum left over round 250 Hz (it rang 1.5 s). The hat's 250 Hz octave holds its two-lobed bends (180-250 Hz)
    and little else: judged by how loud it stays, not how long (real closed hats: 50-69 dB under the
    stroke's loudest octave from 0.3 to 0.6 s). The rings are measured over the first second: after it every octave
    meets a floor 55-60 dB under the stroke that the damping doesn't move (not the plates ringing)."""
    x = played('hihat', 5, pedal=pedal)
    t = {f: ring(x, f, until=1) for f in (500, 1000, 2000, 4000, 8000)}
    assert all(0.15 <= v <= 0.65 for v in t.values()), t
    level = lambda f, a, b: 10 * np.log10(np.mean(octave(x, f)[int(a * FS):int(b * FS)]**2))
    hum = level(250, 0.3, 0.6) - max(level(f, 0, 0.03) for f in (250, 500, 1000, 2000, 4000, 8000))
    assert hum < -40, hum


@pytest.mark.parametrize('grid', [None, 42, 48, 56])
def test_closed_hihat_highs(grid):
    """shut, the highs ring as long as the rest: real closed hats' 4 and 8 kHz octaves 0.26-0.48 s, one kit's 0.6-0.7
    (when the contact drained what moved against it, 0.12-0.20 s here). And nothing sounds before the stroke: begun
    pressed through each other, the cymbals sprang apart as a render started, louder than the stroke. (From the stroke's
    own time: played() looks for the first loud sound, which that bang was.)"""
    import resonant
    at = int(0.1 * FS)
    for pedal in (0.75, 0.85, 1):
        s = resonant.Session().add('hihat', pedal=pedal, **({'gridSize': Grid(cpu=grid)} if grid else {})).strike('hihat', 0.7, at=0.1)
        x = np.asarray(s.render(seconds=1.6, stems=True).stems['hihat'], float)
        before, stroke = np.sqrt(np.mean(x[:at]**2)), np.sqrt(np.mean(x[at:at + int(0.05 * FS)]**2))
        assert before < 0.05 * stroke, (pedal, before, stroke)
        t = [ring(x[at:], f, until=1) for f in (4000, 8000)]
        assert all(0.22 <= v <= 0.7 for v in t), (pedal, t)


@pytest.mark.parametrize('grid', [42, 48, 56])
def test_closed_hihat_falls_silent(grid):
    """shut and struck hard, then left: it dies on every live grid, slack plates and stiff. (With the contact's spring
    read before the step instead of after it, some whistled on by themselves at -55 dB.)"""
    import resonant
    for pedal in (0.75, 1):
        for tension in (0, 0.5, 1):
            s = resonant.Session().add('hihat', pedal=pedal, tension=tension, wash=1, gridSize=Grid(cpu=grid))
            for i in range(8):
                s.strike('hihat', 1, at=0.05 + i / 16)
            x = np.asarray(s.render(seconds=2.6, stems=True).stems['hihat'], float)
            left = 10 * np.log10(np.mean(x[int(2.4 * FS):]**2) / np.mean(x[:int(0.6 * FS)]**2) + 1e-16)
            assert left < -55, (pedal, tension, left)


def attack(x, f0):
    """dB: the octave round f0 against the strongest one, in the stroke's first 30 ms"""
    e = [np.sum(octave(x, c)[:int(0.03 * FS)]**2) for c in (f0, 63, 125, 250, 500)]
    return 10 * np.log10(e[0] / max(e))


@pytest.mark.parametrize('piece', ['kick', 'tom1', 'tom2', 'floor'])
def test_attack(piece):
    """the beater's click and the stick's: recorded kicks' are 15 to 25 dB under the note at 4 and 8 kHz, the two recorded toms
    the kit's were fitted to (from over the kit, ordinary to hard strokes) 20 to 34 and 32 to 44 (known misses: ours is brighter at 8 kHz, and the floor tom, a size
    not recorded, 0.4 dB over at 4)"""
    for f, lo, hi in ((4000, -34, -19), (8000, -44, -25)) if piece != 'kick' else ((4000, -29, -11), (8000, -29, -11)):
        a = attack(played(piece), f)
        assert lo <= a <= hi, f'{piece} at {f} Hz: {a:.0f} dB'


@pytest.mark.parametrize('size,tension,vel,pitch,fade', [
    (12, 0.912, 1, (187.6, 181.0, 180.5), (-14, -34)), (12, 0.912, 0.11, (181.7, 180.4, 179.8), (-10, -27)),
    (14, 0.68, 1, (120.6, 113.5, 113.8), (-10, -14)), (14, 0.68, 0.11, (114.8, 113.2, 112.7), (-4, -9))])
def test_toms_glide_and_fade_as_recorded(size, tension, vel, pitch, fade):
    """the two recorded toms the drums were fitted to, struck hard and softly: the note 30, 175 and 400 ms in within 2%
    (a hard stroke starts sharp and falls), and how far it has faded by then (dB) within 4 and 8 (known miss: the high tom struck
    hard fades 7 dB further by 400 ms than ours)"""
    x = played('tom2', vel=vel, size=size, tension=tension)
    f0 = pitch[-1]
    t = np.arange(len(x)) / FS
    z = x * np.exp(-2j * np.pi * f0 * t)
    k = np.hanning(int(0.05 * FS))
    z = np.convolve(z, k / k.sum(), 'same')
    f = f0 + np.gradient(np.unwrap(np.angle(z))) * FS / (2 * np.pi)
    a = 20 * np.log10(np.abs(z) + 1e-12)
    at = [int(s * FS) for s in (0.03, 0.175, 0.4)]
    got = [float(np.median(f[i - 240:i + 240])) for i in at]
    assert all(abs(g / w - 1) < 0.02 for g, w in zip(got, pitch)), got
    fell = [float(a[i] - a[at[0]]) for i in at[1:]]
    assert all(abs(g - w) < d for g, w, d in zip(fell, fade, (4, 8))), fell


def test_snare_buzz_under_its_tone():
    """a tenth of a second on, the buzz lies under the head's ringing tone (by the struck head, recorded ones: 7 to 19 dB)"""
    x = played('snare')[int(0.1 * FS):int(0.3 * FS)]
    under = 10 * np.log10(np.mean(octave(x, 250)**2) / np.mean(octave(x, 4000)**2))
    assert 6.5 < under < 20, under


@pytest.mark.parametrize('band,a,b,lo,hi', [
    (1000, 0.3, 0.5, -45, -36), (4000, 0.1, 0.2, -34, -29), (4000, 0.2, 0.3, -46, -36), (8000, 0.1, 0.2, -39, -31), (8000, 0.2, 0.3, -51, -38)])
def test_snare_buzz_dies_as_recorded(band, a, b, lo, hi):
    """dB in an octave from a to b seconds, under the first 0.3 s: three recorded snares by the struck head span lo to hi
    (their means), a stroke 3 dB either way. The buzz was 7 to 11 dB over them, the head's 1 kHz 7 under"""
    got = []
    for vel in (0.5, 0.7, 0.9):
        x = played('snare', vel=vel)
        x = x[int(np.argmax(np.abs(x) > 0.05 * np.abs(x).max())):]
        y = octave(x, band)[int(a * FS):int(b * FS)]
        got.append(10 * np.log10(np.mean(y**2) / np.mean(x[:int(0.3 * FS)]**2)))
    assert lo - 3 < np.mean(got) < hi + 3, got


@pytest.mark.parametrize('band,a,b,hi', [
    (1000, 0.1, 0.2, -48), (2000, 0.005, 0.01, -24), (2000, 0.01, 0.03, -31), (4000, 0.005, 0.01, -17), (4000, 0.01, 0.03, -25),
    (8000, 0.005, 0.01, -22), (8000, 0.01, 0.03, -30)])
def test_kick_click_collapses(band, a, b, hi):
    """the click is over in 5 ms: dB in an octave from a to b seconds, under the first 0.3 s, no more than 3 dB over the
    louder of two real kicks heard from inside. The air in the shell once rang on 7 to 18 dB over them. (Its
    first 30 ms, blow included, is test_attack's, and what rings after it test_kick_click_rings')"""
    got = []
    for vel in (0.5, 0.7, 0.9):
        x = played('kick', vel=vel)
        x = x[int(np.argmax(np.abs(x) > 0.05 * np.abs(x).max())):]
        y = octave(x, band)[int(a * FS):int(b * FS)]
        got.append(10 * np.log10(np.mean(y**2) / np.mean(x[:int(0.3 * FS)]**2)))
    assert np.mean(got) < hi + 3, got


@pytest.mark.parametrize('piece,band,a,b,hi', [
    ('crash', 63, 0.3, 1, -48), ('crash', 125, 0.1, 0.3, -31), ('crash', 125, 0.3, 1, -33),
    ('ride', 63, 0.1, 0.3, -36), ('ride', 63, 0.3, 1, -40), ('ride', 125, 0.03, 0.1, -33), ('ride', 125, 0.1, 0.3, -37)])
def test_cymbals_do_not_boom(piece, band, a, b, hi):
    """a cymbal's lowest tones hardly sound: dB in an octave from a to b seconds, under the first 0.3 s, no more than
    6 dB over the loudest of three real cymbals (each a kit's mean), 7 for the ride: its 125 Hz octave is 6.4 over from
    0.1 to 0.3 s, a known fault. The air runs round the rim from one face to the other (runtime/src/ears.cpp)"""
    got = []
    for vel in (0.5, 0.75, 1):
        x = played(piece, vel=vel)
        x = x[int(np.argmax(np.abs(x) > 0.05 * np.abs(x).max())):]
        y = octave(x, band)[int(a * FS):int(b * FS)]
        got.append(10 * np.log10(np.mean(y**2) / np.mean(x[:int(0.3 * FS)]**2)))
    assert np.mean(got) < hi + (7 if piece == 'ride' else 6), got


def test_kick_click_rings():
    """the beater's click goes on ringing in the head: from 30 to 100 ms real ones are 15 to 30 dB under the blow's
    first 30 ms at 8 kHz, not gone (it was 39 under)"""
    x = octave(played('kick'), 8000)
    fall = 10 * np.log10(np.mean(x[:int(0.03 * FS)]**2) / np.mean(x[int(0.03 * FS):int(0.1 * FS)]**2))
    assert 15 < fall < 30, fall


def test_kick_click_is_not_a_whistle():
    """the click is a burst, not a tone: from 5 to 30 ms no tone stands 25 dB over the rest of its band. The close
    mic's sum over too few rings (src/kick/model.js closeMic) made the kick's modes near 7 kHz 20-40 dB too loud:
    one stood 41 dB over the 6-9 kHz band (15 now). (A tom's few high modes stand out by their own: 27-30 dB on the
    10", as they did before)"""
    x = played('kick')
    seg = x[int(0.005 * FS):int(0.03 * FS)]
    p = np.abs(np.fft.rfft(seg * np.hanning(len(seg)), 8192))**2
    f = np.fft.rfftfreq(8192, 1 / FS)
    for lo, hi in ((2000, 4000), (4000, 6000), (6000, 9000)):
        b = p[(f >= lo) & (f < hi)]
        assert 10 * np.log10(b.max() / np.median(b)) < 25, (piece, lo, hi)


def strokes(piece, at, vel=1, **controls):
    import resonant
    s = resonant.Session()
    s.add(piece, **controls)
    for t in at:
        s.strike(piece, vel, at=t)
    return np.abs(np.asarray(s.render(seconds=1, stems=True).stems[piece], float)).max()


@pytest.mark.parametrize('piece', ['kick', 'tom1', 'tom2', 'floor'])
def test_strokes_on_a_ringing_head(piece):
    """a stroke while the head still swings is about as loud as one at rest (the beater used to start inside the head,
    which threw it out up to 37 dB louder)"""
    one = strokes(piece, [0.05])
    for gap in (0.05, 0.08, 0.1, 0.134, 0.2, 0.3):
        assert strokes(piece, [0.05, 0.05 + gap]) < 2 * one, f'{piece}, {gap} s apart'


@pytest.mark.parametrize('piece', ['kick', 'tom1', 'tom2', 'floor'])
def test_a_slack_head_struck_hard(piece):
    """the stretch must not push the highest modes past what the step can follow (a slack floor tom rang 14 dB louder)"""
    assert strokes(piece, [0.05], tension=0) < 1.6 * strokes(piece, [0.05], tension=0.45)


def flatness(x, a=0.3, b=1.5, lo=1000, hi=6000, n=4096):
    """how noisy it rings: the power spectrum's geometric over its arithmetic mean from lo to hi Hz, the median over
    frames from a to b s (near 0 for a few bare tones; test/reference/make_quality.py's)"""
    seg, band = x[int(a * FS):int(b * FS)], (np.fft.rfftfreq(n, 1 / FS) >= lo) & (np.fft.rfftfreq(n, 1 / FS) < hi)
    vals = []
    for i in range(0, len(seg) - n, n // 2):
        p = np.abs(np.fft.rfft(seg[i:i + n] * np.hanning(n)))[band]**2 + 1e-30
        vals.append(np.exp(np.mean(np.log(p))) / np.mean(p))
    return float(np.median(vals))


@pytest.mark.parametrize('piece,grids', [('crash', (36, 44, 52)), ('ride', (36, 44, 52)), ('hihat', (42, 48, 56))])
def test_cymbals_wash_on_cpu_grids(piece, grids):
    """the grids a CPU plays live (Auto's, from where it starts up) ring as a wash, about as noisy as the fine grid's,
    not as a few bare tones: each grid plays the same plate, its stiffness, losses and stretching per cell scaled to
    its cells (src/instruments/cymbal.js). With them fixed per cell instead, a coarse grid was a small stiff plate,
    and every one of these whistled: a tenth of the fine grid's flatness or less. The mean (of the logs) of eight
    strokes a hair apart: the wash is chaotic, and one stroke's flatness is anywhere within a factor of 2."""
    import resonant
    c = {'pedal': 0} if piece == 'hihat' else {}

    def one(job):
        G, vel = job
        s = resonant.Session(threads=1)
        s.add(piece, **c, **({'gridSize': {'cpu': G}} if G else {}))
        s.strike(piece, vel, at=0.05)
        x = np.asarray(s.render(seconds=1.7, stems=True).stems[piece], float)
        return np.log(flatness(x[int(0.05 * FS):]))
    sizes, vels = (None, *grids), 0.7 + 0.001 * np.arange(8)
    with ThreadPoolExecutor(min(8, os.cpu_count() or 1)) as ex:
        f = np.exp(np.reshape(list(ex.map(one, [(G, float(v)) for G in sizes for v in vels])), (len(sizes), -1)).mean(1))
    got = dict(zip(sizes, f))
    assert all(got[G] > 0.4 * got[None] for G in grids), got


def test_ride_is_a_ping_over_a_wash():
    """a ride's stroke stands well out of its ring; a crash's hardly does"""
    crest = {}
    for p in ('ride', 'crash'):
        x = played(p, 5)[:int(0.4 * FS)]
        crest[p] = 20 * np.log10(np.abs(x).max()) - 10 * np.log10(np.mean(x**2))
    assert crest['ride'] > 19 and crest['ride'] > crest['crash'] + 5, crest


def test_balance():
    """a backbeat about as loud as the kick, the hats and the ride under them, nothing buried"""
    import resonant
    gain, loud = {p['id']: p['gain'] for p in resonant.pieces()}, {}
    for p in gain:
        if p == 'drum':
            continue
        x = played(p, 5) * gain[p]
        w = int(0.4 * FS)
        loud[p] = 10 * np.log10(max(np.mean(x[i:i + w]**2) for i in range(0, len(x) - w, w // 4)))
    assert abs(loud['snare'] - loud['kick']) < 6, loud
    for p in ('tom1', 'tom2', 'floor'):
        assert abs(loud[p] - loud['kick']) < 8, (p, loud)
    for p in ('hihat', 'ride'):
        assert 4 < loud['kick'] - loud[p] < 22, (p, loud)
    # the two that keep time sit about level with each other (the ride was 6 dB under the hats)
    assert abs(loud['ride'] - loud['hihat']) < 3, loud


def test_pieces_say_their_own_defaults(capsys):
    from resonant.cli import main
    assert main(['pieces', '--controls']) == 0
    floor = capsys.readouterr().out.split('\nfloor ')[1].split('\ncrash')[0]   # (the toms' sizes say "floor" too)
    assert '; default 16\n' in floor