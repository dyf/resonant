"""A buzzed stroke (a strike's `buzz`; `5z` in the notation): the snare's stick pressed into the head and left to bounce.

    npm run runtime && uv run pytest test/native/test_buzz.py
"""
import numpy as np
import pytest
import resonant

from together import once, rendered

pytestmark = pytest.mark.side_by_side
RATE = 48000


@once
def snare(times, buzz, velocity=.5, seconds=1., **settings):
    s = resonant.Session(rate=RATE, seed=1, threads=1).add('snare', **settings)
    for t in times:
        s.strike('snare', velocity, at=t, **({'buzz': True} if buzz else {}))
    return np.asarray(rendered(s, seconds, stems=True).stems['snare'], float)


def level(x, a, b):
    return 10 * np.log10(np.mean(x[int(a * RATE):int(b * RATE)]**2) + 1e-20)


@pytest.mark.parametrize('velocity', [.1, .4, 1.])
def test_it_goes_on_where_a_stroke_dies(velocity):
    """a stroke falls 16 dB from its first 50 ms to the next 50, a buzz far less (the recorded ones 1 to 4)"""
    fall = [level(x, 0, .05) - level(x, .05, .1) for x in (snare((0,), b, velocity) for b in (False, True))]
    assert fall[0] > 12 and fall[1] < 6, fall


@pytest.mark.parametrize('velocity', [.1, .4, 1.])
def test_it_fades_as_a_real_one(velocity):
    """the stick goes on bouncing: 0.4 to 0.5 s in, the recorded ones are 16 to 25 dB down, a stroke 45"""
    x = snare((0,), True, velocity)
    assert -32 < level(x, .4, .5) - level(x, 0, .05) < -14


def test_it_ends():
    """the hand lifts the stick off, and the head rings out as after a stroke"""
    x = snare((0,), True, 1., 2.5)
    assert level(x, 0, .1) - level(x, 2.2, 2.5) > 60


def test_a_roll_has_no_gaps():
    """both sticks at once: about as even as a recorded roll, whose level strays by 0.48 to 0.59 of itself (plain strokes: 0.67)"""
    times = tuple(np.arange(24) / 17.4)
    def strays(x):
        e = np.sqrt(np.convolve(x**2, np.hanning(576) / np.hanning(576).sum(), 'valid'))[RATE // 2:int(1.3 * RATE)]
        return e.std() / e.mean()
    plain, buzzed = (snare(times, b, .4, 1.4) for b in (False, True))
    assert np.isfinite(buzzed).all() and abs(buzzed).max() < 2 * abs(plain).max()
    assert .35 < strays(buzzed) < .6 < strays(plain)


def test_a_plain_stroke_after_one():
    """the other hand's stroke is as loud as ever"""
    alone, after = snare((.1,), False, 1.), snare((.1,), True, 1.)
    s = resonant.Session(rate=RATE, seed=1, threads=1).add('snare')
    s.strike('snare', .2, at=0, buzz=True).strike('snare', 1., at=.1)
    x = np.asarray(s.render(1., stems=True).stems['snare'], float)
    assert abs(level(x, .1, .2) - level(alone, .1, .2)) < 2 and not np.array_equal(alone, after)


def test_only_the_snare():
    for piece in ('tom1', 'kick', 'ride'):
        with pytest.raises(ValueError, match='buzz'):
            resonant.Session().add(piece).strike(piece, .5, at=0, buzz=True)
        with pytest.raises(ValueError, match='only the snare is buzzed'):
            resonant.notation_score(f'resonant 2\nbar 4/4 120\n{piece} 5z | . | . | .\n')


def test_as_it_is_written():
    text = 'resonant 2\nbar 4/4 120\nsnare 5z 4z@rim 7 . | 3z+12 | Xz | .\n'
    events = [e for e in resonant.notation_score(text)['events'] if e['piece'] == 'snare']
    assert [(e['vel'], bool(e.get('buzz'))) for e in events] == [(.5, True), (.4, True), (.7, False), (.3, True), (1, True)]
    again = resonant.standard_notation(text)
    assert resonant.compare_scores(text, again).distance == 0 and resonant.compare_scores(text, text.replace('5z', '5')).distance > 0
    assert again.count('z') == 4
