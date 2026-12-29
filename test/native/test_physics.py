"""Every piece's physical values by name (resonant.physics, a piece's `physics` setting; docs/headless.md): given back as
they are they change nothing, each one given otherwise is played, and what isn't one is refused."""
import numpy as np
import pytest
import resonant

from together import once, rendered, together

pytestmark = pytest.mark.side_by_side
PIECES = {'bass': {}, 'guitar': {}, 'piano': {}, 'crash': {}, 'ride': {}, 'hihat': {'pedal': .72}}
SECONDS = .25


@once
def played(piece, seconds=SECONDS, **settings):
    s = resonant.Session(rate=48000, seed=1, threads=1).add(piece, **{**PIECES.get(piece, {}), **settings})
    if piece in ('bass', 'guitar'):   # two strings of it, the second pulled hard
        low = 28 if piece == 'bass' else 40
        s.note(piece, low, at=.01, velocity=.7).note(piece, low + 7, at=.05, velocity=1.)
    elif piece == 'piano':            # a low key let go, one held
        s.note(piece, 48, at=.01, velocity=.7).note(piece, 48, at=.08, on=False).note(piece, 60, at=.05, velocity=1.)
    else:
        s.strike(piece, 1., at=.01)
    x = np.asarray(rendered(s, seconds, stems=True).stems[piece], float)
    assert np.isfinite(x).all() and np.abs(x).max() > 1e-4
    return x


@pytest.mark.parametrize('piece', PIECES)
def test_given_back_they_change_nothing(piece):
    own = {k: v['value'] for k, v in resonant.physics(piece, **PIECES[piece]).items()}
    assert len(own) > 15
    assert np.array_equal(played(piece), played(piece, physics=own))


@pytest.mark.parametrize('piece', PIECES)
def test_each_is_played(piece):
    now, tries = played(piece), {}
    for k, v in resonant.physics(piece, **PIECES[piece]).items():
        x, n = v['value'], None
        if isinstance(x, list):
            n, x = list(x), x[0]
        if k == 'direct':
            y = 1
        else:   # a fifth more, or less where that is past what it takes
            y = 1.2 * x if x and 1.2 * x <= v['max'] else .8 * x if x else v['min'] + .1 * (v['max'] - v['min'])
        if n:
            n[0], y = y, n
            y[0] = n[0]
        tries[k] = y
    out = together(lambda k: played(piece, physics={k: tries[k]}), tries)
    assert [k for k, x in zip(tries, out) if np.array_equal(now, x)] == []


def test_a_crash_and_a_ride_have_their_own():
    a, b = resonant.physics('crash'), resonant.physics('ride')
    assert list(a) == list(b) and a['stretch']['value'] != b['stretch']['value']
    assert resonant.physics('crash', physics={'stretch': 500})['stretch']['value'] == 500


def test_a_string_of_another_make():
    """a limp low string has more modes than the engine holds: the highest go, and it still plays at its pitch"""
    own = resonant.physics('bass')
    x = played('bass', 1., physics={'openHz': [25, *own['openHz']['value'][1:]], 'stiffness': [1e-6] * 4, 'direct': 1})
    assert np.abs(x).max() < 100


@pytest.mark.parametrize('piece, physics', [
    ('hihat', {'bottom': 3}), ('crash', {'touch': .05}), ('guitar', {'give': 1e-5, 'tension': [600] * 6}), ('tom2', {'foot': 1000, 'leg': 1e4})])
def test_the_ends_of_their_ranges_play(piece, physics):
    """values that blew up: a bottom cymbal stiffer than the top, a tip that hardly touches, a soft bridge, a stiff leg"""
    assert np.abs(played(piece, physics=physics)).max() < 20


def test_changed_as_it_rings():
    """a string's losses changed mid-note: the same until just before (a change lands up to
    two blocks early), then it fades sooner and is not struck again"""
    def x(set):
        s = resonant.Session(seed=1).add('bass').note('bass', 28, at=.01, velocity=.8)
        if set:
            s.set('bass', at=.5, physics={'loss': 12})
        return np.asarray(s.render(seconds=1., stems=True).stems['bass'], float)
    a, b = x(False), x(True)
    level = lambda z, t: np.sqrt(np.mean(z[int(t * 48000):int((t + .1) * 48000)]**2))
    assert np.array_equal(a[:21900], b[:21900])
    assert level(b, .55) > .2 * level(a, .55) and level(b, .85) < .1 * level(a, .85)
    assert np.abs(b[23500:]).max() < 1.5 * np.abs(a[20000:]).max()   # no click


def test_the_kick_has_one_microphone():
    """the one inside hears the air where it hears the head: `topMic` moves it for both, `mic` for the air alone"""
    def play(**physics):
        s = resonant.Session(rate=48000, seed=1, threads=1).add('kick', physics=physics).strike('kick', 1., at=.01)
        return np.asarray(rendered(s, .2, stems=True).stems['kick'], float)
    a = resonant.physics('kick')['a']['value']
    x = play(topMic=[.3, .2, 0])
    assert np.allclose(x, play(topMic=[.3, .2, 0], mic=[.3 * a, 0, .2]), atol=1e-6 * np.abs(x).max())
    assert np.abs(x - play(topMic=[.3, .2, 0], mic=[0, 0, .02])).max() > .02 * np.abs(x).max()


@pytest.mark.parametrize('piece, bad, why', [
    ('crash', {'fB': 200}, 'has no'), ('crash', {'stiff': 99}, 'stiff'), ('bass', {'tension': [100, 100]}, 'list of 4'),
    ('guitar', {'tension': [100] * 6, 'give': 1}, 'give'), ('bass', {'give': 1e-6}, 'has no')])
def test_what_is_refused(piece, bad, why):
    with pytest.raises(ValueError, match=why):
        resonant.Session().add(piece, physics=bad)
