"""The grand piano (runtime/src/piano.cpp): its pitches, dampers and pedals, two microphones, changes while it rings, and how
it is written, compared and read from MIDI. Its sound against its recordings is the fit's (fit/piano.py).

    npm run runtime && uv run pytest test/native/test_piano.py
"""
import json

import numpy as np
import pytest

import renders as R
from together import once, rendered, session, together

pytestmark = [pytest.mark.side_by_side, pytest.mark.skipif(not (R.ROOT / 'build-native' / 'python' / 'resonant' / '__init__.py').exists(),
                                                           reason='needs the Python module: uv sync && npm run runtime')]
FS = 48000


@once
def played(notes, seconds=2., pedals=(), sets=(), rate=FS, mix=False, **settings):
    """notes: (pitch, on, off or None, velocity); pedals: (which, at, value); sets: (at, settings)"""
    s = session(rate=rate).add('piano', **settings)
    for p, on, off, v in notes:
        s.note('piano', p, at=on, velocity=v)
        if off is not None:
            s.note('piano', p, at=off, on=False)
    for which, at, value in pedals:
        s.gesture('piano', 'pedal', at=at, which=which, value=value)
    for at, k in sets:
        s.set('piano', at=at, **k)
    r = rendered(s, seconds, stems=True)
    x = np.asarray(r.mix if mix else r.stems['piano'], float)
    assert np.isfinite(x).all() and np.abs(x).max() > 1e-4
    return x


def level(x, a, b, rate=FS):
    return 10 * np.log10(np.mean(x[int(a * rate):int(b * rate)]**2) + 1e-20)


def tone(x, hz, a, b):
    """dB of what sounds within 3% of a pitch, from a to b (s)"""
    s = x[int(a * FS):int(b * FS)]
    p, f = np.abs(np.fft.rfft(s * np.hanning(len(s)), 1 << 18)), np.fft.rfftfreq(1 << 18, 1 / FS)
    return 20 * np.log10(p[(f > .97 * hz) & (f < 1.03 * hz)].max() + 1e-12)


def test_every_key_sounds_at_its_pitch():
    """to the recorded piano's own tuning, stretched at both ends: from half a semitone low to one high, and rising"""
    keys = range(21, 109, 3)

    def cents(pitch):
        x, hz = played([(pitch, .02, None, .7)], 1.1), 440 * 2**((pitch - 69) / 12)
        k = 6 if pitch < 33 else 2 if pitch < 48 else 1   # a low key's own pitch hardly sounds: an overtone's
        s = x[4800:]
        p, f = np.abs(np.fft.rfft(s * np.hanning(len(s)), 1 << 20)), np.fft.rfftfreq(1 << 20, 1 / FS)
        near = (f > k * hz * .96) & (f < k * hz * 1.05)
        assert p[near].max() > 10 * np.median(p[near]), pitch
        return 1200 * np.log2(f[near][np.argmax(p[near])] / k / hz)
    got = np.array(together(cents, keys))
    assert got.min() > -45 and got.max() < 70, got.round()
    assert np.abs(got[8:20]).max() < 15, got.round()


def test_harder_is_louder_and_brighter():
    a, b, c = together(lambda v: played([(60, .02, None, v)], .6), (.2, .5, 1.))

    def bright(x):   # the middle of its spectrum, Hz
        p, f = np.abs(np.fft.rfft(x))**2, np.fft.rfftfreq(len(x), 1 / FS)
        return np.sum(p * f) / p.sum()
    assert level(a, .02, .5) + 5 < level(b, .02, .5) < level(c, .02, .5) - 3
    assert bright(a) < bright(b) < bright(c)


def test_dampers():
    """a key let go is damped, as far as the pedal lets the felt down; the top 20 have none"""
    one = lambda pitch, off, up: played([(pitch, .02, off, .7)], 1.6, pedals=[('sustain', 0, up)] if up else ())
    half, full, held, cut = together(lambda j: one(60, *j), [(.5, .5), (.5, 1), (None, 0), (.5, 0)])
    after = [level(x, 1., 1.5) for x in (cut, half, full)]
    assert after[0] + 8 < after[1] < after[2] - 8, after
    assert np.array_equal(half[:4800], cut[:4800]) or abs(level(half, .05, .4) - level(cut, .05, .4)) < 1
    assert after[1] < level(held, 1., 1.5) < after[2]   # held by its key it rings on; by the pedal the others ring along too
    top, let = together(lambda off: played([(96, .02, off, .7)], 1.), (None, .2))
    assert np.abs(top - let).max() < 1e-3 * np.abs(top).max()


def test_other_strings_ring_along():
    """with the pedal down, a short loud note leaves its octave's strings ringing"""
    down, up = together(lambda p: played([(48, .3, .5, 1.)], 2., pedals=[('sustain', .1, p)]), (1., 0.))
    assert tone(down, 261.4 * 2, 1.2, 1.9) > tone(up, 261.4 * 2, 1.2, 1.9) + 15


def test_sostenuto_keeps_what_is_down():
    """the key down when it is pressed rings on; one played after is damped; let up, both are"""
    notes = [(48, .05, .5, .7), (64, .3, .5, .7)]
    kept, free, let = together(lambda p: played(notes, 2., pedals=p), ([('sostenuto', .2, 1)], (), [('sostenuto', .2, 1), ('sostenuto', .9, 0)]))
    assert tone(kept, 130.8, 1.2, 1.9) > tone(free, 130.8, 1.2, 1.9) + 20
    assert tone(kept, 329.6, 1.2, 1.9) < tone(kept, 130.8, 1.2, 1.9) - 15
    assert tone(let, 130.8, 1.5, 1.9) < tone(kept, 130.8, 1.5, 1.9) - 15


def test_soft_pedal():
    loud, soft = together(lambda p: played([(60, .05, None, .7)], .6, pedals=p), ((), [('soft', 0, 1)]))
    assert 1 < level(loud, .05, .5) - level(soft, .05, .5) < 6


def test_two_microphones():
    """the strings of one key are nearer the left, another's nearer the right, and the mix has both"""
    def lean(pitch):
        x = played([(pitch, .02, None, .8)], .6, mix=True)
        assert x.shape[0] == 2 and not np.array_equal(x[0], x[1])
        return level(x[0], .02, .5) - level(x[1], .02, .5)
    low, high = together(lean, (69, 87))
    assert high > low + 5


def test_struck_again():
    """on strings that still ring, softer and harder"""
    x = played([(60, .05, None, .7), (60, .5, None, .9), (60, .7, None, .2), (60, .72, None, 1.)], 1.2)
    assert level(x, .5, .65) > level(x, .4, .5) and level(x, .75, .9) > level(x, .6, .7) and np.abs(x).max() < 2


def test_all_at_once():
    """every key, hard, with the pedal down: loud, steady, and dying away"""
    x = played([(p, .05, None, 1.) for p in range(21, 109)], 1.5, pedals=[('sustain', 0, 1)])
    assert np.abs(x).max() < 30 and level(x, 1.2, 1.5) < level(x, .05, .35)


@pytest.mark.parametrize('control', ['hammers', 'unisons', 'age', 'stretch', 'dampers', 'size', 'board', 'height'])
def test_a_control_dragged_makes_no_click(control):
    """26 changes in half a second as a low note rings"""
    alone = played([(36, .05, None, .7)], 1.6)
    drag = played([(36, .05, None, .7)], 1.6, sets=[(.8 + .02 * i, {control: .5 + .02 * i}) for i in range(26)])
    bend = lambda x: np.abs(np.diff(x, 2)[int(.7 * FS):int(1.5 * FS)]).max()
    assert not np.array_equal(alone, drag) or control == 'hammers'   # (its strike is over)
    assert bend(drag) < 4 * bend(alone)


def test_rebuilt_as_it_was_it_rings_on():
    """a setting given again: a new piano that goes on as the old one, and a note already due still comes"""
    notes = [(60, .05, None, .7), (67, .61, None, .7)]
    a, b = together(lambda sets: played(notes, 1.2, sets=sets), ((), [(.6, {'hammers': .5})]))
    assert level(a - b, 0, 1.2) < level(a, 0, 1.2) - 40


def test_any_rate():
    """simulated and heard at other rates: the same note"""
    a, b, c = together(lambda k: played([(60, .05, None, .7)], .8, **k), ({}, {'simRate': 40000}, {'rate': 44100}))
    for x, rate in ((b, FS), (c, 44100)):
        assert abs(level(a, .05, .5) - level(x, .05, .5, rate)) < 1


def test_the_same_on_any_threads():
    import resonant
    score = {'seconds': .6, 'kit': {'piano': {}, 'bass': {}, 'snare': {}}, 'events': [
        {'t': 0, 'piece': 'piano', 'gesture': 'pedal', 'value': 1}, *(R.note(.02 * i, 'piano', 48 + 4 * i, vel=.8) for i in range(5)),
        R.note(.1, 'bass', 40), R.hit(.2, 'snare')]}
    a, b = (resonant.Session(threads=n).load_score(score).render(stems=True) for n in (1, 4))
    assert np.array_equal(a.mix, b.mix) and np.array_equal(a.stems['piano'], b.stems['piano'])


def test_seen():
    """its picture: each key, whether it is down and how hard its strings pull"""
    s = session().add('piano').note('piano', 60, at=.05).note('piano', 60, at=.3, on=False)
    held, gone = rendered(s, .6, observe={'piano': [.25, .5]}).observations
    (down, pull), (after, _) = held.keys, gone.keys
    assert down.shape == pull.shape == (88,) and held.u is None and held.modes > 1000
    assert down[39] == 1 and down.sum() == 1 and np.argmax(pull) == 39 and after.sum() == 0


# ---- written, compared and read ----

SONG = """resonant 2
bar 4/4 120
piano {C4 E4:6 G4} - | - . | A0 C8:10 | .
sustain 100 | . 0 | 50 | 0
sostenuto . | 100 | . | 0
soft 0 | . | 100 | .
"""


def events(text):
    import resonant
    return resonant.notation_score(text)['events']


def test_notation():
    import resonant
    e = events(SONG)
    on = [(x['t'], x['pitch'], x['vel']) for x in e if x.get('on')]
    assert on == [(0, 60, .8), (0, 64, .6), (0, 67, .8), (1, 21, .8), (1.25, 108, 1)]
    pedals = {w: [(x['t'], x['value']) for x in e if x['gesture'] == 'pedal' and x.get('which', 'sustain') == w] for w in ('sustain', 'sostenuto', 'soft')}
    assert pedals['sustain'] == [(0, 1), (.75, 0), (1, .5), (1.5, 0)]
    assert pedals['sostenuto'] == [(.5, 1), (1.5, 0)] and pedals['soft'] == [(0, 0), (1, 1)]
    text = resonant.standard_notation(SONG)
    assert resonant.standard_notation(text) == text
    key = lambda x: (x['t'], x['gesture'], x.get('which', ''), x.get('pitch', 0), x.get('on', False))
    assert sorted(events(text), key=key) == sorted(e, key=key)


def test_written_from_times():
    """a score in seconds comes back as the same music"""
    import resonant
    score = {'kit': {'piano': {}}, 'events': events(SONG)}
    text = resonant.write_notation(score, tempo=120, metre='4/4')
    text = text[0] if isinstance(text, tuple) else text
    assert 'sustain' in text and 'sostenuto' in text
    assert resonant.compare_scores(SONG, text).distance < .02


@pytest.mark.parametrize('line, says', [
    ('piano (Em) | . | . | .', 'piano'), ('piano C9 | . | . | .', 'C9'), ('piano C4^1 | . | . | .', 'piano'), ('piano C4@G | . | . | .', 'piano'), ('sustain 120 | . | . | .', '120')])
def test_what_it_cannot_play_is_refused(line, says):
    with pytest.raises(ValueError, match=says):
        events(f'resonant 2\nbar 4/4 120\n{line}\n')


@pytest.mark.parametrize('gesture, fields, says', [
    ('note', {'on': True, 'pitch': 109}, 'keys go from 21 to 108'), ('note', {'on': True, 's': 1, 'fret': 2}, 'no field'),
    ('pedal', {'value': 1, 'which': 'left'}, 'which is'), ('pedal', {'value': 2}, 'value'), ('bend', {'semis': 1}, 'bend'), ('strike', {}, 'strike')])
def test_gestures_it_has_not(gesture, fields, says):
    import resonant
    with pytest.raises(ValueError, match=says):
        resonant.Session().load_score({'events': [{'t': 0, 'piece': 'piano', 'gesture': gesture, **fields}]}).render(.05)


def test_compared():
    """a missed note costs; the pedal counts for how long the notes last"""
    import resonant
    song = lambda *lines: '\n'.join(['resonant 2', 'bar 4/4 120', *lines]) + '\n'
    two = song('piano C4 | . | E4 | .')
    d = lambda a, b: resonant.compare_scores(a, b).distance
    assert d(two, two) == 0 and d(two, song('piano C4 | . | . | .')) == pytest.approx(1 / 3)
    ringing = song('piano C4 | . | E4 | .', 'sustain 100 | . | . | 0')
    assert 0 < d(two, ringing) < .25
    assert d(ringing, song('piano C4 | - | E4 | .', 'sustain 100 | . | . | 0')) == 0   # held by the key or by the pedal


def test_midi():
    """channel 3 is the piano's, and a program from 1 to 8 makes any channel one; its three pedals"""
    import resonant
    body = [(0, [0xc0, 0]), (0, [0x90, 60, 127]), (0, [0xb0, 64, 127]), (0, [0xb0, 67, 127]), (0, [0xb0, 66, 64]), (0, [0xe0, 0, 0x60]), (0, [0x92, 21, 64]),
            (0, [0x93, 40, 100]), (96, [0x90, 60, 0]), (0, [0x82, 21, 0]), (0, [0x93, 40, 0]), (0, [0xff, 0x2f, 0])]
    track = b''.join(bytes([t, *b]) for t, b in body)
    midi = b'MThd\0\0\0\6\0\0\0\1\0\x60MTrk' + len(track).to_bytes(4, 'big') + track
    s = resonant.midi_score(midi)
    assert list(s['kit']) == ['bass', 'piano']
    got = [e for e in s['events'] if e['piece'] == 'piano']
    assert [(e['t'], e['pitch'], e['on']) for e in got if e['gesture'] == 'note'] == [(0, 60, True), (0, 21, True), (.5, 60, False), (.5, 21, False)]
    assert {e.get('which', 'sustain'): round(e['value'], 2) for e in got if e['gesture'] == 'pedal'} == {'sustain': 1, 'soft': 1, 'sostenuto': .5}
    assert all(e['gesture'] in ('note', 'pedal') for e in got), json.dumps(got)
