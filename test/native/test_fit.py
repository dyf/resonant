"""The fitting tools (fit/, docs/fitting.md) without a recording: a search that finds values it is not told, a loss that
hears planted faults, and the parts they stand on.

    npm run runtime && uv run pytest test/native/test_fit.py
"""
import dataclasses
import sys

import numpy as np
import pytest

import renders as R

PY = R.ROOT / 'build-native' / 'python'
pytestmark = pytest.mark.skipif(not (PY / 'resonant' / '__init__.py').exists(), reason='needs the Python module: uv sync && npm run runtime')
for p in (PY, R.ROOT):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from fit import fits, flac, recordings   # noqa: E402
from fit.all import FITS   # noqa: E402
from fit.loss import CYMBAL, DRUM, NAMES, PASS, RING, Target, faults, notes   # noqa: E402
from fit.search import Param, cma   # noqa: E402
from fit.sounds import FS, background, cut, in_room   # noqa: E402


# ---- the search ----

def test_search_finds_the_bottom():
    """a narrow, slanted valley, and the same place whenever it is run"""
    at = np.array([.3, .7, .55, .2])
    turn = np.linalg.qr(np.random.default_rng(0).normal(size=(4, 4)))[0]
    f = lambda X: np.sum(((X - at) @ turn * [1, 5, 20, 60])**2, 1)
    x, low, made = cma(f, np.full(4, .5), 3000, size=12)
    assert np.abs(x - at).max() < 1e-3 and made <= 3000
    assert np.array_equal(x, cma(f, np.full(4, .5), 3000, size=12)[0])


def test_search_stays_in_the_ranges():
    seen = []
    x, _, _ = cma(lambda X: (seen.append(X), np.sum((X - 1.5)**2, 1))[1], np.full(3, .5), 600, size=12)
    assert np.concatenate(seen).min() >= 0 and np.concatenate(seen).max() <= 1
    assert x == pytest.approx(1, abs=1e-6)


def test_params():
    for p in (Param('fB', 50, 200, ''), Param('hitP', 1.5, 2.5, '', log=False)):
        for v in (p.low, 1.1 * p.low, p.high):
            assert p.value(p.place(v)) == pytest.approx(v)
        assert p.at_limit(p.low) and p.at_limit(p.high) and not p.at_limit(p.value(.5))
    assert not Param('lugTurn', 0, 6.28, '', log=False, around=True).at_limit(0)
    with pytest.raises(ValueError):
        Param('mount.0', 0, 1, '')


# ---- the fits' definitions ----

@pytest.mark.parametrize('name', FITS)
def test_fits_are_playable(name):
    """every value has the engine's name, its range is inside what the engine takes and holds the shipped value's kind of
    drum, and every recording is in the manifest"""
    import resonant
    fit = FITS[name]
    have = resonant.physics(fit.piece, **{k: v for k, v in fit.settings.items() if k != 'mic'})
    assert len({p.id for p in fit.params}) == len(fit.params)
    for p in fit.params:
        assert p.why
        k, _, stroke = p.id.partition(':')
        assert not stroke or stroke in {n for s in fit.strokes for n in (s.name, s.like)}
        k = k.partition('.')[0]
        if k in have:
            assert have[k]['min'] <= p.low < p.high <= have[k]['max'], p.id
        else:
            assert k == 'velocity' and stroke and p.high <= 1 or k in fit.settings, p.id
    middle = {p.id: p.value(.5) for p in fit.params}
    for s in fit.strokes:
        assert len(s.takes) >= 2 or s.note or s.gesture == 'foot'
        assert all(t in recordings.RECORDINGS for t in (*s.takes, *fit.quiet))
        assert np.abs(fit.play(s, middle, .1, quick=True)).max() > (1e-5 if s.gesture == 'release' else 1e-3)
    assert np.abs(fit.play(fit.strokes[0], None, .1, quick=True)).max() > 1e-3


def test_manifest():
    for name, r in recordings.RECORDINGS.items():
        assert r['source'] in recordings.SOURCES and len(r['blob']) == 40 and r['about'], name
    for s in recordings.SOURCES.values():
        assert s['licence'] and s['by'] and len(s['commit']) == 40


# ---- finding known values again ----

def known():
    """a small tom with a few values to find, and two takes of it played by the engine itself"""
    d = FITS['high-tom']
    keep = [dataclasses.replace(p) for p in d.params if p.id in ('fB', 't60', 'speed')]
    fit = dataclasses.replace(d, held={}, params=tuple(keep), strokes=(dataclasses.replace(d.strokes[0], heard=.4),))
    truth = {'fB': 170.0, 't60': 3.0, 'speed': 7.0}
    takes = {'hard': [fit.play(fit.strokes[0], {**truth, 'speed': v}, .5) for v in (7.0, 7.2)]}
    return fit, truth, takes


def test_known_values_are_found_again():
    fit, truth, takes = known()
    start = {'fB': 120.0, 't60': 9.0, 'speed': 11.0}
    r = fits.run(fit, 800, seed=3, workers=4, sigma=.2, takes=takes, start=start)
    assert r['loss'] < .03 * r['start']['loss']
    assert r['values']['fB'] == pytest.approx(truth['fB'], rel=.01)
    assert r['values']['speed'] == pytest.approx(truth['speed'], rel=.05)
    assert r['values']['t60'] == pytest.approx(truth['t60'], rel=.1)


def test_the_note_counts():
    """a drum out of tune is worse by its note alone, two points a semitone"""
    fit, truth, takes = known()
    j, plain = fits.Judge(fit, takes), fits.Judge(dataclasses.replace(fit, note=None), takes)
    off = {**truth, 'fB': truth['fB'] * 2**(2 / 12)}
    x = fit.play(fit.strokes[0], off)
    semitones = 12 * np.log2(fits.pitch(x, fit.note) / fits.pitch(takes['hard'][0], fit.note))
    assert 1 < semitones < 2.5
    assert j.stroke(0, off)[0] - plain.stroke(0, off)[0] == pytest.approx(fits.PITCH * semitones, rel=.05) and fits.PITCH == 2


def test_a_stroke_with_settings_of_its_own():
    """the snare's wires on for some strokes and thrown off for others, with one set of values"""
    f = FITS['snare']
    by = {s.name: s for s in f.strokes}
    v = {**f.start(), 'velocity:hard-off': 1.0}
    on, off = f.play(by['hard'], v, .1), f.play(by['hard-off'], v, .1)
    assert not np.array_equal(on, off)
    other = {**v, 'wires.0': v['wires.0'] * .5}
    assert not np.array_equal(on, f.play(by['hard'], other, .1))
    assert np.array_equal(off, f.play(by['hard-off'], other, .1))


def test_a_value_of_one_stroke_alone():
    """where one note is plucked, and one microphone's height, leave the other strokes as they were"""
    for name, key in (('bass', 'handAt:A-f'), ('hihat', 'high:half'), ('hihat', 'pedal:closed'), ('piano', 'velocity:soft')):
        f = FITS[name]
        one = next(s for s in f.strokes if key.partition(':')[2] in (s.name, s.like))
        other = next(s for s in f.strokes if s is not one and s.like != one.like or not s.like and s is not one)
        v = f.start()
        w = {**v, key: next(p for p in f.params if p.id == key).value(.1)}
        assert not np.array_equal(f.play(one, v, .1, True), f.play(one, w, .1, True)), key
        assert np.array_equal(f.play(other, v, .1, True), f.play(other, w, .1, True)), key


def test_it_starts_as_it_plays_now():
    """the values a search starts from give the sound it has now, where they are every value's own (a cymbal struck where
    its player does; how each string's note was plucked is not the piece's)"""
    f = FITS['ride']
    assert np.array_equal(f.play(f.strokes[0], f.start(), .1), f.play(dataclasses.replace(f, land=None).strokes[0], f.start(), .1))
    assert f.start()['strike'] == pytest.approx(.5206, abs=1e-3)


def test_same_seed_same_values():
    """on any number of processes"""
    fit, _, takes = known()
    a, b = (fits.run(fit, 37, seed=5, workers=w, takes=takes) for w in (1, 3))
    assert a == b


def test_a_wide_search_goes_on_from_the_best_of_many():
    fit, _, takes = known()
    a, b = (fits.wide(fit, 3, 90, 30, keep=2, seed=5, workers=w, takes=takes) for w in (2, 4))
    assert a == b   # (however many processes)
    f = a['finalists']
    assert len(f) == 2 and f[0]['search'] != f[1]['search'] and f[0]['loss'] <= f[1]['loss']
    assert (a['loss'], a['values']) == (f[0]['loss'], f[0]['values']) and a['loss'] < a['start']['loss']
    assert all(x['loss'] <= x['chosen at'] for x in f)
    assert all(p.low <= x['values'][p.id] <= p.high for x in f for p in fit.params)


def test_the_values_not_searched_for_stay():
    """a stroke's own too: an open hi-hat fitted by its microphone alone went back to the pedal it had been shipped with"""
    fit = fits.only(FITS['hihat'], ['open', 'closed'])
    v = {**fit.start(), 'stiff': 1.5, 'high': 3., 'pedal:open': .4, 'strike:closed': .6, 'velocity:closed': .5}
    some = fits.holding(fit, ['high', 'pedal:closed'], v)
    few = {k: v[k] for k in ('high', 'pedal:closed')}
    for s in fit.strokes:
        (whole, controls), (physics, also) = fit.split(v, s), some.split(few, s)
        assert {**some.held, **physics} == pytest.approx(whole) and {**some.settings, **also}['pedal'] == controls['pedal']
        assert some.of(few, s).get('velocity') == (.5 if s.name == 'closed' else None)
        assert np.array_equal(fit.play(s, v, .05), some.play(s, few, .05))


def test_a_try_is_judged_on_several_hits(monkeypatch):
    fit = fits.only(FITS['hihat'], ['open'])
    fit = dataclasses.replace(fit, quick={}, settings={**fit.settings, 'gridSize': {'cpu': 72}})
    s, v = fit.strokes[0], fit.start()
    one = fit.play(s, v, .1, quick=True)
    assert np.array_equal(one, fit.play(s, v, .1, quick=True, hit=(1., 1.))) and not np.array_equal(one, fit.play(s, v, .1, quick=True, hit=(.97, 1.01)))
    assert np.allclose(fit.play(s, {**v, 'speed': v['speed'] * .97, 'strike': v['strike'] * 1.01}, .1, quick=True), fit.play(s, v, .1, quick=True, hit=(.97, 1.01)))
    takes = {'open': [fit.play(s, v, 1.4, quick=True), fit.play(s, v, 1.4, quick=True, hit=(.9, 1.))]}
    judge = fits.judge(fit, takes)
    whole, high = judge.stroke(0, v)[0], {**v, 'stiff': v['stiff'] * 1.5}
    t = judge.over(fit.strokes[0], high, fits.HITS)
    faulty = judge.stroke(0, high)[0]
    monkeypatch.setattr(fits, 'FAULT', 0.)
    each = [fits.judge(dataclasses.replace(fit, hits=(h,)), takes).stroke(0, v) for h in fits.HITS]
    assert judge.stroke(0, v) == pytest.approx(tuple(np.mean(each, 0))) and whole >= judge.stroke(0, v)[0]
    # what a listener would call wrong counts over its share of the loss: by the hits' average
    assert faulty - judge.stroke(0, high)[0] == pytest.approx(3 * sum(max(t[k] / most - 1, 0) for k, most in PASS.items())) and max(t[k] / most for k, most in PASS.items()) > 1
    assert each[0][0] < min(e[0] for e in each[1:])   # (the very stroke it is compared with)


def test_a_pianos_own_score():
    """what the loss alone doesn't tell of a piano: played by itself it is 0, and each fault is told by its own part"""
    from fit.keys import SECONDS
    f = FITS['piano']
    keep = tuple(s for s in f.strokes if s.name in ('C4-soft', 'C4-hard', 'D#6-hard', 'C4-let-go'))
    f = dataclasses.replace(f, strokes=keep)
    v = f.start()
    takes = {s.name: [f.play(s, v, SECONDS + .1)] for s in keep if s.gesture != 'release'}
    after, struck = f.let_go(keep[-1], v, 1.)
    takes['C4-let-go'] = [np.r_[np.zeros(int(.09 * FS)), after], struck]
    j = fits.judge(f, takes)
    total = lambda w: j.total([j.stroke(i, w) for i in range(len(keep))])
    assert total(v) < .05
    hard = next(s for s in keep if s.name == 'C4-hard')
    own = j.extra(hard, v)
    assert max(own.values()) < .01
    assert j.extra(hard, {**v, 'behind': .1, 'behindLoss': 40.})['haze'] > 1     # the strings behind the bridge gone from the wash
    assert j.extra(hard, {**v, 'strikeAt.1': .10})['overtones'] > 1             # struck nearer the end
    assert j.extra(keep[-1], {**v, 'damper.1': 5.})['fall'] > 1                 # a firmer damper
    assert total({**v, 'velocity:soft': .6}) > total(v) + .2                    # the soft stroke not soft


def test_the_pianos_wires():
    """the engine's table is what is worked out from the measured notes; and a string's pitch and stretch are measured right"""
    import json

    from fit import piano_wires as W
    assert W.INC.read_text(encoding='utf-8') == W.table(json.loads(W.MEASURED.read_text(encoding='utf-8')))
    t = np.arange(2 * FS) / FS
    for midi, hz, B in ((36, 65.1, 1e-4), (60, 261.4, 3e-4), (84, 1049., 2.5e-3)):
        x = sum(np.sin(2 * np.pi * k * hz * np.sqrt(1 + B * k * k) * t + k) / k for k in range(1, 30) if k * hz * np.sqrt(1 + B * k * k) < 20000)
        got = W.stretch(x, midi)
        assert got[0] == pytest.approx(hz, rel=2e-4) and got[1] == pytest.approx(B, rel=.03)


# ---- the loss ----

def stroke(seed):
    """a splash: noise that fades sooner the higher it is, with a few tones in it"""
    rng = np.random.default_rng(seed)
    n = int(1.5 * FS)
    t = np.arange(n) / FS
    f = np.fft.rfftfreq(n, 1 / FS)
    x = np.zeros(n)
    for c in 250 * 2**np.arange(0, 6.5, .5):
        X = np.fft.rfft(rng.normal(size=n))
        X[(f < c / 2**.25) | (f >= c * 2**.25)] = 0
        b = np.fft.irfft(X, n)
        x += b / b.std() * np.exp(-t * (2 + c / 2500))
    for c in (411, 733, 1290):
        x += np.sin(2 * np.pi * c * t + rng.uniform(0, 6)) * np.exp(-3 * t)
    return np.r_[np.zeros(500), x / np.abs(x).max()]


@pytest.fixture(scope='module')
def target():
    return Target([stroke(1), stroke(2)], low=200, lone=CYMBAL)


def filtered(x, lo, hi, db):
    X, f = np.fft.rfft(x), np.fft.rfftfreq(len(x), 1 / FS)
    X[(f >= lo) & (f < hi)] *= 10**(db / 20)
    return np.fft.irfft(X, len(x))


def test_loss_ignores_what_isnt_the_sound(target):
    x = stroke(3)
    was = target(x)
    assert target(.01 * x) == pytest.approx(was, rel=1e-3)                    # how loud the file is
    assert target(np.r_[np.zeros(7000), x]) == pytest.approx(was, rel=1e-2)   # where it starts
    assert target(stroke(1)) < .7 * was                                       # and the recording itself is closest


@pytest.mark.parametrize('fault,small,big', [
    ('hum', .3, .8), ('dull', -6, -14), ('shrill', 5, 12), ('fades sooner', 2, 6), ('rings on', 1.5, 3), ('pulses', .4, .8), ('lower', .9, .75)])
def test_loss_hears_faults(target, fault, small, big):
    """each fault is worse than another clean stroke, and more of it worse still"""
    x = stroke(3)
    t = np.arange(len(x)) / FS

    def spoilt(k):
        return {'hum': lambda: x + k * .3 * np.sin(2 * np.pi * 430 * t) * np.exp(-1.5 * t) * (t > 500 / FS), 'dull': lambda: filtered(x, 3000, 24000, k),
                'shrill': lambda: filtered(x, 4000, 9000, k), 'fades sooner': lambda: x * np.exp(-k * t), 'rings on': lambda: x * np.exp(k * t),
                'pulses': lambda: x * (1 + k * np.sin(2 * np.pi * 9 * t)), 'lower': lambda: np.interp(np.arange(len(x)) * k, np.arange(len(x)), x)}[fault]()
    clean, a, b = target(x), target(spoilt(small)), target(spoilt(big))
    assert 1.03 * clean < a < b


def test_loss_hears_a_missing_low_end():
    """below the lowest band's usual place too, when it is told the instrument goes there"""
    x, y = stroke(1), stroke(2)
    t = np.arange(len(x)) / FS
    note = lambda p: .8 * np.sin(2 * np.pi * 70 * t + p) * np.exp(-3 * t) * (t > 500 / FS)
    full = Target([x + note(0), y + note(1)], low=50)
    assert full(y) > 1.5 * full(y + note(1))


def test_a_shimmer_too_loud_or_too_quiet_is_heard():
    t, rng = np.arange(2 * FS) / FS, np.random.default_rng(3)
    X, f = np.fft.rfft(rng.normal(size=2 * FS)), np.fft.rfftfreq(2 * FS, 1 / FS)

    def splash(db):   # a noise that dies away, all of it over 5 kHz this much louder
        return np.fft.irfft(X * np.where(f > 5000, 10**(db / 20), 1.)) * np.exp(-3 * t) * .1
    target = Target([splash(0), splash(.5)], lone=CYMBAL)
    for db, over in ((6, 5.5), (-6, -6)):
        x = splash(db)
        assert np.allclose(target.brightness(x), over, atol=.3)
        assert any(w.startswith("the shimmer's loudness") for w in faults(target.terms(x)))
        assert target.terms(x)['shimmer'] < .1   # (it dies away as it should)
    assert target.terms(splash(.25))['top'] < .1


def test_a_click_as_the_stick_lands_is_heard():
    """and a duller hit than the recording's is not held against it"""
    t, rng = np.arange(2 * FS) / FS, np.random.default_rng(4)
    X, f = np.fft.rfft(rng.normal(size=2 * FS)), np.fft.rfftfreq(2 * FS, 1 / FS)
    high = np.fft.irfft(X * (f > 8000))
    splash = lambda g: (np.fft.irfft(X * (f <= 8000)) + high * (.3 + (g - .3) * (t < .09))) * np.exp(-3 * t) * .1
    target = Target([splash(.3), splash(.32)], lone=CYMBAL)
    click, dull = target.terms(splash(1.2)), target.terms(splash(.1))
    assert click['hit'] > 2 and any(w.startswith("the hit's brightness") for w in faults(click))
    assert click['top'] < .1 and dull['hit'] == 0
    assert Target([splash(.3)], lone=DRUM).terms(splash(1.2))['hit'] == 0


def test_tuning_says_how_far_and_which_way():
    """a cymbal's notes, all moved together, and its loudest tones made higher instead"""
    t = np.arange(int(2 * FS)) / FS
    f = 250 * (2400 / 250)**(np.sort(np.random.default_rng(5).random(40)))

    def notes_at(move, tilt=0.):
        tones = [(g / 800)**tilt * np.sin(2 * np.pi * g * 2**(move / 12) * t + i) * np.exp(-t) for i, g in enumerate(f)]
        return np.sum(tones, 0) * 1e-3 + 1e-4 * np.random.default_rng(1).normal(size=len(t))
    have = Target([notes_at(0), notes_at(0, .1)])
    for move in (-2, 0, 1.5):
        assert abs(have.tuning(cut(notes_at(move))) - move) < .35
    flat = have.terms(notes_at(-2))
    assert any(x.startswith('tuning') for x in faults(flat)) and have.terms(notes_at(0, .5))['tuned'] < .5

def test_loss_hears_how_a_string_rings():
    """it drops, then rings on: one fade in place of the two is heard, and a string that rings half as long"""
    t = np.arange(int(1.5 * FS)) / FS
    tone = lambda level: np.r_[np.zeros(500), sum(np.sin(2 * np.pi * 98 * k * t + k) / k for k in range(1, 9)) * 10**(level / 20)]
    real = tone(-4 * (1 - np.exp(-t / .1)) - 4 * t)
    plain, ring = Target([real], low=78), Target([real], low=78, fade=RING)
    assert ring(real) == pytest.approx(plain(real), abs=1e-3)
    for wrong in (-7 * t, -4 * (1 - np.exp(-t / .1)) - 8 * t):
        x = tone(wrong)
        assert ring(x) > plain(x) + .5
        assert ring(x) == pytest.approx(plain(x) + RING * ring.terms(x)['fade'])


def test_loss_hears_a_tone_out_of_place():
    """one overtone of a drum two semitones off, the rest as recorded"""
    t = np.arange(FS) / FS
    drum = lambda f: np.r_[np.zeros(500), sum(a * np.sin(2 * np.pi * h * t + h) * np.exp(-6 * t) for a, h in ((1, 230.), (.6, f), (.3, 880.)))]
    have = Target([drum(400.)], low=100, lone=DRUM)
    right, off = (have.terms(drum(f))['placed'] for f in (400., 449.))
    assert right < .02 and off > 1, (right, off)


def test_loss_hears_a_wash_turn_to_tones():
    """a cymbal that rings on as bare tones is worse for it; one as noisy as the recording is not, nor is a drum judged so"""
    t = np.arange(2 * FS) / FS
    rng = np.random.default_rng(8)
    fall = np.exp(-1.5 * t)
    wash, again = (np.r_[np.zeros(500), rng.normal(size=len(t)) * fall] for _ in range(2))
    tones = np.r_[np.zeros(500), sum(np.sin(2 * np.pi * f * t) for f in (1300., 2100., 3400., 5100.)) * fall]
    real = Target([wash])
    assert real.terms(again)['wash'] < .1 and real.terms(tones)['wash'] > 3
    assert Target([wash], lone=DRUM).terms(tones)['wash'] == 0


def test_loss_hears_the_shimmer_die():
    """a cymbal whose top dies twice as fast as the rest is worse for it, by more than its other terms make of that; a drum is not"""
    n = 2 * FS
    f = np.fft.rfftfreq(2 * n, 1 / FS)
    t = np.arange(n) / FS

    def ring(seed, top):
        x = np.random.default_rng(seed).normal(size=n)
        X = np.fft.rfft(x, 2 * n)
        low, high = (np.fft.irfft(np.where(m, X, 0))[:n] for m in (f < 6000, f >= 6000))
        return np.r_[np.zeros(500), low * np.exp(-2 * t) + high * np.exp(-top * t)]
    real, again, dull = ring(1, 2), ring(2, 2), ring(2, 4)
    have = Target([real])
    assert have.terms(again)['shimmer'] < .15 and .5 < have.terms(dull)['shimmer'] < .8   # (two of the three parts, an octave each)
    assert have(dull) > have(again) + 1.2
    assert Target([real], lone=DRUM).terms(dull)['shimmer'] == 0
    # (what is left of a dull one is over its shimmer too, and that is too quiet)
    assert [x.rsplit(' ', 3)[0] for x in faults(have.terms(dull))] == ['shimmer', 'ring', "the shimmer's loudness"] and not faults(have.terms(again))


def test_loss_hears_a_cymbal_out_of_tune():
    """the same tones a semitone and a half up: the further off the worse, and past what may be heard; a drum is not judged so"""
    t = np.arange(2 * FS) / FS
    tones = (430., 570., 970., 1370., 1700., 2600., 3300., 3900., 4460.)

    def ring(cents, seed):
        noise = np.random.default_rng(seed).normal(size=len(t)) * .5
        return np.r_[np.zeros(500), (noise + sum(np.sin(2 * np.pi * f * 2**(cents / 1200) * t + f) for f in tones)) * np.exp(-2 * t)]
    have = Target([ring(0, 1), ring(0, 2)])
    right, near, off = (have.terms(ring(c, 3))['chord'] for c in (0, 40, 150))
    assert right < .1 < near < off and off > .5, (right, near, off)
    assert any(f.startswith('single notes') for f in faults(have.terms(ring(150, 3))))
    right, near, off = (have.terms(ring(c, 3))['pitch'] for c in (0, 60, 150))
    assert right < .1 and .4 < near < .8 and 1.3 < off < 1.7, (right, near, off)   # (semitones)
    assert any(f.startswith('pitch') for f in faults(have.terms(ring(-150, 3))))
    drum = Target([ring(0, 1), ring(0, 2)], lone=DRUM).terms(ring(150, 3))
    assert drum['chord'] == drum['pitch'] == 0


def test_loss_hears_a_cymbal_ring_over_its_shimmer():
    """a wash with quiet tones in it: the louder those ring, low or one high whistle, the worse; a drum is not judged so"""
    t = np.arange(2 * FS) / FS

    def splash(low, whistle, seed):
        noise = np.random.default_rng(seed).normal(size=len(t))
        tones = low * sum(np.sin(2 * np.pi * f * t + f) for f in (430., 570., 970., 1370.)) + whistle * np.sin(2 * np.pi * 8360 * t)
        return np.r_[np.zeros(500), (noise + tones) * np.exp(-2 * t)]
    have = Target([splash(.1, 0, 1), splash(.1, 0, 2)])
    right, louder, loud, whistle = (have.terms(splash(*c, 3))['ring'] for c in ((.1, 0), (.15, 0), (.4, 0), (.1, .7)))
    assert right < .3 < louder < loud and loud > 1.5 and whistle > 1, (right, louder, loud, whistle)
    assert any(f.startswith('ring') for f in faults(have.terms(splash(.4, 0, 3))))
    assert Target([splash(.1, 0, 1), splash(.1, 0, 2)], lone=DRUM).terms(splash(.4, 0, 3))['ring'] == 0


def test_silence_is_not_judged_against_a_recordings_noise():
    """a recording never dies away further than its room: ours does, and is no worse for it; one that rings on is"""
    t = np.arange(2 * FS) / FS
    rng = np.random.default_rng(5)
    clean = lambda k: np.r_[np.zeros(500), rng.normal(size=len(t)) * np.exp(-k * t)]
    room = lambda: rng.normal(size=len(t) + 500) * .004
    takes = [clean(14) + room() for _ in range(2)]
    b = background(takes[0])
    assert np.sqrt(np.mean(b**2)) == pytest.approx(.004 / np.sqrt(np.mean(takes[0][500:500 + int(.3 * FS)]**2)), rel=.2)
    plain, told = Target(takes, low=100), Target(takes, low=100, background=b)
    assert told(clean(14)) < .75 * plain(clean(14)) and told(clean(14)) < .6 * told(clean(6))
    assert background(np.r_[1., np.zeros(2 * FS)]) is None and background(clean(.5)) is None   # an empty end; a stroke not over


def test_a_dry_sound_is_heard_in_the_recordings_room():
    """its tail as strong and as long as told, at the pitches it was told; the sound itself as it was"""
    x = np.r_[np.random.default_rng(3).standard_normal(FS // 100), np.zeros(2 * FS)]
    room = ((2000., -15., .8), (8000., -12., .5))
    tail = in_room(x, room) - x
    f = np.fft.rfftfreq(len(x), 1 / FS)

    def band(y, c):
        return np.fft.irfft(np.where((f > c / 1.1) & (f < c * 1.1), np.fft.rfft(y), 0), len(x))
    for hz, db, t60 in room:
        y, dry = band(tail, hz)**2, band(x, hz)**2
        assert abs(10 * np.log10(y.sum() / dry.sum()) - db) < 1.5
        early, late = y[int(.05 * FS):int(.15 * FS)].mean(), y[int(.3 * FS):int(.4 * FS)].mean()
        assert abs(10 * np.log10(early / late) - 60 * .25 / t60) < 3
    assert np.sum(band(tail, 500)**2) < 1e-4 * np.sum(band(x, 500)**2)
    assert in_room(x, ()) is x and np.array_equal(in_room(x, room), x + tail)


def test_other_drums_are_left_out():
    """a tom ringing along with a recorded snare is cut out of both, and what is between the toms' notes is not"""
    t = np.arange(FS) / FS
    tone = lambda f: np.sin(2 * np.pi * f * t)
    inside = slice(FS // 10, -FS // 10)
    rms = lambda x: np.sqrt(np.mean(x[inside]**2))
    assert rms(fits.without(tone(180.), (180.,))) < .02 and rms(fits.without(tone(230.), (180., 286.))) > .69
    assert fits.without(t, ()) is t


def test_some_values_alone(capsys, monkeypatch, tmp_path):
    """`--only` searches for those named and leaves the rest; `--start` begins at another run's"""
    from fit import report
    from fit.__main__ import main
    seen = {}
    monkeypatch.setattr(fits, 'run', lambda fit, *a, start=None, **k: seen.update(ids=[p.id for p in fit.params], start=start))
    monkeypatch.setattr(report, 'write', lambda *a: '')
    (tmp_path / 'values.json').write_text('{"values": {"fB": 222.0}}')
    assert main(['run', 'high-tom', '--only', 'fB,mount', '--start', str(tmp_path / 'values.json')]) == 0
    assert seen['ids'] == ['fB', 'mount.0', 'mount.1', 'mount.2'] and seen['start']['fB'] == 222 and seen['start']['mount.0'] > 0
    assert main(['run', 'high-tom', '--only', 'fB,nothing']) == 2 and 'nothing' in capsys.readouterr().err


def test_some_strokes_alone(capsys):
    """`--strokes` keeps those strokes, every stroke's values and their own"""
    from fit.__main__ import main
    hat = FITS['hihat']
    open_ = fits.only(hat, ['open'])
    assert [s.name for s in open_.strokes] == ['open']
    assert 'pedal:open' in (ids := [p.id for p in open_.params]) and 'stiff' in ids and not any(i.endswith((':closed', ':half', ':foot')) for i in ids)
    assert 'pedal:closed' in [p.id for p in fits.only(hat, ['live-closed']).params]   # what it shares with the one it is like
    assert main(['run', 'hihat', '--strokes', 'open,shut']) == 2 and 'no stroke shut' in capsys.readouterr().err


def test_notes_are_told_apart():
    """a report says which way, and by how much, a cymbal's notes lie off the recording's"""
    t = np.arange(2 * FS) / FS
    ring = lambda cents: np.r_[np.zeros(500), sum(np.sin(2 * np.pi * f * 2**(cents / 1200) * t + f) for f in (430., 570., 970., 1370., 1700., 2600., 3300.)) * np.exp(-2 * t)]
    real, ours, near = notes(ring(160), ring(0), count=4)
    assert all(any(abs(f / g - 1) < .01 for g in (430., 570., 970., 1370., 1700., 2600., 3300.)) for f in real)
    assert [abs(m + 160) <= 20 and c > .9 for _, _, m, c in near] == [True] * 3, near


def test_the_values_not_searched_for_are_held():
    """`--only` with `--start`: a shape found by a run before stays as that run had it, a cymbal's pedal too"""
    hat = FITS['hihat']
    values = {**hat.start(), 'stiff': 1.7, 'mic.0': -.4}
    h = fits.holding(hat, ['heat', 'pedal:open'], values)
    assert [p.id for p in h.params] == ['heat', 'pedal:open']
    physics, controls = h.split({'heat': 3., 'pedal:open': .5}, h.strokes[0])
    assert physics['stiff'] == 1.7 and physics['heat'] == 3 and controls['pedal'] == .5 and h.settings['mic'][0] == -.4


def test_a_cymbal_is_tuned_by_a_tap():
    """its shape and metal alone are searched for, the rest held where it was; a tap rings the same whatever the stretch"""
    hat = FITS['hihat']
    start = hat.start()
    t = fits.tuning(hat, start)
    ids = {p.id for p in t.params}
    assert {'stiff', 'rim', 'mic.0'} <= ids and not ids & {'heat', 'speed', 'pedal:open'} and t.held['heat'] == start['heat']
    j = fits.judge(t, {s.name: [t.play(s, start, 1.4, quick=True)] for s in t.strokes})
    assert isinstance(j, fits.NoteJudge) and [s.velocity for s in t.strokes] == [.3]


def test_a_stroke_plays_on_the_grid_it_names():
    """a live stroke keeps its own grid in a search on a coarser one, and `on` plays any stroke on another"""
    hat = FITS['hihat']
    by = {s.name: s for s in hat.strokes}
    live, open_ = by['live'], by['open']
    assert np.array_equal(hat.play(live, seconds=.1, quick=True), hat.play(live, seconds=.1))
    assert np.array_equal(hat.play(open_, seconds=.1, on=('cpu', 72)), hat.play(live, seconds=.1))
    assert not np.array_equal(hat.play(open_, seconds=.1), hat.play(live, seconds=.1))


def test_loss_is_finite_for_odd_sounds(target):
    for x in (np.r_[1.0, np.zeros(FS)], np.sin(np.arange(FS) * .1), stroke(1)[:3000]):
        assert np.isfinite(target(x)) and set(target.terms(x)) == set(NAMES)
    with pytest.raises(ValueError):
        target(np.zeros(FS))
    with pytest.raises(ValueError):
        cut(np.full(100, np.nan))


def test_loss_agrees_with_a_listener():
    """where the clips are (docs/fitting.md): the open hi-hat's judgements all, and no fewer in all than it had"""
    from fit import verdicts
    if verdicts.missing():
        pytest.skip('the judged clips are not here')
    ok, _, by = verdicts.agreement()
    assert by['open hi-hat'][:2] == (23, 24) and ok >= verdicts.AGREES, by
    assert {w: verdicts.said(w) for w in verdicts.SAID} == verdicts.SAID


# ---- reading files ----

def test_wav_round_trip(tmp_path):
    x = np.sin(np.arange(2000) * .05) * .7
    flac.write_wav(tmp_path / 'x.wav', x)
    y, rate = flac.wav((tmp_path / 'x.wav').read_bytes())
    assert rate == FS and np.abs(y[:, 0] - x).max() < 1e-4


def test_a_silent_recording_is_named(tmp_path, monkeypatch):
    """a library has empty layers too: a fit to one says which, before it starts"""
    monkeypatch.setenv('RESONANT_RECORDINGS', str(tmp_path))
    monkeypatch.setitem(recordings.RECORDINGS, 'nothing', {'path': 'nothing.wav'})
    flac.write_wav(tmp_path / 'nothing.wav', np.zeros(2000))
    with pytest.raises(ValueError, match='nothing: the recording is silent'):
        recordings.load('nothing')


def test_flac():
    """a frame written by hand: 16 samples, a fixed second-order predictor, Rice-coded, then a constant one"""
    x = [0, 3, 5, 6, 9, 14, 13, 10, 4, -5, -9, -9, -4, 2, 6, 7]
    bits = []
    put = lambda v, n: bits.extend((v >> i & 1) for i in range(n - 1, -1, -1))
    frame = lambda: (put(0b11111111111110, 14), put(0, 2), put(6, 4), put(0, 4), put(1, 4), put(0, 3), put(0, 1), put(0, 8), put(15, 8), put(0, 8))
    frame()
    put(0, 1), put(10, 6), put(0, 1)
    put(x[0], 16), put(x[1], 16)
    put(0, 2), put(0, 4), put(2, 4)
    for i in range(2, 16):
        e = x[i] - 2 * x[i - 1] + x[i - 2]
        u = 2 * e if e >= 0 else -2 * e - 1
        put(0, u >> 2), put(1, 1), put(u & 3, 2)
    put(0, 1), put(0, 6), put(0, 1), put(-3 & 0xffff, 16)
    while len(bits) % 8:
        bits.append(0)
    put(0, 16)
    body = np.packbits(np.array(bits, np.uint8)).tobytes()
    info = bytes(10) + (48000 << 44 | 1 << 41 | 15 << 36 | 16).to_bytes(8, 'big') + bytes(16)
    y, rate = flac.flac(b'fLaC' + bytes([128, 0, 0, 34]) + info + body)
    assert rate == 48000 and (y * 32768).tolist() == [[float(v), -3.0] for v in x]
    with pytest.raises(ValueError):
        flac.flac(b'RIFF' + body)


# ---- the engine's physical values ----

@pytest.mark.parametrize('piece', ['kick', 'tom1', 'snare'])   # (the rest: test_physics.py)
def test_physics_given_back_changes_nothing(piece):
    import resonant

    def play(**k):
        s = resonant.Session(rate=FS, backend='cpu', seed=1, threads=1)
        s.add(piece, **k)
        s.strike(piece, .7, at=.01)
        return s.render(.15, stems=True).stems[piece]
    own = {k: v['value'] for k, v in resonant.physics(piece).items()}
    assert np.array_equal(play(), play(physics=own))
    assert not np.array_equal(play(), play(physics={'fB': 1.2 * own['fB']}))
    assert not np.array_equal(play(), play(physics={'speed': .5 * own['speed']}))


def test_physics_in_a_score():
    """in the kit and in a set event, by JSON and by calls; the GPU plays them too"""
    import resonant
    a, b = {'fB': 200.0, 'speed': 6.0}, {'fB': 260.0}
    score = {'kit': {'tom1': {'physics': a}}, 'events': [
        {'t': .02, 'piece': 'tom1', 'gesture': 'strike', 'vel': .8}, {'t': .15, 'piece': 'tom1', 'set': {'physics': b}}]}

    def render(s):
        return s.render(.35, stems=True).stems['tom1']
    x = render(resonant.Session(seed=1).load_score(score))
    s = resonant.Session(seed=1).add('tom1', physics=a)
    s.strike('tom1', .8, at=.02)
    assert not np.array_equal(x, render(s))
    s.set('tom1', at=.15, physics=b)
    assert np.array_equal(x, render(s))
    if resonant.has_gpu:
        x, y = (render(resonant.Session(seed=1, backend=b).load_score({**score, 'events': score['events'][:1]})) for b in ('cpu', 'gpu'))
        assert np.abs(y - x).max() < .02 * np.abs(x).max()


def test_physics_is_checked():
    import resonant
    for bad, says in (({'fB': -1}, 'from 10 to 1000'), ({'zz': 1}, 'no \'zz\''), ({'mount': [1, 2]}, 'list of 3'), (3, 'object')):
        with pytest.raises(ValueError, match=says):
            resonant.Session().add('snare', physics=bad)
    with pytest.raises(ValueError, match='no physics'):
        resonant.physics('drum')
    with pytest.raises(ValueError, match="no setting 'physics'"):
        resonant.Session().add('drum', physics={'a': 1})
