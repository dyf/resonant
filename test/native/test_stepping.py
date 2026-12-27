"""Stepping a render from Python (docs/native.md, step 10): Session.start() plays the score a stretch at a time, with
events put in on the way. An event at or past the run's horizon plays as it would have in the score from the start,
so on the CPU the steps join into a whole render's bytes:

    npm run runtime && uv run pytest test/native/test_stepping.py
"""
import sys

import numpy as np
import pytest

import renders as R
from together import cores

PY = R.ROOT / 'build-native' / 'python'
pytestmark = [pytest.mark.side_by_side, pytest.mark.skipif(not (PY / 'resonant' / '__init__.py').exists(), reason='needs the Python module: npm run runtime')]
if str(PY) not in sys.path:
    sys.path.insert(0, str(PY))
RATE = 48000


def stepped(resonant, score, sizes, cut=1.0, backend=None, threads=0):
    """the score with its events from `cut` on added while stepping (each before the horizon passes it), in steps
    of these sizes (samples, in turn): (mix, stems), as long as the whole render's"""
    first = [e for e in score['events'] if e['t'] < cut]
    later = sorted((e for e in score['events'] if e['t'] >= cut), key=lambda e: e['t'])
    s = resonant.Session(backend=backend, threads=threads).load_score(dict(score, events=first))
    total = round(score['seconds'] * RATE)
    out, stems, i, k = [], {}, 0, 0
    with s.start(stems=True) as run:
        while sum(x.shape[1] for x in out) < total:
            L = sizes[k % len(sizes)]
            k += 1
            while i < len(later) and later[i]['t'] < run.now + L / RATE + 0.04:
                e = dict(later[i])
                t, piece = e.pop('t'), e.pop('piece')
                assert t >= run.horizon
                if 'set' in e:
                    run.set(piece, at=t, **e['set'])
                else:
                    run.gesture(piece, e.pop('gesture'), at=t, **e)
                i += 1
            r = run.render(samples=L)
            mix, st = r.mix, r.stems
            assert mix.shape == (2, (L + 127) // 128 * 128)
            out.append(mix)
            for p, x in st.items():
                stems.setdefault(p, []).append(x)
    return np.concatenate(out, axis=1)[:, :total], {p: np.concatenate(x)[:total] for p, x in stems.items()}


@pytest.mark.parametrize('sizes', [[1000, 4567, 128, 30000], [48000], [128]], ids=['uneven', 'seconds', 'blocks'])
@pytest.mark.parametrize('name', sorted(R.SCORES))
def test_steps_join_into_the_whole(name, sizes):
    """the groove (every drum, the bass) and the other score (settings changed on the way, the guitar): the same
    bytes in the mix and every stem, the events from 1 s on added while stepping"""
    import resonant
    w = R.whole(name, 3)
    whole, wstems = w.mix, w.stems
    with cores(0):
        mix, stems = stepped(resonant, dict(R.SCORES[name], seconds=3), sizes)
    assert mix.shape == whole.shape
    assert np.array_equal(mix, whole), f'{name}: the mix differs from {np.flatnonzero((mix != whole).any(0))[0]}'
    assert sorted(stems) == sorted(wstems)
    for p in wstems:
        assert np.array_equal(stems[p], wstems[p]), f'{name}: {p} differs'


def test_now_and_the_horizon():
    """an event before the horizon still plays at its time; one in the past is refused; no time is now"""
    import resonant
    s = resonant.Session().add('snare')
    with s.start() as run:
        assert run.now == 0 and 0 < run.horizon - run.now <= (1024 + 512) / RATE
        quiet = run.render(0.1).mix
        assert np.abs(quiet).max() < 1e-3   # (an unstruck snare settles at about 1e-4)
        t = run.now + 0.005   # before the horizon
        assert t < run.horizon
        run.strike('snare', at=t)
        x = run.render(0.1).mix
        # at its time: a stroke scheduled by its time plays as in a whole render, even before the horizon
        whole = resonant.Session().add('snare').strike('snare', at=t).render(seconds=(quiet.shape[1] + x.shape[1]) / RATE).mix
        assert np.array_equal(np.concatenate([quiet, x], axis=1), whole)
        with pytest.raises(ValueError, match='in the past'):
            run.strike('snare', at=run.now - 0.01)
        with pytest.raises(ValueError, match='no piece kick'):
            run.strike('kick')
        run.strike('snare')   # now
        y = run.render(0.05).mix
        assert np.abs(y[:, :512]).max() > 1e-2
    with pytest.raises(RuntimeError, match='closed'):
        run.render(0.1)


def test_look_and_change():
    """render a while, look, change, go on: the snare's picture moves after a stroke; a new tension changes its
    pitch from then on; watched times come back as the render passes them"""
    import resonant
    s = resonant.Session().add('snare').strike('snare', at=0.0)
    with s.start() as run:
        run.watch([0.1, 0.3])
        run.render(0.2)
        o = run.observe('snare')
        assert o.engine and o.u is not None and np.abs(o.u).max() > 0
        assert [ob.t for ob in run.observations] == [0.1]
        run.set('snare', tension=0.95, at=run.horizon)
        run.strike('snare', at=run.horizon + 0.01)
        r = run.render(0.2)
        assert [ob.t for ob in run.observations] == [0.1, 0.3]
        assert isinstance(r, resonant.Render) and [ob.t for ob in r.observations] == [0.3] and r.stems is None
        with pytest.raises(ValueError, match='no piece'):
            run.strike('snaer')
        with pytest.raises(ValueError, match='no setting'):
            run.set('snare', tensoin=0.5)


@pytest.mark.alone
def test_gpu():
    """on the GPU stepping plays too, within the GPU references' tolerance of a whole render (test_gpu.py); one
    run at a time holds the GPU"""
    import resonant
    import kernels as K
    if not resonant.has_gpu:
        pytest.skip('a build without the GPU')
    score = dict(R.SCORES['groove'], seconds=3)
    try:
        whole = resonant.Session(backend='gpu').load_score(score).render().mix
    except RuntimeError as e:
        if 'no GPU' in str(e):
            pytest.skip('no GPU')
        raise
    mix, _ = stepped(resonant, score, [1000, 4567, 128, 30000], backend='gpu')
    e = K.band_error(whole.mean(0).astype(np.float64), mix.mean(0).astype(np.float64))
    assert e['spectrum'] < 0.5 and e['envelope'] < 0.6, e
    with resonant.Session(backend='gpu').load_score(score).start() as run:
        with pytest.raises(RuntimeError, match='in use'):
            resonant.Session(backend='gpu').load_score(score).start()
        run.render(0.1)
    resonant.Session(backend='gpu').load_score(score).start().close()   # free again
