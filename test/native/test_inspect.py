"""Finer observation (docs/native.md, step 10): a piece's own state at any sample (every cell, the modes' amplitudes,
an assembly's arrays), taken on a copy of its sim run up to that sample from the start of its batch:

    npm run runtime && uv run pytest test/native/test_inspect.py

What makes it right: the sound is the same with it as without; on the snare and the shaped drum (one grid step a
sample) each state's displacement is the next one's step before, to the bit, across the sims' batches; a cymbal's
modes follow their per-sample recurrence from one state to the next; a stroke due inside a batch shows at its sample.
"""
import sys

import numpy as np
import pytest

import renders as R

PY = R.ROOT / 'build-native' / 'python'
pytestmark = pytest.mark.skipif(not (PY / 'resonant' / '__init__.py').exists(), reason='needs the Python module: npm run runtime')
if str(PY) not in sys.path:
    sys.path.insert(0, str(PY))
RATE = 48000


def samples(t0, n):
    return [t0 + i / RATE for i in range(n)]


@pytest.mark.parametrize('threads', [1, 0])
def test_the_sound_is_the_same(threads):
    """the groove with every piece's state taken at many times (some a sample apart): the same bytes, mix and stems;
    each taken at its time"""
    import resonant
    score = dict(R.SCORES['groove'], seconds=3)
    s = resonant.Session(threads=threads).load_score(score)
    ra = s.render(stems=True)
    a, astems = ra.mix, ra.stems
    times = samples(0.5, 40) + [0.0, 1.0, 1.7, 2.999]
    rb = s.render(stems=True, inspect=times)
    b, bstems = rb.mix, rb.stems
    assert np.array_equal(a, b)
    assert all(np.array_equal(astems[p], bstems[p]) for p in astems)
    ins = s.last.inspections
    assert len(ins) == len(times) * len(score['kit'])
    assert [o.t for o in ins] == sorted(o.t for o in ins)
    for o in ins:
        assert abs(o.taken - o.t) * o.fs < 0.51, (o.piece, o.t, o.taken)


@pytest.mark.parametrize('piece', ['snare', 'drum'])
def test_every_sample_on_the_grid(piece):
    """one grid step a sample: the displacement at each sample is the next sample's step before, exactly, over
    400 samples (three of the sim's batches and more: states taken on copies and at the batches' starts)"""
    import resonant
    s = resonant.Session().add(piece).strike(piece, at=0.0)
    s.render(seconds=0.05, inspect=samples(0.02, 400))
    ins = s.last.inspections
    assert len(ins) == 400 and {o.engine for o in ins} == {'grid'}
    assert [o.sample for o in ins] == list(range(ins[0].sample, ins[0].sample + 400))
    for k, (a, b) in enumerate(zip(ins, ins[1:])):
        assert np.array_equal(a.u, b.up), f'{piece}: sample {a.sample}: its displacement is not the next one\'s step before'
    assert np.abs(ins[0].u).max() > 0 and np.abs(ins[0].e).max() > 0
    assert ins[0].u.shape == (ins[0].u.shape[0],) * 2


@pytest.mark.parametrize('piece', ['crash', 'ride'])
def test_every_sample_on_the_modes(piece):
    """a cymbal ringing on its modes: each mode's per-sample recurrence, fitted over the states (least squares: three
    in a row are too few for a 50 Hz mode in float32), predicts every next state (to float rounding); its angle is the mode's frequency as reported"""
    import resonant
    s = resonant.Session().add(piece).strike(piece, at=0.0, velocity=0.3)
    s.render(seconds=1.02, inspect=samples(1.0, 400))
    ins = s.last.inspections
    assert {o.engine for o in ins} == {'modal'}
    X = np.array([o.x for o in ins], dtype=np.float64)
    Y = np.array([o.y for o in ins], dtype=np.float64)
    M = X.shape[1]
    assert M == len(ins[0].freqs) > 100
    A = np.zeros((M, 2, 2))
    for m in range(M):
        S = np.stack([X[:-1, m], Y[:-1, m]], -1)
        if np.abs(S).max() > 1e-15:
            A[m] = np.linalg.lstsq(S / np.abs(S).max(), np.stack([X[1:, m], Y[1:, m]], -1) / np.abs(S).max(), rcond=None)[0].T
    P = np.einsum('mij,smj->smi', A, np.stack([X[:-1], Y[:-1]], -1))[:, :, 0]
    err = np.linalg.norm(P - X[1:], axis=1) / np.linalg.norm(X[1:], axis=1)
    assert err[2:].max() < 1e-4, f'{piece}: a state off its modes\' recurrence by {err[2:].max():.2e} at {2 + err[2:].argmax()}'
    f = np.abs(np.angle(np.linalg.eigvals(A)[:, 0])) * RATE / (2 * np.pi)
    loud = np.abs(X).max(0) > 1e-3 * np.abs(X).max()
    # (a bank's recurrence is kept in float32, which moves the lowest modes by up to 2%: the ride's 39 Hz and its 55 Hz
    # pair by about half a hertz)
    off = np.abs(f - ins[0].freqs) / ins[0].freqs / np.where(ins[0].freqs < 60, 0.025, 0.01)
    assert off[loud].max() < 1, off[loud].max()


def test_on_the_grid_the_modes_too():
    """a cymbal on its grid: the grid's motion projected on its modes"""
    import resonant
    s = resonant.Session().add('crash').strike('crash', at=0.0)
    s.render(seconds=0.05, inspect=[0.02])
    o = s.last.inspections[0]
    assert o.engine == 'grid' and o.x is not None and np.abs(o.x).max() > 0 and o.up is not None


def test_a_stroke_inside_a_batch():
    """the kick and a tom: a stroke due at a sample inside the sim's batch shows in the state from that sample (the
    beater leaves its rest); the bass: its string moves from its note on"""
    import resonant
    for piece in ['kick', 'tom1']:
        t0 = 0.1 + 37 / RATE
        s = resonant.Session().add(piece).strike(piece, at=t0)
        s.render(seconds=0.15, inspect=samples(0.1, 300))
        ins = s.last.inspections
        pos = np.array([o.values['beater.position'] for o in ins])
        moved = int(np.argmax(np.abs(pos - pos[0]) > 1e-9))
        assert moved > 0 and abs(ins[moved].taken - t0) * RATE <= 2, (piece, moved, ins[moved].taken, t0)
        assert 'q' in ins[-1].arrays and np.abs(ins[-1].arrays['q']).max() > 0
        assert ins[-1].u is not None
    s = resonant.Session().add('bass').note('bass', 40, at=0.1 + 37 / RATE, velocity=0.9)
    s.render(seconds=0.15, inspect=[0.1, 0.12])
    before, after = s.last.inspections
    assert len(after.strings) == 4 and max(np.abs(y).max() for y in after.strings) > 0
    assert max(np.abs(y).max() for y in before.strings) == 0


def test_while_stepping():
    """a running render's states, asked for at or past its horizon: those a whole render takes, to the bit"""
    import resonant
    score = dict(R.SCORES['more'], seconds=2)
    s = resonant.Session().load_score(score)
    times = [0.7, 1.21, 1.5 + 3 / RATE]
    s.render(inspect=times)
    whole = s.last.inspections
    got = []
    with s.start() as run:
        run.render(0.5)
        t = [x for x in times if x >= run.horizon]
        assert t == times
        run.watch(times, states=True)
        for _ in range(4):
            run.render(0.4)
        got = run.inspections
    assert [(o.piece, o.t) for o in got] == [(o.piece, o.t) for o in whole]
    for a, b in zip(got, whole):
        assert a.engine == b.engine and a.sample == b.sample
        for k in ('u', 'up', 'e', 'x', 'y'):
            assert (getattr(a, k) is None) == (getattr(b, k) is None) and (getattr(a, k) is None or np.array_equal(getattr(a, k), getattr(b, k))), (a.piece, a.t, k)
        assert a.arrays.keys() == b.arrays.keys() and all(np.array_equal(a.arrays[k], b.arrays[k]) for k in a.arrays)


def test_asleep_and_errors():
    import resonant
    s = resonant.Session().add('snare').strike('snare', at=0.0)
    s.render(seconds=3, inspect=[2.5])
    (o,) = s.last.inspections
    assert o.engine == 'asleep' and o.u is not None
    with pytest.raises(ValueError, match='not in the score'):
        s.render(seconds=1, inspect={'kick': [0.5]})
    with pytest.raises(ValueError, match='0 or more'):
        s.render(seconds=1, inspect=[-1])
    if resonant.has_gpu:
        g = resonant.Session(backend='gpu').add('snare')
        try:
            with pytest.raises(ValueError, match='CPU'):
                g.render(seconds=0.5, inspect=[0.1])
        except RuntimeError as e:   # no adapter
            assert 'no GPU' in str(e)
