"""The Python module (docs/native.md, step 7), as npm run runtime builds it into build-native/python:

    npm run runtime && uv run pytest test/native/test_python.py

- a score renders to the same bytes as resonant-render's (mix and stems), on the CPU and the GPU, any thread count;
- the Session's methods make the score they say (a session built by hand plays as the score loaded);
- observation: a piece's picture at chosen times, still before its stroke and moving after, as the page draws it.
"""
import json
import subprocess
import sys

import numpy as np
import pytest

import renders as R

PY = R.ROOT / 'build-native' / 'python'
pytestmark = pytest.mark.skipif(not (PY / 'resonant' / '__init__.py').exists(),
                                reason='needs the Python module: uv sync && npm run runtime')
if str(PY) not in sys.path:
    sys.path.insert(0, str(PY))


@pytest.fixture(scope='module')
def resonant():
    import resonant
    return resonant


def native(score, tmp_path, backend=None):
    """{ 'mix': (2, N), piece: (N,) } by resonant-render, float32 as written"""
    (tmp_path / 'stems').mkdir(exist_ok=True)
    (tmp_path / 'score.json').write_text(json.dumps(score), encoding='utf-8')
    cmd = [str(R.EXE), str(tmp_path / 'score.json'), str(tmp_path / 'out.wav'), '--stems', str(tmp_path / 'stems')]
    if backend:
        cmd += ['--backend', backend]
    r = subprocess.run(cmd, capture_output=True, text=True, cwd=R.ROOT)
    if r.returncode == 1 and 'no GPU' in r.stderr:
        pytest.skip('no GPU: ' + r.stderr.strip())
    assert r.returncode == 0, r.stderr
    out = {'mix': R.read_wav(tmp_path / 'out.wav')}
    for f in (tmp_path / 'stems').glob('*.wav'):
        out[f.stem] = R.read_wav(f)[0]
    return out


@pytest.mark.parametrize('name', sorted(R.SCORES))
def test_same_as_the_renderer(resonant, name, tmp_path):
    ref = native(R.SCORES[name], tmp_path)
    for threads in (1, 0):
        r = resonant.Session(threads=threads).load_score(R.SCORES[name]).render(stems=True)
        mix, stems = r.mix, r.stems
        assert r.rate == R.SCORES[name].get('rate', 48000) and r.unders == 0 and r.threads >= 1
        assert mix.dtype == np.float32 and mix.shape == ref['mix'].shape
        assert np.array_equal(mix, ref['mix']), f'{name}: the mix differs from resonant-render\'s ({threads} threads)'
        assert sorted(stems) == sorted(p for p in ref if p != 'mix')
        for p, x in stems.items():
            assert np.array_equal(x, ref[p]), f'{name}: {p} differs from resonant-render\'s'


def test_same_as_the_renderer_gpu(resonant, tmp_path):
    ref = native(R.SCORES['groove'], tmp_path, 'gpu')
    s = resonant.Session(backend='gpu').load_score(R.SCORES['groove'])
    assert s.score()['backend'] == 'gpu'
    mix = s.render().mix
    assert np.array_equal(mix, ref['mix']), 'GPU: the mix differs from resonant-render\'s'
    # again in the same process (its one GPU engine, reused: a second engine crashed Dawn), and another score
    # between: the same bytes
    resonant.Session(backend='gpu').add('ride').strike('ride', at=0.01).render(seconds=0.3)
    assert np.array_equal(s.render().mix, ref['mix']), 'GPU: a later render in the same process differs'


def test_session_makes_the_score(resonant):
    s = (resonant.Session(rate=44100, seed=3).add('drum', shape='star').master(volume=0.7)
         .set('drum', at=0.2, tension=0.8).strike('drum', velocity=0.6, at=0.25, where=[0.1, 0])
         .note('bass', 40, at=0.3).gesture('guitar', 'chord', at=0.4, on=True, frets=[None, 3, 2, 0, 1, 0]))
    assert s.score(seconds=1) == {
        'kit': {'drum': {'shape': 'star'}}, 'master': {'volume': 0.7}, 'seconds': 1, 'rate': 44100, 'seed': 3,
        'backend': 'cpu',
        'events': [
            {'t': 0.2, 'piece': 'drum', 'set': {'tension': 0.8}},
            {'t': 0.25, 'piece': 'drum', 'gesture': 'strike', 'vel': 0.6, 'where': [0.1, 0]},
            {'t': 0.3, 'piece': 'bass', 'gesture': 'note', 'on': True, 'pitch': 40},
            {'t': 0.4, 'piece': 'guitar', 'gesture': 'chord', 'on': True, 'frets': [None, 3, 2, 0, 1, 0]},
        ]}
    # a score loaded keeps its own rate, seed and backend unless the session gives them
    g = resonant.Session().load_score(R.ROOT / 'examples' / 'groove.json')
    assert g.score()['seed'] == R.SCORES['groove'].get('seed', 1)


def test_built_by_hand_plays_as_loaded(resonant):
    score = {'seconds': 1.5, 'kit': {'tom1': {'tension': 0.7}, 'bass': {}},
             'events': [R.hit(0.1, 'tom1', 0.8), R.note(0.2, 'bass', 43), {'t': 0.6, 'piece': 'tom1', 'set': {'tension': 0.4}},
                        R.hit(0.7, 'tom1'), R.note(1.0, 'bass', 43, on=False)]}
    a = resonant.Session().load_score(score).render().mix
    s = (resonant.Session().add('tom1', tension=0.7).add('bass').strike('tom1', velocity=0.8, at=0.1).note('bass', 43, at=0.2)
         .set('tom1', at=0.6, tension=0.4).strike('tom1', at=0.7).note('bass', 43, at=1.0, on=False))
    assert np.array_equal(a, s.render(seconds=1.5).mix)


def test_observe(resonant):
    s = resonant.Session().add('drum').add('guitar').strike('drum', at=0.5).gesture(
        'guitar', 'chord', at=0.5, on=True, frets=[0, 2, 2, 1, 0, 0])
    s.render(seconds=1, observe=[0.25, 0.6, 0.9])
    drum = s.observe('drum')
    assert [o.t for o in drum] == [0.25, 0.6, 0.9] and all(o.piece == 'drum' for o in drum)
    before, after, later = drum
    G = after.u.shape[0]
    assert after.u.shape == (G, G) and after.e.shape == (G, G) and after.u.dtype == np.float32 and G > 8
    assert np.abs(before.u).max() == 0, 'the drum moves before its stroke'
    assert np.abs(after.u).max() > 0 and after.e.max() > 0, 'the drum is still after its stroke'
    assert not np.array_equal(after.u, later.u)
    assert after.engine and after.backend == 'cpu'
    guitar = s.observe('guitar')
    assert len(guitar) == 3 and guitar[1].u is None and len(guitar[1].strings) == 6
    assert any(np.abs(y).max() > 0 for _, y in guitar[1].strings), 'the strings are still after the chord'
    # the same pictures, asked for one piece alone; and the same again (a render is deterministic)
    again = s.observe('drum', at=[0.6])
    assert len(again) == 1 and np.array_equal(again[0].u, after.u)


def test_observe_by_piece_and_end(resonant):
    s = resonant.Session().add('drum').add('tom1').strike('drum', at=0.1).strike('tom1', at=0.1)
    r = s.render(seconds=0.5, observe={'drum': [0.2], 'tom1': [0.3, 9]})
    assert r is s.last and r.stems is None
    assert [(o.piece, o.t) for o in r.observations] == [('drum', 0.2), ('tom1', 0.3), ('tom1', 9.0)]


def test_errors(resonant):
    # a piece or setting the kit doesn't have: where it is named, not at the render
    with pytest.raises(ValueError, match='no piece'):
        resonant.Session().strike('nothing')
    with pytest.raises(ValueError, match='no piece'):
        resonant.Session().add('nothing')
    with pytest.raises(ValueError, match="no setting 'tensoin'"):
        resonant.Session().add('snare', tensoin=0.5)
    with pytest.raises(ValueError, match="no setting 'wash'"):   # the cymbals', not the snare's
        resonant.Session().set('snare', at=0.1, wash=0.5)
    with pytest.raises(ValueError, match='no piece'):
        resonant.Session().load_score({'kit': {'snare': {}}, 'events': [R.hit(0.1, 'snaer')]})
    with pytest.raises(ValueError, match='no setting'):
        resonant.Session().load_score({'kit': {'snare': {'tensoin': 1}}})
    # what any piece takes, and the master's in a set event
    resonant.Session().add('snare', backend='cpu', mic=[0, 0], gridSize={'cpu': 48}).set('snare', at=0.1, vol=0.5, room=0)
    with pytest.raises(ValueError, match='no setting'):   # (the master's in a piece's own settings)
        resonant.Session().add('snare', vol=0.5)
    with pytest.raises(ValueError, match='observe'):
        resonant.Session().add('drum').render(seconds=0.1, observe=[-1])
    with pytest.raises(ValueError, match='observe'):
        resonant.Session().add('drum').render(seconds=0.1, observe={'tom1': [0]})
    with pytest.raises(ValueError):
        resonant.Session(backend='tpu')


def test_catalogue(resonant):
    ids = [p['id'] for p in resonant.pieces()]
    assert {'kick', 'snare', 'hihat', 'drum', 'bass', 'guitar'} <= set(ids)
    insts = {i['id']: i for i in resonant.instruments()}
    assert 'strike' in insts[next(p['instrument'] for p in resonant.pieces() if p['id'] == 'snare')]['gestures']
    assert all({'id', 'kind', 'default', 'min', 'max', 'options'} <= set(c) for i in insts.values() for c in i['controls'])


def test_render_result(resonant):
    s = resonant.Session().add('snare').strike('snare', at=0.05)
    r = s.render(seconds=0.5, stems=True, observe=[0.1], inspect=[0.1])
    assert isinstance(r, resonant.Render) and r.mix.shape == (2, 24000) and r.seconds == 0.5 and r.rate == 48000
    assert list(r.stems) == ['snare'] and r.stems['snare'].shape == (24000,)
    assert [o.t for o in r.observations] == [0.1] and [o.t for o in r.inspections] == [0.1]
    assert s.observe('snare') == r.observations and s.inspect('snare') == r.inspections
    assert s.render(seconds=0.5).stems is None


def test_master_settings(resonant):
    s = resonant.Session().add('snare').master(volume=0.5, room=0.2)
    assert s.master_settings == {'volume': 0.5, 'room': 0.2} and s.score()['master'] == s.master_settings
    g = resonant.Session().load_score({'kit': {'snare': {}}, 'master': {'volume': 0.3}})
    assert g.master_settings == {'volume': 0.3}


def test_write_wav(resonant, tmp_path):
    """the same bytes as the command line's (and so resonant-render's), the mix and a stem, at each depth"""
    r = resonant.Session().add('snare').strike('snare', at=0.01).render(seconds=0.2, stems=True)
    n = r.mix.shape[1]
    resonant.write_wav(tmp_path / 'mix.wav', r.mix, r.rate)
    resonant.write_wav(tmp_path / 'stem.wav', r.stems['snare'], r.rate)
    assert np.array_equal(R.read_wav(tmp_path / 'mix.wav'), r.mix)
    assert np.array_equal(R.read_wav(tmp_path / 'stem.wav')[0], r.stems['snare'])
    for bits in (24, 16):   # PCM (test_cli.py: the command's files, written by write_wav, against resonant-render's)
        resonant.write_wav(tmp_path / 'mix.wav', r.mix, r.rate, bits)
        resonant.write_wav(tmp_path / 'stem.wav', r.stems['snare'], r.rate, bits)
        assert (tmp_path / 'mix.wav').stat().st_size - (tmp_path / 'stem.wav').stat().st_size == n * bits // 8
    with pytest.raises(ValueError, match='bits'):
        resonant.write_wav(tmp_path / 'x.wav', r.mix, r.rate, 8)
    with pytest.raises(ValueError, match='channels'):
        resonant.write_wav(tmp_path / 'x.wav', np.zeros((2, 2, 2)), r.rate)


def test_version_and_types(resonant):
    import re
    toml = (R.ROOT / 'python' / 'pyproject.toml').read_text(encoding='utf-8')
    assert 'dynamic = ["version"]' in toml, 'pyproject.toml reads the version from __init__.py'
    assert re.fullmatch(r'\d+\.\d+\.\d+', resonant.__version__)
    assert (PY / 'resonant' / 'py.typed').exists() and (R.ROOT / 'python' / 'resonant' / 'py.typed').exists()


def test_times_and_copies(resonant):
    s = resonant.Session().add('drum').strike('drum', at=0.1)
    for ask in (s.observe, s.inspect):
        with pytest.raises(ValueError, match='one time or more'):
            ask('drum', at=[])
    with pytest.raises(ValueError, match='observe: tom1 is not in the score'):
        s.observe('tom1', at=[0.1])
    with pytest.raises(ValueError, match='inspect: tom1 is not in the score'):
        s.inspect('tom1', at=[0.1])
    # score() is a copy: changing it leaves the session (and its checks) alone
    sc = s.score()
    sc['kit']['drum']['tensoin'] = 1
    sc['events'].append({'t': 0, 'piece': 'nothing'})
    assert s.kit == {'drum': {}} and len(s.events) == 1


def test_settings_names_from_the_engine(resonant):
    """the names any piece takes, and a set event's master names, are the engine's own (resonant/session.hpp)"""
    from resonant import _resonant
    assert set(_resonant.any_piece_settings) == {'backend', 'mic', 'gridSize', 'simRate'}
    assert set(_resonant.master_settings) == {'vol', 'room'}
    assert not hasattr(_resonant, 'hardware_threads')
