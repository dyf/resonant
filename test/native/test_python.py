"""The Python module, as npm run runtime builds it into build-native/python:

    npm run runtime && uv run pytest test/native/test_python.py

- a score renders to the same bytes as resonant-render's (mix and stems), on the CPU and the GPU, any thread count;
- the Session's methods make the score they say (a session built by hand plays as the score loaded);
- a caller whose thread flushes subnormal floats to zero gets those bytes too, and keeps its mode;
- observation: a piece's picture at chosen times, still before its stroke and moving after, as the page draws it.
"""
import importlib
import json
import re
import subprocess

import numpy as np
import pytest

import kernels as K
import renders as R
from together import rendered

PY = R.ROOT / 'build-native' / 'python'
pytestmark = [pytest.mark.side_by_side, pytest.mark.skipif(not (PY / 'resonant' / '__init__.py').exists(),
                                reason='needs the Python module: uv sync && npm run runtime')]


resonant = importlib.import_module('resonant') if (PY / 'resonant' / '__init__.py').exists() else None


def native(score, tmp_path, backend=None):
    """{ 'mix': (2, N), piece: (N,) } by resonant-render, float32 as written"""
    if not backend:
        return {p: x if p == 'mix' else x[0] for p, x in ((p, R.wav(b)) for p, b in R.files(score)[0].items())}
    (tmp_path / 'stems').mkdir(exist_ok=True)
    (tmp_path / 'score.json').write_text(json.dumps(score), encoding='utf-8')
    cmd = [str(R.EXE), str(tmp_path / 'score.json'), str(tmp_path / 'out.wav'), '--stems', str(tmp_path / 'stems'), '--backend', backend]
    r = subprocess.run(cmd, capture_output=True, text=True, cwd=R.ROOT)
    if r.returncode == 1 and 'no GPU' in r.stderr:
        pytest.skip('no GPU: ' + r.stderr.strip())
    assert r.returncode == 0, r.stderr
    out = {'mix': R.read_wav(tmp_path / 'out.wav')}
    for f in (tmp_path / 'stems').glob('*.wav'):
        out[f.stem] = R.read_wav(f)[0]
    return out


@pytest.mark.parametrize('name', sorted(R.SCORES))
def test_same_as_the_renderer(name, tmp_path):
    score = dict(R.SCORES[name], seconds=3)
    ref = native(score, tmp_path)
    for threads in (1, 0):
        r = rendered(resonant.Session(threads=threads).load_score(score), stems=True)
        mix, stems = r.mix, r.stems
        assert r.rate == R.SCORES[name].get('rate', 48000) and r.unders == 0 and r.threads >= 1
        assert mix.dtype == np.float32 and mix.shape == ref['mix'].shape
        assert np.array_equal(mix, ref['mix']), f'{name}: the mix differs from resonant-render\'s ({threads} threads)'
        assert sorted(stems) == sorted(p for p in ref if p != 'mix')
        for p, x in stems.items():
            assert np.array_equal(x, ref[p]), f'{name}: {p} differs from resonant-render\'s'


@pytest.mark.alone
def test_same_as_the_renderer_gpu(tmp_path):
    ref = native(R.SCORES['groove'], tmp_path, 'gpu')
    s = resonant.Session(backend='gpu').load_score(R.SCORES['groove'])
    assert s.score()['backend'] == 'gpu'
    mix = s.render().mix
    assert np.array_equal(mix, ref['mix']), 'GPU: the mix differs from resonant-render\'s'
    # again in the same process (its one GPU engine, reused: a second engine crashed Dawn), and another score
    # between: the same bytes
    resonant.Session(backend='gpu').add('ride').strike('ride', at=0.01).render(seconds=0.3)
    assert np.array_equal(s.render().mix, ref['mix']), 'GPU: a later render in the same process differs'


def test_session_makes_the_score():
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


def test_built_by_hand_plays_as_loaded():
    score = {'seconds': 1.5, 'kit': {'tom1': {'tension': 0.7}, 'bass': {}},
             'events': [R.hit(0.1, 'tom1', 0.8), R.note(0.2, 'bass', 43), {'t': 0.6, 'piece': 'tom1', 'set': {'tension': 0.4}},
                        R.hit(0.7, 'tom1'), R.note(1.0, 'bass', 43, on=False)]}
    a = resonant.Session().load_score(score).render().mix
    s = (resonant.Session().add('tom1', tension=0.7).add('bass').strike('tom1', velocity=0.8, at=0.1).note('bass', 43, at=0.2)
         .set('tom1', at=0.6, tension=0.4).strike('tom1', at=0.7).note('bass', 43, at=1.0, on=False))
    assert np.array_equal(a, s.render(seconds=1.5).mix)


def test_observe():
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


def test_observe_by_piece_and_end():
    s = resonant.Session().add('drum').add('tom1').strike('drum', at=0.1).strike('tom1', at=0.1)
    r = s.render(seconds=0.5, observe={'drum': [0.2], 'tom1': [0.3, 9]})
    assert r is s.last and r.stems is None
    assert [(o.piece, o.t) for o in r.observations] == [('drum', 0.2), ('tom1', 0.3), ('tom1', 9.0)]


def test_errors():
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
    resonant.Session().add('snare', backend='cpu', mic=[0, 0], gridSize={'cpu': 48}).set('snare', at=0.1, vol=0.5)
    with pytest.raises(ValueError, match='no setting'):   # (the master's in a piece's own settings)
        resonant.Session().add('snare', vol=0.5)
    with pytest.raises(ValueError, match='observe'):
        resonant.Session().add('drum').render(seconds=0.1, observe=[-1])
    with pytest.raises(ValueError, match='observe'):
        resonant.Session().add('drum').render(seconds=0.1, observe={'tom1': [0]})
    with pytest.raises(ValueError):
        resonant.Session(backend='tpu')


def test_catalogue():
    ids = [p['id'] for p in resonant.pieces()]
    assert {'kick', 'snare', 'hihat', 'drum', 'bass', 'guitar'} <= set(ids)
    insts = {i['id']: i for i in resonant.instruments()}
    assert 'strike' in insts[next(p['instrument'] for p in resonant.pieces() if p['id'] == 'snare')]['gestures']
    assert all({'id', 'kind', 'default', 'min', 'max', 'options'} <= set(c) for i in insts.values() for c in i['controls'])


def test_render_result():
    s = resonant.Session().add('snare').strike('snare', at=0.05)
    r = s.render(seconds=0.5, stems=True, observe=[0.1], inspect=[0.1])
    assert isinstance(r, resonant.Render) and r.mix.shape == (2, 24000) and r.seconds == 0.5 and r.rate == 48000
    assert list(r.stems) == ['snare'] and r.stems['snare'].shape == (24000,)
    assert [o.t for o in r.observations] == [0.1] and [o.t for o in r.inspections] == [0.1]
    assert s.observe('snare') == r.observations and s.inspect('snare') == r.inspections
    assert s.render(seconds=0.5).stems is None


def test_room():
    """The room is heard in the mix, and not in the stems; it goes through a score and the notation; none is none."""
    def session():
        return resonant.Session(rate=48000, seed=2).add('tom1').strike('tom1', at=0.1)

    dry = session().render(seconds=1, stems=True)
    s = session().room(length=20, width=12, walls='brick').room(height=8)
    assert s.room_settings == {'length': 20, 'width': 12, 'walls': 'brick', 'height': 8}
    wet = s.render(seconds=1, stems=True)
    assert np.array_equal(wet.stems['tom1'], dry.stems['tom1']) and not np.array_equal(wet.mix, dry.mix)
    late = slice(int(0.8 * 48000), None)
    assert np.sqrt(np.mean(wet.mix[:, late] ** 2)) > 1.5 * np.sqrt(np.mean(dry.mix[:, late] ** 2)), 'no echoes'
    assert np.array_equal(resonant.Session().load_score(s.score()).render(seconds=1).mix, wet.mix)
    assert np.array_equal(session().room().render(seconds=1).mix, session().room(length=6, width=5, height=2.7, distance=1, walls='plaster', floor='wood', ceiling='acoustic').render(seconds=1).mix)
    for none in ({}, {'room': None}):
        assert resonant.Session().load_score({'kit': {'tom1': {}}, **none}).room_settings is None
    with pytest.raises(ValueError, match="the room's height is 90"):
        s.room(height=90)
    assert s.room_settings['height'] == 8
    threads = [resonant.Session(threads=n).load_score(s.score()).render(seconds=1).mix for n in (1, 4)]
    assert np.array_equal(*threads)


def test_room_in_the_notation():
    text = 'resonant 1\nset room length=12 walls=brick\nbar 4/4 120\nkick X | . | X | .\n'
    s = resonant.Session().load_score(text)
    assert s.room_settings == {'length': 12, 'walls': 'brick'} and list(s.kit) == ['kick']
    assert 'set room length=12 walls=brick' in resonant.write_notation(s.score(), tempo=120)
    assert 'set room length=6\n' in resonant.write_notation({**s.score(), 'room': {}}, tempo=120)
    with pytest.raises(ValueError, match='the room is set before the first bar'):
        resonant.Session().load_score(text + 'set room length=5\nbar\nkick X\n')
    with pytest.raises(ValueError, match="the room's floor can't be"):
        resonant.Session().load_score(text.replace('walls', 'floor').replace('brick', 'lava'))


def test_master_settings():
    s = resonant.Session().add('snare').master(volume=0.5)
    assert s.master_settings == {'volume': 0.5} and s.score()['master'] == s.master_settings
    g = resonant.Session().load_score({'kit': {'snare': {}}, 'master': {'volume': 0.3}})
    assert g.master_settings == {'volume': 0.3}


def test_write_wav(tmp_path):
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


def test_version_and_types():
    toml = (R.ROOT / 'python' / 'pyproject.toml').read_text(encoding='utf-8')
    assert 'dynamic = ["version"]' in toml, 'pyproject.toml reads the version from __init__.py'
    assert re.fullmatch(r'\d+\.\d+\.\d+', resonant.__version__)
    assert (PY / 'resonant' / 'py.typed').exists() and (R.ROOT / 'python' / 'resonant' / 'py.typed').exists()


def test_times_and_copies():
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


def ev(piece, gesture='strike', **more):
    return {'t': 0.5, 'piece': piece, 'gesture': gesture, **more}


# scores with one mistake, and what the error says: what is wrong, and what would be right
MISTAKES = [
    ({'events': [ev('snaer')]}, r"event 1 \(at 0.5 s\): no piece 'snaer' in the kit: its pieces are kick, snare"),
    ({'events': [ev('kick'), ev('snare', 'smack')]}, r"event 2 .*snare has no gesture 'smack': it takes strike, press"),
    ({'events': [ev('snare', 'note', on=True, pitch=40)]}, "snare has no gesture 'note'"),
    ({'events': [ev('bass')]}, "bass has no gesture 'strike': it takes note, chord, bend"),
    ({'events': [ev('snare', velocty=0.1)]}, "snare strike has no field 'velocty': it takes vel, where, u"),
    ({'events': [ev('snare', vel=100)]}, 'vel is 100: it goes from 0 to 1'),
    ({'events': [ev('snare', vel='hard')]}, 'vel must be a number from 0 to 1, not "hard"'),
    ({'events': [ev('snare', where=0.5)]}, r'where must be \[x, y\]'),
    ({'events': [ev('snare', 'press', u=[0, 0])]}, 'needs on'),
    ({'events': [ev('hihat', 'pedal')]}, 'needs value'),
    ({'events': [ev('hihat', 'foot', down=1)]}, 'down must be true or false'),
    ({'events': [ev('bass', 'note', on=True, pitch=100)]}, "pitch is 100: the bass's notes go from 28 to 63"),
    ({'events': [ev('guitar', 'note', on=True, pitch=39)]}, "the guitar's notes go from 40 to 86"),
    ({'events': [ev('bass', 'note', on=True)]}, 'needs pitch'),
    ({'events': [ev('bass', 'note', pitch=40)]}, 'needs on'),
    ({'events': [ev('bass', 'note', on=True, s=4, fret=1)]}, 's is 4: it goes from 0 to 3'),
    ({'events': [ev('bass', 'note', on=True, s=1, fret=21)]}, 'fret is 21: it goes from 0 to 20'),
    ({'events': [ev('guitar', 'chord', frets=[0, 2, 2, 1, 0, 0])]}, 'needs on'),
    ({'events': [ev('guitar', 'chord', on=True)]}, 'needs frets'),
    ({'events': [ev('guitar', 'chord', on=True, frets=[0, 2, 2])]}, 'frets must be a list of 6'),
    ({'events': [ev('guitar', 'bend')]}, 'needs semis or vib'),
    ({'events': [{'t': 1, 'piece': 'snare'}]}, 'needs a gesture'),
    ({'events': [{'t': 1, 'gesture': 'strike'}]}, 'needs a piece'),
    ({'events': [{'t': -1, 'piece': 'snare', 'gesture': 'strike'}]}, 'it goes from 0 to 86400'),
    ({'events': [{'t': 1, 'piece': 'snare', 'set': {'tension': 50}}]}, 'tension is 50: it goes from 0 to 1'),
    ({'events': [{'t': 1, 'piece': 'snare', 'set': {'tension': 0.5}, 'vel': 1}]}, "a set event has no field 'vel'"),
    ({'events': {'t': 1}}, 'events must be a list'),
    ({'kit': {'snare': {'tension': 'tight'}}}, 'tension must be a number from 0 to 1, not "tight"'),
    ({'kit': {'drum': {'shape': 'triangle'}}}, "shape can't be \"triangle\": it is one of 'round', 'square', 'star', 'heart'"),
    ({'kit': {'tom1': {'size': 11}}}, "size can't be 11: it is one of 10, 12, 14, 16"),
    ({'kit': {'crash': {'size': 30}}}, 'size is 30: it goes from 14 to 22'),
    ({'kit': {'hihat': {'foot': True}}}, 'foot is a gesture, not a setting'),
    ({'kit': {'snare': {'backend': 'tpu'}}}, "backend is 'cpu' or 'gpu'"),
    ({'kit': ['snare']}, 'kit must be an object'),
    ({'master': {'vol': 0.5}}, "the master has no setting 'vol': it has volume"),
    ({'master': {'room': 0.2}}, "the master has no setting 'room': it has volume"),
    ({'master': {'volume': 6}}, 'volume is 6: it goes from 0 to 1'),
    ({'room': {'size': 3}}, "the room has no setting 'size': it has length, width, height, distance, walls, floor and ceiling"),
    ({'room': {'length': 1}}, "the room's length is 1: it goes from 2 to 60"),
    ({'room': {'walls': 'cheese'}}, "the room's walls can't be .*: it is one of concrete, brick, plaster"),
    ({'room': 'big'}, 'room must be an object'),
    ({'bpm': 120}, "a score has no field 'bpm'"),
    ({'rate': 0}, 'rate is 0'),
    ({'seed': .5}, 'seed must be a whole number'),
    ({'tempo': 100, 'events': [ev('kick')]}, "no field 'tempo': music in beats is written in the notation"),
    ({'patterns': {'kick': 'x---'}}, "no field 'patterns': music in beats is written in the notation"),
    ({'master': 1}, 'master must be an object'),
    ({'kit': {'snare': 1}}, 'its settings must be an object'),
    ({'kit': {'snare': {'mic': [1]}}}, r'mic must be \[x, y\]'),
    ({'kit': {'snare': {'gridSize': 48}}}, 'gridSize must be an object such as'),
    ({'events': [1]}, 'event 1: an event must be an object'),
    ({'events': [{'t': 1, 'piece': 'snare', 'set': 1}]}, 'event 1 .*set must be an object'),
]


@pytest.mark.parametrize('score, why', MISTAKES, ids=[w[:40] for _, w in MISTAKES])
def test_mistakes(score, why, tmp_path):
    """a mistake in a score is an error, not silence: in Python where the score is loaded, and from resonant-render"""
    with pytest.raises(ValueError, match=why):
        resonant.Session().load_score(score)
    s = resonant.Session().add('snare')
    for e in score.get('events') or []:   # an open run checks the events put in it, too
        if isinstance(e, dict) and e.get('piece') == 'snare' and e['t'] >= 0 and 'event ' not in why:
            with s.start() as run, pytest.raises(ValueError, match=why):
                run._add({k: v for k, v in e.items() if k != 't'}, e['t'])
    (tmp_path / 'bad.json').write_text(json.dumps(score), encoding='utf-8')
    r = R.run(R.EXE, tmp_path / 'bad.json', tmp_path / 'out.wav')
    assert r.returncode == 1 and re.search(why, r.stderr), r.stderr
    assert not (tmp_path / 'out.wav').exists()


def test_mistakes_where_they_are_made():
    s = resonant.Session().add('snare')
    for make, why in [(lambda: s.strike('snare', velocty=0.1), 'velocty'), (lambda: s.strike('snare', velocity=2), 'vel is 2'),
                      (lambda: s.strike('bass'), 'no gesture'), (lambda: s.note('bass', 100), 'pitch is 100'),
                      (lambda: s.gesture('snare', 'smack'), 'smack'), (lambda: s.set('snare', tension=50), 'tension is 50'),
                      (lambda: s.add('snare', tension=50), 'tension is 50'), (lambda: s.master(volume=60), 'volume is 60')]:
        with pytest.raises(ValueError, match=why):
            make()
    assert s.events == [] and s.kit == {'snare': {}} and s.master_settings == {}, 'a refused change left something'


def test_strike_without_vel():
    """vel is 1 unless given, for a stroke at an exact spot (u) too: it rendered as NaN"""
    mixes = [resonant.Session().load_score({'events': [ev('snare', u=[0.3, 0], **v)]}).render(seconds=0.7).mix
             for v in ({}, {'vel': 1})]
    assert np.isfinite(mixes[0]).all() and np.array_equal(*mixes)


def test_off_the_instrument():
    """a stroke or a finger that misses, for the shape the drum has then; the rim itself still plays"""
    def play(piece, **e):
        s = resonant.Session().add(piece)
        s.gesture(piece, at=0.05, **e)
        return np.abs(s.render(seconds=0.2).mix).max()
    for piece in ('snare', 'kick', 'tom1', 'ride'):
        for spot in ('where', 'u'):
            with pytest.raises(ValueError, match=rf'strike at 0.05 s lands off the {piece}: \[9, 9\]'):
                play(piece, gesture='strike', **{spot: [9, 9]})
            assert play(piece, gesture='strike', **{spot: [0.95, 0]}) > 1e-3
    with pytest.raises(ValueError, match='press at 0.05 s lands off'):
        play('snare', gesture='press', on=True, u=[2, 0])
    # between a star's points: off the star, on the round drum it was
    between = [0, 0.75]
    s = resonant.Session().add('drum').strike('drum', at=0.05, where=between)
    s.render(seconds=0.1)
    s.set('drum', at=0.1, shape='star').strike('drum', at=0.2, where=between)
    with pytest.raises(ValueError, match='at 0.2 s lands off the drum'):
        s.render(seconds=0.3)


def test_whatever_the_callers_float_mode(tmp_path):
    """the engine computes in its own mode (runtime/include/resonant/floatmode.hpp) and gives the thread's back"""
    lib = K.load()
    lib.kernels_flush_tiny()   # this thread flushes subnormals to zero from here on
    tiny = np.full(4, 1e-39, np.float32)
    flushes = bool((tiny * np.float32(0.5) == 0).all())
    score = dict(R.SCORES['groove'], seconds=3)
    ref = native(score, tmp_path)
    for threads in (1, 4):
        r = rendered(resonant.Session(threads=threads).load_score(score), stems=True)
        for p, x in r.stems.items():
            assert np.array_equal(x, ref[p]), f'{p}: not resonant-render\'s bytes ({threads} threads)'
    assert bool((tiny * np.float32(0.5) == 0).all()) == flushes
