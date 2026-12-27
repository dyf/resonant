"""How far one score is from another (python/resonant/compare.py): known mistakes, each with the distance it should give.

    npm run runtime && uv run pytest test/native/test_compare.py
"""
import itertools
import json
import os
import random
import subprocess
import sys
import time

import numpy as np
import pytest

import renders as R
from together import cores

PY = R.ROOT / 'build-native' / 'python'
pytestmark = [pytest.mark.side_by_side, pytest.mark.skipif(not (PY / 'resonant' / 'compare.py').exists(),
                                reason='needs the Python module: uv sync && npm run runtime')]
PASSAGES = sorted((R.ROOT / 'examples' / 'passages').glob('*.txt'))


def song(*lines, bar='4/4 120'):
    return '\n'.join(['resonant 1', f'bar {bar}', *lines]) + '\n'


def compare(a, b, **more):
    import resonant
    a, b = (song(*x) if isinstance(x, (list, tuple)) else x for x in (a, b))
    c, back = resonant.compare_scores(a, b, **more), resonant.compare_scores(b, a, **more)
    assert c.distance == pytest.approx(back.distance), 'the same both ways round'
    assert 0 <= c.distance <= 1 and len(c.pairs) == len(back.pairs) and len(c.missed) == len(back.extra)
    return c


@pytest.mark.parametrize('path', PASSAGES, ids=lambda p: p.stem)
def test_passages(path):
    """a passage is 0 from itself and from its standard spelling, and far from the others"""
    import resonant
    c = compare(path, resonant.standard_notation(path.read_text(encoding='utf-8')))
    assert c.distance == 0 and c.f == c.precision == c.recall == 1 and not c.confusions()
    for other in PASSAGES:
        if other != path:
            assert compare(path, other).distance > 0.4, other.stem


def test_what_a_mistake_costs():
    beat = ['snare 5 | 5 | 5 | 5']
    assert compare(beat, ['snare 5 | 5 | 5 | .']).distance == pytest.approx(1 / 7), 'one of seven sounds alone'
    assert compare(beat, ['snare . | . | . | .']).distance == 1
    assert compare(['snare . | . | . | .'], ['kick . | . | . | .']).distance == 0, 'silence is silence'
    assert compare(beat, ['snare 5+25 | 5 | 5 | 5']).distance == pytest.approx(0.5 / 4 / 4), 'half the tolerance, a quarter of a pair, one of four'
    assert compare(beat, ['snare 9 | 5 | 5 | 5']).distance == pytest.approx(0.4 / 4 / 4)
    assert compare(beat, ['snare 5@side | 5 | 5 | 5']).distance == pytest.approx(1 / 4 / 4)
    far = compare(beat, ['snare 5+60 | 5 | 5 | 5'])
    assert far.distance == pytest.approx(1 / 4) and (len(far.missed), len(far.extra)) == (1, 1)
    assert not compare(beat, ['snare 5+60 | 5 | 5 | 5'], tolerance=0.07).missed
    # a note half as long, one bent, one plucked and not hammered
    held = ['bass E1 | - | G1 | .']
    assert compare(held, ['bass E1 | . | G1 | .']).distance == pytest.approx(0.5 / 4 / 2)
    assert compare(['guitar E3 | - | - | -^1'], ['guitar E3 | - | - | -']).distance == pytest.approx(0.25 / 4)
    assert compare(['guitar E3 | hF3 | . | .'], ['guitar E3 | F3 | . | .']).distance == pytest.approx(1 / 4 / 2)


def test_worse_is_further():
    """each mistake made bigger, or once more, is never nearer"""
    beat = ['snare 5 | 5 | 5 | 5', 'bass E1 | G1 | A1 | .']
    for steps in ([f'snare 5+{ms} | 5 | 5 | 5' for ms in range(1, 80, 7)], [f'snare {v} | 5 | 5 | 5' for v in range(6, 10)],
                  ['snare 5 | 5 | 5 | .', 'snare 5 | 5 | . | .', 'snare 5 | . | . | .', 'snare . | . | . | .']):
        d = [compare(beat, [s, beat[1]]).distance for s in steps]
        assert d[0] > 0 and all(b >= a - 1e-12 for a, b in itertools.pairwise(d)) and d[-1] > d[0], (steps, d)


def test_what_is_heard():
    """scores that sound the same are the same, however they are written"""
    assert compare(['guitar (Em) | . | . | .'], ['guitar {E2 B2 E3 G3 B3 E4} | . | . | .']).distance == 0, 'a chord is its notes'
    assert compare(['guitar C4@G | . | . | .'], ['guitar C4@B | . | . | .']).distance == 0, 'no telling which string'
    assert compare(['guitar C4^1 | . | . | .'], ['guitar C#4 | . | . | .']).distance == 0, 'a bent C is a C sharp'
    assert compare(['snare 7@0.1,0.2 | . | . | .'], ['snare 7 | . | . | .']).distance == 0, 'an exact spot is optional'
    assert compare(['snare 7@0.88,0.2 | . | . | .'], ['snare 7@side | . | . | .']).distance == 0
    assert compare(['snare 7+100 | . | . | .'], ['snare . 7 . . . | . | . | .']).distance == pytest.approx(0), 'the same moment, however it is counted'


def test_hihat():
    shut, wide = ['hihat 7 | 7 | 7 | 7', 'pedal 100 | . | . | .'], ['hihat 7 | 7 | 7 | 7', 'pedal 0 | . | . | .']
    assert compare(shut, wide).distance == pytest.approx(1 / 4), 'open strokes are not shut ones, the first too'
    half = compare(shut, ['hihat 7 | 7 | 7 | 7', 'pedal 100 | . | 50 | .'])
    assert half.distance == pytest.approx(0.5 / 4 / 2)
    set_ = 'resonant 1\nset hihat pedal=1\nbar 4/4 120\nhihat 7 | 7 | 7 | 7\n'
    assert compare(shut, set_).distance == 0, 'as a setting or a move'
    foot = compare(['pedal . | f . | . | f .'], ['pedal . | f . | . | .'])
    assert foot.distance == pytest.approx(1 / 3) and foot.missed[0].name == 'hihat foot'


def test_where_it_went_wrong():
    c = compare(['snare 8 | . | 8 | .', 'kick . | 8 | . | 8', 'bass E1 | . | . | .'],
                ['snare 8+10 | . | . | .', 'tom1 . | . | 8 | .', 'kick . | 6-4 | . | 8+2', 'bass E2 | . | . | .'])
    assert c.confusions() == {'snare -> tom1': 1, 'bass E1 -> bass E2': 1}
    p = c.pieces()
    assert (p['snare']['found'], p['snare']['missed'], p['tom1']['extra']) == (1, 1, 1) and p['tom1']['late'] is None
    assert p['snare']['late'] == pytest.approx(10) and p['kick']['late'] == pytest.approx(-1) and p['kick']['off'] == pytest.approx(3)
    assert p['kick']['vel'] == pytest.approx(0.1) and (c.precision, c.recall) == (3 / 5, 3 / 5) and c.f == pytest.approx(0.6)


def test_events():
    """scores as JSON: notes over each other, let go by pitch, on a string and fret, never let go; patterns too"""
    import resonant
    n = lambda t, on, pitch, **k: {'t': t, 'piece': 'guitar', 'gesture': 'note', 'on': on, 'pitch': pitch, **k}
    a = {'seconds': 4, 'events': [n(0, True, 52), n(0.5, True, 55), n(1, False, 52), n(1, True, 52), n(2, False, 52)]}
    heard = [x for x, _ in resonant.compare_scores(a, a).pairs]
    assert [(s.t, s.pitch, s.end) for s in heard] == [(0, 52, 1), (0.5, 55, 4), (1, 52, 2)] and heard[0].vel == 0.8
    fret = {'seconds': 4, 'events': [{'t': 0, 'piece': 'guitar', 'gesture': 'note', 'on': True, 's': 2, 'fret': 2, 'vel': 0.8}]}
    assert compare(fret, {'seconds': 4, 'events': [n(0, True, 52)]}).distance == 0
    beat = {'tempo': 120, 'seconds': 4, 'patterns': {'snare': 'x...X...'}}
    c = compare(beat, song('snare x | X | . | .'))
    assert c.distance == 0 and len(c.pairs) == 2
    assert compare({'events': []}, {}).distance == 0
    for bad in (0, -1, float('nan')):
        with pytest.raises(ValueError, match='the tolerance is a time above 0'):
            resonant.compare_scores(a, a, bad)


def test_the_pairing_is_the_cheapest():
    """against every pairing there is; and long rolls, where each sound has several to choose from, take no time"""
    from resonant.compare import assign
    rng = np.random.default_rng(3)
    for _ in range(300):
        n, m = rng.integers(1, 6, 2)
        c = rng.integers(0, 5, (n, m)) / 4 if rng.random() < 0.5 else rng.random((n, m))
        got = assign(c)
        assert len(got) == min(n, m) == len({r for r, _ in got}) == len({k for _, k in got})
        small, big = (c, m) if n <= m else (c.T, n)
        best = min(sum(small[r, k] for r, k in enumerate(p)) for p in itertools.permutations(range(big), len(small)))
        assert sum(c[r, k] for r, k in got) == pytest.approx(best)
    hits = lambda late: {'events': [{'t': i * 0.03 + late, 'piece': 'snare', 'gesture': 'strike', 'vel': 0.5} for i in range(300)]}
    t = time.process_time()
    c = compare(hits(0), hits(0.004))
    assert len(c.pairs) == 300 and c.distance == pytest.approx(0.08 / 4) and time.process_time() - t < 20


def test_a_sloppier_guess_is_further():
    """a real passage with more and more of it wrong, in every way at once"""
    import resonant
    rng = random.Random(4)
    truth = resonant.notation_score((R.ROOT / 'examples' / 'passages' / 'funk.txt').read_text(encoding='utf-8'))
    was = 0
    for much in (0.05, 0.2, 0.5, 0.9):
        events = []
        for e in truth['events']:
            if e.get('gesture') == 'strike':
                if rng.random() < much / 2:
                    continue
                e = {**e, 't': max(0, e['t'] + rng.gauss(0, 0.03 * much)), 'vel': min(1, max(0, e['vel'] + rng.gauss(0, much / 3)))}
            events.append(e)
        d = compare(truth, {**truth, 'events': events}).distance
        assert d > was, (much, d)
        was = d
    assert was < 0.7


def test_command(tmp_path):
    (tmp_path / 'a.txt').write_text(song('snare 8 | . | 8 | .', 'kick . | 8 | . | 8'), encoding='utf-8')
    (tmp_path / 'b.txt').write_text(song('snare 8+10 | . | . | .', 'tom1 . | . | 8 | .', 'kick . | 8 | . | 8'), encoding='utf-8')
    def run(*more):
        with cores(1):
            return subprocess.run([sys.executable, '-m', 'resonant', 'compare', str(tmp_path / 'a.txt'), str(tmp_path / 'b.txt'), *more],
                                  capture_output=True, text=True, env={**os.environ, 'PYTHONPATH': str(PY)})
    r = run()
    assert r.returncode == 0, r.stderr
    assert r.stdout.startswith('distance 0.2') and '3 sounds found, 1 missed, 1 extra (within 50 ms)' in r.stdout
    assert 'off by 10.0 ms (10.0 late on average)' in r.stdout and 'snare -> tom1, 1 time\n' in r.stdout
    j = json.loads(run('--json').stdout)
    assert j['f'] == 0.75 and j['pieces']['kick']['found'] == 2 and j['confusions'] == {'snare -> tom1': 1}
    assert len(json.loads(run('--json', '--tolerance', '5').stdout)['confusions']) == 1
    assert run('--tolerance', '0').returncode == 1
