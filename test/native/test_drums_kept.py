"""The last few two-head drums made are kept, and the snare's wires once they lie still (resonant/kick.hpp drumMade): a drum
played from what was kept sounds as one worked out afresh, to the bit, and a drum changed in any way is another drum."""
import sys

import numpy as np
import pytest

import renders as R

PY = R.ROOT / 'build-native' / 'python'
if not (PY / 'resonant' / '__init__.py').exists():
    pytest.skip('needs the Python module: uv sync && npm run runtime', allow_module_level=True)
if str(PY) not in sys.path:
    sys.path.insert(0, str(PY))
import resonant

KEPT = 6   # as many as are kept (runtime/src/kick.cpp drumMade)


def sound(piece, threads=1, rate=48000, beside=(), **settings):
    s = resonant.Session(rate=rate, backend='cpu', seed=3, threads=threads)
    for p in (piece, *beside):
        s.add(p, **(settings if p == piece else {}))
        s.gesture(p, 'strike', at=.002, vel=.8, u=[.2, .1])   # (strike() would scatter them, by how many strokes came before)
        s.gesture(p, 'strike', at=.03, vel=.4, u=[-.3, 0])
    return np.asarray(s.render(.06, stems=True).stems[piece]).tobytes()


@pytest.mark.parametrize('piece,hz', [('snare', 215.0), ('tom1', 120.0), ('kick', 62.0)])
def test_kept_as_made(piece, hz):
    afresh = sound(piece)
    assert sound(piece) == afresh, 'played again'
    assert sound(piece, threads=40, beside=[p for p in ('kick', 'snare', 'tom1', 'tom2', 'floor') if p != piece]) == afresh, 'made side by side'
    tuned = sound(piece, physics={'fB': hz})
    assert tuned != afresh
    assert sound(piece) == afresh, 'after another tuning'
    assert sound(piece, simRate=44100) != afresh
    for i in range(KEPT):   # until it is kept no more
        sound('tom2', physics={'fB': 100.0 + i})
    assert sound(piece) == afresh, 'worked out again'
    assert sound(piece, physics={'fB': hz}) == tuned


def test_one_strike_leaves_nothing():
    """what one session plays on a kept drum doesn't reach the next"""
    quiet = resonant.Session(rate=48000, backend='cpu', seed=1, threads=1)
    quiet.add('snare')
    before = np.asarray(quiet.render(.05).mix).tobytes()
    sound('snare')
    quiet = resonant.Session(rate=48000, backend='cpu', seed=1, threads=1)
    quiet.add('snare')
    assert np.asarray(quiet.render(.05).mix).tobytes() == before
