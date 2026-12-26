"""The native kernels against the WebAssembly ones (docs/native.md, step 2).

Needs the native build and the traces:

    node build/native.js && node test/native/trace.js
    uv run pytest test/native

The two builds round differently (FMA, vectors of 8 rather than 4), and the snare and the cymbals are chaotic, so a
replayed second drifts apart (kernels.py prints how far). The checks:

- from each checkpoint (every 25 calls), one call: the waveform within -60 dB of the voice's loudest, an error of
  0.1% of the stroke. Calibrated: native measured -69 dB at worst (the cymbal), and a 1e-7 nudge of native against
  itself moves as much; a 0.1% error at a stroke reads -60. (Two calls were too long: the snare's wires are a
  threshold, and one cell flipping between touching and not jumps the sound by ~-20 dB within ~100 samples.)
- the drum, which is not chaotic: its whole second within -70 dB (-77 measured).
"""
import hashlib

import numpy as np
import pytest

import kernels as K

pytestmark = pytest.mark.skipif(not K.LIB.exists() or not (K.TRACES / 'traces.json').exists(),
                                reason='needs dist/native: node build/native.js && node test/native/trace.js')
CHECKPOINT_LIMIT, DRUM_LIMIT = -60, -70


@pytest.fixture(scope='module')
def lib():
    return K.load()


@pytest.fixture(scope='module')
def traces():
    kit, made = K.ROOT / 'dist' / 'kit.c', K.TRACES / 'kit.sha256'
    assert made.exists() and made.read_text() == hashlib.sha256(kit.read_bytes()).hexdigest(), \
        'the traces are of other kernels: node build/native.js && node test/native/trace.js'
    return K.traces()


@pytest.mark.parametrize('id', ['drum', 'snare', 'cymbal', 'hihat'])
def test_checkpoints(lib, traces, id):
    t, data = traces[id]
    pairs = K.checkpoints(lib, id, t, data, 1)
    loudest = max(np.mean(w.astype(np.float64) ** 2) for w, _ in pairs)
    errors = [float(K.db(np.mean((g.astype(np.float64) - w) ** 2) / loudest)) for w, g in pairs]
    assert max(errors) < CHECKPOINT_LIMIT, [round(e, 1) for e in errors]


def signless(state):
    """a state's words, with -0.0 as 0.0: under -ffast-math a zero's sign is whatever the compiler's split of a loop
    gives (the stretching force on a cymbal's ring of cells outside the metal, where it is 0), and nothing hears it"""
    w = np.frombuffer(state, np.uint32).copy()
    w[w == 0x80000000] = 0
    return w


@pytest.mark.parametrize('id', ['drum', 'snare', 'cymbal', 'hihat'])
def test_parts_same_bits(lib, traces, id):
    """a batch as 2, 3, 4 or 6 parts at once (runPart, each on a thread of its own: step 12) gives the bits one part
    gives: the samples and the whole state after, from two checkpoints, two calls each (the first hit ringing, the
    second about to land)"""
    t, data = traces[id]
    loudest = np.abs(K.expected(t, data)).max()   # (each instrument's kernel has a scale of its own)
    for i in (1, 6):
        state, c0 = K.snapshot(t, data, i)
        calls = range(c0, c0 + 2)
        one, s1 = K.parts(lib, id, t, data, state, calls, 1)
        assert np.abs(one).max() > 0.01 * loudest, 'it sounds'
        for nt in (2, 3, 4, 6):
            got, sn = K.parts(lib, id, t, data, state, calls, nt)
            assert got.tobytes() == one.tobytes(), f'{id} from checkpoint {i}: {nt} parts, the samples'
            assert np.array_equal(signless(sn), signless(s1)), f'{id} from checkpoint {i}: {nt} parts, the state'


def test_drum_second(lib, traces):
    t, data = traces['drum']
    got, _ = K.replay(lib, 'drum', t, data)
    assert K.waveform_db(K.expected(t, data), got) < DRUM_LIMIT
