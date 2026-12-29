"""The C++ runtime built natively, rendering scores, against the same C++ built for WebAssembly (its test build in Node,
test/native/wasm_render.mjs; docs/native.md, step 3, module 9), which plays as the JavaScript runtime did to the bit (test/fixtures);
natively the kernels round differently (FMA, vectors of 8: test_kernels.py), so here the checks have tolerances:

    cmake --build build-native && uv run pytest test/native/test_render.py

- each piece alone, one stroke: its first 2 ms within -75 dB (measured -82 at worst: the crash, the ride; chaos
  grows from there, to -36 dB by 50 ms for the crash). The crash alone is judged over many strokes, by their median: one
  stroke's error is a draw from -78 to -69 dB, whichever way the last bit went, round a median of -74. The kick, snare and toms within -50 dB: the beater's or stick's
  contact amplifies the kernels' rounding while it lasts (a tom: 4e-7 of the peak at the first sample that differs,
  2e-4 by the contact's end, steady after), -59 measured;
- the pieces that are not chaotic (the shaped drum, kick, toms, bass, guitar): every stem of whole scores within -40
  dB (-46 measured: the floor tom, its contact as above);
- the chaotic ones (snare, hi-hat, crash, ride): each stem's band spectrum and its envelope within 1.5 dB, the step
  0 metric. Calibrated: a 1e-7 nudge of the strokes moved the JavaScript against itself by up to 0.73 (the crash's
  spectrum) and 0.80 (the hi-hat's envelope); native against the JavaScript measured 1.22 and 0.97 over four nudges
  of the groove. Tiny nudges understate the spread, though: another compiler perturbs more. In 'more' the ride's
  envelope reached 1.25 natively on Linux (0.57 on Windows), and WebAssembly against itself, its strokes' velocity
  nudged by up to 0.8% (inaudible), reached 1.24, with the tail 0.4 to 2.1 dB quieter;
- the mix: within the step 0 limits (test/reference/renders.js BAND_LIMIT: 1.2 and 0.6; 0.23 and 0.28 measured).
"""
import json
import subprocess

import numpy as np
import pytest

import kernels as K
import renders as R
from together import together

pytestmark = [pytest.mark.side_by_side, pytest.mark.skipif(not R.EXE.exists() or not (R.ROOT / 'dist' / 'runtime' / 'runtime_test.mjs').exists(),
                                reason='needs the native runtime and the engine: cmake --build build-native && npm run runtime')]
ONSET_LIMIT, CONTACT_LIMIT, LINEAR_LIMIT = -75, -50, -40
CRASH_LIMIT, CRASH_WORST = -72, -60   # the median of its strokes, and any one of them (-74 and -69 measured)
CRASH_STROKES = [round(1 - 0.016 * i, 3) for i in range(25)]   # how hard
CONTACT = {'kick', 'snare', 'tom1', 'floor'}
CHAOTIC = {'snare', 'hihat', 'crash', 'ride'}
CHAOS_LIMIT, MIX_LIMIT = {'spectrum': 1.5, 'envelope': 1.5}, {'spectrum': 1.2, 'envelope': 0.6}


STROKES = {
    'bass': R.note(0, 'bass', 40, vel=0.9), 'piano': R.note(0, 'piano', 40, vel=0.9),
    'guitar': {'t': 0, 'piece': 'guitar', 'gesture': 'chord', 'on': True, 'frets': [0, 2, 2, 1, 0, 0], 'vel': 0.9},
}


def onset(piece, stroke):
    """how far a stroke's first 2 ms are from the WebAssembly's, dB below them"""
    score = {'seconds': 0.1, 'kit': {piece: {}}, 'events': [stroke]}
    a, b = together(lambda native: R.render(score, native)[piece], (False, True))
    n = int(np.argmax(np.abs(a) > 1e-6)) + 2 * 48
    assert np.abs(a).max() > 0
    return K.waveform_db(a[:n].astype(np.float64), b[:n])


@pytest.mark.parametrize('piece', ['kick', 'snare', 'hihat', 'tom1', 'floor', 'crash', 'ride', 'drum', 'bass', 'guitar', 'piano'])
def test_onset(piece):
    limit = CONTACT_LIMIT if piece in CONTACT else ONSET_LIMIT
    if piece == 'crash':
        errors = together(lambda vel: onset(piece, R.hit(0, piece, vel)), CRASH_STROKES)
        err, worst, limit = float(np.median(errors)), max(errors), CRASH_LIMIT
        print(f'crash: median {err:.1f} dB, worst {worst:.1f}')
        assert worst < CRASH_WORST, f'crash: a stroke\'s first 2 ms {worst:.1f} dB from the WebAssembly\'s (limit {CRASH_WORST})'
    else:
        err = onset(piece, STROKES.get(piece) or R.hit(0, piece))
    assert err < limit, f'{piece}: its first 2 ms {err:.1f} dB from the WebAssembly\'s (limit {limit})'


@pytest.mark.parametrize('name', sorted(R.SCORES))
def test_scores(name):
    a, b = together(lambda native: R.render(R.SCORES[name], native), (False, True))
    assert sorted(a) == sorted(b)
    errors, report = R.compare(a, b), []
    for p, e in errors.items():
        report.append(f"{p} {e['waveform']:.1f} dB, {e['spectrum']:.2f}/{e['envelope']:.2f}")
        if p == 'mix':
            assert e['spectrum'] <= MIX_LIMIT['spectrum'] and e['envelope'] <= MIX_LIMIT['envelope'], f'{name}: the mix {e}'
        elif p in CHAOTIC:
            assert e['spectrum'] <= CHAOS_LIMIT['spectrum'] and e['envelope'] <= CHAOS_LIMIT['envelope'], f'{name}: {p} {e}'
        else:
            assert e['waveform'] < LINEAR_LIMIT, f'{name}: {p} {e["waveform"]:.1f} dB from the WebAssembly\'s (limit {LINEAR_LIMIT})'
    print(f'{name}: ' + '; '.join(report))


def test_errors(tmp_path):
    """What the engine refuses, the native renderer refuses too, with the reason. (backend gpu without a GPU:
    'no GPU', which test_gpu.py's renders skip on.)"""
    for score, why in [({'events': [R.hit(0, 'cowbell')]}, "no piece 'cowbell'"),
                       ({'kit': {'kick': {'kmic': 'top'}}, 'events': [R.hit(0, 'kick')]}, 'kmic can\'t be "top"'),
                       ({'kit': {'snare': {'simRate': 8000}}}, 'simRate is 8000: it goes from 32000 to 192000'),
                       ({'seconds': 1e300, 'kit': {'snare': {}}}, 'seconds is 1e+300'), ({'events': [{**R.hit(0, 'kick'), 't': 1e9}]}, 'it goes from 0 to 86400'),
                       ({'kit': {'snare': {'physics': {'fR': 10}}}, 'events': [R.hit(0, 'snare')]}, 'the bottom head is too slack'),   # (it wrote past a table)
                       ({'seed': 2**32}, 'seed is'), ({'seed': 1.5}, 'whole number')]:
        (tmp_path / 's.json').write_text(json.dumps(score), encoding='utf-8')
        r = subprocess.run([str(R.EXE), str(tmp_path / 's.json'), str(tmp_path / 'o.wav')], capture_output=True, text=True)
        assert r.returncode == 1 and why in r.stderr, (score, r.stderr)
    (tmp_path / 's.json').write_text('{"events": [', encoding='utf-8')
    r = subprocess.run([str(R.EXE), str(tmp_path / 's.json'), str(tmp_path / 'o.wav')], capture_output=True, text=True)
    assert r.returncode == 1 and 'JSON' in r.stderr
    (tmp_path / 's.json').write_text('[' * 200000 + ']' * 200000, encoding='utf-8')   # (it ran out of stack)
    r = subprocess.run([str(R.EXE), str(tmp_path / 's.json'), str(tmp_path / 'o.wav')], capture_output=True, text=True)
    assert r.returncode == 1 and 'nested too deeply' in r.stderr

    (tmp_path / 's.json').write_text(json.dumps({'seconds': 0.01, 'events': [R.hit(0, 'kick')]}), encoding='utf-8')
    for option, value in [('--rate', '1'), ('--rate', 'abc'), ('--threads', '-1'), ('--seed', '-1'), ('--seed', '1.5')]:
        r = subprocess.run([str(R.EXE), str(tmp_path / 's.json'), str(tmp_path / 'o.wav'), option, value], capture_output=True, text=True, timeout=60)
        assert r.returncode == 1 and f'{option} takes a' in r.stderr and value in r.stderr, r.stderr


def test_wav(tmp_path):
    """The WAV file as src/core/wav.js writes it: float32, and 16- and 24-bit PCM."""
    score = {'seconds': 0.05, 'kit': {'snare': {}}, 'events': [R.hit(0, 'snare')]}
    (tmp_path / 's.json').write_text(json.dumps(score), encoding='utf-8')
    for bits in [16, 24, 32]:
        out = tmp_path / f'{bits}.wav'
        subprocess.run([str(R.EXE), str(tmp_path / 's.json'), str(out), '--bits', str(bits)], check=True, capture_output=True)
        b = out.read_bytes()
        assert b[:4] == b'RIFF' and b[8:12] == b'WAVE'
        assert int.from_bytes(b[20:22], 'little') == (3 if bits == 32 else 1)
        assert int.from_bytes(b[34:36], 'little') == bits
        assert int.from_bytes(b[40:44], 'little') == 2 * 2400 * bits // 8
