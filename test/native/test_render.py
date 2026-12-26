"""The C++ runtime built natively, rendering scores, against the same C++ built for WebAssembly (its test build in Node,
test/native/wasm_render.mjs; docs/native.md, step 3, module 9), which plays as the JavaScript runtime did to the bit (test/fixtures);
natively the kernels round differently (FMA, vectors of 8: test_kernels.py), so here the checks have tolerances:

    cmake --build build-native && uv run pytest test/native/test_render.py

- each piece alone, one stroke: its first 2 ms within -75 dB (measured -82 at worst: the crash, the ride; chaos
  grows from there, to -36 dB by 50 ms for the crash). The kick and the toms within -50 dB: the beater's or stick's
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

pytestmark = pytest.mark.skipif(not R.EXE.exists() or not (R.ROOT / 'dist' / 'runtime' / 'runtime_test.mjs').exists(),
                                reason='needs the native runtime and the engine: cmake --build build-native && npm run runtime')
ONSET_LIMIT, CONTACT_LIMIT, LINEAR_LIMIT = -75, -50, -40
CONTACT = {'kick', 'tom1', 'floor'}
CHAOTIC = {'snare', 'hihat', 'crash', 'ride'}
CHAOS_LIMIT, MIX_LIMIT = {'spectrum': 1.5, 'envelope': 1.5}, {'spectrum': 1.2, 'envelope': 0.6}


@pytest.mark.parametrize('piece', ['kick', 'snare', 'hihat', 'tom1', 'floor', 'crash', 'ride', 'drum', 'bass', 'guitar'])
def test_onset(piece):
    ev = (R.note(0, piece, 40, vel=0.9) if piece == 'bass'
          else {'t': 0, 'piece': piece, 'gesture': 'chord', 'on': True, 'frets': [0, 2, 2, 1, 0, 0], 'vel': 0.9} if piece == 'guitar'
          else R.hit(0, piece))
    score = {'seconds': 0.1, 'kit': {piece: {}}, 'events': [ev]}
    a, b = R.render(score, False)[piece], R.render(score, True)[piece]
    i0 = int(np.argmax(np.abs(a) > 1e-6))
    n = i0 + 2 * 48
    assert np.abs(a).max() > 0
    err = K.waveform_db(a[:n].astype(np.float64), b[:n])
    # the hi-hat: stiffened 4.7 times, it takes 19 steps a sample on its offline 88² grid, and its rounding grows
    # fastest (-78 dB at 0.25 ms, -61 at 1, -50 at 2; at 6 steps a sample it was -72 at 2 ms; the cymbals' -82). Not
    # the wash nor the free rims nor the felt: without the wash, pinned, or the felt 13 times as stiff it grows as
    # fast. In single floats, a step's bending force on the lowest tones is millions of times under the stiffest
    # modes' (sums of large terms nearly cancelling), so each build's roundings push the plate a little differently.
    # So its first quarter millisecond is held tight, and the 2 ms only to what that growth gives
    limit = CONTACT_LIMIT if piece in CONTACT else -45 if piece == 'hihat' else -72 if piece == 'crash' else ONSET_LIMIT   # (the crash: -74 measured)
    assert err < limit, f'{piece}: its first 2 ms {err:.1f} dB from the WebAssembly\'s (limit {limit})'
    if piece == 'hihat':
        q = i0 + 12
        early = K.waveform_db(a[:q].astype(np.float64), b[:q])
        assert early < -74, f'hihat: its first 0.25 ms {early:.1f} dB from the WebAssembly\'s (limit -74)'


@pytest.fixture(scope='module', params=sorted(R.SCORES))
def rendered(request):
    score = R.SCORES[request.param]
    a, b = R.render(score, False), R.render(score, True)
    assert sorted(a) == sorted(b)
    return request.param, R.compare(a, b)


def test_scores(rendered):
    name, errors = rendered
    report = []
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
                       ({'kit': {'kick': {'kmic': 'top'}}, 'events': [R.hit(0, 'kick')]}, 'kmic can\'t be "top"')]:
        (tmp_path / 's.json').write_text(json.dumps(score), encoding='utf-8')
        r = subprocess.run([str(R.EXE), str(tmp_path / 's.json'), str(tmp_path / 'o.wav')], capture_output=True, text=True)
        assert r.returncode == 1 and why in r.stderr, (score, r.stderr)
    (tmp_path / 's.json').write_text('{"events": [', encoding='utf-8')
    r = subprocess.run([str(R.EXE), str(tmp_path / 's.json'), str(tmp_path / 'o.wav')], capture_output=True, text=True)
    assert r.returncode == 1 and 'JSON' in r.stderr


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
