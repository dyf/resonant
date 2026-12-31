"""The C++ runtime's GPU natively: Dawn (build/dawn.js) linked by the native build finds
an adapter that can run the kernels, the host runs the kit, and resonant-render --backend gpu renders scores that
sound like the CPU's. Skipped when the build has no GPU (no Dawn for this machine, or RESONANT_NO_GPU) or the machine
has no adapter.

The same in WebAssembly is checked against the CPU there (test/runtime/gpu.test.js, gpu-offline.test.js). Against the
CPU (on the GPU's grid sizes) they differ by design (float32 kernels), so here each piece is checked for
what a listener hears:
- every stroke where the CPU's is: each 125 ms window's peak within WINDOW_DB of the CPU's, wherever the CPU's is
  within 40 dB of the piece's loudest (a stroke late, early or lost moves a window by 20 dB or more);
- the band spectrum and envelope within SPECTRUM_DB and ENVELOPE_DB (the reference renders' measure);
- no batch late (the renderer waits for each, so a late one is a voice that fell behind its own clock).
"""
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pytest

import kernels as K
import renders as R

ROOT = Path(__file__).resolve().parents[2]
PROBE = ROOT / 'build-native' / ('gpu_probe.exe' if sys.platform == 'win32' else 'gpu_probe')


def test_probe_finds_an_adapter():
    if not PROBE.exists():
        pytest.skip('no build-native/gpu_probe: npm run runtime with Dawn')
    r = subprocess.run([str(PROBE)], capture_output=True, text=True, timeout=60)
    if r.returncode == 1 and r.stdout.startswith('no adapter'):
        pytest.skip(r.stdout.strip())
    assert r.returncode == 0, r.stdout + r.stderr
    info = dict(line.split(': ', 1) for line in r.stdout.strip().splitlines())
    assert info['adapter']
    # what the kernels need: 256 threads a workgroup at least, and 16 KiB of workgroup memory (a 64-cell grid's two)
    threads, bytes_ = info['workgroup'].replace(' invocations', '').replace(' bytes', '').split(', ')
    assert int(threads) >= 256 and int(bytes_) >= 16384, r.stdout


SMOKE = ROOT / 'build-native' / ('gpu_smoke.exe' if sys.platform == 'win32' else 'gpu_smoke')


def test_host_runs_the_kit():
    """The GPU host natively (runtime/test/gpu_smoke.cpp): every grid instrument in one kit, struck, batch after batch
    delivered through process(), no device error, and the kit faster than real time on a real GPU."""
    if not SMOKE.exists():
        pytest.skip('no build-native/gpu_smoke: npm run runtime with Dawn')
    r = subprocess.run([str(SMOKE)], capture_output=True, text=True, timeout=120)
    if r.returncode == 1 and r.stdout.startswith('no GPU'):
        pytest.skip(r.stdout.strip())
    assert r.returncode == 0, r.stdout + r.stderr
    lines = r.stdout.strip().splitlines()
    gpu, *voices, time = lines
    assert len(voices) == 3, r.stdout   # the drum, a cymbal, the hi-hat
    for v in voices:
        assert ', 20 batches, peak ' in v, v
    if 'software' not in gpu.lower():
        took, audio = (float(x) for x in time.split(': ')[1].replace(' ms per frame of', '').replace(' ms audio', '').split())
        assert took < audio, f'the kit takes {took} ms of GPU for {audio} ms of audio'


def smoke(*pieces, **settings):
    """{ piece: energy } of a run of gpu_smoke, which strikes each and adds up what is heard; skips when there is no GPU."""
    if not SMOKE.exists():
        pytest.skip('no build-native/gpu_smoke: npm run runtime with Dawn')
    env = {**os.environ, 'SMOKE_FRAMES': '4', **{f'SMOKE_{k}': str(v) for k, v in settings.items()}}
    r = subprocess.run([str(SMOKE), *pieces], capture_output=True, text=True, timeout=300, env=env)
    if r.returncode == 1 and r.stdout.startswith('no GPU'):
        pytest.skip(r.stdout.strip())
    assert r.returncode == 0, f'exit {r.returncode}: {r.stdout}{r.stderr}'
    return {line.split(':')[0]: float(line.split('energy ')[1]) for line in r.stdout.splitlines() if 'energy ' in line}


def test_each_sounds_the_same_in_the_kit_as_alone():
    """One program plays them all, and a driver has lost one voice's barriers for another's loop (runtime/gpu/math.wgsl)."""
    kit = smoke()
    assert len(kit) == 3, kit
    for piece, energy in kit.items():
        assert smoke(piece)[piece] == energy, piece


# its smallest grid and its largest, and either side of where its window changes (wgsl.cpp windowOf)
@pytest.mark.parametrize('G', [72, 84, 88, 100])
def test_the_hihat_with_and_without_subgroups(G):
    with_, without = (smoke('hihat', G=G, SUBGROUPS=n)['hihat'] for n in (1, 0))
    assert abs(with_ / without - 1) < 1e-3, f'{with_} with subgroups, {without} without'


def test_long_batches_sound_as_short_ones():
    """The longest batch an instrument with a stick may have (gpu.hpp STICK_CAPACITY) fills the microphone's ring but for
    what the next one still hears: as much sound in short ones is the same. (0.55 s: round the ring 13 times.)"""
    long, short = (smoke('cymbal', 'hihat', SAMPLES=samples, FRAMES=frames, G=72) for samples, frames in ((1664, 16), (512, 52)))
    assert sorted(long) == ['cymbal', 'hihat'], long
    for piece in long:
        assert abs(long[piece] / short[piece] - 1) < 1e-3, f'{piece}: {long[piece]} in long batches, {short[piece]} in short ones'


# measured worst: a window 3.0 dB (the ride's decay; the chaotic pieces' decays go their own ways), spectrum 0.93 (the
# crash), envelope 0.68 (the shaped drum). A stroke moved or lost is 20 dB or more; the hi-hat on the CPU's own
# coarser grid, 8.
WINDOW_DB, SPECTRUM_DB, ENVELOPE_DB = 6.0, 2.0, 1.5


def render(score, backend):
    """{ 'mix': (2, N), piece: (N,) } and stderr, by resonant-render with a backend; skips when there is no GPU."""
    d = Path(tempfile.mkdtemp(prefix='resonant-'))
    try:
        (d / 'stems').mkdir()
        (d / 'score.json').write_text(json.dumps(score), encoding='utf-8')
        r = subprocess.run([str(R.EXE), str(d / 'score.json'), str(d / 'out.wav'), '--stems', str(d / 'stems'), '--backend', backend],
                           capture_output=True, text=True, timeout=600)
        if r.returncode == 1 and 'no GPU' in r.stderr:
            pytest.skip('resonant-render has no GPU: ' + r.stderr.strip())
        assert r.returncode == 0, r.stderr
        out = {'mix': R.read_wav(d / 'out.wav')}
        for f in (d / 'stems').glob('*.wav'):
            out[f.stem] = R.read_wav(f)[0]
        return out, r.stderr
    finally:
        shutil.rmtree(d, ignore_errors=True)


def windows_db(x, rate=48000, win=0.125):
    n = int(win * rate)
    return np.array([20 * np.log10(np.abs(x[i:i + n]).max() + 1e-12) for i in range(0, len(x), n)])


# the pieces with a GPU engine: the others play on the CPU in a score for the GPU too
SPEC_OF = {'drum': 'drum', 'hihat': 'hihat', 'crash': 'cymbal', 'ride': 'cymbal'}


def on_gpu_grids(score):
    """The score with each grid piece on the CPU at its GPU grid size: a finer grid sounds different (the hi-hat's
    88 cells against 32 ring 8 dB louder, on either backend), and this compares the backends."""
    G = {'drum': 64, 'cymbal': 52, 'hihat': 72}   # (runtime/src/*_spec.cpp)
    kit = {p: {**k, 'gridSize': {**k.get('gridSize', {}), 'cpu': G[SPEC_OF[p]]}} if p in SPEC_OF else k
           for p, k in score.get('kit', {}).items()}
    return {**score, 'kit': kit}


@pytest.mark.skipif(not R.EXE.exists(), reason='needs the native runtime: npm run runtime')
@pytest.mark.parametrize('name', sorted(n for n, s in R.SCORES.items() if SPEC_OF.keys() & s['kit'].keys()))
def test_render_matches_the_cpu(name):
    score = R.SCORES[name]
    gpu, err = render(score, 'gpu')
    cpu, _ = render(on_gpu_grids(score), 'cpu')
    assert 'fell behind' not in err, err
    assert sorted(gpu) == sorted(cpu)
    report = []
    for p in sorted(cpu):
        a, b = (cpu[p].mean(0), gpu[p].mean(0)) if p == 'mix' else (cpu[p], gpu[p])
        wa, wb = windows_db(a), windows_db(b)
        heard = wa > wa.max() - 40
        worst = int(np.argmax(np.where(heard, np.abs(wb - wa), 0)))
        e = K.band_error(a, b)
        report.append(f"{p} {abs(wb - wa)[worst]:.1f} dB at {worst * 0.125:.3f} s, {e['spectrum']:.2f}/{e['envelope']:.2f}")
        assert abs(wb[worst] - wa[worst]) <= WINDOW_DB, \
            f'{name}: {p} at {worst * 0.125:.3f} s peaks at {wb[worst]:.1f} dB on the GPU, {wa[worst]:.1f} on the CPU'
        assert e['spectrum'] <= SPECTRUM_DB and e['envelope'] <= ENVELOPE_DB, f'{name}: {p} {e}'
    print(f'{name}: ' + '; '.join(report))


# Calibrated on the RTX 5070 Ti, with every velocity changed by 1e-6 or 1e-5 (a rounding's worth, as another device
# would round): the chaotic pieces moved by 0.30 dB at most in spectrum, 0.59 in envelope; the groove 0.16
# and 0.28; the drum stayed within -50 dB. A stroke 10% softer moved the crash, ride
# and hi-hat 0.90 to 1.46 dB in spectrum (their envelopes 0.41-0.72: no use).
GPU_LINEAR_DB = -40                               # the drum, which is not chaotic: its waveform
GPU_CHAOS = {'spectrum': 0.6, 'envelope': 1.0}    # the hi-hat, crash, ride
GPU_MIX = {'spectrum': 0.5, 'envelope': 0.6}      # the groove
CHAOTIC = {'hihat', 'crash', 'ride'}


def reference_errors(refs):
    """each reference against the GPU now: { name: {waveform, spectrum, envelope} }"""
    import gpu_references as GR
    out = {}
    for name in GR.names():
        want = GR.load(name).mean(0)
        got = refs[name].astype(np.float64).mean(0)
        n = min(len(want), len(got))
        out[name] = {'waveform': K.waveform_db(want[:n], got[:n]), **K.band_error(want[:n], got[:n])}
    return out


def reference_failures(errors):
    bad = []
    for name, e in errors.items():
        if name == 'groove':
            ok = e['spectrum'] <= GPU_MIX['spectrum'] and e['envelope'] <= GPU_MIX['envelope']
        elif name in CHAOTIC:
            ok = e['spectrum'] <= GPU_CHAOS['spectrum'] and e['envelope'] <= GPU_CHAOS['envelope']
        else:
            ok = e['waveform'] < GPU_LINEAR_DB
        if not ok:
            bad.append(f"{name} {e['waveform']:.1f} dB, {e['spectrum']:.2f}/{e['envelope']:.2f}")
    return bad


@pytest.mark.skipif(not R.EXE.exists(), reason='needs the native runtime: npm run runtime')
def test_gpu_references():
    """Each grid piece alone and the groove on the GPU, against the GPU's references (gpu_references.py: recorded on an
    RTX 5070 Ti). Another GPU rounds differently: hence tolerances, calibrated above."""
    import gpu_references as GR
    refs = GR.render_all()
    if refs is None:
        pytest.skip('no GPU')
    errors = reference_errors(refs)
    print('; '.join(f"{n} {e['waveform']:.1f} dB, {e['spectrum']:.2f}/{e['envelope']:.2f}" for n, e in errors.items()))
    assert not reference_failures(errors), reference_failures(errors)


@pytest.mark.skipif(not R.EXE.exists(), reason='needs the native runtime: npm run runtime')
@pytest.mark.parametrize('G', [40, 48, 56, 64])
def test_one_grid_size_one_plate(G):
    """A grid size given to both backends is the same plate on both: the ride without wash (linear: no
    chaos) sounds the same, on 64 cells window by window. With the cymbal's two R / G apart the mic and the strokes sat elsewhere on
    the plate, the GPU 14-19% louder at these sizes. On 64 the
    bending is plain, on fewer it is corrected for one long step a sample, on both."""
    hits = [{'t': 0.01, 'piece': 'ride', 'gesture': 'strike', 'vel': 1}, {'t': 0.3, 'piece': 'ride', 'gesture': 'strike', 'vel': 0.6}]
    score = {'rate': 48000, 'seconds': 1, 'seed': 2, 'kit': {'ride': {'wash': 0, 'gridSize': {'cpu': G, 'gpu': G}}}, 'events': hits}
    gpu, _ = render(score, 'gpu')
    cpu, _ = render(score, 'cpu')
    a, b = cpu['ride'].astype(np.float64), gpu['ride'].astype(np.float64)
    n, most = 9600, 0.01 if G == 64 else 0.03   # (measured: 0.0024; 0.016)
    for i in range(0, len(a), n):
        r = np.sqrt(np.mean(b[i:i + n] ** 2) / np.mean(a[i:i + n] ** 2))
        print(f'G {G} at {i / 48000:.1f} s: {r:.4f}')
        assert abs(r - 1) < most, f'G {G}: at {i / 48000:.1f} s the GPU\'s ride is {r:.3f} of the CPU\'s'


@pytest.mark.skipif(not R.EXE.exists(), reason='needs the native runtime: npm run runtime')
@pytest.mark.parametrize('piece, G, even', [('ride', 45, 44), ('hihat', 74, 72)])
def test_an_odd_grid_size_is_the_one_below(piece, G, even):
    """the kernels take the cells two by two, the hi-hat's cymbals each on an even half: a ride of 45 cells rang four
    times too loud, a hi-hat of 74 was an error"""
    sound = lambda g: render({'seconds': .3, 'seed': 2, 'kit': {piece: {'gridSize': {'gpu': g}}}, 'events': [R.hit(0, piece)]}, 'gpu')[0][piece]
    a, b = sound(even), sound(G)
    assert np.abs(a).max() > .05 and np.abs(a - b).max() < .01 * np.abs(a).max()


@pytest.mark.skipif(not R.EXE.exists(), reason='needs the native runtime: npm run runtime')
@pytest.mark.parametrize('piece', ['ride', 'hihat'])
@pytest.mark.parametrize('to', [0.45, 0.9, 0.0])
def test_a_ringing_plate_made_thicker_or_thinner(piece, to):
    """A new thickness is a new correction of the bending, or (0.9) shorter steps with none, taken up by metal that is
    moving: on the GPU as on the CPU, with no click and nothing won. (Without wash: no chaos.)"""
    G = 48 if piece == 'ride' else 72
    score = {'rate': 48000, 'seconds': 1, 'seed': 2, 'kit': {piece: {'wash': 0, 'gridSize': {'cpu': G, 'gpu': G}}},
             'events': [R.hit(0.01, piece), {'t': 0.4, 'piece': piece, 'set': {'tension': to}}]}
    a, b = (render(score, backend)[0][piece].astype(np.float64) for backend in ('cpu', 'gpu'))
    assert np.isfinite(b).all()
    level = lambda x: 10 * np.log10(np.mean(x ** 2))
    # (the tones glide in the backends' own batches, so then they beat at slightly other times: measured 1.3 dB in a tenth of a second.
    # The GPU takes the change up a batch later, and the ride made thin loses its level at once: 3.1 dB in the tenth that holds the change)
    for i in range(0, 48000, 4800):
        off = level(b[i:i + 4800]) - level(a[i:i + 4800])
        print(f'{piece} to {to} at {i / 48000:.1f} s: {off:+.2f} dB')
        assert abs(off) < (4 if i == 19200 else 2.5), f'{piece} to {to}: at {i / 48000:.1f} s the GPU is {off:+.2f} dB off'
    off = level(b[21600:]) - level(a[21600:])   # (once both have it)
    print(f'{piece} to {to} from then on: {off:+.2f} dB')
    assert abs(off) < 1, f'{piece} to {to}: the GPU is {off:+.2f} dB off from then on'
