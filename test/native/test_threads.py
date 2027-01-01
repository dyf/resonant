"""The native renderer's voice threads: the voices render side by side, each block, and are
mixed in their order after, so any number of threads gives the same output to the bit, the mix and every stem:

    cmake --build build-native && uv run pytest test/native/test_threads.py
"""
import json
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

import pytest

import renders as R
from together import CORES, cores

pytestmark = [pytest.mark.side_by_side, pytest.mark.skipif(not R.EXE.exists(), reason='needs the native runtime: cmake --build build-native')]
THREADS = sorted({1, 2, max(os.cpu_count() or 1, 3)})


def render_bytes(score, threads, backend=None):
    """{ 'mix': bytes, piece: bytes } and stderr, by resonant-render with this many threads"""
    if not backend:
        return R.files(score, threads)
    d = Path(tempfile.mkdtemp(prefix='resonant-'))
    try:
        (d / 'stems').mkdir()
        (d / 'score.json').write_text(json.dumps(score), encoding='utf-8')
        cmd = [str(R.EXE), str(d / 'score.json'), str(d / 'out.wav'), '--stems', str(d / 'stems'), '--threads', str(threads), '--backend', backend]
        r = subprocess.run(cmd, capture_output=True, text=True, cwd=R.ROOT)
        if r.returncode == 1 and 'no GPU' in r.stderr:
            pytest.skip('resonant-render has no GPU: ' + r.stderr.strip())
        assert r.returncode == 0, r.stderr
        out = {'mix': (d / 'out.wav').read_bytes()}
        for f in (d / 'stems').glob('*.wav'):
            out[f.stem] = f.read_bytes()
        return out, r.stderr
    finally:
        shutil.rmtree(d, ignore_errors=True)


@pytest.mark.parametrize('name', sorted(R.SCORES))
def test_same_for_any_threads(name):
    ref, err = render_bytes(R.SCORES[name], 1)
    assert '1 thread' in err, err
    for n in THREADS[1:]:
        out, err = render_bytes(R.SCORES[name], n)
        assert f'{n} threads' in err, err
        assert sorted(out) == sorted(ref)
        differ = [p for p in sorted(ref) if out[p] != ref[p]]
        assert not differ, f'{name}: with {n} threads {differ} differ from one thread\'s'


def hihat_alone(seconds):
    """the groove's hi-hat alone: one grid voice costing more than any thread's share, so the mix splits its rows
    across threads"""
    g = R.SCORES['groove']
    return dict(g, seconds=seconds, kit={'hihat': g['kit']['hihat']}, events=[e for e in g['events'] if e['piece'] == 'hihat'])


def test_one_voice_split_the_same():
    """the hi-hat alone, its rows on as many threads as the mix gives it: the same bytes as one thread's"""
    # more threads than cores wait on each other most of the time, many times as long: less of it for those
    for n in sorted({2, 4, 8, *THREADS[1:]}):
        ref, out = (render_bytes(hihat_alone(2 if n <= CORES else 0.3), k)[0] for k in (1, n))
        assert out == ref, f'the hi-hat alone on {n} threads differs from one thread\'s'


@pytest.mark.parametrize('piece', ['crash', 'ride'])
def test_one_cymbal_split_the_same(piece):
    """a cymbal alone, its rows on several threads: the same bytes as one thread's. Its microphone hears every cell of
    the plate, so it must have read them all before any thread moves its own (once it had not: loud, false highs)"""
    def score(G, n):   # (both strokes; with more threads than cores, as above, the first)
        return {'seconds': 0.6 if n <= CORES else 0.15, 'seed': 5, 'kit': {piece: {'gridSize': {'cpu': G}}},
                 'events': [{'t': 0.02, 'piece': piece, 'gesture': 'strike', 'vel': 0.8}, {'t': 0.3, 'piece': piece, 'gesture': 'strike', 'vel': 0.5}]}
    for G in (64, 52, 36):
        for n in sorted({2, 3, 4, 5, 8, *THREADS[1:]}):   # 3 and 5: shares that are not whole vectors
            ref, out = (render_bytes(score(G, n), k)[0] for k in (1, n))
            assert out == ref, f'the {piece} alone on {n} threads differs from one thread\'s on a grid of {G}'


@pytest.mark.skipif(CORES < 5, reason='a core to each thread, or it takes long')
def test_a_ride_struck_often_split_the_same():
    """a stroke every 30 ms on a ride at two steps a sample: the stick looks at where the plate was a step ago, which the
    other threads' cells are about to be written over (once they did not wait: one run in eight was different)"""
    score = {'seconds': 0.6, 'seed': 5, 'kit': {'ride': {'gridSize': {'cpu': 52}}},
             'events': [{'t': 0.01 + 0.03 * i, 'piece': 'ride', 'gesture': 'strike', 'vel': 0.8} for i in range(19)]}
    ref = render_bytes(score, 1)[0]
    for again in range(8):
        for n in (2, 3, 5):
            assert render_bytes(dict(score, seconds=0.6 - 0.001 * again), n)[0]['ride'][44:80000] == ref['ride'][44:80000], f'{n} threads'


@pytest.mark.alone
@pytest.mark.skipif((os.cpu_count() or 1) < 4, reason='needs 4 hardware threads')
def test_one_voice_split_faster():
    """the hi-hat alone takes clearly less time on 4 threads than on 1: its rows were split (measured: 0.63x)"""
    import time

    def best(n):
        times = []
        for again in range(2):
            score = dict(hihat_alone(2), seed=100 + again)   # (one not rendered yet)
            t = time.perf_counter()
            render_bytes(score, n)
            times.append(time.perf_counter() - t)
        return min(times)
    t1, t4 = best(1), best(4)
    assert t4 < 0.8 * t1, f'4 threads {t4:.2f} s vs 1 thread {t1:.2f} s'


def test_same_for_any_threads_gpu():
    """the GPU's pieces (their rings, read back) mixed with the CPU's: the threads change nothing there either"""
    score = R.SCORES['groove']
    ref, _ = render_bytes(score, 1, 'gpu')
    out, _ = render_bytes(score, THREADS[-1], 'gpu')
    differ = [p for p in sorted(ref) if out.get(p) != ref[p]]
    assert not differ, f'GPU: with {THREADS[-1]} threads {differ} differ from one thread\'s'


CREW_TEST = R.ROOT / 'build-native' / ('crew_test.exe' if os.name == 'nt' else 'crew_test')


@pytest.mark.skipif(not CREW_TEST.exists(), reason='needs build-native/crew_test')
@pytest.mark.parametrize('run', range(5))
def test_late_helper_sits_the_batch_out(run):
    """a helper that joins after the owner has counted a batch's parts, before it is offered, takes no part in it and
    takes part in the next (runtime/test/crew.cpp holds that window open; without the check the barrier hangs)"""
    with cores(3):
        r = subprocess.run([str(CREW_TEST)], capture_output=True, text=True, timeout=60)
    assert r.returncode == 0 and r.stdout.rstrip().endswith(('ok', 'fewer than 3 CPUs')), r.stdout + r.stderr


SEATS_TEST = CREW_TEST.with_name(CREW_TEST.name.replace('crew', 'seats'))


@pytest.mark.skipif(not SEATS_TEST.exists(), reason='needs build-native/seats_test')
@pytest.mark.alone
def test_a_core_each():
    """two threads in Pool::onOwnCore at once are kept to two cores, and may run anywhere again after it, an exception
    included (runtime/test/seats.cpp)"""
    r = subprocess.run([str(SEATS_TEST)], capture_output=True, text=True, timeout=60)
    assert r.returncode == 0 and r.stdout.rstrip().endswith(('ok', 'fewer than 4 CPUs', 'only on Windows')), r.stdout + r.stderr
