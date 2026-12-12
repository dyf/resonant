"""The native renderer's voice threads (docs/native.md, step 6): the voices render side by side, each block, and are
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

pytestmark = pytest.mark.skipif(not R.EXE.exists(), reason='needs the native runtime: cmake --build build-native')
THREADS = sorted({1, 2, max(os.cpu_count() or 1, 3)})


def render_bytes(score, threads, backend=None):
    """{ 'mix': bytes, piece: bytes } and stderr, by resonant-render with this many threads"""
    d = Path(tempfile.mkdtemp(prefix='resonant-'))
    try:
        (d / 'stems').mkdir()
        (d / 'score.json').write_text(json.dumps(score), encoding='utf-8')
        cmd = [str(R.EXE), str(d / 'score.json'), str(d / 'out.wav'), '--stems', str(d / 'stems'), '--threads', str(threads)]
        if backend:
            cmd += ['--backend', backend]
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


def test_same_for_any_threads_gpu():
    """the GPU's pieces (their rings, read back) mixed with the CPU's: the threads change nothing there either"""
    score = R.SCORES['groove']
    ref, _ = render_bytes(score, 1, 'gpu')
    out, _ = render_bytes(score, THREADS[-1], 'gpu')
    differ = [p for p in sorted(ref) if out.get(p) != ref[p]]
    assert not differ, f'GPU: with {THREADS[-1]} threads {differ} differ from one thread\'s'
