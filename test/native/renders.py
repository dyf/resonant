"""Scores rendered by the C++ runtime built natively (build-native/resonant-render) and built by Emscripten (its test
build in Node: test/native/wasm_render.mjs), and how far apart each piece's stem is (docs/native.md, step 3).

    uv run python test/native/renders.py    # prints each stem's errors
"""
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

import kernels as K
from together import cores, once, rendered

ROOT = Path(__file__).resolve().parents[2]
EXE = ROOT / 'build-native' / ('resonant-render.exe' if sys.platform == 'win32' else 'resonant-render')


def hit(t, piece, vel=1, **more):
    return {'t': t, 'piece': piece, 'gesture': 'strike', 'vel': vel, **more}


def note(t, piece, pitch, on=True, **more):
    return {'t': t, 'piece': piece, 'gesture': 'note', 'on': on, 'pitch': pitch, **more}


# the groove (every drum, the bass), and the toms, ride, shaped drum and guitar with settings changed mid-score
SCORES = {
    'groove': json.loads((ROOT / 'examples' / 'groove.json').read_text(encoding='utf-8')),
    'more': {
        'seconds': 3, 'seed': 4,
        'kit': {'tom1': {}, 'floor': {}, 'ride': {'hard': 0.3}, 'drum': {'shape': 'star'}, 'guitar': {}},
        'events': [
            hit(0, 'tom1'), hit(0.3, 'floor', 0.8), hit(0.6, 'ride', 0.7), hit(0.9, 'drum'),
            {'t': 0, 'piece': 'guitar', 'gesture': 'chord', 'on': True, 'frets': [None, 3, 2, 0, 1, 0], 'vel': 0.8},
            {'t': 1.0, 'piece': 'guitar', 'gesture': 'chord', 'on': False},
            {'t': 1.1, 'piece': 'drum', 'set': {'tension': 0.8}}, hit(1.2, 'drum', 0.6),
            {'t': 1.3, 'piece': 'tom1', 'set': {'tension': 0.8}}, hit(1.35, 'tom1'),
            note(1.4, 'guitar', 64, vel=0.9), {'t': 1.6, 'piece': 'guitar', 'gesture': 'bend', 'semis': 1},
            note(1.8, 'guitar', 67), note(2.0, 'guitar', 67, on=False), note(2.2, 'guitar', 64, on=False),
            hit(2.3, 'ride', 0.9),
        ],
    },
}


def read_wav(path):
    """The float32 channels of a WAV file (format 3), as wavBytes writes them."""
    return wav(Path(path).read_bytes())


def wav(b):
    C = int.from_bytes(b[22:24], 'little')
    return np.frombuffer(b[44:], dtype='<f4').reshape(-1, C).T


def run(*cmd, threads=1, **more):
    """a command, when the cores it uses are free"""
    with cores(threads):
        return subprocess.run([str(c) for c in cmd], **{'capture_output': True, 'text': True, 'cwd': ROOT, **more})


@once
def files(score, threads=1):
    """resonant-render's files for a score, { 'mix': bytes, piece: bytes }, and what it said"""
    d = Path(tempfile.mkdtemp(prefix='resonant-'))
    try:
        (d / 'stems').mkdir()
        (d / 'score.json').write_text(json.dumps(score), encoding='utf-8')
        r = run(EXE, d / 'score.json', d / 'out.wav', '--stems', d / 'stems', '--threads', threads, threads=threads)
        assert r.returncode == 0, r.stderr
        return {'mix': (d / 'out.wav').read_bytes(), **{f.stem: f.read_bytes() for f in (d / 'stems').glob('*.wav')}}, r.stderr
    finally:
        shutil.rmtree(d, ignore_errors=True)


@once
def whole(name, seconds):
    """a score of SCORES, its first seconds rendered in one go by the Python module, with its stems"""
    import resonant
    return rendered(resonant.Session(threads=1).load_score(dict(SCORES[name], seconds=seconds)), stems=True)


def render(score, native):
    """{ 'mix': (2, N), piece: (N,) } for a score, by the native runtime or the WebAssembly one."""
    d = Path(tempfile.mkdtemp(prefix='resonant-'))
    try:
        (d / 'stems').mkdir()
        (d / 'score.json').write_text(json.dumps(score), encoding='utf-8')
        if native:
            for p, b in files(score)[0].items():
                (d / 'out.wav' if p == 'mix' else d / 'stems' / f'{p}.wav').write_bytes(b)
        else:
            run('node', ROOT / 'test' / 'native' / 'wasm_render.mjs', d / 'score.json', d / 'out.wav', d / 'stems', check=True)
        out = {'mix': read_wav(d / 'out.wav')}
        for f in (d / 'stems').glob('*.wav'):
            out[f.stem] = read_wav(f)[0]
        if os.environ.get('RESONANT_KEEP_RENDERS'):   # CI keeps them when a test fails, to compare across platforms
            tag = hashlib.sha1(json.dumps(score, sort_keys=True).encode()).hexdigest()[:8]
            shutil.copytree(d, Path(os.environ['RESONANT_KEEP_RENDERS']) / f"{tag}-{'native' if native else 'wasm'}",
                            dirs_exist_ok=True)
        return out
    finally:
        shutil.rmtree(d, ignore_errors=True)


def onset_db(ref, x, ms=20, rate=48000):
    """the waveform error over the first ms after each stroke's onset (before chaos has grown), dB below the
    reference's energy there; the worst stroke"""
    n = int(ms * rate / 1000)
    thr = 0.05 * np.abs(ref).max()
    loud = np.abs(ref) > thr
    worst, i = -np.inf, 0
    while i < len(ref):
        if not loud[i]:
            i += 1
            continue
        a, b = ref[i:i + n].astype(np.float64), x[i:i + n].astype(np.float64)
        worst = max(worst, float(K.db(np.sum((b - a) ** 2) / np.sum(a ** 2))))
        i += n
        # past this stroke: on to the next rise (a stroke later than this one's onset by 50 ms at least)
        while i < len(ref) and np.abs(ref[i:i + n]).max(initial=0) > 0.5 * thr:
            i += n
    return worst


def compare(a, b):
    """each stem's errors: { piece: { onset, waveform, spectrum, envelope } }"""
    out = {}
    for p in sorted(a):
        if p == 'mix':
            continue
        ref, x = a[p], b[p]
        e = K.band_error(ref, x)
        out[p] = {'onset': onset_db(ref, x), 'waveform': K.waveform_db(ref, x), **e}
    ref, x = a['mix'].mean(0), b['mix'].mean(0)
    out['mix'] = {'onset': onset_db(ref, x), 'waveform': K.waveform_db(ref, x), **K.band_error(ref, x)}
    return out


if __name__ == '__main__':
    for name, score in SCORES.items():
        a, b = render(score, False), render(score, True)
        assert sorted(a) == sorted(b), (sorted(a), sorted(b))
        for p, e in compare(a, b).items():
            print(f"{name:7s} {p:7s} onset {e['onset']:7.1f} dB  waveform {e['waveform']:7.1f} dB  "
                  f"spectrum {e['spectrum']:5.2f} dB  envelope {e['envelope']:5.2f} dB")
