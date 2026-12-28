"""The GPU's references (docs/native.md, step 0's, for the GPU: step 9): what the engine sounds like on the GPU, kept
as 24-bit WAVs in test/reference/renders/gpu, as test/reference/renders.js keeps the CPU's:

    <piece>.wav   each grid piece alone (its stem of the kit played together), struck once at 50 ms, 1 s long
    groove.wav    examples/groove.json on the GPU, the whole mix, its other pieces on the CPU

rendered by the native runtime (build-native/resonant-render --backend gpu). A stem can peak above 1: each file is
written scaled down by a power of two where it would clip, the factors in scales.json. Another GPU, or another
driver, rounds differently, so test_gpu.py compares with tolerances.

    uv run python test/native/gpu_references.py    rewrite them from this build and this GPU
"""
import json
import math
import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np

import renders as R

DIR = R.ROOT / 'test' / 'reference' / 'renders' / 'gpu'
RATE = 48000


PIECES = ['crash', 'drum', 'hihat', 'ride']   # those with a GPU engine: the ones kept
# what is played: the others too, on the CPU beside them (each stroke draws from the session's random numbers in turn, so
# without theirs the hi-hat's and the ride's would land differently from the recorded ones)
KIT = ['bass', 'crash', 'drum', 'floor', 'guitar', 'hihat', 'kick', 'ride', 'snare', 'tom1', 'tom2']


def play(piece, t):
    """what each kind of piece plays (renders.js playOf): a stroke, a note, a chord"""
    if piece == 'bass':
        return {'t': t, 'piece': piece, 'gesture': 'note', 'on': True, 'pitch': 40, 'vel': 0.9}
    if piece == 'guitar':
        return {'t': t, 'piece': piece, 'gesture': 'chord', 'on': True, 'frets': [0, 2, 2, 1, 0, 0], 'vel': 0.9}
    return {'t': t, 'piece': piece, 'gesture': 'strike', 'vel': 1}


def gpu_render(score):
    """{ 'mix': (2, N), piece: (N,) } on the GPU; None when there is none"""
    d = Path(tempfile.mkdtemp(prefix='resonant-'))
    try:
        (d / 'stems').mkdir()
        (d / 'score.json').write_text(json.dumps(score), encoding='utf-8')
        r = subprocess.run([str(R.EXE), str(d / 'score.json'), str(d / 'out.wav'), '--stems', str(d / 'stems'), '--backend', 'gpu'],
                           capture_output=True, text=True, timeout=600)
        if r.returncode == 1 and 'no GPU' in r.stderr:
            return None
        assert r.returncode == 0, r.stderr
        out = {'mix': R.read_wav(d / 'out.wav')}
        for f in (d / 'stems').glob('*.wav'):
            out[f.stem] = R.read_wav(f)[0]
        return out
    finally:
        shutil.rmtree(d, ignore_errors=True)


def render_all():
    """every reference rendered now: { name: (channels, N) }, or None without a GPU"""
    kit = gpu_render({'rate': RATE, 'seconds': 1, 'seed': 1, 'kit': {p: {} for p in KIT}, 'events': [play(p, 0.05) for p in KIT]})
    if kit is None:
        return None
    out = {p: kit[p][None, :] for p in PIECES}
    groove = json.loads((R.ROOT / 'examples' / 'groove.json').read_text(encoding='utf-8'))
    out['groove'] = gpu_render({**groove, 'backend': 'gpu'})['mix']
    return out


def write(name, ch, scales):
    peak = float(np.abs(ch).max())
    g = 2.0 ** math.ceil(math.log2(peak)) if peak >= 1 else 1.0
    scales[name] = g
    q = np.clip(np.round(ch.T / g * 8388607), -8388608, 8388607).astype('<i4')
    pcm = np.frombuffer(q.tobytes(), dtype=np.uint8).reshape(-1, 4)[:, :3].tobytes()
    C, n = ch.shape[0], len(pcm)
    head = (b'RIFF' + (36 + n).to_bytes(4, 'little') + b'WAVEfmt ' + (16).to_bytes(4, 'little') + (1).to_bytes(2, 'little')
            + C.to_bytes(2, 'little') + RATE.to_bytes(4, 'little') + (RATE * C * 3).to_bytes(4, 'little')
            + (C * 3).to_bytes(2, 'little') + (24).to_bytes(2, 'little') + b'data' + n.to_bytes(4, 'little'))
    (DIR / f'{name}.wav').write_bytes(head + pcm)


def load(name):
    """a reference: (channels, N) float64, its scale undone"""
    b = (DIR / f'{name}.wav').read_bytes()
    C = int.from_bytes(b[22:24], 'little')
    raw = np.frombuffer(b[44:], dtype=np.uint8).reshape(-1, 3)
    v = (raw[:, 0].astype(np.int32) | (raw[:, 1].astype(np.int32) << 8) | (raw[:, 2].astype(np.int32) << 16))
    v = np.where(v >= 1 << 23, v - (1 << 24), v)
    g = json.loads((DIR / 'scales.json').read_text(encoding='utf-8')).get(name, 1.0)
    return v.reshape(-1, C).T.astype(np.float64) / 8388607 * g


def names():
    return PIECES + ['groove']


if __name__ == '__main__':
    refs = render_all()
    if refs is None:
        raise SystemExit('no GPU: nothing recorded')
    DIR.mkdir(parents=True, exist_ok=True)
    scales = {}
    for name, ch in refs.items():
        write(name, ch, scales)
    (DIR / 'scales.json').write_text(json.dumps(scales, indent=1) + '\n', encoding='utf-8')
    print(f'{len(refs)} references in {DIR}')
