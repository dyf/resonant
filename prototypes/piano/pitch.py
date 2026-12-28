"""Each note's pitch in the clips that were sent: overtone by overtone, ours against real, and how loud each is."""
import json
import sys
from pathlib import Path

import numpy as np

import piano7 as P

H = Path(__file__).parent
tag = sys.argv[1]
NOTES = [('A0', 1), ('C2', 16), ('D#3', 31), ('C4', 40), ('A4', 49), ('F#5', 58), ('D#6', 67), ('C7', 76), ('F#7', 82)]
K = {r['name']: r for r in json.loads((H / 'keys.json').read_text())}
n = 1 << 16


def clip(p):
    return np.frombuffer(p.read_bytes()[44:], '<i2').reshape(-1, 2).mean(1) / 32768


def spec(x):
    x = x[2400:2400 + n]
    return np.abs(np.fft.rfft(x * np.hanning(len(x)), 4 * n))


def peak(X, f):
    df = 48000 / 4 / n
    i, w = int(f / df), max(5, int(.02 * f / df))
    j = i - w + int(np.argmax(X[i - w:i + w + 1]))
    a, b, c = np.log(X[j - 1:j + 2] + 1e-9)
    return (j + .5 * (a - c) / (a - 2 * b + c)) * df, 20 * np.log10(X[j] + 1e-9)


for how in ('soft', 'hard'):
    R, O = (clip(H / 'clips' / f'{tag}-nine-notes-{how}-{w}.wav') for w in ('REAL', 'OURS'))
    print(how)
    for i, (name, key) in enumerate(NOTES):
        a = int(1.9 * 48000)
        X, Y = spec(R[i * a:(i + 1) * a]), spec(O[i * a:(i + 1) * a])
        f0, B = K[name]['f0'], K[name]['B']
        k = np.arange(1, 13)
        f = k * f0 * np.sqrt(1 + B * k * k)
        f = f[f < 15000]
        r, o = np.array([peak(X, q) for q in f]), np.array([peak(Y, q) for q in f])
        c, hz, L, b, mu = P.strings(key)
        print(f'{name:4s} real f0 {f0:7.2f} model string {hz:7.2f} ({1200 * np.log2(hz / f0):+5.1f} c)')
        print('     cents off  ', *[f'{q:5.0f}' for q in 1200 * np.log2(o[:, 0] / r[:, 0])])
        print('     real level ', *[f'{q:5.0f}' for q in r[:, 1] - r[:, 1].max()])
        print('     our level  ', *[f'{q:5.0f}' for q in o[:, 1] - o[:, 1].max()])
