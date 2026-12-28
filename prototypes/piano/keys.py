"""Every recorded note: pitch, stretch (B), fades and loudness, for the strings' shapes across the keyboard."""
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

import measure as M

NAMES = [(n, 21 + 3 * i) for i, n in enumerate(f'{p}{o}' for o, p in [(0, 'A')] + [(o, p) for o in range(1, 8) for p in ('C', 'D#', 'F#', 'A')] + [(8, 'C')])]


def stretch(m, midi):
    """f0 and B from the overtones, found one after another, each from where the last ones say it is"""
    hz = 440 * 2**((midi - 69) / 12)
    n = 1 << 16
    s = m[2400:2400 + n]
    s = np.r_[s, np.zeros(n - len(s))]
    X = np.abs(np.fft.rfft(s * np.hanning(n), 4 * n))
    df = 48000 / 4 / n
    best = None
    for B0 in np.geomspace(3e-5, 3e-2, 40):   # a comb over B, then a fit to the peaks
        k = np.arange(1, min(40, int(15000 / hz)) + 1)
        f = k * hz * np.sqrt(1 + B0 * k * k)
        f = f[f < 15000]
        i = (f / df).astype(int)
        w = np.maximum(3, (.004 * i).astype(int))
        v = np.mean([np.log(X[a - b:a + b + 1].max() + 1e-6) - np.log(np.median(X[max(0, a - 12 * b):a + 12 * b]) + 1e-6) for a, b in zip(i, w)])
        if best is None or v > best[0]:
            best = (v, B0)
    f0, B = hz, best[1]
    for r in (.012, .006, .004):
        K, G, W = [], [], []
        for k in range(1, 41):
            g = k * f0 * np.sqrt(1 + B * k * k)
            if g > 15000:
                break
            i = int(g / df)
            w = max(4, int(r * i))
            j = i - w + int(np.argmax(X[i - w:i + w + 1]))
            a, b, c = np.log(X[j - 1:j + 2] + 1e-9)
            up = np.log(X[j] / (np.median(X[max(0, i - 8 * w):i + 8 * w]) + 1e-9) + 1e-9)
            if up > 2.5:
                K.append(k), G.append((j + .5 * (a - c) / (a - 2 * b + c)) * df), W.append(1.0)
        K, G = np.array(K), np.array(G)
        if len(K) < 2:
            break
        y = (G / K)**2
        c = np.polyfit(K**2, y, 1, w=1 / K)
        f0, B = float(np.sqrt(max(c[1], 1))), float(max(c[0] / c[1], 1e-6))
    err = float(np.sqrt(np.mean((1200 * np.log2(G / (K * f0 * np.sqrt(1 + B * K * K))))**2))) if len(K) else 99
    return f0, B, len(K), err


def one(j):
    name, midi = j
    x = M.take(f'{name}v10')
    for v in (4, 16):
        M.take(f'{name}v{v}')
    y = x[M.onset(x):]
    y = np.r_[y, np.zeros((max(0, 5 * 48000 - len(y)), 2))]
    m = y.mean(1)
    f0, B, n, err = stretch(m, midi)
    fa = [M.fades(m, k * f0 * np.sqrt(1 + B * k * k), ((.05, .5), (1.5, 4))) for k in (1, 2, 4)]
    e = lambda a, b: 10 * np.log10(np.mean(y[int(a * 48000):int(b * 48000)]**2) + 1e-14)
    return dict(name=name, midi=midi, f0=f0, B=B, found=n, cents=1200 * np.log2(f0 / (440 * 2**((midi - 69) / 12))), err=err,
                fast=[round(float(f[0])) for f in fa], slow=[round(float(f[1])) for f in fa], loud=e(0, .4), fall=[round(e(t, t + .2) - e(0, .2)) for t in (.5, 1, 2, 4)],
                pan=float(10 * np.log10(np.mean(y[:19200, 0]**2) / np.mean(y[:19200, 1]**2))))


if __name__ == '__main__':
    with ProcessPoolExecutor(15) as ex:
        R = list(ex.map(one, NAMES))
    for r in R:
        print(f"{r['name']:4s} f0 {r['f0']:8.2f} ({r['cents']:+5.1f} c) B {r['B']:.2e} from {r['found']:2d} (off {r['err']:.1f} c)  {r['loud']:6.1f} dB L-R {r['pan']:+5.1f}  fades 1,2,4: first {r['fast']} later {r['slow']}  whole {r['fall']}")
    Path(__file__).with_name('keys.json').write_text(json.dumps(R))
