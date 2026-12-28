"""The recorded middle C: pitch, stretch, each overtone's level and decay, by how hard it was struck."""
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, r'C:\Users\dfeng\Workspace\rs-docs')
from fit.flac import flac

D = Path(r'C:\Users\dfeng\Workspace\resonant\recordings\salamander')
S = next(D.glob('Salamander*/samples'))
OUT = D / 'cut'
SECONDS = 8


def take(name):
    OUT.mkdir(exist_ok=True)
    p = OUT / (name + '.npy')
    if not p.exists():
        x, fs = flac((S / (name + '.flac')).read_bytes())
        assert fs == 48000, fs
        np.save(p, x[:SECONDS * fs].astype(np.float32))
    return np.load(p).astype(float)


def onset(x):
    e = np.abs(x).max(1)
    return int(np.argmax(e > .02 * e.max()))


def partials(x, f0, B, count=24, n=1 << 16):
    """each overtone's pitch, from the first 1.4 s"""
    X = np.abs(np.fft.rfft(x[2400:2400 + n] * np.hanning(n), 4 * n))
    out = []
    for i in range(1, count + 1):
        g = i * f0 * np.sqrt(1 + B * i * i)
        k = int(g * 4 * n / 48000)
        r = int(max(6, .012 * k))
        j = k - r + int(np.argmax(X[k - r:k + r]))
        out.append((j * 48000 / 4 / n, 20 * np.log10(X[j] / n * 4)))
    return np.array(out)


def fades(x, f, at=((.05, .5), (1.5, 5))):
    """dB a second of one overtone, at first and later"""
    m = 4800
    t = np.arange(len(x) // m * m) / 48000
    z = (x[:len(t)] * np.exp(-2j * np.pi * f * t)).reshape(-1, m) @ np.hanning(m)
    v, c = 20 * np.log10(np.abs(z) + 1e-12), (np.arange(len(z)) + .5) / 10
    return [np.polyfit(c[(c > a) & (c < b)], v[(c > a) & (c < b)], 1)[0] for a, b in at]


if __name__ == '__main__':
    layers = (1, 4, 7, 10, 13, 16)
    with ProcessPoolExecutor(6) as ex:
        X = list(ex.map(take, [f'C4v{i}' for i in layers]))
    for i, x in zip(layers, X):
        a = onset(x)
        y = x[a:]
        m = y.mean(1)
        p = partials(m, 261.6, 4e-4)
        k = np.arange(1, len(p) + 1)
        good = p[:, 1] > p[:, 1].max() - 60
        c = np.polyfit(k[good]**2, (p[good, 0] / k[good])**2, 1)
        f = [fades(m, q) for q in p[:8, 0]]
        lev = 10 * np.log10(np.mean(y[:19200]**2))
        print(f'v{i}: onset {a / 48:.0f} ms, peak {np.abs(y).max():.3f}, {lev:.1f} dB, L-R {10 * np.log10(np.mean(y[:19200, 0]**2) / np.mean(y[:19200, 1]**2)):.1f} dB;'
              f' f0 {np.sqrt(c[1]):.2f}, B {c[0] / c[1]:.2e}')
        print('   levels', np.round(p[:, 1] - p[:, 1].max()).astype(int))
        print('   fades at first', np.round([q[0] for q in f]).astype(int), 'later', np.round([q[1] for q in f]).astype(int))
        print('   whole', [round(10 * np.log10(np.mean(y[int(t * 48000):int((t + .1) * 48000)]**2)) - lev, 1) for t in (0, .1, .3, .6, 1, 2, 4, 6)])
