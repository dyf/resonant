"""Fit the one note to the recorded middle C at three strengths: one piano, and a hammer speed each."""
import os
for v in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS'):
    os.environ[v] = '1'
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, r'C:\Users\dfeng\Workspace\rs-docs')
from fit.loss import DRUM, RING, Target
from fit.search import Param as Q, cma

import measure as M
import piano as P1

FS, SEC, LAYERS = 48000, 5.0, (4, 10, 16)
PARAMS = [
    Q('hz', 261.2, 261.8, 'measured'),
    Q('L', 0.60, 0.72, 'a middle C string of a 2 m grand'),
    Q('d', 0.95e-3, 1.10e-3, 'wire gauges 15 to 18'),
    Q('detune1', -3, 3, 'cents: what a tuner leaves', log=False), Q('detune2', -3, 3, 'the same', log=False),
    Q('s0', 0.001, 0.15, 'the ends: next to nothing, or the slow stage would be faster'),
    Q('eta', 1e-4, 4e-3, "steel where it bends"), Q('Q', 3e3, 5e4, 'steel wire'),
    Q('others', 0.03, 1.0, 'how much of the bridge by the note the other strings feel'), Q('othersLoss', 0.5, 40.0, 'short lengths, some of them felted'),
    Q('behind', 0.1, 1.5, 'the same, of the lengths behind it'),
    Q('lever', 0.003, 0.6, 'a bridge 3 cm tall on a board that bends: a tenth or so'), Q('longQ', 30, 1500, 'steel, held at the ends by wood'),
    Q('knock', 0.003, 1.0, 'the part of the blow on the key bed the case hands on'), Q('knockMs', 1.5, 20.0, 'felt under the key'), Q('knockAt', 0.0, 8.0, 'the key bottoms about when the hammer strikes', log=False),
    Q('split', 1e-5, 2e-3, 'up and down against sideways'), Q('lean', 0.01, 0.6, 'how much of sideways the bridge follows'),
    Q('tilt', 0.01, 0.35, 'how much of the blow goes sideways'),
    Q('Mh', 6e-3, 11e-3, 'hammers: 11 g in the bass to 4 g in the treble'), Q('K', 3e8, 5e10, 'felt, measured by several'), Q('p', 2.0, 3.5, 'the same', log=False),
    Q('felt', 0.01, 1.0, 'what the felt loses, s/m'), Q('at', 0.10, 0.135, 'an eighth of the string, or a little less'), Q('width', 0.002, 0.018, 'a hammer tip'),
    Q('plateX', 1.1, 1.5, 'a 2 m grand'), Q('plateY', 1.2, 1.9, 'the same'), Q('thick', 0.006, 0.0105, 'spruce, 6 to 10 mm'),
    Q('Ex', 0.8e10, 1.6e10, 'spruce along the grain'), Q('Ey', 0.4e10, 1.6e10, 'across it, with the ribs'), Q('rho', 380, 560, 'spruce with its ribs'),
    Q('eta0', 0.005, 0.05, 'spruce, 1 to 3 %, and what it sounds away'), Q('eta1', 0.0003, 0.03, 'and more of it higher up'), Q('bridgeKg', 0.05, 5.0, "the bridge's own weight by the string"),
    Q('bx', 0.25, 0.9, 'where the long bridge is', log=False), Q('by', 0.3, 1.1, 'the same', log=False),
    Q('mx', 0.1, 1.0, 'two microphones over the strings', log=False), Q('my', 0.1, 1.2, 'the same', log=False), Q('gap', 0.1, 0.7, 'between them'), Q('mz', 0.17, 0.5, '12 cm over the strings, those 5 to 20 over the board'),
    *(Q(f'vel{i}', lo, hi, 'a hammer: 0.3 m/s soft to 6 m/s') for i, lo, hi in ((4, .4, 3.0), (10, .8, 4.5), (16, 1.5, 7.0))),
]
HOP = 4800
W = np.hanning(HOP)


def tracks(x, f):
    """each overtone's level by tenths of a second, dB; x (n, 2)"""
    n = len(x) // HOP
    t = np.arange(HOP) / FS
    E = np.exp(-2j * np.pi * np.outer(f, t)) * W
    return np.stack([20 * np.log10(np.abs(x[:n * HOP, c].reshape(n, HOP) @ E.T) / W.sum() * 2 + 1e-9) for c in (0, 1)])   # ear, time, overtone


BANDS = ((40, 100), (100, 220), (300, 480), (570, 1000), (1000, 2000), (2000, 4000), (4000, 8000))
FAR = np.min(np.abs(np.fft.rfftfreq(1 << 15, 1 / 48000)[:, None] - np.array([n * 261.48 * np.sqrt((1 + 2.92e-4 * n * n) / (1 + 2.92e-4)) for n in range(1, 31)])[None]), 1) > 40


def between(x):
    """dB between the tones, by band and stretch of time, against the first 0.3 s of the whole; x from the onset"""
    g, q, out = 10 * np.log10(np.mean(x[:14400]**2) + 1e-20), np.fft.rfftfreq(1 << 15, 1 / 48000), []
    for a, b in ((0, .1), (.1, .3), (.3, .8)):
        z = x[int(a * 48000):int(b * 48000)].mean(1)
        S = np.abs(np.fft.rfft(z * np.hanning(len(z)), 1 << 15))**2 / len(z) / 12
        out.append([10 * np.log10(S[(q >= lo) & (q < hi) & FAR].sum() + 1e-14) - g for lo, hi in BANDS])
    return np.array(out)


def prepare():
    out = []
    for i in LAYERS:
        x = M.take(f'C4v{i}')
        a = M.onset(x)
        x = x[max(0, a - 48):][:int(SEC * FS)]
        p = M.partials(x.mean(1), 261.48, 2.92e-4, 15)
        f = p[:, 0]
        T = tracks(x, f)
        out.append((f, T, between(x), Target([x[:, 1], x[:, 0]], low=125.0, heard=1.4, lone=DRUM, fade=RING)))
    return out


DATA = None


def values(u):
    return {p.id: p.value(a) for p, a in zip(PARAMS, u)}


def sounds(v, seconds=SEC, layers=LAYERS):
    g = {k: a for k, a in v.items() if not k.startswith('vel')}
    out = []
    for i in layers:
        x = P1.note(g, v[f'vel{i}'], seconds)
        out.append(x)
    return out


def parts(v):
    global DATA
    if DATA is None:
        DATA = prepare()
    X = sounds(v)
    if any(not np.abs(x).max() > 0 for x in X):
        return dict(cost=1e3)
    d, w, near, wash = [], [], [], []
    for x, (f, T, B, target) in zip(X, DATA):
        a = M.onset(x)
        x = np.r_[x[max(0, a - 48):], np.zeros((max(0, a - 48), 2))]
        t = tracks(x, f)
        wash.append(float(np.sqrt(np.mean(np.clip(between(x) - B, -25, 25)**2))))
        top = T.max()
        n = min(t.shape[1], T.shape[1])
        t, r = t[:, :n], T[:, :n]
        d.append((t, np.maximum(r, top - 62), top))
        w.append(10**(.015 * (np.maximum(r, top - 62) - top)) * (1 / (np.arange(n) + 6))[None, :, None])
        near.append(target(x[:, 1]))
    g = np.median(np.concatenate([(r - t)[w1 > .02 * w1.max()] for (t, r, _), w1 in zip(d, w)]))   # one gain for all: the microphones'
    e = [np.sum(w1 * np.clip(np.maximum(t + g, top - 62) - r, -25, 25)**2) / w1.sum() for (t, r, top), w1 in zip(d, w)]
    tr = float(np.sqrt(np.mean(e)))
    return dict(cost=float(np.mean(near)) + tr / 6 + float(np.mean(wash)) / 6, near=near, wash=wash, tracks=[float(np.sqrt(q)) for q in e], gain=float(g))


def cost(u):
    try:
        return parts(values(u))['cost']
    except Exception as err:   # (a place the engine won't take)
        return 1e3


if __name__ == '__main__':
    seed, tries, workers = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3])
    start = dict(P1.DEFAULT, **{k: a for k, a in json.loads(Path(__file__).with_name('fit2-1.json').read_text()).items() if k not in ('s0', 'eta', 's2')})
    start = json.loads(Path(__file__).with_name('fit5-1.json').read_text()) | dict(others=.8, othersLoss=6.0, eta0=.018, knock=.15, knockMs=3.0, lever=.03, longQ=200., thick=.009)
    u0 = np.array([p.place(start[p.id]) for p in PARAMS])
    t0 = time.time()
    with ProcessPoolExecutor(workers) as ex:
        last = [0]

        def say(n, low):
            if n - last[0] >= tries // 10:
                last[0] = n
                print(f'seed {seed}: {n} tries, {time.time() - t0:.0f} s, {low:.3f}', flush=True)

        best, low, made = cma(lambda X: list(ex.map(cost, X)), u0, tries, size=20, seed=seed, sigma=0.15, say=say)
    v = values(best)
    print(f'seed {seed}: from {cost(u0):.3f} to {low:.3f} in {made} tries, {time.time() - t0:.0f} s', parts(v))
    print({k: float(f'{a:.4g}') for k, a in v.items()})
    print('at a limit:', [p.id for p in PARAMS if p.at_limit(v[p.id])])
    Path(__file__).with_name(f'fit6-{seed}.json').write_text(json.dumps(v))
