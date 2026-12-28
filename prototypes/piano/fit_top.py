"""The top alone: the values only keys above middle C use, on the notes from A4 up, everything else and the gain held"""
import os
for q in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS'):
    os.environ[q] = '1'
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

import fit10 as F

H = Path(__file__).parent
V = json.loads((H / 'fit10-1.json').read_text())
GAIN = 9.8
TOP = ('A4', 'F#5', 'D#6', 'C7', 'F#7')
FREE = [p for p in F.PARAMS if p.id in ('MhTop', 'FTop', 'pTop', 'atTop', 'longX2', 'longY2')]


def score(v):
    if F.DATA is None:
        F.DATA = {k: d for k, d in F.prepare().items() if k[0] in TOP}
    R = {}
    for (name, layer), (key, f0, T, B, real, target) in F.DATA.items():
        x = F.sound(v, key, layer)
        if not np.abs(x).max() > 0:
            return 1e3, {}
        w, l = F.between(x, f0) - B, F.levels(x) - T - GAIN
        e, c = F.off_by(F.tones(x, f0), real)
        r = lambda d: float(np.sqrt(np.nanmean(np.clip(d, -25, 25)**2)))
        R[name, layer] = (target(x[:, 1]), r(w), r(l), e, c, float(l[0]))
    a = np.array(list(R.values()))
    return float((a[:, 0] + a[:, 1] / 6 + a[:, 2] / 4 + a[:, 3] / 5 + a[:, 4] / 4).mean()), R


def cost(u):
    try:
        return score(V | {p.id: p.value(a) for p, a in zip(FREE, u)})[0]
    except Exception:
        return 1e3


if __name__ == '__main__':
    old = json.loads((H / 'fit8-1.json').read_text())
    t = time.time()
    with ProcessPoolExecutor(22) as ex:
        # which shared values cost the top: each group put back to what the approved clips had
        G = dict(none=(), losses=('s0', 'eta', 'Q', 'spread', 'split'), sideways=('lean', 'tilt'), others=('others', 'othersLoss', 'behind'), knock=('knock', 'knockMs', 'knockAt'),
                 frame=('frame',), felt=('felt', 'width'), pull=('lever', 'longQ'), mics=('mx', 'my', 'gap', 'mz'), hammer=('MhTop', 'FTop', 'pTop', 'atTop'), loss=('eta0', 'eta1'), bridge=('bridgeKg',))
        for k, (c, R) in zip(G, ex.map(score, [V | {q: old[q] for q in g} for g in G.values()])):
            print(f'{k:9s} back: {c:.2f}  near', {f'{a[0]}v{a[1]}': round(r[0], 1) for a, r in R.items()})
        print(f'{time.time() - t:.0f} s', flush=True)
        best, low, made = F.cma(lambda X: list(ex.map(cost, X)), np.array([p.place(V[p.id]) for p in FREE]), int(sys.argv[1]), size=22, seed=1, sigma=.25)
    v = V | {p.id: p.value(a) for p, a in zip(FREE, best)}
    (H / 'fit10-top.json').write_text(json.dumps(v))
    print(f'top alone: {score(V)[0]:.3f} to {low:.3f} in {made}, {time.time() - t:.0f} s', {p.id: float(f'{v[p.id]:.4g}') for p in FREE}, 'at a limit', [p.id for p in FREE if p.at_limit(v[p.id])])
    for k, r in score(v)[1].items():
        print(f'  {k[0]:4s} v{k[1]:<2d} near {r[0]:.2f} wash {r[1]:.1f} loud {r[2]:.1f} overtones {r[3]:.1f} dB {r[4]:.1f} cents, start {r[5]:+.1f}')
