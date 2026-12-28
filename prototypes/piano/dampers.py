"""the dampers from ten recorded releases, everything else held"""
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
import fit_keyboard as F
H = Path(__file__).parent
V = json.loads((H / 'keyboard.json').read_text())
V.pop('damper', None)
KEYS = {'A0': 1, 'F#1': 10, 'C2': 16, 'A2': 25, 'D#3': 31, 'C4': 40, 'F#4': 46, 'A4': 49, 'C5': 52, 'F#5': 58, 'C6': 64, 'D#6': 67}
FREE = [p for p in F.PARAMS if p.id in ('feltLow', 'feltMid', 'feltTop', 'damperAt', 'damperLong', 'land')]
def one(j):
    v, name = j
    y = F.M.take(f'{name}v13')
    real = F.falling(F.M.take(f'harmL{name}'), .09, y[F.M.onset(y):])
    x = F.grand2.play(v, [(0, KEYS[name], v['vel16'], .5)], 1.45, over=1, land=v['land'])[0]
    return np.clip(F.falling(x, .5 + v['land'], x) - real, -30, 30)
def cost(u):
    v = V | {p.id: p.value(a) for p, a in zip(FREE, u)}
    return float(np.mean([np.sqrt(np.mean(one((v, n))**2)) for n in KEYS]))
if __name__ == '__main__':
    with ProcessPoolExecutor(20) as ex:
        u0 = np.array([p.place((F.P4.DEFAULT | V)[p.id]) for p in FREE])
        best, low, made = F.cma(lambda X: list(ex.map(cost, X)), u0, 400, size=20, seed=1, sigma=.25)
    v = V | {p.id: p.value(a) for p, a in zip(FREE, best)}
    (H / 'fit14-0.json').write_text(json.dumps(v))
    print(f'releases off by {cost(u0):.1f} dB, now {low:.1f}', {p.id: float(f'{v[p.id]:.3g}') for p in FREE}, 'at a limit', [p.id for p in FREE if p.at_limit(v[p.id])])
    for n in KEYS:
        print(f'{n:4s}', np.round(one((v, n))).astype(int))
    r = F.parts(v)
    print('notes', round(r['cost'] - np.mean(list(r['go'].values())) / 5, 2), {f'{k[0]}v{k[1]}': round(a, 1) for k, a in r['near'].items()})
