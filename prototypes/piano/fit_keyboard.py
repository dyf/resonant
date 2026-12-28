"""Fit the keyboard: nine recorded notes, soft and hard, one piano."""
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
import haze as Z
import grand as grand2
import piano as P4

FS, SEC = 48000, 2.2
NOTES = {'A0': 1, 'C2': 16, 'D#3': 31, 'C4': 40, 'A4': 49, 'F#5': 58, 'D#6': 67, 'C7': 76, 'F#7': 82}
LAYERS = (4, 16)
PARAMS = [
    Q('spread', 0.1, 2.0, 'cents: what a tuner leaves'), Q('s0', 0.001, 0.15, 'the ends'), Q('eta', 1e-4, 4e-3, 'steel where it bends'), Q('Q', 3e3, 5e4, 'steel wire'), Q('copper', 1.0, 8.0, 'copper rubbing on steel'),
    Q('split', 1e-5, 2e-3, 'up and down against sideways'), Q('lean', 0.01, 0.6, 'how much of sideways the bridge follows'), Q('tilt', 0.01, 0.35, 'how much of the blow goes sideways'),
    Q('feltLow', 2.0, 60.0, 'kg/s of damper on a string at the bottom: its own is 15'), Q('feltMid', 0.4, 10.0, 'at middle C: its own is 2'), Q('feltTop', 0.2, 10.0, 'at the top'), Q('land', 0.03, 0.15, 's a damper takes to settle'), Q('damperAt', 0.07, 0.25, 'over the hammer'), Q('damperLong', 0.02, 0.06, 'm of felt'),
    Q('othersLoss', 0.5, 40.0, 'short lengths, some of them felted'), Q('behind', 0.1, 1.6, 'the lengths behind the bridge'),
    Q('lever', 0.001, 0.6, 'the lengthwise pull on the bridge'), Q('longQ', 30, 1500, 'steel, held by wood'),
    Q('knock', 0.003, 1.0, 'the blow on the key bed'), Q('knockMs', 1.5, 20.0, 'felt under the key'), Q('knockAt', 0.0, 10.0, 'about when the hammer strikes', log=False),
    Q('MhLow', 9.5e-3, 13e-3, 'bass hammers'), Q('MhMid', 7.5e-3, 10.5e-3, 'middle ones'), Q('MhTop', 4e-3, 7.5e-3, 'the top'),
    Q('FLow', 0.5, 20.0, 'N at 0.3 mm: 3 measured at C2'), Q('FMid', 1.0, 35.0, '7 at C4'), Q('FTop', 10.0, 400.0, '27 at C7, and harder at the end'), Q('frame', 0.003, 1.0, 'what the iron hands on'),
    Q('pLow', 2.0, 3.2, 'the same', log=False), Q('pMid', 2.2, 3.4, 'the same', log=False), Q('pTop', 2.4, 4.0, 'the same', log=False),
    Q('felt', 0.01, 0.8, 'what the felt loses'), Q('atLow', 0.10, 0.135, 'an eighth'), Q('atMid', 0.10, 0.135, 'the same'), Q('atTop', 0.045, 0.11, 'nearer the end'), Q('width', 0.002, 0.012, 'a hammer tip'),
    Q('plateX', 1.1, 1.5, 'a 2 m grand'), Q('plateY', 1.2, 1.9, 'the same'), Q('thick', 0.006, 0.0105, 'spruce'), Q('Ex', 0.8e10, 1.6e10, 'along the grain'), Q('Ey', 0.25e10, 1.6e10, 'across it, with ribs'), Q('rho', 480, 1000, 'spruce 400, with its ribs and bridges spread over it'),
    Q('crown', 12.0, 40.0, 'm, the sphere it is a part of: 18 is usual'), Q('rim', 0.1, 0.8, 'm more to go, round the case'),
    Q('eta0', 0.015, 0.035, 'a finished board: 2%, give or take 1 (Ege and Boutillon)'), Q('eta1', 0.0003, 0.01, 'more higher up'), Q('bridgeKg', 0.05, 1.5, 'the bridges, a ninth of them: a few kg in all'),
    Q('mx', 0.1, 1.0, 'two microphones over the strings', log=False), Q('my', 0.05, 1.2, 'the same', log=False), Q('gap', 0.1, 0.7, 'between them'), Q('mz', 0.17, 0.5, 'over the board'),
    *(Q(n, a, b, 'a bridge, as a part of the board', log=False) for n, a, b in (
        ('bassX0', .6, .92), ('bassY0', .65, .92), ('bassX1', .4, .85), ('bassY1', .6, .9), ('longX0', .5, .85), ('longY0', .6, .92), ('longX1', .3, .7), ('longY1', .35, .75), ('longX2', .06, .35), ('longY2', .06, .35))),
    Q('vel4', .4, 2.5, 'a hammer'), Q('vel16', 1.5, 7.0, 'a hammer'),
]


def between(x, f0):
    return Z.haze(x, f0, float(np.interp(np.log(f0), LF, LB)))


def tones(x, f0, count=10):
    """the first overtones' pitch (Hz) and level (dB) over 1.4 s, both microphones together"""
    n = 1 << 16
    X = np.sqrt((np.abs(np.fft.rfft(x[2400:2400 + n] * np.hanning(n)[:, None], 2 * n, axis=0))**2).sum(1))
    B, df, out = float(np.interp(np.log(f0), LF, LB)), 48000 / 2 / n, []
    for k in range(1, count + 1):
        f = k * f0 * np.sqrt(1 + B * k * k)
        if f > 12000:
            break
        i, w = int(f / df), max(6, int(.02 * f / df))
        j = i - w + int(np.argmax(X[i - w:i + w + 1]))
        a, b, c = np.log(X[j - 1:j + 2] + 1e-9)
        out.append(((j + .5 * (a - c) / (a - 2 * b + c + 1e-12)) * df, 20 * np.log10(X[j] + 1e-9)))
    return np.array(out).T


def off_by(got, real):
    """how far each overtone is from the real one: dB (each against its own note's loudest four) and cents, those
    within 50 dB of the loudest; one the real piano hardly has counts only for being too loud"""
    a, b = (q[1] - np.sort(q[1])[-4:].mean() for q in (got, real))
    d = np.clip(a - np.maximum(b, -45), -30, 30)
    d[(b < -45) & (d < 0)] = 0
    heard = b > b.max() - 30
    c = np.clip(1200 * np.log2(got[0] / real[0]), -40, 40)[heard]
    return float(np.sqrt(np.mean(d**2))), float(np.sqrt(np.mean(c**2)))


LF = np.log([r['f0'] for r in P4.KEYS[:-2]])
LB = np.array([r['B'] for r in P4.KEYS[:-2]])
AT = (0, .1, .3, .6, 1.0, 1.6)


def levels(x):
    return np.array([10 * np.log10(np.mean(x[int(a * FS):int((a + .15) * FS)]**2) + 1e-14) for a in AT])


def load(name, v):
    x = M.take(f'{name}v{v}')
    x = x[max(0, M.onset(x) - 48):][:int(SEC * FS)]
    return np.r_[x, np.zeros((int(SEC * FS) - len(x), 2))]


def prepare():
    out = {}
    for name, key in NOTES.items():
        f0 = P4.KEYS[(key - 1) // 3]['f0']
        for v in LAYERS:
            x = load(name, v)
            LOUD[name, v] = Z.loud(x)
            out[name, v] = (key, f0, levels(x), between(x, f0), tones(x, f0), Target([x[:, 1], x[:, 0]], low=float(np.clip(.8 * f0, 40, 400)), heard=1.4, lone=DRUM, fade=RING))
    return out


DATA = None
LOUD = {}


def values(u):
    return {p.id: p.value(a) for p, a in zip(PARAMS, u)}


def sound(v, key, layer, seconds=SEC):
    x = grand2.play(v, [(0, key, v[f'vel{layer}'], 9)], seconds, over=1, land=v['land'])[0]
    a = max(0, M.onset(x) - 48)
    return np.r_[x[a:], np.zeros((a, 2))]


AFTER = (0, .05, .1, .2, .3, .5, .7)


def falling(x, a, note):
    """dB against the note's first 0.3 s, from a (s) on"""
    return np.array([10 * np.log10(np.mean(x[int((a + t) * FS):][:1920]**2) + 1e-14) for t in AFTER]) - 10 * np.log10(np.mean(note[:14400]**2))


def letting_go(v):
    """the ringing left when a key is let go, once the damper has settled: how it falls, and less, how loud it is"""
    out = {}
    for name in ('D#3', 'C4', 'D#6'):
        y = M.take(f'{name}v13')
        real = falling(M.take(f'harmL{name}'), .09, y[M.onset(y):])
        x = grand2.play(v, [(0, NOTES[name], v['vel16'], .5)], 1.45, over=1, land=v['land'])[0]
        d = np.clip(falling(x, .5 + v['land'], x) - real, -30, 30)
        out[name] = float(np.std(d) + .25 * abs(d.mean()))
    return out


def parts(v):
    global DATA
    if DATA is None:
        DATA = prepare()
    near, wash, lev, each, cents = {}, {}, {}, {}, {}
    for (name, layer), (key, f0, T, B, real, target) in DATA.items():
        x = sound(v, key, layer)
        if not np.abs(x).max() > 0:
            return dict(cost=1e3)
        near[name, layer] = target(x[:, 1])
        wash[name, layer] = Z.off(between(x, f0), B, LOUD[name, layer])
        lev[name, layer] = levels(x) - T
        each[name, layer], cents[name, layer] = off_by(tones(x, f0), real)
    g = float(np.median([q[0] for q in lev.values()]))
    loud = {k: float(np.sqrt(np.mean(np.clip(q - g, -25, 25)**2))) for k, q in lev.items()}
    m = lambda z: float(np.mean(list(z.values())))
    go = letting_go(v)
    return dict(cost=m(near) + m(wash) / 6 + m(loud) / 4 + m(each) / 5 + m(cents) / 4 + m(go) / 5, go=go, each=each, cents=cents, near=near, wash=wash, loud=loud, start={k: float(q[0] - g) for k, q in lev.items()}, gain=g)


def cost(u):
    try:
        return parts(values(u))['cost']
    except Exception:
        return 1e3


if __name__ == '__main__':
    seed, tries, workers = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3])
    start = P4.DEFAULT | {k: P4.C4[k] for k in ('vel4', 'vel16')}
    if len(sys.argv) > 4:
        start |= {k: a for k, a in json.loads(Path(__file__).with_name(sys.argv[4]).read_text()).items() if 'fit7' not in sys.argv[4] or (k[0] not in 'KF' and k not in ('pTop', 'knock'))} | (dict(pTop=3.0, MhTop=6e-3, knock=.2) if 'fit7' in sys.argv[4] else {})
    u0 = np.array([p.place(start[p.id]) for p in PARAMS])
    out = Path(__file__).with_name(f'fit14-{seed}.json')
    t0 = time.time()
    with ProcessPoolExecutor(workers) as ex:
        last = [0]

        def say(n, low):
            if n - last[0] >= tries // 12:
                last[0] = n
                print(f'seed {seed}: {n} tries, {time.time() - t0:.0f} s, {low:.3f}', flush=True)

        best, low, made = cma(lambda X: list(ex.map(cost, X)), u0, tries, size=22, seed=seed, sigma=float(os.environ.get('SIGMA', .15)), say=say)
    v = values(best)
    out.write_text(json.dumps(v))
    r = parts(v)
    print(f'seed {seed}: from {cost(u0):.3f} to {low:.3f} in {made} tries, {time.time() - t0:.0f} s')
    for k in r['near']:
        print(f"  {k[0]:4s} v{k[1]:<2d} near {r['near'][k]:.2f} wash {r['wash'][k]:.1f} dB, loudness over time {r['loud'][k]:.1f} dB, at the start {r['start'][k]:+.1f}; overtones {r['each'][k]:.1f} dB, {r['cents'][k]:.1f} cents")
    print('letting go', r['go'])
    print({k: float(f'{a:.4g}') for k, a in v.items()})
    print('at a limit:', [p.id for p in PARAMS if p.at_limit(v[p.id])])
