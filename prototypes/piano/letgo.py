"""letting go: how the ringing left falls, ours by the damper's strength against the recording's; and what the pedal holds"""
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

import grand
import measure as M

V = json.loads(Path(__file__).with_name(sys.argv[1] if len(sys.argv) > 1 else 'start12.json').read_text())
KEYS = {'C2': 16, 'D#3': 31, 'C4': 40, 'A4': 49, 'D#6': 67}
T = (0, .05, .1, .15, .2, .3, .4, .6, .8)
lev = lambda x, a: [10 * np.log10(np.mean(x[int((a + t) * 48000):][:1920]**2) + 1e-14) for t in T]


def go(j):
    name, d = j
    if d is None:
        x = M.take(f'harmL{name}')
        a = lev(x, .09)   # it is loudest about 0.1 s in, when the damper has settled
        y = M.take(f'{name}v13')
        return name, 'real', np.array(a) - 10 * np.log10(np.mean(y[M.onset(y):][:14400]**2))
    x, _, _ = grand.play(V | dict(damper=d[0]), [(0, KEYS[name], 2.7, .6)], 1.7, land=d[1])
    return name, f'felt {d[0]}, lands in {d[1]}', np.array(lev(x, .6)) - 10 * np.log10(np.mean(x[:14400]**2))


if __name__ == '__main__':
    J = [(n, d) for n in KEYS for d in (None, (.1, .1), (.5, .1), (2., .1), (6., .1))]
    print('dB against the note, at', T, 's after the key lifts (the recording: from its loudest)')
    with ProcessPoolExecutor(8) as ex:
        for n, w, a in ex.map(go, J):
            print(f'{n:4s} {w:26s}', *[f'{q:5.0f}' for q in a])
