"""speed.py: write what grand.c is given to a file (cases: one key, ten, all 88, pedal down), for bench.c to time natively and in WebAssembly"""
import ctypes as C
import json
from pathlib import Path

import numpy as np

import grand as G

H = Path(__file__).parent
v = json.loads((H / 'keyboard.json').read_text())
SEC = 2.0


class Catch:
    def __init__(self, name):
        self.name = name

    def play(self, ref):
        s = ref._obj
        M = s.first[s.keys]
        K, Q, N = s.keys, s.plate, s.nodes
        size = dict(first=K + 1, each=K, lines=K, strings=K, na=K, wa=K, w=M, dec=M, felt=M, hit=M, c=M, slack=K, kn=M, norm2=K, EA=K, mu=K, kl=8 * K, wl=8 * K, Mh=K, K=K, p=K, wq=Q, decq=Q, phi=N * Q, phk=Q, phf=K * Q,
                    raL=Q, rbL=Q, raR=Q, rbR=Q, at=s.events, kind=s.events, key=s.events, vel=s.events, knock=s.knocks, pedal=s.steps // 64 + 2)
        with open(H / f'case-{self.name}.bin', 'wb') as f:
            f.write(np.array([getattr(s, n) for n, t in G.Piano._fields_ if t is C.c_int], np.int32).tobytes())
            f.write(np.array([getattr(s, n) for n, t in G.Piano._fields_ if t is C.c_double], float).tobytes())
            for n, t in G.Piano._fields_[8 + 6:-1]:
                f.write(np.ctypeslib.as_array(getattr(s, n), (size[n],)).tobytes())
        print(self.name, 'string modes', M, 'board', Q, 'nodes', N, 'steps', s.steps)
        return 0


mid = (v['vel4'] * v['vel16'])**.5
CASES = {'1': [40], '10': list(range(28, 68, 4)), '88': list(range(1, 89))}
for n, keys in CASES.items():
    G.lib = Catch(n)
    G.play(v, [(.5 * i / len(keys), k, mid, 9) for i, k in enumerate(keys)], SEC, ((0, 1), (9, 1)), over=1, land=v['land'])
